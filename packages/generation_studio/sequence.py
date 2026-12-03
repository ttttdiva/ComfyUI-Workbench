"""Canonical Sequence and template contracts.

Sequence owns the ordered Storyboard metadata used by the Generation Studio
editors while deliberately keeping execution on the existing Scenario -> Run
-> CAS -> Gallery path.

``SequenceService`` is intentionally a synchronous semantic adapter, just
like :class:`generation_studio.scenario.ScenarioService`.  A caller supplies
the existing run queue hook.  The service only owns sequence metadata and
immutable run/output projections; it never starts a worker or creates a
second asset store.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .scenario import (
    ImageSelectionSnapshot,
    ModelUnavailableError,
    SceneOutput,
    SceneRunRecord,
    SceneRunRequest,
    ScenarioError,
    StoryScene,
    build_scene_run_request,
    normalize_story,
    resolve_image_selection,
)
from .image_semantics import (
    ImageGenerationSemantics,
    ImageStructuredCapabilities,
    project_variation_character_semantics,
)
from .variation_program import (
    CompiledPromptFrame,
    CompiledPromptStructure,
    RenderedPromptAtom,
    canonical_compiled_prompt_frame_projection,
    canonical_prompt_program_member_projection,
    normalize_namespace_path,
)


MAX_SEQUENCE_ITEMS = 128
MAX_VARIABLES = 64
MAX_VARIABLE_KEY = 64
MAX_TEXT_CHARS = 100_000
MAX_SEQUENCE_PROVENANCE_CHARS = 200_000

_ITEM_ID_RE = re.compile(r"^sqi_[A-Za-z0-9_-]{1,160}$")
_SEQUENCE_ID_RE = re.compile(r"^seq_[A-Za-z0-9_-]{1,160}$")
_TEMPLATE_ID_RE = re.compile(r"^sqt_[A-Za-z0-9_-]{1,160}$")
_VARIABLE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_VARIABLE_RE = re.compile(r"{{\s*([A-Za-z][A-Za-z0-9_.-]{0,63})\s*}}")
# Prompt Component identities are opaque server-owned references.  Unlike
# sequence/item IDs they are owned by the Prompt Library package (and older
# fixtures used ``cmp_*`` identities), therefore the Sequence boundary only
# enforces a bounded, path-free token instead of hard-coding one prefix.
_PROMPT_COMPONENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_PROMPT_COMPONENT_REVISION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
_OUTPUT_VERSION_ID_RE = re.compile(r"^outv_[A-Za-z0-9_-]{2,160}$")
_OPERATION_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")

# Durable Storyboard/editor metadata shares the historical ``presets`` and
# ``overrides`` envelopes with provider controls for compatibility.  These
# keys describe UI state or lineage and must never be copied into a Run's
# scalar image-generation settings payload.
_STORYBOARD_NON_GENERATION_KEYS = frozenset(
    {
        "media_kind",
        "duration_seconds",
        "reference_asset_ids",
        "reference_output_version_ids",
        "storyboard_reference_bindings",
        "adopted_output_version_id",
        "assistant_artifact_id",
        "assistant_revision_id",
        "assistant_revision_checksum",
        "canvas_source",
        "needs_attention",
        # Sequence variable bindings are editor metadata.  Keeping them out
        # of the provider settings envelope prevents a structured Prompt
        # Component identity from being flattened into (or leaked as) an
        # arbitrary generation control.
        "variables",
        "variable_bindings",
        "variableBindings",
        "storyboard_variable_bindings",
        "storyboardVariableBindings",
        "bindings",
        "prompt_bindings",
        "promptBindings",
        "variable_overrides",
        "variableOverrides",
        "scene_bindings",
        "sceneBindings",
        "prompt_components",
        "promptComponents",
        "prompt_component_bindings",
        "promptComponentBindings",
        "image_semantics",
        "imageSemantics",
        "structured_image_semantics",
        "structuredImageSemantics",
        # The typed Storyboard delta is an item override and never a provider
        # setting. The dotted spelling is the canonical server-owned key.
        "storyboard_planner_scene.v1",
    }
)

# Billing acknowledgement is an operation-scoped consent.  Sequence presets,
# overrides, and model defaults are reusable configuration, so values under
# these keys must never be promoted into a new Run implicitly.  The final
# ``runtime_overrides`` layer in ``merge_inherited_settings`` is reserved for
# the explicit request that is currently being submitted.
_OPERATION_CONSENT_KEYS = frozenset({"accept_metered_generation"})

# These values are computed from the persisted Sequence/Variation snapshot or
# the server-resolved image selection.  A Generate caller may still submit
# ordinary provider controls and explicit metered-generation consent, but it
# cannot replace a typed execution envelope through ``generation_settings``.
_SERVER_RESERVED_GENERATION_KEYS = frozenset(
    {
        "image_semantics",
        "imageSemantics",
        "structured_image_semantics",
        "structuredImageSemantics",
        "variation_frame_provenance",
        "variationFrameProvenance",
        "variation_provenance",
        "variationProvenance",
        "variation_lineage",
        "variationLineage",
        "compiled_frame",
        "compiledFrame",
        "frame_provenance",
        "frameProvenance",
        "compiled_plan",
        "compiledPlan",
        "compiled_plan_json",
        "compiledPlanJson",
        "compiled_plan_checksum",
        "compiledPlanChecksum",
        "program_checksum",
        "programChecksum",
        "plan_checksum",
        "planChecksum",
        "prompt_schema_checksum",
        "promptSchemaChecksum",
        "shared_revision_pins",
        "sharedRevisionPins",
        "shared_component_pins",
        "sharedComponentPins",
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        "fragment_revision_pins",
        "fragmentRevisionPins",
        "fragment_revisions",
        "fragmentRevisions",
        "prompt_fragment_provenance",
        "promptFragmentProvenance",
        "storyboard_planner",
        "storyboardPlanner",
        "storyboard_planner_scene.v1",
        "planner_lineage",
        "plannerLineage",
        "assistant_lineage",
        "assistantLineage",
        "prompt_source",
        "promptSource",
        "assistant_artifact_id",
        "assistantArtifactId",
        "assistant_revision_id",
        "assistantRevisionId",
        "assistant_revision_checksum",
        "assistantRevisionChecksum",
    }
)

_STORYBOARD_SCENE_ENVELOPE_KEY = "storyboard_planner_scene.v1"
_SERVER_OWNED_ITEM_OVERRIDE_KEYS = frozenset(
    {
        _STORYBOARD_SCENE_ENVELOPE_KEY,
        "variation_frame_provenance",
        "variationFrameProvenance",
        "assistant_artifact_id",
        "assistantArtifactId",
        "assistant_revision_id",
        "assistantRevisionId",
        "assistant_revision_checksum",
        "assistantRevisionChecksum",
    }
)
_STORYBOARD_SCENE_ENVELOPE_KEYS = frozenset(
    {
        "schema_version",
        "contract_version",
        "proposal",
        "source",
        "context",
        "identity",
        "order",
        "delta",
        "human_edits",
        "created_at",
        "applied_at",
    }
)
_STORYBOARD_SCENE_FIELD_NAMES = frozenset(
    {
        "ordinal",
        "item_id",
        "title",
        "description",
        "dynamic_tags",
        "pose_action",
        "uses_drawn_pose",
        "expression",
        "composition_camera",
        "environment_background",
        "clothing_reinforcement",
        "negative_delta",
        "constraints",
        "speaker",
        "dialogue",
        "placement",
    }
)

_VARIATION_FRAME_PROVENANCE_KEY = "variation_frame_provenance"
_VARIATION_PROVENANCE_KEYS = frozenset(
    {
        "schema_version",
        "preview_id",
        "combination_id",
        "program_id",
        "program_revision_id",
        "program_checksum",
        "plan_checksum",
        "prompt_schema_revision_id",
        "prompt_schema_checksum",
        "compiled_plan_checksum",
        "frame_id",
        "frame_index",
        "source_order",
        "source_ordinal",
        "pose_frame_checksum",
        "prompt_profile_rules_enabled",
        "prompt_profile_id",
        "prompt_profile_version",
        "renderer_target",
        "renderer_version",
        "shared_revision_pins",
        "structured",
        "common_positive_atoms",
        "common_negative_atoms",
        "common_positive_prompt",
        "common_negative_prompt",
        "slot_overrides",
        "placements",
        "positive_atoms",
        "negative_atoms",
        "slot_prompts",
        "slot_negative_prompts",
        "fired_rules",
        "visibility_traces",
        "backtracking_traces",
        "source_order",
        "compiled_frame",
        "party_size",
        "common_execution",
        "commonExecution",
        "common_execution_envelope",
        "commonExecutionEnvelope",
        "base_positive_prompt",
        "basePositivePrompt",
        "base_negative_prompt",
        "baseNegativePrompt",
        "fragment_positive_prompt",
        "fragmentPositivePrompt",
        "fragment_negative_prompt",
        "fragmentNegativePrompt",
        "fragment_contribution",
        "fragmentContribution",
        "fragments_compiled_into_base",
        "fragmentsCompiledIntoBase",
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        "fragment_revision_pins",
        "fragmentRevisionPins",
        "fragment_revisions",
        "fragmentRevisions",
        "prompt_fragment_provenance",
        "promptFragmentProvenance",
    }
)
_VARIATION_FRAME_METADATA_KEYS = frozenset(
    {
        "schema_version",
        "preview_id",
        "combination_id",
        "program_id",
        "program_revision_id",
        "program_checksum",
        "plan_checksum",
        "prompt_schema_revision_id",
        "prompt_schema_checksum",
        "compiled_plan_checksum",
        "frame_id",
        "frame_index",
        "source_order",
        "source_ordinal",
        "pose_frame_checksum",
        "prompt_profile_rules_enabled",
        "prompt_profile_id",
        "prompt_profile_version",
        "renderer_target",
        "renderer_version",
        "party_size",
        "shared_revision_pins",
    }
)
_VARIATION_PIN_KEYS = frozenset(
    {
        "stage_id",
        "role_id",
        "slot_index",
        "component_id",
        "component_revision_id",
        "component_checksum",
        "checksum",
        "namespace_path",
        "namespace",
        "label",
        "selection_mode",
        "locked",
        "score",
        "revision",
        "selection_order",
        "componentId",
        "componentRevisionId",
        "componentChecksum",
    }
)
# ``provenance`` is an additive extension point for Sequence-owned lineage.
# Storyboard Assistant and Variation metadata use separate keys below this
# envelope; neither feature may replace the other's projection.
_SEQUENCE_EDITABLE_ITEM_FIELDS = (
    "title",
    "description",
    "visual_prompt",
    "negative_prompt",
    "speaker",
    "dialogue",
    "placement",
    "presets",
    "overrides",
    "variable_bindings",
    "bindings",
)
_SEQUENCE_HUMAN_GLOBAL_FIELDS = (
    "title",
    "summary",
    "image_model_selection_id",
    "character_id",
    "character",
    "common_presets",
    "common_overrides",
    "variables",
    "variable_bindings",
    "bindings",
)


class SequenceError(ValueError):
    """Expected sequence/template validation or lifecycle failure."""


class SequenceNotFound(SequenceError):
    pass


class SequenceItemNotFound(SequenceError):
    pass


class SequenceConflict(SequenceError):
    pass


class TemplateNotFound(SequenceError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(12)}"


def _validate_operation_idempotency_key(value: Any) -> str:
    """Validate an operation key at the domain boundary.

    HTTP callers are validated by Pydantic as well, but the PostgreSQL adapter
    is also called directly by Canvas conversion and restart-recovery paths.
    Keeping the lexical check here prevents those paths from deriving
    unbounded or ambiguous durable identities.
    """

    key = str(value or "").strip()
    if not _OPERATION_IDEMPOTENCY_KEY_RE.fullmatch(key):
        raise SequenceError("operation_idempotency_key must be 8-256 safe characters")
    return key


def _stable_create_identity(operation_idempotency_key: str, *, scope: str | None = None) -> str:
    """Derive a deterministic aggregate ID for an idempotent create."""

    key = _validate_operation_idempotency_key(operation_idempotency_key)
    salt = str(scope or "global")
    digest = hashlib.sha256(f"sequence-create:{salt}:{key}".encode("utf-8")).hexdigest()[:48]
    return f"seq_{digest}"


def _stable_create_item_identity(sequence_id: str, operation_idempotency_key: str, index: int) -> str:
    key = _validate_operation_idempotency_key(operation_idempotency_key)
    digest = hashlib.sha256(f"sequence-create-item:{sequence_id}:{key}:{index}".encode("utf-8")).hexdigest()[:48]
    return f"sqi_{digest}"


def _stable_template_identity(sequence_id: str, operation_idempotency_key: str, *, scope: str | None = None) -> str:
    """Derive a stable template identity for a keyed Save-as-template request."""

    key = _validate_operation_idempotency_key(operation_idempotency_key)
    salt = str(scope or "global")
    # The operation key is scoped to a project and therefore owns the
    # durable template identity.  ``sequence_id`` remains in the semantic
    # receipt digest so reusing a key for another source conflicts instead of
    # creating a second template marker.
    del sequence_id
    digest = hashlib.sha256(f"sequence-template:{salt}:{key}".encode("utf-8")).hexdigest()[:48]
    return f"sqt_{digest}"


def _stable_template_instantiate_identity(template_id: str, operation_idempotency_key: str, *, scope: str | None = None) -> str:
    """Derive a stable Sequence identity for a keyed template instantiation."""

    key = _validate_operation_idempotency_key(operation_idempotency_key)
    salt = str(scope or "global")
    # A key owns one instantiation aggregate within a project.  The template
    # ID participates in the semantic receipt digest, so reusing the key for
    # another template conflicts rather than creating a second Sequence.
    del template_id
    digest = hashlib.sha256(f"sequence-template-instantiate:{salt}:{key}".encode("utf-8")).hexdigest()[:48]
    return f"seq_{digest}"


def _stable_template_instantiate_operation_key(template_id: str, operation_idempotency_key: str) -> str:
    """Build a bounded internal create key for template instantiation."""

    key = _validate_operation_idempotency_key(operation_idempotency_key)
    del template_id
    digest = hashlib.sha256(f"template-instantiate:{key}".encode("utf-8")).hexdigest()
    return f"template-{digest}"


def _sequence_creation_digest(value: Mapping[str, Any] | "SequenceSnapshot") -> str:
    """Hash only semantic create input, excluding volatile timestamps."""

    sequence = normalize_sequence(value)
    payload = sequence.model_dump(mode="json")
    payload.pop("created_at", None)
    payload.pop("updated_at", None)
    payload["revision"] = 1
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _template_creation_digest(value: Mapping[str, Any] | "SequenceTemplate") -> str:
    """Hash semantic template content without volatile timestamps."""

    template = value if isinstance(value, SequenceTemplate) else SequenceTemplate.model_validate(value)
    payload = template.model_dump(mode="json")
    payload.pop("created_at", None)
    payload.pop("updated_at", None)
    payload["revision"] = 1
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _template_instantiation_digest(template_id: str, value: Mapping[str, Any] | "SequenceSnapshot") -> str:
    """Hash the template identity and resulting semantic Sequence."""

    sequence_digest = _sequence_creation_digest(value)
    payload = {"template_id": str(template_id), "sequence_digest": sequence_digest}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _sequence_run_idempotency_key(sequence: "SequenceSnapshot", item: "SequenceItem", operation_idempotency_key: str | None) -> str:
    """Derive a bounded, stable Run-store key for one sequence item."""

    if operation_idempotency_key:
        candidate = f"sequence-{operation_idempotency_key}-{item.item_id}"
    else:
        candidate = f"sequence-{sequence.id}-{item.item_id}-{len(item.runs) + 1}"
    if len(candidate) <= 256:
        # Preserve the original wire key for existing, bounded receipts.
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:48]
    # RunStore accepts at most 256 characters; item IDs are bounded by the
    # sequence contract, so this remains valid even for maximal user input.
    return f"sequence-{digest}-{item.item_id[:160]}"


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    return {}


def _first(value: Any, *names: str, default: Any = None) -> Any:
    source = _mapping(value)
    for name in names:
        if name in source:
            return source[name]
        # The helper is also used with light-weight objects in migration
        # tests.  Avoid invoking arbitrary descriptors, but normal model
        # attributes are useful here.
        try:
            found = getattr(value, name)
        except AttributeError:
            continue
        if found is not None:
            return found
    return default


def _text(value: Any, limit: int = MAX_TEXT_CHARS) -> str:
    return str(value or "").strip()[:limit]


def _safe_dict(value: Any) -> dict[str, Any]:
    return _copy(dict(value)) if isinstance(value, Mapping) else {}


def _storyboard_scene_envelope(value: Any) -> dict[str, Any]:
    """Normalize the server-owned typed Storyboard scene override.

    The import is intentionally lazy: ``storyboard_planner`` owns the
    canonical Pydantic delta model and imports this module for Sequence
    primitives.  Keeping the validation at call time avoids a module cycle
    while still making every durable Sequence boundary validate the same
    typed payload.
    """

    source = _mapping(value)
    if not source:
        raise SequenceError("storyboard scene envelope must be an object")
    if set(source) - _STORYBOARD_SCENE_ENVELOPE_KEYS:
        raise SequenceError("storyboard scene envelope contains unsupported fields")

    raw_version = source.get("schema_version")
    if raw_version != _STORYBOARD_SCENE_ENVELOPE_KEY:
        raise SequenceError("storyboard scene envelope schema version is invalid")
    contract_version = source.get("contract_version")
    if contract_version not in (None, "storyboard-planner.v1"):
        raise SequenceError("storyboard scene envelope contract version is invalid")

    try:
        from .storyboard_planner import (
            STORYBOARD_PLANNER_CONTRACT_VERSION,
            StoryboardPlannerSource,
            StoryboardPromptComponentRef,
            StoryboardReusableCharacterContext,
            StoryboardSceneProposal,
        )
    except ImportError as exc:  # pragma: no cover - only during broken imports
        raise SequenceError("storyboard scene typed contract is unavailable") from exc

    raw_delta = source.get("delta")
    if not isinstance(raw_delta, Mapping):
        raise SequenceError("storyboard scene envelope delta is required")
    if set(raw_delta) - set(StoryboardSceneProposal.model_fields):
        raise SequenceError("storyboard scene envelope delta contains unsupported fields")
    try:
        delta_model = StoryboardSceneProposal.model_validate(raw_delta)
    except (TypeError, ValueError) as exc:
        raise SequenceError("storyboard scene envelope delta is invalid") from exc
    delta = delta_model.model_dump(mode="json")

    raw_proposal = source.get("proposal", {})
    if raw_proposal in (None, ""):
        raw_proposal = {}
    if not isinstance(raw_proposal, Mapping):
        raise SequenceError("storyboard scene envelope proposal is invalid")
    proposal_allowed = {
        "proposal_id",
        "contract_version",
        "storyboard_id",
        "base_revision",
        "requested_scene_count",
        "proposal_checksum",
    }
    if set(raw_proposal) - proposal_allowed:
        raise SequenceError("storyboard scene envelope proposal contains unsupported fields")
    proposal: dict[str, Any] = {}
    for key in proposal_allowed:
        candidate = raw_proposal.get(key)
        if candidate not in (None, ""):
            proposal[key] = _copy(candidate)
    if proposal.get("proposal_id") not in (None, ""):
        proposal_id = str(proposal["proposal_id"])
        if not _PROMPT_COMPONENT_ID_RE.fullmatch(proposal_id):
            raise SequenceError("storyboard scene envelope proposal ID is invalid")
        proposal["proposal_id"] = proposal_id
    if proposal.get("proposal_checksum") not in (None, ""):
        checksum = proposal["proposal_checksum"]
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise SequenceError("storyboard scene envelope proposal checksum is invalid")
        proposal["proposal_checksum"] = checksum
    if proposal.get("contract_version") not in (None, STORYBOARD_PLANNER_CONTRACT_VERSION):
        raise SequenceError("storyboard scene envelope proposal contract version is invalid")
    if proposal.get("base_revision") is not None:
        if isinstance(proposal["base_revision"], bool) or not isinstance(proposal["base_revision"], int) or proposal["base_revision"] < 1:
            raise SequenceError("storyboard scene envelope base revision is invalid")
    if proposal.get("requested_scene_count") is not None:
        count = proposal["requested_scene_count"]
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 12:
            raise SequenceError("storyboard scene envelope scene count is invalid")

    raw_source = source.get("source")
    if raw_source in (None, ""):
        source_payload: dict[str, Any] = {}
    else:
        try:
            if set(raw_source) - set(StoryboardPlannerSource.model_fields):
                raise ValueError("unsupported fields")
            source_payload = StoryboardPlannerSource.model_validate(raw_source).model_dump(mode="json", exclude_none=True)
        except (TypeError, ValueError) as exc:
            raise SequenceError("storyboard scene envelope source is invalid") from exc

    raw_context = _first(source, "context", default={})
    try:
        if isinstance(raw_context, Mapping) and set(raw_context) - set(StoryboardReusableCharacterContext.model_fields):
            raise ValueError("unsupported fields")
        if isinstance(raw_context, Mapping):
            raw_refs = raw_context.get("identity_component_refs", ())
            if isinstance(raw_refs, (list, tuple)):
                for raw_ref in raw_refs:
                    if isinstance(raw_ref, Mapping) and set(raw_ref) - set(StoryboardPromptComponentRef.model_fields):
                        raise ValueError("unsupported reference fields")
        context_payload = StoryboardReusableCharacterContext.model_validate(raw_context or {}).model_dump(mode="json")
    except (TypeError, ValueError) as exc:
        raise SequenceError("storyboard scene envelope context is invalid") from exc

    raw_identity = source.get("identity", {})
    if raw_identity in (None, ""):
        raw_identity = {}
    if not isinstance(raw_identity, Mapping):
        raise SequenceError("storyboard scene envelope identity is invalid")
    identity_allowed = {
        "storyboard_id",
        "item_id",
        "proposal_item_id",
    }
    if set(raw_identity) - identity_allowed:
        raise SequenceError("storyboard scene envelope identity contains unsupported fields")
    identity: dict[str, str] = {}
    for canonical in identity_allowed:
        candidate = raw_identity.get(canonical)
        if candidate in (None, ""):
            continue
        if not isinstance(candidate, str) or not _PROMPT_COMPONENT_ID_RE.fullmatch(candidate):
            raise SequenceError(f"storyboard scene envelope identity {canonical} is invalid")
        identity[canonical] = candidate
    if "item_id" in identity and not _ITEM_ID_RE.fullmatch(identity["item_id"]):
        raise SequenceError("storyboard scene envelope identity item_id is invalid")

    raw_order = source.get("order", {})
    if raw_order in (None, ""):
        raw_order = {}
    if not isinstance(raw_order, Mapping):
        raise SequenceError("storyboard scene envelope order is invalid")
    order_allowed = {"ordinal", "proposal_ordinal"}
    if set(raw_order) - order_allowed:
        raise SequenceError("storyboard scene envelope order contains unsupported fields")
    order: dict[str, int] = {}
    for canonical, minimum, maximum in (
        ("ordinal", 1, MAX_SEQUENCE_ITEMS),
        ("proposal_ordinal", 1, 12),
    ):
        candidate = raw_order.get(canonical)
        if candidate is None:
            continue
        if isinstance(candidate, bool) or not isinstance(candidate, int) or not minimum <= candidate <= maximum:
            raise SequenceError(f"storyboard scene envelope order {canonical} is invalid")
        order[canonical] = candidate

    raw_human = source.get("human_edits", {})
    if raw_human in (None, ""):
        raw_human = {}
    if not isinstance(raw_human, Mapping):
        raise SequenceError("storyboard scene envelope human edits are invalid")
    if set(raw_human) - {"item_id", "fields", "preserved_fields", "explicit", "preserved"}:
        raise SequenceError("storyboard scene envelope human edits contain unsupported fields")
    raw_fields = _first(raw_human, "fields", default=())
    raw_preserved = raw_human.get("preserved_fields", ())
    if isinstance(raw_fields, str) or not isinstance(raw_fields, (list, tuple)):
        raise SequenceError("storyboard scene envelope human edit fields are invalid")
    if isinstance(raw_preserved, str) or not isinstance(raw_preserved, (list, tuple)):
        raise SequenceError("storyboard scene envelope preserved fields are invalid")
    allowed_human_fields = _STORYBOARD_SCENE_FIELD_NAMES | {"visual_prompt", "negative_prompt"}
    fields = sorted({str(field) for field in raw_fields})
    preserved_fields = sorted({str(field) for field in raw_preserved})
    if any(field not in allowed_human_fields for field in (*fields, *preserved_fields)):
        raise SequenceError("storyboard scene envelope human edit field is unsupported")
    human_edits = {
        "fields": fields,
        "preserved_fields": preserved_fields,
        "explicit": bool(raw_human.get("explicit", bool(fields))),
        "preserved": bool(raw_human.get("preserved", bool(preserved_fields))),
    }
    human_item_id = raw_human.get("item_id")
    if human_item_id not in (None, ""):
        if not isinstance(human_item_id, str) or not _ITEM_ID_RE.fullmatch(human_item_id):
            raise SequenceError("storyboard scene envelope human edit item_id is invalid")
        human_edits["item_id"] = human_item_id

    result: dict[str, Any] = {
        "schema_version": _STORYBOARD_SCENE_ENVELOPE_KEY,
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "proposal": proposal,
        "source": source_payload,
        "context": context_payload,
        "identity": identity,
        "order": order,
        "delta": delta,
        "human_edits": human_edits,
    }
    for key in ("created_at", "applied_at"):
        if key in source:
            if not isinstance(source[key], str):
                raise SequenceError(f"storyboard scene envelope {key} is invalid")
            result[key] = source[key]
    return result


def _stored_storyboard_scene(value: Any) -> tuple[dict[str, Any], Any] | None:
    """Return a normalized server-owned Storyboard envelope and typed delta."""

    source = _mapping(value)
    candidate = source.get(_STORYBOARD_SCENE_ENVELOPE_KEY)
    if candidate is None:
        return None
    envelope = _storyboard_scene_envelope(candidate)
    try:
        from .storyboard_planner import StoryboardSceneProposal

        delta = StoryboardSceneProposal.model_validate(envelope["delta"])
    except (ImportError, TypeError, ValueError) as exc:
        raise SequenceError("storyboard scene envelope delta is invalid") from exc
    return envelope, delta


def _variation_safe_text(value: Any, field_name: str, *, maximum: int = 256) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum or "\x00" in value:
        raise SequenceError(f"variation provenance {field_name} is invalid")
    if any(character in value for character in ("/", "\\", "\n", "\r")):
        raise SequenceError(f"variation provenance {field_name} is invalid")
    return value


def _variation_safe_checksum(value: Any, field_name: str, *, optional: bool = True) -> str | None:
    if value in (None, "") and optional:
        return None
    # Canonical server checksums are lowercase SHA-256.  Keep the bounded
    # legacy projection readable for older in-memory/fake stores that used a
    # fixed opaque 64-character token; worker ingress remains hex-strict.
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{64}", value):
        raise SequenceError(f"variation provenance {field_name} is invalid")
    return value


def _variation_pin_projection(value: Any) -> list[dict[str, Any]]:
    raw_values = value
    if isinstance(raw_values, Mapping):
        raw_values = tuple(raw_values.values())
    if not isinstance(raw_values, (list, tuple)) or len(raw_values) > 128:
        raise SequenceError("variation provenance shared revision pins are invalid")
    result: list[dict[str, Any]] = []
    for raw in raw_values:
        raw = raw.model_dump(mode="json") if isinstance(raw, BaseModel) else _mapping(raw)
        if not raw:
            raise SequenceError("variation provenance shared revision pin is invalid")
        raw = dict(raw)
        for alias, canonical in {
            "componentId": "component_id",
            "componentRevisionId": "component_revision_id",
            "componentChecksum": "component_checksum",
            "namespace": "namespace_path",
        }.items():
            if alias in raw:
                if canonical in raw and raw[canonical] != raw[alias]:
                    raise SequenceError("variation provenance shared revision pin aliases disagree")
                raw[canonical] = raw.pop(alias)
        if set(raw) - _VARIATION_PIN_KEYS:
            raise SequenceError("variation provenance shared revision pin contains unsupported fields")
        component_id = raw.get("component_id")
        revision_id = raw.get("component_revision_id")
        if not isinstance(component_id, str) or not _PROMPT_COMPONENT_ID_RE.fullmatch(component_id):
            raise SequenceError("variation provenance shared component_id is invalid")
        if not isinstance(revision_id, str) or not _PROMPT_COMPONENT_REVISION_ID_RE.fullmatch(revision_id):
            raise SequenceError("variation provenance shared component_revision_id is invalid")
        checksum = raw.get("component_checksum", raw.get("checksum", ""))
        checksum = _variation_safe_checksum(checksum, "shared component checksum")
        if checksum is None:
            raise SequenceError("variation provenance shared component checksum is required")
        row: dict[str, Any] = {
            "component_id": component_id,
            "component_revision_id": revision_id,
            "component_checksum": checksum,
        }
        namespace_path = raw.get("namespace_path")
        if namespace_path not in (None, ""):
            try:
                row["namespace_path"] = normalize_namespace_path(namespace_path)
            except (TypeError, ValueError) as exc:
                raise SequenceError("variation provenance shared namespace_path is invalid") from exc
        if "checksum" in raw:
            row["checksum"] = checksum
        for key in ("stage_id", "role_id", "label", "selection_mode"):
            if key in raw and raw[key] not in (None, ""):
                row[key] = _variation_safe_text(raw[key], f"shared pin {key}")
        slot_index = raw.get("slot_index")
        if slot_index is not None:
            if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not 0 <= slot_index <= 7:
                raise SequenceError("variation provenance shared pin slot_index is invalid")
            row["slot_index"] = slot_index
        if "locked" in raw:
            if not isinstance(raw["locked"], bool):
                raise SequenceError("variation provenance shared pin locked is invalid")
            row["locked"] = raw["locked"]
        if "score" in raw:
            score = raw["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                if score != {}:
                    raise SequenceError("variation provenance shared pin score is invalid")
            else:
                row["score"] = float(score)
        for key, minimum, maximum in (("revision", 1, 10_000), ("selection_order", 0, 255)):
            if key not in raw:
                continue
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise SequenceError(f"variation provenance shared pin {key} is invalid")
            row[key] = value
        result.append(row)
    return result


def _variation_component_pin_projection(value: Any) -> list[dict[str, Any]]:
    """Validate canonical PromptProgramMember pins for Variation provenance."""

    raw_values = value
    if isinstance(raw_values, Mapping):
        raw_values = (
            (raw_values,)
            if any(key in raw_values for key in ("component_id", "component_revision_id"))
            else tuple(raw_values.values())
        )
    if not isinstance(raw_values, (list, tuple)) or len(raw_values) > 128:
        raise SequenceError("variation provenance shared revision pins are invalid")
    allowed = {
        "stage_id",
        "role_id",
        "slot_index",
        "component_id",
        "component_revision_id",
        "component_checksum",
        "namespace_path",
        "locked",
        "score",
    }
    result: list[dict[str, Any]] = []
    for raw in raw_values:
        if isinstance(raw, BaseModel):
            try:
                source = canonical_prompt_program_member_projection(raw)
            except (TypeError, ValueError) as exc:
                raise SequenceError("variation provenance shared revision pin is invalid") from exc
        else:
            source = _mapping(raw)
        if not source or set(source) - allowed:
            raise SequenceError("variation provenance shared revision pin contains unsupported fields")
        component_id = source.get("component_id")
        revision_id = source.get("component_revision_id")
        checksum = source.get("component_checksum")
        if not isinstance(component_id, str) or not _PROMPT_COMPONENT_ID_RE.fullmatch(component_id):
            raise SequenceError("variation provenance shared component_id is invalid")
        if not isinstance(revision_id, str) or not _PROMPT_COMPONENT_REVISION_ID_RE.fullmatch(revision_id):
            raise SequenceError("variation provenance shared component_revision_id is invalid")
        checksum = _variation_safe_checksum(checksum, "shared component checksum")
        if checksum is None:
            raise SequenceError("variation provenance shared component checksum is required")
        row: dict[str, Any] = {
            "component_id": component_id,
            "component_revision_id": revision_id,
            "component_checksum": checksum,
        }
        namespace_path = source.get("namespace_path")
        if namespace_path not in (None, ""):
            try:
                row["namespace_path"] = normalize_namespace_path(namespace_path)
            except (TypeError, ValueError) as exc:
                raise SequenceError("variation provenance shared namespace_path is invalid") from exc
        for key in ("stage_id", "role_id"):
            if key in source and source[key] not in (None, ""):
                row[key] = _variation_safe_text(source[key], f"shared pin {key}")
        slot_index = source.get("slot_index")
        if slot_index is not None:
            if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not 0 <= slot_index <= 7:
                raise SequenceError("variation provenance shared pin slot_index is invalid")
            row["slot_index"] = slot_index
        if "locked" in source:
            if not isinstance(source["locked"], bool):
                raise SequenceError("variation provenance shared pin locked is invalid")
            row["locked"] = source["locked"]
        if "score" in source:
            score = source["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise SequenceError("variation provenance shared pin score is invalid")
            row["score"] = float(score)
        result.append(row)
    return result


def _canonical_variation_frame(value: Any) -> CompiledPromptFrame:
    """Validate a Variation frame without accepting its retired projections."""

    if isinstance(value, CompiledPromptFrame):
        return value
    source = _mapping(value)
    if not source:
        raise SequenceError("variation frame structured envelope is invalid")
    if any(
        key in source
        for key in ("common_nodes", "common_negative_nodes", "shared_component_pins", "frame_checksum", "structured_prompt")
    ):
        raise SequenceError("variation frame structured envelope is not canonical")
    raw_slots = source.get("slot_overrides", ())
    if isinstance(raw_slots, (list, tuple)) and any(
        any(key in _mapping(slot) for key in ("nodes", "negative_nodes"))
        for slot in raw_slots
    ):
        raise SequenceError("variation frame structured envelope is not canonical")
    raw_pins = source.get("shared_revision_pins", ())
    if isinstance(raw_pins, (list, tuple)) and any(
        any(key in _mapping(pin) for key in ("checksum", "componentChecksum"))
        for pin in raw_pins
    ):
        raise SequenceError("variation frame component pins are not canonical")
    try:
        return CompiledPromptFrame.model_validate(source)
    except (TypeError, ValueError) as exc:
        raise SequenceError("variation frame structured envelope is invalid") from exc


def _copy_prompt_profile_provenance(source: Mapping[str, Any], result: dict[str, Any]) -> None:
    enabled = source.get("prompt_profile_rules_enabled")
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise SequenceError("prompt profile rules enabled must be a boolean")
        result["prompt_profile_rules_enabled"] = enabled
    for key in ("prompt_profile_id", "prompt_profile_version"):
        if source.get(key) not in (None, ""):
            value = _variation_safe_text(source[key], key, maximum=64)
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", value):
                raise SequenceError(f"{key} is invalid")
            result[key] = value


def _normalize_variation_frame_provenance(value: Any) -> dict[str, Any]:
    """Validate the narrow Sequence projection of a server-owned Variation frame.

    Full typed frames may be retained below ``compiled_frame``/``frame`` for
    later server recompilation.  The generation-settings projection is
    deliberately rebuilt from this allow-list so namespace paths, graph
    objects, and other browser-controlled data cannot cross into a Run.
    """

    source = _mapping(value)
    if not source:
        raise SequenceError("variation frame provenance must be an object")
    if set(source) - _VARIATION_PROVENANCE_KEYS:
        raise SequenceError("variation frame provenance contains unsupported fields")
    result: dict[str, Any] = {}
    _copy_prompt_profile_provenance(source, result)
    for key in (
        "schema_version",
        "preview_id",
        "combination_id",
        "program_id",
        "program_revision_id",
        "prompt_schema_revision_id",
        "renderer_target",
        "renderer_version",
        "frame_id",
    ):
        if key in source and source[key] not in (None, ""):
            maximum = 160 if key == "frame_id" else 256
            result[key] = _variation_safe_text(source[key], key, maximum=maximum)
    if "schema_version" in result and result["schema_version"] != "variation-sequence.v1":
        raise SequenceError("variation frame provenance schema version is invalid")
    for key in (
        "program_checksum",
        "plan_checksum",
        "prompt_schema_checksum",
        "compiled_plan_checksum",
        "pose_frame_checksum",
    ):
        if key in source:
            checksum = _variation_safe_checksum(source[key], key)
            if checksum is not None:
                result[key] = checksum
    if "party_size" in source:
        party_size = source["party_size"]
        if isinstance(party_size, bool) or not isinstance(party_size, int) or not 1 <= party_size <= 8:
            raise SequenceError("variation frame party_size is invalid")
        result["party_size"] = party_size
    for key in ("frame_index", "source_order", "source_ordinal"):
        if key in source:
            raw = source[key]
            minimum = 0 if key == "frame_index" else 1
            maximum = 63 if key == "frame_index" else 64
            if isinstance(raw, bool) or not isinstance(raw, int) or not minimum <= raw <= maximum:
                raise SequenceError(f"variation provenance {key} is invalid")
            result[key] = raw
    if "renderer_target" in result and result["renderer_target"] not in {"plain", "stable_diffusion", "novelai"}:
        raise SequenceError("variation provenance renderer_target is invalid")
    if "renderer_version" in result and not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", result["renderer_version"]):
        raise SequenceError("variation provenance renderer_version is invalid")
    for key in ("shared_revision_pins",):
        if key in source:
            result["shared_revision_pins"] = _variation_component_pin_projection(source[key])
            break

    # Validate the immutable typed payload before retaining it in Sequence
    # provenance.  Its namespace_path fields remain in the stored plan, but
    # are never copied into the generation-settings projection.
    frame_candidate = None
    for key in ("compiled_frame",):
        candidate = source.get(key)
        if candidate is not None:
            frame_candidate = candidate
            break
    if frame_candidate is None and "structured" in source and "frame_id" in source:
        frame_candidate = source
    if frame_candidate is not None:
        try:
            typed_frame = _canonical_variation_frame(frame_candidate)
        except SequenceError:
            raise
        except (TypeError, ValueError) as exc:
            raise SequenceError("variation frame structured envelope is invalid") from exc
        result["compiled_frame"] = canonical_compiled_prompt_frame_projection(typed_frame)
        result.setdefault("frame_id", typed_frame.frame_id)
        result.setdefault("frame_index", typed_frame.frame_index)
        result.setdefault("source_order", typed_frame.source_order)
        if typed_frame.pose_frame_checksum:
            result.setdefault("pose_frame_checksum", typed_frame.pose_frame_checksum)
        result.setdefault("renderer_target", typed_frame.structured.renderer_target)
        result.setdefault("renderer_version", typed_frame.structured.renderer_version)
        # Keep only checksum-bearing shared identities in the compact settings
        # projection; the full typed frame remains the immutable authority.
        result["shared_revision_pins"] = _variation_component_pin_projection(typed_frame.shared_revision_pins)
    elif "structured" in source:
        try:
            structured = source["structured"] if isinstance(source["structured"], CompiledPromptStructure) else CompiledPromptStructure.model_validate(source["structured"])
        except (TypeError, ValueError) as exc:
            raise SequenceError("variation structured envelope is invalid") from exc
        result["structured"] = structured.model_dump(mode="json")
    common_execution = _first(
        source,
        "common_execution",
        "commonExecution",
        "common_execution_envelope",
        "commonExecutionEnvelope",
        default=None,
    )
    if common_execution is not None:
        result["common_execution"] = _normalize_variation_common_execution(common_execution)
    else:
        # Accept the additive fields on older frame receipts and normalize
        # them into one common execution envelope for the next replay.
        common_fields = {
            key: source[key]
            for key in (
                "base_positive_prompt",
                "basePositivePrompt",
                "base_negative_prompt",
                "baseNegativePrompt",
                "fragment_positive_prompt",
                "fragmentPositivePrompt",
                "fragment_negative_prompt",
                "fragmentNegativePrompt",
                "fragment_contribution",
                "fragmentContribution",
                "pinned_fragment_revisions",
                "pinnedFragmentRevisions",
                "fragment_revision_pins",
                "fragmentRevisionPins",
                "fragment_revisions",
                "fragmentRevisions",
                "prompt_fragment_provenance",
                "promptFragmentProvenance",
            )
            if key in source
        }
        if common_fields:
            result["common_execution"] = _normalize_variation_common_execution(common_fields)
    return result


def _variation_prompt_text(value: Any, field_name: str) -> str:
    if value in (None, ""):
        return ""
    if not isinstance(value, str) or len(value) > MAX_TEXT_CHARS or "\x00" in value:
        raise SequenceError(f"variation common execution {field_name} is invalid")
    return value.strip()


def _variation_atom_list(value: Any, field_name: str) -> list[dict[str, Any]]:
    if value in (None, "", (), [], {}):
        return []
    if not isinstance(value, (list, tuple)) or len(value) > 4096:
        raise SequenceError(f"variation common execution {field_name} is invalid")
    result: list[dict[str, Any]] = []
    for raw in value:
        try:
            atom = raw if isinstance(raw, RenderedPromptAtom) else RenderedPromptAtom.model_validate(raw)
        except (TypeError, ValueError) as exc:
            raise SequenceError(f"variation common execution {field_name} contains an invalid atom") from exc
        result.append(atom.model_dump(mode="json"))
    return result


_VARIATION_COMMON_EXECUTION_KEYS = frozenset(
    {
        "schema_version",
        "schemaVersion",
        "version",
        "base_positive_prompt",
        "basePositivePrompt",
        "canonical_base_positive",
        "canonicalBasePositive",
        "canonical_base_positive_prompt",
        "canonicalBasePositivePrompt",
        "base_negative_prompt",
        "baseNegativePrompt",
        "canonical_base_negative",
        "canonicalBaseNegative",
        "canonical_base_negative_prompt",
        "canonicalBaseNegativePrompt",
        "fragment_positive_prompt",
        "fragmentPositivePrompt",
        "fragment_negative_prompt",
        "fragmentNegativePrompt",
        "fragment_contribution",
        "fragmentContribution",
        "fragments_compiled_into_base",
        "fragmentsCompiledIntoBase",
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        "fragment_revision_pins",
        "fragmentRevisionPins",
        "fragment_revisions",
        "fragmentRevisions",
        "prompt_fragment_provenance",
        "promptFragmentProvenance",
        "shared_revision_pins",
        "sharedRevisionPins",
        "prompt_profile_rules_enabled",
        "prompt_profile_id",
        "prompt_profile_version",
        "renderer_target",
        "rendererTarget",
        "renderer_version",
        "rendererVersion",
    }
)


def _normalize_variation_common_execution(value: Any) -> dict[str, Any]:
    """Normalize the shared/base/fragment authority for a Variation frame."""

    source = _mapping(value)
    if not source:
        raise SequenceError("variation common execution envelope must be an object")
    if set(source) - _VARIATION_COMMON_EXECUTION_KEYS:
        raise SequenceError("variation common execution envelope contains unsupported fields")
    result: dict[str, Any] = {"schema_version": "variation-sequence.common.v1"}
    _copy_prompt_profile_provenance(source, result)
    raw_base_positive = _first(
        source,
        "base_positive_prompt",
        "basePositivePrompt",
        "canonical_base_positive",
        "canonicalBasePositive",
        "canonical_base_positive_prompt",
        "canonicalBasePositivePrompt",
        default=None,
    )
    raw_base_negative = _first(
        source,
        "base_negative_prompt",
        "baseNegativePrompt",
        "canonical_base_negative",
        "canonicalBaseNegative",
        "canonical_base_negative_prompt",
        "canonicalBaseNegativePrompt",
        default=None,
    )
    base_positive = _variation_prompt_text(raw_base_positive, "base_positive_prompt")
    base_negative = _variation_prompt_text(raw_base_negative, "base_negative_prompt")
    if base_positive:
        result["base_positive_prompt"] = base_positive
    if base_negative:
        result["base_negative_prompt"] = base_negative

    for canonical, aliases in (
        ("fragment_positive_prompt", ("fragment_positive_prompt", "fragmentPositivePrompt")),
        ("fragment_negative_prompt", ("fragment_negative_prompt", "fragmentNegativePrompt")),
    ):
        prompt = _variation_prompt_text(_first(source, *aliases, default=None), canonical)
        if prompt:
            result[canonical] = prompt

    raw_shared_pins = _first(source, "shared_revision_pins", "sharedRevisionPins", default=None)
    if raw_shared_pins not in (None, "", (), [], {}):
        result["shared_revision_pins"] = _variation_component_pin_projection(raw_shared_pins)

    raw_fragment_pins = _first(
        source,
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        "fragment_revision_pins",
        "fragmentRevisionPins",
        "fragment_revisions",
        "fragmentRevisions",
        "prompt_fragment_provenance",
        "promptFragmentProvenance",
        default=None,
    )
    if raw_fragment_pins not in (None, "", (), [], {}):
        result["pinned_fragment_revisions"] = _variation_pin_projection(raw_fragment_pins)

    raw_contribution = _first(source, "fragment_contribution", "fragmentContribution", default=None)
    if raw_contribution is None:
        raw_contribution = {}
    if not isinstance(raw_contribution, Mapping):
        raise SequenceError("variation common execution fragment contribution is invalid")
    allowed_contribution = {
        "positive_prompt",
        "positivePrompt",
        "negative_prompt",
        "negativePrompt",
        "positive",
        "negative",
        "positive_atoms",
        "positiveAtoms",
        "negative_atoms",
        "negativeAtoms",
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        "provenance",
    }
    if set(raw_contribution) - allowed_contribution:
        raise SequenceError("variation common execution fragment contribution contains unsupported fields")
    contribution: dict[str, Any] = {}
    positive_contribution = _variation_prompt_text(
        _first(raw_contribution, "positive_prompt", "positivePrompt", "positive", default=None),
        "fragment_contribution.positive_prompt",
    )
    negative_contribution = _variation_prompt_text(
        _first(raw_contribution, "negative_prompt", "negativePrompt", "negative", default=None),
        "fragment_contribution.negative_prompt",
    )
    if positive_contribution:
        contribution["positive_prompt"] = positive_contribution
    if negative_contribution:
        contribution["negative_prompt"] = negative_contribution
    for canonical, aliases in (
        ("positive_atoms", ("positive_atoms", "positiveAtoms")),
        ("negative_atoms", ("negative_atoms", "negativeAtoms")),
    ):
        atoms = _variation_atom_list(_first(raw_contribution, *aliases, default=None), f"fragment_contribution.{canonical}")
        if atoms:
            contribution[canonical] = atoms
    contribution_pins = _first(
        raw_contribution,
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        default=None,
    )
    if contribution_pins not in (None, "", (), [], {}):
        contribution["pinned_fragment_revisions"] = _variation_pin_projection(contribution_pins)
    raw_provenance = raw_contribution.get("provenance")
    if raw_provenance not in (None, "", (), [], {}):
        if not isinstance(raw_provenance, (list, tuple)):
            raise SequenceError("variation common execution fragment provenance is invalid")
        contribution["provenance"] = _variation_pin_projection(raw_provenance)
    if contribution:
        result["fragment_contribution"] = contribution

    fragments_compiled = _first(
        source,
        "fragments_compiled_into_base",
        "fragmentsCompiledIntoBase",
        default=None,
    )
    if fragments_compiled is not None:
        if not isinstance(fragments_compiled, bool):
            raise SequenceError("variation common execution fragments_compiled_into_base is invalid")
        result["fragments_compiled_into_base"] = fragments_compiled

    target = _first(source, "renderer_target", "rendererTarget", default=None)
    if target not in (None, ""):
        target = str(target).strip().casefold().replace("-", "_")
        if target not in {"plain", "stable_diffusion", "novelai"}:
            raise SequenceError("variation common execution renderer_target is invalid")
        result["renderer_target"] = target
    version = _first(source, "renderer_version", "rendererVersion", default=None)
    if version not in (None, ""):
        version = _variation_safe_text(version, "renderer_version", maximum=64)
        if not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", version):
            raise SequenceError("variation common execution renderer_version is invalid")
        result["renderer_version"] = version
    return result


def _variation_settings_projection(value: Any) -> dict[str, Any]:
    """Return the safe metadata-only Variation setting sent to a worker."""

    normalized = _normalize_variation_frame_provenance(value)
    normalized.pop("compiled_frame", None)
    normalized.pop("structured", None)

    # ``SceneRunRequest`` rejects filesystem/path-shaped keys recursively.
    # Namespace paths are useful durable provenance, but are not needed by a
    # worker after the server has compiled the typed frame.  Keep component
    # IDs/revision/checksum pins while removing only path-bearing fields from
    # this transport projection.
    def without_paths(child: Any) -> Any:
        if isinstance(child, Mapping):
            return {
                str(key): without_paths(item)
                for key, item in child.items()
                if str(key).casefold() not in {"namespace_path", "filepath", "file_path", "filename", "path"}
            }
        if isinstance(child, list):
            return [without_paths(item) for item in child]
        if isinstance(child, tuple):
            return tuple(without_paths(item) for item in child)
        return child

    return without_paths(normalized)


_VARIATION_ENVELOPE_KEYS = frozenset(
    {
        "schema_version",
        "preview_id",
        "combination_id",
        "program_id",
        "program_revision_id",
        "program_checksum",
        "plan_checksum",
        "prompt_schema_revision_id",
        "prompt_schema_checksum",
        "compiled_plan_checksum",
        "prompt_profile_rules_enabled",
        "prompt_profile_id",
        "prompt_profile_version",
        "renderer_target",
        "renderer_version",
        "party_size",
        "image_semantics",
        "base_image_semantics",
        "structured",
        "frames",
        "shared_revision_pins",
        "shared_revisions",
        "frame_provenance",
        "frameProvenance",
        "common_execution",
        "commonExecution",
        "common_execution_envelope",
        "commonExecutionEnvelope",
        "base_positive_prompt",
        "basePositivePrompt",
        "base_negative_prompt",
        "baseNegativePrompt",
        "fragment_positive_prompt",
        "fragmentPositivePrompt",
        "fragment_negative_prompt",
        "fragmentNegativePrompt",
        "fragment_contribution",
        "fragmentContribution",
        "pinned_fragment_revisions",
        "pinnedFragmentRevisions",
        "fragment_revision_pins",
        "fragmentRevisionPins",
        "fragment_revisions",
        "fragmentRevisions",
        "prompt_fragment_provenance",
        "promptFragmentProvenance",
    }
)


def _normalize_variation_envelope(value: Any) -> dict[str, Any]:
    """Validate the Sequence-level server-owned Variation provenance."""

    source = _mapping(value)
    if not source:
        raise SequenceError("sequence Variation provenance must be an object")
    if set(source) - _VARIATION_ENVELOPE_KEYS:
        raise SequenceError("sequence Variation provenance contains unsupported fields")
    result: dict[str, Any] = {}
    _copy_prompt_profile_provenance(source, result)
    for key in (
        "schema_version",
        "preview_id",
        "combination_id",
        "program_id",
        "program_revision_id",
        "renderer_target",
        "renderer_version",
    ):
        if key in source and source[key] not in (None, ""):
            result[key] = _variation_safe_text(source[key], key)
    if "schema_version" in result and result["schema_version"] != "variation-sequence.v1":
        raise SequenceError("sequence Variation schema version is invalid")
    for key in (
        "program_checksum",
        "plan_checksum",
        "prompt_schema_checksum",
        "compiled_plan_checksum",
    ):
        if key in source:
            checksum = _variation_safe_checksum(source[key], key)
            if checksum is not None:
                result[key] = checksum
    if "party_size" in source:
        party_size = source["party_size"]
        if isinstance(party_size, bool) or not isinstance(party_size, int) or not 1 <= party_size <= 8:
            raise SequenceError("sequence Variation party_size is invalid")
        result["party_size"] = party_size
    if "renderer_target" in result and result["renderer_target"] not in {"plain", "stable_diffusion", "novelai"}:
        raise SequenceError("sequence Variation renderer_target is invalid")
    if "renderer_version" in result and not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", result["renderer_version"]):
        raise SequenceError("sequence Variation renderer_version is invalid")
    for key in ("image_semantics", "base_image_semantics"):
        if key in source:
            try:
                result[key] = ImageGenerationSemantics.model_validate(source[key]).model_dump(mode="json")
            except (TypeError, ValueError) as exc:
                raise SequenceError(f"sequence Variation {key} is invalid") from exc
    for key in ("structured",):
        if key in source:
            try:
                result["structured"] = CompiledPromptStructure.model_validate(source[key]).model_dump(mode="json")
            except (TypeError, ValueError) as exc:
                raise SequenceError("sequence Variation structured provenance is invalid") from exc
            break
    for key in ("shared_revision_pins",):
        if key in source:
            result["shared_revision_pins"] = _variation_component_pin_projection(source[key])
            break
    common_source = _first(
        source,
        "common_execution",
        "commonExecution",
        "common_execution_envelope",
        "commonExecutionEnvelope",
        default=None,
    )
    direct_common_keys = {
        key: source[key]
        for key in (
            "base_positive_prompt",
            "basePositivePrompt",
            "base_negative_prompt",
            "baseNegativePrompt",
            "fragment_positive_prompt",
            "fragmentPositivePrompt",
            "fragment_negative_prompt",
            "fragmentNegativePrompt",
            "fragment_contribution",
            "fragmentContribution",
            "pinned_fragment_revisions",
            "pinnedFragmentRevisions",
            "fragment_revision_pins",
            "fragmentRevisionPins",
            "fragment_revisions",
            "fragmentRevisions",
            "prompt_fragment_provenance",
            "promptFragmentProvenance",
            "shared_revision_pins",
            "sharedRevisionPins",
        )
        if key in source
    }
    if direct_common_keys:
        merged_common = dict(_mapping(common_source))
        merged_common.update(direct_common_keys)
        common_source = merged_common
    if common_source is not None:
        result["common_execution"] = _normalize_variation_common_execution(common_source)
    for key in ("frames", "frame_provenance", "frameProvenance"):
        if key not in source:
            continue
        raw_frames = source[key]
        if isinstance(raw_frames, Mapping):
            raw_frames = tuple(raw_frames.values())
        if not isinstance(raw_frames, (list, tuple)) or len(raw_frames) > MAX_SEQUENCE_ITEMS:
            raise SequenceError("sequence Variation frames are invalid")
        result["frames"] = [_normalize_variation_frame_provenance(frame) for frame in raw_frames]
        break
    if "shared_revisions" in source:
        shared = _mapping(source["shared_revisions"])
        if set(shared) - {
            "components",
            "pins",
            "frames",
            "image_semantics",
            "character",
            "outfit",
            "background",
            "common_execution",
            "commonExecution",
            "pinned_fragment_revisions",
            "pinnedFragmentRevisions",
            "fragment_revision_pins",
            "fragmentRevisionPins",
            "fragment_revisions",
            "fragmentRevisions",
            "prompt_fragment_provenance",
            "promptFragmentProvenance",
        }:
            raise SequenceError("sequence Variation shared revisions contain unsupported fields")
        shared_result: dict[str, Any] = {}
        for key in ("character", "outfit", "background"):
            if key in shared:
                shared_result[key] = _variation_safe_text(shared[key], f"shared revisions {key}")
        for key in ("components", "pins"):
            if key in shared:
                shared_result[key] = _variation_pin_projection(shared[key])
        if "image_semantics" in shared:
            try:
                shared_result["image_semantics"] = ImageGenerationSemantics.model_validate(shared["image_semantics"]).model_dump(mode="json")
            except (TypeError, ValueError) as exc:
                raise SequenceError("sequence Variation shared image semantics are invalid") from exc
        if "frames" in shared:
            raw_frames = shared["frames"]
            if isinstance(raw_frames, Mapping):
                raw_frames = tuple(raw_frames.values())
            if not isinstance(raw_frames, (list, tuple)) or len(raw_frames) > MAX_SEQUENCE_ITEMS:
                raise SequenceError("sequence Variation shared frames are invalid")
            shared_result["frames"] = [_normalize_variation_frame_provenance(frame) for frame in raw_frames]
        shared_common = _first(shared, "common_execution", "commonExecution", default=None)
        shared_fragment_keys = {
            key: shared[key]
            for key in (
                "pinned_fragment_revisions",
                "pinnedFragmentRevisions",
                "fragment_revision_pins",
                "fragmentRevisionPins",
                "fragment_revisions",
                "fragmentRevisions",
                "prompt_fragment_provenance",
                "promptFragmentProvenance",
            )
            if key in shared
        }
        if shared_fragment_keys:
            merged_common = dict(_mapping(shared_common))
            merged_common.update(shared_fragment_keys)
            shared_common = merged_common
        if shared_common is not None:
            shared_result["common_execution"] = _normalize_variation_common_execution(shared_common)
        result["shared_revisions"] = shared_result
    return result


def _safe_provenance(value: Any) -> dict[str, Any]:
    """Return bounded JSON metadata while preserving unknown additive keys.

    Sequence is the shared aggregate for several planning/editor features.
    Provenance therefore intentionally remains a generic JSON object, but it
    still needs a durable size ceiling so a provider or browser cannot turn a
    Canvas revision into an unbounded metadata container.
    """

    result = _safe_dict(value)
    if "variation" in result:
        result["variation"] = _normalize_variation_envelope(result["variation"])
    try:
        encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError) as exc:
        raise SequenceError("sequence provenance must be JSON serializable") from exc
    if len(encoded.encode("utf-8")) > MAX_SEQUENCE_PROVENANCE_CHARS:
        raise SequenceError("sequence provenance is too large")
    return result


_FRESH_BRANCH_PIN_KEYS = frozenset(
    {
        "adopted_output_version_id",
        "assistant_artifact_id",
        "assistant_revision_id",
        "assistant_revision_checksum",
        # Accept browser spellings as well when sanitising an untyped
        # template payload before it is normalised into a SequenceItem.
        "adoptedOutputVersionId",
        "assistantArtifactId",
        "assistantRevisionId",
        "assistantRevisionChecksum",
    }
)


def _fresh_branch_item_payload(value: "SequenceItem | Mapping[str, Any]") -> dict[str, Any]:
    """Return an item payload with lineage pins and runs reset.

    Duplicate/template branches may retain reusable reference bindings and
    provider controls, but must not implicitly inherit an adopted output or a
    revisioned Assistant artifact from the source branch.  Keep this helper
    shared so every fresh-branch entry point applies the same reset.
    """

    payload = _copy(dict(_mapping(value)))
    payload["runs"] = []
    for field in ("presets", "overrides"):
        controls = _safe_dict(payload.get(field))
        for key in _FRESH_BRANCH_PIN_KEYS:
            controls.pop(key, None)
        payload[field] = controls
    return payload


def _generation_controls(value: Mapping[str, Any] | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in (value or {}).items():
        name = str(key)
        if name == _VARIATION_FRAME_PROVENANCE_KEY:
            result[name] = _variation_settings_projection(item)
            continue
        if name in _STORYBOARD_NON_GENERATION_KEYS or name in _SERVER_RESERVED_GENERATION_KEYS or _is_prompt_component_binding(item):
            continue
        result[name] = _copy(item)
    return result


def _runtime_generation_controls(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep caller-owned provider controls while dropping server authorities.

    This is deliberately separate from ``_generation_controls``.  Persisted
    item/common layers are already normalized and may contain the server's
    Variation frame receipt; an HTTP Generate body is untrusted and must not
    be allowed to reintroduce that receipt, typed image semantics, or planner
    lineage at the final merge layer.  Scrubbing nested mappings also closes
    the compatibility ``settings``/``generation`` shapes used by older
    callers without removing the public metered-generation acknowledgement.
    """

    if not isinstance(value, Mapping):
        return {}

    def scrub(child: Any) -> Any:
        if isinstance(child, Mapping):
            return {
                str(key): scrub(item)
                for key, item in child.items()
                if str(key) not in _SERVER_RESERVED_GENERATION_KEYS
            }
        if isinstance(child, list):
            return [scrub(item) for item in child]
        if isinstance(child, tuple):
            return tuple(scrub(item) for item in child)
        return _copy(child)

    return scrub(value)


def _strip_operation_consent(value: Any) -> Any:
    """Remove operation-scoped billing consent from an inherited layer.

    Older Sequence drafts may have placed the controls below a nested
    ``settings`` envelope.  Walk JSON-like containers recursively so such a
    draft cannot silently re-authorize a later operation through a different
    spelling or nesting level.  The function is intentionally used only for
    inherited layers; the current request layer remains untouched.
    """

    if isinstance(value, Mapping):
        return {
            str(key): _strip_operation_consent(item)
            for key, item in value.items()
            if str(key) not in _OPERATION_CONSENT_KEYS
        }
    if isinstance(value, list):
        return [_strip_operation_consent(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_operation_consent(item) for item in value)
    return _copy(value)


def _storyboard_overrides(value: Any) -> dict[str, Any]:
    """Validate the portable Storyboard controls stored in item overrides.

    Provider-specific keys remain compatible and are copied unchanged.  The
    shared Storyboard keys are normalized here so malformed duration or raw
    reference values cannot become durable server state.
    """

    result = _safe_dict(value)
    aliases = {
        "mediaKind": "media_kind",
        "durationSeconds": "duration_seconds",
        "referenceAssetIds": "reference_asset_ids",
        "referenceOutputVersionIds": "reference_output_version_ids",
        "adoptedOutputVersionId": "adopted_output_version_id",
        "assistantArtifactId": "assistant_artifact_id",
        "assistantRevisionId": "assistant_revision_id",
        "assistantRevisionChecksum": "assistant_revision_checksum",
    }
    for alias, canonical in aliases.items():
        if alias in result:
            if canonical in result and result[canonical] != result[alias]:
                raise ValueError(f"conflicting Storyboard override: {canonical}")
            result[canonical] = result.pop(alias)

    if "media_kind" in result:
        media_kind = str(result["media_kind"] or "").strip().lower()
        if media_kind not in {"image", "video", "audio"}:
            raise ValueError("media_kind must be image, video, or audio")
        result["media_kind"] = media_kind
    if "duration_seconds" in result:
        raw_duration = result["duration_seconds"]
        if isinstance(raw_duration, bool):
            raise ValueError("duration_seconds must be numeric")
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError) as exc:
            raise ValueError("duration_seconds must be numeric") from exc
        if not 0.1 <= duration <= 3600:
            raise ValueError("duration_seconds must be between 0.1 and 3600")
        result["duration_seconds"] = duration

    for key, pattern, label in (
        ("reference_asset_ids", _ASSET_ID_RE, "asset"),
        ("reference_output_version_ids", _OUTPUT_VERSION_ID_RE, "output version"),
    ):
        if key not in result:
            continue
        values = result[key]
        if not isinstance(values, (list, tuple)) or isinstance(values, (str, bytes)):
            raise ValueError(f"{key} must be a list")
        if len(values) > 16:
            raise ValueError(f"at most 16 {label} references are allowed")
        normalized = tuple(str(item) for item in values)
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"duplicate {label} reference")
        if any(not pattern.fullmatch(item) for item in normalized):
            raise ValueError(f"invalid {label} reference")
        result[key] = list(normalized)

    if "adopted_output_version_id" in result:
        adopted = result["adopted_output_version_id"]
        if adopted in (None, ""):
            result.pop("adopted_output_version_id", None)
        else:
            adopted = str(adopted)
            if not _OUTPUT_VERSION_ID_RE.fullmatch(adopted):
                raise ValueError("invalid adopted output version")
            result["adopted_output_version_id"] = adopted
    if "storyboard_reference_bindings" in result:
        raw_bindings = result["storyboard_reference_bindings"]
        if not isinstance(raw_bindings, (list, tuple)) or isinstance(raw_bindings, (str, bytes)):
            raise ValueError("storyboard_reference_bindings must be a list")
        if len(raw_bindings) > 16:
            raise ValueError("at most 16 Storyboard references are allowed")
        bindings: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for raw in raw_bindings:
            if not isinstance(raw, Mapping):
                raise ValueError("Storyboard references must be typed objects")
            source_type = str(_first(raw, "source_type", "sourceType", default="") or "").strip()
            source_id = str(_first(raw, "source_id", "sourceId", "reference_id", "referenceId", default="") or "").strip()
            checksum = str(_first(raw, "checksum", "source_checksum", "sourceChecksum", default="") or "").strip()
            role = str(_first(raw, "role", default="reference") or "reference").strip()[:64]
            pattern = _ASSET_ID_RE if source_type == "asset" else _OUTPUT_VERSION_ID_RE if source_type == "output_version" else None
            if pattern is None or not pattern.fullmatch(source_id):
                raise ValueError("Storyboard reference must use an opaque asset or output version ID")
            if checksum and (len(checksum) > 128 or not re.fullmatch(r"[A-Za-z0-9:_-]+", checksum)):
                raise ValueError("Storyboard reference checksum is invalid")
            identity = (source_type, source_id)
            if identity in seen:
                raise ValueError("duplicate Storyboard reference")
            seen.add(identity)
            binding: dict[str, str] = {"source_type": source_type, "source_id": source_id, "role": role}
            if checksum:
                binding["source_checksum"] = checksum
            asset_id = str(_first(raw, "asset_id", "assetId", default="") or "").strip()
            output_version_id = str(_first(raw, "output_version_id", "outputVersionId", default="") or "").strip()
            label = _text(_first(raw, "label", default=""), 120)
            if asset_id:
                if not _ASSET_ID_RE.fullmatch(asset_id):
                    raise ValueError("Storyboard binding asset_id is invalid")
                binding["asset_id"] = asset_id
            if output_version_id:
                if not _OUTPUT_VERSION_ID_RE.fullmatch(output_version_id):
                    raise ValueError("Storyboard binding output_version_id is invalid")
                binding["output_version_id"] = output_version_id
            if label:
                binding["label"] = label
            bindings.append(binding)
        result["storyboard_reference_bindings"] = bindings
    for deprecated in ("storyboard_planner_scene", "storyboardPlannerScene"):
        if deprecated in result:
            raise ValueError(f"unsupported Storyboard scene envelope key: {deprecated}")
    assistant_keys = ("assistant_artifact_id", "assistant_revision_id", "assistant_revision_checksum")
    present_assistant_keys = tuple(key for key in assistant_keys if result.get(key) not in (None, ""))
    if present_assistant_keys and len(present_assistant_keys) != len(assistant_keys):
        raise ValueError("scene Assistant artifact, revision, and checksum must be supplied together")
    if present_assistant_keys:
        artifact_id = str(result["assistant_artifact_id"])
        revision_id = str(result["assistant_revision_id"])
        checksum = str(result["assistant_revision_checksum"]).lower()
        if not re.fullmatch(r"pdr_[A-Za-z0-9_-]{1,160}", artifact_id):
            raise ValueError("scene Assistant artifact ID is invalid")
        if not re.fullmatch(r"prv_[A-Za-z0-9_-]{1,160}", revision_id):
            raise ValueError("scene Assistant revision ID is invalid")
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("scene Assistant revision checksum is invalid")
        result.update(
            assistant_artifact_id=artifact_id,
            assistant_revision_id=revision_id,
            assistant_revision_checksum=checksum,
        )
    if _VARIATION_FRAME_PROVENANCE_KEY in result:
        result[_VARIATION_FRAME_PROVENANCE_KEY] = _normalize_variation_frame_provenance(
            result[_VARIATION_FRAME_PROVENANCE_KEY]
        )
    if _STORYBOARD_SCENE_ENVELOPE_KEY in result:
        result[_STORYBOARD_SCENE_ENVELOPE_KEY] = _storyboard_scene_envelope(result[_STORYBOARD_SCENE_ENVELOPE_KEY])
    return result


def _deep_merge(*layers: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge semantic generation controls in inheritance order.

    Nested dictionaries are merged so a per-item override can change one
    control without discarding the rest of a preset.  Lists and scalar values
    are intentionally replaced atomically; they are provider-owned controls,
    not an implicit append operation.
    """

    result: dict[str, Any] = {}
    for layer in layers:
        if not isinstance(layer, Mapping):
            continue
        for key, value in layer.items():
            key = str(key)
            if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
                result[key] = _deep_merge(result[key], value)
            elif isinstance(value, Mapping):
                result[key] = _deep_merge(value)
            else:
                result[key] = _copy(value)
    return result


def merge_inherited_settings(
    model_defaults: Mapping[str, Any] | None = None,
    common_presets: Mapping[str, Any] | None = None,
    common_overrides: Mapping[str, Any] | None = None,
    item_presets: Mapping[str, Any] | None = None,
    item_overrides: Mapping[str, Any] | None = None,
    runtime_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve ``model → common preset → common override → item`` controls.

    ``runtime_overrides`` is an optional final layer for an explicit Generate
    request.  It is kept separate from the persisted item override so a
    one-off request cannot mutate the sequence draft.
    """

    # The first five layers are persisted/server defaults.  Only the final
    # layer can carry consent for this operation.  Keep the explicit request
    # layer intact so a same-idempotency replay with the same acknowledgement
    # still produces the identical semantic request digest.
    return _deep_merge(
        *(
            _strip_operation_consent(layer)
            for layer in (
                model_defaults,
                common_presets,
                common_overrides,
                item_presets,
                item_overrides,
            )
        ),
        runtime_overrides,
    )


def _variable_bindings_from_controls(value: Any) -> Mapping[str, Any]:
    """Extract scene/global binding maps from a loose controls envelope."""

    source = _mapping(value)
    result: dict[str, Any] = {}
    for key in (
        "variable_bindings",
        "variableBindings",
        "storyboard_variable_bindings",
        "storyboardVariableBindings",
        "bindings",
        "prompt_bindings",
        "promptBindings",
        "variable_overrides",
        "variableOverrides",
        "scene_bindings",
        "sceneBindings",
        "prompt_components",
        "promptComponents",
        "prompt_component_bindings",
        "promptComponentBindings",
        "variables",
    ):
        candidate = source.get(key)
        if isinstance(candidate, Mapping):
            result.update(candidate)
    # Some early Storyboard payloads put a variable override directly under
    # ``overrides`` (``{"hero": {component_id: ...}}``) rather than nesting
    # it under ``variables``.  Recognize only values that are unmistakable
    # Prompt Component refs so ordinary generation controls remain untouched.
    for key, candidate in source.items():
        if _is_prompt_component_binding(candidate):
            result[str(key)] = candidate
    return result


def extract_variable_keys(value: Any) -> tuple[str, ...]:
    """Return sorted user-defined ``{{key}}`` references from nested text."""

    found: set[str] = set()

    def visit(item: Any) -> None:
        if isinstance(item, str):
            found.update(_VARIABLE_RE.findall(item))
        elif isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)

    visit(value)
    return tuple(sorted(found))


def validate_variable_key(key: str) -> str:
    key = str(key or "").strip()
    if not _VARIABLE_KEY_RE.fullmatch(key):
        raise SequenceError(f"invalid template variable key: {key!r}")
    return key


class SequencePromptBinding(BaseModel):
    """Identity-only Prompt Component reference used by a Sequence variable.

    Prompt Components are immutable records owned by the Prompt Library.  A
    Sequence stores the identity and placement metadata, not an expanded
    prompt string.  ``extra='allow'`` is deliberate: the Prompt Component
    package may add provenance fields (for example ``checksum`` or
    ``namespace_path``) without requiring a Sequence schema migration.  The
    mapping form is the durable wire representation; this model is also
    exported as a convenient validation/type surface for callers.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    component_id: str | None = None
    component_revision_id: str | None = None
    role: str | None = None
    role_id: str | None = None
    slot: int | str | None = None
    slot_index: int | None = None
    label: str | None = None
    checksum: str | None = None
    namespace_path: str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        aliases = {
            "componentId": "component_id",
            "componentRevisionId": "component_revision_id",
            "revision_id": "component_revision_id",
            "revisionId": "component_revision_id",
            "roleId": "role_id",
            "slotIndex": "slot_index",
            "namespacePath": "namespace_path",
        }
        for alias, canonical in aliases.items():
            if alias in data and canonical not in data:
                data[canonical] = data[alias]
        if not any(key in data for key in _PROMPT_COMPONENT_ID_KEYS):
            for wrapper in ("binding", "ref", "component_ref", "componentRef", "prompt_component", "promptComponent", "component", "value"):
                nested = data.get(wrapper)
                if isinstance(nested, Mapping) and any(key in nested for key in _PROMPT_COMPONENT_ID_KEYS):
                    for key, nested_value in nested.items():
                        data.setdefault(key, nested_value)
                    break
        return data

    @model_validator(mode="after")
    def validate_identity(self) -> "SequencePromptBinding":
        if not self.component_id and not self.component_revision_id:
            raise ValueError("Prompt Component binding requires component_id or component_revision_id")
        for value, pattern, label in (
            (self.component_id, _PROMPT_COMPONENT_ID_RE, "component_id"),
            (self.component_revision_id, _PROMPT_COMPONENT_REVISION_ID_RE, "component_revision_id"),
        ):
            if value is not None and (not str(value).strip() or not pattern.fullmatch(str(value).strip())):
                raise ValueError(f"invalid Prompt Component {label}")
        return self


# Alternate names used by API/UI integrations.  Keep one canonical model so
# validation and documentation do not drift as callers move between the
# ``binding`` and ``component ref`` vocabulary.
PromptComponentBinding = SequencePromptBinding
PromptComponentRef = SequencePromptBinding


def normalize_prompt_binding(value: Any) -> dict[str, Any]:
    """Return a validated, wire-preserving Prompt Component binding map."""

    if not _is_prompt_component_binding(value):
        raise SequenceError("Prompt Component binding requires an identity reference")
    return _normalize_prompt_component_binding(_mapping(value))


_PROMPT_COMPONENT_ID_KEYS = frozenset(
    {
        "component_id",
        "componentId",
        "component_revision_id",
        "componentRevisionId",
        "revision_id",
        "revisionId",
    }
)


def _binding_identity_mapping(value: Any) -> Mapping[str, Any]:
    """Return the unwrapped identity map for equivalent binding envelopes."""

    source = _mapping(value)
    if any(key in source for key in _PROMPT_COMPONENT_ID_KEYS):
        return source
    for key in ("binding", "ref", "component_ref", "componentRef", "prompt_component", "promptComponent", "component", "value"):
        nested = source.get(key)
        if isinstance(nested, Mapping) and _is_prompt_component_binding(nested):
            merged = dict(nested)
            for outer_key, outer_value in source.items():
                if outer_key != key and outer_key not in merged:
                    merged[outer_key] = outer_value
            # Role/slot/label supplied beside the wrapper are local metadata
            # and intentionally override the nested defaults.
            for metadata_key in ("role", "role_id", "roleId", "slot", "slot_index", "slotIndex", "label"):
                if metadata_key in source:
                    merged[metadata_key] = source[metadata_key]
            return merged
    return source


def _is_prompt_component_binding(value: Any) -> bool:
    source = _mapping(value)
    if not source:
        return False
    if not any(key in source for key in _PROMPT_COMPONENT_ID_KEYS):
        # A few clients wrap the identity as ``{ref: {...}}`` or
        # ``{component: {...}}`` while carrying role/slot beside it.  Treat
        # those equivalent forms as structured bindings without normalizing
        # away the wrapper.
        for key in ("binding", "ref", "component_ref", "componentRef", "prompt_component", "promptComponent", "component", "value"):
            nested = source.get(key)
            if isinstance(nested, Mapping) and _is_prompt_component_binding(nested):
                return True
        return False
    component_id = _first(source, "component_id", "componentId", default="")
    revision_id = _first(
        source,
        "component_revision_id",
        "componentRevisionId",
        "revision_id",
        "revisionId",
        default="",
    )
    return bool(str(component_id or "").strip() or str(revision_id or "").strip())


def _normalize_prompt_component_binding(value: Mapping[str, Any]) -> dict[str, Any]:
    """Copy and validate an identity-only Prompt Component reference.

    The original key spelling and additional provenance values are preserved
    in the returned mapping.  This is important for round-tripping a browser
    draft and for retaining checksum/namespace fields that newer Prompt
    Library versions may add.  ``SequencePromptBinding`` supplies the common
    lexical/identity checks without replacing the durable mapping.
    """

    data = _copy(dict(_mapping(value)))
    try:
        if _is_prompt_component_binding(data) and not any(key in data for key in _PROMPT_COMPONENT_ID_KEYS):
            nested = next(
                (
                    data.get(key)
                    for key in ("binding", "ref", "component_ref", "componentRef", "prompt_component", "promptComponent", "component", "value")
                    if isinstance(data.get(key), Mapping) and _is_prompt_component_binding(data.get(key))
                ),
                None,
            )
            if nested is not None:
                SequencePromptBinding.model_validate(nested)
        else:
            SequencePromptBinding.model_validate(data)
    except Exception as exc:
        raise SequenceError(f"invalid Prompt Component binding: {exc}") from exc
    # Normalize only the bounded human-facing fields.  Do not inject a
    # resolved prompt or label into the stored binding; that would turn an
    # identity reference into flattened text and defeat global replacement.
    for key in ("role", "role_id", "roleId"):
        if key in data and data[key] is not None:
            data[key] = _text(data[key], 64)
    for key in ("label",):
        if key in data and data[key] is not None:
            data[key] = _text(data[key], 160)
    for key in ("namespace_path", "namespacePath"):
        if key in data and data[key] is not None:
            data[key] = _text(data[key], 512)
    return data


def _binding_field_aliases(value: Any) -> Any:
    """Map browser camelCase/legacy binding fields to model fields."""

    if not isinstance(value, Mapping):
        return value
    data = dict(value)
    aliases = {
        "variableBindings": "variable_bindings",
        "storyboard_variable_bindings": "variable_bindings",
        "storyboardVariableBindings": "variable_bindings",
        "prompt_bindings": "variable_bindings",
        "promptBindings": "variable_bindings",
        "variable_overrides": "variable_bindings",
        "variableOverrides": "variable_bindings",
        "scene_bindings": "variable_bindings",
        "sceneBindings": "variable_bindings",
        "prompt_components": "variable_bindings",
        "promptComponents": "variable_bindings",
        "prompt_component_bindings": "variable_bindings",
        "promptComponentBindings": "variable_bindings",
    }
    for alias, canonical in aliases.items():
        if alias in data and canonical not in data:
            data[canonical] = data[alias]
        data.pop(alias, None)
    return data


def normalize_variables(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize variable definitions while retaining Prompt Component refs.

    Historically a variable was always a string and mappings were treated as
    ``{default: ...}`` definitions.  Preserve that behaviour for ordinary
    definitions, but keep identity-only Prompt Component mappings intact so
    they can be resolved at compile/generate time rather than permanently
    flattened into each scene prompt.
    """

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SequenceError("variables must be an object")
    if len(value) > MAX_VARIABLES:
        raise SequenceError(f"at most {MAX_VARIABLES} variables are allowed")
    result: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        key = validate_variable_key(str(raw_key))
        if _is_prompt_component_binding(raw_value):
            result[key] = _normalize_prompt_component_binding(raw_value)
            continue
        # Template authors may store ``{default: ..., required: ...}`` while
        # runtime callers pass a plain value.  Keep only the semantic default.
        if isinstance(raw_value, Mapping):
            raw_value = raw_value.get("default", raw_value.get("value", ""))
        result[key] = _text(raw_value, MAX_TEXT_CHARS)
    return result


def _binding_inline_text(value: Any) -> str | None:
    """Extract optional resolver output or an explicitly supplied source.

    Browser requests should normally contain identity-only refs.  The inline
    source fields are accepted for local/fake adapters and migration fixtures,
    but labels are intentionally *not* treated as prompt text.
    """

    if isinstance(value, str):
        return _text(value, MAX_TEXT_CHARS)
    if isinstance(value, (tuple, list)):
        text_values = [_text(item, MAX_TEXT_CHARS) for item in value if isinstance(item, str) and item.strip()]
        return ", ".join(text_values)[:MAX_TEXT_CHARS] if text_values else None
    source = _mapping(value)
    if not source:
        return None
    for key in (
        "rendered_text",
        "resolved_text",
        "text",
        "prompt",
        "positive_prompt",
        "positive",
        "template_source",
        "content",
    ):
        candidate = source.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return _text(candidate, MAX_TEXT_CHARS)
    segments = source.get("positive_segments")
    if isinstance(segments, (list, tuple)):
        values: list[str] = []
        for segment in segments:
            segment_map = _mapping(segment)
            text = segment_map.get("template_source")
            if isinstance(text, str) and text.strip():
                values.append(_text(text, MAX_TEXT_CHARS))
        if values:
            return ", ".join(values)[:MAX_TEXT_CHARS]
    for key in ("resolved", "resolved_component", "revision", "latest_revision", "component_revision"):
        nested = source.get(key)
        nested_text = _binding_inline_text(nested)
        if nested_text:
            return nested_text
    return None


def _call_prompt_component_resolver(resolver: Any, binding: Mapping[str, Any], *, variable_name: str = "") -> Any:
    """Resolve a binding through a mapping/callable/store-style resolver."""

    if resolver is None:
        return None
    binding = _copy(dict(_binding_identity_mapping(binding)))
    component_id = str(_first(binding, "component_id", "componentId", default="") or "")
    revision_id = str(
        _first(
            binding,
            "component_revision_id",
            "componentRevisionId",
            "revision_id",
            "revisionId",
            default="",
        )
        or ""
    )
    if isinstance(resolver, Mapping):
        # Revision identity is the strongest key; component identity is a
        # useful fallback for resolvers that intentionally track latest head.
        role = _first(binding, "role", "role_id", "roleId", default=None)
        slot = _first(binding, "slot", "slot_index", "slotIndex", default=None)
        keys = [
            (component_id, revision_id, role, slot) if component_id and revision_id else (),
            (component_id, revision_id) if component_id and revision_id else (),
            revision_id,
            component_id,
            variable_name,
        ]
        for key in keys:
            if key and key in resolver:
                result = resolver[key]
                return result(binding) if callable(result) else result
        # A component entry may itself be revision keyed or a latest object.
        if component_id and component_id in resolver:
            result = resolver[component_id]
            if isinstance(result, Mapping) and revision_id and revision_id in result:
                result = result[revision_id]
            return result(binding) if callable(result) else result
        return None

    role = _first(binding, "role", "role_id", "roleId", default=None)
    slot = _first(binding, "slot", "slot_index", "slotIndex", default=None)
    label = _first(binding, "label", default=None)
    rich_args = (component_id, revision_id, role, slot, label)

    method_names = (
        "resolve_binding",
        "resolve_prompt_binding",
        "resolve_component_binding",
        "resolve_component_revision",
        "get_component_revision",
        "get_prompt_component_revision",
        "get_latest_component_revision",
        "get_latest_prompt_component_revision",
        "get_component",
        "get_prompt_component",
        "resolve_revision",
        "lookup",
        "resolve",
    )
    for name in method_names:
        method = getattr(resolver, name, None)
        if not callable(method):
            continue
        # Store adapters generally accept a revision ID, while pure semantic
        # resolvers accept the complete binding object. Try the object first
        # and then the compact identity forms for compatibility.
        attempts = [(binding,), (binding, revision_id), (binding, component_id), rich_args, (revision_id,), (component_id,)]
        if revision_id and component_id:
            attempts.append((component_id, revision_id))
        for args in attempts:
            if not args or any(arg == "" for arg in args):
                continue
            try:
                return method(*args)
            except (KeyError, LookupError):
                continue
            except TypeError:
                # Signature mismatch is expected while adapting older test
                # doubles; try the next conventional shape.
                continue

    if callable(resolver):
        attempts = [(binding,), (binding, revision_id), (binding, component_id), rich_args, (revision_id,), (component_id,)]
        if revision_id and component_id:
            attempts.append((component_id, revision_id))
        for args in attempts:
            if not args or any(arg == "" for arg in args):
                continue
            try:
                return resolver(*args)
            except (KeyError, LookupError):
                continue
            except TypeError:
                continue
    return None


def _resolve_prompt_component_text(
    value: Any,
    *,
    resolver: Any = None,
    variable_name: str = "",
    strict: bool = True,
) -> str | None:
    if not _is_prompt_component_binding(value):
        return None
    source = _binding_identity_mapping(value)
    resolved = _call_prompt_component_resolver(resolver, source, variable_name=variable_name)
    if inspect.isawaitable(resolved):
        raise SequenceError("Prompt Component resolver must be synchronous")
    text = _binding_inline_text(resolved)
    if text:
        return text
    # Inline source is a migration/fake-adapter fallback.  If a resolver was
    # provided but returned no source, do not silently fall back to a stale
    # browser expansion; identity-only values remain fail-closed.
    if resolver is None:
        text = _binding_inline_text(source)
    if text:
        return text
    if strict:
        revision_id = _first(source, "component_revision_id", "componentRevisionId", "revision_id", "revisionId", default="")
        component_id = _first(source, "component_id", "componentId", default="")
        identity = str(revision_id or component_id or "component")
        raise SequenceError(f"Prompt Component binding cannot be resolved: {identity}")
    return None


def resolve_prompt_component_binding(
    value: Any,
    *,
    resolver: Any = None,
    variable_name: str = "",
    strict: bool = True,
) -> str | None:
    """Resolve one Prompt Component binding without mutating its identity."""

    return _resolve_prompt_component_text(
        value,
        resolver=resolver,
        variable_name=variable_name,
        strict=strict,
    )


def render_variables(
    value: Any,
    variables: Mapping[str, Any] | None = None,
    *,
    strict: bool = True,
    binding_resolver: Any = None,
    resolver: Any = None,
    component_resolver: Any = None,
    prompt_component_resolver: Any = None,
    preserve_bindings: bool = False,
) -> Any:
    """Render ``{{key}}`` references recursively.

    ``strict=False`` is useful while a template is being edited.  Generation
    and template instantiation use the default strict mode so unresolved
    placeholders cannot silently enter an immutable Run manifest.  Structured
    Prompt Component refs are resolved only when a resolver is available (or
    when a local adapter supplied an explicit source field); their identity
    mapping is never mutated.  ``preserve_bindings`` is used by template
    instantiation to keep global references live for a later compile.
    """

    values = normalize_variables(variables)
    active_resolver = (
        binding_resolver
        if binding_resolver is not None
        else resolver
        if resolver is not None
        else component_resolver
        if component_resolver is not None
        else prompt_component_resolver
    )

    def replace(text: str, stack: tuple[str, ...] = ()) -> str:
        def repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in values:
                if strict:
                    raise SequenceError(f"missing template variable: {key}")
                return match.group(0)
            if key in stack:
                if strict:
                    raise SequenceError(f"cyclic template variable: {key}")
                return match.group(0)
            raw = values[key]
            if _is_prompt_component_binding(raw):
                if preserve_bindings:
                    return match.group(0)
                resolved = _resolve_prompt_component_text(
                    raw,
                    resolver=active_resolver,
                    variable_name=key,
                    strict=strict,
                )
                if resolved is None:
                    return match.group(0)
                return replace(resolved, (*stack, key)) if _VARIABLE_RE.search(resolved) else resolved
            replacement = str(raw)
            return replace(replacement, (*stack, key)) if _VARIABLE_RE.search(replacement) else replacement

        return _VARIABLE_RE.sub(repl, text)

    if isinstance(value, str):
        return replace(value)
    if _is_prompt_component_binding(value):
        # A binding is durable metadata, not a prompt template.  Preserve all
        # identity/provenance fields when rendering a containing item.
        return _copy(dict(_mapping(value)))
    if isinstance(value, Mapping):
        return {
            str(key): render_variables(
                child,
                values,
                strict=strict,
                binding_resolver=active_resolver,
                preserve_bindings=preserve_bindings,
            )
            for key, child in value.items()
        }
    if isinstance(value, tuple):
        return tuple(
            render_variables(
                child,
                values,
                strict=strict,
                binding_resolver=active_resolver,
                preserve_bindings=preserve_bindings,
            )
            for child in value
        )
    if isinstance(value, list):
        return [
            render_variables(
                child,
                values,
                strict=strict,
                binding_resolver=active_resolver,
                preserve_bindings=preserve_bindings,
            )
            for child in value
        ]
    return value


class SequenceOutput(BaseModel):
    """One immutable output version kept on a sequence item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_version_id: str = Field(min_length=1, max_length=200)
    run_id: str = Field(min_length=1, max_length=200)
    asset_id: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)


# Run statuses after which a canonical Run receipt no longer changes.  These
# mirror the literal sets used when deriving the Sequence status in
# ``_commit_items``.
TERMINAL_SUCCESS_RUN_STATUSES = frozenset({"succeeded", "completed"})
TERMINAL_FAILURE_RUN_STATUSES = frozenset({"failed", "error", "cancelled", "quarantined"})


class SequenceRun(BaseModel):
    """Immutable execution projection for one sequence item generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    item_id: str
    ordinal: int = Field(ge=1, le=MAX_SEQUENCE_ITEMS)
    request: SceneRunRequest
    request_digest: str = ""
    status: str = "queued"
    outputs: tuple[SequenceOutput, ...] = ()
    regeneration_of_run_id: str | None = None
    parent_output_version_ids: tuple[str, ...] = ()
    # The Sequence request remains the authored/source layer.  PostgreSQL
    # Run receipts may contain a later canonical prompt/settings projection
    # after Preset/LoRA/provider preparation; keep that projection beside the
    # source request so readers can report what was actually queued without
    # rewriting the authored Storyboard input.
    canonical_prompt: str | None = Field(default=None, max_length=100_000)
    canonical_negative_prompt: str | None = Field(default=None, max_length=100_000)
    canonical_generation_settings: dict[str, Any] | None = None
    canonical_image_selection: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=_now)

    @property
    def latest_output(self) -> SequenceOutput | None:
        return self.outputs[-1] if self.outputs else None


def _run_is_settled(run: "SequenceRun") -> bool:
    """Whether reconciling ``run`` against its receipt can no longer change it.

    A failed Run is final.  A succeeded Run is final once its outputs are
    projected; a success without outputs is still reconciled so a lagging
    output projection can land.
    """

    status = str(run.status).lower()
    if status in TERMINAL_FAILURE_RUN_STATUSES:
        return True
    return status in TERMINAL_SUCCESS_RUN_STATUSES and bool(run.outputs)


class SequenceItem(BaseModel):
    """Editable item with a durable opaque identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str
    ordinal: int = Field(ge=1, le=MAX_SEQUENCE_ITEMS)
    title: str = Field(default="", max_length=120)
    description: str = Field(default="", max_length=1200)
    visual_prompt: str = Field(default="", max_length=100_000)
    negative_prompt: str = Field(default="", max_length=100_000)
    speaker: str = Field(default="", max_length=160)
    dialogue: str = Field(default="", max_length=2000)
    placement: str = Field(default="bottom", max_length=32)
    presets: dict[str, Any] = Field(default_factory=dict)
    overrides: dict[str, Any] = Field(default_factory=dict)
    # Identity-only Prompt Component refs scoped to this scene.  ``bindings``
    # is retained as a compatibility spelling used by early Storyboard
    # clients; both maps are resolved over the Sequence-level maps at compile
    # time and are never flattened into ``visual_prompt``.
    variable_bindings: dict[str, Any] = Field(default_factory=dict)
    bindings: dict[str, Any] = Field(default_factory=dict)
    runs: tuple[SequenceRun, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def binding_field_aliases(cls, value: Any) -> Any:
        return _binding_field_aliases(value)

    @field_validator("item_id")
    @classmethod
    def valid_item_id(cls, value: str) -> str:
        if not _ITEM_ID_RE.fullmatch(str(value)):
            raise ValueError("sequence item IDs must use the sqi_ prefix")
        return str(value)

    @field_validator("title", "description", "visual_prompt", "negative_prompt", "speaker", "dialogue", "placement")
    @classmethod
    def trim_text(cls, value: str) -> str:
        return str(value or "").strip()

    @field_validator("presets", "overrides", mode="before")
    @classmethod
    def semantic_controls(cls, value: Any) -> dict[str, Any]:
        return _storyboard_overrides(value)

    @field_validator("variable_bindings", "bindings", mode="before")
    @classmethod
    def prompt_bindings(cls, value: Any) -> dict[str, Any]:
        return normalize_variables(value)

    @property
    def latest_run(self) -> SequenceRun | None:
        return self.runs[-1] if self.runs else None

    @property
    def outputs(self) -> tuple[SequenceOutput, ...]:
        return tuple(output for run in self.runs for output in run.outputs)

    def as_story_scene(self) -> StoryScene:
        # Legacy StoryScene caps ordinal at 12 because old Situation records
        # were limited to twelve scenes. Sequence deliberately supports up to
        # 128 ordered items, so construct the already-normalized semantic
        # object without reapplying the legacy ordinal bound here.
        return StoryScene.model_construct(
            ordinal=self.ordinal,
            title=self.title or f"Scene {self.ordinal}",
            description=self.description or self.visual_prompt or self.title or f"Scene {self.ordinal}",
            visual_prompt=self.visual_prompt or self.description or self.title or f"Scene {self.ordinal}",
            negative_prompt=self.negative_prompt,
            speaker=self.speaker,
            dialogue=self.dialogue or "(no dialogue)",
            placement=self.placement if self.placement in {"bottom", "top", "center"} else "bottom",
        )


class SequenceSnapshot(BaseModel):
    """A Scenario-backed ordered sequence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    scenario_id: str | None = None
    character_id: str | None = None
    character: dict[str, Any] = Field(default_factory=dict)
    title: str = Field(default="", max_length=120)
    summary: str = Field(default="", max_length=600)
    image_model_selection_id: str = Field(min_length=1, max_length=200)
    status: str = "draft"
    archived_at: datetime | None = None
    common_presets: dict[str, Any] = Field(default_factory=dict)
    common_overrides: dict[str, Any] = Field(default_factory=dict)
    # Generic additive lineage envelope.  Feature-specific metadata lives
    # under a namespaced key (for example ``storyboard_planner`` or
    # ``variation``) so independent planners can coexist without replacing
    # one another's history.
    provenance: dict[str, Any] = Field(default_factory=dict)
    # String values remain fully backward compatible.  Structured values are
    # identity-only Prompt Component bindings and are deliberately retained
    # as mappings until compile/generate time.
    variables: dict[str, Any] = Field(default_factory=dict)
    variable_bindings: dict[str, Any] = Field(default_factory=dict)
    bindings: dict[str, Any] = Field(default_factory=dict)
    items: tuple[SequenceItem, ...] = Field(min_length=1, max_length=MAX_SEQUENCE_ITEMS)
    revision: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="before")
    @classmethod
    def binding_field_aliases(cls, value: Any) -> Any:
        return _binding_field_aliases(value)

    @field_validator("id")
    @classmethod
    def valid_sequence_id(cls, value: str) -> str:
        if not _SEQUENCE_ID_RE.fullmatch(str(value)):
            raise ValueError("sequence IDs must use the seq_ prefix")
        return str(value)

    @field_validator("common_presets", "common_overrides", mode="before")
    @classmethod
    def controls(cls, value: Any) -> dict[str, Any]:
        return _safe_dict(value)

    @field_validator("provenance", mode="before")
    @classmethod
    def provenance_metadata(cls, value: Any) -> dict[str, Any]:
        return _safe_provenance(value)

    @field_validator("variables", mode="before")
    @classmethod
    def variable_values(cls, value: Any) -> dict[str, Any]:
        return normalize_variables(value)

    @field_validator("variable_bindings", "bindings", mode="before")
    @classmethod
    def prompt_bindings(cls, value: Any) -> dict[str, Any]:
        return normalize_variables(value)

    @model_validator(mode="after")
    def ordinals_are_ordered(self) -> "SequenceSnapshot":
        if tuple(item.ordinal for item in self.items) != tuple(range(1, len(self.items) + 1)):
            raise ValueError("sequence item ordinals must be sequential")
        ids = [item.item_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("sequence item IDs must be unique")
        return self


class SequenceTemplate(BaseModel):
    """Reusable sequence definition independent of a Scenario run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str = Field(min_length=1, max_length=120)
    summary: str = Field(default="", max_length=600)
    source_sequence_id: str | None = None
    image_model_selection_id: str = ""
    character: dict[str, Any] = Field(default_factory=dict)
    common_presets: dict[str, Any] = Field(default_factory=dict)
    common_overrides: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    variables: dict[str, Any] = Field(default_factory=dict)
    variable_bindings: dict[str, Any] = Field(default_factory=dict)
    bindings: dict[str, Any] = Field(default_factory=dict)
    items: tuple[SequenceItem, ...] = Field(min_length=1, max_length=MAX_SEQUENCE_ITEMS)
    revision: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="before")
    @classmethod
    def binding_field_aliases(cls, value: Any) -> Any:
        return _binding_field_aliases(value)

    @field_validator("id")
    @classmethod
    def valid_template_id(cls, value: str) -> str:
        if not _TEMPLATE_ID_RE.fullmatch(str(value)):
            raise ValueError("template IDs must use the sqt_ prefix")
        return str(value)

    @field_validator("variables", mode="before")
    @classmethod
    def variable_values(cls, value: Any) -> dict[str, Any]:
        return normalize_variables(value)

    @field_validator("variable_bindings", "bindings", mode="before")
    @classmethod
    def prompt_bindings(cls, value: Any) -> dict[str, Any]:
        return normalize_variables(value)

    @field_validator("common_presets", "common_overrides", mode="before")
    @classmethod
    def controls(cls, value: Any) -> dict[str, Any]:
        return _safe_dict(value)

    @field_validator("provenance", mode="before")
    @classmethod
    def provenance_metadata(cls, value: Any) -> dict[str, Any]:
        return _safe_provenance(value)

    @model_validator(mode="after")
    def ordinals_are_ordered(self) -> "SequenceTemplate":
        if tuple(item.ordinal for item in self.items) != tuple(range(1, len(self.items) + 1)):
            raise ValueError("template item ordinals must be sequential")
        return self


def normalize_sequence(value: Any) -> SequenceSnapshot:
    """Validate the canonical Sequence snapshot without legacy projection."""

    if isinstance(value, SequenceSnapshot):
        return value.model_copy(deep=True)
    if not isinstance(value, Mapping):
        raise SequenceError("sequence must be a canonical object")
    try:
        source = dict(value)
        raw_items = source.get("items")
        if isinstance(raw_items, (list, tuple)):
            # The create wire contract may omit display ordinals; the
            # canonical ordered item list is the sole source for assigning
            # them. Legacy ordinal/index/position fields are still rejected by
            # the strict item model.
            source["items"] = [
                {**dict(item), "ordinal": index + 1} if isinstance(item, Mapping) else item
                for index, item in enumerate(raw_items)
            ]
        sequence = SequenceSnapshot.model_validate(source)
        if sequence.status == "completed" and not any(item.runs for item in sequence.items):
            return sequence.model_copy(update={"status": "draft"}, deep=True)
        return sequence
    except (TypeError, ValueError) as exc:
        raise SequenceError(f"invalid canonical sequence: {exc}") from exc


def sequence_story(value: SequenceSnapshot | Mapping[str, Any]) -> dict[str, Any]:
    """Project sequence items to the existing Scenario Story contract."""

    sequence = normalize_sequence(value)
    return {
        "title": sequence.title or "Sequence",
        "summary": sequence.summary,
        "scenes": [item.as_story_scene().model_dump(mode="json") for item in sequence.items],
    }


class SequenceRunQueueHook(Protocol):
    def __call__(self, request: SceneRunRequest) -> Any: ...


class SequenceSelectionResolver(Protocol):
    def resolve(self, selection_id: str) -> Any: ...


@dataclass
class InMemorySequenceStore:
    """Small durable-adapter seam used by tests and local rehearsal."""

    sequences: dict[str, SequenceSnapshot] = field(default_factory=dict)
    templates: dict[str, SequenceTemplate] = field(default_factory=dict)
    # Request-only receipt; PostgreSQL keeps the same data in a server-owned
    # Canvas revision envelope.  It is intentionally not part of
    # ``SequenceSnapshot`` and therefore never reaches the public DTO.
    creation_receipts: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Template receipts use a separate namespace so reusing a browser key on
    # a different entry point never aliases a Sequence create receipt.
    template_creation_receipts: dict[str, tuple[str, str]] = field(default_factory=dict)
    template_instantiation_receipts: dict[str, tuple[str, str]] = field(default_factory=dict)

    def save_sequence(self, sequence: SequenceSnapshot) -> SequenceSnapshot:
        canonical = normalize_sequence(sequence)
        self.sequences[canonical.id] = canonical.model_copy(deep=True)
        return canonical.model_copy(deep=True)

    save = save_sequence

    def get_sequence(self, sequence_id: str) -> SequenceSnapshot | None:
        value = self.sequences.get(str(sequence_id))
        return value.model_copy(deep=True) if value else None

    get = get_sequence

    def list_sequences(self) -> list[SequenceSnapshot]:
        return [value.model_copy(deep=True) for value in self.sequences.values()]

    def save_template(self, template: SequenceTemplate) -> SequenceTemplate:
        self.templates[template.id] = template.model_copy(deep=True)
        return template.model_copy(deep=True)

    def get_template(self, template_id: str) -> SequenceTemplate | None:
        value = self.templates.get(str(template_id))
        return value.model_copy(deep=True) if value else None

    def list_templates(self) -> list[SequenceTemplate]:
        return [value.model_copy(deep=True) for value in self.templates.values()]


def _output_records(result: Mapping[str, Any] | None, request: SceneRunRequest) -> tuple[SequenceOutput, ...]:
    if not isinstance(result, Mapping):
        return ()
    raw_outputs = result.get("outputs")
    output_asset_ids = result.get("output_asset_ids")
    if not isinstance(output_asset_ids, (list, tuple)):
        output_asset_ids = ()
    if not isinstance(raw_outputs, (list, tuple)):
        ids = result.get("output_version_ids")
        if isinstance(ids, (list, tuple)):
            raw_outputs = [
                {
                    "output_version_id": item,
                    **({"asset_id": output_asset_ids[index]} if index < len(output_asset_ids) and output_asset_ids[index] else {}),
                }
                for index, item in enumerate(ids)
            ]
        elif result.get("output_version_id"):
            raw_outputs = [{
                "output_version_id": result.get("output_version_id"),
                **({"asset_id": output_asset_ids[0]} if output_asset_ids and output_asset_ids[0] else {}),
            }]
        else:
            raw_outputs = []
    outputs: list[SequenceOutput] = []
    for raw in raw_outputs:
        if isinstance(raw, str):
            raw = {"output_version_id": raw}
        if not isinstance(raw, Mapping):
            continue
        output_id = raw.get("output_version_id") or raw.get("outputVersionId") or raw.get("id")
        if not output_id:
            continue
        outputs.append(
            SequenceOutput(
                output_version_id=str(output_id),
                run_id=str(raw.get("run_id") or raw.get("runId") or result.get("run_id") or request.run_id),
                asset_id=str(raw.get("asset_id") or raw.get("assetId")) if raw.get("asset_id") or raw.get("assetId") else None,
                metadata=_safe_dict(raw.get("metadata")),
            )
        )
    return tuple(outputs)


def _scene_request_payload(request: SceneRunRequest) -> dict[str, Any]:
    """Return the one canonical semantic payload used for replay."""

    payload = request.to_request_dict()
    payload.pop("run_id", None)
    return payload


def _scene_request_digest(request: SceneRunRequest) -> str:
    """Hash the canonical semantic request exactly."""

    payload = _scene_request_payload(request)
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _scene_request_digest_matches(
    stored_digest: str,
    request: SceneRunRequest,
) -> bool:
    """Match only the canonical semantic digest for one replay."""

    return stored_digest == _scene_request_digest(request)


def _outputs_semantically_equal(left: tuple[SequenceOutput, ...], right: tuple[SequenceOutput, ...]) -> bool:
    """Compare output receipts without treating projection timestamps as data."""

    def key(output: SequenceOutput) -> tuple[Any, ...]:
        return (output.output_version_id, output.run_id, output.asset_id, output.metadata)

    return tuple(key(output) for output in left) == tuple(key(output) for output in right)


def _item_reference_asset_ids(item: SequenceItem) -> tuple[str, ...]:
    explicit = tuple(str(value) for value in (item.overrides.get("reference_asset_ids") or ()))
    typed: list[str] = []
    for binding in item.overrides.get("storyboard_reference_bindings") or ():
        if not isinstance(binding, Mapping):
            continue
        if binding.get("source_type") == "asset" and binding.get("source_id"):
            typed.append(str(binding["source_id"]))
        elif binding.get("source_type") == "output_version" and binding.get("asset_id"):
            typed.append(str(binding["asset_id"]))
    return tuple(dict.fromkeys((*explicit, *typed)))


def _sequence_error_from_model_unavailable(exc: ModelUnavailableError) -> SequenceError:
    issue = exc.issues[0] if exc.issues else None
    message = str(getattr(issue, "message", "") or (issue.get("message") if isinstance(issue, Mapping) else "") or str(exc) or "画像モデルは利用できません。")
    error = SequenceError(message)
    setattr(error, "code", str(getattr(issue, "code", "") or (issue.get("code") if isinstance(issue, Mapping) else "") or "model_unavailable"))
    setattr(error, "action", str(getattr(issue, "action", "") or (issue.get("action") if isinstance(issue, Mapping) else "") or ""))
    setattr(error, "retryable", bool(getattr(issue, "retryable", False) if issue is not None and not isinstance(issue, Mapping) else (issue.get("retryable", False) if isinstance(issue, Mapping) else False)))
    return error


def _resolve_parent_output_lineage(runs: tuple[SequenceRun, ...]) -> tuple[SequenceRun, ...]:
    """Restore regeneration lineage from the parent Run in the same item.

    Discovery may reattach a regeneration child before its parent (the
    Run store lists newest first, and a parent can also arrive in a
    later refresh than its child).  ``parent_output_version_ids`` must
    name the parent Run's outputs no matter which of them was projected
    first, so resolve the field from the sibling Runs present in the
    item instead of freezing whatever was known when the child was
    first attached.  Runs whose parent is absent keep their stored
    value.
    """

    outputs_by_run_id = {
        run.run_id: tuple(output.output_version_id for output in run.outputs)
        for run in runs
    }
    resolved: list[SequenceRun] = []
    for run in runs:
        parent_id = run.regeneration_of_run_id
        if parent_id and parent_id in outputs_by_run_id:
            expected = outputs_by_run_id[parent_id]
            if run.parent_output_version_ids != expected:
                run = run.model_copy(update={"parent_output_version_ids": expected}, deep=True)
        resolved.append(run)
    return tuple(resolved)


class SequenceService:
    """Ordered sequence orchestration backed by existing Scenario requests."""

    def __init__(
        self,
        *,
        store: InMemorySequenceStore | None = None,
        selection_resolver: SequenceSelectionResolver | Mapping[str, Any] | None = None,
        catalog: Any = None,
        run_queue_hook: SequenceRunQueueHook | None = None,
        async_run_queue_hook: Callable[[SceneRunRequest], Any] | None = None,
        async_selection_resolver: Callable[[str], Any] | None = None,
        async_run_reconcile_hook: Callable[[str], Any] | None = None,
        async_run_discovery_hook: Callable[[str], Any] | None = None,
        prompt_component_resolver: Any = None,
        component_resolver: Any = None,
        binding_resolver: Any = None,
        async_prompt_component_resolver: Any = None,
    ) -> None:
        self.store = store or InMemorySequenceStore()
        self.selection_resolver = selection_resolver if selection_resolver is not None else catalog
        self.run_queue_hook = run_queue_hook
        # Production adapters can provide an async queue boundary without
        # changing the synchronous fake/domain API used by local callers.
        self.async_run_queue_hook = async_run_queue_hook
        self.async_selection_resolver = async_selection_resolver
        self.async_run_reconcile_hook = async_run_reconcile_hook
        self.async_run_discovery_hook = async_run_discovery_hook
        # Prompt Component resolution is an optional seam.  Production
        # adapters can inject the scoped Prompt Library store while tests and
        # local callers may provide a mapping/callable.  Accept the three
        # common spellings to keep the migration boundary source-compatible.
        self.prompt_component_resolver = (
            prompt_component_resolver
            if prompt_component_resolver is not None
            else component_resolver
            if component_resolver is not None
            else binding_resolver
        )
        self.async_prompt_component_resolver = async_prompt_component_resolver

    @property
    def component_resolver(self) -> Any:
        """Compatibility alias for the Prompt Component resolver seam."""

        return self.prompt_component_resolver

    @component_resolver.setter
    def component_resolver(self, value: Any) -> None:
        self.prompt_component_resolver = value

    @property
    def binding_resolver(self) -> Any:
        return self.prompt_component_resolver

    @binding_resolver.setter
    def binding_resolver(self, value: Any) -> None:
        self.prompt_component_resolver = value

    def _variable_values(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        variables: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge global, scene, and one-shot variable/binding maps.

        Global Sequence values are the base.  Explicit ``variable_bindings`` /
        ``bindings`` maps then provide the structured contract, and a scene's
        override map wins for that scene only.  Runtime values remain the
        final layer for existing Generate callers.  Every layer is copied;
        updating a global binding therefore changes all scenes on their next
        compile without mutating any scene prompt or override mapping.
        """

        result = normalize_variables(sequence.variables)
        for layer in (
            sequence.variable_bindings,
            sequence.bindings,
            _variable_bindings_from_controls(sequence.common_overrides),
            item.variable_bindings,
            item.bindings,
            _variable_bindings_from_controls(item.overrides),
            normalize_variables(variables),
        ):
            if isinstance(layer, Mapping):
                result.update(normalize_variables(layer))
        return result

    def resolve_variables(
        self,
        sequence_id: str,
        item_id: str,
        *,
        variables: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the non-mutating effective variable map for one scene."""

        sequence = self._require(sequence_id)
        item = self._item(sequence, item_id)
        return self._variable_values(sequence, item, variables)

    # Compatibility names used by early Storyboard clients.
    resolve_bindings = resolve_variables
    effective_variables = resolve_variables

    def compile_item(
        self,
        sequence_id: str,
        item_id: str,
        *,
        variables: Mapping[str, Any] | None = None,
        binding_resolver: Any = None,
    ) -> SequenceItem:
        """Compile one scene without persisting or flattening its draft.

        The returned item is a transient provider-facing projection.  The
        stored Sequence still contains the original placeholder text and
        identity-only binding maps, allowing a later global swap to affect
        every scene while retaining scene-local overrides.
        """

        sequence = self._require(sequence_id)
        item = self._item(sequence, item_id)
        values = self._variable_values(sequence, item, variables)
        return SequenceItem.model_validate(
            render_variables(
                item.model_dump(mode="python"),
                values,
                binding_resolver=(binding_resolver if binding_resolver is not None else self.prompt_component_resolver),
            )
        )

    compile_scene = compile_item

    def compile_sequence(
        self,
        sequence_id: str,
        *,
        variables: Mapping[str, Any] | None = None,
        binding_resolver: Any = None,
    ) -> tuple[SequenceItem, ...]:
        """Compile all scene projections using one global binding snapshot."""

        sequence = self._require(sequence_id)
        resolver = binding_resolver if binding_resolver is not None else self.prompt_component_resolver
        return tuple(
            SequenceItem.model_validate(
                render_variables(
                    item.model_dump(mode="python"),
                    self._variable_values(sequence, item, variables),
                    binding_resolver=resolver,
                )
            )
            for item in sequence.items
        )

    async def _variable_values_async(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        variables: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve structured bindings on the caller's async event loop.

        The normal Sequence domain API is synchronous, while the PostgreSQL
        facade may expose an async Prompt Library store.  Resolve each binding
        once into a transient value map before recursive rendering; the
        persisted Sequence remains identity-only and therefore still supports
        global replacement and scene-local overrides.
        """

        values = self._variable_values(sequence, item, variables)
        resolver = (
            self.async_prompt_component_resolver
            if self.async_prompt_component_resolver is not None
            else self.prompt_component_resolver
        )
        if resolver is None:
            # Keep inline fake/migration source support and fail closed for an
            # identity-only binding during the subsequent render step.
            return values
        for key, raw in tuple(values.items()):
            if not _is_prompt_component_binding(raw):
                continue
            resolved = _call_prompt_component_resolver(resolver, _mapping(raw), variable_name=key)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            text = _binding_inline_text(resolved)
            if not text and self.prompt_component_resolver is None and self.async_prompt_component_resolver is None:
                text = _binding_inline_text(raw)
            if text:
                values[key] = text
        return values

    @staticmethod
    def _storyboard_human_fields(
        sequence: SequenceSnapshot,
        item: SequenceItem,
    ) -> set[str]:
        """Return only explicitly marked human-owned scene fields."""

        result: set[str] = set()
        provenance = _mapping(sequence.provenance)
        raw_entries = _mapping(provenance.get("human_edits"))
        entry = _mapping(raw_entries.get(item.item_id))
        fields = entry.get("fields", ())
        if isinstance(fields, (list, tuple)):
            result.update(str(field) for field in fields if isinstance(field, str))
        raw_envelope = _mapping(item.overrides.get(_STORYBOARD_SCENE_ENVELOPE_KEY))
        envelope_human = _mapping(raw_envelope.get("human_edits"))
        envelope_fields = envelope_human.get("fields", ())
        if isinstance(envelope_fields, (list, tuple)):
            result.update(str(field) for field in envelope_fields if isinstance(field, str))
        return result

    @staticmethod
    def _storyboard_run_character(
        sequence: SequenceSnapshot,
        item: SequenceItem,
    ) -> dict[str, Any]:
        """採用済みの未登録主体の共通条件をRunだけへ投影する。"""

        character = _copy(sequence.character)
        # 現在の手動素材と登録identityを古い計画で補完しない。
        global_edits = _mapping(
            _mapping(sequence.provenance.get("human_edits")).get("__global__")
        )
        fields = global_edits.get("fields", ())
        if character or sequence.character_id or (
            isinstance(fields, (list, tuple))
            and {"character", "character_id"}.intersection(fields)
        ):
            return character
        # automation/variationで既に組み立てた共通条件は二重適用しない。
        if SequenceService._variation_common_execution(sequence, item):
            return character
        stored = _stored_storyboard_scene(item.overrides)
        if stored is None:
            return character
        context = _mapping(stored[0].get("context"))
        if context.get("character_id") or context.get("identity_component_refs"):
            return character
        positive = []
        for field in ("base_positive", "invariant_outfit", "global_style", "quality_constraints"):
            value = str(context.get(field) or "").strip()
            if value and value not in positive:
                positive.append(value)
        negative = str(context.get("base_negative") or "").strip()
        if positive:
            character["positive_prompt"] = ", ".join(positive)
        if negative:
            character["negative_prompt"] = negative
        return character

    def _storyboard_scene(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        rendered_item: SequenceItem,
    ) -> StoryScene | None:
        """Recompile a stored typed Storyboard delta for one Run."""

        stored = _stored_storyboard_scene(item.overrides)
        if stored is None:
            return None
        envelope, typed_delta = stored
        identity = _mapping(envelope.get("identity"))
        for key in ("storyboard_id",):
            if identity.get(key) not in (None, "", sequence.id):
                raise SequenceError("storyboard scene envelope identity does not match the Sequence")
        for key in ("item_id",):
            if identity.get(key) not in (None, "", item.item_id):
                raise SequenceError("storyboard scene envelope identity does not match the Sequence item")
        if typed_delta.item_id not in (None, "", item.item_id):
            raise SequenceError("storyboard scene envelope delta item_id does not match the Sequence item")

        from .storyboard_planner import compile_storyboard_scene

        compiled = compile_storyboard_scene(typed_delta)
        human_fields = self._storyboard_human_fields(sequence, item)
        scene = rendered_item.as_story_scene()
        updates: dict[str, Any] = {
            "title": rendered_item.title if "title" in human_fields else compiled["title"],
            "description": rendered_item.description if "description" in human_fields else compiled["description"],
            "visual_prompt": rendered_item.visual_prompt if "visual_prompt" in human_fields else compiled["visual_prompt"],
            "negative_prompt": rendered_item.negative_prompt if "negative_prompt" in human_fields else compiled["negative_prompt"],
            "speaker": rendered_item.speaker if "speaker" in human_fields else compiled["speaker"],
            "dialogue": rendered_item.dialogue if "dialogue" in human_fields else compiled["dialogue"],
            "placement": rendered_item.placement if "placement" in human_fields else compiled["placement"],
        }
        return scene.model_copy(update=updates)

    @staticmethod
    def _variation_common_execution(
        sequence: SequenceSnapshot,
        item: SequenceItem,
    ) -> dict[str, Any]:
        """Select the persisted typed common/base/fragment envelope."""

        item_provenance = _mapping(item.overrides.get(_VARIATION_FRAME_PROVENANCE_KEY))
        variation = _mapping(sequence.provenance.get("variation"))
        shared = _mapping(variation.get("shared_revisions"))
        for source in (
            item_provenance,
            variation,
            shared,
        ):
            candidate = _first(
                source,
                "common_execution",
                "commonExecution",
                "common_execution_envelope",
                "commonExecutionEnvelope",
                default=None,
            )
            if candidate not in (None, "", {}, ()):
                return _normalize_variation_common_execution(candidate)
        direct: dict[str, Any] = {}
        for source in (item_provenance, variation, shared):
            for key in (
                "base_positive_prompt",
                "basePositivePrompt",
                "base_negative_prompt",
                "baseNegativePrompt",
                "fragment_positive_prompt",
                "fragmentPositivePrompt",
                "fragment_negative_prompt",
                "fragmentNegativePrompt",
                "fragment_contribution",
                "fragmentContribution",
                "pinned_fragment_revisions",
                "pinnedFragmentRevisions",
                "fragment_revision_pins",
                "fragmentRevisionPins",
                "fragment_revisions",
                "fragmentRevisions",
                "prompt_fragment_provenance",
                "promptFragmentProvenance",
                "shared_revision_pins",
                "sharedRevisionPins",
            ):
                if key not in direct and key in source:
                    direct[key] = source[key]
        return _normalize_variation_common_execution(direct) if direct else {}

    @staticmethod
    def _variation_prompt_profile(common_execution: Mapping[str, Any]) -> Any:
        if not common_execution.get("prompt_profile_rules_enabled"):
            return None
        from .prompt_profiles import PROMPT_PROFILES

        profile = PROMPT_PROFILES.get(str(common_execution.get("prompt_profile_id") or ""))
        if profile is None or profile.profile_version != common_execution.get("prompt_profile_version"):
            raise SequenceError("variation prompt profile is unavailable")
        return profile

    @staticmethod
    def _variation_renderer_target(selection: ImageSelectionSnapshot, frame: CompiledPromptFrame | None) -> str:
        structured = frame.structured if frame is not None else None
        target = str(getattr(structured, "renderer_target", "") or "").strip().casefold().replace("-", "_")
        provider = str(getattr(selection, "provider_id", "") or "").strip().casefold().replace("-", "_")
        executor = str(getattr(selection, "executor_kind", "") or "").strip().casefold().replace("-", "_")
        # The resolved selection owns the wire dialect.  A persisted frame
        # target is only a compatibility hint and must not make a server-owned
        # Comfy selection emit NovelAI/plain syntax.
        if executor in {"comfy", "comfyui"}:
            return "stable_diffusion"
        if provider == "novelai" or provider.startswith("nai"):
            return "novelai"
        if target in {"stable_diffusion", "novelai"}:
            return target
        return "plain"

    @staticmethod
    def _variation_frame_candidate(value: Any) -> CompiledPromptFrame | None:
        source = _mapping(value)
        candidates: list[Any] = []
        for key in ("compiled_frame",):
            if key in source:
                candidates.append(source[key])
        if "structured" in source and "frame_id" in source:
            # Early Sequence projections retained the typed structured plan
            # without the optional frame-local aliases.  Materialize the
            # bounded defaults here so the same server-owned typed boundary
            # can consume both rollout shapes.
            candidates.append({
                **source,
                "source_order": source.get("source_order", int(source.get("frame_index", 0)) + 1),
                "pose_frame_checksum": source.get("pose_frame_checksum", ""),
                "common_positive_atoms": source.get("common_positive_atoms", ()),
                "common_negative_atoms": source.get("common_negative_atoms", ()),
                "slot_overrides": source.get("slot_overrides", ()),
                "placements": source.get("placements", ()),
                "shared_revision_pins": source.get("shared_revision_pins", ()),
            })
        for candidate in candidates:
            try:
                if isinstance(candidate, CompiledPromptFrame):
                    return candidate
                if isinstance(candidate, Mapping):
                    return _canonical_variation_frame(candidate)
            except (TypeError, ValueError):
                raise SequenceError("variation frame structured envelope is invalid") from None
        return None

    def _variation_frame_for_item(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
    ) -> CompiledPromptFrame | None:
        provenance = _mapping(item.overrides.get(_VARIATION_FRAME_PROVENANCE_KEY))
        variation = _mapping(sequence.provenance.get("variation"))
        raw_frame_sets: list[Any] = []
        shared_revisions = _mapping(variation.get("shared_revisions"))
        for source in (shared_revisions, variation):
            raw_frames = _first(source, "frames", "pose_frames", "frame_provenance", default=())
            if isinstance(raw_frames, Mapping):
                raw_frames = tuple(raw_frames.values())
            if isinstance(raw_frames, (list, tuple)) and raw_frames:
                raw_frame_sets.append(raw_frames)
        expected_id = _first(provenance, "frame_id", "pose_frame_id", default=None)
        expected_index = _first(provenance, "frame_index", "pose_frame_index", default=None)
        expected_checksum = _first(provenance, "pose_frame_checksum", default=None)
        if raw_frame_sets and expected_id in (None, "") and expected_index is None:
            raise SequenceError("variation frame identity is missing")
        for raw_frames in raw_frame_sets:
            for raw_frame in raw_frames:
                frame_source = _mapping(raw_frame)
                raw_id = _first(frame_source, "frame_id", "pose_frame_id", default=None)
                raw_index = _first(frame_source, "frame_index", "pose_frame_index", default=None)
                raw_checksum = _first(frame_source, "pose_frame_checksum", default=None)
                if expected_id not in (None, "") and raw_id not in (None, expected_id):
                    continue
                if expected_index is not None and raw_index not in (None, expected_index):
                    continue
                if expected_checksum not in (None, "") and raw_checksum not in (None, expected_checksum):
                    continue
                frame = self._variation_frame_candidate(frame_source)
                if frame is not None:
                    if expected_checksum not in (None, "") and frame.pose_frame_checksum != expected_checksum:
                        raise SequenceError("variation frame checksum does not match its typed envelope")
                    return frame
        # A legacy Sequence may only have an item-local frame envelope.  A
        # durable Sequence-level projection is authoritative when both exist,
        # so browser edits cannot replace the server-compiled frame.
        frame = self._variation_frame_candidate(provenance)
        if frame is not None:
            if expected_checksum not in (None, "") and frame.pose_frame_checksum != expected_checksum:
                raise SequenceError("variation frame checksum does not match its typed envelope")
            if expected_id not in (None, "") and frame.frame_id != expected_id:
                raise SequenceError("variation frame identity does not match its typed envelope")
            if expected_index is not None and frame.frame_index != expected_index:
                raise SequenceError("variation frame index does not match its typed envelope")
            return frame
        return None

    def _variation_settings_for_item(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
    ) -> dict[str, Any] | None:
        """Return the bounded metadata pin for one selected Variation frame."""

        raw = _mapping(item.overrides.get(_VARIATION_FRAME_PROVENANCE_KEY))
        variation = _mapping(sequence.provenance.get("variation"))
        frame = self._variation_frame_for_item(sequence, item)
        if frame is None and not raw:
            return None
        payload = dict(raw)
        for key in _VARIATION_FRAME_METADATA_KEYS:
            if key not in payload and key in variation:
                payload[key] = _copy(variation[key])
        if frame is not None:
            payload["compiled_frame"] = canonical_compiled_prompt_frame_projection(frame)
            payload.setdefault("frame_id", frame.frame_id)
            payload.setdefault("frame_index", frame.frame_index)
            payload.setdefault("source_order", frame.source_order)
            if frame.pose_frame_checksum:
                payload.setdefault("pose_frame_checksum", frame.pose_frame_checksum)
        return _variation_settings_projection(payload)

    def _compile_image_semantics(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        selection: ImageSelectionSnapshot,
        settings: dict[str, Any],
        rendered_item: SequenceItem,
    ) -> ImageGenerationSemantics:
        # Structured image semantics are server-owned Variation data.  Do not
        # accept an item/common override as an alternate authority; ordinary
        # Sequence items continue to use the empty envelope unless a saved
        # Variation frame is present.
        variation = _mapping(sequence.provenance.get("variation"))
        item_overrides = _mapping(item.overrides)
        frame_provenance = _mapping(item_overrides.get(_VARIATION_FRAME_PROVENANCE_KEY))
        raw_semantics = settings.pop("image_semantics", None)
        if raw_semantics is None:
            raw_semantics = (
                variation.get("image_semantics")
                or variation.get("base_image_semantics")
                or _mapping(variation.get("shared_revisions")).get("image_semantics")
            )
        try:
            base = (
                raw_semantics
                if isinstance(raw_semantics, ImageGenerationSemantics)
                else ImageGenerationSemantics.model_validate(
                    raw_semantics.model_dump(mode="json")
                    if isinstance(raw_semantics, BaseModel)
                    else raw_semantics or {}
                )
            )
        except (TypeError, ValueError) as exc:
            raise SequenceError("image_semantics is invalid") from exc

        provenance = frame_provenance
        frame = self._variation_frame_for_item(sequence, item)
        if frame is None and not provenance:
            return base
        if base.characters:
            raise SequenceError("manual characters conflict with Variation frame ownership")

        if frame is None:
            # A frame receipt without its server-compiled typed frame cannot
            # safely be reconstructed from the flat visual prompt.  Refuse
            # the run rather than silently changing the Variation authority.
            raise SequenceError("Variation frame typed provenance is unavailable")

        structured = frame.structured
        common_execution = self._variation_common_execution(sequence, item)
        target = str(common_execution.get("renderer_target") or self._variation_renderer_target(selection, frame))
        version = str(common_execution.get("renderer_version") or structured.renderer_version)
        profile = self._variation_prompt_profile(common_execution)
        local_by_slot = {item.slot_index: item for item in frame.slot_overrides}
        rows: list[dict[str, Any]] = []
        for index, section in enumerate(structured.slots):
            local = local_by_slot.get(index)
            positive_atoms = list(section.positive_atoms)
            negative_atoms = list(section.negative_atoms)
            if local is not None:
                known_positive = {atom.atom_key for atom in positive_atoms}
                known_negative = {atom.atom_key for atom in negative_atoms}
                positive_atoms.extend(
                    atom for atom in local.positive_atoms
                    if atom.atom_key not in known_positive
                )
                negative_atoms.extend(
                    atom for atom in local.negative_atoms
                    if atom.atom_key not in known_negative
                )
            positive_prompt = section.positive_prompt(target=target, version=version)
            negative_prompt = section.negative_prompt(target=target, version=version)
            placement = local.placement if local is not None and local.placement is not None else section.placement
            row: dict[str, Any] = {
                "slot_index": index,
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "positive_atoms": tuple(atom.model_dump(mode="json") for atom in positive_atoms),
                "negative_atoms": tuple(atom.model_dump(mode="json") for atom in negative_atoms),
            }
            if placement is not None:
                row["placement"] = placement.model_dump(mode="json")
            rows.append(row)
        if not rows:
            raise SequenceError("Variation frame structured semantics have no slots")
        try:
            semantics = project_variation_character_semantics(
                base,
                rows,
                party_size=len(rows),
                capabilities=getattr(selection, "structured_capabilities", None),
                renderer_target=target,
                renderer_version=version,
                profile=profile,
            )
            if semantics.characters and semantics.inpaint is not None:
                provider = str(getattr(selection, "provider_id", "") or "").casefold()
                executor = str(getattr(selection, "executor_kind", "") or "").casefold()
                capabilities = getattr(selection, "structured_capabilities", None)
                try:
                    caps = (
                        capabilities
                        if isinstance(capabilities, ImageStructuredCapabilities)
                        else ImageStructuredCapabilities.model_validate(capabilities or {})
                    )
                except (TypeError, ValueError) as exc:
                    raise SequenceError("selected image model capabilities are invalid") from exc
                native_cloud_inpaint = provider == "novelai" or provider.startswith("nai")
                local_regional_inpaint = bool(caps.regional_character_inpaint)
                if not native_cloud_inpaint and not local_regional_inpaint:
                    raise SequenceError("regional character conditioning cannot be combined with local inpainting")
            return semantics
        except SequenceError:
            raise
        except (TypeError, ValueError) as exc:
            raise SequenceError("Variation frame semantics are invalid") from exc

    def _variation_scene(
        self,
        sequence: "SequenceSnapshot",
        item: "SequenceItem",
        selection: ImageSelectionSnapshot,
        rendered_item: "SequenceItem",
    ) -> StoryScene:
        """Use typed common/base/frame data as the execution projection.

        ``visual_prompt`` and ``negative_prompt`` on the Sequence item are
        intentionally only display/cache projections for a projected
        Variation.  They are consulted here only when the normal Sequence
        edit ledger explicitly marks that field as human-owned.
        """

        frame = self._variation_frame_for_item(sequence, item)
        if frame is None:
            return self._storyboard_scene(sequence, item, rendered_item) or rendered_item.as_story_scene()
        common_execution = self._variation_common_execution(sequence, item)
        target = str(common_execution.get("renderer_target") or self._variation_renderer_target(selection, frame))
        common = frame.structured.common
        profile = self._variation_prompt_profile(common_execution)
        typed_positive = common.positive_prompt(
            target=target,
            version=common.renderer_version,
            profile=profile,
        )
        typed_negative = common.negative_prompt(
            target=target,
            version=common.renderer_version,
            profile=profile,
        )
        contribution = _mapping(common_execution.get("fragment_contribution"))
        positive_parts = [
            str(common_execution.get("base_positive_prompt") or "").strip(),
            (
                ""
                if common_execution.get("fragments_compiled_into_base")
                else str(common_execution.get("fragment_positive_prompt") or contribution.get("positive_prompt") or "").strip()
            ),
            typed_positive,
        ]
        negative_parts = [
            str(common_execution.get("base_negative_prompt") or "").strip(),
            (
                ""
                if common_execution.get("fragments_compiled_into_base")
                else str(common_execution.get("fragment_negative_prompt") or contribution.get("negative_prompt") or "").strip()
            ),
            typed_negative,
        ]
        positive = ", ".join(dict.fromkeys(part for part in positive_parts if part))
        negative = ", ".join(dict.fromkeys(part for part in negative_parts if part))
        human_fields = self._storyboard_human_fields(sequence, item)
        if not positive and "visual_prompt" not in human_fields:
            # Pre-envelope Sequences may contain a typed frame but no saved
            # common/base material. Keep those legacy records readable; a
            # current server projection always persists common_execution and
            # therefore never reaches this compatibility fallback.
            has_saved_common_positive = bool(
                str(common_execution.get("base_positive_prompt") or "").strip()
                or str(common_execution.get("fragment_positive_prompt") or "").strip()
                or str(_mapping(common_execution.get("fragment_contribution")).get("positive_prompt") or "").strip()
                or typed_positive
            )
            if not has_saved_common_positive and not common.positive_atoms and not common.negative_atoms:
                return self._storyboard_scene(sequence, item, rendered_item) or rendered_item.as_story_scene()
            raise SequenceError("Variation typed common execution has no positive prompt")
        scene = self._storyboard_scene(sequence, item, rendered_item) or rendered_item.as_story_scene()
        return scene.model_copy(
            update={
                "visual_prompt": rendered_item.visual_prompt if "visual_prompt" in human_fields else positive,
                "negative_prompt": rendered_item.negative_prompt if "negative_prompt" in human_fields else negative,
            }
        )

    # CRUD ---------------------------------------------------------------
    def create(
        self,
        payload: Mapping[str, Any] | SequenceSnapshot,
        *,
        scenario_id: str | None = None,
        image_model_selection_id: str | None = None,
        operation_idempotency_key: str | None = None,
    ) -> SequenceSnapshot:
        source = dict(_mapping(payload))
        if scenario_id is not None:
            source["scenario_id"] = scenario_id
        if image_model_selection_id is not None:
            source["image_model_selection_id"] = image_model_selection_id
        if operation_idempotency_key:
            key = _validate_operation_idempotency_key(operation_idempotency_key)
            # The durable adapter supplies a scope-salted ID.  In-memory
            # callers still receive stable identities for retries.
            sequence_id = str(source.get("id") or "")
            if not _SEQUENCE_ID_RE.fullmatch(sequence_id):
                sequence_id = _stable_create_identity(key)
                source["id"] = sequence_id
        else:
            requested_id = source.get("id")
            if not str(requested_id or "").strip():
                sequence_id = _new_id("seq")
                while self.store.get_sequence(sequence_id) is not None:
                    sequence_id = _new_id("seq")
                source["id"] = sequence_id
        sequence = normalize_sequence(source)
        if operation_idempotency_key:
            key = _validate_operation_idempotency_key(operation_idempotency_key)
            digest = _sequence_creation_digest(sequence)
            receipts = getattr(self.store, "creation_receipts", None)
            if isinstance(receipts, dict):
                existing = receipts.get(key)
                if existing is not None:
                    existing_id, existing_digest = existing
                    if existing_digest != digest:
                        conflict = SequenceConflict("sequence create idempotency key was reused with different content")
                        setattr(conflict, "code", "idempotency_conflict")
                        raise conflict
                    replay = self.store.get_sequence(existing_id)
                    if replay is not None:
                        return replay
        # Every durable Sequence has a concrete current image selection.  A
        # resolver is optional for isolated domain fakes, but when supplied it
        # is authoritative at creation time.
        if self.selection_resolver is not None:
            resolve_image_selection(sequence.image_model_selection_id, resolver=self.selection_resolver)
        saved = self.store.save_sequence(sequence)
        if operation_idempotency_key:
            receipts = getattr(self.store, "creation_receipts", None)
            if isinstance(receipts, dict):
                receipts[_validate_operation_idempotency_key(operation_idempotency_key)] = (saved.id, _sequence_creation_digest(saved))
        return saved

    create_sequence = create

    def get(self, sequence_id: str) -> SequenceSnapshot | None:
        return self.store.get_sequence(sequence_id)

    get_sequence = get

    def list(self, *, include_archived: bool = False) -> list[SequenceSnapshot]:
        values = self.store.list_sequences()
        return values if include_archived else [value for value in values if value.status != "archived"]

    list_sequences = list

    def save(self, value: Mapping[str, Any] | SequenceSnapshot) -> SequenceSnapshot:
        return self.store.save_sequence(normalize_sequence(value))

    save_sequence = save

    @staticmethod
    def _expect_revision(current: SequenceSnapshot, expected_revision: int | None) -> None:
        if expected_revision is None:
            return
        try:
            expected = int(expected_revision)
        except (TypeError, ValueError) as exc:
            conflict = SequenceConflict("sequence revision is invalid")
            setattr(conflict, "code", "sequence_revision_conflict")
            raise conflict from exc
        if expected != current.revision:
            conflict = SequenceConflict("sequence changed; reload before saving")
            setattr(conflict, "code", "sequence_revision_conflict")
            raise conflict

    @staticmethod
    def _active(current: SequenceSnapshot) -> None:
        if current.status == "archived":
            error = SequenceConflict("archived Storyboards must be restored before editing")
            setattr(error, "code", "sequence_archived")
            raise error

    def update(
        self,
        sequence_id: str,
        payload: Mapping[str, Any],
    ) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._active(current)
        self._expect_revision(current, payload.get("revision"))
        update_origin = str(payload.get("_storyboard_update_origin") or "human")
        merged = current.model_dump(mode="python")
        mutable_fields = (
            "title",
            "summary",
            "image_model_selection_id",
            "character_id",
            "character",
            "common_presets",
            "common_overrides",
            "provenance",
            "variables",
            "variable_bindings",
            "bindings",
            "variableBindings",
            "storyboard_variable_bindings",
            "storyboardVariableBindings",
            "prompt_bindings",
            "promptBindings",
            "variable_overrides",
            "variableOverrides",
            "scene_bindings",
            "sceneBindings",
            "prompt_components",
            "promptComponents",
            "prompt_component_bindings",
            "promptComponentBindings",
        )
        global_binding_aliases = {
            "variableBindings": "variable_bindings",
            "storyboard_variable_bindings": "variable_bindings",
            "storyboardVariableBindings": "variable_bindings",
            "prompt_bindings": "variable_bindings",
            "promptBindings": "variable_bindings",
            "variable_overrides": "variable_bindings",
            "variableOverrides": "variable_bindings",
            "scene_bindings": "variable_bindings",
            "sceneBindings": "variable_bindings",
            "prompt_components": "variable_bindings",
            "promptComponents": "variable_bindings",
            "prompt_component_bindings": "variable_bindings",
            "promptComponentBindings": "variable_bindings",
        }
        for key in mutable_fields:
            if key in payload:
                canonical = global_binding_aliases.get(key, key)
                if canonical == "provenance":
                    # Metadata namespaces are additive.  A planner update may
                    # replace its own key while preserving Variation or any
                    # future feature key written by another subsystem.
                    existing_provenance = _safe_provenance(merged.get("provenance"))
                    incoming_provenance = _safe_provenance(payload[key])
                    if update_origin != "planner":
                        for protected in ("variation", "storyboard_planner", "human_edits"):
                            if protected in incoming_provenance:
                                if incoming_provenance[protected] != existing_provenance.get(protected):
                                    raise SequenceError(
                                        f"server-owned provenance namespace cannot be modified: {protected}"
                                    )
                                incoming_provenance.pop(protected, None)
                    existing_provenance.update(incoming_provenance)
                    merged[canonical] = existing_provenance
                else:
                    merged[canonical] = _copy(payload[key])
        # ``variables`` is the canonical global map.  Browser saves send the
        # legacy aliases as empty compatibility projections, but direct API
        # callers may omit those fields.  Clear any prior aliases whenever the
        # canonical map is edited so a stale identity cannot win later in
        # ``_variable_values`` merge order and defeat a global replacement.
        if "variables" in payload:
            merged["variable_bindings"] = {}
            merged["bindings"] = {}
        if "items" in payload:
            # Item ``runs`` and their output lineage are server-owned.  The
            # browser intentionally sends only editable fields, so replacing
            # the item list wholesale would erase every immutable receipt on
            # an ordinary title/prompt PATCH.  Merge editable fields by the
            # stable item ID, preserve existing runs, and give new items an
            # empty run history.  Omitted items are still intentionally
            # deleted by explicit reorder/delete flows.
            editable_aliases = {
                "item_id": ("item_id", "itemId", "sequence_item_id", "sequenceItemId", "id"),
                "title": ("title", "name"),
                "description": ("description", "scene_description"),
                "visual_prompt": ("visual_prompt", "visualPrompt", "prompt"),
                "negative_prompt": ("negative_prompt", "negativePrompt"),
                "speaker": ("speaker",),
                "dialogue": ("dialogue",),
                "placement": ("placement", "dialogue_placement", "dialoguePlacement"),
                "presets": ("presets", "item_presets", "itemPresets"),
                "overrides": ("overrides", "item_overrides", "itemOverrides"),
                "variable_bindings": ("variable_bindings", "variableBindings", "prompt_bindings", "promptBindings"),
                "bindings": ("bindings",),
            }
            current_by_id = {item.item_id: item for item in current.items}
            incoming_items = payload.get("items")
            if not isinstance(incoming_items, (list, tuple)):
                raise SequenceError("items must be a list")
            normalized_items: list[dict[str, Any]] = []
            for index, candidate_item in enumerate(incoming_items):
                raw_item = _mapping(candidate_item)
                if not raw_item:
                    raise SequenceError("sequence items must be objects")
                item_id = str(_first(raw_item, *editable_aliases["item_id"], default="") or "").strip()
                existing = current_by_id.get(item_id)
                item_payload = existing.model_dump(mode="python") if existing is not None else {"item_id": item_id}
                override_alias = next((alias for alias in editable_aliases["overrides"] if alias in raw_item), None)
                incoming_overrides: dict[str, Any] | None = None
                if override_alias is not None:
                    try:
                        incoming_overrides = _storyboard_overrides(raw_item.get(override_alias))
                    except ValueError as exc:
                        raise SequenceError(str(exc)) from exc
                    if update_origin != "planner":
                        existing_overrides = existing.overrides if existing is not None else {}
                        if existing is None and any(key in incoming_overrides for key in _SERVER_OWNED_ITEM_OVERRIDE_KEYS):
                            raise SequenceError("server-owned item overrides cannot be supplied by a human update")
                        for key in _SERVER_OWNED_ITEM_OVERRIDE_KEYS:
                            if key not in existing_overrides:
                                continue
                            if key in incoming_overrides and incoming_overrides[key] != existing_overrides[key]:
                                raise SequenceError("server-owned item overrides cannot be modified by a human update")
                            incoming_overrides.setdefault(key, _copy(existing_overrides[key]))
                for canonical, aliases in editable_aliases.items():
                    if canonical == "item_id":
                        continue
                    for alias in aliases:
                        if alias in raw_item:
                            item_payload[canonical] = _copy(
                                incoming_overrides if canonical == "overrides" and incoming_overrides is not None else raw_item[alias]
                            )
                            break
                # ``runs`` is deliberately never copied from the caller.
                if existing is not None:
                    item_payload["runs"] = existing.model_dump(mode="python")["runs"]
                else:
                    item_payload["runs"] = []
                item_payload.setdefault("title", f"Scene {index + 1}")
                normalized_items.append(item_payload)
            merged["items"] = normalized_items
        # Record human-authored fields as an explicit authority marker.  The
        # Storyboard planner uses this marker when a later replan is applied,
        # so an Assistant result cannot silently overwrite a manual edit.
        # Internal planner writes opt into the private origin marker above and
        # therefore do not become self-reported human edits.
        if update_origin != "planner":
            provenance = _safe_provenance(merged.get("provenance"))
            human_edits = _safe_dict(provenance.get("human_edits"))
            if "items" in payload:
                current_by_id = {item.item_id: item for item in current.items}
                for raw_item in merged.get("items", ()):
                    normalized_item = _mapping(raw_item)
                    item_id = str(normalized_item.get("item_id") or "")
                    previous_item = current_by_id.get(item_id)
                    if previous_item is None:
                        continue
                    previous_values = previous_item.model_dump(mode="python")
                    changed_fields = [
                        field
                        for field in _SEQUENCE_EDITABLE_ITEM_FIELDS
                        if previous_values.get(field) != normalized_item.get(field)
                    ]
                    if not changed_fields:
                        continue
                    entry = _safe_dict(human_edits.get(item_id))
                    fields = {str(value) for value in entry.get("fields", ()) if isinstance(value, str)}
                    fields.update(changed_fields)
                    entry["fields"] = sorted(fields)
                    human_edits[item_id] = entry
            changed_globals = [
                field
                for field in _SEQUENCE_HUMAN_GLOBAL_FIELDS
                if field in payload and current.model_dump(mode="python").get(field) != merged.get(field)
            ]
            if changed_globals:
                global_entry = _safe_dict(human_edits.get("__global__"))
                fields = {str(value) for value in global_entry.get("fields", ()) if isinstance(value, str)}
                fields.update(changed_globals)
                global_entry["fields"] = sorted(fields)
                human_edits["__global__"] = global_entry
            if human_edits:
                provenance["human_edits"] = human_edits
                merged["provenance"] = provenance
        merged["revision"] = current.revision + 1
        merged["updated_at"] = _now()
        return self.store.save_sequence(normalize_sequence(merged))

    def get_character_context(self, sequence_id: str) -> dict[str, Any]:
        """Return the reusable Character material without scene flattening."""

        sequence = self._require(sequence_id)
        return _copy(sequence.character)

    def update_character(
        self,
        sequence_id: str,
        character: Mapping[str, Any],
        *,
        character_id: str | None = None,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        """Update reusable Character context through the normal Sequence CAS."""

        if not isinstance(character, Mapping):
            raise SequenceError("character context must be an object")
        payload: dict[str, Any] = {
            "character": _copy(dict(character)),
            "revision": revision,
        }
        if character_id is not None:
            payload["character_id"] = character_id
        return self.update(sequence_id, payload)

    def apply_storyboard_proposal(
        self,
        sequence_id: str,
        proposal: Mapping[str, Any] | Any,
        *,
        revision: int | None = None,
        operation_idempotency_key: str | None = None,
        preserve_unplanned_items: bool = True,
        allow_destructive_removal: bool = False,
        force: bool = False,
    ) -> SequenceSnapshot:
        """Apply a reviewed typed plan through the normal Sequence CAS.

        The implementation lives in the planner module to keep the Sequence
        aggregate independent from any Assistant provider.  Importing it
        lazily also avoids a module cycle while preserving a single service
        seam for both the in-memory and PostgreSQL adapters.
        """

        from .storyboard_planner import apply_storyboard_proposal_to_service

        return apply_storyboard_proposal_to_service(
            self,
            sequence_id,
            proposal,
            revision=revision,
            operation_idempotency_key=operation_idempotency_key,
            preserve_unplanned_items=preserve_unplanned_items,
            allow_destructive_removal=allow_destructive_removal,
            force=force,
        )

    # Item editing -------------------------------------------------------
    def add_item(self, sequence_id: str, item: Mapping[str, Any] | None = None, *, index: int | None = None, revision: int | None = None) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._active(current)
        self._expect_revision(current, revision)
        if len(current.items) >= MAX_SEQUENCE_ITEMS:
            raise SequenceError(f"a sequence may contain at most {MAX_SEQUENCE_ITEMS} items")
        raw = dict(item or {})
        raw.setdefault("item_id", _new_id("sqi"))
        raw.setdefault("title", f"Scene {len(current.items) + 1}")
        raw.setdefault("description", raw.get("visual_prompt") or raw.get("title") or "New scene")
        raw.setdefault("visual_prompt", raw.get("description") or raw.get("title") or "New scene")
        raw.setdefault("dialogue", "(no dialogue)")
        items = [entry.model_dump(mode="python") for entry in current.items]
        position = len(items) if index is None else max(0, min(len(items), int(index)))
        items.insert(position, raw)
        return self.update(sequence_id, {"items": items, "revision": current.revision})

    append_item = add_item

    def delete_item(self, sequence_id: str, item_id: str, *, revision: int | None = None) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._active(current)
        self._expect_revision(current, revision)
        if len(current.items) <= 1:
            raise SequenceError("a sequence must retain at least one item")
        if not any(item.item_id == str(item_id) for item in current.items):
            raise SequenceItemNotFound("sequence item not found")
        items = [item.model_dump(mode="python") for item in current.items if item.item_id != str(item_id)]
        return self.update(sequence_id, {"items": items, "revision": current.revision})

    remove_item = delete_item

    def duplicate_item(self, sequence_id: str, item_id: str, *, index: int | None = None, revision: int | None = None) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._active(current)
        self._expect_revision(current, revision)
        source = next((item for item in current.items if item.item_id == str(item_id)), None)
        if source is None:
            raise SequenceItemNotFound("sequence item not found")
        raw = _fresh_branch_item_payload(source)
        raw["item_id"] = _new_id("sqi")
        raw["title"] = f"{source.title} (copy)"[:120]
        items = [item.model_dump(mode="python") for item in current.items]
        source_index = next(index for index, item in enumerate(current.items) if item.item_id == str(item_id))
        position = source_index + 1 if index is None else max(0, min(len(items), int(index)))
        items.insert(position, raw)
        return self.update(sequence_id, {"items": items, "revision": current.revision})

    copy_item = duplicate_item

    def reorder_item(self, sequence_id: str, item_id: str, to_index: int, *, revision: int | None = None) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._active(current)
        self._expect_revision(current, revision)
        items = [item.model_dump(mode="python") for item in current.items]
        source_index = next((index for index, item in enumerate(current.items) if item.item_id == str(item_id)), None)
        if source_index is None:
            raise SequenceItemNotFound("sequence item not found")
        entry = items.pop(source_index)
        items.insert(max(0, min(len(items), int(to_index))), entry)
        return self.update(sequence_id, {"items": items, "revision": current.revision})

    move_item = reorder_item

    # Storyboard lifecycle ----------------------------------------------
    def duplicate_sequence(
        self,
        sequence_id: str,
        *,
        title: str | None = None,
        revision: int | None = None,
        operation_idempotency_key: str | None = None,
    ) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._expect_revision(current, revision)
        if operation_idempotency_key:
            digest = hashlib.sha256(f"{sequence_id}:{operation_idempotency_key}".encode("utf-8")).hexdigest()[:24]
            duplicated_id = f"seq_{digest}"
            replay = self.get(duplicated_id)
            if replay is not None:
                expected_title = _text(title or f"{current.title} (copy)", 120)
                if replay.title != expected_title:
                    conflict = SequenceConflict("sequence duplicate idempotency key was reused with different content")
                    setattr(conflict, "code", "idempotency_conflict")
                    raise conflict
                return replay
        else:
            duplicated_id = _new_id("seq")
        duplicated_items: list[dict[str, Any]] = []
        for index, item in enumerate(current.items):
            payload = _fresh_branch_item_payload(item)
            payload["item_id"] = (
                _stable_create_item_identity(duplicated_id, operation_idempotency_key, index)
                if operation_idempotency_key
                else _new_id("sqi")
            )
            duplicated_items.append(payload)
        return self.create(
            {
                **current.model_dump(mode="python"),
                "id": duplicated_id,
                "scenario_id": None,
                "title": _text(title or f"{current.title} (copy)", 120),
                "status": "draft",
                "archived_at": None,
                "items": duplicated_items,
                "revision": 1,
                "created_at": _now(),
                "updated_at": _now(),
            }
        )

    def archive_sequence(self, sequence_id: str, *, revision: int | None = None) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._expect_revision(current, revision)
        if current.status == "archived":
            return current
        archived = current.model_copy(
            update={"status": "archived", "archived_at": _now(), "revision": current.revision + 1, "updated_at": _now()},
            deep=True,
        )
        return self.store.save_sequence(archived)

    def restore_sequence(self, sequence_id: str, *, revision: int | None = None) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._expect_revision(current, revision)
        if current.status != "archived":
            return current
        statuses = [item.latest_run.status for item in current.items if item.latest_run is not None]
        if not statuses:
            restored_status = "draft"
        elif any(value in {"failed", "error", "cancelled", "quarantined"} for value in statuses):
            restored_status = "failed"
        elif len(statuses) == len(current.items) and all(value in {"succeeded", "completed"} for value in statuses):
            restored_status = "completed"
        else:
            restored_status = "queued"
        restored = current.model_copy(
            update={"status": restored_status, "archived_at": None, "revision": current.revision + 1, "updated_at": _now()},
            deep=True,
        )
        return self.store.save_sequence(restored)

    def item_history(self, sequence_id: str, item_id: str) -> dict[str, Any]:
        sequence = self._require(sequence_id)
        item = self._item(sequence, item_id)
        adopted = str(item.overrides.get("adopted_output_version_id") or "") or None
        return {
            "sequence_id": sequence.id,
            "item_id": item.item_id,
            "revision": sequence.revision,
            "adopted_output_version_id": adopted,
            "runs": [run.model_dump(mode="json") for run in item.runs],
            "outputs": [output.model_dump(mode="json") for output in item.outputs],
        }

    def adopt_output(
        self,
        sequence_id: str,
        item_id: str,
        output_version_id: str,
        *,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        current = self._require(sequence_id)
        self._active(current)
        self._expect_revision(current, revision)
        item = self._item(current, item_id)
        output_id = str(output_version_id or "")
        if not _OUTPUT_VERSION_ID_RE.fullmatch(output_id):
            raise SequenceError("invalid output version")
        if not any(output.output_version_id == output_id for output in item.outputs):
            raise SequenceError("output version is not in this scene history")
        overrides = {**item.overrides, "adopted_output_version_id": output_id}
        items = [
            entry.model_copy(update={"overrides": overrides}, deep=True).model_dump(mode="python")
            if entry.item_id == item.item_id
            else entry.model_dump(mode="python")
            for entry in current.items
        ]
        return self.update(sequence_id, {"items": items, "revision": current.revision})

    # Inheritance --------------------------------------------------------
    def resolve_settings(
        self,
        sequence_id: str,
        item_id: str,
        *,
        model_defaults: Mapping[str, Any] | None = None,
        generation_settings: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        sequence = self._require(sequence_id)
        item = self._item(sequence, item_id)
        defaults = model_defaults
        if defaults is None and sequence.image_model_selection_id and self.selection_resolver is not None:
            selection = resolve_image_selection(sequence.image_model_selection_id, resolver=self.selection_resolver)
            defaults = selection.settings
        return merge_inherited_settings(
            defaults,
            _generation_controls(sequence.common_presets),
            _generation_controls(sequence.common_overrides),
            _generation_controls(item.presets),
            _generation_controls(item.overrides),
            _runtime_generation_controls(generation_settings),
        )

    # Generation ---------------------------------------------------------
    def _selection(self, sequence: SequenceSnapshot, selection_id: str | None = None) -> ImageSelectionSnapshot:
        selected = str(selection_id or sequence.image_model_selection_id or "")
        if not selected:
            raise SequenceError("画像モデルを選択してください。")
        if self.selection_resolver is None:
            # Legacy drafts can be read but cannot be queued without a
            # resolver because executor/provider details belong to the server.
            raise ModelUnavailableError("画像モデルの実行方式を解決できません。", selection_id=selected)
        return resolve_image_selection(selected, resolver=self.selection_resolver)

    async def _selection_async(self, sequence: SequenceSnapshot, selection_id: str | None = None) -> ImageSelectionSnapshot:
        selected = str(selection_id or sequence.image_model_selection_id or "")
        if not selected:
            raise SequenceError("画像モデルを選択してください。")
        if self.async_selection_resolver is None:
            return self._selection(sequence, selected)
        try:
            resolved = self.async_selection_resolver(selected)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            return resolve_image_selection(selected, resolved_selection=resolved)
        except ModelUnavailableError:
            raise
        except Exception as exc:
            issue = getattr(exc, "issue", None)
            detail = getattr(exc, "detail", None)
            if isinstance(detail, Mapping):
                issue = detail
            message = str(getattr(issue, "message", "") or (issue.get("message") if isinstance(issue, Mapping) else "") or str(exc) or "選択した画像モデルは利用できません。")
            issues = (issue,) if issue is not None else ()
            raise ModelUnavailableError(message, selection_id=selected, issues=issues) from exc

    def _queue_item(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        *,
        selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        variables: Mapping[str, Any] | None = None,
        operation_idempotency_key: str | None = None,
    ) -> tuple[SequenceItem, SequenceRun]:
        canonical_idempotency = _sequence_run_idempotency_key(sequence, item, operation_idempotency_key)
        previous = item.latest_run
        regeneration_parent = (
            previous.request.regeneration_of_run_id
            if previous is not None and previous.request.idempotency_key == canonical_idempotency
            else (previous.run_id if previous else None)
        )
        try:
            selection = self._selection(sequence, selection_id)
        except ModelUnavailableError as exc:
            if previous is None or previous.request.idempotency_key != canonical_idempotency:
                raise _sequence_error_from_model_unavailable(exc) from exc
            selection = previous.request.selection
        values = self._variable_values(sequence, item, variables)
        prompt_component_bindings = {
            key: _copy(raw)
            for key, raw in values.items()
            if _is_prompt_component_binding(raw)
        }
        rendered = render_variables(
            item.model_dump(mode="python"),
            values,
            # Async Prompt Component resolution is completed above. Keep a
            # synchronous resolver only when no async seam was supplied.
            binding_resolver=(None if self.async_prompt_component_resolver is not None else self.prompt_component_resolver),
        )
        rendered_item = SequenceItem.model_validate(rendered)
        settings = self.resolve_settings(
            sequence.id,
            item.item_id,
            model_defaults=selection.settings,
            generation_settings=generation_settings,
        )
        variation_settings = self._variation_settings_for_item(sequence, item)
        if variation_settings is not None:
            settings[_VARIATION_FRAME_PROVENANCE_KEY] = variation_settings
        image_semantics = self._compile_image_semantics(
            sequence,
            item,
            selection,
            settings,
            rendered_item,
        )
        request = build_scene_run_request(
            scenario_id=sequence.scenario_id or sequence.id,
            scene_id=item.item_id,
            scene=self._variation_scene(sequence, item, selection, rendered_item),
            image_model_selection_id=selection_id or sequence.image_model_selection_id,
            resolved_selection=selection,
            character=render_variables(
                self._storyboard_run_character(sequence, item),
                values,
                binding_resolver=self.prompt_component_resolver,
            ),
            generation_settings=settings,
            image_semantics=image_semantics,
            input_asset_ids=input_asset_ids,
            prompt_component_bindings=prompt_component_bindings,
            seed=seed,
            regeneration_of_run_id=regeneration_parent,
            idempotency_key=canonical_idempotency,
        )
        request_digest = _scene_request_digest(request)
        if previous is not None and previous.request.idempotency_key == canonical_idempotency:
            previous_digest = previous.request_digest or _scene_request_digest(previous.request)
            if not _scene_request_digest_matches(previous_digest, request):
                raise SequenceConflict("sequence operation key was reused with different content")
            return item, previous
        hook = self.run_queue_hook
        result = hook(request) if hook is not None else None
        if inspect.isawaitable(result):
            raise SequenceError("Sequence run_queue_hook must be synchronous")
        mapping = result if isinstance(result, Mapping) else {}
        canonical_run_id = str(mapping.get("run_id") or request.run_id)
        status = str(mapping.get("status") or ("succeeded" if _output_records(mapping, request) else "queued"))
        outputs = _output_records(mapping, request)
        run = SequenceRun(
            run_id=canonical_run_id,
            item_id=item.item_id,
            ordinal=item.ordinal,
            request=request,
            request_digest=request_digest,
            status=status,
            outputs=outputs,
            regeneration_of_run_id=previous.run_id if previous else None,
            parent_output_version_ids=tuple(output.output_version_id for output in (previous.outputs if previous else ())),
        )
        updated = item.model_copy(update={"runs": (*item.runs, run)}, deep=True)
        return updated, run

    async def _queue_item_async(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        *,
        selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        variables: Mapping[str, Any] | None = None,
        operation_idempotency_key: str | None = None,
    ) -> tuple[SequenceItem, SequenceRun]:
        """Queue one item through an async Run boundary.

        ``SequenceService`` remains synchronous for the in-memory/domain
        contract, while the PostgreSQL adapter uses this path so an async
        SQLAlchemy session is never driven from a helper thread or nested
        event loop.
        """
        canonical_idempotency = _sequence_run_idempotency_key(sequence, item, operation_idempotency_key)
        previous = item.latest_run
        canvas_previous = previous
        reconciled_run: SequenceRun | None = None
        if self.async_run_reconcile_hook is not None:
            saved = next(
                (run for run in reversed(item.runs) if run.request.idempotency_key == canonical_idempotency),
                None,
            )
            hook = self.async_run_reconcile_hook
            if saved is not None and "saved_run" in inspect.signature(hook).parameters:
                reconciled = hook(canonical_idempotency, saved_run=saved)
            else:
                reconciled = hook(canonical_idempotency)
            if inspect.isawaitable(reconciled):
                reconciled = await reconciled
            if isinstance(reconciled, Mapping):
                raw_request = reconciled.get("request_json")
                if saved is not None and not isinstance(raw_request, Mapping):
                    raise SequenceConflict("saved sequence Run request is missing")
                if isinstance(raw_request, Mapping):
                    # Workflow refs are transport pins added by the Run
                    # enricher, not part of the Sequence semantic request.
                    allowed = (set(SceneRunRequest.model_fields) - {"workflow_definition_id", "workflow_version_id"}) | {"selection"}
                    request_payload = {key: value for key, value in raw_request.items() if key in allowed}
                    request_payload["run_id"] = str(reconciled.get("run_id") or request_payload.get("run_id") or "")
                    request = SceneRunRequest.model_validate(request_payload)
                    if saved is not None:
                        # Canvas removes execution pins. Restore only absent fields
                        # from the scoped immutable Run, keeping authored semantics.
                        saved_request = saved.request
                        selection_updates = {
                            name: getattr(request.selection, name)
                            for name in ("provider_model_id", "workflow_binding")
                            if name not in saved_request.selection.model_fields_set
                        }
                        updates: dict[str, Any] = {}
                        if "provider_model_id" not in saved_request.model_fields_set:
                            updates["provider_model_id"] = request.provider_model_id
                        if selection_updates:
                            updates["selection"] = saved_request.selection.model_copy(update=selection_updates, deep=True)
                        candidate = saved_request.model_copy(update={**updates, "run_id": request.run_id}, deep=True)
                        if (
                            request.run_id != saved.run_id
                            or request.scenario_id != (sequence.scenario_id or sequence.id)
                            or request.scene_id != item.item_id
                            or request.scene_ordinal != saved_request.scene_ordinal
                            or request.idempotency_key != canonical_idempotency
                            or request.regeneration_of_run_id != saved_request.regeneration_of_run_id
                            or not _scene_request_digest_matches(saved.request_digest or _scene_request_digest(saved_request), candidate)
                        ):
                            raise SequenceConflict("saved sequence Run does not match its request")
                        request = candidate
                    # RunStore's body digest includes transport pins; the
                    # Sequence receipt stores the semantic digest used by
                    # the normal path so a subsequent same-key replay does
                    # not conflict merely because the receipt was rehydrated.
                    request_digest = _scene_request_digest(request)
                    outputs = _output_records(reconciled, request)
                    parent_run = next(
                        (candidate for candidate in reversed(item.runs) if candidate.run_id == request.regeneration_of_run_id),
                        None,
                    )
                    parents = (
                        canvas_previous.parent_output_version_ids or tuple(output.output_version_id for output in (parent_run.outputs if parent_run is not None else ()))
                        if canvas_previous is not None and canvas_previous.run_id == request.run_id
                        else tuple(output.output_version_id for output in (parent_run.outputs if parent_run is not None else ()))
                    )
                    run = SequenceRun(
                        run_id=request.run_id,
                        item_id=item.item_id,
                        ordinal=item.ordinal,
                        request=request,
                        request_digest=request_digest,
                        status=str(reconciled.get("status") or "queued"),
                        outputs=outputs,
                        regeneration_of_run_id=request.regeneration_of_run_id,
                        canonical_prompt=(
                            str(reconciled.get("canonical_prompt"))
                            if isinstance(reconciled.get("canonical_prompt"), str)
                            else None
                        ),
                        canonical_negative_prompt=(
                            str(reconciled.get("canonical_negative_prompt"))
                            if isinstance(reconciled.get("canonical_negative_prompt"), str)
                            else None
                        ),
                        canonical_generation_settings=(
                            _copy(reconciled.get("canonical_generation_settings"))
                            if isinstance(reconciled.get("canonical_generation_settings"), Mapping)
                            else None
                        ),
                        canonical_image_selection=(
                            _copy(reconciled.get("canonical_image_selection"))
                            if isinstance(reconciled.get("canonical_image_selection"), Mapping)
                            else None
                        ),
                        # The reconciled Run's outputs are its own result, not
                        # parent lineage. A retry after Canvas loss cannot
                        # infer prior output versions from the Run row alone.
                        parent_output_version_ids=parents,
                    )
                    reconciled_run = run
                    previous = run
        regeneration_parent = (
            previous.request.regeneration_of_run_id
            if previous is not None and previous.request.idempotency_key == canonical_idempotency
            else (previous.run_id if previous else None)
        )
        if reconciled_run is not None:
            selection = reconciled_run.request.selection
        else:
            try:
                selection = self._selection_async(sequence, selection_id)
                if inspect.isawaitable(selection):
                    selection = await selection
            except ModelUnavailableError as exc:
                if previous is None or previous.request.idempotency_key != canonical_idempotency:
                    raise _sequence_error_from_model_unavailable(exc) from exc
                selection = previous.request.selection
        values = await self._variable_values_async(sequence, item, variables)
        prompt_component_bindings = {
            key: _copy(raw)
            for key, raw in self._variable_values(sequence, item, variables).items()
            if _is_prompt_component_binding(raw)
        }
        rendered = render_variables(
            item.model_dump(mode="python"),
            values,
            # Async Prompt Component resolvers are awaited before rendering;
            # a synchronous resolver remains available for mixed adapters.
            binding_resolver=(None if self.async_prompt_component_resolver is not None else self.prompt_component_resolver),
        )
        rendered_item = SequenceItem.model_validate(rendered)
        settings = self.resolve_settings(
            sequence.id,
            item.item_id,
            model_defaults=selection.settings,
            generation_settings=generation_settings,
        )
        variation_settings = self._variation_settings_for_item(sequence, item)
        if variation_settings is not None:
            settings[_VARIATION_FRAME_PROVENANCE_KEY] = variation_settings
        image_semantics = self._compile_image_semantics(
            sequence,
            item,
            selection,
            settings,
            rendered_item,
        )
        request = build_scene_run_request(
            scenario_id=sequence.scenario_id or sequence.id,
            scene_id=item.item_id,
            scene=self._variation_scene(sequence, item, selection, rendered_item),
            image_model_selection_id=selection_id or sequence.image_model_selection_id,
            resolved_selection=selection,
            character=render_variables(
                self._storyboard_run_character(sequence, item),
                values,
                binding_resolver=(None if self.async_prompt_component_resolver is not None else self.prompt_component_resolver),
            ),
            generation_settings=settings,
            image_semantics=image_semantics,
            input_asset_ids=input_asset_ids,
            prompt_component_bindings=prompt_component_bindings,
            seed=seed,
            regeneration_of_run_id=regeneration_parent,
            idempotency_key=canonical_idempotency,
        )
        request_digest = _scene_request_digest(request)
        if previous is not None and previous.request.idempotency_key == canonical_idempotency:
            previous_digest = previous.request_digest or _scene_request_digest(previous.request)
            if not _scene_request_digest_matches(previous_digest, request):
                raise SequenceConflict("sequence operation key was reused with different content")
            if reconciled_run is not None:
                existing_index = next(
                    (
                        index
                        for index, existing_run in enumerate(item.runs)
                        if existing_run.run_id == reconciled_run.run_id
                        or existing_run.request.idempotency_key == canonical_idempotency
                    ),
                    None,
                )
                if existing_index is not None:
                    # The Canvas may contain a later unrelated operation after
                    # a crash/retry. Replace the existing canonical receipt in
                    # place instead of appending a duplicate Run projection.
                    runs = list(item.runs)
                    runs[existing_index] = previous
                    return item.model_copy(update={"runs": tuple(runs)}, deep=True), previous
                return item.model_copy(update={"runs": (*item.runs, previous)}, deep=True), previous
            return item, previous
        # A caller-injected hook takes precedence over the adapter default;
        # async hooks are still accepted through the same awaitable seam.
        hook = self.run_queue_hook if self.run_queue_hook is not None else self.async_run_queue_hook
        result = hook(request) if hook is not None else None
        if inspect.isawaitable(result):
            result = await result
        mapping = result if isinstance(result, Mapping) else {}
        canonical_run_id = str(mapping.get("run_id") or request.run_id)
        status = str(mapping.get("status") or ("succeeded" if _output_records(mapping, request) else "queued"))
        outputs = _output_records(mapping, request)
        run = SequenceRun(
            run_id=canonical_run_id,
            item_id=item.item_id,
            ordinal=item.ordinal,
            request=request,
            request_digest=request_digest,
            status=status,
            outputs=outputs,
            regeneration_of_run_id=previous.run_id if previous else None,
            parent_output_version_ids=tuple(output.output_version_id for output in (previous.outputs if previous else ())),
            canonical_prompt=(
                str(mapping.get("canonical_prompt"))
                if isinstance(mapping.get("canonical_prompt"), str)
                else None
            ),
            canonical_negative_prompt=(
                str(mapping.get("canonical_negative_prompt"))
                if isinstance(mapping.get("canonical_negative_prompt"), str)
                else None
            ),
            canonical_generation_settings=(
                _copy(mapping.get("canonical_generation_settings"))
                if isinstance(mapping.get("canonical_generation_settings"), Mapping)
                else None
            ),
            canonical_image_selection=(
                _copy(mapping.get("canonical_image_selection"))
                if isinstance(mapping.get("canonical_image_selection"), Mapping)
                else None
            ),
        )
        updated = item.model_copy(update={"runs": (*item.runs, run)}, deep=True)
        return updated, run

    def _discovered_run(
        self,
        sequence: SequenceSnapshot,
        item: SequenceItem,
        receipt: Mapping[str, Any],
    ) -> SequenceRun | None:
        """Build a SequenceRun from a canonical Run receipt, or None.

        Discovery only reattaches Runs that already belong to this item:
        the receipt's stored request must restore to a SceneRunRequest
        whose scene is this item and whose scenario is this sequence.
        Anything else (a Run queued to a bare page id, another sequence,
        or an unrestorable request) is not Sequence history and is left
        alone -- the projection never invents an item for it.
        """

        if not isinstance(receipt, Mapping):
            return None
        run_id = receipt.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            return None
        raw_request = receipt.get("request_json")
        if not isinstance(raw_request, Mapping):
            return None
        allowed = (set(SceneRunRequest.model_fields) - {"workflow_definition_id", "workflow_version_id"}) | {
            "selection"
        }
        payload = {key: value for key, value in raw_request.items() if key in allowed}
        payload["run_id"] = run_id
        try:
            request = SceneRunRequest.model_validate(payload)
        except (TypeError, ValueError):
            return None
        if request.scene_id != item.item_id:
            return None
        if request.scenario_id != (sequence.scenario_id or sequence.id):
            return None
        parent = next(
            (candidate for candidate in reversed(item.runs) if candidate.run_id == request.regeneration_of_run_id),
            None,
        )
        return SequenceRun(
            run_id=run_id,
            item_id=item.item_id,
            ordinal=item.ordinal,
            request=request,
            request_digest=_scene_request_digest(request),
            status=str(receipt.get("status") or "queued"),
            outputs=_output_records(receipt, request),
            regeneration_of_run_id=request.regeneration_of_run_id,
            parent_output_version_ids=tuple(
                output.output_version_id for output in (parent.outputs if parent is not None else ())
            ),
            canonical_prompt=(
                str(receipt.get("canonical_prompt"))
                if isinstance(receipt.get("canonical_prompt"), str)
                else None
            ),
            canonical_negative_prompt=(
                str(receipt.get("canonical_negative_prompt"))
                if isinstance(receipt.get("canonical_negative_prompt"), str)
                else None
            ),
            canonical_generation_settings=(
                _copy(receipt.get("canonical_generation_settings"))
                if isinstance(receipt.get("canonical_generation_settings"), Mapping)
                else None
            ),
            canonical_image_selection=(
                _copy(receipt.get("canonical_image_selection"))
                if isinstance(receipt.get("canonical_image_selection"), Mapping)
                else None
            ),
        )

    async def refresh_runs_async(self, sequence_id: str) -> SequenceSnapshot:
        """Refresh persisted Sequence run projections from the canonical Run store.

        Sequence writes are intentionally asynchronous: the API commits a Run
        before the worker produces its immutable output.  A later read must
        therefore reconcile the durable Run receipt instead of leaving the
        Canvas projection permanently in ``queued``.  This method is a
        no-op when the adapter has no reconciliation hook or when every Run
        already matches its canonical receipt.

        When the adapter also provides a discovery hook, a later read
        additionally reattaches canonical Runs that were committed to the
        Run store but never reached the item history (for example when the
        projection save failed after the Run commit).  Discovery is
        append-only: it never rewrites or drops an existing Run, never
        touches ``overrides`` (so an adopted output version is kept), and
        only attaches a Run whose stored request names this sequence and
        this item.  A Run queued to a bare page id is never turned into
        item history.  One lineage field is restored rather than frozen:
        a regeneration child's ``parent_output_version_ids`` is resolved
        from its parent Run in the same item, so the result does not
        depend on the order in which parent and child were discovered.
        """

        sequence = self._require(sequence_id)
        if self.async_run_reconcile_hook is None and self.async_run_discovery_hook is None:
            return sequence

        updates: dict[str, SequenceItem] = {}
        changed = False
        candidates: list[Mapping[str, Any]] = []
        if self.async_run_discovery_hook is not None:
            found = self.async_run_discovery_hook(sequence.id)
            if inspect.isawaitable(found):
                found = await found
            if isinstance(found, (list, tuple)):
                candidates = [entry for entry in found if isinstance(entry, Mapping)]
        for item in sequence.items:
            refreshed_runs: list[SequenceRun] = []
            item_changed = False
            for run in item.runs:
                if _run_is_settled(run):
                    # Terminal receipts are immutable; re-reading them on every
                    # Storyboard GET only costs one Run store read per run.
                    refreshed_runs.append(run)
                    continue
                if self.async_run_reconcile_hook is None:
                    refreshed_runs.append(run)
                    continue
                receipt = self.async_run_reconcile_hook(run.request.idempotency_key)
                if inspect.isawaitable(receipt):
                    receipt = await receipt
                if not isinstance(receipt, Mapping):
                    refreshed_runs.append(run)
                    continue
                status = str(receipt.get("status") or run.status)
                candidate_outputs = _output_records(receipt, run.request)
                outputs = run.outputs if not candidate_outputs or _outputs_semantically_equal(run.outputs, candidate_outputs) else candidate_outputs
                canonical_run_id = str(receipt.get("run_id") or run.run_id)
                canonical_projection = {
                    key: _copy(receipt[key])
                    for key in (
                        "canonical_prompt",
                        "canonical_negative_prompt",
                        "canonical_generation_settings",
                        "canonical_image_selection",
                    )
                    if key in receipt
                }
                next_run = run.model_copy(
                    update={
                        "run_id": canonical_run_id,
                        "status": status,
                        "outputs": outputs,
                        **canonical_projection,
                    },
                    deep=True,
                )
                refreshed_runs.append(next_run)
                if next_run != run:
                    item_changed = True
            working = item.model_copy(update={"runs": tuple(refreshed_runs)}, deep=True) if item_changed else item
            for receipt in candidates:
                known_ids = {run.run_id for run in working.runs}
                known_keys = {run.request.idempotency_key for run in working.runs}
                discovered = self._discovered_run(sequence, working, receipt)
                if discovered is None:
                    continue
                if discovered.run_id in known_ids or discovered.request.idempotency_key in known_keys:
                    continue
                working = working.model_copy(update={"runs": (*working.runs, discovered)}, deep=True)
                item_changed = True
            resolved_runs = _resolve_parent_output_lineage(working.runs)
            if resolved_runs != working.runs:
                working = working.model_copy(update={"runs": resolved_runs}, deep=True)
                item_changed = True
            if item_changed:
                changed = True
                updates[item.item_id] = working

        if not changed:
            return sequence
        return self._commit_items(sequence, updates)

    def _commit_items(self, sequence: SequenceSnapshot, updates: Mapping[str, SequenceItem]) -> SequenceSnapshot:
        items = tuple(updates.get(item.item_id, item) for item in sequence.items)
        statuses = [item.latest_run.status for item in items if item.latest_run is not None]
        if sequence.status == "archived":
            status = "archived"
        elif not statuses:
            status = "draft"
        elif any(value in {"failed", "error", "cancelled", "quarantined"} for value in statuses):
            status = "failed"
        elif len(statuses) == len(items) and all(value in {"succeeded", "completed"} for value in statuses):
            status = "completed"
        else:
            status = "queued"
        updated = sequence.model_copy(update={"items": items, "status": status, "revision": sequence.revision + 1, "updated_at": _now()}, deep=True)
        return self.store.save_sequence(updated)

    def generate_item(
        self,
        sequence_id: str,
        item_id: str,
        *,
        image_model_selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        variables: Mapping[str, Any] | None = None,
        operation_idempotency_key: str | None = None,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        sequence = self._require(sequence_id)
        self._active(sequence)
        self._expect_revision(sequence, revision)
        item = self._item(sequence, item_id)
        provided_assets = tuple(input_asset_ids)
        input_asset_ids = provided_assets or _item_reference_asset_ids(item)
        updated, _run = self._queue_item(
            sequence,
            item,
            selection_id=image_model_selection_id,
            generation_settings=generation_settings,
            input_asset_ids=input_asset_ids,
            seed=seed,
            variables=variables,
            operation_idempotency_key=operation_idempotency_key,
        )
        return self._commit_items(sequence, {item.item_id: updated})

    async def generate_item_async(
        self,
        sequence_id: str,
        item_id: str,
        *,
        image_model_selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        variables: Mapping[str, Any] | None = None,
        operation_idempotency_key: str | None = None,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        sequence = self._require(sequence_id)
        self._active(sequence)
        self._expect_revision(sequence, revision)
        item = self._item(sequence, item_id)
        provided_assets = tuple(input_asset_ids)
        input_asset_ids = provided_assets or _item_reference_asset_ids(item)
        updated, _run = await self._queue_item_async(
            sequence,
            item,
            selection_id=image_model_selection_id,
            generation_settings=generation_settings,
            input_asset_ids=input_asset_ids,
            seed=seed,
            variables=variables,
            operation_idempotency_key=operation_idempotency_key,
        )
        return self._commit_items(sequence, {item.item_id: updated})

    generate_scene = generate_item
    generate = generate_item

    def regenerate_item(self, sequence_id: str, item_id: str, **kwargs: Any) -> SequenceSnapshot:
        # _queue_item naturally links to the prior run/output.  Keeping this
        # explicit method (rather than replacing generate_item) makes intent
        # visible to API and UI callers.
        return self.generate_item(sequence_id, item_id, **kwargs)

    async def regenerate_item_async(self, sequence_id: str, item_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self.generate_item_async(sequence_id, item_id, **kwargs)

    regenerate_scene = regenerate_item
    regenerate = regenerate_item

    def generate_all(
        self,
        sequence_id: str,
        *,
        image_model_selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        variables: Mapping[str, Any] | None = None,
        operation_idempotency_key: str | None = None,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        sequence = self._require(sequence_id)
        self._active(sequence)
        self._expect_revision(sequence, revision)
        current = sequence
        provided_assets = tuple(input_asset_ids)
        for item in tuple(sequence.items):
            item_assets = provided_assets or _item_reference_asset_ids(item)
            updated, _run = self._queue_item(
                current,
                item,
                selection_id=image_model_selection_id,
                generation_settings=generation_settings,
                input_asset_ids=item_assets,
                seed=(seed + item.ordinal - 1) if seed is not None else None,
                variables=variables,
                operation_idempotency_key=operation_idempotency_key,
            )
            # Persist each successful item immediately.  A later failure
            # leaves a durable partial receipt so retry can reuse canonical
            # item idempotency keys instead of queueing completed items again.
            current = self._commit_items(current, {item.item_id: updated})
        return current

    async def generate_all_async(
        self,
        sequence_id: str,
        *,
        image_model_selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        variables: Mapping[str, Any] | None = None,
        operation_idempotency_key: str | None = None,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        sequence = self._require(sequence_id)
        self._active(sequence)
        self._expect_revision(sequence, revision)
        current = sequence
        provided_assets = tuple(input_asset_ids)
        for item in tuple(sequence.items):
            item_assets = provided_assets or _item_reference_asset_ids(item)
            updated, _run = await self._queue_item_async(
                current,
                item,
                selection_id=image_model_selection_id,
                generation_settings=generation_settings,
                input_asset_ids=item_assets,
                seed=(seed + item.ordinal - 1) if seed is not None else None,
                variables=variables,
                operation_idempotency_key=operation_idempotency_key,
            )
            current = self._commit_items(current, {item.item_id: updated})
        return current

    start_generation = generate_all

    # Templates ----------------------------------------------------------
    def save_as_template(
        self,
        sequence_id: str,
        name: str | None = None,
        *,
        summary: str | None = None,
        operation_idempotency_key: str | None = None,
        scope_salt: str | None = None,
    ) -> SequenceTemplate:
        sequence = self._require(sequence_id)
        title = _text(name or sequence.title, 120)
        if not title:
            raise SequenceError("template name is required")
        # A template contains the editable shape and controls, not previous
        # Run/CAS outputs.  Preserve item IDs in the template record for
        # round-trip inspection; instantiate_template issues fresh IDs.
        items = tuple(SequenceItem.model_validate(_fresh_branch_item_payload(item)) for item in sequence.items)
        key = _validate_operation_idempotency_key(operation_idempotency_key) if operation_idempotency_key is not None else None
        template = SequenceTemplate(
            id=_stable_template_identity(sequence.id, key, scope=scope_salt) if key is not None else _new_id("sqt"),
            name=title,
            summary=_text(summary if summary is not None else sequence.summary, 600),
            source_sequence_id=sequence.id,
            image_model_selection_id=sequence.image_model_selection_id,
            character=_copy(sequence.character),
            common_presets=_copy(sequence.common_presets),
            common_overrides=_copy(sequence.common_overrides),
            provenance=_copy(sequence.provenance),
            variables=_copy(sequence.variables),
            variable_bindings=_copy(sequence.variable_bindings),
            bindings=_copy(sequence.bindings),
            items=items,
        )
        if key is not None:
            # In-memory callers get the same semantic guarantees as the
            # durable Canvas adapter.  PostgreSQL repeats this check against
            # its revision envelope after a process restart.
            receipts = getattr(self.store, "template_creation_receipts", None)
            receipt_key = f"{scope_salt or 'global'}:{key}"
            digest = _template_creation_digest(template)
            if isinstance(receipts, dict):
                existing = receipts.get(receipt_key)
                if existing is not None:
                    existing_id, existing_digest = existing
                    if existing_digest != digest:
                        conflict = SequenceConflict("template save idempotency key was reused with different content")
                        setattr(conflict, "code", "idempotency_conflict")
                        raise conflict
                    replay = self.store.get_template(existing_id)
                    if replay is not None:
                        return replay
        saved = self.store.save_template(template)
        if key is not None:
            receipts = getattr(self.store, "template_creation_receipts", None)
            if isinstance(receipts, dict):
                receipts[f"{scope_salt or 'global'}:{key}"] = (saved.id, _template_creation_digest(saved))
        return saved

    save_template = save_as_template

    def get_template(self, template_id: str) -> SequenceTemplate | None:
        return self.store.get_template(template_id)

    def list_templates(self) -> list[SequenceTemplate]:
        return self.store.list_templates()

    def instantiate_template(
        self,
        template_id: str,
        *,
        variables: Mapping[str, Any] | None = None,
        character: Mapping[str, Any] | None = None,
        image_model_selection_id: str | None = None,
        title: str | None = None,
        scenario_id: str | None = None,
        operation_idempotency_key: str | None = None,
        scope_salt: str | None = None,
    ) -> SequenceSnapshot:
        template = self.store.get_template(template_id)
        if template is None:
            raise TemplateNotFound("sequence template not found")
        merged_variables = normalize_variables(
            {
                **template.variables,
                **template.variable_bindings,
                **template.bindings,
                **normalize_variables(variables),
            }
        )
        # Validate every placeholder before creating a durable sequence.
        payload = template.model_dump(mode="python")
        payload.pop("id", None)
        payload.pop("name", None)
        payload.pop("source_sequence_id", None)
        payload["title"] = _text(title or template.name, 120)
        payload["scenario_id"] = scenario_id
        payload["character"] = _copy(character if character is not None else template.character)
        payload["image_model_selection_id"] = image_model_selection_id or template.image_model_selection_id
        payload["items"] = [_fresh_branch_item_payload(item) for item in template.items]
        payload["variables"] = merged_variables
        # String variables keep their historical eager template rendering.
        # Structured Prompt Component refs stay as identity mappings and their
        # placeholders remain live until a later compile/generate call.
        payload = render_variables(payload, merged_variables, preserve_bindings=True)
        key = _validate_operation_idempotency_key(operation_idempotency_key) if operation_idempotency_key is not None else None
        if key is None:
            payload["id"] = _new_id("seq")
            for item_payload in payload["items"]:
                item_payload["item_id"] = _new_id("sqi")
            return self.create(payload)

        # Keyed instantiations retain fresh branch identities while making
        # retries deterministic.  The internal create key is namespaced by
        # operation type and therefore cannot collide with an unrelated
        # Sequence create that happens to use the same browser key.
        payload["id"] = _stable_template_instantiate_identity(template.id, key, scope=scope_salt)
        for index, item_payload in enumerate(payload["items"]):
            item_payload["item_id"] = _stable_create_item_identity(payload["id"], key, index)
        receipt_key = f"{scope_salt or 'global'}:{key}"
        preview = normalize_sequence(payload)
        digest = _template_instantiation_digest(template.id, preview)
        receipts = getattr(self.store, "template_instantiation_receipts", None)
        if isinstance(receipts, dict):
            existing = receipts.get(receipt_key)
            if existing is not None:
                existing_id, existing_digest = existing
                if existing_digest != digest:
                    conflict = SequenceConflict("template instantiate idempotency key was reused with different content")
                    setattr(conflict, "code", "idempotency_conflict")
                    raise conflict
                replay = self.store.get_sequence(existing_id)
                if replay is not None:
                    return replay
        internal_key = _stable_template_instantiate_operation_key(template.id, key)
        result = self.create(payload, operation_idempotency_key=internal_key)
        if isinstance(receipts, dict):
            receipts[receipt_key] = (result.id, _template_instantiation_digest(template.id, result))
        return result

    instantiate = instantiate_template

    def _require(self, sequence_id: str) -> SequenceSnapshot:
        value = self.store.get_sequence(sequence_id)
        if value is None:
            raise SequenceNotFound("sequence not found")
        return value

    @staticmethod
    def _item(sequence: SequenceSnapshot, item_id: str) -> SequenceItem:
        value = next((item for item in sequence.items if item.item_id == str(item_id)), None)
        if value is None:
            raise SequenceItemNotFound("sequence item not found")
        return value


__all__ = [
    "MAX_SEQUENCE_ITEMS",
    "MAX_SEQUENCE_PROVENANCE_CHARS",
    "MAX_VARIABLES",
    "SequenceError",
    "SequenceNotFound",
    "SequenceItemNotFound",
    "SequenceConflict",
    "TemplateNotFound",
    "SequenceOutput",
    "SequenceRun",
    "SequenceItem",
    "SequenceSnapshot",
    "SequenceTemplate",
    "InMemorySequenceStore",
    "SequenceService",
    "normalize_sequence",
    "sequence_story",
    "merge_inherited_settings",
    "extract_variable_keys",
    "SequencePromptBinding",
    "PromptComponentBinding",
    "PromptComponentRef",
    "normalize_prompt_binding",
    "resolve_prompt_component_binding",
    "normalize_variables",
    "render_variables",
]
