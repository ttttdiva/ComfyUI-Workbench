"""Durable semantic Canvas domain.

The Canvas is deliberately a small orchestration layer.  It stores a typed
multimodal graph and references durable Studio objects; it does not carry raw
Comfy graphs, file paths, credentials, or duplicate media execution state.

The in-memory implementation is used by the contract tests and by the fake
HTTP application.  :class:`PostgresCanvasStore` mirrors the same API and keeps
the persistence boundary intentionally thin so that semantic validation and
CAS/idempotency rules are identical in both implementations.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import IdempotencyConflict, ScopeContext, ScopeViolation, body_digest, opaque_id
from .image_semantics import IMAGE_MAX_TOTAL_INPUT_ASSETS
from .security import reject_secret_or_path


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OPAQUE = re.compile(r"^[a-z][a-z0-9]{1,15}_[A-Za-z0-9_-]{8,160}$")
_IDEMPOTENCY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_MAX_NODES = 500
_MAX_EDGES = 2000
_MAX_GROUPS = 100
_MAX_GRAPH_BYTES = 4 * 1024 * 1024
_MAX_TITLE = 240
_MAX_INSTRUCTION = 100_000
_MAX_REFERENCE_EDGES = 3
_REFERENCE_EDGE_SOURCE_STATUSES = frozenset({"stale", "queued", "running", "failed", "blocked"})
_REFERENCE_SET_CHECKSUM_KEY = "reference_set_checksum"
_BRANCH_OPERATION_KEY = "branch_operation"
_BRANCH_SOURCE_NODE_ID_KEY = "branch_source_node_id"
_BRANCH_SOURCE_BINDING_KEY = "branch_source_binding"
_BRANCH_SOURCE_LINEAGE_KEY = "branch_source_lineage"
_BRANCH_MASK_ASSET_ID_KEY = "branch_mask_asset_id"
_BRANCH_MASK_CHECKSUM_KEY = "branch_mask_checksum"
# A Canvas image/video branch is an exception to the generic candidate-only
# reconcile rule: its first canonical result may be promoted directly to the
# child node.  Keep the marker fields separate from the generic dispatch
# lineage so a parent Run nested in ``branch_source_binding`` can never become
# the active Run for the child.
_BRANCH_TERMINAL_STATUS_KEY = "branch_terminal_status"
_BRANCH_TERMINAL_RUN_ID_KEY = "branch_terminal_run_id"
_BRANCH_TERMINAL_RUN_KEY = "branch_terminal_run"
_BRANCH_TERMINAL_STATUSES = frozenset({"failed", "cancelled", "quarantined"})
_BRANCH_TERMINAL_KEYS = frozenset(
    {
        _BRANCH_TERMINAL_STATUS_KEY,
        _BRANCH_TERMINAL_RUN_ID_KEY,
        _BRANCH_TERMINAL_RUN_KEY,
    }
)
_CANVAS_REFERENCE_CLIENT_KEYS = frozenset(
    {
        "input_asset_ids",
        "attachment_roles",
        "reference_set_checksum",
        "references_checksum",
        "reference_checksum",
        "reference_bindings",
        "reference_lineage",
        "bound_source_type",
        "bound_source_id",
        "bound_source_checksum",
        "bound_run_id",
        "bound_asset_id",
        "bound_output_version_id",
    }
)
_CANVAS_ADD_NODE_FIELDS = frozenset({"node_id", "kind", "title", "instruction", "execution", "branch_source"})
# ``branch_source`` is the one resolver-backed add-node envelope.  It is
# intentionally kept separate from the persisted CanvasNode payload: the
# browser may request a branch by node identity and operation, while the
# server owns the resolved source binding, mask checksum, and image semantic
# envelope that are persisted on the child.
_CANVAS_BRANCH_SOURCE_FIELDS = frozenset({"source_node_id", "operation", "mask_asset_id", "region_plan"})
# Storyboard-to-Canvas conversion is a resolver-backed mutation.  The
# browser may identify the durable Sequence/scene, but it may not send a
# generic ``payload`` envelope (or any of the server-owned Canvas fields).
# Keep this allowlist intentionally narrow so the semantic source remains the
# only authority for the node that is persisted.
_CANVAS_STORYBOARD_SOURCE_FIELDS = frozenset({"sequence_id", "item_id", "revision"})
_CANVAS_STORYBOARD_HINT_FIELDS = frozenset({"node_id", "kind", "title", "instruction", "storyboard_source"})
_CANVAS_UPDATE_NODE_FIELDS = frozenset({"title", "instruction"})
_CANVAS_CONNECT_EDGE_FIELDS = frozenset(
    {"edge_id", "source_node_id", "target_node_id", "source_slot", "target_slot", "relation"}
)
_CANVAS_GROUP_FIELDS = frozenset({"group_id", "id", "title", "node_ids", "order_index"})
_CANVAS_REORDER_GROUP_FIELDS = frozenset({"group_id", "id", "title", "node_ids", "order_index"})
_CANVAS_DISPATCH_LINEAGE_KEYS = frozenset(
    {"run_id", "job_id", "runid", "jobid", "dispatch_receipt", "dispatch_result", "result"}
)
# Generation action payloads are intentionally narrower than the generic
# Canvas action envelope.  The image adapter derives provider/model identity
# from the server-owned execution binding and derives reference inputs from
# pinned graph edges; neither may be forwarded from the caller payload.
_CANVAS_GENERATION_DISPATCH_FIELDS = frozenset(
    {
        "request",
        "prompt",
        "instruction",
        "purpose",
        "negative_prompt",
        "seed",
        "generation_settings",
        "prompt_fragments",
        "preset_ids",
        "size_preset_id",
        "width",
        "height",
        "accept_metered_generation",
        "aspect_ratio",
        "assistant_artifact_id",
        "assistant_revision_id",
        "assistant_revision_checksum",
        "creation_artifact_pin",
    }
)
# Legacy Canvas clients have used a number of free-form aliases for asset,
# output, and reference lineage.  Keep the authority check recursive so an
# adapter envelope cannot hide those values under an arbitrary object/list.
_CANVAS_GENERATION_SAFE_ALIAS_KEYS = frozenset(
    {
        # These are ordinary provider controls, not lineage identities.  The
        # typed image request still validates their values downstream.
        "output_format",
        "output_type",
        "reference_strength",
        "reference_mode",
        "reference_patch_id",
        "reference_start_percent",
        "reference_end_percent",
        "reference_v2_strength",
        "reference_v2_guidance",
        "reference_v2_end",
        "reference_v2_correction",
        "snapref_mode", "snapref_fidelity", *(f"snapref_strength_{i}" for i in range(1, 9)),
        "asset_strength",
    }
)
_CANVAS_VIDEO_BRANCH_CLIENT_KEYS = frozenset(
    {
        # Canvas creates and pins these values at add-node time.  A later
        # Generate action may carry only provider-neutral intent such as
        # request/generation_settings; all source/mode/registry identity is
        # rederived from the immutable child node and VideoStore evidence.
        "branch_operation",
        "branch_source_node_id",
        "branch_source_binding",
        "branch_source_lineage",
        "branch_mask_asset_id",
        "branch_mask_checksum",
        "input_asset_ids",
        "asset_bindings",
        "attachment_roles",
        "image_semantics",
        "input_bindings",
        "h3_mode",
        "native_h3_mode",
        "capability",
        "video_capability",
    }
)
_RAW_GRAPH_KEYS = re.compile(
    r"(?:^|[_-])(raw[_-]?graph|compiled[_-]?graph|graph[_-]?template|file[_-]?path|source[_-]?path|absolute[_-]?path)(?:$|[_-])",
    re.I,
)


def _canvas_apply_key_principal(idempotency_key: str) -> str:
    """Extract the principal encoded by a canonical Canvas Agent Apply key."""

    prefix = "canvas-agent-apply:"
    if not idempotency_key.startswith(prefix):
        raise ValueError("Canvas Agent apply key must use the canonical format")
    parts = idempotency_key.split(":")
    if (
        len(parts) != 3
        or not _SHA256.fullmatch(parts[1])
        or not re.fullmatch(r"^prn_[A-Za-z0-9_-]{8,160}$", parts[2])
    ):
        raise ValueError("Canvas Agent apply key is invalid")
    return parts[2]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _copy(value: Any) -> Any:
    if hasattr(value, "model_copy"):
        return value.model_copy(deep=True)
    return copy.deepcopy(value)


def _assert_id(value: str, prefix: str, field: str) -> str:
    if not isinstance(value, str) or not _OPAQUE.fullmatch(value) or not value.startswith(prefix + "_"):
        raise ValueError(f"{field} must be an opaque {prefix}_ identifier")
    return value


def _assert_optional_id(value: str | None, prefix: str, field: str) -> str | None:
    return None if value is None else _assert_id(value, prefix, field)


def _assert_sha(value: str | None, field: str) -> str | None:
    if value is not None and (not isinstance(value, str) or not _SHA256.fullmatch(value)):
        raise ValueError(f"{field} must be a lowercase SHA-256 checksum")
    return value


def _safe_tree(value: Any, field: str = "canvas") -> None:
    """Reject unsafe payloads and graph/file-shaped data recursively."""

    reject_secret_or_path(value, field)
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            if _RAW_GRAPH_KEYS.search(key_text) or key_text.lower() in {
                "raw_graph",
                "compiled_graph",
                "graph_template",
                "graph",
                "workflow",
                "path",
                "file",
                "filename",
                "url",
                "nodes",
                "edges",
            }:
                raise ValueError(f"raw graph-shaped field is not accepted: {field}.{key_text}")
            _safe_tree(child, f"{field}.{key_text}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _safe_tree(child, f"{field}[{index}]")


def _action_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return dict(value)


def _reject_unknown_action_fields(value: Mapping[str, Any], allowed: frozenset[str], field: str) -> None:
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise ValueError(f"{field} contains server-owned or unknown fields: {', '.join(unknown)}")


def _normalise_payload_key(value: Any) -> str:
    """Canonicalise untrusted JSON keys for authority checks."""

    return re.sub(r"[_-]", "", str(value).lower())


def _contains_dispatch_lineage(value: Any) -> bool:
    tokens = {_normalise_payload_key(key) for key in _CANVAS_DISPATCH_LINEAGE_KEYS}

    def walk(item: Any) -> bool:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if _normalise_payload_key(key) in tokens or walk(child):
                    return True
        elif isinstance(item, (list, tuple, set)):
            return any(walk(child) for child in item)
        return False

    return walk(value)


def _contains_any_key(value: Any, keys: frozenset[str]) -> bool:
    """Return whether an untrusted action payload contains one of ``keys``.

    The Canvas action boundary is recursive because generation settings and
    adapter envelopes are JSON objects.  A browser must not be able to hide a
    server-owned reference input in a nested object and have it reach the
    image adapter.
    """

    # Browser JSON is not required to preserve our snake_case spelling.  The
    # authority boundary therefore compares a small canonical token (case
    # folded, with separators removed) rather than the raw key.  This catches
    # e.g. ``inputAssetIds`` and ``input-asset-ids`` as well as the canonical
    # ``input_asset_ids`` spelling, including when nested in an envelope.
    tokens = {_normalise_payload_key(key) for key in keys}

    def walk(item: Any) -> bool:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if _normalise_payload_key(key) in tokens or walk(child):
                    return True
        elif isinstance(item, (list, tuple, set)):
            return any(walk(child) for child in item)
        return False

    return walk(value)


def _contains_generation_lineage_alias(value: Any) -> bool:
    """Return whether a generation payload carries a lineage-shaped alias.

    ``_contains_any_key`` protects the canonical server-owned names.  Older
    clients also sent less stable forms such as ``assets``,
    ``outputVersionIds``, or ``referenceAssets``.  Those names are not safe
    to merely ignore at a nested adapter boundary: rejecting them prevents a
    caller from accidentally believing that its legacy lineage was applied.
    A few ordinary image controls are explicitly exempted because
    ``generation_settings`` remains an extensible provider-neutral envelope.
    """

    safe_tokens = {
        _normalise_payload_key(key) for key in _CANVAS_GENERATION_SAFE_ALIAS_KEYS
    }

    def looks_like_alias(key: Any) -> bool:
        token = _normalise_payload_key(key)
        if token in safe_tokens:
            return False
        if token in {"lineage", "provenance", "bindings", "references", "assets", "outputs", "attachments", "sources"}:
            return True
        # Keep this deliberately broad: source/output/reference identity is
        # server-derived even when a legacy client adds a vendor prefix.
        return any(
            marker in token
            for marker in ("asset", "output", "reference", "attachment", "source", "lineage", "provenance")
        )

    def walk(item: Any) -> bool:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if looks_like_alias(key) or walk(child):
                    return True
        elif isinstance(item, (list, tuple, set)):
            return any(walk(child) for child in item)
        return False

    return walk(value)


def _is_image_execution_node(node: Any) -> bool:
    """Return whether ``node`` is the Canvas image execution path.

    ``CanvasNode.kind`` describes the semantic surface while
    ``CanvasExecutionBinding.kind`` selects the existing executor.  The
    multi-reference authority boundary applies only when both explicitly
    select the image path; a storyboard/image node routed to another
    executor must retain that executor's historical payload contract.
    """

    return (
        getattr(node, "kind", None) == "image"
        and getattr(getattr(node, "execution", None), "kind", None) == "image"
    )


def _validate_canvas_action_payload(
    action_type: str,
    payload: Mapping[str, Any],
    *,
    image_execution: bool = False,
    video_branch: bool = False,
) -> None:
    """Enforce authority at the mutation input boundary.

    Persisted Canvas models intentionally contain server-owned lineage and
    lifecycle fields.  Generic user/Agent actions may not populate those
    fields directly; dedicated resolver-backed actions and system
    reconciliation are their only authorities.
    """

    values = _action_mapping(payload, "Canvas action payload")
    if action_type == "add_node":
        if "storyboard_source" in values:
            # Conversion from a Sequence/scene is the one supported semantic
            # envelope.  Browser hints are accepted for compatibility but
            # are overwritten by the server-side resolver before persistence.
            if "node" in values or "payload" in values:
                raise ValueError("storyboard_source cannot be combined with a node or generic payload envelope")
            _reject_unknown_action_fields(values, _CANVAS_STORYBOARD_HINT_FIELDS, "add_node")
            source = _action_mapping(values["storyboard_source"], "add_node.storyboard_source")
            _reject_unknown_action_fields(source, _CANVAS_STORYBOARD_SOURCE_FIELDS, "add_node.storyboard_source")
            if "sequence_id" not in source:
                raise ValueError("add_node.storyboard_source requires sequence_id")
            _assert_id(source["sequence_id"], "seq", "storyboard_source.sequence_id")
            if "item_id" in source:
                _assert_id(source["item_id"], "sqi", "storyboard_source.item_id")
            if "revision" not in source:
                raise ValueError("add_node.storyboard_source requires revision")
            revision = source["revision"]
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
                raise ValueError("storyboard_source.revision must be a positive integer")
            return
        branch_source = values.get("branch_source")
        if "node" in values:
            allowed_outer = {"node", "branch_source"} if branch_source is not None else {"node"}
            if set(values) != allowed_outer:
                raise ValueError("add_node node envelope cannot be combined with other fields")
            node = _action_mapping(values["node"], "add_node.node")
            # The branch envelope lives beside the node envelope.  A nested
            # branch_source would make the resolver authority ambiguous.
            node_fields = _CANVAS_ADD_NODE_FIELDS - {"branch_source"}
        else:
            node = values
            node_fields = _CANVAS_ADD_NODE_FIELDS
        _reject_unknown_action_fields(node, node_fields, "add_node")
        if branch_source is not None:
            branch_source = _action_mapping(branch_source, "add_node.branch_source")
            _reject_unknown_action_fields(branch_source, _CANVAS_BRANCH_SOURCE_FIELDS, "add_node.branch_source")
            # Construct the typed envelope at the public action boundary so
            # malformed IDs/operations fail before any resolver is called.
            CanvasBranchSource.model_validate(branch_source)
        return

    if action_type == "update_node":
        selectors = [key for key in ("node_id", "id") if key in values]
        bodies = [key for key in ("changes", "node") if key in values]
        if len(selectors) != 1 or len(bodies) != 1:
            raise ValueError("update_node requires exactly one node selector and one changes object")
        allowed_outer = {selectors[0], bodies[0]}
        if set(values) != allowed_outer:
            raise ValueError("update_node contains conflicting or unknown outer fields")
        changes = _action_mapping(values[bodies[0]], f"update_node.{bodies[0]}")
        if not changes:
            raise ValueError("update_node changes cannot be empty")
        _reject_unknown_action_fields(changes, _CANVAS_UPDATE_NODE_FIELDS, "update_node changes")
        return

    if action_type == "connect_nodes":
        if "edge" in values:
            if set(values) != {"edge"}:
                raise ValueError("connect_nodes edge envelope cannot be combined with other fields")
            edge = _action_mapping(values["edge"], "connect_nodes.edge")
        else:
            edge = values
        _reject_unknown_action_fields(edge, _CANVAS_CONNECT_EDGE_FIELDS, "connect_nodes")
        return

    if action_type == "group_nodes":
        # The canonical wire shape is {"group": {...}}.  Keep accepting the
        # historical flat shape for existing clients, but never merge an
        # envelope with sibling fields and never allow server-owned extras.
        if "group" in values:
            if set(values) != {"group"}:
                raise ValueError("group_nodes group envelope cannot be combined with other fields")
            group = _action_mapping(values["group"], "group_nodes.group")
        else:
            group = values
        _reject_unknown_action_fields(group, _CANVAS_GROUP_FIELDS, "group_nodes")
        selectors = [key for key in ("group_id", "id") if key in group]
        if len(selectors) > 1:
            raise ValueError("group_nodes accepts at most one group selector")
        if selectors:
            _assert_id(group[selectors[0]], "cvg", "group_id")
        if "title" not in group:
            raise ValueError("group_nodes title is required")
        if "node_ids" not in group:
            raise ValueError("group_nodes node_ids are required")
        raw_node_ids = group["node_ids"]
        if not isinstance(raw_node_ids, (list, tuple)):
            raise ValueError("group_nodes node_ids must be an array")
        if not raw_node_ids:
            raise ValueError("group_nodes requires at least one node")
        if len(raw_node_ids) > _MAX_NODES:
            raise ValueError(f"group_nodes supports at most {_MAX_NODES} nodes")
        node_ids = tuple(_assert_id(item, "cvn", "group node ID") for item in raw_node_ids)
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("group_nodes node IDs must be unique")
        if not isinstance(group["title"], str):
            raise ValueError("group_nodes title must be a string")
        # Reuse the semantic title validator without constructing an empty
        # group (CanvasGroup requires at least one member).
        CanvasGroup(group_id="cvg_canvas_group_validation", title=group["title"], node_ids=(node_ids[0],))
        if "order_index" in group:
            order_index = group["order_index"]
            if isinstance(order_index, bool) or not isinstance(order_index, int) or order_index < 0:
                raise ValueError("group_nodes order_index must be a non-negative integer")
        return

    if action_type == "ungroup_nodes":
        selectors = [key for key in ("group_id", "id") if key in values]
        if len(selectors) != 1:
            raise ValueError("ungroup_nodes requires exactly one group selector")
        _reject_unknown_action_fields(values, frozenset({"group_id", "id"}), "ungroup_nodes")
        _assert_id(values[selectors[0]], "cvg", "group_id")
        return

    if action_type == "reorder_group":
        selectors = [key for key in ("group_id", "id") if key in values]
        if len(selectors) != 1:
            raise ValueError("reorder_group requires exactly one group selector")
        _reject_unknown_action_fields(values, _CANVAS_REORDER_GROUP_FIELDS, "reorder_group")
        _assert_id(values[selectors[0]], "cvg", "group_id")
        if "title" in values:
            title = values["title"]
            if not isinstance(title, str):
                raise ValueError("reorder_group title must be a string")
            # Reuse the semantic group's title validator so the rename path
            # has the same max length and secret/path rejection as creation.
            CanvasGroup(group_id="cvg_canvas_group_validation", title=title, node_ids=("cvn_canvas_group_validation",))
        if "node_ids" in values:
            raw_node_ids = values["node_ids"]
            if not isinstance(raw_node_ids, (list, tuple)):
                raise ValueError("reorder_group node_ids must be an array")
            if not raw_node_ids:
                raise ValueError("reorder_group requires at least one node")
            if len(raw_node_ids) > _MAX_NODES:
                raise ValueError(f"reorder_group supports at most {_MAX_NODES} nodes")
            node_ids = tuple(_assert_id(item, "cvn", "group node ID") for item in raw_node_ids)
            if len(node_ids) != len(set(node_ids)):
                raise ValueError("reorder_group node IDs must be unique")
        if "order_index" in values:
            order_index = values["order_index"]
            if isinstance(order_index, bool) or not isinstance(order_index, int) or order_index < 0:
                raise ValueError("reorder_group order_index must be a non-negative integer")
        return

    if action_type in {"generate_node", "regenerate_node"}:
        if _contains_dispatch_lineage(values):
            raise ValueError("generation dispatch lineage is server-issued")
        # Recursive reference/lineage hardening is specific to the server
        # owned image adapter.  Other existing execution adapters historically
        # accepted their own semantic envelopes and must continue to receive
        # those fields unchanged.  The request model cannot know the target
        # node yet, so CanvasStore re-runs this seam with ``image_execution``
        # after resolving the target node.
        if image_execution:
            if _contains_any_key(values, _CANVAS_REFERENCE_CLIENT_KEYS):
                raise ValueError("Canvas reference inputs and lineage are server-issued")
            if _contains_generation_lineage_alias(values):
                raise ValueError("Canvas generation lineage aliases are server-issued")
        if video_branch and _contains_any_key(values, _CANVAS_VIDEO_BRANCH_CLIENT_KEYS):
            raise ValueError("Canvas video branch inputs and mode are server-issued")


def _generation_dispatch_payload(
    payload: Mapping[str, Any],
    reference_dispatch: Mapping[str, Any],
    idempotency_key: str,
    *,
    image_execution: bool = False,
) -> dict[str, Any]:
    """Build the server-owned payload passed to a generation adapter.

    The action payload remains available for audit/idempotency, but only the
    explicit semantic intent fields are copied to the provider boundary.
    ``input_asset_ids``/``attachment_roles`` are added from the validated
    current graph lineage and the action key is always server-owned.
    """

    if image_execution:
        dispatch_payload = {
            key: _copy(payload[key])
            for key in _CANVAS_GENERATION_DISPATCH_FIELDS
            if key in payload
        }
    else:
        # Preserve the pre-3E contract for prompt/H3/video/workflow/etc.
        # adapters: their provider-neutral semantic fields are owned by the
        # existing adapter and must not be dropped by the image-only
        # allowlist.  Dispatch lineage and idempotency remain server-owned
        # below for every execution kind.
        dispatch_payload = {key: _copy(value) for key, value in payload.items()}
    dispatch_payload.update({key: _copy(value) for key, value in reference_dispatch.items()})
    dispatch_payload["idempotency_key"] = idempotency_key
    return dispatch_payload


def _json(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _json(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json(child) for child in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, StrEnum):
        return value.value
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(_json(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_canvas_checksum(canvas_id: str, parent_revision_id: str | None, graph: Any) -> str:
    """Return the immutable revision checksum defined by the Canvas contract."""

    return hashlib.sha256(_canonical({"canvas_id": canvas_id, "parent_revision_id": parent_revision_id, "graph": graph})).hexdigest()


canvas_revision_checksum = canonical_canvas_checksum


CanvasNodeKind = Literal[
    "brief", "text", "script", "storyboard", "image", "video", "audio", "pipeline", "edit", "review", "export", "asset"
]
CanvasNodeStatus = Literal["draft", "ready", "queued", "running", "review", "accepted", "stale", "failed", "blocked"]
CanvasActionType = Literal[
    "add_node", "update_node", "remove_node", "connect_nodes", "disconnect_nodes", "group_nodes", "ungroup_nodes", "reorder_group",
    "bind_existing_output", "adopt_output", "generate_node", "regenerate_node", "submit_review", "request_revision", "run_skill", "apply_agent_plan",
]
CanvasAgentReviewedActionType = Literal[
    "add_node",
    "update_node",
    "remove_node",
    "connect_nodes",
    "disconnect_nodes",
    "group_nodes",
    "ungroup_nodes",
    "reorder_group",
    "bind_existing_output",
    "adopt_output",
    "submit_review",
    "request_revision",
]
CanvasActorType = Literal["user", "agent", "system"]

_CANVAS_AGENT_REVIEWED_ACTIONS = frozenset(
    {
        "add_node",
        "update_node",
        "remove_node",
        "connect_nodes",
        "disconnect_nodes",
        "group_nodes",
        "ungroup_nodes",
        "reorder_group",
        "bind_existing_output",
        "adopt_output",
        "submit_review",
        "request_revision",
    }
)
_CANVAS_DUPLICATE_LINEAGE_KEYS = _CANVAS_DISPATCH_LINEAGE_KEYS | frozenset({"dispatchreceipt", "dispatchresult", "result"})


class CanvasError(ValueError):
    """Base error for malformed semantic Canvas operations."""


class CanvasNotFound(CanvasError):
    pass


class _InternalCanvasNotFound(CanvasNotFound):
    """A verified internal aggregate is outside the public Canvas surface."""


class CanvasRevisionIntegrityError(CanvasError):
    """Raised when a persisted Canvas revision fails its integrity contract.

    Revisions are immutable and their checksum is the CAS token used by every
    mutation.  A row with an unknown checksum (or an invalid graph) must not be
    silently dropped during projection hydration: doing so would make a
    tampered or partially migrated Canvas appear merely missing.  The durable
    adapter accepts only the current canonical checksum.  Unknown or
    pre-canonical rows are rejected so a migration cannot be hidden by a
    read-time projection.
    """


class CanvasRevisionConflict(IdempotencyConflict):
    """Optimistic concurrency conflict for a semantic Canvas mutation."""


class CanvasActionStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class CanvasSourceBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    binding_id: str = Field(default_factory=lambda: opaque_id("cvb"))
    source_type: Literal["asset", "output_version", "run", "prompt_revision", "h3_revision", "h3_application", "video_application", "pipeline_run"]
    source_id: str
    source_checksum: str | None = None
    run_id: str | None = None
    asset_id: str | None = None
    output_version_id: str | None = None
    label: str | None = Field(default=None, max_length=_MAX_TITLE)
    adopted_at: datetime = Field(default_factory=_now)

    @field_validator("binding_id")
    @classmethod
    def binding_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvb", "binding_id")

    @field_validator("source_id")
    @classmethod
    def source_id_safe(cls, value: str) -> str:
        if not isinstance(value, str) or not _OPAQUE.fullmatch(value):
            raise ValueError("source_id must be an opaque identifier")
        return value

    @field_validator("source_checksum")
    @classmethod
    def source_checksum_safe(cls, value: str | None) -> str | None:
        return _assert_sha(value, "source_checksum")

    @field_validator("run_id")
    @classmethod
    def run_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "run", "run_id")

    @field_validator("asset_id")
    @classmethod
    def asset_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "ast", "asset_id")

    @field_validator("output_version_id")
    @classmethod
    def output_version_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "outv", "output_version_id")

    @field_validator("label")
    @classmethod
    def label_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("Canvas source label must not contain NUL")
        reject_secret_or_path(value, "canvas.source.label")
        return value

    @model_validator(mode="after")
    def validate_source_type(self) -> "CanvasSourceBinding":
        expected = {
            "asset": "ast_", "output_version": "outv_", "run": "run_", "prompt_revision": "prv_",
            "h3_revision": "h3r_", "h3_application": "h3a_", "video_application": "vapp_", "pipeline_run": "prun_",
        }
        prefix = expected[self.source_type]
        if not self.source_id.startswith(prefix):
            raise ValueError(f"{self.source_type} source_id has the wrong identifier type")
        if self.source_type == "asset" and self.asset_id is not None and self.asset_id != self.source_id:
            raise ValueError("asset binding lineage must match source_id")
        if self.source_type == "output_version" and self.output_version_id is not None and self.output_version_id != self.source_id:
            raise ValueError("output-version binding lineage must match source_id")
        return self


def _bind_canvas_region_draft(raw: Any, source_asset_id: str) -> dict[str, Any]:
    """利用者はbox/操作だけを渡し、親のAsset identityはserverが解決する。"""

    from .image_semantics import ImageRegionPlan

    if not isinstance(raw, Mapping) or raw.get("kind") != "edit":
        raise ValueError("Canvas region branch requires an edit region plan")
    rows = raw.get("regions")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Canvas region rows are required")
    bound = []
    for item in rows:
        if not isinstance(item, Mapping) or item.get("source_asset_id") is not None:
            raise ValueError("Canvas region source Asset is server-owned")
        row = dict(item)
        if row.get("operation") != "create":
            row["source_asset_id"] = source_asset_id
        bound.append(row)
    plan = ImageRegionPlan.model_validate({**dict(raw), "regions": bound})
    return plan.model_dump(mode="json")


class CanvasBranchSource(BaseModel):
    """Typed, resolver-backed source request for a new media branch.

    This model is an action input only.  The persisted child stores the
    canonical source binding and operation semantics produced by the server;
    it never stores this untrusted request envelope as-is.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_node_id: str
    operation: Literal["inpaint", "ai_edit", "variation", "region_edit", "video_i2va"]
    mask_asset_id: str | None = None
    region_plan: dict[str, Any] | None = None

    @field_validator("source_node_id")
    @classmethod
    def source_node_safe(cls, value: str) -> str:
        return _assert_id(value, "cvn", "branch_source.source_node_id")

    @field_validator("mask_asset_id")
    @classmethod
    def mask_asset_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "ast", "branch_source.mask_asset_id")

    @model_validator(mode="after")
    def operation_mask_consistent(self) -> "CanvasBranchSource":
        if self.operation == "inpaint" and self.mask_asset_id is None:
            raise ValueError("inpaint branch_source requires mask_asset_id")
        if self.operation != "inpaint" and self.mask_asset_id is not None:
            raise ValueError("mask_asset_id is only allowed for an inpaint branch")
        if self.operation == "region_edit":
            _bind_canvas_region_draft(self.region_plan, "ast_canvas_region_validation")
        elif self.region_plan is not None:
            raise ValueError("region_plan is only allowed for a region_edit branch")
        return self


# The implementation spec calls the persisted object ``CanvasBinding`` in
# its ID-prefix table while the typed model is named ``CanvasSourceBinding``.
# Keep both import spellings available without introducing a second Pydantic
# type (which would break checksum/isinstance boundaries).
CanvasBinding = CanvasSourceBinding


class CanvasStaleInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_node_id: str
    expected_source_id: str | None = None
    expected_checksum: str | None = None
    current_source_id: str | None = None
    current_checksum: str | None = None

    @field_validator("source_node_id")
    @classmethod
    def source_node_safe(cls, value: str) -> str:
        return _assert_id(value, "cvn", "source_node_id")

    @field_validator("expected_source_id", "current_source_id")
    @classmethod
    def source_optional_safe(cls, value: str | None) -> str | None:
        if value is not None and (not _OPAQUE.fullmatch(value)):
            raise ValueError("stale source IDs must be opaque")
        return value

    @field_validator("expected_checksum", "current_checksum")
    @classmethod
    def stale_checksum_safe(cls, value: str | None) -> str | None:
        return _assert_sha(value, "stale checksum")


class CanvasExecutionBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["prompt", "image", "h3", "video", "pipeline", "workflow", "manual"]
    workflow_selector_id: str | None = None
    workflow_version_id: str | None = None
    render_profile_id: str | None = None
    provider_id: str | None = None
    model_id: str | None = None
    h3_mode: Literal["T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"] | None = None

    @field_validator("workflow_selector_id")
    @classmethod
    def selector_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "wsl", "workflow_selector_id")

    @field_validator("workflow_version_id")
    @classmethod
    def workflow_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "wfv", "workflow_version_id")

    @field_validator("render_profile_id")
    @classmethod
    def profile_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "rpf", "render_profile_id")

    @field_validator("provider_id", "model_id")
    @classmethod
    def capability_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", value) or ".." in value or "//" in value:
            raise ValueError("provider/model identifier is invalid")
        return value


class CanvasNode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(default_factory=lambda: opaque_id("cvn"))
    kind: CanvasNodeKind
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    instruction: str = Field(default="", max_length=_MAX_INSTRUCTION)
    payload: dict[str, Any] = Field(default_factory=dict)
    execution: CanvasExecutionBinding | None = None
    current_output: CanvasSourceBinding | None = None
    candidates: tuple[CanvasSourceBinding, ...] = ()
    status: CanvasNodeStatus = "draft"
    stale_inputs: tuple[CanvasStaleInput, ...] = ()
    group_id: str | None = None
    order_index: int = Field(default=0, ge=0)

    @field_validator("node_id")
    @classmethod
    def node_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvn", "node_id")

    @field_validator("title", "instruction")
    @classmethod
    def text_safe(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Canvas text must not contain NUL")
        reject_secret_or_path(value, "canvas.node.text")
        return value

    @field_validator("payload")
    @classmethod
    def payload_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        _safe_tree(value, "canvas.node.payload")
        # Force a JSON round-trip now so a non-JSON object cannot enter a
        # revision and fail later during checksum calculation.
        try:
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Canvas payload must be JSON serializable") from exc
        return copy.deepcopy(value)

    @field_validator("group_id")
    @classmethod
    def group_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cvg", "group_id")

    @field_validator("candidates")
    @classmethod
    def candidate_ids_unique(cls, value: tuple[CanvasSourceBinding, ...]) -> tuple[CanvasSourceBinding, ...]:
        ids = [item.binding_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("Canvas candidates must have unique binding IDs")
        return value


class CanvasEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    edge_id: str = Field(default_factory=lambda: opaque_id("cve2"))
    source_node_id: str
    target_node_id: str
    source_slot: str = Field(default="output", min_length=1, max_length=80)
    target_slot: str = Field(default="input", min_length=1, max_length=80)
    relation: Literal["depends_on", "reference", "continuation", "audio", "edit_input"]
    # Server-owned immutable lineage.  Legacy edges may carry only the
    # original ID/checksum pair; Slice 3E reference edges pin the complete
    # typed source and asset/output ancestry.
    bound_source_type: Literal[
        "asset", "output_version", "run", "prompt_revision", "h3_revision",
        "h3_application", "video_application", "pipeline_run",
    ] | None = None
    bound_source_id: str | None = None
    bound_source_checksum: str | None = None
    bound_run_id: str | None = None
    bound_asset_id: str | None = None
    bound_output_version_id: str | None = None

    @field_validator("edge_id")
    @classmethod
    def edge_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cve2", "edge_id")

    @field_validator("source_node_id", "target_node_id")
    @classmethod
    def endpoint_safe(cls, value: str) -> str:
        return _assert_id(value, "cvn", "node endpoint")

    @field_validator("bound_source_id")
    @classmethod
    def bound_source_safe(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE.fullmatch(value):
            raise ValueError("bound_source_id must be opaque")
        return value

    @field_validator("bound_source_checksum")
    @classmethod
    def bound_checksum_safe(cls, value: str | None) -> str | None:
        return _assert_sha(value, "bound_source_checksum")

    @field_validator("bound_run_id")
    @classmethod
    def bound_run_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "run", "bound_run_id")

    @field_validator("bound_asset_id")
    @classmethod
    def bound_asset_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "ast", "bound_asset_id")

    @field_validator("bound_output_version_id")
    @classmethod
    def bound_output_version_id_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "outv", "bound_output_version_id")

    @model_validator(mode="after")
    def bound_lineage_consistent(self) -> "CanvasEdge":
        # Keep the read model permissive for historical generic edges, but any
        # typed lineage that is present must agree with its source type.
        if self.bound_source_type == "asset" and self.bound_asset_id is not None and self.bound_source_id != self.bound_asset_id:
            raise ValueError("asset edge lineage must match bound_source_id")
        if self.bound_source_type == "output_version" and self.bound_output_version_id is not None and self.bound_source_id != self.bound_output_version_id:
            raise ValueError("output-version edge lineage must match bound_source_id")
        if self.bound_source_type == "run" and self.bound_run_id is not None and self.bound_source_id != self.bound_run_id:
            raise ValueError("run edge lineage must match bound_source_id")
        return self


class CanvasGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group_id: str = Field(default_factory=lambda: opaque_id("cvg"))
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    node_ids: tuple[str, ...] = Field(min_length=1)
    order_index: int = Field(default=0, ge=0)

    @field_validator("group_id")
    @classmethod
    def group_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvg", "group_id")

    @field_validator("title")
    @classmethod
    def title_safe(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Canvas group title must not contain NUL")
        reject_secret_or_path(value, "canvas.group.title")
        return value

    @field_validator("node_ids")
    @classmethod
    def group_nodes_safe(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("group node IDs must be unique")
        return tuple(_assert_id(item, "cvn", "group node ID") for item in value)


class CanvasGraph(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    nodes: tuple[CanvasNode, ...] = ()
    edges: tuple[CanvasEdge, ...] = ()
    groups: tuple[CanvasGroup, ...] = ()

    @model_validator(mode="after")
    def graph_is_valid(self) -> "CanvasGraph":
        validate_canvas_graph(self)
        return self


def _validate_initial_canvas_graph(graph: CanvasGraph) -> None:
    """Allow only authority-neutral state in a new Canvas revision."""

    for node in graph.nodes:
        if node.payload:
            raise ValueError("initial Canvas nodes cannot contain server-owned payload")
        if node.current_output is not None:
            raise ValueError("initial Canvas nodes cannot contain a current output")
        if node.candidates:
            raise ValueError("initial Canvas nodes cannot contain candidates")
        if node.status != "draft":
            raise ValueError("initial Canvas nodes must start in draft status")
        if node.stale_inputs:
            raise ValueError("initial Canvas nodes cannot contain stale evidence")
        if node.group_id is not None or node.order_index != 0:
            raise ValueError("initial Canvas nodes cannot contain group placement")
    for edge in graph.edges:
        if any(
            value is not None
            for value in (
                edge.bound_source_type,
                edge.bound_source_id,
                edge.bound_source_checksum,
                edge.bound_run_id,
                edge.bound_asset_id,
                edge.bound_output_version_id,
            )
        ):
            raise ValueError("initial Canvas edges cannot contain output provenance")
        # Strict Slice 3E reference edges are server-pinned mutations.  A new
        # Canvas may still contain ordinary dependency edges, but clients may
        # not seed an unpinned ``output -> reference`` edge in the initial
        # graph and thereby bypass the scoped source resolver.
        if _reference_edge(edge):
            raise ValueError("initial Canvas graphs cannot contain unpinned reference edges")
    if graph.groups:
        raise ValueError("initial Canvas graphs cannot contain groups")


_INTERNAL_CANVAS_MARKERS = frozenset(
    {
        "generation_sequence",
        "generation_sequence_template",
        "generation_scenario",
        "generation_situation",
    }
)


def internal_canvas_marker(graph: CanvasGraph | Mapping[str, Any]) -> str | None:
    """Return the reserved aggregate marker carried by an internal Canvas.

    Sequence/Scenario adapters reuse the Canvas tables as a durable JSONB
    envelope.  Those rows are implementation details, not semantic Canvases,
    and must never be exposed through the public Canvas service.
    """

    raw_nodes: Any = graph.nodes if isinstance(graph, CanvasGraph) else graph.get("nodes", ())
    for raw_node in raw_nodes or ():
        payload = raw_node.payload if isinstance(raw_node, CanvasNode) else raw_node.get("payload") if isinstance(raw_node, Mapping) else None
        if not isinstance(payload, Mapping):
            continue
        for marker in _INTERNAL_CANVAS_MARKERS:
            if marker in payload:
                return marker
    return None


class CanvasDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canvas_id: str = Field(default_factory=lambda: opaque_id("cvs"))
    principal_id: str
    workspace_id: str
    project_id: str
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    brief: str = Field(default="", max_length=_MAX_INSTRUCTION)
    current_revision_id: str | None = None
    current_revision_checksum: str | None = None
    status: Literal["draft", "active", "completed", "archived"] = "active"
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @field_validator("canvas_id")
    @classmethod
    def canvas_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvs", "canvas_id")

    @field_validator("principal_id")
    @classmethod
    def principal_safe(cls, value: str) -> str:
        return _assert_id(value, "prn", "principal_id")

    @field_validator("workspace_id")
    @classmethod
    def workspace_safe(cls, value: str) -> str:
        return _assert_id(value, "wsp", "workspace_id")

    @field_validator("project_id")
    @classmethod
    def project_safe(cls, value: str) -> str:
        return _assert_id(value, "prj", "project_id")

    @field_validator("current_revision_id")
    @classmethod
    def current_revision_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cvr", "current_revision_id")

    @field_validator("current_revision_checksum")
    @classmethod
    def current_checksum_safe(cls, value: str | None) -> str | None:
        return _assert_sha(value, "current_revision_checksum")

    @field_validator("title", "brief")
    @classmethod
    def document_text_safe(cls, value: str) -> str:
        reject_secret_or_path(value, "canvas.document")
        return value


class CanvasRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    revision_id: str = Field(default_factory=lambda: opaque_id("cvr"))
    canvas_id: str
    principal_id: str
    workspace_id: str
    project_id: str
    revision: int = Field(ge=1)
    parent_revision_id: str | None = None
    graph: CanvasGraph
    change_summary: tuple[str, ...] = ()
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_by: CanvasActorType
    created_at: datetime = Field(default_factory=_now)

    @field_validator("revision_id")
    @classmethod
    def revision_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvr", "revision_id")

    @field_validator("canvas_id")
    @classmethod
    def canvas_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvs", "canvas_id")

    @field_validator("principal_id")
    @classmethod
    def principal_id_safe(cls, value: str) -> str:
        return _assert_id(value, "prn", "principal_id")

    @field_validator("workspace_id")
    @classmethod
    def workspace_id_safe(cls, value: str) -> str:
        return _assert_id(value, "wsp", "workspace_id")

    @field_validator("project_id")
    @classmethod
    def project_id_safe(cls, value: str) -> str:
        return _assert_id(value, "prj", "project_id")

    @field_validator("parent_revision_id")
    @classmethod
    def parent_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cvr", "parent_revision_id")

    @model_validator(mode="after")
    def checksum_is_canonical(self) -> "CanvasRevision":
        expected = canonical_canvas_checksum(self.canvas_id, self.parent_revision_id, self.graph)
        if self.checksum != expected:
            raise ValueError("Canvas revision checksum does not match canonical graph")
        for item in self.change_summary:
            reject_secret_or_path(item, "canvas.change_summary")
        return self


class CanvasNodeLayout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float
    y: float
    width: float | None = None
    height: float | None = None

    @model_validator(mode="after")
    def finite_layout(self) -> "CanvasNodeLayout":
        for name in ("x", "y", "width", "height"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError("Canvas layout coordinates must be finite")
            if name in {"width", "height"} and value is not None and value <= 0:
                raise ValueError("Canvas layout dimensions must be positive")
        return self


class CanvasGroupLayout(BaseModel):
    """Durable display geometry for one semantic Canvas group/frame.

    Group membership and the frame title remain part of ``CanvasGraph`` and
    therefore of the immutable semantic revision.  This model is deliberately
    display-only: moving or resizing a frame updates ``CanvasLayout`` without
    creating a new semantic revision.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Keep these bounds in lockstep with the HTTP/OpenAPI layout contract.
    # They are intentionally finite and bounded so a malformed client cannot
    # poison a durable JSONB layout row or cause unbounded canvas rendering.
    x: float = Field(ge=-1_000_000, le=1_000_000)
    y: float = Field(ge=-1_000_000, le=1_000_000)
    width: float = Field(gt=0, le=100_000)
    height: float = Field(gt=0, le=100_000)

    @model_validator(mode="after")
    def finite_layout(self) -> "CanvasGroupLayout":
        for name in ("x", "y", "width", "height"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError("Canvas group layout coordinates must be finite")
            if name in {"width", "height"} and value <= 0:
                raise ValueError("Canvas group layout dimensions must be positive")
        return self


class CanvasViewport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = 0.0
    y: float = 0.0
    zoom: float = 1.0

    @model_validator(mode="after")
    def finite_viewport(self) -> "CanvasViewport":
        if not all(math.isfinite(value) for value in (self.x, self.y, self.zoom)) or self.zoom <= 0:
            raise ValueError("Canvas viewport must contain finite positive zoom")
        return self


class CanvasLayout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canvas_id: str
    revision: int = Field(ge=1)
    nodes: dict[str, CanvasNodeLayout] = Field(default_factory=dict)
    # Group/frame geometry is additive to the existing node-only layout JSON.
    # Older rows and clients omit this field and hydrate as an empty mapping.
    groups: dict[str, CanvasGroupLayout] = Field(default_factory=dict)
    viewport: CanvasViewport = Field(default_factory=CanvasViewport)
    updated_at: datetime = Field(default_factory=_now)

    @field_validator("canvas_id")
    @classmethod
    def canvas_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cvs", "canvas_id")

    @field_validator("nodes")
    @classmethod
    def layout_node_ids_safe(cls, value: dict[str, CanvasNodeLayout]) -> dict[str, CanvasNodeLayout]:
        return {_assert_id(key, "cvn", "layout node ID"): item for key, item in value.items()}

    @field_validator("groups")
    @classmethod
    def layout_group_ids_safe(cls, value: dict[str, CanvasGroupLayout]) -> dict[str, CanvasGroupLayout]:
        if len(value) > _MAX_GROUPS:
            raise ValueError(f"Canvas layout has at most {_MAX_GROUPS} group frames")
        return {_assert_id(key, "cvg", "layout group ID"): item for key, item in value.items()}

    @property
    def layout_revision(self) -> int:
        """Compatibility name used by the SQL/API layout envelope."""

        return self.revision


class CanvasActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: CanvasActionType
    expected_revision_checksum: str
    idempotency_key: str
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("expected_revision_checksum")
    @classmethod
    def expected_checksum_safe(cls, value: str) -> str:
        return _assert_sha(value, "expected_revision_checksum") or value

    @field_validator("idempotency_key")
    @classmethod
    def idem_safe(cls, value: str) -> str:
        if not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid Canvas idempotency key")
        return value

    @field_validator("payload")
    @classmethod
    def action_payload_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        _safe_tree(value, "canvas.action.payload")
        try:
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Canvas action payload must be JSON serializable") from exc
        return copy.deepcopy(value)

    @model_validator(mode="after")
    def action_authority_safe(self) -> "CanvasActionRequest":
        _validate_canvas_action_payload(self.action_type, self.payload)
        return self


class CanvasAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = Field(default_factory=lambda: opaque_id("cva"))
    canvas_id: str
    principal_id: str
    workspace_id: str
    project_id: str
    actor_type: CanvasActorType
    action_type: CanvasActionType
    request: dict[str, Any]
    request_digest: str
    base_revision_id: str
    base_revision_checksum: str
    result_revision_id: str | None = None
    result_json: dict[str, Any] | None = None
    status: CanvasActionStatus = CanvasActionStatus.SUCCEEDED
    idempotency_key: str
    error_code: str | None = None
    created_at: datetime = Field(default_factory=_now)
    completed_at: datetime | None = Field(default_factory=_now)

    @field_validator("action_id")
    @classmethod
    def action_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cva", "action_id")

    @field_validator("canvas_id")
    @classmethod
    def action_canvas_safe(cls, value: str) -> str:
        return _assert_id(value, "cvs", "canvas_id")

    @field_validator("principal_id")
    @classmethod
    def action_principal_safe(cls, value: str) -> str:
        return _assert_id(value, "prn", "principal_id")

    @field_validator("workspace_id")
    @classmethod
    def action_workspace_safe(cls, value: str) -> str:
        return _assert_id(value, "wsp", "workspace_id")

    @field_validator("project_id")
    @classmethod
    def action_project_safe(cls, value: str) -> str:
        return _assert_id(value, "prj", "project_id")

    @field_validator("base_revision_id", "result_revision_id")
    @classmethod
    def action_revision_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cvr", "action revision")

    @field_validator("request_digest", "base_revision_checksum")
    @classmethod
    def action_checksum_safe(cls, value: str) -> str:
        return _assert_sha(value, "action checksum") or value

    @field_validator("idempotency_key")
    @classmethod
    def action_idempotency_safe(cls, value: str) -> str:
        if not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid Canvas idempotency key")
        return value

    @model_validator(mode="after")
    def action_request_safe(self) -> "CanvasAction":
        _safe_tree(self.request, "canvas.action.request")
        if self.result_json is not None:
            _safe_tree(self.result_json, "canvas.action.result")
        return self


class CanvasEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(default_factory=lambda: opaque_id("cve"))
    canvas_id: str
    action_id: str | None = None
    node_id: str | None = None
    principal_id: str
    workspace_id: str
    project_id: str
    sequence: int = Field(ge=1)
    event_type: str = Field(min_length=1, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)

    @field_validator("event_id")
    @classmethod
    def event_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cve", "event_id")

    @field_validator("canvas_id")
    @classmethod
    def event_canvas_safe(cls, value: str) -> str:
        return _assert_id(value, "cvs", "canvas_id")

    @field_validator("action_id")
    @classmethod
    def event_action_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cva", "action_id")

    @field_validator("node_id")
    @classmethod
    def event_node_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cvn", "node_id")

    @field_validator("principal_id")
    @classmethod
    def event_principal_safe(cls, value: str) -> str:
        return _assert_id(value, "prn", "principal_id")

    @field_validator("workspace_id")
    @classmethod
    def event_workspace_safe(cls, value: str) -> str:
        return _assert_id(value, "wsp", "workspace_id")

    @field_validator("project_id")
    @classmethod
    def event_project_safe(cls, value: str) -> str:
        return _assert_id(value, "prj", "project_id")

    @field_validator("payload")
    @classmethod
    def event_payload_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        _safe_tree(value, "canvas.event.payload")
        return value


class CanvasAgentActionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: CanvasAgentReviewedActionType
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("payload")
    @classmethod
    def plan_payload_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        _safe_tree(value, "canvas.agent.payload")
        return copy.deepcopy(value)

    @model_validator(mode="after")
    def plan_action_authority_safe(self) -> "CanvasAgentActionSpec":
        _validate_canvas_action_payload(self.action_type, self.payload)
        return self


class CanvasAgentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_id: str = Field(default_factory=lambda: opaque_id("cap"))
    canvas_id: str | None = None
    base_canvas_revision_id: str
    base_canvas_checksum: str
    summary: str = Field(default="", max_length=_MAX_INSTRUCTION)
    actions: tuple[CanvasAgentActionSpec, ...]
    created_by: Literal["agent", "user", "system"] = "agent"
    created_at: datetime = Field(default_factory=_now)

    @field_validator("plan_id")
    @classmethod
    def plan_id_safe(cls, value: str) -> str:
        return _assert_id(value, "cap", "plan_id")

    @field_validator("canvas_id")
    @classmethod
    def plan_canvas_safe(cls, value: str | None) -> str | None:
        return _assert_optional_id(value, "cvs", "canvas_id")

    @field_validator("base_canvas_revision_id")
    @classmethod
    def plan_revision_safe(cls, value: str) -> str:
        return _assert_id(value, "cvr", "base_canvas_revision_id")

    @field_validator("base_canvas_checksum")
    @classmethod
    def plan_checksum_safe(cls, value: str) -> str:
        return _assert_sha(value, "base_canvas_checksum") or value

    @field_validator("summary")
    @classmethod
    def plan_summary_safe(cls, value: str) -> str:
        reject_secret_or_path(value, "canvas.agent.summary")
        return value


class CanvasActionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: CanvasAction
    revision: CanvasRevision
    event: CanvasEvent

    @property
    def action_id(self) -> str:
        return self.action.action_id

    @property
    def revision_id(self) -> str:
        return self.revision.revision_id


def validate_canvas_graph(graph: CanvasGraph | Mapping[str, Any]) -> CanvasGraph:
    """Validate graph topology, limits, safe payloads, and stable references."""

    # Avoid recursive model validation when called from CanvasGraph's validator.
    typed = graph if isinstance(graph, CanvasGraph) else CanvasGraph.model_validate(graph)
    if len(typed.nodes) > _MAX_NODES:
        raise ValueError(f"Canvas graph has at most {_MAX_NODES} nodes")
    if len(typed.edges) > _MAX_EDGES:
        raise ValueError(f"Canvas graph has at most {_MAX_EDGES} edges")
    if len(typed.groups) > _MAX_GROUPS:
        raise ValueError(f"Canvas graph has at most {_MAX_GROUPS} groups")
    node_ids = [item.node_id for item in typed.nodes]
    edge_ids = [item.edge_id for item in typed.edges]
    group_ids = [item.group_id for item in typed.groups]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("Canvas node IDs must be unique")
    if len(edge_ids) != len(set(edge_ids)):
        raise ValueError("Canvas edge IDs must be unique")
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Canvas group IDs must be unique")
    node_set = set(node_ids)
    for edge in typed.edges:
        if edge.source_node_id not in node_set or edge.target_node_id not in node_set:
            raise ValueError("Canvas edge endpoint does not exist")
        if edge.source_node_id == edge.target_node_id:
            raise ValueError("Canvas graph cannot contain a self-edge")
    exact_edges = {(e.source_node_id, e.target_node_id, e.source_slot, e.target_slot, e.relation) for e in typed.edges}
    if len(exact_edges) != len(typed.edges):
        raise ValueError("Canvas graph contains duplicate edges")
    for group in typed.groups:
        if any(node_id not in node_set for node_id in group.node_ids):
            raise ValueError("Canvas group contains an unknown node")
    group_set = set(group_ids)
    for node in typed.nodes:
        if node.group_id is not None and node.group_id not in group_set:
            raise ValueError("Canvas node references an unknown group")
    # Group membership is a bidirectional semantic relation.  A frame claims
    # exactly the nodes whose ``group_id`` points back to it, and the ordered
    # tuple is mirrored by each member's normalized ``order_index``.  Keeping
    # this invariant at graph hydration prevents stale/forged group state from
    # leaking into the layout or conversion surfaces.
    memberships: dict[str, str] = {}
    for group in typed.groups:
        for node_id in group.node_ids:
            previous = memberships.setdefault(node_id, group.group_id)
            if previous != group.group_id:
                raise ValueError("Canvas node cannot belong to multiple groups")
            node = next(item for item in typed.nodes if item.node_id == node_id)
            # Existing durable rows predate the ordered member index and may
            # carry the default zero for every member.  Membership itself is
            # authoritative here; action mutations normalize order_index for
            # newly-created/changed groups without invalidating those rows.
            if node.group_id != group.group_id:
                raise ValueError("Canvas group membership is inconsistent")
    for node in typed.nodes:
        if node.group_id is None:
            if node.order_index != 0:
                raise ValueError("ungrouped Canvas nodes must have order_index 0")
        elif memberships.get(node.node_id) != node.group_id:
            raise ValueError("Canvas group membership is inconsistent")
    # All execution-bearing edges participate in the dependency DAG.
    outgoing: dict[str, set[str]] = defaultdict(set)
    indegree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    for edge in typed.edges:
        if edge.target_node_id not in outgoing[edge.source_node_id]:
            outgoing[edge.source_node_id].add(edge.target_node_id)
            indegree[edge.target_node_id] += 1
    queue = deque(node_id for node_id, degree in indegree.items() if degree == 0)
    visited = 0
    while queue:
        current = queue.popleft()
        visited += 1
        for target in outgoing[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    if visited != len(node_ids):
        raise ValueError("Canvas dependency graph contains a cycle")
    encoded = _canonical(typed)
    if len(encoded) > _MAX_GRAPH_BYTES:
        raise ValueError("Canvas graph JSON exceeds 4 MiB")
    return typed


def _normalize_new_canvas_graph(graph: CanvasGraph) -> CanvasGraph:
    """Return the strict graph shape written by a new semantic revision.

    Every current mutation (or duplication) has a deterministic,
    bidirectional member order. Empty groups are invalid at the model boundary
    and are never projected into a new revision.
    """

    typed = graph if isinstance(graph, CanvasGraph) else CanvasGraph.model_validate(graph)
    groups = typed.groups
    order_by_node: dict[str, tuple[str, int]] = {
        node_id: (group.group_id, position)
        for group in groups
        for position, node_id in enumerate(group.node_ids)
    }
    normalized_nodes = tuple(
        node.model_copy(
            update={
                "group_id": order_by_node[node.node_id][0],
                "order_index": order_by_node[node.node_id][1],
            }
        )
        if node.node_id in order_by_node
        else node
        for node in typed.nodes
    )
    normalized = CanvasGraph.model_validate(
        {
            "schema_version": typed.schema_version,
            "nodes": normalized_nodes,
            "edges": typed.edges,
            "groups": groups,
        }
    )
    # Keep the seam explicit: if a future change bypasses the normalisation
    # above, fail before a non-canonical graph can enter an immutable row.
    node_by_id = {node.node_id: node for node in normalized.nodes}
    for group in normalized.groups:
        for position, node_id in enumerate(group.node_ids):
            member = node_by_id[node_id]
            if member.group_id != group.group_id or member.order_index != position:
                raise ValueError("new Canvas group member order is not canonical")
    return normalized


def _scope_key(scope: ScopeContext) -> tuple[str, str, str]:
    if scope.project_id is None:
        raise ScopeViolation("Canvas requires a project scope")
    return scope.principal_id, scope.workspace_id, scope.project_id


def _extract_payload(payload: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in payload:
            return payload[name]
    return None


def _reference_edge(edge: CanvasEdge) -> bool:
    """Whether an edge is a Slice 3E multi-reference relation."""

    return edge.relation == "reference" and edge.source_slot == "output" and edge.target_slot == "reference"


def _branch_edge(edge: CanvasEdge) -> bool:
    """Whether an edge is a typed, server-pinned image branch input."""

    return _branch_input_edge(edge) and edge.bound_source_type is not None


def _branch_input_edge(edge: CanvasEdge) -> bool:
    """Whether an edge has the structural shape of a branch input."""

    return edge.relation == "edit_input" and edge.source_slot == "output" and edge.target_slot == "input"


def _branch_node(node: CanvasNode) -> bool:
    """Whether a node carries the server-owned branch marker."""

    return isinstance(node.payload.get(_BRANCH_OPERATION_KEY), str)


def _reference_edges(edges: list[CanvasEdge] | tuple[CanvasEdge, ...], target_node_id: str) -> list[CanvasEdge]:
    return [edge for edge in edges if edge.target_node_id == target_node_id and _reference_edge(edge)]


def _binding_lineage(binding: CanvasSourceBinding) -> dict[str, Any]:
    """Extract only the immutable lineage that a CanvasEdge pins."""

    return {
        "bound_source_type": binding.source_type,
        "bound_source_id": binding.source_id,
        "bound_source_checksum": binding.source_checksum,
        "bound_run_id": binding.run_id,
        "bound_asset_id": binding.asset_id,
        "bound_output_version_id": binding.output_version_id,
    }


def _edge_lineage(edge: CanvasEdge) -> dict[str, Any]:
    return {
        "bound_source_type": edge.bound_source_type,
        "bound_source_id": edge.bound_source_id,
        "bound_source_checksum": edge.bound_source_checksum,
        "bound_run_id": edge.bound_run_id,
        "bound_asset_id": edge.bound_asset_id,
        "bound_output_version_id": edge.bound_output_version_id,
    }


def _edge_matches_binding(edge: CanvasEdge, binding: CanvasSourceBinding, *, strict: bool = False) -> bool:
    """Compare an edge pin with a current adopted binding.

    Generic historical edges use only ``bound_source_id`` and checksum.  The
    3E strict path requires every lineage field, including the source type and
    asset/output ancestry, to match exactly.
    """

    expected = _binding_lineage(binding)
    actual = _edge_lineage(edge)
    if strict:
        return actual == expected
    return (
        edge.bound_source_id == binding.source_id
        and edge.bound_source_checksum == binding.source_checksum
    )


def _reference_lineage_material(edge: CanvasEdge) -> dict[str, Any]:
    """Return the Canvas-local-ID-free material for one reference edge."""

    return {
        "source_type": edge.bound_source_type,
        "source_id": edge.bound_source_id,
        "source_checksum": edge.bound_source_checksum,
        "run_id": edge.bound_run_id,
        "asset_id": edge.bound_asset_id,
        "output_version_id": edge.bound_output_version_id,
    }


def _reference_lineage_sort_key(edge: CanvasEdge) -> bytes:
    """Sort reference edges by the same canonical material used in checksums."""

    return _canonical(_reference_lineage_material(edge))


def _reference_set_checksum(edges: list[CanvasEdge] | tuple[CanvasEdge, ...], target_node_id: str) -> str:
    """Compute the canonical checksum for one configured reference set.

    Reference inputs are an unordered set at the provider boundary.  The
    checksum therefore contains only the immutable source lineage and never
    Canvas-local node/edge IDs or slot metadata.  The empty set has a stable
    digest as well; a missing persisted value on pre-3E rows is interpreted as
    this digest by stale recomputation.
    """

    selected = sorted(
        _reference_edges(edges, target_node_id),
        key=_reference_lineage_sort_key,
    )
    material = [_reference_lineage_material(edge) for edge in selected]
    return hashlib.sha256(_canonical(material)).hexdigest()


def _dispatch_linkage(value: Any) -> dict[str, str]:
    """Extract server-issued run/job identity from a dispatch receipt.

    Dispatch adapters return a few compatible shapes (``RunCreateResult``, a
    PromptGenerationJob, or a small mapping).  Only opaque run/job IDs are
    copied into the semantic node payload; output-version IDs are deliberately
    excluded because worker reconciliation must re-read the canonical Run.
    """

    found: dict[str, str] = {}
    visited: set[int] = set()

    def walk(item: Any) -> None:
        if item is None or id(item) in visited:
            return
        visited.add(id(item))
        if isinstance(item, BaseModel):
            walk(item.model_dump(mode="python"))
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                key_text = str(key).lower()
                if key_text in {"run_id", "runid"} and isinstance(child, str) and child.startswith("run_"):
                    found.setdefault("run_id", child)
                elif key_text in {"job_id", "jobid"} and isinstance(child, str) and child:
                    found.setdefault("job_id", child)
                elif key_text == "id" and isinstance(child, str) and child.startswith("run_"):
                    found.setdefault("run_id", child)
                elif key_text == "id" and isinstance(child, str) and child.startswith(("pgj_", "h3j_", "vjob_", "job_")):
                    found.setdefault("job_id", child)
                else:
                    walk(child)
            return
        for name in ("run_id", "job_id"):
            child = getattr(item, name, None)
            if name == "run_id" and isinstance(child, str) and child.startswith("run_"):
                found.setdefault(name, child)
            elif name == "job_id" and isinstance(child, str) and child:
                found.setdefault(name, child)
        for name in ("run", "result", "job"):
            walk(getattr(item, name, None))

    walk(value)
    return found


_BRANCH_DISPATCH_WRAPPERS = frozenset(
    {
        "dispatch",
        "dispatch_result",
        "dispatch_receipt",
        "run",
        "result",
        "job",
    }
)


def _branch_dispatch_linkage(value: Any) -> dict[str, str] | None:
    """Read branch dispatch IDs through a bounded receipt envelope.

    A branch payload contains an immutable ``branch_source_binding`` that may
    itself carry the parent Run ID.  The generic ``_dispatch_linkage`` walker
    is intentionally recursive for legacy adapters, but using it for a branch
    lets arbitrary nested objects claim that parent ID.  Branches therefore
    inspect only direct Run/job fields and a small set of known receipt
    wrappers.  Direct fields win over wrappers; conflicting values at the same
    level or across wrappers return ``None`` as an ambiguity signal.
    """

    def direct(item: Any) -> tuple[dict[str, str], bool]:
        found: dict[str, str] = {}
        ambiguous = False

        def put(name: str, candidate: Any) -> None:
            nonlocal ambiguous
            if candidate is None:
                return
            if not isinstance(candidate, str) or not candidate:
                ambiguous = True
                return
            if name == "run_id":
                if not _OPAQUE.fullmatch(candidate) or not candidate.startswith("run_"):
                    ambiguous = True
                    return
            elif not _OPAQUE.fullmatch(candidate):
                ambiguous = True
                return
            previous = found.get(name)
            if previous is not None and previous != candidate:
                ambiguous = True
                return
            found[name] = candidate

        if isinstance(item, Mapping):
            for key, candidate in item.items():
                token = _normalise_payload_key(key)
                if token == "runid":
                    put("run_id", candidate)
                elif token == "jobid":
                    put("job_id", candidate)
                elif token == "id" and isinstance(candidate, str):
                    if candidate.startswith("run_"):
                        put("run_id", candidate)
                    elif candidate.startswith(("pgj_", "h3j_", "vjob_", "job_")):
                        put("job_id", candidate)
        else:
            for name in ("run_id", "job_id"):
                put(name, getattr(item, name, None))
            candidate = getattr(item, "id", None)
            if isinstance(candidate, str):
                if candidate.startswith("run_"):
                    put("run_id", candidate)
                elif candidate.startswith(("pgj_", "h3j_", "vjob_", "job_")):
                    put("job_id", candidate)
        return found, ambiguous

    def walk(item: Any, *, seen: set[int]) -> tuple[dict[str, str], bool]:
        if item is None or id(item) in seen:
            return {}, False
        seen.add(id(item))
        found, ambiguous = direct(item)
        if ambiguous:
            return {}, True
        # Direct server-issued fields have priority.  In particular, an outer
        # ``run_id`` must win over any wrapper object that happens to contain
        # a branch source binding or another historical receipt.
        if found:
            return found, False

        children: list[Any] = []
        if isinstance(item, Mapping):
            for key, child in item.items():
                token = _normalise_payload_key(key)
                if token in {"branchsource", "branchsourcebinding", "branchsourcelineage"}:
                    continue
                if token in {_normalise_payload_key(name) for name in _BRANCH_DISPATCH_WRAPPERS}:
                    children.append(child)
        else:
            for name in _BRANCH_DISPATCH_WRAPPERS:
                child = getattr(item, name, None)
                if child is not None:
                    children.append(child)
        for child in children:
            nested, child_ambiguous = walk(child, seen=seen)
            if child_ambiguous:
                return {}, True
            for name, candidate in nested.items():
                previous = found.get(name)
                if previous is not None and previous != candidate:
                    return {}, True
                found[name] = candidate
        return found, False

    found, ambiguous = walk(value, seen=set())
    return None if ambiguous else found


def _node_declared_linkage(node: CanvasNode) -> set[str]:
    """Return explicit run/job lineage declared by a Canvas node."""

    linkage: set[str] = set()
    for key in ("run_id", "job_id", "runId", "jobId"):
        value = node.payload.get(key)
        if isinstance(value, str) and value:
            linkage.add(value)
    linkage.update(_dispatch_linkage(node.payload).values())
    return linkage


def _node_active_dispatch_linkage(node: CanvasNode) -> dict[str, str]:
    """Return only the active dispatch identity for one Canvas node.

    Branch nodes also persist the immutable parent binding.  That binding may
    contain the parent Run ID, so recursively walking the entire payload is
    unsafe during reconciliation: a completion for the parent could otherwise
    be mistaken for a completion for the child.  The active dispatch fields
    are written at the payload root by ``_apply_action``.  Keep support for
    the two historical receipt envelopes, but never walk the branch source
    binding itself.
    """

    payload = node.payload if isinstance(node.payload, Mapping) else {}
    linkage = _branch_dispatch_linkage(payload)
    return linkage if linkage is not None else {}


def _branch_terminal_recovery_matches(
    node: CanvasNode,
    *,
    run_id: str | None,
    job_id: str | None,
) -> bool:
    """Allow only the exact terminal branch Run/job to be retried.

    A failed branch is normally terminal and therefore outside the reconcile
    scan.  The existing retry endpoint reuses the same canonical Run, so the
    terminal marker is the only narrow recovery hint that may reopen this
    branch.  Keep the comparison exact; action receipts, active linkage, and
    the branch pin remain the authorities for the subsequent validation.
    """

    if node.status != "failed" or not _branch_node(node):
        return False
    payload = node.payload if isinstance(node.payload, Mapping) else {}
    if _status_text(payload.get(_BRANCH_TERMINAL_STATUS_KEY)) not in _BRANCH_TERMINAL_STATUSES:
        return False
    terminal_run_id = payload.get(_BRANCH_TERMINAL_RUN_ID_KEY)
    if not isinstance(terminal_run_id, str) or not _OPAQUE.fullmatch(terminal_run_id):
        return False
    notifications = {
        value
        for value in (run_id, job_id)
        if isinstance(value, str) and value
    }
    return terminal_run_id in notifications


def _clear_branch_terminal_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the old system terminal marker after a verified retry success."""

    return {key: value for key, value in payload.items() if key not in _BRANCH_TERMINAL_KEYS}


def _mapping_value(value: Any, *names: str, default: Any = None) -> Any:
    """Read one field from a mapping or a small persisted/domain object."""

    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
        return default
    for name in names:
        candidate = getattr(value, name, None)
        if candidate is not None:
            return candidate
    return default


def _status_text(value: Any) -> str | None:
    """Normalise enum/string status values at existing-store boundaries."""

    if value is None:
        return None
    raw = getattr(value, "value", value)
    return str(raw).strip().lower() if raw is not None else None


def _generation_action_node_id(action: Any) -> str | None:
    """Extract the target node from a durable generation action receipt."""

    request = _mapping_value(action, "request", "request_json", default={})
    if not isinstance(request, Mapping):
        return None
    payload = request.get("payload")
    if isinstance(payload, Mapping):
        candidate = payload.get("node_id") or payload.get("id")
        if isinstance(candidate, str):
            return candidate
    candidate = request.get("node_id") or request.get("id")
    return candidate if isinstance(candidate, str) else None


def _generation_action_receipt(actions: Any, *, scope: ScopeContext, canvas_id: str, node_id: str) -> dict[str, Any] | None:
    """Return the latest successful generation receipt for one node.

    The receipt is an explicit server-side dispatch witness.  A node payload
    alone is not enough to authorize branch auto-adoption because a partially
    persisted or forged active Run ID could otherwise claim a canonical
    OutputVersion.  The helper accepts both domain ``CanvasAction`` objects
    and ORM rows so the in-memory and PostgreSQL paths share the same gate.
    """

    candidates: list[tuple[Any, Any, dict[str, str]]] = []
    for position, action in enumerate(actions or ()):
        if _mapping_value(action, "canvas_id", default=None) != canvas_id:
            continue
        if _mapping_value(action, "workspace_id", default=None) != scope.workspace_id:
            continue
        if _mapping_value(action, "project_id", default=None) != scope.project_id:
            continue
        action_type = _mapping_value(action, "action_type", default=None)
        if str(getattr(action_type, "value", action_type)) not in {"generate_node", "regenerate_node"}:
            continue
        if _status_text(_mapping_value(action, "status", default=None)) != CanvasActionStatus.SUCCEEDED.value:
            continue
        if _generation_action_node_id(action) != node_id:
            continue
        result = _mapping_value(action, "result_json", default=None)
        request = _mapping_value(action, "request", "request_json", default=None)
        result_revision_id = _mapping_value(action, "result_revision_id", default=None)
        if not isinstance(result_revision_id, str) or not _OPAQUE.fullmatch(result_revision_id) or not result_revision_id.startswith("cvr_"):
            # A successful generation action without its immutable result
            # revision is a partial receipt and cannot authorize recovery.
            continue
        request_digest = _mapping_value(action, "request_digest", default=None)
        if isinstance(request, Mapping) and isinstance(request_digest, str):
            try:
                if body_digest(request) != request_digest:
                    continue
            except (TypeError, ValueError):
                continue
        linkage = _branch_dispatch_linkage(result)
        if linkage is None:
            continue
        if not linkage:
            # A few older adapters put the receipt on the action request.  It
            # is still an explicit action witness, unlike a free-form node
            # payload, so retain compatibility here.  Keep this fallback
            # shallow: a request can contain the immutable branch source
            # binding and therefore a parent Run ID.
            linkage = _branch_dispatch_linkage(request)
            if linkage is None:
                continue
        if not linkage:
            continue
        created = _mapping_value(action, "created_at", default=None)
        candidates.append((created, position, {**linkage, "action": action, "result_revision_id": result_revision_id}))
    if not candidates:
        return None
    # ORM queries are ordered by created_at, but sorting also makes the
    # process-local map deterministic after restart/hydration.
    candidates.sort(key=lambda item: (item[0] or datetime.min.replace(tzinfo=timezone.utc), item[1]))
    return candidates[-1][2]


def _strip_dispatch_lineage(value: Any) -> Any:
    """Remove server-owned active Run/job linkage from a duplicated payload."""

    if isinstance(value, Mapping):
        return {
            key: _strip_dispatch_lineage(child)
            for key, child in value.items()
            if str(key).lower() not in _CANVAS_DUPLICATE_LINEAGE_KEYS
        }
    if isinstance(value, list):
        return [_strip_dispatch_lineage(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_strip_dispatch_lineage(child) for child in value)
    if isinstance(value, set):
        return {_strip_dispatch_lineage(child) for child in value}
    return copy.deepcopy(value)


def _duplicate_binding(binding: CanvasSourceBinding | None) -> CanvasSourceBinding | None:
    if binding is None:
        return None
    return CanvasSourceBinding.model_validate(
        {
            **binding.model_dump(mode="python"),
            "binding_id": opaque_id("cvb"),
        }
    )


def _duplicate_graph(graph: CanvasGraph) -> tuple[CanvasGraph, dict[str, str], dict[str, str]]:
    """Clone a graph with fresh local IDs while preserving source lineage.

    The returned group mapping is keyed by source *live* group IDs.  Empty
    historical groups are intentionally omitted because strict new revisions
    do not carry them forward.
    """

    node_ids = {node.node_id: opaque_id("cvn") for node in graph.nodes}
    group_ids = {
        group.group_id: opaque_id("cvg")
        for group in graph.groups
        if group.node_ids
    }

    nodes: list[CanvasNode] = []
    for node in graph.nodes:
        current_output = _duplicate_binding(node.current_output)
        candidates = tuple(
            copied
            for binding in node.candidates
            if (copied := _duplicate_binding(binding)) is not None
        )
        status = node.status
        if status in {"queued", "running"}:
            # A duplicated Canvas must never point at the source's active
            # execution. Retain completed evidence while returning the node to
            # the nearest non-active semantic state.
            review_gate = bool(
                node.payload.get("review_gate")
                or node.payload.get("requires_review")
                or node.payload.get("review_required")
                or node.payload.get("review")
                or node.kind == "review"
            )
            status = (
                "accepted"
                if current_output is not None
                else "review"
                if candidates and review_gate
                else "ready"
                if candidates
                else "draft"
            )
        copied_payload = _strip_dispatch_lineage(node.payload)
        if isinstance(copied_payload, Mapping):
            # ``run_id`` inside a branch_source_binding is immutable media
            # ancestry, not the active dispatch receipt that duplication
            # intentionally strips.  Restore that typed sub-envelope before
            # rebasing its local source node ID.
            original_branch_binding = node.payload.get(_BRANCH_SOURCE_BINDING_KEY)
            if isinstance(original_branch_binding, Mapping):
                copied_payload[_BRANCH_SOURCE_BINDING_KEY] = _copy(original_branch_binding)
            # Branch payloads pin a local source node in addition to the
            # durable media lineage.  Rebase that local identity alongside
            # the cloned edit_input edge so a duplicated Canvas remains
            # executable without retargeting the original graph.
            branch_source_node_id = copied_payload.get(_BRANCH_SOURCE_NODE_ID_KEY)
            if isinstance(branch_source_node_id, str) and branch_source_node_id in node_ids:
                copied_payload[_BRANCH_SOURCE_NODE_ID_KEY] = node_ids[branch_source_node_id]
        copied = CanvasNode.model_validate(
            {
                **node.model_dump(mode="python"),
                "node_id": node_ids[node.node_id],
                "payload": copied_payload,
                "current_output": current_output,
                "candidates": candidates,
                "status": status,
                "stale_inputs": (),
                "group_id": group_ids.get(node.group_id) if node.group_id is not None else None,
            }
        )
        nodes.append(copied)

    edges = [
        CanvasEdge.model_validate(
            {
                **edge.model_dump(mode="python"),
                "edge_id": opaque_id("cve2"),
                "source_node_id": node_ids[edge.source_node_id],
                "target_node_id": node_ids[edge.target_node_id],
            }
        )
        for edge in graph.edges
    ]
    # The checksum represents the last *executed* reference set, not the
    # currently configured edge set.  It is intentionally independent of the
    # fresh local node/edge IDs allocated by duplication, so preserve the
    # source payload verbatim rather than silently marking the new graph as
    # executed merely because it has the same configured edges.
    groups = [
        CanvasGroup.model_validate(
            {
                **group.model_dump(mode="python"),
                "group_id": group_ids[group.group_id],
                "node_ids": tuple(node_ids[node_id] for node_id in group.node_ids),
            }
        )
        for group in graph.groups
        if group.group_id in group_ids
    ]
    return _normalize_new_canvas_graph(CanvasGraph(nodes=tuple(nodes), edges=tuple(edges), groups=tuple(groups))), node_ids, group_ids


def _duplicate_layout(
    layout: CanvasLayout | None,
    canvas_id: str,
    node_ids: Mapping[str, str],
    group_ids: Mapping[str, str] | None = None,
    *,
    updated_at: datetime,
) -> CanvasLayout:
    if layout is None:
        return CanvasLayout(canvas_id=canvas_id, revision=1, nodes={}, groups={}, viewport=CanvasViewport(), updated_at=updated_at)
    nodes = {
        node_ids[node_id]: _copy(node_layout)
        for node_id, node_layout in layout.nodes.items()
        if node_id in node_ids
    }
    if len(nodes) != len(layout.nodes):
        raise CanvasRevisionIntegrityError("Canvas layout contains an unknown node")
    source_group_ids = group_ids or {}
    groups = {
        source_group_ids[group_id]: _copy(group_layout)
        for group_id, group_layout in layout.groups.items()
        if group_id in source_group_ids
    }
    return CanvasLayout(
        canvas_id=canvas_id,
        revision=1,
        nodes=nodes,
        groups=groups,
        viewport=_copy(layout.viewport),
        updated_at=updated_at,
    )


def _prune_layout_for_graph(layout: CanvasLayout | None, graph: CanvasGraph) -> CanvasLayout | None:
    """Drop display entries that no longer have a semantic graph owner.

    Semantic mutations own node/group membership and therefore may remove a
    node or frame while an older layout row still contains its geometry.  The
    cleanup is a projection-only update: the existing layout CAS revision and
    timestamp are preserved so the semantic action advances only
    ``CanvasRevision``.  A subsequent stale PUT carrying the removed entry is
    rejected by the normal unknown-node/group validation.
    """

    if layout is None:
        return None
    known_nodes = {item.node_id for item in graph.nodes}
    known_groups = {item.group_id for item in graph.groups}
    nodes = {node_id: node for node_id, node in layout.nodes.items() if node_id in known_nodes}
    groups = {group_id: group for group_id, group in layout.groups.items() if group_id in known_groups}
    if nodes == layout.nodes and groups == layout.groups:
        return layout
    return CanvasLayout.model_validate(
        {
            **layout.model_dump(mode="python"),
            "nodes": nodes,
            "groups": groups,
        }
    )


class CanvasExecutionDispatcher:
    """Dispatch Canvas generation intents to existing durable stores.

    No media executor is implemented here.  The dispatcher only adapts typed
    Canvas node metadata to an injected existing store/service.  Tests can
    inject a callable or a fake store and assert the existing method was used.
    """

    def __init__(self, *, core_store: Any | None = None, prompt_store: Any | None = None, h3_store: Any | None = None,
                 pipeline_store: Any | None = None, video_store: Any | None = None, workflow_registry: Any | None = None,
                 run_store: Any | None = None, image_dispatcher: Callable[..., Any] | None = None):
        self.core_store = core_store
        self.prompt_store = prompt_store
        self.h3_store = h3_store
        self.pipeline_store = pipeline_store
        self.video_store = video_store
        self.workflow_registry = workflow_registry
        self.run_store = run_store
        self.image_dispatcher = image_dispatcher

    async def dispatch(self, scope: ScopeContext, node: CanvasNode, *, regenerate: bool = False, payload: Mapping[str, Any] | None = None) -> Any:
        binding = node.execution
        if binding is None:
            raise CanvasError("generation requires an execution binding")
        payload = dict(payload or {})
        # ``video_i2va`` is the one Canvas video branch that crosses into the
        # existing Video lifecycle.  Route it explicitly so a video child
        # cannot accidentally fall through to a generic ``create_job`` or the
        # H3 store (which would lose the typed first-frame binding).  The
        # VideoStore owns the verified selector/profile/mode checks and the
        # plan -> preview -> apply -> run receipts.
        branch_operation = node.payload.get(_BRANCH_OPERATION_KEY)
        if (
            node.kind == "video"
            and binding.kind in {"video", "h3"}
            and branch_operation == "video_i2va"
        ):
            method = getattr(self.video_store, "generate_canvas_branch", None)
            if not callable(method):
                raise CanvasError("Canvas video branch requires an existing VideoStore")
            dispatch_result = await _maybe_await(method(scope, node, payload=payload))
            # ``VideoStore.generate_canvas_branch`` returns the full immutable
            # ``VideoJob`` snapshot.  That model includes worker lease fields
            # such as ``fencing_token``; the Canvas action receipt is a
            # secret/path-scrubbed persisted envelope, where ``token`` keys
            # are intentionally rejected.  Keep the Video API's rich job
            # shape intact and project only the active server receipt needed
            # by Canvas reconciliation.
            if isinstance(dispatch_result, Mapping):
                run_id = dispatch_result.get("run_id")
                job_id = dispatch_result.get("job_id")
                video_job_id = dispatch_result.get("video_job_id")
            else:
                run_id = getattr(dispatch_result, "run_id", None)
                job_id = getattr(dispatch_result, "job_id", None)
                video_job_id = getattr(dispatch_result, "video_job_id", None)
            if job_id is not None and video_job_id is not None and job_id != video_job_id:
                raise CanvasError("Canvas video branch dispatch returned conflicting job IDs")
            if job_id is None:
                job_id = video_job_id
            if run_id is not None or job_id is not None:
                return {
                    **({"run_id": run_id} if run_id is not None else {}),
                    **({"job_id": job_id} if job_id is not None else {}),
                }
            return dispatch_result
        # The image adapter is reserved for image execution bindings.  A
        # storyboard/image-shaped node may still carry a prompt/H3/workflow
        # binding, and those existing stores must retain their normal routing
        # instead of being intercepted by the image callback.
        if self.image_dispatcher is not None and node.kind == "image" and binding.kind == "image":
            return await _maybe_await(self.image_dispatcher(scope, node, regenerate=regenerate, payload=payload))
        target = {
            "prompt": self.prompt_store, "image": self.core_store, "h3": self.h3_store, "video": self.video_store,
            "pipeline": self.pipeline_store, "workflow": self.run_store,
        }.get(binding.kind)
        if target is None:
            if binding.kind == "manual":
                return None
            raise CanvasError(f"no existing store is configured for {binding.kind}")
        if binding.kind == "prompt" and self.prompt_store is not None:
            create_job = getattr(self.prompt_store, "create_job", None)
            if create_job is not None and (not binding.provider_id or not binding.model_id):
                # A real PromptStore accepts a typed ``PromptRequest`` and
                # therefore cannot safely dispatch without explicit routing
                # fields.  Tiny compatibility adapters that expose only
                # ``**kwargs`` remain supported below; they do not receive a
                # fabricated PromptRequest/default provider.
                try:
                    parameters = inspect.signature(create_job).parameters.values()
                except (TypeError, ValueError):
                    parameters = ()
                if not any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
                    raise CanvasError("prompt generation requires explicit provider and model")
            if create_job is not None and binding.provider_id and binding.model_id:
                try:
                    from .llm import PromptRequest

                    # Canvas generation must carry an explicit provider/model
                    # pin.  PromptRequest itself retains compatibility defaults
                    # for older callers, but allowing those defaults here would
                    # silently route a production Canvas action to the fake
                    # provider.
                    request_value = payload.get("request") or payload.get("instruction") or node.instruction or node.title
                    purpose = str(payload.get("purpose") or "text")
                    purpose = {"canvas_text": "text", "canvas_image": "image", "canvas_video": "video", "canvas_audio": "audio"}.get(purpose, purpose)
                    prompt_request = request_value if isinstance(request_value, PromptRequest) else PromptRequest(
                        media="canvas", purpose=purpose, request=str(request_value),
                        provider_id=binding.provider_id, model_id=binding.model_id,
                        idempotency_key=str(payload.get("idempotency_key") or f"canvas-{node.node_id}-{int(regenerate)}"),
                    )
                    return await _maybe_await(create_job(scope, prompt_request))
                except (TypeError, ValueError):
                    # Fall through to generic adapter methods for stores with
                    # a custom PromptRequest-compatible signature.
                    pass
        # A caller may supply an explicit adapter method.  Otherwise select
        # the existing store's create_job/create_run method without making an
        # HTTP self-call or introducing a parallel queue.
        method_names = ("regenerate_node", "generate_node", "create_job", "create_run", "create") if regenerate else ("generate_node", "create_job", "create_run", "create")
        for name in method_names:
            method = getattr(target, name, None)
            if method is None:
                continue
            kwargs = dict(payload)
            kwargs.setdefault("node", node)
            kwargs.setdefault("canvas_node", node)
            try:
                return await _maybe_await(method(scope, **kwargs))
            except TypeError:
                # Existing stores use positional IDs and keyword-only fields;
                # fall back to the smallest safe call before reporting a
                # dispatch failure.
                try:
                    return await _maybe_await(method(**kwargs))
                except TypeError:
                    try:
                        return await _maybe_await(method(scope, node))
                    except TypeError:
                        try:
                            return await _maybe_await(method(node))
                        except TypeError:
                            continue
        raise CanvasError(f"configured store cannot dispatch {binding.kind}")


async def _maybe_await(value: Any) -> Any:
    if isinstance(value, Awaitable):
        return await value
    return value


class CanvasStore:
    """In-memory semantic Canvas store with immutable revisions and CAS."""

    is_fake = True

    def __init__(self, *, dispatcher: CanvasExecutionDispatcher | None = None, skills: Mapping[str, Any] | None = None,
                 skill_store: Any | None = None, source_resolver: Callable[..., Any] | None = None,
                 run_store: Any | None = None,
                 storyboard_source_resolver: Callable[..., Any] | None = None):
        self.canvases: dict[tuple[str, str, str, str], CanvasDocument] = {}
        self.revisions: dict[tuple[str, str, str, str], list[CanvasRevision]] = defaultdict(list)
        self.layouts: dict[tuple[str, str, str, str], CanvasLayout] = {}
        self.actions: dict[tuple[str, str, str, str, str], CanvasAction] = {}
        self.action_digests: dict[tuple[str, str, str, str, str], str] = {}
        self._create_idempotency: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._duplicate_idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self.events_by_canvas: dict[tuple[str, str, str, str], list[CanvasEvent]] = defaultdict(list)
        self.dispatcher = dispatcher
        self.skills = dict(skills or {})
        self.skill_store = skill_store
        self.source_resolver = source_resolver
        # A few fake/injected compositions pass only the existing dispatcher.
        # Reuse its canonical Run/Asset store for branch resolution instead of
        # introducing a Canvas-owned media lookup or queue.
        self.run_store = run_store if run_store is not None else getattr(dispatcher, "run_store", None)
        self.storyboard_source_resolver = storyboard_source_resolver
        self._lock = __import__("asyncio").Lock()

    def _key(self, scope: ScopeContext, canvas_id: str) -> tuple[str, str, str, str]:
        principal, workspace, project = _scope_key(scope)
        _assert_id(canvas_id, "cvs", "canvas_id")
        return principal, workspace, project, canvas_id

    def _resolve_key(self, scope: ScopeContext, canvas_id: str) -> tuple[str, str, str, str]:
        """Resolve a Canvas under the existing scope visibility policy."""

        key = self._key(scope, canvas_id)
        if key in self.canvases:
            return key
        if scope.role.value in {"owner", "admin", "worker"}:
            for candidate in self.canvases:
                if candidate[1:] == key[1:]:
                    return candidate
        return key

    def _visible(self, scope: ScopeContext, document: CanvasDocument) -> bool:
        return (document.principal_id, document.workspace_id, document.project_id) == _scope_key(scope)

    def _internal_marker_for_key(self, key: tuple[str, str, str, str]) -> str | None:
        revisions = self.revisions.get(key, ())
        return internal_canvas_marker(revisions[-1].graph) if revisions else None

    def _require_public_canvas(self, scope: ScopeContext, canvas_id: str) -> tuple[tuple[str, str, str, str], CanvasDocument]:
        key = self._resolve_key(scope, canvas_id)
        document = self.canvases.get(key)
        if document is None or self._internal_marker_for_key(key) is not None:
            # Internal aggregate rows deliberately look absent.  This avoids
            # both accidental mutation and an existence oracle across the
            # Canvas/Sequence/Scenario public boundaries.
            raise CanvasNotFound("Canvas not found")
        return key, document

    def _require_write(self, scope: ScopeContext) -> None:
        if not scope.can_write() and scope.role.value != "worker":
            raise ScopeViolation("Canvas mutation requires editor access")

    async def create_canvas(self, scope: ScopeContext, payload: Mapping[str, Any] | None = None, *, title: str | None = None,
                            brief: str = "", canvas_id: str | None = None, status: str = "active", graph: CanvasGraph | Mapping[str, Any] | None = None,
                            idempotency_key: str | None = None) -> CanvasDocument:
        self._require_write(scope)
        principal, workspace, project = _scope_key(scope)
        values = dict(payload or {})
        if title is None:
            title = values.pop("title", None)
        brief = values.pop("brief", brief)
        canvas_id = values.pop("canvas_id", canvas_id)
        status = values.pop("status", status)
        graph = values.pop("graph", graph)
        if values:
            raise ValueError(f"unknown Canvas create fields: {', '.join(values)}")
        if not title:
            raise ValueError("Canvas title is required")
        if canvas_id is not None:
            _assert_id(canvas_id, "cvs", "canvas_id")
        typed_graph = graph if isinstance(graph, CanvasGraph) else CanvasGraph.model_validate(graph or {})
        if internal_canvas_marker(typed_graph) is not None:
            raise CanvasError("reserved internal Canvas marker is not allowed")
        _validate_initial_canvas_graph(typed_graph)
        request_body = {"title": title, "brief": brief, "status": status, "graph": _json(typed_graph)}
        # An explicitly supplied identity is part of the create intent.  Keep
        # the legacy body digest unchanged for server-assigned IDs, but make a
        # same-key retry with a different explicit Canvas ID conflict rather
        # than silently replaying the first winner.
        if canvas_id is not None:
            request_body["canvas_id"] = canvas_id
        if idempotency_key is not None and not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        idem_key = idempotency_key or f"create:{body_digest(request_body)}"
        digest = body_digest(request_body)
        async with self._lock:
            create_key = (principal, workspace, project, idem_key)
            existing_create = self._create_idempotency.get(create_key)
            if existing_create is not None:
                existing_canvas_id, existing_digest = existing_create
                if existing_digest != digest:
                    raise IdempotencyConflict("Canvas create idempotency key was reused with different content")
                return _copy(self.canvases[self._key(scope, existing_canvas_id)])
            if self._duplicate_idempotency.get(create_key) is not None or any(
                action_key[:3] == create_key[:3] and action_key[4] == idem_key
                for action_key in self.actions
            ):
                raise IdempotencyConflict("Canvas idempotency key was already used for another operation")
            canvas_id = canvas_id or opaque_id("cvs")
            key = self._key(scope, canvas_id)
            if key in self.canvases:
                raise IdempotencyConflict("Canvas ID is already in use")
            now = _now()
            revision_id = opaque_id("cvr")
            checksum = canonical_canvas_checksum(canvas_id, None, typed_graph)
            revision = CanvasRevision(revision_id=revision_id, canvas_id=canvas_id, principal_id=principal, workspace_id=workspace,
                                      project_id=project, revision=1, parent_revision_id=None, graph=typed_graph,
                                      checksum=checksum, created_by="user", created_at=now)
            document = CanvasDocument(canvas_id=canvas_id, principal_id=principal, workspace_id=workspace, project_id=project,
                                      title=title, brief=brief, current_revision_id=revision.revision_id,
                                      current_revision_checksum=revision.checksum, status=status, created_at=now, updated_at=now)
            self.canvases[key] = document
            self.revisions[key].append(revision)
            self.layouts[key] = CanvasLayout(canvas_id=canvas_id, revision=1, nodes={}, viewport=CanvasViewport(), updated_at=now)
            self._create_idempotency[create_key] = (canvas_id, digest)
            # Persist a compact create receipt (without the graph payload) so
            # the scoped idempotency winner survives an API restart.
            create_action = CanvasAction(canvas_id=canvas_id, principal_id=principal, workspace_id=workspace, project_id=project,
                                         actor_type="user", action_type="add_node", request={"create": True, "title": title, "brief": brief, "status": status},
                                         request_digest=digest, base_revision_id=revision.revision_id, base_revision_checksum=revision.checksum,
                                         result_revision_id=revision.revision_id, result_json={"created": True}, idempotency_key=idem_key)
            action_key = (principal, workspace, project, canvas_id, idem_key)
            self.actions[action_key] = create_action
            self.action_digests[action_key] = digest
            self._append_event(scope, canvas_id, "canvas.created", {"revision_id": revision.revision_id}, action_id=create_action.action_id)
            return _copy(document)

    async def duplicate_canvas(
        self,
        scope: ScopeContext,
        canvas_id: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_revision_id: str | None = None,
        expected_revision_checksum: str | None = None,
        expected_layout_revision: int | None = None,
        title: str | None = None,
        idempotency_key: str | None = None,
    ) -> CanvasDocument:
        """Create a fresh Canvas from one exact semantic/layout snapshot."""

        self._require_write(scope)
        principal, workspace, project = _scope_key(scope)
        values = dict(payload or {})
        for name, current in (
            ("expected_revision_id", expected_revision_id),
            ("expected_revision_checksum", expected_revision_checksum),
            ("expected_layout_revision", expected_layout_revision),
            ("title", title),
            ("idempotency_key", idempotency_key),
        ):
            if current is None and name in values:
                current = values.pop(name)
            elif current is not None and name in values:
                raise TypeError(f"Canvas duplicate field was supplied twice: {name}")
            if name == "expected_revision_id":
                expected_revision_id = current
            elif name == "expected_revision_checksum":
                expected_revision_checksum = current
            elif name == "expected_layout_revision":
                expected_layout_revision = current
            elif name == "title":
                title = current
            else:
                idempotency_key = current
        if values:
            raise ValueError(f"unknown Canvas duplicate fields: {', '.join(values)}")
        if expected_revision_id is None or expected_revision_checksum is None or expected_layout_revision is None or title is None or idempotency_key is None:
            raise ValueError("Canvas duplicate requires revision pins, title, and idempotency key")
        _assert_id(expected_revision_id, "cvr", "expected_revision_id")
        _assert_sha(expected_revision_checksum, "expected_revision_checksum")
        if isinstance(expected_layout_revision, bool) or not isinstance(expected_layout_revision, int) or expected_layout_revision < 1:
            raise ValueError("expected_layout_revision must be a positive integer")
        _assert_id(canvas_id, "cvs", "canvas_id")
        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        if not isinstance(title, str) or not title:
            raise ValueError("Canvas duplicate title is required")
        # CanvasDocument's validator owns the shared path/secret checks.  Build
        # a temporary value only after idempotency validation so a replay does
        # not need to inspect the mutable source graph.
        digest = body_digest(
            {
                "source_canvas_id": canvas_id,
                "expected_revision_id": expected_revision_id,
                "expected_revision_checksum": expected_revision_checksum,
                "expected_layout_revision": expected_layout_revision,
                "title": title,
            }
        )
        duplicate_key = (principal, workspace, project, idempotency_key)
        async with self._lock:
            winner = self._duplicate_idempotency.get(duplicate_key)
            if winner is not None:
                target_id, winner_digest = winner
                if winner_digest != digest:
                    raise IdempotencyConflict("Canvas duplicate idempotency key was reused with different content")
                target = self.canvases.get((principal, workspace, project, target_id))
                if target is None:
                    raise CanvasError("Canvas duplicate idempotency winner has no Canvas")
                return _copy(target)
            if self._create_idempotency.get(duplicate_key) is not None:
                raise IdempotencyConflict("Canvas idempotency key was already used for another operation")
            if any(
                action_key[:3] == duplicate_key[:3] and action_key[4] == idempotency_key
                for action_key in self.actions
            ):
                raise IdempotencyConflict("Canvas idempotency key was already used for another operation")

            source_key, source = self._require_public_canvas(scope, canvas_id)
            revisions = self.revisions.get(source_key, ())
            source_revision = next((item for item in revisions if item.revision_id == expected_revision_id), None)
            if source_revision is None:
                raise CanvasNotFound("Canvas revision not found")
            if source.current_revision_id != expected_revision_id or source.current_revision_checksum != expected_revision_checksum:
                raise CanvasRevisionConflict("Canvas revision pin is stale")
            if source_revision.principal_id != source.principal_id:
                raise CanvasRevisionIntegrityError("Canvas revision owner is inconsistent")
            if source_revision.checksum != expected_revision_checksum:
                raise CanvasRevisionConflict("Canvas revision pin is stale")
            source_layout = self.layouts.get(source_key)
            if source_layout is None:
                source_layout = CanvasLayout(
                    canvas_id=canvas_id,
                    revision=1,
                    nodes={},
                    viewport=CanvasViewport(),
                    updated_at=source.created_at,
                )
            if source_layout.canvas_id != canvas_id:
                raise CanvasRevisionIntegrityError("Canvas layout belongs to another Canvas")
            if source_layout.revision != expected_layout_revision:
                raise CanvasRevisionConflict("Canvas layout pin is stale")

            target_id = opaque_id("cvs")
            while (principal, workspace, project, target_id) in self.canvases:
                target_id = opaque_id("cvs")
            graph, node_ids, group_ids = _duplicate_graph(source_revision.graph)
            graph = self.recompute_stale_graph(graph)
            now = _now()
            revision = CanvasRevision(
                revision_id=opaque_id("cvr"),
                canvas_id=target_id,
                principal_id=principal,
                workspace_id=workspace,
                project_id=project,
                revision=1,
                parent_revision_id=None,
                graph=graph,
                change_summary=("duplicate",),
                checksum=canonical_canvas_checksum(target_id, None, graph),
                created_by="user",
                created_at=now,
            )
            document = CanvasDocument(
                canvas_id=target_id,
                principal_id=principal,
                workspace_id=workspace,
                project_id=project,
                title=title,
                brief=source.brief,
                current_revision_id=revision.revision_id,
                current_revision_checksum=revision.checksum,
                status="active",
                created_at=now,
                updated_at=now,
            )
            layout = _duplicate_layout(source_layout, target_id, node_ids, group_ids, updated_at=now)
            action = CanvasAction(
                canvas_id=target_id,
                principal_id=principal,
                workspace_id=workspace,
                project_id=project,
                actor_type="user",
                action_type="add_node",
                request={
                    "duplicate": True,
                    "source_canvas_id": canvas_id,
                    "expected_revision_id": expected_revision_id,
                    "expected_revision_checksum": expected_revision_checksum,
                    "expected_layout_revision": expected_layout_revision,
                    "title": title,
                },
                request_digest=digest,
                base_revision_id=revision.revision_id,
                base_revision_checksum=revision.checksum,
                result_revision_id=revision.revision_id,
                result_json={"created": True, "duplicate": True, "source_canvas_id": canvas_id},
                idempotency_key=idempotency_key,
            )
            event = CanvasEvent(
                canvas_id=target_id,
                action_id=action.action_id,
                principal_id=principal,
                workspace_id=workspace,
                project_id=project,
                sequence=1,
                event_type="canvas.created",
                payload={"revision_id": revision.revision_id, "duplicate": True, "source_canvas_id": canvas_id},
                created_at=now,
            )
            target_key = (principal, workspace, project, target_id)
            self.canvases[target_key] = document
            self.revisions[target_key] = [revision]
            self.layouts[target_key] = layout
            self._duplicate_idempotency[duplicate_key] = (target_id, digest)
            action_key = (*target_key[:3], target_id, idempotency_key)
            self.actions[action_key] = action
            self.action_digests[action_key] = digest
            self.events_by_canvas[target_key].append(event)
            return _copy(document)

    async def get_canvas(self, scope: ScopeContext, canvas_id: str) -> CanvasDocument:
        _key, value = self._require_public_canvas(scope, canvas_id)
        return _copy(value)

    async def update_canvas(self, scope: ScopeContext, canvas_id: str, payload: Mapping[str, Any] | None = None, *,
                            title: str | None = None, brief: str | None = None, status: str | None = None) -> CanvasDocument:
        """Update mutable Canvas header metadata without touching the graph."""

        self._require_write(scope)
        key, document = self._require_public_canvas(scope, canvas_id)
        values = dict(payload or {})
        if title is None:
            title = values.pop("title", None)
        if brief is None:
            brief = values.pop("brief", None)
        if status is None:
            status = values.pop("status", None)
        expected_checksum = values.pop("expected_revision_checksum", None)
        if expected_checksum is not None and expected_checksum != document.current_revision_checksum:
            raise CanvasRevisionConflict("Canvas changed since it was read")
        if values:
            raise ValueError(f"unknown Canvas update fields: {', '.join(values)}")
        updates: dict[str, Any] = {"updated_at": _now()}
        if title is not None:
            updates["title"] = title
        if brief is not None:
            updates["brief"] = brief
        if status is not None:
            updates["status"] = status
        updated = document.model_copy(update=updates)
        # Re-run strict validation after model_copy because pydantic's frozen
        # model_copy intentionally skips validators for performance.
        updated = CanvasDocument.model_validate(updated.model_dump(mode="json"))
        self.canvases[key] = updated
        self._append_event(scope, canvas_id, "canvas.updated", {"fields": [name for name in updates if name != "updated_at"]})
        return _copy(updated)

    async def list_canvases(self, scope: ScopeContext, *, status: str | None = None, limit: int = 100) -> list[CanvasDocument]:
        principal, workspace, project = _scope_key(scope)
        if scope.role.value in {"owner", "admin", "worker"}:
            values = [item for key, item in self.canvases.items() if key[1:3] == (workspace, project) and (status is None or item.status == status)]
        else:
            values = [item for key, item in self.canvases.items() if key[:3] == (principal, workspace, project) and (status is None or item.status == status)]
        values = [item for item in values if self._internal_marker_for_key(self._resolve_key(scope, item.canvas_id)) is None]
        values.sort(key=lambda item: (item.updated_at, item.canvas_id), reverse=True)
        return [_copy(item) for item in values[: max(1, min(limit, 500))]]

    async def get_revision(self, scope: ScopeContext, canvas_id: str, revision_id: str) -> CanvasRevision:
        key, _document = self._require_public_canvas(scope, canvas_id)
        _assert_id(revision_id, "cvr", "revision_id")
        for item in self.revisions.get(key, ()):
            if item.revision_id == revision_id:
                return _copy(item)
        raise CanvasNotFound("Canvas revision not found")

    async def get_current_revision(self, scope: ScopeContext, canvas_id: str) -> CanvasRevision:
        document = await self.get_canvas(scope, canvas_id)
        if document.current_revision_id is None:
            raise CanvasNotFound("Canvas has no current revision")
        return await self.get_revision(scope, canvas_id, document.current_revision_id)

    async def get_hydration(self, scope: ScopeContext, canvas_id: str) -> tuple[CanvasDocument, CanvasRevision, CanvasLayout]:
        """Return one coherent Canvas document, revision, and layout snapshot.

        ``get_canvas``/``get_current_revision``/``get_layout`` are retained as
        individual compatibility reads, but a browser/API hydration must use
        this seam so all three projections come from one critical section.
        The in-memory store uses the same lock that serializes semantic and
        layout mutations; the durable adapter provides the corresponding
        transaction-bound implementation below.
        """

        async with self._lock:
            key, document = self._require_public_canvas(scope, canvas_id)
            revisions = self.revisions.get(key, ())
            if not revisions or document.current_revision_id is None:
                raise CanvasNotFound("Canvas has no current revision")
            current = next(
                (item for item in revisions if item.revision_id == document.current_revision_id),
                None,
            )
            if current is None:
                raise CanvasRevisionIntegrityError("Canvas current revision is missing")

            layout = self.layouts.get(key)
            if layout is None:
                # A missing layout is a virtual rev1/default projection; do
                # not append a semantic revision or event for this read.
                layout = CanvasLayout(
                    canvas_id=canvas_id,
                    revision=1,
                    nodes={},
                    viewport=CanvasViewport(),
                    updated_at=document.created_at,
                )
                self.layouts[key] = layout

            # Semantic mutations intentionally do not rewrite the mutable
            # layout body. Project stale entries away only in the returned
            # snapshot, matching the durable implementation's read seam.
            projected = _prune_layout_for_graph(layout, current.graph)
            return _copy(document), _copy(current), _copy(projected if projected is not None else layout)

    async def history(self, scope: ScopeContext, canvas_id: str, *, limit: int = 100) -> list[CanvasRevision]:
        key, _document = self._require_public_canvas(scope, canvas_id)
        return [_copy(item) for item in list(reversed(self.revisions[key]))[: max(1, min(limit, 500))]]

    async def get_layout(self, scope: ScopeContext, canvas_id: str) -> CanvasLayout:
        key, _document = self._require_public_canvas(scope, canvas_id)
        layout = self.layouts.get(key)
        if layout is None:
            revision = await self.get_current_revision(scope, canvas_id)
            layout = CanvasLayout(canvas_id=canvas_id, revision=revision.revision, nodes={}, viewport=CanvasViewport())
            self.layouts[key] = layout
        current_graph = self.revisions[key][-1].graph
        # A semantic mutation never rewrites the mutable layout row.  If the
        # graph removed a node/frame, project the stale geometry away on read
        # while preserving the durable CAS revision/body for any concurrent
        # layout writer that still holds the prior token.
        projected = _prune_layout_for_graph(layout, current_graph)
        return _copy(projected if projected is not None else layout)

    async def save_layout(self, scope: ScopeContext, canvas_id: str, layout: CanvasLayout | Mapping[str, Any], *, expected_revision: int | None = None,
                          expected_layout_revision: int | None = None) -> CanvasLayout:
        self._require_write(scope)
        key, _document = self._require_public_canvas(scope, canvas_id)
        current = self.layouts.get(key)
        expected = expected_layout_revision if expected_layout_revision is not None else expected_revision
        if current is None:
            current = CanvasLayout(canvas_id=canvas_id, revision=1, nodes={}, viewport=CanvasViewport())
        if expected is None and isinstance(layout, CanvasLayout):
            expected = layout.revision
        raw_mapping: dict[str, Any] | None = None
        if not isinstance(layout, CanvasLayout):
            raw_mapping = dict(layout)
            # Treat a supplied layout revision as the optimistic-concurrency
            # token when the explicit keyword is omitted.  API callers pass
            # the keyword, while direct domain callers commonly send the
            # layout envelope itself.
            if expected is None and "revision" in raw_mapping:
                expected = raw_mapping["revision"]
        if expected is not None and expected != current.revision:
            raise CanvasRevisionConflict("Canvas layout changed since it was read")
        if isinstance(layout, CanvasLayout):
            values = layout
        else:
            raw_layout = {"canvas_id": canvas_id, "revision": current.revision, **(raw_mapping or {})}
            values = CanvasLayout.model_validate(raw_layout)
        if values.canvas_id != canvas_id:
            raise ValueError("layout canvas_id does not match target Canvas")
        # Layout is display-only and may refer to only currently known nodes
        # and semantic groups.  Group/frame geometry is still scoped by the
        # current semantic snapshot so an orphaned frame cannot be smuggled
        # into a Canvas through the JSONB layout envelope.
        known = {item.node_id for item in self.revisions[key][-1].graph.nodes}
        if any(node_id not in known for node_id in values.nodes):
            raise ValueError("layout contains an unknown Canvas node")
        known_groups = {item.group_id for item in self.revisions[key][-1].graph.groups}
        if any(group_id not in known_groups for group_id in values.groups):
            raise ValueError("layout contains an unknown Canvas group")
        # Position/size/viewport writes are idempotent.  ``revision`` and
        # ``updated_at`` are server-owned metadata and therefore deliberately
        # excluded from the comparison.  A retry with the same CAS token must
        # not advance the layout revision. Layout writes are intentionally
        # event-free in both in-memory and PostgreSQL stores; CanvasEvent is a
        # semantic/system observation stream, not a pointer-gesture log.
        if values.nodes == current.nodes and values.groups == current.groups and values.viewport == current.viewport:
            return _copy(current)
        next_layout = values.model_copy(update={"revision": current.revision + 1, "updated_at": _now()})
        self.layouts[key] = next_layout
        return _copy(next_layout)

    async def execute_action(self, scope: ScopeContext, canvas_id: str, request: CanvasActionRequest | Mapping[str, Any] | None = None, *, actor_type: CanvasActorType = "user",
                             action_type: CanvasActionType | None = None, expected_revision_checksum: str | None = None,
                             idempotency_key: str | None = None, payload: Mapping[str, Any] | None = None) -> CanvasActionResult:
        if request is None:
            request = {"action_type": action_type, "expected_revision_checksum": expected_revision_checksum,
                       "idempotency_key": idempotency_key, "payload": dict(payload or {})}
        return await self._mutate(scope, canvas_id, request, actor_type=actor_type)

    async def mutate(self, scope: ScopeContext, canvas_id: str, request: CanvasActionRequest | Mapping[str, Any] | None = None, *, actor_type: CanvasActorType = "user",
                     action_type: CanvasActionType | None = None, expected_revision_checksum: str | None = None,
                     idempotency_key: str | None = None, payload: Mapping[str, Any] | None = None) -> CanvasRevision:
        if request is None:
            request = {"action_type": action_type, "expected_revision_checksum": expected_revision_checksum,
                       "idempotency_key": idempotency_key, "payload": dict(payload or {})}
        result = await self._mutate(scope, canvas_id, request, actor_type=actor_type)
        return result.revision

    async def _mutate(self, scope: ScopeContext, canvas_id: str, request: CanvasActionRequest | Mapping[str, Any], *, actor_type: CanvasActorType) -> CanvasActionResult:
        self._require_write(scope)
        key, _document = self._require_public_canvas(scope, canvas_id)
        typed = request if isinstance(request, CanvasActionRequest) else CanvasActionRequest.model_validate(request)
        action_key = (*key[:3], canvas_id, typed.idempotency_key)
        digest = body_digest(typed.model_dump(mode="json"))
        async with self._lock:
            # The database contract scopes idempotency by principal,
            # workspace, project and key (not by Canvas).  A key accidentally
            # reused for another Canvas must not create a second winner.
            for existing_key, existing_action in self.actions.items():
                if existing_key[:3] == action_key[:3] and existing_key[4] == typed.idempotency_key and existing_key[3] != canvas_id:
                    raise IdempotencyConflict("Canvas action idempotency key belongs to another Canvas")
            if action_key in self.actions:
                if self.action_digests[action_key] != digest:
                    raise IdempotencyConflict("Canvas action idempotency key was reused with different content")
                action = self.actions[action_key]
                revision = await self.get_revision(scope, canvas_id, action.result_revision_id or action.base_revision_id)
                events = self.events_by_canvas.get(key, [])
                event = next((item for item in events if item.action_id == action.action_id), None)
                if event is None:
                    raise CanvasRevisionIntegrityError("Canvas action receipt event is missing")
                return CanvasActionResult(action=_copy(action), revision=revision, event=_copy(event))
            document = self.canvases[key]
            current = self.revisions[key][-1]
            if typed.expected_revision_checksum != current.checksum:
                raise CanvasRevisionConflict("Canvas changed since it was read")
            graph, summary, dispatch_result = await self._apply_action(scope, current.graph, typed, actor_type=actor_type,
                                                                        canvas_id=canvas_id, current_revision_id=current.revision_id)
            if internal_canvas_marker(graph) is not None:
                raise CanvasError("reserved internal Canvas marker is not allowed")
            graph = self.recompute_stale_graph(graph)
            # Immutable semantic revisions use the strict, deterministic
            # group-member order.  Historical rows are read permissively, but
            # no new revision may carry arbitrary or empty frame membership.
            graph = _normalize_new_canvas_graph(graph)
            revision_id = opaque_id("cvr")
            revision = CanvasRevision(revision_id=revision_id, canvas_id=canvas_id, principal_id=document.principal_id,
                                      workspace_id=scope.workspace_id, project_id=scope.project_id or "", revision=current.revision + 1,
                                      parent_revision_id=current.revision_id, graph=graph, change_summary=tuple(summary),
                                      checksum=canonical_canvas_checksum(canvas_id, current.revision_id, graph), created_by=actor_type, created_at=_now())
            self.revisions[key].append(revision)
            self.canvases[key] = document.model_copy(update={"current_revision_id": revision.revision_id,
                                                              "current_revision_checksum": revision.checksum, "updated_at": revision.created_at})
            action = CanvasAction(canvas_id=canvas_id, principal_id=scope.principal_id, workspace_id=scope.workspace_id,
                                  project_id=scope.project_id or "", actor_type=actor_type, action_type=typed.action_type,
                                  request=typed.model_dump(mode="json"), request_digest=digest,
                                  base_revision_id=current.revision_id, base_revision_checksum=current.checksum,
                                  result_revision_id=revision.revision_id,
                                  result_json={"dispatch": _json(dispatch_result)} if dispatch_result is not None else None,
                                  idempotency_key=typed.idempotency_key)
            self.actions[action_key] = action
            self.action_digests[action_key] = digest
            event = self._append_event(scope, canvas_id, f"canvas.action.{typed.action_type}",
                                       {"revision_id": revision.revision_id, "change_summary": list(summary)}, action_id=action.action_id)
            return CanvasActionResult(action=_copy(action), revision=_copy(revision), event=_copy(event))

    async def get_action(self, scope: ScopeContext, canvas_id: str, action_id: str) -> CanvasAction:
        key, _document = self._require_public_canvas(scope, canvas_id)
        _assert_id(action_id, "cva", "action_id")
        for (principal, workspace, project, cid, _), item in self.actions.items():
            if (principal, workspace, project, cid) == key and item.action_id == action_id:
                return _copy(item)
        raise CanvasNotFound("Canvas action not found")

    async def find_action_by_idempotency(
        self,
        scope: ScopeContext,
        canvas_id: str,
        idempotency_key: str,
        *,
        request_digest: str | None = None,
    ) -> CanvasAction | None:
        """Return the durable action winner for one scoped idempotency key.

        Idempotency is intentionally scoped by ``principal/workspace/project``
        and *not* by Canvas.  Callers use this method before reading the
        mutable Canvas revision so an exact response-loss retry can replay
        after later semantic mutations (or provider/readiness changes).
        ``request_digest`` is optional for compatibility with direct callers;
        when supplied, a changed body fails closed with ``409`` semantics.
        """

        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        _key, _document = self._require_public_canvas(scope, canvas_id)
        principal, workspace, project = _scope_key(scope)
        winner: CanvasAction | None = None
        for (row_principal, row_workspace, row_project, row_canvas, _), row in self.actions.items():
            if (row_principal, row_workspace, row_project) != (principal, workspace, project):
                continue
            if row.idempotency_key != idempotency_key:
                continue
            if row_canvas != canvas_id:
                raise IdempotencyConflict("Canvas action idempotency key belongs to another Canvas")
            winner = row
            break
        if winner is None:
            return None
        if request_digest is not None and winner.request_digest != request_digest:
            raise IdempotencyConflict("Canvas action idempotency key was reused with different content")
        return _copy(winner)

    async def find_canvas_agent_action_result(
        self,
        scope: ScopeContext,
        canvas_id: str,
        idempotency_key: str,
        *,
        request_digest: str,
    ) -> CanvasActionResult | None:
        """Find one durable successful Agent Apply receipt for reconciliation.

        This is an intentionally narrow *internal* lookup.  Unlike the
        public action finder, it may inspect receipts authored by another
        principal when an elevated worker/admin scope is reconciling a shared
        Canvas.  It never broadens ordinary Canvas reads: the target Canvas,
        workspace/project, request key and digest are all validated, and an
        ambiguous/malformed receipt fails closed instead of returning an
        arbitrary action.
        """

        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        if not _SHA256.fullmatch(request_digest):
            raise ValueError("invalid Canvas action request digest")
        _scope_key(scope)
        # Elevated roles may reconcile a Canvas owned by another principal;
        # ordinary editors remain bound to their own Canvas visibility.
        target_key = self._resolve_key(scope, canvas_id)
        document = self.canvases.get(target_key)
        if document is None or self._internal_marker_for_key(target_key) is not None:
            raise CanvasNotFound("Canvas not found")
        principal, workspace, project = _scope_key(scope)
        del principal
        encoded_principal = _canvas_apply_key_principal(idempotency_key)
        scoped = [
            action
            for (_row_principal, row_workspace, row_project, row_canvas, row_key), action in self.actions.items()
            if row_workspace == workspace
            and row_project == project
            and row_key == idempotency_key
            and row_canvas == canvas_id
            and encoded_principal == action.principal_id
        ]
        # Only fully-qualified receipts participate in cardinality.  Rows for
        # another Canvas/principal, a changed digest, or a non-Agent/non-
        # successful action are unrelated noise and must not create an
        # ambiguity or poisoning path.
        matches = [
            action
            for action in scoped
            if action.request_digest == request_digest
            and action.actor_type == "agent"
            and action.action_type == "apply_agent_plan"
            and (action.status is CanvasActionStatus.SUCCEEDED or str(action.status) == CanvasActionStatus.SUCCEEDED.value)
            and bool(action.result_revision_id)
        ]
        if not matches:
            return None
        if len(matches) != 1:
            raise IdempotencyConflict("Canvas Agent apply receipt is ambiguous")
        action = matches[0]

        # Locate the immutable revision under the action's owning principal;
        # revision IDs are globally opaque but process-local projections keep
        # the principal in their key.  Do not fall back to another Canvas.
        revision: CanvasRevision | None = None
        revision_key: tuple[str, str, str, str] | None = None
        for key, revisions in self.revisions.items():
            if key[1:] != (workspace, project, canvas_id):
                continue
            candidate = next((item for item in revisions if item.revision_id == action.result_revision_id), None)
            if candidate is not None:
                if revision is not None:
                    raise IdempotencyConflict("Canvas Agent apply result revision is ambiguous")
                revision = candidate
                revision_key = key
        if revision is None:
            raise CanvasError("Canvas Agent apply receipt result revision is missing")
        if revision.canvas_id != canvas_id or revision.workspace_id != workspace or revision.project_id != project:
            raise CanvasError("Canvas Agent apply result revision is outside the Canvas scope")

        # Exactly one durable activity event must correspond to the action.
        # The replay path must not synthesize an event because that would hide
        # a partial commit and make reconciliation non-deterministic.
        events: list[CanvasEvent] = []
        for key, rows in self.events_by_canvas.items():
            if key[1:] != (workspace, project, canvas_id):
                continue
            events.extend(item for item in rows if item.action_id == action.action_id)
        if len(events) != 1:
            raise CanvasError("Canvas Agent apply receipt must have exactly one event")
        event = events[0]
        if event.canvas_id != canvas_id or event.action_id != action.action_id:
            raise CanvasError("Canvas Agent apply receipt event is invalid")
        payload_revision = event.payload.get("revision_id") if isinstance(event.payload, Mapping) else None
        if payload_revision != revision.revision_id:
            raise CanvasError("Canvas Agent apply receipt event revision does not match result")
        # ``revision_key`` is intentionally retained above as an invariant
        # marker; use it to make the ownership relation explicit in review.
        if revision_key is None:  # pragma: no cover - guarded by revision lookup
            raise CanvasError("Canvas Agent apply result revision is unavailable")
        return CanvasActionResult(action=_copy(action), revision=_copy(revision), event=_copy(event))

    async def events(self, scope: ScopeContext, canvas_id: str, *, after_sequence: int = 0, limit: int = 100) -> list[CanvasEvent]:
        key, _document = self._require_public_canvas(scope, canvas_id)
        return [_copy(item) for item in self.events_by_canvas[key] if item.sequence > after_sequence][: max(1, min(limit, 500))]

    def _append_event(self, scope: ScopeContext, canvas_id: str, event_type: str, payload: Mapping[str, Any], *, action_id: str | None = None, node_id: str | None = None) -> CanvasEvent:
        key = self._resolve_key(scope, canvas_id)
        event = CanvasEvent(canvas_id=canvas_id, action_id=action_id, node_id=node_id, principal_id=scope.principal_id,
                            workspace_id=scope.workspace_id, project_id=scope.project_id or "", sequence=len(self.events_by_canvas[key]) + 1,
                            event_type=event_type, payload=dict(payload))
        self.events_by_canvas[key].append(event)
        return event

    async def _resolve_storyboard_source(self, scope: ScopeContext, source: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve a Sequence/scene into a canonical Canvas node.

        ``storyboard_source`` is deliberately a read-only reference to the
        existing Sequence service.  The resolver, rather than the browser,
        owns the node kind/title/instruction and the semantic lineage payload.
        This prevents forged asset/output/run identifiers from entering a
        public Canvas revision while keeping the conversion action small.
        """

        resolver = self.storyboard_source_resolver
        if not callable(resolver):
            raise CanvasError("Storyboard source resolver is unavailable")
        resolved = resolver(scope, dict(source))
        resolved = await _maybe_await(resolved)
        if not isinstance(resolved, Mapping):
            raise CanvasError("Storyboard source resolver returned an invalid node")
        # A resolver may return only the canonical CanvasNode fields.  In
        # particular, it cannot smuggle arbitrary browser metadata into the
        # immutable graph through a broad mapping.
        _reject_unknown_action_fields(
            resolved,
            frozenset({"node_id", "kind", "title", "instruction", "payload", "execution"}),
            "resolved storyboard source",
        )
        try:
            node = CanvasNode.model_validate(dict(resolved))
        except (TypeError, ValueError) as exc:
            raise CanvasError("Storyboard source resolver returned an invalid node") from exc
        return node.model_dump(mode="python")

    async def _resolve_branch_source_output(
        self,
        scope: ScopeContext,
        source_node: CanvasNode,
    ) -> CanvasSourceBinding:
        """Resolve the live image output used as a branch parent.

        A branch is a convenience mutation over an existing Canvas node.  The
        parent therefore has to have an adopted, ready output at mutation
        time, while its execution binding remains irrelevant.  The canonical
        source resolver still re-reads the durable asset/output and pins all
        typed lineage before the child is persisted.
        """

        if source_node.kind not in {"image", "asset"}:
            raise CanvasError("branch source node must be an image or asset node")
        if source_node.current_output is None:
            raise CanvasError("branch source node has no adopted output")
        if source_node.status in _REFERENCE_EDGE_SOURCE_STATUSES or source_node.stale_inputs:
            raise CanvasError("branch source node is not ready")
        if source_node.status not in {"ready", "accepted"}:
            raise CanvasError("branch source node is not adopted")
        binding = await self._resolve_reference_binding(scope, source_node.current_output)
        if binding.asset_id is None:
            raise CanvasError("branch source asset lineage is unavailable")
        return binding

    async def _resolve_branch_asset_metadata(
        self,
        scope: ScopeContext,
        asset_id: str,
        *,
        expected_checksum: str | None = None,
        source_binding: CanvasSourceBinding | None = None,
    ) -> dict[str, Any]:
        """Read scoped canonical Asset metadata for branch validation.

        The production Canvas source resolver intentionally exposes only the
        public lineage fields.  Branch dimension checks consequently prefer
        the existing Run/Asset store (including a dispatcher-injected fake),
        and fall back to the source resolver when that store is unavailable.
        No Canvas-local media record is created.
        """

        _assert_id(asset_id, "ast", "branch asset ID")
        run_store = getattr(self, "run_store", None)
        if run_store is None:
            run_store = getattr(getattr(self, "dispatcher", None), "run_store", None)

        resolved: Any | None = None
        ready_output_contract = False
        resolver = getattr(run_store, "resolve_asset_metadata", None)
        if callable(resolver):
            try:
                resolved = await _maybe_await(resolver(scope, asset_id))
            except ScopeViolation:
                raise
            except (KeyError, LookupError, ValueError, CanvasNotFound) as exc:
                raise CanvasError("branch asset is unavailable") from exc

        if resolved is None and source_binding is not None and source_binding.source_type == "output_version":
            # Some existing RunStore adapters expose OutputVersion reference
            # metadata (MIME/state) separately from the source projection
            # (width/height).  Compose those two canonical read shapes when
            # an Asset metadata method is not available.
            output_reference = getattr(run_store, "resolve_output_version_reference", None)
            output_source = getattr(run_store, "resolve_output_version_source", None)
            output_value: Any | None = None
            if callable(output_reference):
                try:
                    try:
                        output_value = await _maybe_await(
                            output_reference(
                                scope,
                                source_binding.source_id,
                                expected_checksum=source_binding.source_checksum,
                            )
                        )
                    except TypeError:
                        output_value = await _maybe_await(output_reference(scope, source_binding.source_id))
                except ScopeViolation:
                    raise
                except (KeyError, LookupError, ValueError, CanvasNotFound) as exc:
                    raise CanvasError("branch asset is unavailable") from exc
                # The existing RunStore reference method is a canonical
                # scoped resolver whose contract already rejects non-ready
                # OutputVersions.  It may omit a redundant ``state`` field;
                # track that proof separately instead of writing a synthetic
                # state into the persisted Canvas payload.
                ready_output_contract = output_value is not None
            if callable(output_source):
                try:
                    try:
                        source_value = await _maybe_await(output_source(scope, source_binding.source_id))
                    except TypeError:
                        source_value = await _maybe_await(output_source(scope, source_binding.source_id, expected_checksum=source_binding.source_checksum))
                except ScopeViolation:
                    raise
                except (KeyError, LookupError, ValueError, CanvasNotFound) as exc:
                    raise CanvasError("branch asset is unavailable") from exc
                # ``resolve_output_version_source`` is the existing Body
                # Repair resolver and likewise guarantees a ready image.
                ready_output_contract = ready_output_contract or source_value is not None
                if output_value is None:
                    output_value = source_value
                elif isinstance(output_value, Mapping) and isinstance(source_value, Mapping):
                    output_value = {**dict(output_value), **{key: value for key, value in source_value.items() if key not in output_value or output_value[key] is None}}
            resolved = output_value

        # A narrow source resolver is enough for contract/fake compositions
        # that do not expose the full Asset store.  Prefer the caller's typed
        # output binding for the source asset so an output-version resolver
        # may also provide width/height metadata.
        needs_dimensions = resolved is not None and (
            (isinstance(resolved, Mapping) and (resolved.get("width") is None or resolved.get("height") is None))
            or (not isinstance(resolved, Mapping) and (getattr(resolved, "width", None) is None or getattr(resolved, "height", None) is None))
        )
        if (resolved is None or needs_dimensions) and callable(self.source_resolver):
            binding = source_binding or CanvasSourceBinding(
                source_type="asset",
                source_id=asset_id,
                asset_id=asset_id,
                source_checksum=expected_checksum,
            )
            attempts: tuple[Callable[[], Any], ...] = (
                # Branch validation may opt into the richer CAS-backed
                # dimension projection.  The public resolver keeps its
                # historical two-argument shape for generic bindings.
                lambda: self.source_resolver(scope, binding, include_dimensions=True),
                lambda: self.source_resolver(scope, binding),
                lambda: self.source_resolver(scope, binding.source_type, binding.source_id),
            )
            for attempt in attempts:
                try:
                    source_resolved = await _maybe_await(attempt())
                    if resolved is None:
                        resolved = source_resolved
                    elif isinstance(resolved, Mapping) and isinstance(source_resolved, Mapping):
                        resolved = {
                            **dict(resolved),
                            **{
                                key: value
                                for key, value in source_resolved.items()
                                if key not in resolved or resolved[key] is None
                            },
                        }
                    elif isinstance(source_resolved, Mapping):
                        # The durable RunStore returns ``AssetMetadata`` while
                        # the API source projection is a public mapping.  A
                        # missing dimension in the former must be enriched by
                        # the latter before the strict branch checks below;
                        # otherwise a valid CAS probe is silently discarded.
                        if isinstance(resolved, BaseModel):
                            resolved = resolved.model_dump(mode="python")
                        else:
                            resolved = {
                                name: getattr(resolved, name, None)
                                for name in (
                                    "asset_id",
                                    "checksum",
                                    "source_checksum",
                                    "mime_type",
                                    "state",
                                    "width",
                                    "height",
                                    "workspace_id",
                                    "project_id",
                                    "storage_key",
                                )
                            }
                        resolved = {
                            **resolved,
                            **{
                                key: value
                                for key, value in source_resolved.items()
                                if key not in resolved or resolved[key] is None
                            },
                        }
                    break
                except TypeError:
                    continue
                except ScopeViolation:
                    raise
                except (KeyError, LookupError, ValueError, CanvasNotFound) as exc:
                    raise CanvasError("branch asset is unavailable") from exc

        if resolved is None:
            raise CanvasError("branch asset metadata resolver is unavailable")

        def field(name: str, default: Any = None) -> Any:
            if isinstance(resolved, Mapping):
                return resolved.get(name, default)
            return getattr(resolved, name, default)

        resolved_asset_id = field("asset_id")
        if not isinstance(resolved_asset_id, str) or resolved_asset_id != asset_id:
            raise CanvasError("branch asset resolved to another object")
        for scope_field in ("workspace_id", "project_id"):
            actual_scope = field(scope_field)
            if actual_scope is not None and str(actual_scope) != str(getattr(scope, scope_field)):
                raise ScopeViolation("branch asset is outside current scope")
        state = field("state")
        state_text = getattr(state, "value", state)
        if state_text is None and ready_output_contract:
            state_text = "ready"
        if state_text is None or str(state_text).lower() != "ready":
            raise CanvasError("branch asset is not ready")
        mime_type = field("mime_type")
        mime_text = str(mime_type or "").strip().lower()
        if not mime_text.startswith("image/"):
            raise CanvasError("branch asset is not an image")
        checksum = field("checksum")
        if checksum is None:
            checksum = field("source_checksum")
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise CanvasError("branch asset checksum is unavailable")
        if expected_checksum is not None and checksum != expected_checksum:
            raise CanvasRevisionConflict("branch asset checksum is stale")
        width = field("width")
        height = field("height")
        if (
            isinstance(width, bool)
            or not isinstance(width, int)
            or width <= 0
            or isinstance(height, bool)
            or not isinstance(height, int)
            or height <= 0
        ):
            raise CanvasError("branch asset dimensions are unavailable")
        return {
            "asset_id": asset_id,
            "checksum": checksum,
            "mime_type": mime_text,
            "width": width,
            "height": height,
            "state": "ready",
        }

    async def _validate_branch_mask(
        self,
        scope: ScopeContext,
        source_binding: CanvasSourceBinding,
        mask_asset_id: str,
    ) -> tuple[str, str]:
        """Validate and return the canonical PNG mask ID/checksum."""

        if source_binding.asset_id is None:
            raise CanvasError("branch source asset lineage is unavailable")
        if source_binding.asset_id == mask_asset_id:
            raise CanvasError("branch source and mask must be different assets")
        source_metadata = await self._resolve_branch_asset_metadata(
            scope,
            source_binding.asset_id,
            expected_checksum=source_binding.source_checksum,
            source_binding=source_binding,
        )
        mask_metadata = await self._resolve_branch_asset_metadata(scope, mask_asset_id)
        if mask_metadata["mime_type"] != "image/png":
            raise CanvasError("branch mask must be a PNG image")
        if (
            mask_metadata["width"] != source_metadata["width"]
            or mask_metadata["height"] != source_metadata["height"]
        ):
            raise CanvasError("branch mask dimensions must match the source image")

        # The same reference resolver protects the mask's scope/state/media
        # contract and enriches a binding when the source resolver is the
        # only available canonical store.  Keep the checksum read above as
        # the value that is persisted on the child payload.
        mask_binding = CanvasSourceBinding(
            source_type="asset",
            source_id=mask_asset_id,
            source_checksum=mask_metadata["checksum"],
            asset_id=mask_asset_id,
        )
        validated_mask = await self._resolve_reference_binding(scope, mask_binding)
        if validated_mask.asset_id != mask_asset_id or validated_mask.source_checksum != mask_metadata["checksum"]:
            raise CanvasRevisionConflict("branch mask checksum is stale")
        return mask_asset_id, mask_metadata["checksum"]

    async def _validate_generation_branch(
        self,
        scope: ScopeContext,
        node: CanvasNode,
        nodes: list[CanvasNode],
        edges: list[CanvasEdge],
    ) -> dict[str, Any]:
        """Re-resolve a branch parent and build its provider input semantics."""

        payload = node.payload
        operation = payload.get(_BRANCH_OPERATION_KEY)
        if operation is None:
            # A generic edit_input edge remains a historical dependency edge;
            # only the server-owned branch marker opts a child into this
            # strict source/mask contract.
            return {}
        if operation not in {"inpaint", "ai_edit", "variation", "region_edit", "video_i2va"}:
            raise CanvasError("Canvas branch operation is invalid")
        video_branch = operation == "video_i2va"
        if video_branch:
            if node.kind != "video" or node.execution is None or node.execution.kind not in {"video", "h3"}:
                raise CanvasError("Canvas video branch child requires a video execution binding")
            if payload.get("h3_mode") != "I2VA":
                raise CanvasError("Canvas video branch requires server-owned I2VA mode")
            selector_id = node.execution.workflow_selector_id
            if not isinstance(selector_id, str) or not re.fullmatch(r"wsl_[A-Za-z0-9_-]{8,160}", selector_id):
                raise CanvasError("Canvas video branch requires a workflow selector")
            # Selector version/profile/model/adapter and native mode are
            # registry-owned.  Canvas only persists the selector identity that
            # the browser chose from the verified catalog; accepting the other
            # execution fields would let a client mix evidence from another
            # workflow into the Video plan.
            if any(
                getattr(node.execution, field_name) is not None
                for field_name in (
                    "workflow_version_id",
                    "render_profile_id",
                    "provider_id",
                    "model_id",
                    "h3_mode",
                )
            ):
                raise CanvasError("Canvas video branch execution metadata is server-owned")
            if any(payload.get(field_name) is not None for field_name in ("image_semantics", "input_asset_ids", "attachment_roles")):
                raise CanvasError("Canvas video branch cannot carry image dispatch semantics")
        elif node.kind != "image" or node.execution is None or node.execution.kind != "image":
            raise CanvasError("Canvas branch child requires an image execution binding")
        if node.status in {"queued", "running"}:
            raise CanvasRevisionConflict("Canvas branch target is active")

        source_node_id = payload.get(_BRANCH_SOURCE_NODE_ID_KEY)
        if not isinstance(source_node_id, str):
            raise CanvasError("Canvas branch source node is missing")
        _assert_id(source_node_id, "cvn", "branch source node ID")
        branch_edges = [
            edge
            for edge in edges
            if edge.target_node_id == node.node_id and _branch_input_edge(edge)
        ]
        if len(branch_edges) != 1:
            raise CanvasError("Canvas branch must have exactly one edit input edge")
        edge = branch_edges[0]
        if edge.source_node_id != source_node_id:
            raise CanvasRevisionConflict("Canvas branch source edge is stale")
        source = next((item for item in nodes if item.node_id == source_node_id), None)
        if source is None:
            raise CanvasNotFound("Canvas branch source node not found")
        source_binding = await self._resolve_branch_source_output(scope, source)
        # The child edge is the immutable identity pin.  A live parent output
        # with a changed checksum/asset ancestry must be regenerated through a
        # fresh branch rather than silently retargeting this child.
        if not _edge_matches_binding(edge, source_binding, strict=True):
            raise CanvasRevisionConflict("Canvas branch source edge lineage is stale")

        stored_binding = payload.get(_BRANCH_SOURCE_BINDING_KEY)
        if not isinstance(stored_binding, Mapping):
            raise CanvasError("Canvas branch source binding is missing")
        if isinstance(stored_binding, Mapping):
            if "bound_source_type" in stored_binding:
                stored_lineage = {
                    name: stored_binding.get(name)
                    for name in (
                        "bound_source_type",
                        "bound_source_id",
                        "bound_source_checksum",
                        "bound_run_id",
                        "bound_asset_id",
                        "bound_output_version_id",
                    )
                }
                if stored_lineage != _binding_lineage(source_binding):
                    raise CanvasRevisionConflict("Canvas branch source binding is stale")
            elif "source_type" in stored_binding and "source_id" in stored_binding:
                try:
                    typed_binding = CanvasSourceBinding.model_validate(stored_binding)
                except (TypeError, ValueError) as exc:
                    raise CanvasError("Canvas branch source binding is invalid") from exc
                if _binding_lineage(typed_binding) != _binding_lineage(source_binding):
                    raise CanvasRevisionConflict("Canvas branch source binding is stale")
            else:
                raise CanvasError("Canvas branch source binding is invalid")
        stored_lineage = payload.get(_BRANCH_SOURCE_LINEAGE_KEY)
        if not isinstance(stored_lineage, Mapping):
            raise CanvasError("Canvas branch source lineage is missing")
        if isinstance(stored_lineage, Mapping):
            expected = {
                name: stored_lineage.get(name)
                for name in (
                    "bound_source_type",
                    "bound_source_id",
                    "bound_source_checksum",
                    "bound_run_id",
                    "bound_asset_id",
                    "bound_output_version_id",
                )
            }
            if expected != _binding_lineage(source_binding):
                raise CanvasRevisionConflict("Canvas branch source lineage is stale")

        source_asset_id = source_binding.asset_id
        if source_asset_id is None:
            raise CanvasError("Canvas branch source asset lineage is unavailable")
        if video_branch and (
            not isinstance(source_binding.source_checksum, str)
            or not _SHA256.fullmatch(source_binding.source_checksum)
        ):
            raise CanvasError("Canvas video branch source checksum is unavailable")
        mask_asset_id: str | None = None
        if operation == "inpaint":
            mask_asset_id = payload.get(_BRANCH_MASK_ASSET_ID_KEY)
            if not isinstance(mask_asset_id, str):
                raise CanvasError("Canvas inpaint branch mask is missing")
            _assert_id(mask_asset_id, "ast", "branch mask asset ID")
            stored_mask_checksum = payload.get(_BRANCH_MASK_CHECKSUM_KEY)
            if not isinstance(stored_mask_checksum, str) or not _SHA256.fullmatch(stored_mask_checksum):
                raise CanvasError("Canvas branch mask checksum is missing")
            _mask_id, mask_checksum = await self._validate_branch_mask(scope, source_binding, mask_asset_id)
            if mask_checksum != stored_mask_checksum:
                raise CanvasRevisionConflict("Canvas branch mask checksum is stale")
        elif payload.get(_BRANCH_MASK_ASSET_ID_KEY) is not None or payload.get(_BRANCH_MASK_CHECKSUM_KEY) is not None:
            raise CanvasError("Canvas mask is only allowed for an inpaint branch")

        if video_branch:
            # VideoStore projects this canonical Canvas binding into its
            # server-assigned ``first_frame`` role.  Do not return image
            # semantics or asset ID arrays here: those are specific to the
            # image adapter and would make a video request look like an image
            # edit to downstream dispatch/reconcile code.
            return {
                "branch_operation": operation,
                "branch_source_binding": source_binding.model_dump(mode="json"),
                "branch_source_lineage": _binding_lineage(source_binding),
                "h3_mode": "I2VA",
            }

        result = {
            "input_asset_ids": (source_asset_id, *((mask_asset_id,) if mask_asset_id is not None else ())),
            "image_semantics": self._branch_image_semantics(
                operation,
                source_asset_id,
                mask_asset_id=mask_asset_id,
                region_plan=(payload.get("image_semantics") or {}).get("region_plan"),
            ),
        }
        if operation != "inpaint":
            # Cloud OpenAI/Gemini edit paths consume a generic reference
            # asset.  The provider layer does not accept an ImageToImageSpec
            # strength/noise translation for these branches.
            result["attachment_roles"] = {source_asset_id: "reference"}
        return result

    @staticmethod
    def _branch_image_semantics(
        operation: str,
        source_asset_id: str,
        *,
        mask_asset_id: str | None = None,
        region_plan: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the existing typed image semantic envelope for a branch."""

        image_to_image: dict[str, Any] | None = None
        inpaint: dict[str, Any] | None = None
        if operation == "inpaint":
            if mask_asset_id is None:
                raise CanvasError("inpaint branch requires a mask")
            inpaint = {
                "asset_id": source_asset_id,
                "mask_asset_id": mask_asset_id,
                "add_original_image": True,
            }
        else:
            # Cloud OpenAI/Gemini edit paths consume a generic reference
            # dispatch.  ImageToImageSpec strength/noise is intentionally not
            # invented or translated here; the branch operation remains the
            # server-owned semantic distinction.
            image_to_image = None
        plan = None
        if operation == "region_edit":
            from .image_semantics import ImageRegionPlan
            plan = ImageRegionPlan.model_validate(region_plan)
            if plan.kind != "edit" or any(
                item.source_asset_id != source_asset_id
                for item in plan.regions if item.operation != "create"
            ):
                raise CanvasError("Canvas region plan source does not match parent")
        elif region_plan is not None:
            raise CanvasError("region plan requires region_edit branch")
        return {
            **({"region_plan": plan.model_dump(mode="json")} if plan is not None else {}),
            "characters": [],
            "preserve_character_order": True,
            "image_to_image": image_to_image,
            "inpaint": inpaint,
            "vibes": [],
        }

    async def _apply_branch_source(
        self,
        scope: ScopeContext,
        raw_node: Mapping[str, Any],
        branch_source: Mapping[str, Any] | CanvasBranchSource,
        nodes: list[CanvasNode],
        edges: list[CanvasEdge],
        node_id: str,
    ) -> tuple[dict[str, Any], CanvasEdge]:
        """Resolve a branch request and return a server-owned child/edge."""

        branch = branch_source if isinstance(branch_source, CanvasBranchSource) else CanvasBranchSource.model_validate(branch_source)
        source = next((item for item in nodes if item.node_id == branch.source_node_id), None)
        if source is None:
            raise CanvasNotFound("Canvas branch source node not found")
        if source.node_id == node_id:
            raise CanvasError("Canvas branch cannot target its source node")
        if any(item.node_id == node_id for item in nodes):
            raise ValueError("Canvas node ID already exists")
        video_branch = branch.operation == "video_i2va"
        expected_kind = "video" if video_branch else "image"
        if raw_node.get("kind") != expected_kind:
            raise CanvasError(
                "Canvas video branch child must be a video node"
                if video_branch
                else "Canvas branch child must be an image node"
            )
        execution_raw = raw_node.get("execution")
        try:
            execution = CanvasExecutionBinding.model_validate(execution_raw)
        except (TypeError, ValueError) as exc:
            raise CanvasError(
                "Canvas video branch child requires a video execution binding"
                if video_branch
                else "Canvas branch child requires an image execution binding"
            ) from exc
        if video_branch:
            if execution.kind not in {"video", "h3"}:
                raise CanvasError("Canvas video branch child requires a video execution binding")
            if not isinstance(execution.workflow_selector_id, str) or not re.fullmatch(
                r"wsl_[A-Za-z0-9_-]{8,160}", execution.workflow_selector_id
            ):
                raise CanvasError("Canvas video branch requires a workflow selector")
            if any(
                getattr(execution, field_name) is not None
                for field_name in (
                    "workflow_version_id",
                    "render_profile_id",
                    "provider_id",
                    "model_id",
                    "h3_mode",
                )
            ):
                raise CanvasError("Canvas video branch execution metadata is server-owned")
        else:
            if execution.kind != "image":
                raise CanvasError("Canvas branch child requires an image execution binding")
            if not isinstance(execution.model_id, str) or not re.fullmatch(r"(?:ims|imd|ien)_[A-Za-z0-9_-]{8,160}", execution.model_id):
                raise CanvasError("Canvas branch child requires an opaque image model ID")

        source_binding = await self._resolve_branch_source_output(scope, source)
        mask_asset_id: str | None = None
        mask_checksum: str | None = None
        if branch.operation == "inpaint":
            # CanvasBranchSource validates presence; keep the explicit check
            # for callers that invoke this helper with a compatibility model.
            if branch.mask_asset_id is None:
                raise CanvasError("inpaint branch_source requires mask_asset_id")
            mask_asset_id, mask_checksum = await self._validate_branch_mask(
                scope,
                source_binding,
                branch.mask_asset_id,
            )

        source_asset_id = source_binding.asset_id
        if source_asset_id is None:  # pragma: no cover - guarded by resolver
            raise CanvasError("branch source asset lineage is unavailable")
        payload: dict[str, Any] = {
            _BRANCH_OPERATION_KEY: branch.operation,
            _BRANCH_SOURCE_NODE_ID_KEY: source.node_id,
            # Keep the binding in its typed CanvasSourceBinding shape for
            # audit/read clients.  The parallel lineage projection makes the
            # exact edge pin visible without exposing any provider details.
            _BRANCH_SOURCE_BINDING_KEY: source_binding.model_dump(mode="json"),
            _BRANCH_SOURCE_LINEAGE_KEY: _binding_lineage(source_binding),
        }
        if video_branch:
            # I2VA is derived from the verified video branch contract; the
            # client cannot select or override this mode in the add-node
            # envelope.
            payload["h3_mode"] = "I2VA"
        if not video_branch:
            payload["image_semantics"] = self._branch_image_semantics(
                branch.operation,
                source_asset_id,
                mask_asset_id=mask_asset_id,
                region_plan=(_bind_canvas_region_draft(branch.region_plan, source_asset_id) if branch.operation == "region_edit" else None),
            )
        if mask_asset_id is not None:
            payload[_BRANCH_MASK_ASSET_ID_KEY] = mask_asset_id
            payload[_BRANCH_MASK_CHECKSUM_KEY] = mask_checksum

        child = dict(raw_node)
        child["node_id"] = node_id
        child["payload"] = payload
        edge_id = opaque_id("cve2")
        while any(item.edge_id == edge_id for item in edges):
            edge_id = opaque_id("cve2")
        edge = CanvasEdge(
            edge_id=edge_id,
            source_node_id=source.node_id,
            target_node_id=node_id,
            source_slot="output",
            target_slot="input",
            relation="edit_input",
            **_binding_lineage(source_binding),
        )
        return child, edge

    async def _apply_action(self, scope: ScopeContext, graph: CanvasGraph, request: CanvasActionRequest, *, actor_type: CanvasActorType,
                            canvas_id: str | None = None, current_revision_id: str | None = None) -> tuple[CanvasGraph, list[str], Any | None]:
        payload = dict(request.payload)
        action = request.action_type
        # Re-run the structural authority check at the mutation seam even
        # when a compatibility caller constructed the request model earlier.
        _validate_canvas_action_payload(action, payload)
        nodes = list(graph.nodes)
        edges = list(graph.edges)
        groups = list(graph.groups)
        dispatch_result = None
        summary = [action]
        if action == "add_node":
            if "storyboard_source" in payload:
                raw = await self._resolve_storyboard_source(scope, payload["storyboard_source"])
                edge = None
            else:
                branch_source = payload.get("branch_source")
                if branch_source is not None:
                    # ``branch_source`` is an action-level envelope.  It may
                    # sit beside the established ``node`` envelope, but it
                    # must never be copied into CanvasNode.extra or persisted
                    # as an untrusted payload value.
                    if "node" in payload:
                        raw = dict(payload["node"])
                    else:
                        raw = {key: value for key, value in payload.items() if key != "branch_source"}
                        raw = dict(raw)
                else:
                    raw = _extract_payload(payload, "node") or payload
                    raw = dict(raw)
                edge = None
            raw.setdefault("node_id", opaque_id("cvn"))
            node_id = raw["node_id"]
            _assert_id(node_id, "cvn", "node_id")
            if any(item.node_id == node_id for item in nodes):
                raise ValueError("Canvas node ID already exists")
            if "branch_source" in payload and "storyboard_source" not in payload:
                raw, edge = await self._apply_branch_source(
                    scope,
                    raw,
                    payload["branch_source"],
                    nodes,
                    edges,
                    node_id,
                )
            node = CanvasNode.model_validate(raw)
            nodes.append(node)
            if edge is not None:
                edges.append(edge)
        elif action == "update_node":
            node_id = _extract_payload(payload, "node_id", "id")
            _assert_id(node_id, "cvn", "node_id")
            index = next((i for i, item in enumerate(nodes) if item.node_id == node_id), None)
            if index is None:
                raise CanvasNotFound("Canvas node not found")
            raw = dict(payload.get("changes") or payload.get("node") or {})
            raw.pop("node_id", None)
            nodes[index] = nodes[index].model_copy(update=raw)
            # Revalidate payload validators after model_copy update.
            nodes[index] = CanvasNode.model_validate(nodes[index].model_dump(mode="json"))
        elif action == "remove_node":
            node_id = _extract_payload(payload, "node_id", "id")
            _assert_id(node_id, "cvn", "node_id")
            if not any(item.node_id == node_id for item in nodes):
                raise CanvasNotFound("Canvas node not found")
            # A queued/running target owns an immutable input set for its
            # active dispatch. Removing a reference or typed branch source
            # would otherwise mutate the set while the worker is executing.
            for edge in edges:
                if not (_reference_edge(edge) or _branch_edge(edge)) or edge.source_node_id != node_id:
                    continue
                target = next((item for item in nodes if item.node_id == edge.target_node_id), None)
                if target is not None and target.status in {"queued", "running"}:
                    raise CanvasRevisionConflict(
                        "Canvas multi-reference target is active"
                        if _reference_edge(edge)
                        else "Canvas branch target is active"
                    )
            nodes = [item for item in nodes if item.node_id != node_id]
            edges = [item for item in edges if item.source_node_id != node_id and item.target_node_id != node_id]
            # Removing the final member removes the semantic frame as well;
            # this keeps CanvasGroup's non-empty membership invariant and lets
            # the layout projection prune its geometry on the next hydrate.
            groups = [
                item.model_copy(update={"node_ids": tuple(n for n in item.node_ids if n != node_id)})
                for item in groups
                if len(item.node_ids) > 1 or node_id not in item.node_ids
            ]
            # Removing a member can shift every following member's ordinal;
            # normalize the surviving bidirectional membership in the same
            # semantic revision rather than leaving a stale order_index.
            order_by_group = {
                group.group_id: {member_id: position for position, member_id in enumerate(group.node_ids)}
                for group in groups
            }
            nodes = [
                item.model_copy(update={"order_index": order_by_group[item.group_id][item.node_id]})
                if item.group_id in order_by_group and item.node_id in order_by_group[item.group_id]
                else item.model_copy(update={"group_id": None, "order_index": 0})
                if item.group_id is not None and item.group_id not in order_by_group
                else item
                for item in nodes
            ]
        elif action == "connect_nodes":
            raw = dict(payload.get("edge") or payload)
            raw.setdefault("edge_id", opaque_id("cve2"))
            edge = CanvasEdge.model_validate(raw)
            if any(item.edge_id == edge.edge_id for item in edges):
                raise ValueError("Canvas edge ID already exists")
            if edge.relation == "edit_input":
                target = next((item for item in nodes if item.node_id == edge.target_node_id), None)
                if target is not None and target.status in {"queued", "running"} and (
                    _branch_node(target)
                    or any(_branch_edge(existing) for existing in edges if existing.target_node_id == target.node_id)
                ):
                    raise CanvasRevisionConflict("Canvas branch target is active")
            if _reference_edge(edge):
                edge = await self._pin_reference_edge(scope, edge, nodes, edges)
            edges.append(edge)
        elif action == "disconnect_nodes":
            edge_id = _extract_payload(payload, "edge_id", "id")
            _assert_id(edge_id, "cve2", "edge_id")
            removed = next((item for item in edges if item.edge_id == edge_id), None)
            if removed is None:
                raise CanvasNotFound("Canvas edge not found")
            if _reference_edge(removed) or _branch_edge(removed):
                target = next((item for item in nodes if item.node_id == removed.target_node_id), None)
                if target is not None and target.status in {"queued", "running"}:
                    raise CanvasRevisionConflict(
                        "Canvas multi-reference target is active"
                        if _reference_edge(removed)
                        else "Canvas branch target is active"
                    )
            edges = [item for item in edges if item.edge_id != edge_id]
        elif action == "group_nodes":
            raw = dict(payload.get("group") or payload)
            if "id" in raw:
                raw["group_id"] = raw.pop("id")
            raw.setdefault("group_id", opaque_id("cvg"))
            group = CanvasGroup.model_validate(raw)
            if any(item.group_id == group.group_id for item in groups):
                raise ValueError("Canvas group ID already exists")
            if len(group.node_ids) > _MAX_NODES:
                raise ValueError(f"Canvas group has at most {_MAX_NODES} nodes")
            node_ids = set(group.node_ids)
            # A node may belong to at most one semantic group. Reject the
            # attempted overlap before mutating either side of the
            # bidirectional membership relation.
            for existing in groups:
                if node_ids.intersection(existing.node_ids):
                    raise ValueError("Canvas node cannot belong to multiple groups")
            if any(item.group_id is not None and item.node_id in node_ids for item in nodes):
                raise ValueError("Canvas node cannot belong to multiple groups")
            groups.append(group)
            order = {node_id: index for index, node_id in enumerate(group.node_ids)}
            nodes = [
                item.model_copy(update={"group_id": group.group_id, "order_index": order[item.node_id]})
                if item.node_id in node_ids else item
                for item in nodes
            ]
        elif action == "ungroup_nodes":
            group_id = _extract_payload(payload, "group_id", "id")
            _assert_id(group_id, "cvg", "group_id")
            group = next((item for item in groups if item.group_id == group_id), None)
            if group is None:
                raise CanvasNotFound("Canvas group not found")
            groups = [item for item in groups if item.group_id != group_id]
            members = set(group.node_ids)
            nodes = [
                item.model_copy(update={"group_id": None, "order_index": 0})
                if item.group_id == group_id or item.node_id in members else item
                for item in nodes
            ]
        elif action == "reorder_group":
            group_id = _extract_payload(payload, "group_id", "id")
            _assert_id(group_id, "cvg", "group_id")
            index = next((i for i, item in enumerate(groups) if item.group_id == group_id), None)
            if index is None:
                raise CanvasNotFound("Canvas group not found")
            group = groups[index]
            # reorder_group is the existing bounded group mutation seam: it
            # can update title and membership while retaining the action
            # type, idempotency, and agent review contract. No new semantic
            # action type is introduced for rename.
            new_node_ids = tuple(group.node_ids)
            if "node_ids" in payload:
                raw_node_ids = payload["node_ids"]
                if not isinstance(raw_node_ids, (list, tuple)):
                    raise ValueError("reorder_group node_ids must be an array")
                if len(raw_node_ids) > _MAX_NODES:
                    raise ValueError(f"reorder_group supports at most {_MAX_NODES} nodes")
                new_node_ids = tuple(_assert_id(item, "cvn", "group node ID") for item in raw_node_ids)
                if len(new_node_ids) != len(set(new_node_ids)):
                    raise ValueError("reorder_group node IDs must be unique")
                node_set = {item.node_id for item in nodes}
                if any(item not in node_set for item in new_node_ids):
                    raise ValueError("reorder_group contains an unknown Canvas node")
                requested = set(new_node_ids)
                for other in groups:
                    if other.group_id != group_id and requested.intersection(other.node_ids):
                        raise ValueError("Canvas node cannot belong to multiple groups")
            updates: dict[str, Any] = {"node_ids": new_node_ids}
            if "title" in payload:
                updates["title"] = payload["title"]
            if "order_index" in payload:
                updates["order_index"] = payload["order_index"]
            groups[index] = CanvasGroup.model_validate(group.model_dump(mode="json") | updates)
            groups[index] = CanvasGroup.model_validate(groups[index].model_dump(mode="json"))
            old_members = set(group.node_ids) | {item.node_id for item in nodes if item.group_id == group_id}
            order = {node_id: i for i, node_id in enumerate(groups[index].node_ids)}
            nodes = [
                item.model_copy(update={"group_id": groups[index].group_id, "order_index": order[item.node_id]})
                if item.node_id in order else
                item.model_copy(update={"group_id": None, "order_index": 0})
                if item.node_id in old_members else item
                for item in nodes
            ]
        elif action in {"bind_existing_output", "adopt_output"}:
            node_id = _extract_payload(payload, "node_id", "id")
            _assert_id(node_id, "cvn", "node_id")
            index = next((i for i, item in enumerate(nodes) if item.node_id == node_id), None)
            if index is None:
                raise CanvasNotFound("Canvas node not found")
            node = nodes[index]
            # Replacing a parent output would change the immutable source pin
            # of an active branch dispatch.  Keep the active input set stable
            # until the child has completed or failed.
            for edge in edges:
                if not _branch_edge(edge) or edge.source_node_id != node_id:
                    continue
                target = next((item for item in nodes if item.node_id == edge.target_node_id), None)
                if target is not None and target.status in {"queued", "running"}:
                    raise CanvasRevisionConflict("Canvas branch target is active")
            binding_raw = _extract_payload(payload, "binding", "source", "output")
            if binding_raw is None:
                candidate_id = _extract_payload(payload, "candidate_id", "binding_id")
                if candidate_id is not None:
                    _assert_id(candidate_id, "cvb", "candidate_id")
                    binding_raw = next((item for item in node.candidates if item.binding_id == candidate_id), None)
                    if binding_raw is None:
                        raise CanvasNotFound("Canvas candidate output not found")
            if binding_raw is None and payload.get("source_id"):
                binding_raw = {key: payload[key] for key in ("binding_id", "source_type", "source_id", "source_checksum", "run_id", "asset_id", "output_version_id", "label", "adopted_at") if key in payload}
            if binding_raw is None:
                raise ValueError("binding is required")
            binding = binding_raw if isinstance(binding_raw, CanvasSourceBinding) else CanvasSourceBinding.model_validate(binding_raw)
            binding = await self._validate_binding(scope, binding)
            candidates = [item for item in node.candidates if item.binding_id != binding.binding_id and item.source_id != binding.source_id]
            if action == "bind_existing_output":
                status: CanvasNodeStatus = "ready"
            else:
                status = "accepted"
            nodes[index] = node.model_copy(update={"current_output": binding, "candidates": tuple(candidates), "status": status, "stale_inputs": ()})
            # Existing edges pin to the adopted source only for this node's
            # own current output; upstream edge pins remain unchanged.
        elif action in {"generate_node", "regenerate_node"}:
            node_id = _extract_payload(payload, "node_id", "id")
            _assert_id(node_id, "cvn", "node_id")
            index = next((i for i, item in enumerate(nodes) if item.node_id == node_id), None)
            if index is None:
                raise CanvasNotFound("Canvas node not found")
            node = nodes[index]
            image_execution = _is_image_execution_node(node)
            video_branch = (
                node.kind == "video"
                and node.execution is not None
                and node.execution.kind in {"video", "h3"}
                and node.payload.get(_BRANCH_OPERATION_KEY) == "video_i2va"
            )
            # The request model has already enforced dispatch lineage
            # rejection.  Re-run the full authority check only after the
            # target node is known so recursive reference/lineage aliases are
            # restricted to the image execution path.
            _validate_canvas_action_payload(
                action,
                payload,
                image_execution=image_execution,
                video_branch=video_branch,
            )
            reference_dispatch = await self._validate_generation_reference_set(scope, node, nodes, edges)
            branch_dispatch = await self._validate_generation_branch(scope, node, nodes, edges)
            if branch_dispatch and branch_dispatch.get("branch_operation") == "video_i2va":
                # A Canvas I2VA branch owns exactly one typed first-frame
                # source.  Keep its dispatch envelope separate from the image
                # adapter's input_asset_ids/image_semantics contract and let
                # the explicit VideoStore route consume it.
                if reference_dispatch:
                    raise CanvasError("Canvas video branch cannot carry image reference inputs")
                reference_dispatch = branch_dispatch
            elif branch_dispatch:
                branch_asset_ids = tuple(branch_dispatch.get("input_asset_ids", ()))
                reference_asset_ids = tuple(reference_dispatch.get("input_asset_ids", ()))
                # Branch semantics own their source/mask roles.  A generic
                # reference edge that points at one of those same assets is
                # therefore deduplicated instead of being classified twice
                # by the existing image prepare path.
                input_asset_ids = list(branch_asset_ids)
                for asset_id in reference_asset_ids:
                    if asset_id not in input_asset_ids:
                        input_asset_ids.append(asset_id)
                if len(input_asset_ids) > IMAGE_MAX_TOTAL_INPUT_ASSETS:
                    raise CanvasError("Canvas image branch exceeds the total image input limit")
                attachment_roles = dict(branch_dispatch.get("attachment_roles", {}))
                attachment_roles.update(
                    {
                        asset_id: role
                        for asset_id, role in reference_dispatch.get("attachment_roles", {}).items()
                        if asset_id not in branch_asset_ids
                    }
                )
                reference_dispatch = {
                    "input_asset_ids": tuple(input_asset_ids),
                    "attachment_roles": attachment_roles,
                    "image_semantics": branch_dispatch["image_semantics"],
                }
            if self.dispatcher is not None:
                # The Canvas action request owns idempotency.  Existing
                # RunStore/Create-run adapters must receive the exact same
                # key, even if an untrusted payload attempted to provide a
                # different value.  Keep the full semantic request in the
                # immutable action receipt, but pass only the strict
                # server-derived dispatch allowlist to the provider.
                dispatch_payload = _generation_dispatch_payload(
                    payload,
                    reference_dispatch,
                    request.idempotency_key,
                    image_execution=image_execution,
                )
                dispatch_result = await self.dispatcher.dispatch(scope, node, regenerate=action == "regenerate_node", payload=dispatch_payload)
            # Pin the server-issued Run/Prompt-job identity returned by the
            # existing dispatcher.  Reconciliation uses this explicit node
            # lineage to avoid fanning one completion out to every queued node.
            if _branch_node(node):
                linkage = _branch_dispatch_linkage(dispatch_result)
                if linkage is None:
                    raise CanvasError("Canvas branch dispatch receipt is ambiguous")
            else:
                linkage = _dispatch_linkage(dispatch_result)
            # A regenerate without a new dispatch receipt must not keep the
            # previous run/job as an active target.  Historical outputs remain
            # in ``current_output``/candidates, but active dispatch linkage is
            # replaced by this generate action only.
            linkage_keys = {
                "run_id", "job_id", "runid", "jobid", "runId", "jobId",
                "dispatch_receipt", "dispatch_result",
                _BRANCH_TERMINAL_STATUS_KEY, _BRANCH_TERMINAL_RUN_ID_KEY,
                _BRANCH_TERMINAL_RUN_KEY,
            }
            node_payload = {key: value for key, value in node.payload.items() if key not in linkage_keys}
            if linkage:
                node_payload.update(linkage)
            updated_node = node.model_copy(update={"status": "queued", "stale_inputs": (), "payload": node_payload})
            # This is the sole mutation seam that records the last executed
            # reference set.  Connect/disconnect/source removal deliberately
            # leave the prior checksum untouched so those edits make an
            # existing output stale until it is regenerated.
            if node.kind == "image" and node.execution is not None and node.execution.kind == "image":
                updated_node = self._set_reference_set_checksum(updated_node, edges)
            nodes[index] = updated_node
            # Pin the exact upstream outputs used by this execution.  This is
            # what lets a later adoption produce deterministic stale evidence.
            upstream = {item.node_id: item for item in nodes}
            for edge_index, edge in enumerate(edges):
                if edge.target_node_id != node_id:
                    continue
                # Multi-reference and branch edges were revalidated above
                # and are immutable input pins for this Generate action.
                # Never silently re-pin them to a newer adopted output.
                if _reference_edge(edge) or _branch_edge(edge):
                    # Reference and branch pins were validated against the
                    # live source above; neither may be partially re-pinned
                    # to a newer binding during Generate.
                    continue
                source = upstream[edge.source_node_id]
                output = source.current_output
                edges[edge_index] = edge.model_copy(update={
                    "bound_source_id": output.source_id if output else None,
                    "bound_source_checksum": output.source_checksum if output else None,
                })
        elif action == "submit_review":
            node_id = _extract_payload(payload, "node_id", "id")
            _assert_id(node_id, "cvn", "node_id")
            index = next((i for i, item in enumerate(nodes) if item.node_id == node_id), None)
            if index is None:
                raise CanvasNotFound("Canvas node not found")
            decision = str(payload.get("decision") or payload.get("verdict") or "").lower()
            if decision not in {"accepted", "needs_revision", "rejected", "good", "maybe", "reject", "favorite", "winner"}:
                raise ValueError("review decision is invalid")
            status: CanvasNodeStatus = "accepted" if decision in {"accepted", "good", "favorite", "winner"} else ("review" if decision in {"needs_revision", "maybe"} else "blocked")
            node = nodes[index]
            nodes[index] = node.model_copy(update={"status": status, "payload": {**node.payload, "review_decision": decision}})
        elif action == "request_revision":
            node_id = _extract_payload(payload, "node_id", "id")
            _assert_id(node_id, "cvn", "node_id")
            index = next((i for i, item in enumerate(nodes) if item.node_id == node_id), None)
            if index is None:
                raise CanvasNotFound("Canvas node not found")
            instruction = str(payload.get("instruction") or payload.get("reason") or "")
            if not instruction:
                raise ValueError("revision instruction is required")
            node = nodes[index]
            nodes[index] = node.model_copy(update={"instruction": instruction, "status": "draft", "payload": {**node.payload, "revision_requested": True}})
        elif action == "run_skill":
            skill_id = _extract_payload(payload, "skill_id", "id")
            if not isinstance(skill_id, str) or not skill_id.startswith(("skd_", "skv_")):
                raise ValueError("skill_id must be a Skill identifier")
            if not await self._skill_exists(scope, skill_id):
                raise ValueError("unknown or incompatible Skill")
            node_id = payload.get("node_id")
            if node_id is not None:
                _assert_id(node_id, "cvn", "node_id")
                index = next((i for i, item in enumerate(nodes) if item.node_id == node_id), None)
                if index is None:
                    raise CanvasNotFound("Canvas node not found")
                nodes[index] = nodes[index].model_copy(update={"status": "queued", "payload": {**nodes[index].payload, "skill_id": skill_id}})
        elif action == "apply_agent_plan":
            plan_raw = payload.get("plan") or payload
            plan = plan_raw if isinstance(plan_raw, CanvasAgentPlan) else CanvasAgentPlan.model_validate(plan_raw)
            if plan.canvas_id is not None and plan.canvas_id != canvas_id:
                raise CanvasRevisionConflict("agent plan targets another Canvas")
            if current_revision_id is not None and plan.base_canvas_revision_id != current_revision_id:
                raise CanvasRevisionConflict("agent plan base revision is stale")
            if plan.base_canvas_checksum != request.expected_revision_checksum:
                raise CanvasRevisionConflict("agent plan base revision is stale")
            # Reviewed Apply is semantic-only. Nested actions do not own
            # durable action/idempotency receipts and must never dispatch
            # execution; the outer apply_agent_plan is the single durable
            # action lineage.
            for index, item in enumerate(plan.actions):
                if item.action_type not in _CANVAS_AGENT_REVIEWED_ACTIONS:
                    raise CanvasError("Canvas Agent reviewed plans cannot execute runtime actions")
                nested = CanvasActionRequest(action_type=item.action_type, expected_revision_checksum=plan.base_canvas_checksum,
                                             idempotency_key=f"plan{index:04d}x", payload=item.payload)
                nested_graph, nested_summary, nested_dispatch = await self._apply_action(scope, CanvasGraph(nodes=tuple(nodes), edges=tuple(edges), groups=tuple(groups)), nested, actor_type="agent",
                                                                                           canvas_id=canvas_id, current_revision_id=current_revision_id)
                nodes, edges, groups = list(nested_graph.nodes), list(nested_graph.edges), list(nested_graph.groups)
                summary.extend(nested_summary)
                if nested_dispatch is not None:
                    raise CanvasError("Canvas Agent reviewed plan produced an unexpected dispatch")
        else:
            raise ValueError(f"unknown Canvas action: {action}")
        result = CanvasGraph(nodes=tuple(nodes), edges=tuple(edges), groups=tuple(groups))
        return result, summary, dispatch_result

    async def _skill_exists(self, scope: ScopeContext, skill_id: str) -> bool:
        if skill_id in self.skills:
            return True
        store = self.skill_store
        if store is None:
            return False
        for method_name in ("get_skill", "get_definition", "get_version"):
            method = getattr(store, method_name, None)
            if method is None:
                continue
            try:
                try:
                    value = await _maybe_await(method(scope, skill_id))
                except TypeError:
                    value = await _maybe_await(method(skill_id))
            except (KeyError, ValueError, CanvasNotFound):
                continue
            return value is not None
        return False

    async def _validate_binding(self, scope: ScopeContext, binding: CanvasSourceBinding) -> CanvasSourceBinding:
        resolver = self.source_resolver
        if resolver is None and binding.source_type in {"asset", "output_version"}:
            # InMemory/fake compositions may inject only the existing
            # dispatcher.  Resolve through its canonical Run/Asset store so
            # the parent binding is enriched before a branch edge is pinned;
            # otherwise stale recomputation would see an incomplete parent
            # binding and mark a freshly-added child stale immediately.
            run_store = getattr(self, "run_store", None)
            if run_store is None:
                run_store = getattr(getattr(self, "dispatcher", None), "run_store", None)
            if binding.source_type == "asset":
                resolve_asset = getattr(run_store, "resolve_asset_metadata", None)
                if callable(resolve_asset):
                    async def _resolve_asset(current_scope: ScopeContext, current_binding: CanvasSourceBinding) -> Any:
                        return await _maybe_await(resolve_asset(current_scope, current_binding.source_id))
                    resolver = _resolve_asset
            else:
                resolve_output = getattr(run_store, "resolve_output_version_reference", None)
                if not callable(resolve_output):
                    resolve_output = getattr(run_store, "resolve_output_version_source", None)
                if callable(resolve_output):
                    async def _resolve_output(current_scope: ScopeContext, current_binding: CanvasSourceBinding) -> Any:
                        try:
                            return await _maybe_await(
                                resolve_output(
                                    current_scope,
                                    current_binding.source_id,
                                    expected_checksum=current_binding.source_checksum,
                                )
                            )
                        except TypeError:
                            return await _maybe_await(resolve_output(current_scope, current_binding.source_id))
                    resolver = _resolve_output
        if resolver is None:
            return binding
        try:
            try:
                value = await _maybe_await(resolver(scope, binding))
            except TypeError:
                value = await _maybe_await(resolver(scope, binding.source_type, binding.source_id))
        except (KeyError, ValueError, CanvasNotFound) as exc:
            raise CanvasError("source binding is not available in the durable store") from exc
        if value is None:
            raise CanvasError("source binding is not available in the durable store")
        resolved = value if isinstance(value, Mapping) else None

        def resolved_field(field_name: str) -> Any:
            if resolved is not None:
                return resolved.get(field_name)
            return getattr(value, field_name, None)

        canonical_field = {
            "asset": "asset_id",
            "output_version": "output_version_id",
            "run": "run_id",
        }.get(binding.source_type)
        resolved_source_id = resolved_field(canonical_field) if canonical_field is not None else None
        if resolved_source_id is not None and resolved_source_id != binding.source_id:
            raise CanvasError("source binding resolved to another durable object")
        # A caller-supplied lineage value remains authoritative for conflict
        # detection.  If the resolver omits a value we cannot invent one or
        # claim a mismatch; only canonical values returned by that resolver are
        # eligible for enrichment below.
        for field_name in ("asset_id", "output_version_id", "run_id"):
            expected = getattr(binding, field_name)
            if expected is None:
                continue
            actual_field = resolved_field(field_name)
            if actual_field is not None and actual_field != expected:
                raise CanvasError("source binding lineage does not match the durable object")

        lineage_updates: dict[str, Any] = {}
        if binding.source_type == "asset":
            # Asset bindings always carry the source asset identity, even when
            # the caller sent only source_type/source_id.
            lineage_updates["asset_id"] = binding.source_id
            if binding.run_id is None:
                resolved_run_id = resolved_field("run_id")
                if resolved_run_id is not None:
                    lineage_updates["run_id"] = resolved_run_id
        elif binding.source_type == "output_version":
            # The output-version identity is likewise canonical.  Asset/run
            # lineage is copied only when the resolver actually supplied it.
            lineage_updates["output_version_id"] = binding.source_id
            for field_name in ("asset_id", "run_id"):
                if getattr(binding, field_name) is None:
                    resolved_lineage = resolved_field(field_name)
                    if resolved_lineage is not None:
                        lineage_updates[field_name] = resolved_lineage
        elif binding.source_type == "run":
            lineage_updates["run_id"] = binding.source_id

        actual = value if isinstance(value, str) else (getattr(value, "checksum", None) or getattr(value, "source_checksum", None))
        if actual is None and isinstance(value, Mapping):
            actual = value.get("checksum") or value.get("source_checksum")
        if binding.source_checksum is not None and actual is not None and actual != binding.source_checksum:
            raise CanvasRevisionConflict("source binding checksum is stale")
        if binding.source_checksum is None and actual is not None:
            lineage_updates["source_checksum"] = actual
        if not lineage_updates:
            return binding
        try:
            return CanvasSourceBinding.model_validate({
                **binding.model_dump(mode="python"),
                **lineage_updates,
            })
        except (TypeError, ValueError) as exc:
            raise CanvasError("source binding resolver returned invalid lineage") from exc

    async def _resolve_reference_binding(self, scope: ScopeContext, binding: CanvasSourceBinding) -> CanvasSourceBinding:
        """Resolve one adopted image source for a 3E reference edge.

        ``CanvasSourceBinding`` is deliberately provider-neutral.  Reference
        edges, however, may only pin a canonical ready image asset/output and
        must re-read that object in the current scope before the edge is
        written or dispatched.  Existing source resolvers/RunStore APIs remain
        the sole authority; no new table or media service is introduced.
        """

        if binding.source_type not in {"asset", "output_version"}:
            raise CanvasError("Canvas multi-reference source must be an image asset or output version")
        validated = await self._validate_binding(scope, binding)
        resolver = self.source_resolver
        resolved: Any | None = None
        if callable(resolver):
            try:
                try:
                    resolved = await _maybe_await(resolver(scope, validated))
                except TypeError:
                    resolved = await _maybe_await(resolver(scope, validated.source_type, validated.source_id))
            except (KeyError, ValueError, CanvasNotFound, ScopeViolation) as exc:
                raise CanvasError("Canvas multi-reference source is unavailable") from exc
        # Production PostgresCanvasStore may intentionally route media
        # bindings through RunStore while the public source resolver is
        # absent.  The dispatcher carries the same dependency in lightweight
        # fake compositions.
        if resolved is None:
            run_store = getattr(self, "run_store", None)
            if run_store is None:
                run_store = getattr(getattr(self, "dispatcher", None), "run_store", None)
            if validated.source_type == "asset":
                resolve_asset = getattr(run_store, "resolve_asset_metadata", None)
                if callable(resolve_asset):
                    try:
                        resolved = await _maybe_await(resolve_asset(scope, validated.source_id))
                    except (KeyError, ValueError, CanvasNotFound, ScopeViolation) as exc:
                        raise CanvasError("Canvas multi-reference source is unavailable") from exc
            elif validated.source_type == "output_version":
                resolve_output = getattr(run_store, "resolve_output_version_reference", None)
                if not callable(resolve_output):
                    resolve_output = getattr(run_store, "resolve_output_version_source", None)
                if callable(resolve_output):
                    try:
                        try:
                            resolved = await _maybe_await(resolve_output(scope, validated.source_id, expected_checksum=validated.source_checksum))
                        except TypeError:
                            resolved = await _maybe_await(resolve_output(scope, validated.source_id))
                    except (KeyError, ValueError, CanvasNotFound, ScopeViolation) as exc:
                        raise CanvasError("Canvas multi-reference source is unavailable") from exc

        if resolved is None:
            # A caller-supplied fully populated CanvasSourceBinding is not
            # sufficient evidence for a reference attachment.  Multi-reference
            # edges must be checked against the authoritative scoped asset or
            # OutputVersion resolver on every pin/dispatch; otherwise a client
            # could attach an unknown or non-image object by echoing IDs.
            raise CanvasError("Canvas multi-reference source resolver is unavailable")

        def field(name: str, default: Any = None) -> Any:
            if isinstance(resolved, Mapping):
                return resolved.get(name, default)
            return getattr(resolved, name, default)

        for scope_field in ("workspace_id", "project_id"):
            actual_scope = field(scope_field)
            if actual_scope is not None and str(actual_scope) != str(getattr(scope, scope_field)):
                raise ScopeViolation("Canvas multi-reference source is outside current scope")
        media = field("media")
        mime_type = field("mime_type")
        state = field("state")
        state_text = getattr(state, "value", state)
        if state_text is not None and str(state_text).lower() not in {"ready", "succeeded"}:
            raise CanvasError("Canvas multi-reference source is not ready")
        media_text = str(media).strip().lower() if media is not None else ""
        mime_text = str(mime_type).strip().lower() if mime_type is not None else ""
        if not media_text and not mime_text:
            raise CanvasError("Canvas multi-reference source media type is unavailable")
        if media_text and media_text != "image":
            raise CanvasError("Canvas multi-reference source is not an image")
        if mime_text and not mime_text.startswith("image/"):
            raise CanvasError("Canvas multi-reference source is not an image")

        # A resolver that returns a source must expose the canonical
        # identity/checksum and asset ancestry; otherwise accepting it would
        # pin partial lineage and make replay nondeterministic.
        resolved_id = field("asset_id") if validated.source_type == "asset" else field("output_version_id")
        if not isinstance(resolved_id, str) or resolved_id != validated.source_id:
            raise CanvasError("Canvas multi-reference source resolved to another object")
        resolved_checksum = field("checksum")
        if resolved_checksum is None:
            resolved_checksum = field("source_checksum")
        if not isinstance(resolved_checksum, str) or not _SHA256.fullmatch(resolved_checksum):
            raise CanvasError("Canvas multi-reference source checksum is unavailable")
        if validated.source_checksum is None:
            raise CanvasError("Canvas multi-reference source checksum is unavailable")
        if validated.source_checksum != resolved_checksum:
            raise CanvasRevisionConflict("Canvas multi-reference source checksum is stale")
        resolved_asset_id = field("asset_id")
        if not isinstance(resolved_asset_id, str) or not _OPAQUE.fullmatch(resolved_asset_id) or not resolved_asset_id.startswith("ast_"):
            raise CanvasError("Canvas multi-reference asset lineage is unavailable")
        if validated.asset_id is None or validated.asset_id != resolved_asset_id:
            raise CanvasError("Canvas multi-reference asset lineage is unavailable")

        if validated.source_checksum is None or validated.asset_id is None:
            raise CanvasError("Canvas multi-reference source lineage is incomplete")
        return validated

    async def _pin_reference_edge(
        self,
        scope: ScopeContext,
        edge: CanvasEdge,
        nodes: list[CanvasNode],
        edges: list[CanvasEdge],
    ) -> CanvasEdge:
        """Pin exact current adopted lineage onto a new multi-reference edge."""

        source = next((item for item in nodes if item.node_id == edge.source_node_id), None)
        target = next((item for item in nodes if item.node_id == edge.target_node_id), None)
        if source is None or target is None:
            raise CanvasNotFound("Canvas edge endpoint does not exist")
        if source.kind not in {"image", "asset"}:
            raise CanvasError("Canvas multi-reference source node is unsupported")
        if target.kind != "image" or target.execution is None or target.execution.kind != "image":
            raise CanvasError("Canvas multi-reference target node is unsupported")
        if target.status in {"queued", "running"}:
            raise CanvasRevisionConflict("Canvas multi-reference target is active")
        if source.current_output is None:
            raise CanvasError("Canvas multi-reference source has no adopted output")
        if source.status in _REFERENCE_EDGE_SOURCE_STATUSES or source.stale_inputs:
            raise CanvasError("Canvas multi-reference source is not ready")
        if source.status not in {"ready", "accepted"}:
            raise CanvasError("Canvas multi-reference source is not adopted")
        existing = _reference_edges(edges, target.node_id)
        if len(existing) >= _MAX_REFERENCE_EDGES:
            raise CanvasError("Canvas supports at most three multi-reference inputs")
        # The UI presents reference status per source node.  Allowing the same
        # source node to add a second edge after adopting another output would
        # leave an old pinned edge hidden behind that projection and make the
        # provider input set ambiguous.  Replace/remove explicitly instead of
        # accumulating duplicate source-node edges.
        if any(item.source_node_id == source.node_id for item in existing):
            raise CanvasError("Canvas multi-reference source is already attached")
        binding = await self._resolve_reference_binding(scope, source.current_output)
        if any(item.bound_asset_id == binding.asset_id for item in existing):
            raise CanvasError("Canvas multi-reference asset is already attached")
        try:
            return CanvasEdge.model_validate({**edge.model_dump(mode="python"), **_binding_lineage(binding)})
        except (TypeError, ValueError) as exc:
            raise CanvasError("Canvas multi-reference lineage is invalid") from exc

    @staticmethod
    def _set_reference_set_checksum(node: CanvasNode, edges: list[CanvasEdge]) -> CanvasNode:
        """Store the server-owned checksum for the last executed ref set."""

        checksum = _reference_set_checksum(edges, node.node_id)
        payload = dict(node.payload)
        payload[_REFERENCE_SET_CHECKSUM_KEY] = checksum
        return node.model_copy(update={"payload": payload})

    async def _validate_generation_reference_set(
        self,
        scope: ScopeContext,
        node: CanvasNode,
        nodes: list[CanvasNode],
        edges: list[CanvasEdge],
    ) -> dict[str, Any]:
        """Revalidate every pinned reference before an image dispatch."""

        # Keep provider array order byte-for-byte aligned with the canonical
        # checksum material.  Edge insertion order is a Canvas-local detail
        # and must not alter the semantic request.
        selected = sorted(
            _reference_edges(edges, node.node_id),
            key=_reference_lineage_sort_key,
        )
        if not selected:
            return {}
        # A stale target is expected after a reference-set edit or upstream
        # adoption.  Regenerate is the operation that consumes the new set;
        # only an already-active target remains protected from duplication.
        if node.status in {"queued", "running"}:
            raise CanvasRevisionConflict("Canvas multi-reference target is active")
        if node.kind != "image" or node.execution is None or node.execution.kind != "image":
            raise CanvasError("Canvas multi-reference generation requires image execution")
        by_id = {item.node_id: item for item in nodes}
        input_asset_ids: list[str] = []
        for edge in selected:
            source = by_id.get(edge.source_node_id)
            if source is None or source.current_output is None:
                raise CanvasError("Canvas multi-reference source has no adopted output")
            if source.kind not in {"image", "asset"}:
                raise CanvasError("Canvas multi-reference source node is unsupported")
            if source.status in _REFERENCE_EDGE_SOURCE_STATUSES or source.stale_inputs or source.status not in {"ready", "accepted"}:
                raise CanvasRevisionConflict("Canvas multi-reference source is stale")
            binding = await self._resolve_reference_binding(scope, source.current_output)
            if not _edge_matches_binding(edge, binding, strict=True):
                raise CanvasRevisionConflict("Canvas multi-reference edge lineage is stale")
            if binding.asset_id is None:
                raise CanvasError("Canvas multi-reference asset lineage is unavailable")
            if binding.asset_id in input_asset_ids:
                raise CanvasError("Canvas multi-reference asset is duplicated")
            input_asset_ids.append(binding.asset_id)
        return {
            "input_asset_ids": tuple(input_asset_ids),
            "attachment_roles": {asset_id: "reference" for asset_id in input_asset_ids},
        }

    def recompute_stale_graph(self, graph: CanvasGraph | Mapping[str, Any]) -> CanvasGraph:
        typed = graph if isinstance(graph, CanvasGraph) else CanvasGraph.model_validate(graph)
        nodes = {item.node_id: item for item in typed.nodes}
        incoming: dict[str, list[CanvasEdge]] = defaultdict(list)
        for edge in typed.edges:
            incoming[edge.target_node_id].append(edge)
        # Topological order is deterministic because IDs are stable and the
        # graph validator already proved acyclicity.
        indegree = {node_id: 0 for node_id in nodes}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for edge in typed.edges:
            if edge.target_node_id not in outgoing[edge.source_node_id]:
                outgoing[edge.source_node_id].append(edge.target_node_id)
                indegree[edge.target_node_id] += 1
        queue = deque(sorted(node_id for node_id, degree in indegree.items() if degree == 0))
        ordered: list[str] = []
        while queue:
            node_id = queue.popleft()
            ordered.append(node_id)
            for target in sorted(outgoing[node_id]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        for node_id in ordered:
            node = nodes[node_id]
            evidence: list[CanvasStaleInput] = []
            for edge in incoming[node_id]:
                source = nodes[edge.source_node_id]
                current = source.current_output
                if current is None:
                    source_changed = edge.bound_source_id is not None or edge.bound_source_checksum is not None
                elif _reference_edge(edge) or _branch_edge(edge):
                    # Slice 3E reference pins and branch edit-input pins carry
                    # complete lineage.  A source may retain the same output
                    # ID while its canonical asset/run ancestry or checksum
                    # changes; comparing the full pin keeps stale propagation
                    # deterministic in that case.
                    source_changed = not _edge_matches_binding(edge, current, strict=True)
                else:
                    source_changed = not _edge_matches_binding(edge, current)
                # A queued/running upstream has not yet produced the new
                # binding.  Downstream work must remain stale until that
                # candidate is adopted, even when the old source binding is
                # still visible for review.
                transitively_stale = source.status in {"stale", "queued", "running", "failed", "blocked"} or bool(source.stale_inputs)
                if source_changed or transitively_stale:
                    evidence.append(CanvasStaleInput(source_node_id=source.node_id,
                                                      expected_source_id=edge.bound_source_id, expected_checksum=edge.bound_source_checksum,
                                                      current_source_id=current.source_id if current else None,
                                                      current_checksum=current.source_checksum if current else None))
            # ``reference_set_checksum`` is the checksum of the last set that
            # actually reached Generate/Regenerate.  A configured edge edit
            # must therefore stale a target that already has output/candidate
            # evidence, while a fresh draft target remains draft/ready.  Rows
            # written before Slice 3E have no stored value; treat that as the
            # canonical empty set rather than implicitly blessing new edges.
            reference_edges = _reference_edges(typed.edges, node.node_id)
            if node.current_output is not None or node.candidates:
                current_reference_checksum = _reference_set_checksum(typed.edges, node.node_id)
                stored_reference_checksum = node.payload.get(_REFERENCE_SET_CHECKSUM_KEY)
                if not isinstance(stored_reference_checksum, str) or not _SHA256.fullmatch(stored_reference_checksum):
                    stored_reference_checksum = _reference_set_checksum((), node.node_id)
                if stored_reference_checksum != current_reference_checksum:
                    # A reference-set change has no single source edge when an
                    # edge is removed.  Use an affected current source when
                    # available, otherwise preserve prior evidence or use the
                    # target itself as the scoped semantic marker.  The hashes
                    # retain the exact set transition without exposing IDs.
                    marker = (
                        reference_edges[0].source_node_id
                        if reference_edges
                        else node.stale_inputs[0].source_node_id
                        if node.stale_inputs
                        else node.node_id
                    )
                    evidence.append(
                        CanvasStaleInput(
                            source_node_id=marker,
                            expected_checksum=stored_reference_checksum,
                            current_checksum=current_reference_checksum,
                        )
                    )
            if evidence:
                nodes[node_id] = node.model_copy(update={"status": "stale", "stale_inputs": tuple(evidence)})
            elif node.status == "stale":
                nodes[node_id] = node.model_copy(update={"status": "ready" if node.current_output else "draft", "stale_inputs": ()})
            else:
                nodes[node_id] = node.model_copy(update={"stale_inputs": ()})
        return CanvasGraph(nodes=tuple(nodes[item.node_id] for item in typed.nodes), edges=typed.edges, groups=typed.groups)

    async def recompute_stale(self, scope: ScopeContext, canvas_id: str) -> CanvasRevision:
        self._require_write(scope)
        key, _document = self._require_public_canvas(scope, canvas_id)
        async with self._lock:
            current = self.revisions[key][-1]
            graph = self.recompute_stale_graph(current.graph)
            graph = _normalize_new_canvas_graph(graph)
            if graph == current.graph:
                return _copy(current)
            document = self.canvases[key]
            created_at = _now()
            revision = CanvasRevision(revision_id=opaque_id("cvr"), canvas_id=canvas_id, principal_id=document.principal_id,
                                      workspace_id=document.workspace_id, project_id=document.project_id, revision=current.revision + 1,
                                      parent_revision_id=current.revision_id, graph=graph, change_summary=("recompute_stale",),
                                      checksum=canonical_canvas_checksum(canvas_id, current.revision_id, graph), created_by="system", created_at=created_at)
            self.revisions[key].append(revision)
            self.canvases[key] = document.model_copy(update={"current_revision_id": revision.revision_id,
                                                              "current_revision_checksum": revision.checksum, "updated_at": created_at})
            self._append_event(scope, canvas_id, "canvas.stale.recomputed", {"revision_id": revision.revision_id})
            return _copy(revision)


class InMemoryCanvasStore(CanvasStore):
    """Explicit alias matching other Generation Studio stores."""


class PostgresCanvasStore(CanvasStore):
    """Canvas store with transaction-bound semantic mutation persistence.

    ``mutate``/``execute_action`` lock the scoped Canvas header, resolve a
    durable idempotency winner before evaluating the revision CAS, and insert
    the immutable revision/action/event plus current pointer in one commit.
    The in-memory maps remain a read projection only; they are updated after a
    successful commit.  ``session_factory=None`` is the explicit fake mode.
    """

    is_fake = False

    def __init__(self, session_factory: Any, *, dispatcher: CanvasExecutionDispatcher | None = None, skills: Mapping[str, Any] | None = None,
                 skill_store: Any | None = None, source_resolver: Callable[..., Any] | None = None,
                 run_store: Any | None = None,
                 storyboard_source_resolver: Callable[..., Any] | None = None):
        super().__init__(
            dispatcher=dispatcher,
            skills=skills,
            skill_store=skill_store,
            source_resolver=source_resolver,
            run_store=run_store,
            storyboard_source_resolver=storyboard_source_resolver,
        )
        self.session_factory = session_factory
        # ``run_store`` is a read dependency only.  Canvas never creates or
        # mutates Runs; it re-reads the canonical Run/OutputVersion before
        # projecting a completed result as a candidate.
        self.run_store = run_store
        self._hydrated_scopes: set[tuple[str, str, str]] = set()

    @staticmethod
    def _orm_classes() -> tuple[Any, Any, Any, Any, Any]:
        """Return the Canvas ORM classes, accepting the compatibility aliases."""

        from . import models

        names = (
            ("CanvasRecord", "Canvas"),
            ("CanvasRevisionRecord", "CanvasRevision"),
            ("CanvasLayoutRecord", "CanvasLayout"),
            ("CanvasActionRecord", "CanvasAction"),
            ("CanvasEventRecord", "CanvasEvent"),
        )
        result: list[Any] = []
        for aliases in names:
            result.append(next((getattr(models, name, None) for name in aliases if getattr(models, name, None) is not None), None))
        return tuple(result)  # type: ignore[return-value]

    @staticmethod
    async def _rows(session: Any, statement: Any) -> list[Any]:
        """Read SQLAlchemy and tiny contract-fake result objects uniformly."""

        result = await session.execute(statement)
        scalars = getattr(result, "scalars", None)
        if callable(scalars):
            values = scalars()
            all_rows = getattr(values, "all", None)
            if callable(all_rows):
                return list(all_rows())
            first = getattr(values, "first", None)
            if callable(first):
                row = first()
                return [] if row is None else [row]
        all_rows = getattr(result, "all", None)
        if callable(all_rows):
            return list(all_rows())
        return []

    @classmethod
    async def _one(cls, session: Any, statement: Any, predicate: Callable[[Any], bool]) -> Any | None:
        rows = await cls._rows(session, statement)
        return next((row for row in rows if predicate(row)), None)

    @staticmethod
    async def _rollback(session: Any) -> None:
        rollback = getattr(session, "rollback", None)
        if rollback is not None:
            await _maybe_await(rollback())

    @staticmethod
    def _scope_row_visible(scope: ScopeContext, row: Any) -> bool:
        if getattr(row, "workspace_id", None) != scope.workspace_id or getattr(row, "project_id", None) != scope.project_id:
            return False
        return scope.role.value in {"owner", "admin", "worker"} or getattr(row, "principal_id", None) == scope.principal_id

    async def _lock_header(self, session: Any, scope: ScopeContext, canvas_id: str, canvas_cls: Any) -> Any:
        from sqlalchemy import select

        statement = select(canvas_cls).where(
            canvas_cls.id == canvas_id,
            canvas_cls.workspace_id == scope.workspace_id,
            canvas_cls.project_id == scope.project_id,
        ).with_for_update()
        rows = await self._rows(session, statement)
        header = next((row for row in rows if getattr(row, "id", None) == canvas_id and self._scope_row_visible(scope, row)), None)
        if header is None:
            raise CanvasNotFound("Canvas not found")
        return header

    async def _read_header(self, session: Any, scope: ScopeContext, canvas_id: str, canvas_cls: Any) -> Any:
        """Read one Canvas header without taking a row lock.

        Layout GET is a read-only projection refresh.  It must observe a
        concurrently committed layout row without serialising on the mutable
        Canvas header; the same scope/visibility predicate as ``_lock_header``
        is retained to avoid turning this fresh read into an existence oracle.
        """

        from sqlalchemy import select

        statement = select(canvas_cls).where(
            canvas_cls.id == canvas_id,
            canvas_cls.workspace_id == scope.workspace_id,
            canvas_cls.project_id == scope.project_id,
        )
        rows = await self._rows(session, statement)
        header = next((row for row in rows if getattr(row, "id", None) == canvas_id and self._scope_row_visible(scope, row)), None)
        if header is None:
            raise CanvasNotFound("Canvas not found")
        return header

    async def _semantic_snapshot_from_header(
        self,
        session: Any,
        scope: ScopeContext,
        header: Any,
        revision_cls: Any,
    ) -> tuple[CanvasDocument, CanvasRevision]:
        """Materialise one coherent header/current-revision pair."""

        document = self._document_from_row(header)
        current_revision_id = document.current_revision_id
        if not current_revision_id:
            raise CanvasRevisionIntegrityError("Canvas current revision is missing")
        current_row = await self._read_revision(session, scope, revision_cls, current_revision_id)
        if current_row is None:
            raise CanvasRevisionIntegrityError("Canvas current revision is missing")
        # Sequence and Scenario own a distinct graph-only checksum contract.
        # Classify their reserved envelopes before applying the public Canvas
        # revision contract, while still rejecting corrupt pointers or content.
        graph_json = self._row_graph_payload(current_row)
        if isinstance(graph_json, Mapping) and internal_canvas_marker(graph_json) is not None:
            # Internal writers retain the header owner but record the current
            # actor on each revision; that principal can legitimately differ.
            if any(getattr(current_row, name, None) != expected for name, expected in (
                ("canvas_id", document.canvas_id),
                ("workspace_id", document.workspace_id), ("project_id", document.project_id),
            )):
                raise CanvasRevisionIntegrityError("Canvas current revision belongs to another Canvas")
            try:
                CanvasGraph.model_validate(graph_json)
                checksum = hashlib.sha256(_canonical(graph_json)).hexdigest()
            except (TypeError, ValueError) as exc:
                raise CanvasRevisionIntegrityError("persisted internal Canvas graph is invalid") from exc
            if getattr(current_row, "checksum", None) != checksum or document.current_revision_checksum not in {None, checksum}:
                raise CanvasRevisionIntegrityError("internal Canvas revision checksum is not canonical")
            raise _InternalCanvasNotFound("Canvas not found")
        current = self._revision_from_row(current_row)
        if (
            current.canvas_id != document.canvas_id
            or current.principal_id != document.principal_id
            or current.workspace_id != document.workspace_id
            or current.project_id != document.project_id
        ):
            raise CanvasRevisionIntegrityError("Canvas current revision belongs to another Canvas")
        stored_checksum = document.current_revision_checksum
        if stored_checksum not in {None, current.checksum}:
            raise CanvasRevisionIntegrityError("Canvas current checksum is inconsistent")
        if stored_checksum != current.checksum:
            document = document.model_copy(update={"current_revision_checksum": current.checksum})
        return document, current

    async def _read_current_semantic_snapshot(
        self,
        session: Any,
        scope: ScopeContext,
        canvas_id: str,
        canvas_cls: Any | None = None,
        revision_cls: Any | None = None,
        *,
        lock_header: bool = False,
    ) -> tuple[Any, CanvasDocument, CanvasRevision]:
        """Fresh scoped public Canvas read using one captured durable pointer.

        ``get_hydration`` requests ``lock_header=True`` so PostgreSQL's
        READ COMMITTED transaction serializes its header/current-revision and
        layout reads with semantic/layout writers, yielding one coherent
        snapshot.  Ordinary detail/history reads retain the non-locking path.
        """

        if canvas_cls is None or revision_cls is None:
            resolved_canvas, resolved_revision, _layout, _action, _event = self._orm_classes()
            canvas_cls = canvas_cls or resolved_canvas
            revision_cls = revision_cls or resolved_revision
        if canvas_cls is None or revision_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        header = (
            await self._lock_header(session, scope, canvas_id, canvas_cls)
            if lock_header
            else await self._read_header(session, scope, canvas_id, canvas_cls)
        )
        document, current = await self._semantic_snapshot_from_header(session, scope, header, revision_cls)
        if internal_canvas_marker(current.graph) is not None:
            raise CanvasNotFound("Canvas not found")
        return header, document, current

    async def _lock_action(self, session: Any, scope: ScopeContext, action_cls: Any, idempotency_key: str) -> Any | None:
        from sqlalchemy import select

        statement = select(action_cls).where(
            action_cls.principal_id == scope.principal_id,
            action_cls.workspace_id == scope.workspace_id,
            action_cls.project_id == scope.project_id,
            action_cls.idempotency_key == idempotency_key,
        ).with_for_update()
        rows = await self._rows(session, statement)
        return next((row for row in rows if getattr(row, "principal_id", None) == scope.principal_id
                     and getattr(row, "workspace_id", None) == scope.workspace_id
                     and getattr(row, "project_id", None) == scope.project_id
                     and getattr(row, "idempotency_key", None) == idempotency_key), None)

    @staticmethod
    def _create_lock_key(scope: ScopeContext, idempotency_key: str) -> int:
        """Return a stable signed bigint for a PostgreSQL transaction lock.

        The lock is deliberately derived from the full scope and create key,
        rather than from the key alone.  This keeps equal keys in separate
        workspace/project/principal scopes independent while serialising
        retries across API processes that share the database.
        """

        material = f"{scope.principal_id}\x00{scope.workspace_id}\x00{scope.project_id}\x00{idempotency_key}"
        return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big", signed=True)

    async def _lock_create_idempotency(self, session: Any, scope: ScopeContext, idempotency_key: str) -> None:
        """Acquire a transaction-scoped PostgreSQL advisory lock for create.

        ``canvas_actions`` has a scoped unique idempotency constraint, but a
        missing row cannot be locked with ``FOR UPDATE``.  The advisory lock
        closes that insert race while retaining the existing receipt schema.
        """

        lock_key = self._create_lock_key(scope, idempotency_key)
        # A SQLAlchemy function expression keeps ``column_descriptions``
        # available for the tiny result fakes used by the contract tests,
        # while compiling to ``SELECT pg_advisory_xact_lock(:param)`` on
        # PostgreSQL.
        from sqlalchemy import func, select

        await session.execute(select(func.pg_advisory_xact_lock(lock_key)))

    async def _read_revision(self, session: Any, scope: ScopeContext, revision_cls: Any, revision_id: str) -> Any | None:
        from sqlalchemy import select

        statement = select(revision_cls).where(
            revision_cls.id == revision_id,
            revision_cls.workspace_id == scope.workspace_id,
            revision_cls.project_id == scope.project_id,
        )
        rows = await self._rows(session, statement)
        return next((row for row in rows if getattr(row, "id", None) == revision_id
                     and getattr(row, "workspace_id", None) == scope.workspace_id
                     and getattr(row, "project_id", None) == scope.project_id), None)

    async def _read_event_for_action(self, session: Any, scope: ScopeContext, event_cls: Any, action_id: str) -> Any | None:
        from sqlalchemy import select

        statement = select(event_cls).where(
            event_cls.action_id == action_id,
            event_cls.workspace_id == scope.workspace_id,
            event_cls.project_id == scope.project_id,
        )
        rows = await self._rows(session, statement)
        return next((row for row in rows if getattr(row, "action_id", None) == action_id
                     and getattr(row, "workspace_id", None) == scope.workspace_id
                     and getattr(row, "project_id", None) == scope.project_id), None)

    async def _next_event_sequence(self, session: Any, scope: ScopeContext, event_cls: Any, canvas_id: str) -> int:
        from sqlalchemy import select

        statement = select(event_cls).where(
            event_cls.canvas_id == canvas_id,
            event_cls.workspace_id == scope.workspace_id,
            event_cls.project_id == scope.project_id,
        )
        rows = await self._rows(session, statement)
        sequences = [int(getattr(row, "sequence", 0) or 0) for row in rows]
        return max(sequences, default=0) + 1

    async def _read_canvas_revisions(self, session: Any, scope: ScopeContext, revision_cls: Any, canvas_id: str) -> list[Any]:
        from sqlalchemy import select

        statement = select(revision_cls).where(
            revision_cls.canvas_id == canvas_id,
            revision_cls.workspace_id == scope.workspace_id,
            revision_cls.project_id == scope.project_id,
        ).order_by(revision_cls.revision)
        rows = await self._rows(session, statement)
        return [row for row in rows if getattr(row, "canvas_id", None) == canvas_id
                and getattr(row, "workspace_id", None) == scope.workspace_id
                and getattr(row, "project_id", None) == scope.project_id]

    async def _read_canvas_actions(self, session: Any, scope: ScopeContext, action_cls: Any, canvas_id: str) -> list[Any]:
        from sqlalchemy import select

        statement = select(action_cls).where(
            action_cls.canvas_id == canvas_id,
            action_cls.principal_id == scope.principal_id,
            action_cls.workspace_id == scope.workspace_id,
            action_cls.project_id == scope.project_id,
        ).order_by(action_cls.created_at)
        rows = await self._rows(session, statement)
        return [row for row in rows if getattr(row, "canvas_id", None) == canvas_id
                and getattr(row, "principal_id", None) == scope.principal_id
                and getattr(row, "workspace_id", None) == scope.workspace_id
                and getattr(row, "project_id", None) == scope.project_id]

    async def _read_canvas_actions_for_reconcile(self, session: Any, scope: ScopeContext, action_cls: Any, canvas_id: str) -> list[Any]:
        """Read dispatch receipts across principals in one shared Canvas scope."""

        from sqlalchemy import select

        statement = select(action_cls).where(
            action_cls.canvas_id == canvas_id,
            action_cls.workspace_id == scope.workspace_id,
            action_cls.project_id == scope.project_id,
        ).order_by(action_cls.created_at)
        rows = await self._rows(session, statement)
        return [row for row in rows if getattr(row, "canvas_id", None) == canvas_id
                and getattr(row, "workspace_id", None) == scope.workspace_id
                and getattr(row, "project_id", None) == scope.project_id]

    async def _list_canvas_ids_for_reconcile(self, scope: ScopeContext, canvas_cls: Any) -> list[str]:
        """Query durable Canvas headers for each maintenance pass.

        Worker stores can remain hydrated for the lifetime of a process while
        API processes create new Canvases.  Enumerating ``self.canvases`` (or
        ``super().list_canvases``) would miss those rows, so reconciliation
        always starts from a fresh scoped PostgreSQL header query.
        """

        from sqlalchemy import select

        async with self.session_factory() as session:
            statement = select(canvas_cls).where(
                canvas_cls.workspace_id == scope.workspace_id,
                canvas_cls.project_id == scope.project_id,
                canvas_cls.status != "archived",
            )
            if scope.role.value not in {"owner", "admin", "worker"}:
                statement = statement.where(canvas_cls.principal_id == scope.principal_id)
            rows = await self._rows(session, statement)
        return [
            str(getattr(row, "id"))
            for row in rows
            if isinstance(getattr(row, "id", None), str)
            and getattr(row, "workspace_id", None) == scope.workspace_id
            and getattr(row, "project_id", None) == scope.project_id
            and getattr(row, "status", "active") != "archived"
            and (scope.role.value in {"owner", "admin", "worker"} or getattr(row, "principal_id", None) == scope.principal_id)
        ]

    async def _list_canvas_ids_for_linkage(
        self, scope: ScopeContext, canvas_cls: Any, revision_cls: Any, action_cls: Any,
        *, run_id: str | None, job_id: str | None,
    ) -> list[str]:
        """Find a conservative durable superset; authority is checked under lock.

        Search every scalar in the current graph and all durable action
        receipts, including old envelopes.  False positives are harmless and
        are resolved against the latest graph and latest per-node receipt.
        """
        from sqlalchemy import cast, exists, func, or_, select
        from sqlalchemy.dialects.postgresql import JSONPATH

        identities = [value for value in (run_id, job_id) if value is not None]
        path = cast("$.** ? (@ == $identity)", JSONPATH)

        def contains_identity(column: Any) -> Any:
            return or_(*(func.jsonb_path_exists(column, path, func.jsonb_build_object("identity", value)) for value in identities))

        revision_match = exists(select(1).where(
            revision_cls.id == canvas_cls.current_revision_id,
            revision_cls.canvas_id == canvas_cls.id,
            revision_cls.workspace_id == scope.workspace_id,
            revision_cls.project_id == scope.project_id,
            contains_identity(revision_cls.graph_json),
        ))
        matches = [revision_match]
        if action_cls is not None:
            matches.append(exists(select(1).where(
                action_cls.canvas_id == canvas_cls.id,
                action_cls.workspace_id == scope.workspace_id,
                action_cls.project_id == scope.project_id,
                or_(contains_identity(action_cls.request_json), contains_identity(action_cls.result_json)),
            )))
        statement = select(canvas_cls).where(
            canvas_cls.workspace_id == scope.workspace_id,
            canvas_cls.project_id == scope.project_id,
            canvas_cls.status != "archived",
            or_(*matches),
        )
        if scope.role.value not in {"owner", "admin", "worker"}:
            statement = statement.where(canvas_cls.principal_id == scope.principal_id)
        async with self.session_factory() as session:
            rows = await self._rows(session, statement)
        return [str(row.id) for row in rows if isinstance(getattr(row, "id", None), str)
                and row.workspace_id == scope.workspace_id and row.project_id == scope.project_id
                and row.status != "archived"
                and (scope.role.value in {"owner", "admin", "worker"} or row.principal_id == scope.principal_id)]

    async def _read_canvas_events(self, session: Any, scope: ScopeContext, event_cls: Any, canvas_id: str) -> list[Any]:
        from sqlalchemy import select

        statement = select(event_cls).where(
            event_cls.canvas_id == canvas_id,
            event_cls.workspace_id == scope.workspace_id,
            event_cls.project_id == scope.project_id,
        ).order_by(event_cls.sequence)
        rows = await self._rows(session, statement)
        return [row for row in rows if getattr(row, "canvas_id", None) == canvas_id
                and getattr(row, "workspace_id", None) == scope.workspace_id
                and getattr(row, "project_id", None) == scope.project_id]

    async def _read_canvas_layout(self, session: Any, scope: ScopeContext, layout_cls: Any, canvas_id: str) -> Any | None:
        if layout_cls is None:
            return None
        from sqlalchemy import select

        statement = select(layout_cls).where(
            layout_cls.canvas_id == canvas_id,
            layout_cls.workspace_id == scope.workspace_id,
            layout_cls.project_id == scope.project_id,
        )
        rows = await self._rows(session, statement)
        return next((row for row in rows if getattr(row, "canvas_id", None) == canvas_id
                     and getattr(row, "workspace_id", None) == scope.workspace_id
                     and getattr(row, "project_id", None) == scope.project_id), None)

    async def _lock_canvas_layout(self, session: Any, scope: ScopeContext, layout_cls: Any, canvas_id: str) -> Any | None:
        """Read the mutable layout row while holding its row lock.

        Layout updates have an independent CAS token from semantic Canvas
        revisions.  Keeping this lock in the durable transaction means two
        API processes cannot both observe the same ``layout_revision`` and
        claim the next number.  A missing row is safe to materialise because
        the Canvas header is locked by the caller before this method runs.
        """

        if layout_cls is None:
            return None
        from sqlalchemy import select

        statement = select(layout_cls).where(
            layout_cls.canvas_id == canvas_id,
            layout_cls.workspace_id == scope.workspace_id,
            layout_cls.project_id == scope.project_id,
        ).with_for_update()
        rows = await self._rows(session, statement)
        return next((row for row in rows if getattr(row, "canvas_id", None) == canvas_id
                     and getattr(row, "workspace_id", None) == scope.workspace_id
                     and getattr(row, "project_id", None) == scope.project_id), None)

    def _projection_key(self, header: Any, canvas_id: str) -> tuple[str, str, str, str]:
        return (str(header.principal_id), str(header.workspace_id), str(header.project_id), canvas_id)

    def _merge_layout_projection(
        self,
        key: tuple[str, str, str, str],
        layout: CanvasLayout,
    ) -> CanvasLayout:
        """Merge a fresh durable layout into the process-local projection.

        Layout revisions are monotonic per Canvas.  A higher revision replaces
        a stale cache; a lower revision never rolls it back.  Equal revisions
        must carry identical user-controlled nodes/viewport data—otherwise the
        durable store is internally inconsistent and the read fails closed.
        """

        cached = self.layouts.get(key)
        if cached is None or layout.revision > cached.revision:
            self.layouts[key] = layout
            return layout
        if layout.revision < cached.revision:
            return cached
        if layout.nodes != cached.nodes or layout.groups != cached.groups or layout.viewport != cached.viewport:
            raise CanvasRevisionIntegrityError("Canvas layout projection conflicts at the same revision")
        # Equal revision with identical user-controlled body is a successful
        # fresh DB read.  Keep the latest server metadata while preserving the
        # cached object when it is byte-for-byte equivalent.
        self.layouts[key] = layout
        return layout

    def _record_projection(self, key: tuple[str, str, str, str], document: CanvasDocument, revision: CanvasRevision,
                           action: CanvasAction, event: CanvasEvent) -> None:
        self.canvases[key] = document
        revisions = self.revisions[key]
        if not any(item.revision_id == revision.revision_id for item in revisions):
            revisions.append(revision)
            revisions.sort(key=lambda item: item.revision)
        action_key = (*key[:3], key[3], action.idempotency_key)
        self.actions[action_key] = action
        self.action_digests[action_key] = action.request_digest
        events = self.events_by_canvas[key]
        if not any(item.event_id == event.event_id for item in events):
            events.append(event)
            events.sort(key=lambda item: item.sequence)

    def _record_create_replay_projection(self, scope: ScopeContext, key: tuple[str, str, str, str], document: CanvasDocument,
                                         revisions: list[CanvasRevision], actions: list[CanvasAction], events: list[CanvasEvent],
                                         layout: CanvasLayout | None, idempotency_key: str, digest: str) -> None:
        """Replace one process-local Canvas projection with durable rows.

        A retry may arrive on a process whose local create attempt rolled back
        (or which never observed the winning process).  Replaying every
        immutable row for the winner keeps history/actions/events coherent,
        rather than merely returning the winner's header and leaving stale
        process-local maps behind.
        """

        self.canvases[key] = document
        self.revisions[key] = sorted(revisions, key=lambda item: item.revision)
        for action in actions:
            action_key = (action.principal_id, action.workspace_id, action.project_id, action.canvas_id, action.idempotency_key)
            self.actions[action_key] = action
            self.action_digests[action_key] = action.request_digest
        self.events_by_canvas[key] = sorted(events, key=lambda item: item.sequence)
        if layout is not None:
            self.layouts[key] = layout
        self._create_idempotency[(scope.principal_id, scope.workspace_id, scope.project_id, idempotency_key)] = (document.canvas_id, digest)

    def _record_duplicate_projection(self, scope: ScopeContext, key: tuple[str, str, str, str], document: CanvasDocument,
                                     revisions: list[CanvasRevision], actions: list[CanvasAction], events: list[CanvasEvent],
                                     layout: CanvasLayout | None, idempotency_key: str, digest: str) -> None:
        """Refresh the local projection for a committed duplicate winner."""

        self.canvases[key] = document
        self.revisions[key] = sorted(revisions, key=lambda item: item.revision)
        for action in actions:
            action_key = (action.principal_id, action.workspace_id, action.project_id, action.canvas_id, action.idempotency_key)
            self.actions[action_key] = action
            self.action_digests[action_key] = action.request_digest
        self.events_by_canvas[key] = sorted(events, key=lambda item: item.sequence)
        if layout is not None:
            self.layouts[key] = layout
        self._duplicate_idempotency[(scope.principal_id, scope.workspace_id, scope.project_id, idempotency_key)] = (document.canvas_id, digest)

    async def _load_create_winner(self, session: Any, scope: ScopeContext, winner_row: Any, canvas_cls: Any,
                                  revision_cls: Any, layout_cls: Any, action_cls: Any, event_cls: Any,
                                  *, digest: str, idempotency_key: str) -> tuple[CanvasDocument, list[CanvasRevision], list[CanvasAction], list[CanvasEvent], CanvasLayout | None]:
        """Read and validate a durable create receipt while its lock is held."""

        result_json = getattr(winner_row, "result_json", None) or {}
        if isinstance(result_json, str):
            try:
                result_json = json.loads(result_json)
            except (TypeError, ValueError):
                result_json = {}
        request_json = getattr(winner_row, "request_json", None) or {}
        if isinstance(request_json, str):
            try:
                request_json = json.loads(request_json)
            except (TypeError, ValueError):
                request_json = {}
        if not (isinstance(result_json, Mapping) and result_json.get("created") is True) and not (
            isinstance(request_json, Mapping) and request_json.get("create") is True
        ):
            raise IdempotencyConflict("Canvas idempotency key was already used for another action")
        if getattr(winner_row, "request_digest", None) != digest:
            raise IdempotencyConflict("Canvas create idempotency key was reused with different content")

        canvas_id = getattr(winner_row, "canvas_id", None)
        if not isinstance(canvas_id, str):
            raise CanvasError("Canvas idempotency winner has no Canvas")
        header = await self._lock_header(session, scope, canvas_id, canvas_cls)
        revision_rows = await self._read_canvas_revisions(session, scope, revision_cls, canvas_id)
        revisions = [self._revision_from_row(row) for row in revision_rows]
        revision_rows_by_id = {str(getattr(row, "id", "")): row for row in revision_rows}
        result_revision_id = getattr(winner_row, "result_revision_id", None) or getattr(winner_row, "base_revision_id", None)
        if result_revision_id is not None and not any(item.revision_id == result_revision_id for item in revisions):
            result_row = await self._read_revision(session, scope, revision_cls, result_revision_id)
            if result_row is not None:
                revision_rows_by_id[str(getattr(result_row, "id", ""))] = result_row
                revisions.append(self._revision_from_row(result_row))
        if not revisions:
            raise CanvasError("Canvas idempotency winner has no durable result revision")
        revisions.sort(key=lambda item: item.revision)

        action_rows = await self._read_canvas_actions(session, scope, action_cls, canvas_id)
        actions = [self._action_from_row(row) for row in action_rows]
        winner_action = self._action_from_row(winner_row)
        if not any(item.action_id == winner_action.action_id for item in actions):
            actions.append(winner_action)

        event_rows = await self._read_canvas_events(session, scope, event_cls, canvas_id)
        events = [self._event_from_row(row) for row in event_rows]
        winner_event_row = await self._read_event_for_action(session, scope, event_cls, winner_action.action_id)
        winner_event_id = getattr(winner_event_row, "id", None) if winner_event_row is not None else None
        if winner_event_row is not None and winner_event_id is not None and not any(item.event_id == winner_event_id for item in events):
            events.append(self._event_from_row(winner_event_row))
        winner_revision = next((item for item in revisions if item.revision_id == result_revision_id), None)
        if winner_revision is None:
            raise CanvasError("Canvas idempotency winner has no durable result revision")
        winner_event = next((item for item in events if item.action_id == winner_action.action_id), None)
        if winner_event is None:
            raise CanvasRevisionIntegrityError("Canvas action receipt event is missing")

        document = self._document_from_row(header)
        if document.current_revision_id is None:
            raise CanvasRevisionIntegrityError("Canvas current revision is missing")
        current = next((item for item in revisions if item.revision_id == document.current_revision_id), None)
        current_row = revision_rows_by_id.get(document.current_revision_id)
        if current is None or current_row is None:
            raise CanvasRevisionIntegrityError("Canvas current revision is missing")
        stored_checksum = document.current_revision_checksum
        if stored_checksum not in {None, current.checksum}:
            raise CanvasRevisionIntegrityError("Canvas current checksum is inconsistent")
        if stored_checksum != current.checksum:
            document = document.model_copy(update={"current_revision_checksum": current.checksum})
        layout_row = await self._read_canvas_layout(session, scope, layout_cls, canvas_id)
        layout = self._layout_from_row(layout_row) if layout_row is not None else None
        return document, revisions, actions, events, layout

    def _snapshot_projection(self) -> tuple[Any, ...]:
        """Capture process-local maps so non-semantic writes can roll back."""

        return (
            self.canvases.copy(),
            {key: list(value) for key, value in self.revisions.items()},
            self.layouts.copy(),
            self.actions.copy(),
            self.action_digests.copy(),
            self._create_idempotency.copy(),
            self._duplicate_idempotency.copy(),
            {key: list(value) for key, value in self.events_by_canvas.items()},
        )

    def _restore_projection(self, snapshot: tuple[Any, ...]) -> None:
        (
            self.canvases,
            revisions,
            self.layouts,
            self.actions,
            self.action_digests,
            self._create_idempotency,
            self._duplicate_idempotency,
            events,
        ) = snapshot
        self.revisions = defaultdict(list, revisions)
        self.events_by_canvas = defaultdict(list, events)

    @staticmethod
    async def _flush(session: Any) -> None:
        flush = getattr(session, "flush", None)
        if callable(flush):
            await _maybe_await(flush())

    async def _stage_system_revision_tx(
        self,
        session: Any,
        scope: ScopeContext,
        header: Any,
        current: CanvasRevision,
        graph: CanvasGraph,
        *,
        event_type: str,
        change_summary: tuple[str, ...],
        event_payload: Mapping[str, Any] | None = None,
        node_id: str | None = None,
        revision_cls: Any | None = None,
        event_cls: Any | None = None,
    ) -> tuple[CanvasRevision, CanvasEvent]:
        """Stage one system revision and event in an existing transaction.

        Reconciliation and stale propagation are system observations, not
        user actions.  They therefore append only an immutable revision and a
        corresponding event while advancing the Canvas header pointer; no
        synthetic ``CanvasAction`` receipt is created.  The caller owns the
        transaction commit and must refresh the in-memory projection only
        after that commit succeeds.
        """

        if revision_cls is None or event_cls is None:
            _canvas_cls, revision_cls, _layout_cls, _action_cls, event_cls = self._orm_classes()
        if revision_cls is None or event_cls is None:
            raise CanvasError("Canvas revision/event ORM tables are not configured")
        canvas_id = str(getattr(header, "id", current.canvas_id))
        created_at = _now()
        graph = graph if isinstance(graph, CanvasGraph) else CanvasGraph.model_validate(graph)
        graph = _normalize_new_canvas_graph(graph)
        revision = CanvasRevision(
            revision_id=opaque_id("cvr"),
            canvas_id=canvas_id,
            principal_id=str(getattr(header, "principal_id", current.principal_id)),
            workspace_id=str(getattr(header, "workspace_id", current.workspace_id)),
            project_id=str(getattr(header, "project_id", current.project_id)),
            revision=current.revision + 1,
            parent_revision_id=current.revision_id,
            graph=graph,
            change_summary=tuple(change_summary),
            checksum=canonical_canvas_checksum(canvas_id, current.revision_id, graph),
            created_by="system",
            created_at=created_at,
        )
        event_scope = ScopeContext(
            # Sequence allocation is scope-wide; the persisted event itself
            # belongs to the Canvas owner so owner/API hydration can see a
            # worker-originated system event under the normal principal
            # projection.  The acting worker remains in the safe payload.
            principal_id=revision.principal_id,
            session_id=scope.session_id,
            workspace_id=revision.workspace_id,
            project_id=revision.project_id,
            role=scope.role,
        )
        sequence = await self._next_event_sequence(session, event_scope, event_cls, canvas_id)
        payload = {"revision_id": revision.revision_id, "actor_principal_id": scope.principal_id, **dict(event_payload or {})}
        event = CanvasEvent(
            canvas_id=canvas_id,
            action_id=None,
            node_id=node_id,
            principal_id=revision.principal_id,
            workspace_id=revision.workspace_id,
            project_id=revision.project_id,
            sequence=sequence,
            event_type=event_type,
            payload=payload,
            created_at=created_at,
        )
        session.add(
            revision_cls(
                id=revision.revision_id,
                canvas_id=revision.canvas_id,
                principal_id=revision.principal_id,
                workspace_id=revision.workspace_id,
                project_id=revision.project_id,
                revision=revision.revision,
                parent_revision_id=revision.parent_revision_id,
                graph_json=revision.graph.model_dump(mode="json"),
                change_summary_json=list(revision.change_summary),
                checksum=revision.checksum,
                created_by=revision.created_by,
                immutable=True,
                created_at=revision.created_at,
            )
        )
        # The current-revision FK is immediate in PostgreSQL.  Materialise the
        # immutable row before mutating the pointer, just as normal actions do.
        await self._flush(session)
        header.current_revision_id = revision.revision_id
        header.current_revision_checksum = revision.checksum
        header.updated_at = created_at
        session.add(
            event_cls(
                id=event.event_id,
                canvas_id=event.canvas_id,
                action_id=None,
                node_id=event.node_id,
                principal_id=event.principal_id,
                workspace_id=event.workspace_id,
                project_id=event.project_id,
                sequence=event.sequence,
                event_type=event.event_type,
                payload_json=event.payload,
                created_at=event.created_at,
            )
        )
        return revision, event

    def _record_system_projection(self, header: Any, revision: CanvasRevision, event: CanvasEvent) -> None:
        """Refresh local maps after a committed system transaction."""

        key = self._projection_key(header, revision.canvas_id)
        document = self._document_from_row(header)
        self.canvases[key] = document
        revisions = self.revisions[key]
        if not any(item.revision_id == revision.revision_id for item in revisions):
            revisions.append(revision)
            revisions.sort(key=lambda item: item.revision)
        events = self.events_by_canvas[key]
        if not any(item.event_id == event.event_id for item in events):
            events.append(event)
            events.sort(key=lambda item: item.sequence)

    @staticmethod
    def _value(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            return value.get(name, default)
        return getattr(value, name, default)

    async def _resolve_run_store_binding(
        self,
        scope: ScopeContext,
        node: CanvasNode,
        *,
        run_id: str | None,
        job_id: str | None,
    ) -> CanvasSourceBinding | None:
        """Resolve a completed Run through the canonical RunStore.

        A worker notification may contain an output-version hint, but that
        value is never trusted here.  The Run is re-read in the current scope,
        its durable ``output_version_id`` is selected, and the corresponding
        OutputVersion resolver is consulted before a Canvas binding is built.
        """

        run_store = self.run_store
        if run_store is None:
            return None
        # Only canonical Run IDs may enter this path.  Job notifications
        # (pgj_/h3j_/vjob_) are resolved by the injected source resolver.
        if not isinstance(run_id, str) or not run_id.startswith("run_"):
            return None
        lookup_id = run_id or job_id
        if not isinstance(lookup_id, str) or not lookup_id:
            return None
        get_run = getattr(run_store, "get_run", None)
        if not callable(get_run):
            return None
        try:
            try:
                run = await _maybe_await(get_run(scope, lookup_id))
            except TypeError:
                run = await _maybe_await(get_run(lookup_id))
        except (KeyError, ValueError, CanvasNotFound, ScopeViolation):
            return None
        if run is None:
            return None
        actual_run_id = self._value(run, "run_id", self._value(run, "id"))
        if not isinstance(actual_run_id, str) or not _OPAQUE.fullmatch(actual_run_id) or not actual_run_id.startswith("run_") or actual_run_id != lookup_id:
            return None
        for field_name in ("workspace_id", "project_id"):
            actual_scope = self._value(run, field_name)
            if not isinstance(actual_scope, str) or actual_scope != str(getattr(scope, field_name)):
                return None
        status = self._value(run, "status")
        status_value = getattr(status, "value", status)
        if status_value is None or str(status_value).lower() not in {"succeeded", "completed", "success"}:
            return None
        output_version_id = self._value(run, "output_version_id")
        if not isinstance(output_version_id, str) or not _OPAQUE.fullmatch(output_version_id) or not output_version_id.startswith("outv_"):
            return None
        resolve_output = getattr(run_store, "resolve_output_version_reference", None)
        if not callable(resolve_output):
            resolve_output = getattr(run_store, "resolve_output_version_source", None)
        if not callable(resolve_output):
            return None
        expected_checksum = self._value(run, "output_checksum")
        try:
            try:
                if expected_checksum is not None:
                    resolved = await _maybe_await(resolve_output(scope, output_version_id, expected_checksum=expected_checksum))
                else:
                    resolved = await _maybe_await(resolve_output(scope, output_version_id))
            except TypeError:
                resolved = await _maybe_await(resolve_output(scope, output_version_id, expected_checksum=expected_checksum))
        except (KeyError, ValueError, CanvasNotFound, ScopeViolation):
            return None
        if resolved is None:
            return None
        resolved_output_id = self._value(resolved, "output_version_id", self._value(resolved, "id"))
        if not isinstance(resolved_output_id, str) or resolved_output_id != output_version_id:
            return None
        resolved_run_id = self._value(resolved, "run_id")
        if not isinstance(resolved_run_id, str) or resolved_run_id != actual_run_id:
            return None
        for field_name in ("workspace_id", "project_id"):
            actual_scope = self._value(resolved, field_name)
            # Existing RunStore reference APIs are already scoped by their
            # ``scope`` argument and intentionally omit workspace/project from
            # the public result.  Validate those fields when an adapter
            # provides them, but do not require a duplicate projection.
            if actual_scope is not None and (not isinstance(actual_scope, str) or actual_scope != str(getattr(scope, field_name))):
                return None
        asset_id = self._value(resolved, "asset_id")
        if not isinstance(asset_id, str) or not _OPAQUE.fullmatch(asset_id) or not asset_id.startswith("ast_"):
            return None
        output_asset_ids = self._value(run, "output_asset_ids", ()) or ()
        if asset_id is not None and output_asset_ids and str(asset_id) not in {str(item) for item in output_asset_ids}:
            return None
        checksum = self._value(resolved, "checksum", self._value(resolved, "source_checksum"))
        if checksum is None:
            checksum = self._value(run, "output_checksum")
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            return None
        try:
            return CanvasSourceBinding(
                source_type="output_version",
                source_id=output_version_id,
                source_checksum=checksum,
                run_id=str(actual_run_id or lookup_id),
                asset_id=str(asset_id) if isinstance(asset_id, str) else None,
                output_version_id=output_version_id,
            )
        except (TypeError, ValueError):
            return None

    async def _validate_binding(self, scope: ScopeContext, binding: CanvasSourceBinding) -> CanvasSourceBinding:
        """Prefer canonical RunStore reads for Run/OutputVersion bindings."""

        if self.run_store is None or binding.source_type not in {"run", "output_version"}:
            return await super()._validate_binding(scope, binding)
        if binding.source_type == "run":
            get_run = getattr(self.run_store, "get_run", None)
            if not callable(get_run):
                raise CanvasError("source binding is not available in the durable store")
            try:
                try:
                    run = await _maybe_await(get_run(scope, binding.source_id))
                except TypeError:
                    run = await _maybe_await(get_run(binding.source_id))
            except (KeyError, ValueError, CanvasNotFound, ScopeViolation) as exc:
                raise CanvasError("source binding is not available in the durable store") from exc
            if run is None:
                raise CanvasError("source binding is not available in the durable store")
            actual_run_id = self._value(run, "run_id", self._value(run, "id"))
            if not isinstance(actual_run_id, str) or not _OPAQUE.fullmatch(actual_run_id) or not actual_run_id.startswith("run_") or actual_run_id != binding.source_id:
                raise CanvasError("source binding resolved to another durable object")
            for field_name in ("workspace_id", "project_id"):
                actual_scope = self._value(run, field_name)
                if not isinstance(actual_scope, str) or actual_scope != str(getattr(scope, field_name)):
                    raise CanvasError("source binding is outside the current scope")
            # Run bindings use the canonical request checksum exposed by the
            # existing RunStore resolver.  Never accept a caller-fabricated
            # checksum or silently preserve a binding when the durable row
            # does not expose one.
            checksum = None
            for field_name in ("request_digest", "request_checksum", "checksum", "source_checksum"):
                candidate = self._value(run, field_name)
                if candidate is not None:
                    checksum = candidate
                    break
            if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
                raise CanvasError("source binding checksum is unavailable")
            updates: dict[str, Any] = {"run_id": binding.source_id}
            if binding.source_checksum is not None and checksum != binding.source_checksum:
                raise CanvasRevisionConflict("source binding checksum is stale")
            if binding.source_checksum is None:
                updates["source_checksum"] = checksum
            return CanvasSourceBinding.model_validate({**binding.model_dump(mode="python"), **updates})

        resolve_output = getattr(self.run_store, "resolve_output_version_reference", None)
        if not callable(resolve_output):
            resolve_output = getattr(self.run_store, "resolve_output_version_source", None)
        if not callable(resolve_output):
            raise CanvasError("source binding is not available in the durable store")
        try:
            try:
                resolved = await _maybe_await(resolve_output(scope, binding.source_id, expected_checksum=binding.source_checksum))
            except TypeError:
                resolved = await _maybe_await(resolve_output(scope, binding.source_id))
        except (KeyError, ValueError, CanvasNotFound, ScopeViolation) as exc:
            raise CanvasError("source binding is not available in the durable store") from exc
        if resolved is None:
            raise CanvasError("source binding is not available in the durable store")
        resolved_output_id = self._value(resolved, "output_version_id", self._value(resolved, "id"))
        if not isinstance(resolved_output_id, str) or not _OPAQUE.fullmatch(resolved_output_id) or not resolved_output_id.startswith("outv_") or resolved_output_id != binding.source_id:
            raise CanvasError("source binding resolved to another durable object")
        updates: dict[str, Any] = {"output_version_id": binding.source_id}
        for field_name in ("workspace_id", "project_id"):
            actual_scope = self._value(resolved, field_name)
            if actual_scope is not None and (not isinstance(actual_scope, str) or actual_scope != str(getattr(scope, field_name))):
                raise CanvasError("source binding is outside the current scope")
        for field_name in ("asset_id", "run_id"):
            value = self._value(resolved, field_name)
            if getattr(binding, field_name) is not None and value is not None and str(value) != str(getattr(binding, field_name)):
                raise CanvasError("source binding lineage does not match the durable object")
            if getattr(binding, field_name) is None and value is not None:
                updates[field_name] = value
        checksum = self._value(resolved, "checksum", self._value(resolved, "source_checksum"))
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise CanvasError("source binding checksum is unavailable")
        if binding.source_checksum is not None and checksum != binding.source_checksum:
            raise CanvasRevisionConflict("source binding checksum is stale")
        if binding.source_checksum is None:
            updates["source_checksum"] = checksum
        return CanvasSourceBinding.model_validate({**binding.model_dump(mode="python"), **updates})

    async def _mutate(self, scope: ScopeContext, canvas_id: str, request: CanvasActionRequest | Mapping[str, Any], *, actor_type: CanvasActorType) -> CanvasActionResult:
        """Apply one semantic action in the same transaction as its receipt."""

        if self.session_factory is None:
            return await super()._mutate(scope, canvas_id, request, actor_type=actor_type)
        self._require_write(scope)
        _scope_key(scope)
        typed = request if isinstance(request, CanvasActionRequest) else CanvasActionRequest.model_validate(request)
        digest = body_digest(typed.model_dump(mode="json"))
        await self._hydrate(scope)
        canvas_cls, revision_cls, _layout_cls, action_cls, event_cls = self._orm_classes()
        if any(item is None for item in (canvas_cls, revision_cls, action_cls, event_cls)):
            raise CanvasError("Canvas ORM tables are not configured")
        async with self.session_factory() as session:
            try:
                header = await self._lock_header(session, scope, canvas_id, canvas_cls)
                # Replay is checked before reading the mutable current
                # revision.  A response-loss retry must return the original
                # result even after another action has advanced the Canvas.
                winner_row = await self._lock_action(session, scope, action_cls, typed.idempotency_key)
                if winner_row is not None:
                    if getattr(winner_row, "canvas_id", None) != canvas_id:
                        raise IdempotencyConflict("Canvas action idempotency key belongs to another Canvas")
                    winner_digest = getattr(winner_row, "request_digest", None)
                    if winner_digest != digest:
                        raise IdempotencyConflict("Canvas action idempotency key was reused with different content")
                    action = self._action_from_row(winner_row)
                    revision_row = await self._read_revision(session, scope, revision_cls, action.result_revision_id or action.base_revision_id)
                    if revision_row is None:
                        raise CanvasError("Canvas idempotency winner has no durable result revision")
                    revision = self._revision_from_row(revision_row)
                    event_row = await self._read_event_for_action(session, scope, event_cls, action.action_id)
                    if event_row is None:
                        raise CanvasRevisionIntegrityError("Canvas action receipt event is missing")
                    event = self._event_from_row(event_row)
                    document = self._document_from_row(header)
                    self._record_projection(self._projection_key(header, canvas_id), document, revision, action, event)
                    return CanvasActionResult(action=_copy(action), revision=_copy(revision), event=_copy(event))

                current_revision_id = getattr(header, "current_revision_id", None)
                if not current_revision_id:
                    raise CanvasError("Canvas has no current revision")
                current_row = await self._read_revision(session, scope, revision_cls, current_revision_id)
                if current_row is None:
                    raise CanvasError("Canvas current revision is missing")
                current = self._revision_from_row(current_row)
                if internal_canvas_marker(current.graph) is not None:
                    raise CanvasNotFound("Canvas not found")

                stored_header_checksum = getattr(header, "current_revision_checksum", None)
                if stored_header_checksum not in {None, current.checksum}:
                    raise CanvasRevisionConflict("Canvas current checksum is inconsistent")
                if typed.expected_revision_checksum != current.checksum:
                    raise CanvasRevisionConflict("Canvas changed since it was read")
                graph, summary, dispatch_result = await self._apply_action(
                    scope,
                    current.graph,
                    typed,
                    actor_type=actor_type,
                    canvas_id=canvas_id,
                    current_revision_id=current.revision_id,
                )
                if internal_canvas_marker(graph) is not None:
                    raise CanvasError("reserved internal Canvas marker is not allowed")
                graph = self.recompute_stale_graph(graph)
                # Historical immutable rows hydrate with permissive frame
                # membership, but every newly-written revision gets a
                # canonical non-empty group/order shape.
                graph = _normalize_new_canvas_graph(graph)
                # Frame geometry is a display projection, not semantic state.
                # A semantic action must not touch the mutable layout row: its
                # revision/body are owned exclusively by the independent
                # layout CAS endpoint.  Stale geometry is pruned on GET or
                # hydration only (see ``get_layout``/``get_hydration``).
                created_at = _now()
                revision = CanvasRevision(
                    revision_id=opaque_id("cvr"),
                    canvas_id=canvas_id,
                    principal_id=str(header.principal_id),
                    workspace_id=str(header.workspace_id),
                    project_id=str(header.project_id),
                    revision=current.revision + 1,
                    parent_revision_id=current.revision_id,
                    graph=graph,
                    change_summary=tuple(summary),
                    checksum=canonical_canvas_checksum(canvas_id, current.revision_id, graph),
                    created_by=actor_type,
                    created_at=created_at,
                )
                action = CanvasAction(
                    canvas_id=canvas_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id or "",
                    actor_type=actor_type,
                    action_type=typed.action_type,
                    request=typed.model_dump(mode="json"),
                    request_digest=digest,
                    base_revision_id=current.revision_id,
                    base_revision_checksum=current.checksum,
                    result_revision_id=revision.revision_id,
                    result_json={"dispatch": _json(dispatch_result)} if dispatch_result is not None else None,
                    idempotency_key=typed.idempotency_key,
                )
                sequence = await self._next_event_sequence(session, scope, event_cls, canvas_id)
                event = CanvasEvent(
                    canvas_id=canvas_id,
                    action_id=action.action_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id or "",
                    sequence=sequence,
                    event_type=f"canvas.action.{typed.action_type}",
                    payload={"revision_id": revision.revision_id, "change_summary": list(summary)},
                )
                session.add(revision_cls(
                    id=revision.revision_id,
                    canvas_id=revision.canvas_id,
                    principal_id=revision.principal_id,
                    workspace_id=revision.workspace_id,
                    project_id=revision.project_id,
                    revision=revision.revision,
                    parent_revision_id=revision.parent_revision_id,
                    graph_json=revision.graph.model_dump(mode="json"),
                    change_summary_json=list(revision.change_summary),
                    checksum=revision.checksum,
                    created_by=revision.created_by,
                    immutable=True,
                    created_at=revision.created_at,
                ))
                # The header pointer FK is immediate and the ORM has no
                # relationship that can order this scalar update after the
                # new immutable row.  Flush the revision first, then advance
                # the pointer inside the same transaction.
                await session.flush()
                header.current_revision_id = revision.revision_id
                header.current_revision_checksum = revision.checksum
                header.updated_at = created_at
                session.add(action_cls(
                    id=action.action_id,
                    canvas_id=action.canvas_id,
                    principal_id=action.principal_id,
                    workspace_id=action.workspace_id,
                    project_id=action.project_id,
                    actor_type=action.actor_type,
                    action_type=action.action_type,
                    request_json=action.request,
                    request_digest=action.request_digest,
                    base_revision_id=action.base_revision_id,
                    base_revision_checksum=action.base_revision_checksum,
                    result_revision_id=action.result_revision_id,
                    result_json=action.result_json,
                    status=action.status.value,
                    idempotency_key=action.idempotency_key,
                    error_code=action.error_code,
                    created_at=action.created_at,
                    completed_at=action.completed_at,
                ))
                # Events reference the action row.  Keep the same explicit
                # ordering instead of relying on relationship-free table sort.
                await session.flush()
                session.add(event_cls(
                    id=event.event_id,
                    canvas_id=event.canvas_id,
                    action_id=event.action_id,
                    node_id=event.node_id,
                    principal_id=event.principal_id,
                    workspace_id=event.workspace_id,
                    project_id=event.project_id,
                    sequence=event.sequence,
                    event_type=event.event_type,
                    payload_json=event.payload,
                    created_at=event.created_at,
                ))
                await session.commit()
            except BaseException:
                await self._rollback(session)
                raise
        document = self._document_from_row(header)
        self._record_projection(self._projection_key(header, canvas_id), document, revision, action, event)
        return CanvasActionResult(action=_copy(action), revision=_copy(revision), event=_copy(event))

    async def load_scope(self, scope: ScopeContext) -> None:
        scope_key = _scope_key(scope)
        if scope_key in self._hydrated_scopes:
            return
        if self.session_factory is None:
            # ``None`` is the only explicit in-memory/fake compatibility
            # mode. A configured durable store must never convert a failed DB
            # read into a successful, permanently sticky hydration.
            self._hydrated_scopes.add(scope_key)
            return
        projection_snapshot = self._snapshot_projection()
        try:
            from sqlalchemy import select
            from . import models
            canvas_model = next((getattr(models, name, None) for name in ("CanvasRecord", "Canvas") if getattr(models, name, None) is not None), None)
            revision_model = next((getattr(models, name, None) for name in ("CanvasRevisionRecord", "CanvasRevision") if getattr(models, name, None) is not None), None)
            layout_model = next((getattr(models, name, None) for name in ("CanvasLayoutRecord", "CanvasLayout") if getattr(models, name, None) is not None), None)
            action_model = next((getattr(models, name, None) for name in ("CanvasActionRecord", "CanvasAction") if getattr(models, name, None) is not None), None)
            event_model = next((getattr(models, name, None) for name in ("CanvasEventRecord", "CanvasEvent") if getattr(models, name, None) is not None), None)
            if canvas_model is None or revision_model is None:
                raise CanvasError("Canvas ORM tables are not configured")
            async with self.session_factory() as session:
                canvas_stmt = select(canvas_model).where(canvas_model.workspace_id == scope.workspace_id, canvas_model.project_id == scope.project_id)
                if scope.role.value not in {"owner", "admin", "worker"}:
                    canvas_stmt = canvas_stmt.where(canvas_model.principal_id == scope.principal_id)
                result = await session.execute(canvas_stmt)
                canvas_rows = result.scalars().all()
                documents: dict[tuple[str, str, str, str], CanvasDocument] = {}
                internal_ids: set[str] = set()
                for row in canvas_rows:
                    document = self._document_from_row(row)
                    if document.current_revision_id:
                        try:
                            await self._semantic_snapshot_from_header(session, scope, row, revision_model)
                        except _InternalCanvasNotFound:
                            internal_ids.add(document.canvas_id)
                            continue
                    key = self._key(scope, document.canvas_id)
                    self.canvases[key] = document
                    documents[key] = document
                revision_stmt = select(revision_model).where(revision_model.workspace_id == scope.workspace_id, revision_model.project_id == scope.project_id)
                if scope.role.value not in {"owner", "admin", "worker"}:
                    revision_stmt = revision_stmt.where(revision_model.principal_id == scope.principal_id)
                result = await session.execute(revision_stmt.order_by(revision_model.revision))
                revision_rows: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(dict)
                for row in result.scalars().all():
                    if row.canvas_id in internal_ids:
                        continue
                    revision = self._revision_from_row(row)
                    key = self._key(scope, revision.canvas_id)
                    self.revisions[key].append(revision)
                    revision_rows[key][revision.revision_id] = row
                # Project the canonical checksum onto the mutable Canvas
                # header so the process-local view has the same CAS token as
                # the immutable revision.  A non-matching pointer is an
                # integrity failure, not a missing Canvas.
                for key, document in documents.items():
                    revision_id = document.current_revision_id
                    if revision_id is None:
                        continue
                    current = next((item for item in self.revisions.get(key, ()) if item.revision_id == revision_id), None)
                    row = revision_rows.get(key, {}).get(revision_id)
                    if current is None or row is None:
                        raise CanvasRevisionIntegrityError("Canvas current revision is missing")
                    stored_checksum = document.current_revision_checksum
                    if stored_checksum not in {None, current.checksum}:
                        raise CanvasRevisionIntegrityError("Canvas current checksum is inconsistent")
                    self.canvases[key] = document.model_copy(update={"current_revision_checksum": current.checksum})
                if layout_model is not None:
                    layout_stmt = select(layout_model).where(layout_model.workspace_id == scope.workspace_id, layout_model.project_id == scope.project_id)
                    if scope.role.value not in {"owner", "admin", "worker"}:
                        layout_stmt = layout_stmt.where(layout_model.principal_id == scope.principal_id)
                    result = await session.execute(layout_stmt)
                    for row in result.scalars().all():
                        if row.canvas_id in internal_ids:
                            continue
                        layout = self._layout_from_row(row)
                        self.layouts[self._key(scope, layout.canvas_id)] = layout
                if action_model is not None:
                    action_stmt = select(action_model).where(action_model.workspace_id == scope.workspace_id, action_model.project_id == scope.project_id)
                    if scope.role.value not in {"owner", "admin", "worker"}:
                        action_stmt = action_stmt.where(action_model.principal_id == scope.principal_id)
                    result = await session.execute(action_stmt.order_by(action_model.created_at))
                    for row in result.scalars().all():
                        if row.canvas_id in internal_ids:
                            continue
                        action = self._action_from_row(row)
                        key = self._key(ScopeContext(principal_id=action.principal_id, session_id=scope.session_id, workspace_id=action.workspace_id, project_id=action.project_id, role=scope.role), action.canvas_id)
                        action_key = (action.principal_id, action.workspace_id, action.project_id, action.canvas_id, action.idempotency_key)
                        self.actions[action_key] = action
                        self.action_digests[action_key] = action.request_digest
                        if action.result_json and action.result_json.get("created"):
                            create_key = (action.principal_id, action.workspace_id, action.project_id, action.idempotency_key)
                            if action.result_json.get("duplicate"):
                                self._duplicate_idempotency[create_key] = (action.canvas_id, action.request_digest)
                            else:
                                self._create_idempotency[create_key] = (action.canvas_id, action.request_digest)
                if event_model is not None:
                    event_stmt = select(event_model).where(event_model.workspace_id == scope.workspace_id, event_model.project_id == scope.project_id)
                    if scope.role.value not in {"owner", "admin", "worker"}:
                        event_stmt = event_stmt.where(event_model.principal_id == scope.principal_id)
                    result = await session.execute(event_stmt.order_by(event_model.sequence))
                    for row in result.scalars().all():
                        if row.canvas_id in internal_ids:
                            continue
                        event = self._event_from_row(row)
                        key = self._key(ScopeContext(principal_id=event.principal_id, session_id=scope.session_id, workspace_id=event.workspace_id, project_id=event.project_id, role=scope.role), event.canvas_id)
                        self.events_by_canvas[key].append(event)
        except BaseException:
            self._restore_projection(projection_snapshot)
            raise
        else:
            self._hydrated_scopes.add(scope_key)

    async def _hydrate(self, scope: ScopeContext) -> None:
        await self.load_scope(scope)

    async def create_canvas(self, scope: ScopeContext, *args: Any, **kwargs: Any) -> CanvasDocument:
        # ``session_factory=None`` is the explicit fake mode.  Keep the
        # in-memory implementation (including its process-local lock) for
        # contract tests that do not configure a database.
        if self.session_factory is None:
            return await super().create_canvas(scope, *args, **kwargs)
        if len(args) > 1:
            raise TypeError("create_canvas accepts at most one positional payload")
        if args:
            if "payload" in kwargs:
                raise TypeError("create_canvas payload was supplied twice")
            kwargs["payload"] = args[0]

        payload = kwargs.pop("payload", None)
        title = kwargs.pop("title", None)
        brief = kwargs.pop("brief", "")
        canvas_id = kwargs.pop("canvas_id", None)
        status = kwargs.pop("status", "active")
        graph = kwargs.pop("graph", None)
        idempotency_key = kwargs.pop("idempotency_key", None)
        if kwargs:
            raise TypeError(f"unknown create_canvas arguments: {', '.join(kwargs)}")

        self._require_write(scope)
        principal, workspace, project = _scope_key(scope)
        values = dict(payload or {})
        if title is None:
            title = values.pop("title", None)
        brief = values.pop("brief", brief)
        canvas_id = values.pop("canvas_id", canvas_id)
        status = values.pop("status", status)
        graph = values.pop("graph", graph)
        if values:
            raise ValueError(f"unknown Canvas create fields: {', '.join(values)}")
        if not title:
            raise ValueError("Canvas title is required")
        if canvas_id is not None:
            _assert_id(canvas_id, "cvs", "canvas_id")
        typed_graph = graph if isinstance(graph, CanvasGraph) else CanvasGraph.model_validate(graph or {})
        if internal_canvas_marker(typed_graph) is not None:
            raise CanvasError("reserved internal Canvas marker is not allowed")
        _validate_initial_canvas_graph(typed_graph)
        request_body = {"title": title, "brief": brief, "status": status, "graph": _json(typed_graph)}
        if canvas_id is not None:
            request_body["canvas_id"] = canvas_id
        if idempotency_key is not None and not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        idem_key = idempotency_key or f"create:{body_digest(request_body)}"
        digest = body_digest(request_body)

        await self._hydrate(scope)
        projection_snapshot = self._snapshot_projection()
        canvas_cls, revision_cls, layout_cls, action_cls, event_cls = self._orm_classes()
        if any(item is None for item in (canvas_cls, revision_cls, action_cls, event_cls)):
            raise CanvasError("Canvas ORM tables are not configured")

        async def _flush(session: Any) -> None:
            flush = getattr(session, "flush", None)
            if callable(flush):
                await _maybe_await(flush())

        async def _transaction() -> tuple[CanvasDocument, list[CanvasRevision], list[CanvasAction], list[CanvasEvent], CanvasLayout | None]:
            async with self.session_factory() as session:
                try:
                    # Lock before reading the receipt.  A SELECT ... FOR
                    # UPDATE on a missing action row cannot serialize two
                    # concurrent inserts; the advisory transaction lock can.
                    await self._lock_create_idempotency(session, scope, idem_key)
                    winner_row = await self._lock_action(session, scope, action_cls, idem_key)
                    if winner_row is not None:
                        state = await self._load_create_winner(
                            session,
                            scope,
                            winner_row,
                            canvas_cls,
                            revision_cls,
                            layout_cls,
                            action_cls,
                            event_cls,
                            digest=digest,
                            idempotency_key=idem_key,
                        )
                        # Commit (rather than implicit rollback on context
                        # exit) to release pg_advisory_xact_lock promptly.
                        await session.commit()
                        return state

                    from sqlalchemy import select

                    if canvas_id is not None:
                        existing_rows = await self._rows(
                            session,
                            select(canvas_cls).where(
                                canvas_cls.id == canvas_id,
                                canvas_cls.workspace_id == workspace,
                                canvas_cls.project_id == project,
                            ),
                        )
                        if any(getattr(row, "id", None) == canvas_id for row in existing_rows):
                            raise IdempotencyConflict("Canvas ID is already in use")

                    new_canvas_id = canvas_id or opaque_id("cvs")
                    now = _now()
                    revision = CanvasRevision(
                        revision_id=opaque_id("cvr"),
                        canvas_id=new_canvas_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        revision=1,
                        parent_revision_id=None,
                        graph=typed_graph,
                        checksum=canonical_canvas_checksum(new_canvas_id, None, typed_graph),
                        created_by="user",
                        created_at=now,
                    )
                    document = CanvasDocument(
                        canvas_id=new_canvas_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        title=title,
                        brief=brief,
                        current_revision_id=revision.revision_id,
                        current_revision_checksum=revision.checksum,
                        status=status,
                        created_at=now,
                        updated_at=now,
                    )
                    layout = CanvasLayout(canvas_id=new_canvas_id, revision=1, nodes={}, viewport=CanvasViewport(), updated_at=now)
                    # Keep the create receipt intentionally compact.  The
                    # canonical request digest still covers the graph/body,
                    # while result_json marks this action as a create receipt
                    # for durable replay after a process restart.
                    action = CanvasAction(
                        canvas_id=new_canvas_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        actor_type="user",
                        action_type="add_node",
                        request={"create": True, "title": title, "brief": brief, "status": status},
                        request_digest=digest,
                        base_revision_id=revision.revision_id,
                        base_revision_checksum=revision.checksum,
                        result_revision_id=revision.revision_id,
                        result_json={"created": True},
                        idempotency_key=idem_key,
                    )
                    event = CanvasEvent(
                        canvas_id=new_canvas_id,
                        action_id=action.action_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        sequence=1,
                        event_type="canvas.created",
                        payload={"revision_id": revision.revision_id},
                    )

                    # The current-revision FK is immediate.  Insert and flush
                    # the header with a null pointer, materialise the
                    # immutable revision, then advance the pointer before the
                    # action/event rows in this one transaction.
                    header = canvas_cls(
                        id=new_canvas_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        title=title,
                        brief=brief,
                        status=status,
                        current_revision_id=None,
                        current_revision_checksum=None,
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(header)
                    await _flush(session)
                    session.add(
                        revision_cls(
                            id=revision.revision_id,
                            canvas_id=revision.canvas_id,
                            principal_id=revision.principal_id,
                            workspace_id=revision.workspace_id,
                            project_id=revision.project_id,
                            revision=revision.revision,
                            parent_revision_id=revision.parent_revision_id,
                            graph_json=revision.graph.model_dump(mode="json"),
                            change_summary_json=list(revision.change_summary),
                            checksum=revision.checksum,
                            created_by=revision.created_by,
                            immutable=True,
                            created_at=revision.created_at,
                        )
                    )
                    await _flush(session)
                    header.current_revision_id = revision.revision_id
                    header.current_revision_checksum = revision.checksum
                    session.add(
                        action_cls(
                            id=action.action_id,
                            canvas_id=action.canvas_id,
                            principal_id=action.principal_id,
                            workspace_id=action.workspace_id,
                            project_id=action.project_id,
                            actor_type=action.actor_type,
                            action_type=action.action_type,
                            request_json=action.request,
                            request_digest=action.request_digest,
                            base_revision_id=action.base_revision_id,
                            base_revision_checksum=action.base_revision_checksum,
                            result_revision_id=action.result_revision_id,
                            result_json=action.result_json,
                            status=action.status.value,
                            idempotency_key=action.idempotency_key,
                            error_code=action.error_code,
                            created_at=action.created_at,
                            completed_at=action.completed_at,
                        )
                    )
                    await _flush(session)
                    session.add(
                        event_cls(
                            id=event.event_id,
                            canvas_id=event.canvas_id,
                            action_id=event.action_id,
                            node_id=event.node_id,
                            principal_id=event.principal_id,
                            workspace_id=event.workspace_id,
                            project_id=event.project_id,
                            sequence=event.sequence,
                            event_type=event.event_type,
                            payload_json=event.payload,
                            created_at=event.created_at,
                        )
                    )
                    if layout_cls is not None:
                        session.add(
                            layout_cls(
                                canvas_id=layout.canvas_id,
                                principal_id=principal,
                                workspace_id=workspace,
                                project_id=project,
                                layout_revision=layout.revision,
                                layout_json=layout.model_dump(mode="json"),
                                updated_at=layout.updated_at,
                            )
                        )
                    await session.commit()
                    return document, [revision], [action], [event], layout
                except BaseException:
                    await self._rollback(session)
                    raise

        try:
            state = await _transaction()
        except BaseException:
            self._restore_projection(projection_snapshot)
            raise

        document, revisions, actions, events, layout = state
        key = self._key(scope, document.canvas_id)
        self._record_create_replay_projection(scope, key, document, revisions, actions, events, layout, idem_key, digest)
        return _copy(document)

    async def duplicate_canvas(
        self,
        scope: ScopeContext,
        canvas_id: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_revision_id: str | None = None,
        expected_revision_checksum: str | None = None,
        expected_layout_revision: int | None = None,
        title: str | None = None,
        idempotency_key: str | None = None,
    ) -> CanvasDocument:
        """Duplicate one exact scoped Canvas revision in one DB transaction."""

        if self.session_factory is None:
            return await super().duplicate_canvas(
                scope,
                canvas_id,
                payload,
                expected_revision_id=expected_revision_id,
                expected_revision_checksum=expected_revision_checksum,
                expected_layout_revision=expected_layout_revision,
                title=title,
                idempotency_key=idempotency_key,
            )
        self._require_write(scope)
        principal, workspace, project = _scope_key(scope)
        values = dict(payload or {})
        for name, current in (
            ("expected_revision_id", expected_revision_id),
            ("expected_revision_checksum", expected_revision_checksum),
            ("expected_layout_revision", expected_layout_revision),
            ("title", title),
            ("idempotency_key", idempotency_key),
        ):
            if current is None and name in values:
                current = values.pop(name)
            elif current is not None and name in values:
                raise TypeError(f"Canvas duplicate field was supplied twice: {name}")
            if name == "expected_revision_id":
                expected_revision_id = current
            elif name == "expected_revision_checksum":
                expected_revision_checksum = current
            elif name == "expected_layout_revision":
                expected_layout_revision = current
            elif name == "title":
                title = current
            else:
                idempotency_key = current
        if values:
            raise ValueError(f"unknown Canvas duplicate fields: {', '.join(values)}")
        if expected_revision_id is None or expected_revision_checksum is None or expected_layout_revision is None or title is None or idempotency_key is None:
            raise ValueError("Canvas duplicate requires revision pins, title, and idempotency key")
        _assert_id(canvas_id, "cvs", "canvas_id")
        _assert_id(expected_revision_id, "cvr", "expected_revision_id")
        _assert_sha(expected_revision_checksum, "expected_revision_checksum")
        if isinstance(expected_layout_revision, bool) or not isinstance(expected_layout_revision, int) or expected_layout_revision < 1:
            raise ValueError("expected_layout_revision must be a positive integer")
        if not isinstance(title, str) or not title:
            raise ValueError("Canvas duplicate title is required")
        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        digest = body_digest(
            {
                "source_canvas_id": canvas_id,
                "expected_revision_id": expected_revision_id,
                "expected_revision_checksum": expected_revision_checksum,
                "expected_layout_revision": expected_layout_revision,
                "title": title,
            }
        )

        await self._hydrate(scope)
        projection_snapshot = self._snapshot_projection()
        canvas_cls, revision_cls, layout_cls, action_cls, event_cls = self._orm_classes()
        if any(item is None for item in (canvas_cls, revision_cls, layout_cls, action_cls, event_cls)):
            raise CanvasError("Canvas ORM tables are not configured")

        async def _transaction() -> tuple[CanvasDocument, list[CanvasRevision], list[CanvasAction], list[CanvasEvent], CanvasLayout]:
            async with self.session_factory() as session:
                try:
                    # Lock the idempotency namespace before touching mutable
                    # source state. A retry therefore replays its winner even
                    # when the source Canvas has advanced since the first call.
                    await self._lock_create_idempotency(session, scope, idempotency_key)
                    winner_row = await self._lock_action(session, scope, action_cls, idempotency_key)
                    if winner_row is not None:
                        result_json = getattr(winner_row, "result_json", None) or {}
                        if isinstance(result_json, str):
                            try:
                                result_json = json.loads(result_json)
                            except (TypeError, ValueError):
                                result_json = {}
                        if not isinstance(result_json, Mapping) or result_json.get("duplicate") is not True:
                            raise IdempotencyConflict("Canvas idempotency key was already used for another operation")
                        if getattr(winner_row, "request_digest", None) != digest:
                            raise IdempotencyConflict("Canvas duplicate idempotency key was reused with different content")
                        state = await self._load_create_winner(
                            session,
                            scope,
                            winner_row,
                            canvas_cls,
                            revision_cls,
                            layout_cls,
                            action_cls,
                            event_cls,
                            digest=digest,
                            idempotency_key=idempotency_key,
                        )
                        await session.commit()
                        return state

                    source_header = await self._lock_header(session, scope, canvas_id, canvas_cls)
                    source_document, source_current = await self._semantic_snapshot_from_header(
                        session, scope, source_header, revision_cls
                    )
                    if internal_canvas_marker(source_current.graph) is not None:
                        raise CanvasNotFound("Canvas not found")
                    source_row = await self._read_revision(session, scope, revision_cls, expected_revision_id)
                    if source_row is None:
                        raise CanvasNotFound("Canvas revision not found")
                    source_revision = self._revision_from_row(source_row)
                    if (
                        source_revision.canvas_id != canvas_id
                        or source_revision.workspace_id != workspace
                        or source_revision.project_id != project
                    ):
                        raise CanvasNotFound("Canvas revision not found")
                    if source_document.current_revision_id != expected_revision_id or source_current.revision_id != expected_revision_id:
                        raise CanvasRevisionConflict("Canvas revision pin is stale")
                    if source_document.current_revision_checksum != expected_revision_checksum or source_current.checksum != expected_revision_checksum:
                        raise CanvasRevisionConflict("Canvas revision pin is stale")
                    if source_revision.principal_id != source_document.principal_id:
                        raise CanvasRevisionIntegrityError("Canvas revision owner is inconsistent")
                    if source_revision.checksum != expected_revision_checksum:
                        raise CanvasRevisionConflict("Canvas revision pin is stale")

                    layout_row = await self._lock_canvas_layout(session, scope, layout_cls, canvas_id)
                    if layout_row is None:
                        source_layout = CanvasLayout(
                            canvas_id=canvas_id,
                            revision=1,
                            nodes={},
                            viewport=CanvasViewport(),
                            updated_at=source_document.created_at,
                        )
                    else:
                        if str(getattr(layout_row, "principal_id", source_document.principal_id)) != source_document.principal_id:
                            raise CanvasRevisionIntegrityError("Canvas layout owner is inconsistent")
                        source_layout = self._layout_from_row(layout_row)
                    if source_layout.canvas_id != canvas_id:
                        raise CanvasRevisionIntegrityError("Canvas layout belongs to another Canvas")
                    if source_layout.revision != expected_layout_revision:
                        raise CanvasRevisionConflict("Canvas layout pin is stale")

                    target_id = opaque_id("cvs")
                    graph, node_ids, group_ids = _duplicate_graph(source_revision.graph)
                    graph = self.recompute_stale_graph(graph)
                    now = _now()
                    revision = CanvasRevision(
                        revision_id=opaque_id("cvr"),
                        canvas_id=target_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        revision=1,
                        parent_revision_id=None,
                        graph=graph,
                        change_summary=("duplicate",),
                        checksum=canonical_canvas_checksum(target_id, None, graph),
                        created_by="user",
                        created_at=now,
                    )
                    document = CanvasDocument(
                        canvas_id=target_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        title=title,
                        brief=source_document.brief,
                        current_revision_id=revision.revision_id,
                        current_revision_checksum=revision.checksum,
                        status="active",
                        created_at=now,
                        updated_at=now,
                    )
                    layout = _duplicate_layout(source_layout, target_id, node_ids, group_ids, updated_at=now)
                    action = CanvasAction(
                        canvas_id=target_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        actor_type="user",
                        action_type="add_node",
                        request={
                            "duplicate": True,
                            "source_canvas_id": canvas_id,
                            "expected_revision_id": expected_revision_id,
                            "expected_revision_checksum": expected_revision_checksum,
                            "expected_layout_revision": expected_layout_revision,
                            "title": title,
                        },
                        request_digest=digest,
                        base_revision_id=revision.revision_id,
                        base_revision_checksum=revision.checksum,
                        result_revision_id=revision.revision_id,
                        result_json={"created": True, "duplicate": True, "source_canvas_id": canvas_id},
                        idempotency_key=idempotency_key,
                    )
                    event = CanvasEvent(
                        canvas_id=target_id,
                        action_id=action.action_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        sequence=1,
                        event_type="canvas.created",
                        payload={"revision_id": revision.revision_id, "duplicate": True, "source_canvas_id": canvas_id},
                        created_at=now,
                    )
                    header = canvas_cls(
                        id=target_id,
                        principal_id=principal,
                        workspace_id=workspace,
                        project_id=project,
                        title=title,
                        brief=source_document.brief,
                        status="active",
                        current_revision_id=None,
                        current_revision_checksum=None,
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(header)
                    await self._flush(session)
                    session.add(
                        revision_cls(
                            id=revision.revision_id,
                            canvas_id=target_id,
                            principal_id=principal,
                            workspace_id=workspace,
                            project_id=project,
                            revision=1,
                            parent_revision_id=None,
                            graph_json=graph.model_dump(mode="json"),
                            change_summary_json=list(revision.change_summary),
                            checksum=revision.checksum,
                            created_by="user",
                            immutable=True,
                            created_at=now,
                        )
                    )
                    await self._flush(session)
                    header.current_revision_id = revision.revision_id
                    header.current_revision_checksum = revision.checksum
                    session.add(
                        action_cls(
                            id=action.action_id,
                            canvas_id=target_id,
                            principal_id=principal,
                            workspace_id=workspace,
                            project_id=project,
                            actor_type="user",
                            action_type="add_node",
                            request_json=action.request,
                            request_digest=digest,
                            base_revision_id=revision.revision_id,
                            base_revision_checksum=revision.checksum,
                            result_revision_id=revision.revision_id,
                            result_json=action.result_json,
                            status=action.status.value,
                            idempotency_key=idempotency_key,
                            error_code=None,
                            created_at=now,
                            completed_at=now,
                        )
                    )
                    await self._flush(session)
                    session.add(
                        event_cls(
                            id=event.event_id,
                            canvas_id=target_id,
                            action_id=event.action_id,
                            node_id=None,
                            principal_id=principal,
                            workspace_id=workspace,
                            project_id=project,
                            sequence=1,
                            event_type="canvas.created",
                            payload_json=event.payload,
                            created_at=now,
                        )
                    )
                    session.add(
                        layout_cls(
                            canvas_id=target_id,
                            principal_id=principal,
                            workspace_id=workspace,
                            project_id=project,
                            layout_revision=1,
                            layout_json=layout.model_dump(mode="json"),
                            updated_at=now,
                        )
                    )
                    await session.commit()
                    return document, [revision], [action], [event], layout
                except BaseException:
                    await self._rollback(session)
                    raise

        try:
            state = await _transaction()
        except BaseException:
            self._restore_projection(projection_snapshot)
            raise

        document, revisions, actions, events, layout = state
        key = self._key(scope, document.canvas_id)
        self._record_duplicate_projection(scope, key, document, revisions, actions, events, layout, idempotency_key, digest)
        return _copy(document)

    async def get_canvas(self, scope: ScopeContext, canvas_id: str) -> CanvasDocument:
        if self.session_factory is None:
            return await super().get_canvas(scope, canvas_id)
        _scope_key(scope)
        async with self.session_factory() as session:
            try:
                _header, document, _current = await self._read_current_semantic_snapshot(session, scope, canvas_id)
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        return _copy(document)

    async def get_current_revision(self, scope: ScopeContext, canvas_id: str) -> CanvasRevision:
        if self.session_factory is None:
            return await super().get_current_revision(scope, canvas_id)
        _scope_key(scope)
        async with self.session_factory() as session:
            try:
                _header, _document, current = await self._read_current_semantic_snapshot(session, scope, canvas_id)
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        return _copy(current)

    async def update_canvas(self, scope: ScopeContext, canvas_id: str, payload: Mapping[str, Any] | None = None, **kwargs: Any) -> CanvasDocument:
        if self.session_factory is None:
            return await super().update_canvas(scope, canvas_id, payload, **kwargs)
        self._require_write(scope)
        _scope_key(scope)
        values = dict(payload or {})
        for name in ("title", "brief", "status", "expected_revision_checksum"):
            if name not in kwargs:
                continue
            if name in values:
                raise TypeError(f"Canvas update field was supplied twice: {name}")
            values[name] = kwargs.pop(name)
        if kwargs:
            raise TypeError(f"unknown Canvas update arguments: {', '.join(kwargs)}")
        expected_checksum = values.pop("expected_revision_checksum", None)
        unknown = sorted(set(values) - {"title", "brief", "status"})
        if unknown:
            raise ValueError(f"unknown Canvas update fields: {', '.join(unknown)}")

        canvas_cls, revision_cls, _layout_cls, _action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        async with self.session_factory() as session:
            try:
                header = await self._lock_header(session, scope, canvas_id, canvas_cls)
                document, current = await self._semantic_snapshot_from_header(session, scope, header, revision_cls)
                if internal_canvas_marker(current.graph) is not None:
                    raise CanvasNotFound("Canvas not found")
                if expected_checksum is not None and expected_checksum != current.checksum:
                    raise CanvasRevisionConflict("Canvas changed since it was read")
                updates = {"updated_at": _now()}
                updates.update({name: value for name, value in values.items() if value is not None})
                updated = CanvasDocument.model_validate(document.model_copy(update=updates).model_dump(mode="json"))
                # Metadata PATCH owns only mutable header presentation fields.
                # The fresh semantic pointer captured above is never assigned
                # from a process-local projection.
                header.title = updated.title
                header.brief = updated.brief
                header.status = updated.status
                header.updated_at = updated.updated_at
                key = self._projection_key(header, canvas_id)
                await session.commit()
            except BaseException:
                await self._rollback(session)
                raise

        self.canvases[key] = updated
        revisions = self.revisions[key]
        if not any(item.revision_id == current.revision_id for item in revisions):
            revisions.append(current)
            revisions.sort(key=lambda item: item.revision)
        return _copy(updated)

    async def list_canvases(self, scope: ScopeContext, *, status: str | None = None, limit: int = 100) -> list[CanvasDocument]:
        if self.session_factory is None:
            return await super().list_canvases(scope, status=status, limit=limit)
        _scope_key(scope)
        canvas_cls, revision_cls, _layout_cls, _action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        from sqlalchemy import select

        wanted = max(1, min(limit, 500))
        batch_size = max(50, min(500, wanted * 2))
        documents: list[CanvasDocument] = []
        seen: set[str] = set()
        offset = 0
        async with self.session_factory() as session:
            try:
                while len(documents) < wanted:
                    statement = select(canvas_cls).where(
                        canvas_cls.workspace_id == scope.workspace_id,
                        canvas_cls.project_id == scope.project_id,
                    )
                    if status is not None:
                        statement = statement.where(canvas_cls.status == status)
                    if scope.role.value not in {"owner", "admin", "worker"}:
                        statement = statement.where(canvas_cls.principal_id == scope.principal_id)
                    statement = statement.order_by(canvas_cls.updated_at.desc(), canvas_cls.id.desc()).offset(offset).limit(batch_size)
                    rows = await self._rows(session, statement)
                    fresh_rows = [row for row in rows if isinstance(getattr(row, "id", None), str) and str(getattr(row, "id")) not in seen]
                    fresh_rows.sort(
                        key=lambda row: (str(getattr(row, "updated_at", "")), str(getattr(row, "id", ""))),
                        reverse=True,
                    )
                    if not fresh_rows:
                        break
                    for header in fresh_rows:
                        canvas_id = str(getattr(header, "id"))
                        seen.add(canvas_id)
                        if getattr(header, "workspace_id", None) != scope.workspace_id or getattr(header, "project_id", None) != scope.project_id:
                            continue
                        if status is not None and getattr(header, "status", None) != status:
                            continue
                        if not self._scope_row_visible(scope, header):
                            continue
                        try:
                            document, current = await self._semantic_snapshot_from_header(session, scope, header, revision_cls)
                        except _InternalCanvasNotFound:
                            continue
                        if internal_canvas_marker(current.graph) is not None:
                            continue
                        documents.append(document)
                        if len(documents) >= wanted:
                            break
                    if len(rows) < batch_size:
                        break
                    offset += batch_size
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        documents.sort(key=lambda item: (item.updated_at, item.canvas_id), reverse=True)
        return [_copy(item) for item in documents[:wanted]]

    async def get_revision(self, scope: ScopeContext, canvas_id: str, revision_id: str) -> CanvasRevision:
        if self.session_factory is None:
            return await super().get_revision(scope, canvas_id, revision_id)
        _scope_key(scope)
        _assert_id(revision_id, "cvr", "revision_id")
        canvas_cls, revision_cls, _layout_cls, _action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        async with self.session_factory() as session:
            try:
                _header, document, _current = await self._read_current_semantic_snapshot(
                    session, scope, canvas_id, canvas_cls, revision_cls
                )
                row = await self._read_revision(session, scope, revision_cls, revision_id)
                if row is None:
                    raise CanvasNotFound("Canvas revision not found")
                revision = self._revision_from_row(row)
                if (
                    revision.canvas_id != document.canvas_id
                    or revision.principal_id != document.principal_id
                    or revision.workspace_id != document.workspace_id
                    or revision.project_id != document.project_id
                    or internal_canvas_marker(revision.graph) is not None
                ):
                    raise CanvasNotFound("Canvas revision not found")
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        return _copy(revision)

    async def history(self, scope: ScopeContext, canvas_id: str, *, limit: int = 100) -> list[CanvasRevision]:
        if self.session_factory is None:
            return await super().history(scope, canvas_id, limit=limit)
        _scope_key(scope)
        canvas_cls, revision_cls, _layout_cls, _action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        async with self.session_factory() as session:
            try:
                _header, document, _current = await self._read_current_semantic_snapshot(
                    session, scope, canvas_id, canvas_cls, revision_cls
                )
                rows = await self._read_canvas_revisions(session, scope, revision_cls, canvas_id)
                revisions: list[CanvasRevision] = []
                for row in rows:
                    revision = self._revision_from_row(row)
                    if (
                        revision.principal_id != document.principal_id
                        or revision.workspace_id != document.workspace_id
                        or revision.project_id != document.project_id
                    ):
                        raise CanvasRevisionIntegrityError("Canvas revision scope is inconsistent")
                    if internal_canvas_marker(revision.graph) is None:
                        revisions.append(revision)
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        revisions.sort(key=lambda item: (item.revision, item.created_at), reverse=True)
        return [_copy(item) for item in revisions[: max(1, min(limit, 500))]]

    async def get_hydration(self, scope: ScopeContext, canvas_id: str) -> tuple[CanvasDocument, CanvasRevision, CanvasLayout]:
        """Return one coherent semantic pair plus one fresh layout snapshot."""

        if self.session_factory is None:
            return await super().get_hydration(scope, canvas_id)
        _scope_key(scope)
        canvas_cls, revision_cls, layout_cls, _action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None or layout_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        async with self.session_factory() as session:
            try:
                # The header row is the serialization point shared by
                # semantic mutations and layout CAS writes.  Hold it through
                # the revision/layout reads so READ COMMITTED cannot compose
                # a header from before a writer with a layout from after it.
                header, document, current = await self._read_current_semantic_snapshot(
                    session,
                    scope,
                    canvas_id,
                    canvas_cls,
                    revision_cls,
                    lock_header=True,
                )
                layout_row = await self._read_canvas_layout(session, scope, layout_cls, canvas_id)
                if layout_row is None:
                    layout = CanvasLayout(
                        canvas_id=canvas_id,
                        revision=1,
                        nodes={},
                        viewport=CanvasViewport(),
                        updated_at=getattr(header, "created_at", _now()),
                    )
                else:
                    if str(getattr(layout_row, "principal_id", document.principal_id)) != document.principal_id:
                        raise CanvasRevisionIntegrityError("Canvas layout owner is inconsistent")
                    layout = self._layout_from_row(layout_row)
                # Keep the durable row untouched and expose only the
                # current-graph projection to readers.  Semantic mutations
                # deliberately do not rewrite layout JSON at the same CAS
                # revision; stale node/frame entries are therefore removed
                # only from this read projection.
                key = self._projection_key(header, canvas_id)
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        merged_layout = self._merge_layout_projection(key, layout)
        projected = _prune_layout_for_graph(merged_layout, current.graph)
        return _copy(document), _copy(current), _copy(projected if projected is not None else merged_layout)

    async def get_layout(self, scope: ScopeContext, canvas_id: str) -> CanvasLayout:
        if self.session_factory is None:
            return await super().get_layout(scope, canvas_id)
        _scope_key(scope)
        canvas_cls, revision_cls, layout_cls, _action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")

        async with self.session_factory() as session:
            try:
                # Layout reads deliberately use a fresh non-locking header
                # query rather than the one-time process hydration.  This
                # lets a long-lived API observe a layout committed by another
                # process without serialising on the Canvas row.
                header = await self._read_header(session, scope, canvas_id, canvas_cls)
                current_revision_id = getattr(header, "current_revision_id", None)
                if not current_revision_id:
                    raise CanvasError("Canvas has no current revision")
                current_row = await self._read_revision(session, scope, revision_cls, current_revision_id)
                if current_row is None:
                    raise CanvasError("Canvas current revision is missing")
                current = self._revision_from_row(current_row)
                document = self._document_from_row(header)
                if (
                    current.canvas_id != document.canvas_id
                    or current.principal_id != document.principal_id
                    or current.workspace_id != document.workspace_id
                    or current.project_id != document.project_id
                ):
                    raise CanvasRevisionIntegrityError("Canvas current revision belongs to another Canvas")
                stored_checksum = document.current_revision_checksum
                if stored_checksum not in {None, current.checksum}:
                    raise CanvasRevisionIntegrityError("Canvas current checksum is inconsistent")
                if stored_checksum != current.checksum:
                    document = document.model_copy(update={"current_revision_checksum": current.checksum})
                if internal_canvas_marker(current.graph) is not None:
                    raise CanvasNotFound("Canvas not found")

                layout_row = await self._read_canvas_layout(session, scope, layout_cls, canvas_id) if layout_cls is not None else None
                if layout_row is None:
                    # A missing layout is a virtual rev1/default projection;
                    # do not write a row or append a semantic/event revision.
                    layout = CanvasLayout(
                        canvas_id=canvas_id,
                        revision=1,
                        nodes={},
                        viewport=CanvasViewport(),
                        updated_at=getattr(header, "created_at", _now()),
                    )
                else:
                    if str(getattr(layout_row, "principal_id", document.principal_id)) != document.principal_id:
                        raise CanvasRevisionIntegrityError("Canvas layout owner is inconsistent")
                    layout = self._layout_from_row(layout_row)
                # See ``get_hydration``: prune only the returned projection so
                # a semantic action never rewrites the mutable layout body at
                # an existing CAS revision.
                # Materialise every value needed by the process-local
                # projection before rollback.  SQLAlchemy expires ORM state on
                # rollback, so touching ``header`` afterwards can raise
                # DetachedInstanceError once the session context closes.
                key = self._projection_key(header, canvas_id)
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise

        merged = self._merge_layout_projection(key, layout)
        projected = _prune_layout_for_graph(merged, current.graph)
        return _copy(projected if projected is not None else merged)

    async def events(self, scope: ScopeContext, canvas_id: str, *, after_sequence: int = 0, limit: int = 100) -> list[CanvasEvent]:
        if self.session_factory is None:
            return await super().events(scope, canvas_id, after_sequence=after_sequence, limit=limit)
        _scope_key(scope)
        canvas_cls, revision_cls, _layout_cls, _action_cls, event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None or event_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        async with self.session_factory() as session:
            try:
                _header, document, _current = await self._read_current_semantic_snapshot(
                    session, scope, canvas_id, canvas_cls, revision_cls
                )
                rows = await self._read_canvas_events(session, scope, event_cls, canvas_id)
                events: list[CanvasEvent] = []
                for row in rows:
                    event = self._event_from_row(row)
                    if (
                        event.workspace_id != document.workspace_id
                        or event.project_id != document.project_id
                    ):
                        raise CanvasRevisionIntegrityError("Canvas event scope is inconsistent")
                    if event.sequence > after_sequence:
                        events.append(event)
                await self._rollback(session)
            except BaseException:
                await self._rollback(session)
                raise
        events.sort(key=lambda item: item.sequence)
        return [_copy(item) for item in events[: max(1, min(limit, 500))]]

    async def find_action_by_idempotency(
        self,
        scope: ScopeContext,
        canvas_id: str,
        idempotency_key: str,
        *,
        request_digest: str | None = None,
    ) -> CanvasAction | None:
        """Read the scoped PostgreSQL action winner before mutable CAS state.

        The action receipt is the replay authority.  This method intentionally
        does not hydrate/read the current revision, so a response-loss retry
        remains valid after another action has advanced the Canvas.
        """

        if self.session_factory is None:
            return await super().find_action_by_idempotency(
                scope,
                canvas_id,
                idempotency_key,
                request_digest=request_digest,
            )
        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        _scope_key(scope)
        canvas_cls, _revision_cls, _layout_cls, action_cls, _event_cls = self._orm_classes()
        if canvas_cls is None or action_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        from sqlalchemy import select

        async with self.session_factory() as session:
            # Validate the route target under the normal scoped visibility
            # policy, but do not inspect its mutable revision pointer.
            await self._lock_header(session, scope, canvas_id, canvas_cls)
            statement = select(action_cls).where(
                action_cls.principal_id == scope.principal_id,
                action_cls.workspace_id == scope.workspace_id,
                action_cls.project_id == scope.project_id,
                action_cls.idempotency_key == idempotency_key,
            ).with_for_update()
            rows = await self._rows(session, statement)
            winner_row = next(
                (
                    row
                    for row in rows
                    if getattr(row, "principal_id", None) == scope.principal_id
                    and getattr(row, "workspace_id", None) == scope.workspace_id
                    and getattr(row, "project_id", None) == scope.project_id
                    and getattr(row, "idempotency_key", None) == idempotency_key
                ),
                None,
            )
            if winner_row is None:
                await session.commit()
                return None
            if getattr(winner_row, "canvas_id", None) != canvas_id:
                raise IdempotencyConflict("Canvas action idempotency key belongs to another Canvas")
            if request_digest is not None and getattr(winner_row, "request_digest", None) != request_digest:
                raise IdempotencyConflict("Canvas action idempotency key was reused with different content")
            winner = self._action_from_row(winner_row)
            await session.commit()
            return _copy(winner)

    async def find_canvas_agent_action_result(
        self,
        scope: ScopeContext,
        canvas_id: str,
        idempotency_key: str,
        *,
        request_digest: str,
    ) -> CanvasActionResult | None:
        """Read one successful Agent Apply receipt across principals.

        Reconciliation runs after the Canvas action transaction and may be
        performed by a worker/admin principal different from the editor that
        authored the receipt.  This helper is therefore deliberately broader
        than :meth:`find_action_by_idempotency`, but it remains a narrow
        internal seam: project/canvas/key/digest are exact, only
        ``agent/apply_agent_plan/succeeded`` rows qualify, and a result is
        returned only when one immutable revision and exactly one event are
        present.
        """

        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("invalid Canvas idempotency key")
        if not _SHA256.fullmatch(request_digest):
            raise ValueError("invalid Canvas action request digest")
        if self.session_factory is None:
            return await super().find_canvas_agent_action_result(
                scope,
                canvas_id,
                idempotency_key,
                request_digest=request_digest,
            )
        _scope_key(scope)
        canvas_cls, revision_cls, _layout_cls, action_cls, event_cls = self._orm_classes()
        if canvas_cls is None or revision_cls is None or action_cls is None or event_cls is None:
            raise CanvasError("Canvas ORM tables are not configured")
        from sqlalchemy import select

        encoded_principal = _canvas_apply_key_principal(idempotency_key)
        async with self.session_factory() as session:
            try:
                # Lock the header so a concurrent semantic mutation cannot
                # change the visibility target while this receipt is being
                # validated.  Elevated worker/admin scopes may inspect the
                # Canvas owner; ordinary editors remain principal-scoped by
                # _lock_header's visibility policy.
                header = await self._lock_header(session, scope, canvas_id, canvas_cls)
                action_rows = await self._rows(
                    session,
                    select(action_cls)
                    .where(
                        action_cls.canvas_id == canvas_id,
                        action_cls.workspace_id == scope.workspace_id,
                        action_cls.project_id == scope.project_id,
                        action_cls.idempotency_key == idempotency_key,
                        *([action_cls.principal_id == encoded_principal] if encoded_principal else []),
                    )
                    .with_for_update(),
                )
                action_rows = [
                    row
                    for row in action_rows
                    if getattr(row, "workspace_id", None) == scope.workspace_id
                    and getattr(row, "project_id", None) == scope.project_id
                    and getattr(row, "canvas_id", None) == canvas_id
                    and getattr(row, "idempotency_key", None) == idempotency_key
                    and encoded_principal == getattr(row, "principal_id", None)
                ]
                # Only fully-qualified receipts participate in cardinality;
                # unrelated actor/action/status/digest/result rows are ignored
                # instead of poisoning a valid receipt lookup.
                qualifying_rows = [
                    row
                    for row in action_rows
                    if getattr(row, "request_digest", None) == request_digest
                    and getattr(row, "actor_type", None) == "agent"
                    and getattr(row, "action_type", None) == "apply_agent_plan"
                    and getattr(getattr(row, "status", None), "value", getattr(row, "status", None)) == CanvasActionStatus.SUCCEEDED.value
                    and bool(getattr(row, "result_revision_id", None))
                ]
                if not qualifying_rows:
                    await session.commit()
                    return None
                if len(qualifying_rows) != 1:
                    raise IdempotencyConflict("Canvas Agent apply receipt is ambiguous")
                row = qualifying_rows[0]
                actor_type = getattr(row, "actor_type", None)
                action_type = getattr(row, "action_type", None)
                status_value = getattr(getattr(row, "status", None), "value", getattr(row, "status", None))
                if actor_type != "agent" or action_type != "apply_agent_plan":
                    raise CanvasError("Canvas Agent apply receipt has an invalid actor/action")
                if status_value != CanvasActionStatus.SUCCEEDED.value:
                    raise CanvasError("Canvas Agent apply receipt did not succeed")
                result_revision_id = getattr(row, "result_revision_id", None)
                if not isinstance(result_revision_id, str) or not result_revision_id.startswith("cvr_"):
                    raise CanvasError("Canvas Agent apply receipt has no result revision")
                revision_row = await self._read_revision(session, scope, revision_cls, result_revision_id)
                if revision_row is None or getattr(revision_row, "canvas_id", None) != canvas_id:
                    raise CanvasError("Canvas Agent apply receipt result revision is missing")
                revision = self._revision_from_row(revision_row)
                event_rows = await self._rows(
                    session,
                    select(event_cls).where(
                        event_cls.action_id == getattr(row, "id", None),
                        event_cls.canvas_id == canvas_id,
                        event_cls.workspace_id == scope.workspace_id,
                        event_cls.project_id == scope.project_id,
                    ),
                )
                event_rows = [
                    item
                    for item in event_rows
                    if getattr(item, "action_id", None) == getattr(row, "id", None)
                    and getattr(item, "canvas_id", None) == canvas_id
                    and getattr(item, "workspace_id", None) == scope.workspace_id
                    and getattr(item, "project_id", None) == scope.project_id
                ]
                if len(event_rows) != 1:
                    raise CanvasError("Canvas Agent apply receipt must have exactly one event")
                event = self._event_from_row(event_rows[0])
                if event.action_id != getattr(row, "id", None):
                    raise CanvasError("Canvas Agent apply receipt event is invalid")
                payload_revision = event.payload.get("revision_id") if isinstance(event.payload, Mapping) else None
                if payload_revision != revision.revision_id:
                    raise CanvasError("Canvas Agent apply receipt event revision does not match result")
                action = self._action_from_row(row)
                result = CanvasActionResult(action=action, revision=revision, event=event)
                await session.commit()
                # Keep no broad process projection here: this seam is an
                # internal receipt read and may cross the action owner's
                # principal.  Normal Canvas hydration remains principal-safe.
                del header
                return _copy(result)
            except BaseException:
                await self._rollback(session)
                raise

    async def save_layout(self, scope: ScopeContext, canvas_id: str, layout: CanvasLayout | Mapping[str, Any], **kwargs: Any) -> CanvasLayout:
        """Persist one display-layout update with its own durable CAS.

        This path intentionally does not call :meth:`CanvasStore.save_layout`
        or ``_persist_layout``.  The process-local projection may lag another
        API process, so the locked PostgreSQL rows are the sole authority for
        the current layout revision and semantic graph used for validation.
        """

        if self.session_factory is None:
            return await super().save_layout(scope, canvas_id, layout, **kwargs)
        self._require_write(scope)
        _scope_key(scope)
        expected_revision = kwargs.pop("expected_revision", None)
        expected_layout_revision = kwargs.pop("expected_layout_revision", None)
        if kwargs:
            raise TypeError(f"unknown Canvas layout arguments: {', '.join(kwargs)}")
        expected = expected_layout_revision if expected_layout_revision is not None else expected_revision
        raw_mapping: dict[str, Any] | None = None
        if isinstance(layout, CanvasLayout):
            if expected is None:
                expected = layout.revision
        else:
            raw_mapping = dict(layout)
            if expected is None and "revision" in raw_mapping:
                expected = raw_mapping["revision"]

        await self._hydrate(scope)
        snapshot = self._snapshot_projection()
        canvas_cls, revision_cls, layout_cls, _action_cls, _event_cls = self._orm_classes()
        if any(item is None for item in (canvas_cls, revision_cls, layout_cls)):
            raise CanvasError("Canvas ORM tables are not configured")

        next_layout: CanvasLayout
        async with self.session_factory() as session:
            try:
                # Lock the header first.  Semantic mutations use the same
                # order, so the graph and layout row are observed from one
                # serialised Canvas state even when another process mutates it
                # between the caller's GET and PUT.
                header = await self._lock_header(session, scope, canvas_id, canvas_cls)
                current_revision_id = getattr(header, "current_revision_id", None)
                if not current_revision_id:
                    raise CanvasError("Canvas has no current revision")
                current_row = await self._read_revision(session, scope, revision_cls, current_revision_id)
                if current_row is None:
                    raise CanvasError("Canvas current revision is missing")
                current_semantic = self._revision_from_row(current_row)
                if internal_canvas_marker(current_semantic.graph) is not None:
                    raise CanvasNotFound("Canvas not found")

                layout_row = await self._lock_canvas_layout(session, scope, layout_cls, canvas_id)
                if layout_row is None:
                    current_layout = CanvasLayout(
                        canvas_id=canvas_id,
                        revision=1,
                        nodes={},
                        viewport=CanvasViewport(),
                        updated_at=getattr(header, "created_at", _now()),
                    )
                else:
                    current_layout = self._layout_from_row(layout_row)
                if expected is not None:
                    try:
                        expected_int = int(expected)
                    except (TypeError, ValueError) as exc:
                        raise CanvasRevisionConflict("Canvas layout revision is invalid") from exc
                    if expected_int != current_layout.revision:
                        raise CanvasRevisionConflict("Canvas layout changed since it was read")

                raw_layout = {"canvas_id": canvas_id, "revision": current_layout.revision, **(raw_mapping or {})}
                values = layout if isinstance(layout, CanvasLayout) else CanvasLayout.model_validate(raw_layout)
                if values.canvas_id != canvas_id:
                    raise ValueError("layout canvas_id does not match target Canvas")
                known = {item.node_id for item in current_semantic.graph.nodes}
                if any(node_id not in known for node_id in values.nodes):
                    raise ValueError("layout contains an unknown Canvas node")
                known_groups = {item.group_id for item in current_semantic.graph.groups}
                if any(group_id not in known_groups for group_id in values.groups):
                    raise ValueError("layout contains an unknown Canvas group")

                # Compare only user-controlled layout data.  A caller may send
                # an old ``updated_at`` or envelope revision while retaining
                # the exact same position/size/viewport; that is still a true
                # no-op and must not create a row update or activity event.
                if values.nodes == current_layout.nodes and values.groups == current_layout.groups and values.viewport == current_layout.viewport:
                    next_layout = current_layout
                    await session.commit()
                else:
                    created_at = _now()
                    next_layout = values.model_copy(update={"revision": current_layout.revision + 1, "updated_at": created_at})
                    # Revalidate the model after model_copy (Pydantic skips
                    # validators on frozen model_copy for performance).
                    next_layout = CanvasLayout.model_validate(next_layout.model_dump(mode="json"))
                    if layout_row is None:
                        session.add(
                            layout_cls(
                                canvas_id=canvas_id,
                                principal_id=str(getattr(header, "principal_id", scope.principal_id)),
                                workspace_id=str(getattr(header, "workspace_id", scope.workspace_id)),
                                project_id=str(getattr(header, "project_id", scope.project_id)),
                                layout_revision=next_layout.revision,
                                layout_json=next_layout.model_dump(mode="json"),
                                updated_at=next_layout.updated_at,
                            )
                        )
                    else:
                        # The row was selected FOR UPDATE and its revision was
                        # checked above.  Assigning the next value is therefore
                        # a true durable CAS, not a write against a process-local
                        # counter.
                        layout_row.layout_revision = next_layout.revision
                        layout_row.layout_json = next_layout.model_dump(mode="json")
                        layout_row.updated_at = next_layout.updated_at

                    await session.commit()
            except BaseException:
                await self._rollback(session)
                self._restore_projection(snapshot)
                raise

        # Projection updates happen only after a successful commit.  Keep the
        # current semantic header/revision untouched and refresh just layout
        # state.  Layout persistence deliberately does not create CanvasEvent
        # rows; events remain semantic/system activity only.
        key = self._projection_key(header, canvas_id)
        self.canvases[key] = self._document_from_row(header)
        revisions = self.revisions[key]
        if not any(item.revision_id == current_semantic.revision_id for item in revisions):
            revisions.append(current_semantic)
            revisions.sort(key=lambda item: item.revision)
        self._merge_layout_projection(key, next_layout)
        return _copy(next_layout)

    async def recompute_stale(self, scope: ScopeContext, canvas_id: str) -> CanvasRevision:
        """Durably recompute stale evidence from the latest locked graph.

        Stale propagation is a system observation rather than a user action:
        the transaction appends exactly one immutable revision and event (or
        nothing when the graph is already canonical), with no synthetic
        ``CanvasAction`` receipt and no call to ``_persist_canvas``.
        """

        if self.session_factory is None:
            return await super().recompute_stale(scope, canvas_id)
        self._require_write(scope)
        _scope_key(scope)
        await self._hydrate(scope)
        snapshot = self._snapshot_projection()
        canvas_cls, revision_cls, _layout_cls, _action_cls, event_cls = self._orm_classes()
        if any(item is None for item in (canvas_cls, revision_cls, event_cls)):
            raise CanvasError("Canvas ORM tables are not configured")

        revision: CanvasRevision
        event: CanvasEvent | None = None
        async with self.session_factory() as session:
            try:
                header = await self._lock_header(session, scope, canvas_id, canvas_cls)
                current_revision_id = getattr(header, "current_revision_id", None)
                if not current_revision_id:
                    raise CanvasError("Canvas has no current revision")
                current_row = await self._read_revision(session, scope, revision_cls, current_revision_id)
                if current_row is None:
                    raise CanvasError("Canvas current revision is missing")
                current = self._revision_from_row(current_row)
                if internal_canvas_marker(current.graph) is not None:
                    raise CanvasNotFound("Canvas not found")
                graph = self.recompute_stale_graph(current.graph)
                if graph == current.graph:
                    revision = current
                    await session.commit()
                else:
                    revision, event = await self._stage_system_revision_tx(
                        session,
                        scope,
                        header,
                        current,
                        graph,
                        event_type="canvas.stale.recomputed",
                        change_summary=("recompute_stale",),
                        event_payload={"reason": "stale_propagation"},
                        revision_cls=revision_cls,
                        event_cls=event_cls,
                    )
                    await session.commit()
            except BaseException:
                await self._rollback(session)
                self._restore_projection(snapshot)
                raise

        key = self._projection_key(header, canvas_id)
        self.canvases[key] = self._document_from_row(header)
        revisions = self.revisions[key]
        if not any(item.revision_id == revision.revision_id for item in revisions):
            revisions.append(revision)
            revisions.sort(key=lambda item: item.revision)
        if event is not None:
            events = self.events_by_canvas[key]
            if not any(item.event_id == event.event_id for item in events):
                events.append(event)
                events.sort(key=lambda item: item.sequence)
        return _copy(revision)

    async def _reconcile_canvas_bindings(
        self,
        scope: ScopeContext,
        *,
        canvas_id: str | None = None,
        run_id: str | None = None,
        job_id: str | None = None,
    ) -> list[CanvasEvent]:
        """Reconcile durable Run outputs one Canvas per transaction.

        Candidate discovery happens after the Canvas header lock and always
        starts from the latest immutable graph.  A candidate is appended by
        stable ``(source_type, source_id, source_checksum)`` identity only;
        current output/adoption is never changed implicitly.  Stale evidence
        is recomputed before the single system revision/event is staged.
        """

        self._require_write(scope)
        scope_key = _scope_key(scope)
        canvas_cls, revision_cls, _layout_cls, _action_cls, event_cls = self._orm_classes()
        if any(item is None for item in (canvas_cls, revision_cls, event_cls)):
            raise CanvasError("Canvas ORM tables are not configured")
        if canvas_id is not None:
            canvas_ids = [canvas_id]
            await self._hydrate(scope)
        elif run_id is not None or job_id is not None:
            canvas_ids = await self._list_canvas_ids_for_linkage(
                scope, canvas_cls, revision_cls, _action_cls, run_id=run_id, job_id=job_id
            )
        else:
            # Do not enumerate the process-local projection.  A long-lived
            # worker may have hydrated before an API-created Canvas exists.
            canvas_ids = await self._list_canvas_ids_for_reconcile(scope, canvas_cls)
            await self._hydrate(scope)
        if not canvas_ids:
            return []
        result: list[CanvasEvent] = []
        explicit_target = canvas_id is not None

        for target_canvas_id in canvas_ids:
            async with self.session_factory() as session:
                try:
                    try:
                        header = await self._lock_header(session, scope, target_canvas_id, canvas_cls)
                    except CanvasNotFound:
                        await self._rollback(session)
                        if explicit_target:
                            raise
                        # Broad maintenance enumeration races harmlessly with
                        # a concurrent hard delete. One disappeared target
                        # must not block later public Canvases.
                        continue
                    if getattr(header, "status", None) == "archived":
                        await session.commit()
                        continue
                    try:
                        _document, current = await self._semantic_snapshot_from_header(
                            session, scope, header, revision_cls
                        )
                    except _InternalCanvasNotFound:
                        if explicit_target:
                            raise
                        await session.rollback()
                        continue
                    if internal_canvas_marker(current.graph) is not None:
                        if explicit_target:
                            raise CanvasNotFound("Canvas not found")
                        await session.commit()
                        # Sequence/Scenario rows intentionally share Canvas
                        # storage but are not reconciliation targets.
                        continue

                    # Older dispatch adapters may not return a structured
                    # receipt that ``_apply_action`` can pin onto the node.
                    # Recover any explicit run/job identity from the durable
                    # action request/result while holding the same Canvas
                    # lock; never infer a target from an unscoped queue scan.
                    action_linkage: dict[str, set[str]] = defaultdict(set)
                    action_rows = await self._read_canvas_actions_for_reconcile(session, scope, _action_cls, target_canvas_id) if _action_cls is not None else []
                    action_receipts: list[CanvasAction] = []
                    for action_row in action_rows:
                        action = self._action_from_row(action_row)
                        action_receipts.append(action)
                        if action.action_type not in {"generate_node", "regenerate_node"}:
                            continue
                        action_payload = action.request.get("payload") if isinstance(action.request, Mapping) else None
                        node_ref = action_payload.get("node_id") if isinstance(action_payload, Mapping) else None
                        if not isinstance(node_ref, str):
                            node_ref = action.request.get("node_id") if isinstance(action.request, Mapping) else None
                        if not isinstance(node_ref, str):
                            continue
                        # Actions are read in creation order; retain only the
                        # latest generation receipt for this node.  Historical
                        # runs/outputs must not remain active reconciliation
                        # targets after a regenerate action.
                        action_linkage[node_ref] = set(_dispatch_linkage(action.request).values())
                        action_linkage[node_ref].update(_dispatch_linkage(action.result_json).values())

                    candidate_nodes: dict[str, tuple[CanvasSourceBinding, ...]] = {}
                    candidate_status: dict[str, CanvasNodeStatus] = {}
                    node_updates: dict[str, dict[str, Any]] = {}
                    terminal_nodes: dict[str, str] = {}
                    reconciled_nodes: set[str] = set()
                    for node in current.graph.nodes:
                        if run_id is None and job_id is None:
                            continue
                        terminal_recovery = _branch_terminal_recovery_matches(
                            node,
                            run_id=run_id,
                            job_id=job_id,
                        )
                        if node.status not in {"queued", "running"} and not terminal_recovery:
                            continue
                        declared_linkage = _node_declared_linkage(node)
                        declared_linkage.update(action_linkage.get(node.node_id, ()))
                        # A completion notification is scoped to the exact
                        # dispatch lineage.  Nodes without an explicit
                        # server-issued Run/job identity are not safe
                        # reconciliation targets (otherwise one result could
                        # fan out to every queued node in the Canvas).
                        if not declared_linkage or not declared_linkage.intersection({run_id, job_id}):
                            continue
                        if _branch_node(node):
                            receipt = _generation_action_receipt(
                                action_receipts,
                                scope=scope,
                                canvas_id=target_canvas_id,
                                node_id=node.node_id,
                            )
                            if receipt is None:
                                # A branch requires an explicit generation
                                # action receipt.  The node's payload alone is
                                # not an authority for promoting a Run.
                                continue
                            if not await _validate_branch_reconcile_pin(
                                self,
                                scope,
                                node,
                                current.graph.nodes,
                                current.graph.edges,
                            ):
                                continue
                            outcome = await _resolve_branch_reconcile_outcome(
                                self,
                                scope,
                                node,
                                run_id=run_id,
                                job_id=job_id,
                                receipt=receipt,
                            )
                            if outcome is None:
                                continue
                            outcome_status, binding = outcome
                            reconciled_nodes.add(node.node_id)
                            if outcome_status in _BRANCH_TERMINAL_STATUSES:
                                terminal_run_id = receipt.get("run_id") or run_id
                                if (
                                    node.status == "failed"
                                    and node.payload.get(_BRANCH_TERMINAL_STATUS_KEY) == outcome_status
                                    and node.payload.get(_BRANCH_TERMINAL_RUN_ID_KEY) == terminal_run_id
                                ):
                                    # The same terminal notification is
                                    # idempotent.  A failed branch is reopened
                                    # only by a later successful observation of
                                    # this exact Run.
                                    reconciled_nodes.discard(node.node_id)
                                    continue
                                terminal_payload = dict(node.payload)
                                terminal_payload[_BRANCH_TERMINAL_STATUS_KEY] = outcome_status
                                terminal_payload[_BRANCH_TERMINAL_RUN_ID_KEY] = terminal_run_id
                                node_updates[node.node_id] = {
                                    "status": "failed",
                                    "stale_inputs": (),
                                    "payload": terminal_payload,
                                }
                                terminal_nodes[node.node_id] = outcome_status
                                continue
                            if binding is None:
                                continue
                            identity = (binding.source_type, binding.source_id, binding.source_checksum)
                            clean_payload = _clear_branch_terminal_metadata(node.payload)
                            existing = {
                                (item.source_type, item.source_id, item.source_checksum)
                                for item in node.candidates
                            }
                            review_gate = bool(
                                node.payload.get("review_gate")
                                or node.payload.get("requires_review")
                                or node.payload.get("review_required")
                                or node.payload.get("review")
                            )
                            # The first successful result of a branch is the
                            # one deliberate auto-adoption path.  Once the
                            # child already has an output, later Generate/
                            # Regenerate results retain generic candidate
                            # semantics and require explicit adoption.
                            if node.current_output is None and not node.candidates and not review_gate:
                                node_updates[node.node_id] = {
                                    "current_output": binding,
                                    "candidates": (),
                                    "status": "ready",
                                    "stale_inputs": (),
                                    "payload": clean_payload,
                                }
                                continue
                            if node.current_output is not None and (
                                node.current_output.source_type,
                                node.current_output.source_id,
                                node.current_output.source_checksum,
                            ) == identity:
                                if terminal_recovery:
                                    node_updates[node.node_id] = {
                                        "status": "review" if review_gate else "ready",
                                        "stale_inputs": (),
                                        "payload": clean_payload,
                                    }
                                    continue
                                continue
                            if identity in existing:
                                if terminal_recovery:
                                    node_updates[node.node_id] = {
                                        "status": "review" if review_gate else "ready",
                                        "stale_inputs": (),
                                        "payload": clean_payload,
                                    }
                                    continue
                                continue
                            next_candidates = (*node.candidates, binding)
                            node_updates[node.node_id] = {
                                "candidates": next_candidates,
                                "status": "review" if review_gate else "ready",
                                "payload": clean_payload,
                            }
                            candidate_nodes[node.node_id] = next_candidates
                            candidate_status[node.node_id] = "review" if review_gate else "ready"
                            continue
                        binding = await _resolve_reconcile_binding(self, scope, node, run_id=run_id, job_id=job_id)
                        if binding is None:
                            continue
                        identity = (binding.source_type, binding.source_id, binding.source_checksum)
                        existing = {(item.source_type, item.source_id, item.source_checksum) for item in node.candidates}
                        if identity in existing:
                            continue
                        candidate_nodes[node.node_id] = (*node.candidates, binding)
                        review_gate = bool(
                            node.payload.get("review_gate")
                            or node.payload.get("requires_review")
                            or node.payload.get("review_required")
                            or node.payload.get("review")
                        )
                        candidate_status[node.node_id] = "review" if review_gate else "ready"

                    updated_nodes = [
                        node.model_copy(update=node_updates[node.node_id])
                        if node.node_id in node_updates
                        else node.model_copy(
                            update={"candidates": candidate_nodes[node.node_id], "status": candidate_status[node.node_id]}
                        )
                        if node.node_id in candidate_nodes
                        else node
                        for node in current.graph.nodes
                    ]
                    candidate_graph = CanvasGraph(
                        nodes=tuple(updated_nodes),
                        edges=current.graph.edges,
                        groups=current.graph.groups,
                    )
                    graph = self.recompute_stale_graph(candidate_graph)
                    if graph == current.graph:
                        await session.commit()
                        continue

                    event_payload: dict[str, Any] = {
                        "node_ids": sorted(set(candidate_nodes) | set(node_updates)),
                        "run_id": run_id,
                        "job_id": job_id,
                    }
                    if reconciled_nodes:
                        event_payload["reconciled_node_ids"] = sorted(reconciled_nodes)
                    if terminal_nodes:
                        event_payload["terminal_statuses"] = dict(sorted(terminal_nodes.items()))
                    if candidate_nodes or terminal_nodes or reconciled_nodes:
                        event_type = "canvas.binding.reconciled"
                        summary = ("reconcile_binding",)
                    else:
                        event_type = "canvas.stale.recomputed"
                        summary = ("recompute_stale",)
                        event_payload["reason"] = "stale_propagation"
                    revision, event = await self._stage_system_revision_tx(
                        session,
                        scope,
                        header,
                        current,
                        graph,
                        event_type=event_type,
                        change_summary=summary,
                        event_payload=event_payload,
                        revision_cls=revision_cls,
                        event_cls=event_cls,
                    )
                    await session.commit()
                except BaseException:
                    await self._rollback(session)
                    raise

            # Only now, after commit, make this transaction visible through
            # the process-local projection.
            # A targeted worker may never have hydrated this scope.  Do not
            # seed a partial cache: a later full hydration would append the
            # same revision/event again.  Durable rows remain authoritative.
            if scope_key in self._hydrated_scopes:
                self._record_system_projection(header, revision, event)
            result.append(_copy(event))
        return result

    async def execute_action(self, scope: ScopeContext, canvas_id: str, request: CanvasActionRequest | Mapping[str, Any] | None = None, **kwargs: Any) -> CanvasActionResult:
        await self._hydrate(scope)
        return await super().execute_action(scope, canvas_id, request, **kwargs)

    async def mutate(self, scope: ScopeContext, canvas_id: str, request: CanvasActionRequest | Mapping[str, Any] | None = None, **kwargs: Any) -> CanvasRevision:
        await self._hydrate(scope)
        return (await super().execute_action(scope, canvas_id, request, **kwargs)).revision

    @staticmethod
    def _document_from_row(row: Any) -> CanvasDocument:
        try:
            return CanvasDocument(canvas_id=row.id, principal_id=row.principal_id, workspace_id=row.workspace_id, project_id=row.project_id,
                                  title=row.title, brief=getattr(row, "brief", ""), current_revision_id=getattr(row, "current_revision_id", None),
                                  current_revision_checksum=getattr(row, "current_revision_checksum", None), status=getattr(row, "status", "active"),
                                  created_at=getattr(row, "created_at", _now()), updated_at=getattr(row, "updated_at", _now()))
        except Exception as exc:
            raise CanvasRevisionIntegrityError("persisted Canvas document is invalid") from exc

    @staticmethod
    def _row_graph_payload(row: Any) -> Any:
        value = getattr(row, "graph_json", getattr(row, "graph", {}))
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (TypeError, ValueError) as exc:
                raise CanvasRevisionIntegrityError("persisted Canvas revision graph is invalid") from exc
        return value

    @classmethod
    def _revision_from_row(cls, row: Any) -> CanvasRevision:
        try:
            graph_json = cls._row_graph_payload(row)
            graph = graph_json if isinstance(graph_json, CanvasGraph) else CanvasGraph.model_validate(graph_json)
            stored_checksum = getattr(row, "checksum", None)
            canonical_checksum = canonical_canvas_checksum(row.canvas_id, getattr(row, "parent_revision_id", None), graph)
            if stored_checksum != canonical_checksum:
                raise CanvasRevisionIntegrityError("Canvas revision checksum is not canonical")
            return CanvasRevision(revision_id=row.id, canvas_id=row.canvas_id, principal_id=row.principal_id, workspace_id=row.workspace_id,
                                  project_id=row.project_id, revision=int(row.revision), parent_revision_id=getattr(row, "parent_revision_id", None),
                                  graph=graph, change_summary=tuple(getattr(row, "change_summary_json", getattr(row, "change_summary", ())) or ()),
                                  checksum=canonical_checksum, created_by=getattr(row, "created_by", "system"), created_at=getattr(row, "created_at", _now()))
        except CanvasRevisionIntegrityError:
            raise
        except Exception as exc:
            raise CanvasRevisionIntegrityError("persisted Canvas revision is invalid") from exc

    @staticmethod
    def _layout_from_row(row: Any) -> CanvasLayout:
        value = getattr(row, "layout_json", getattr(row, "layout", {})) or {}
        return CanvasLayout(canvas_id=row.canvas_id, revision=int(getattr(row, "layout_revision", getattr(row, "revision", 1))),
                            nodes=value.get("nodes", {}), groups=value.get("groups", {}), viewport=value.get("viewport", {}),
                            updated_at=getattr(row, "updated_at", _now()))

    @staticmethod
    def _action_from_row(row: Any) -> CanvasAction:
        return CanvasAction(action_id=row.id, canvas_id=row.canvas_id, principal_id=row.principal_id,
                            workspace_id=row.workspace_id, project_id=row.project_id, actor_type=getattr(row, "actor_type", "system"),
                            action_type=getattr(row, "action_type", "add_node"), request=getattr(row, "request_json", {}) or {},
                            request_digest=row.request_digest, base_revision_id=getattr(row, "base_revision_id", None) or opaque_id("cvr"),
                            base_revision_checksum=getattr(row, "base_revision_checksum", None) or "0" * 64,
                            result_revision_id=getattr(row, "result_revision_id", None), result_json=getattr(row, "result_json", None),
                            status=getattr(row, "status", "succeeded"), idempotency_key=row.idempotency_key,
                            error_code=getattr(row, "error_code", None), created_at=getattr(row, "created_at", _now()), completed_at=getattr(row, "completed_at", None))

    @staticmethod
    def _event_from_row(row: Any) -> CanvasEvent:
        return CanvasEvent(event_id=row.id, canvas_id=row.canvas_id, action_id=getattr(row, "action_id", None), node_id=getattr(row, "node_id", None),
                           principal_id=row.principal_id, workspace_id=row.workspace_id, project_id=row.project_id, sequence=int(row.sequence),
                           event_type=row.event_type, payload=getattr(row, "payload_json", {}) or {}, created_at=getattr(row, "created_at", _now()))

    async def _persist_canvas(self, scope: ScopeContext, canvas_id: str, *, revision: CanvasRevision | None = None,
                              action: CanvasAction | None = None, event: CanvasEvent | None = None) -> None:
        if self.session_factory is None:
            return
        try:
            from . import models
            canvas_cls = next((getattr(models, name, None) for name in ("CanvasRecord", "Canvas") if getattr(models, name, None) is not None), None)
            revision_cls = next((getattr(models, name, None) for name in ("CanvasRevisionRecord", "CanvasRevision") if getattr(models, name, None) is not None), None)
            action_cls = next((getattr(models, name, None) for name in ("CanvasActionRecord", "CanvasAction") if getattr(models, name, None) is not None), None)
            event_cls = next((getattr(models, name, None) for name in ("CanvasEventRecord", "CanvasEvent") if getattr(models, name, None) is not None), None)
            key = self._resolve_key(scope, canvas_id)
            document = self.canvases[key]
            async with self.session_factory() as session:
                canvas_row: Any | None = None
                if canvas_cls is not None:
                    existing = None
                    scalar = getattr(session, "scalar", None)
                    if scalar is not None:
                        try:
                            from sqlalchemy import select
                            existing = await scalar(select(canvas_cls).where(canvas_cls.id == document.canvas_id,
                                                                             canvas_cls.workspace_id == document.workspace_id,
                                                                             canvas_cls.project_id == document.project_id).with_for_update())
                        except Exception:
                            existing = None
                    if existing is None:
                        getter = getattr(session, "get", None)
                        if getter is not None:
                            try:
                                existing = await getter(canvas_cls, document.canvas_id)
                            except Exception:
                                existing = None
                    if existing is None:
                        # ``canvases.current_revision_id`` points back to the
                        # immutable revision table.  Insert the new header with
                        # a null pointer and flush it first; otherwise an
                        # immediate PostgreSQL FK checks a revision row that
                        # cannot exist until its parent Canvas has been stored.
                        canvas_row = canvas_cls(id=document.canvas_id, principal_id=document.principal_id, workspace_id=document.workspace_id, project_id=document.project_id,
                                                title=document.title, brief=document.brief, status=document.status, current_revision_id=None,
                                                current_revision_checksum=None, created_at=document.created_at, updated_at=document.updated_at)
                        session.add(canvas_row)
                        flush = getattr(session, "flush", None)
                        if callable(flush):
                            await _maybe_await(flush())
                    else:
                        canvas_row = existing
                        existing.title = document.title
                        existing.brief = document.brief
                        existing.status = document.status
                        existing.updated_at = document.updated_at
                if revision is not None and revision_cls is not None:
                    existing_revision = None
                    scalar = getattr(session, "scalar", None)
                    if scalar is not None:
                        try:
                            from sqlalchemy import select
                            existing_revision = await scalar(select(revision_cls).where(revision_cls.id == revision.revision_id))
                        except Exception:
                            existing_revision = None
                    if existing_revision is None:
                        session.add(revision_cls(id=revision.revision_id, canvas_id=revision.canvas_id, principal_id=revision.principal_id, workspace_id=revision.workspace_id,
                                                 project_id=revision.project_id, revision=revision.revision, parent_revision_id=revision.parent_revision_id,
                                                 graph_json=revision.graph.model_dump(mode="json"), change_summary_json=list(revision.change_summary), checksum=revision.checksum,
                                                 created_by=revision.created_by, immutable=True, created_at=revision.created_at))
                    # Materialize the immutable target before advancing the
                    # mutable header pointer.  This ordering is required for
                    # both initial create and later revisions because no ORM
                    # relationship exists from the scalar pointer column.
                    flush = getattr(session, "flush", None)
                    if callable(flush):
                        await _maybe_await(flush())
                    if canvas_row is not None:
                        canvas_row.current_revision_id = document.current_revision_id
                        canvas_row.current_revision_checksum = document.current_revision_checksum
                if action is not None and action_cls is not None:
                    existing_action = None
                    scalar = getattr(session, "scalar", None)
                    if scalar is not None:
                        try:
                            from sqlalchemy import select
                            existing_action = await scalar(select(action_cls).where(action_cls.id == action.action_id))
                        except Exception:
                            existing_action = None
                    if existing_action is None:
                        session.add(action_cls(id=action.action_id, canvas_id=action.canvas_id, principal_id=action.principal_id, workspace_id=action.workspace_id,
                                               project_id=action.project_id, actor_type=action.actor_type, action_type=action.action_type, request_json=action.request,
                                               request_digest=action.request_digest, base_revision_id=action.base_revision_id, base_revision_checksum=action.base_revision_checksum,
                                               result_revision_id=action.result_revision_id, result_json=action.result_json, status=action.status.value,
                                               idempotency_key=action.idempotency_key, error_code=action.error_code, created_at=action.created_at, completed_at=action.completed_at))
                        flush = getattr(session, "flush", None)
                        if callable(flush):
                            await _maybe_await(flush())
                if event is not None and event_cls is not None:
                    existing_event = None
                    scalar = getattr(session, "scalar", None)
                    if scalar is not None:
                        try:
                            from sqlalchemy import select
                            existing_event = await scalar(select(event_cls).where(event_cls.id == event.event_id))
                        except Exception:
                            existing_event = None
                    if existing_event is None:
                        session.add(event_cls(id=event.event_id, canvas_id=event.canvas_id, action_id=event.action_id, node_id=event.node_id,
                                              principal_id=event.principal_id, workspace_id=event.workspace_id, project_id=event.project_id, sequence=event.sequence,
                                              event_type=event.event_type, payload_json=event.payload, created_at=event.created_at))
                await session.commit()
        except Exception:
            # ``session_factory=None`` is the explicit fake mode.  A
            # configured production session must fail closed: returning a
            # successful in-memory mutation after a database error would
            # violate the durable Canvas contract.
            if self.session_factory is None:
                return
            raise

    async def _persist_layout(self, scope: ScopeContext, layout: CanvasLayout) -> None:
        try:
            from . import models
            cls = next((getattr(models, name, None) for name in ("CanvasLayoutRecord", "CanvasLayout") if getattr(models, name, None) is not None), None)
            if cls is None:
                return
            async with self.session_factory() as session:
                existing = None
                scalar = getattr(session, "scalar", None)
                if scalar is not None:
                    try:
                        from sqlalchemy import select
                        existing = await scalar(select(cls).where(cls.canvas_id == layout.canvas_id,
                                                                   cls.workspace_id == scope.workspace_id,
                                                                   cls.project_id == scope.project_id).with_for_update())
                    except Exception:
                        existing = None
                if existing is None:
                    getter = getattr(session, "get", None)
                    if getter is not None:
                        try:
                            existing = await getter(cls, layout.canvas_id)
                        except Exception:
                            existing = None
                if existing is None:
                    session.add(cls(canvas_id=layout.canvas_id, principal_id=scope.principal_id, workspace_id=scope.workspace_id, project_id=scope.project_id,
                                    layout_revision=layout.revision, layout_json=layout.model_dump(mode="json"), updated_at=layout.updated_at))
                else:
                    existing.principal_id = scope.principal_id
                    existing.workspace_id = scope.workspace_id
                    existing.project_id = scope.project_id
                    existing.layout_revision = layout.revision
                    existing.layout_json = layout.model_dump(mode="json")
                    existing.updated_at = layout.updated_at
                await session.commit()
        except Exception:
            if self.session_factory is None:
                return
            raise


async def reconcile_canvas_bindings(scope: ScopeContext, *, canvas_id: str | None = None, run_id: str | None = None,
                                    job_id: str | None = None, store: CanvasStore | None = None) -> list[CanvasEvent]:
    """Reconcile existing durable job results as candidates, never auto-adopt.

    The Canvas does not own a second execution queue.  A caller therefore
    supplies the existing source resolver through ``CanvasStore``.  Resolver
    implementations in the repository have evolved a few compatible call
    shapes, so this boundary deliberately accepts the common forms and then
    normalises the returned binding.  A result is appended to an immutable
    system revision; the current output is never replaced implicitly.
    """

    if store is None:
        return []
    # PostgreSQL owns the transaction boundary.  Do not build a graph from a
    # process-local snapshot and then call a generic persistence helper: that
    # path could clobber a concurrent semantic action.  The durable adapter
    # locks and re-reads each Canvas independently below.
    if isinstance(store, PostgresCanvasStore) and store.session_factory is not None:
        return await store._reconcile_canvas_bindings(scope, canvas_id=canvas_id, run_id=run_id, job_id=job_id)
    if canvas_id is not None:
        hydrations = [await store.get_hydration(scope, canvas_id)]
    else:
        documents = await store.list_canvases(scope)
        hydrations = [await store.get_hydration(scope, document.canvas_id) for document in documents]
    result: list[CanvasEvent] = []
    for document, revision, _layout in hydrations:
        action_linkage: dict[str, set[str]] = defaultdict(set)
        action_receipts: list[CanvasAction] = []
        for action in store.actions.values():
            if action.canvas_id != document.canvas_id or action.action_type not in {"generate_node", "regenerate_node"}:
                continue
            action_receipts.append(action)
            action_payload = action.request.get("payload") if isinstance(action.request, Mapping) else None
            node_ref = action_payload.get("node_id") if isinstance(action_payload, Mapping) else None
            if not isinstance(node_ref, str):
                node_ref = action.request.get("node_id") if isinstance(action.request, Mapping) else None
            if isinstance(node_ref, str):
                action_linkage[node_ref] = set(_dispatch_linkage(action.request).values())
                action_linkage[node_ref].update(_dispatch_linkage(action.result_json).values())
        candidate_nodes: dict[str, tuple[CanvasSourceBinding, ...]] = {}
        candidate_status: dict[str, CanvasNodeStatus] = {}
        node_updates: dict[str, dict[str, Any]] = {}
        terminal_nodes: dict[str, str] = {}
        reconciled_nodes: set[str] = set()
        for node in revision.graph.nodes:
            if run_id is None and job_id is None:
                continue
            terminal_recovery = _branch_terminal_recovery_matches(
                node,
                run_id=run_id,
                job_id=job_id,
            )
            if node.status not in {"queued", "running"} and not terminal_recovery:
                continue
            declared_linkage = _node_declared_linkage(node)
            declared_linkage.update(action_linkage.get(node.node_id, ()))
            if not declared_linkage or not declared_linkage.intersection({run_id, job_id}):
                continue
            if _branch_node(node):
                receipt = _generation_action_receipt(
                    action_receipts,
                    scope=scope,
                    canvas_id=document.canvas_id,
                    node_id=node.node_id,
                )
                if receipt is None:
                    continue
                if not await _validate_branch_reconcile_pin(
                    store,
                    scope,
                    node,
                    revision.graph.nodes,
                    revision.graph.edges,
                ):
                    continue
                outcome = await _resolve_branch_reconcile_outcome(
                    store,
                    scope,
                    node,
                    run_id=run_id,
                    job_id=job_id,
                    receipt=receipt,
                )
                if outcome is None:
                    continue
                outcome_status, binding = outcome
                reconciled_nodes.add(node.node_id)
                if outcome_status in _BRANCH_TERMINAL_STATUSES:
                    terminal_run_id = receipt.get("run_id") or run_id
                    if (
                        node.status == "failed"
                        and node.payload.get(_BRANCH_TERMINAL_STATUS_KEY) == outcome_status
                        and node.payload.get(_BRANCH_TERMINAL_RUN_ID_KEY) == terminal_run_id
                    ):
                        # The same terminal notification is idempotent.  A
                        # failed branch is reopened only by a later successful
                        # observation of this exact Run.
                        reconciled_nodes.discard(node.node_id)
                        continue
                    terminal_payload = dict(node.payload)
                    terminal_payload[_BRANCH_TERMINAL_STATUS_KEY] = outcome_status
                    terminal_payload[_BRANCH_TERMINAL_RUN_ID_KEY] = terminal_run_id
                    node_updates[node.node_id] = {
                        "status": "failed",
                        "stale_inputs": (),
                        "payload": terminal_payload,
                    }
                    terminal_nodes[node.node_id] = outcome_status
                    continue
                if binding is None:
                    continue
                identity = (binding.source_type, binding.source_id, binding.source_checksum)
                clean_payload = _clear_branch_terminal_metadata(node.payload)
                existing = {
                    (item.source_type, item.source_id, item.source_checksum)
                    for item in node.candidates
                }
                review_gate = bool(
                    node.payload.get("review_gate")
                    or node.payload.get("requires_review")
                    or node.payload.get("review_required")
                    or node.payload.get("review")
                )
                if node.current_output is None and not node.candidates and not review_gate:
                    node_updates[node.node_id] = {
                        "current_output": binding,
                        "candidates": (),
                        "status": "ready",
                        "stale_inputs": (),
                        "payload": clean_payload,
                    }
                    continue
                if node.current_output is not None and (
                    node.current_output.source_type,
                    node.current_output.source_id,
                    node.current_output.source_checksum,
                ) == identity:
                    if terminal_recovery:
                        node_updates[node.node_id] = {
                            "status": "review" if review_gate else "ready",
                            "stale_inputs": (),
                            "payload": clean_payload,
                        }
                        continue
                    continue
                if identity in existing:
                    if terminal_recovery:
                        node_updates[node.node_id] = {
                            "status": "review" if review_gate else "ready",
                            "stale_inputs": (),
                            "payload": clean_payload,
                        }
                        continue
                    continue
                next_candidates = (*node.candidates, binding)
                node_updates[node.node_id] = {
                    "candidates": next_candidates,
                    "status": "review" if review_gate else "ready",
                    "payload": clean_payload,
                }
                candidate_nodes[node.node_id] = next_candidates
                candidate_status[node.node_id] = "review" if review_gate else "ready"
                continue
            binding = await _resolve_reconcile_binding(store, scope, node, run_id=run_id, job_id=job_id)
            if binding is None:
                # A reconciliation call may be a notification that arrives
                # before the durable result row is visible.  Keep the event
                # useful for recovery, but do not manufacture a candidate.
                event = store._append_event(
                    scope,
                    document.canvas_id,
                    "canvas.binding.reconciled",
                    {"node_id": node.node_id, "run_id": run_id, "job_id": job_id, "pending": True},
                    node_id=node.node_id,
                )
                result.append(event)
                continue
            existing = {(item.source_type, item.source_id, item.source_checksum) for item in node.candidates}
            if (binding.source_type, binding.source_id, binding.source_checksum) in existing:
                continue
            candidate_nodes[node.node_id] = (*node.candidates, binding)
            # A review-gated node must stop at the review checkpoint.  For a
            # normal node, ``ready`` means a candidate exists while preserving
            # the old current output and its execution lineage.
            review_gate = bool(
                node.payload.get("review_gate")
                or node.payload.get("requires_review")
                or node.payload.get("review_required")
                or node.payload.get("review")
            )
            candidate_status[node.node_id] = "review" if review_gate else "ready"
        if not candidate_nodes and not node_updates:
            continue
        updated_nodes = [
            node.model_copy(update=node_updates[node.node_id])
            if node.node_id in node_updates
            else node.model_copy(update={"candidates": candidate_nodes[node.node_id], "status": candidate_status[node.node_id]})
            if node.node_id in candidate_nodes
            else node
            for node in revision.graph.nodes
        ]
        graph = CanvasGraph(nodes=tuple(updated_nodes), edges=revision.graph.edges, groups=revision.graph.groups)
        async with store._lock:
            # Re-read the current pointer inside the process lock.  Another
            # semantic mutation may have won while the resolver was running.
            key = store._resolve_key(scope, document.canvas_id)
            current_document = store.canvases.get(key)
            current_revision_id = getattr(current_document, "current_revision_id", None)
            latest = next(
                (item for item in store.revisions.get(key, ()) if item.revision_id == current_revision_id),
                None,
            )
            if latest is None:
                raise CanvasRevisionIntegrityError("Canvas current revision is missing")
            if latest.revision_id != revision.revision_id:
                continue
            created_at = _now()
            next_revision = CanvasRevision(
                revision_id=opaque_id("cvr"),
                canvas_id=document.canvas_id,
                principal_id=document.principal_id,
                workspace_id=document.workspace_id,
                project_id=document.project_id,
                revision=revision.revision + 1,
                parent_revision_id=revision.revision_id,
                graph=graph,
                change_summary=("reconcile_binding",),
                checksum=canonical_canvas_checksum(document.canvas_id, revision.revision_id, graph),
                created_by="system",
                created_at=created_at,
            )
            store.revisions[key].append(next_revision)
            store.canvases[key] = document.model_copy(
                update={
                    "current_revision_id": next_revision.revision_id,
                    "current_revision_checksum": next_revision.checksum,
                    "updated_at": created_at,
                }
            )
            event = store._append_event(
                scope,
                document.canvas_id,
                "canvas.binding.reconciled",
                {
                    "revision_id": next_revision.revision_id,
                    "node_ids": sorted(set(candidate_nodes) | set(node_updates)),
                    "run_id": run_id,
                    "job_id": job_id,
                    "reconciled_node_ids": sorted(reconciled_nodes),
                    **({"terminal_statuses": dict(sorted(terminal_nodes.items()))} if terminal_nodes else {}),
                },
            )
            result.append(event)
    return result


async def _validate_branch_reconcile_pin(
    store: CanvasStore,
    scope: ScopeContext,
    node: CanvasNode,
    nodes: list[CanvasNode] | tuple[CanvasNode, ...],
    edges: list[CanvasEdge] | tuple[CanvasEdge, ...],
) -> bool:
    """Validate the immutable source pin before changing a branch child.

    Branch creation and Generate already perform this check, but terminal
    reconciliation may happen after a process restart or after another
    semantic revision.  Repeating the check protects the recovery path from a
    stale parent output, a partially persisted payload, or a forged edge.
    """

    if not _branch_node(node):
        return False
    payload = node.payload if isinstance(node.payload, Mapping) else {}
    operation = payload.get(_BRANCH_OPERATION_KEY)
    if operation == "video_i2va":
        execution = node.execution
        if node.kind != "video" or execution is None or execution.kind not in {"video", "h3"}:
            return False
        if payload.get("h3_mode") != "I2VA":
            return False
        if not isinstance(execution.workflow_selector_id, str) or not re.fullmatch(
            r"wsl_[A-Za-z0-9_-]{8,160}", execution.workflow_selector_id
        ):
            return False
        if any(
            getattr(execution, field_name) is not None
            for field_name in (
                "workflow_version_id",
                "render_profile_id",
                "provider_id",
                "model_id",
                "h3_mode",
            )
        ):
            return False
        if any(payload.get(field_name) is not None for field_name in ("image_semantics", "input_asset_ids", "attachment_roles")):
            return False
    elif operation in {"inpaint", "ai_edit", "variation", "region_edit"}:
        if node.kind != "image" or node.execution is None or node.execution.kind != "image":
            return False
    else:
        return False
    source_node_id = payload.get(_BRANCH_SOURCE_NODE_ID_KEY)
    if not isinstance(source_node_id, str):
        return False
    branch_edges = [
        edge
        for edge in edges
        if edge.target_node_id == node.node_id and _branch_input_edge(edge)
    ]
    if len(branch_edges) != 1 or branch_edges[0].source_node_id != source_node_id:
        return False
    edge = branch_edges[0]
    source = next((item for item in nodes if item.node_id == source_node_id), None)
    if source is None or source.current_output is None:
        return False
    if source.kind not in {"image", "asset"}:
        return False
    if source.status in _REFERENCE_EDGE_SOURCE_STATUSES or source.stale_inputs:
        return False
    if source.status not in {"ready", "accepted"}:
        return False

    raw_binding = payload.get(_BRANCH_SOURCE_BINDING_KEY)
    if not isinstance(raw_binding, Mapping):
        return False
    try:
        pinned = CanvasSourceBinding.model_validate(raw_binding)
    except (TypeError, ValueError):
        return False
    if _binding_lineage(pinned) != _edge_lineage(edge):
        return False
    # Both the persisted edge and the branch payload must still point to the
    # parent's current adopted output.  This prevents a child generated from
    # an old parent revision from being silently accepted after a replacement.
    if not _edge_matches_binding(edge, source.current_output, strict=True):
        return False

    resolver = getattr(store, "_resolve_reference_binding", None)
    if callable(resolver):
        try:
            live = await resolver(scope, source.current_output)
        except (CanvasError, CanvasNotFound, ScopeViolation, ValueError, KeyError):
            return False
        if not isinstance(live, CanvasSourceBinding) or not _edge_matches_binding(edge, live, strict=True):
            return False

    # Inpaint masks are part of the source checksum contract as well.  A mask
    # that was replaced or quarantined after dispatch must not turn a stale
    # branch into a current output during recovery.
    if operation == "inpaint":
        mask_asset_id = payload.get(_BRANCH_MASK_ASSET_ID_KEY)
        mask_checksum = payload.get(_BRANCH_MASK_CHECKSUM_KEY)
        if not isinstance(mask_asset_id, str) or not isinstance(mask_checksum, str) or not _SHA256.fullmatch(mask_checksum):
            return False
        mask_validator = getattr(store, "_validate_branch_mask", None)
        if callable(mask_validator):
            try:
                _mask_id, live_checksum = await mask_validator(scope, source.current_output, mask_asset_id)
            except (CanvasError, CanvasNotFound, ScopeViolation, ValueError, KeyError):
                return False
            if live_checksum != mask_checksum:
                return False
    elif payload.get(_BRANCH_MASK_ASSET_ID_KEY) is not None or payload.get(_BRANCH_MASK_CHECKSUM_KEY) is not None:
        return False
    return True


async def _resolve_branch_reconcile_outcome(
    store: CanvasStore,
    scope: ScopeContext,
    node: CanvasNode,
    *,
    run_id: str | None,
    job_id: str | None,
    receipt: Mapping[str, Any],
) -> tuple[str, CanvasSourceBinding | None] | None:
    """Resolve a branch's direct active Run and terminal result.

    The generic Canvas reconcile path intentionally accepts provider-specific
    job notifications and produces candidates.  Branch auto-adoption needs a
    stricter witness: a scoped Run row, an explicit generation action receipt,
    and an output binding whose IDs/checksum agree with that Run.  Terminal
    failure states return their exact Run state so the same child can be
    restored without manufacturing a replacement node.
    """

    active = _node_active_dispatch_linkage(node)
    receipt_run_id = receipt.get("run_id") if isinstance(receipt.get("run_id"), str) else None
    active_run_id = active.get("run_id")
    # The active Run must be pinned directly on the child node.  Falling back
    # to a receipt-only ID would make a malformed/partial child susceptible to
    # adopting its parent's Run from ``branch_source_binding``.
    target_run_id = active_run_id
    if not isinstance(target_run_id, str) or not _OPAQUE.fullmatch(target_run_id) or not target_run_id.startswith("run_"):
        return None
    if receipt_run_id is None or not _OPAQUE.fullmatch(receipt_run_id) or active_run_id != receipt_run_id:
        return None
    if run_id is not None and target_run_id != run_id:
        return None
    if run_id is not None and not run_id.startswith("run_"):
        return None
    receipt_job_id = receipt.get("job_id") if isinstance(receipt.get("job_id"), str) else None
    active_job_id = active.get("job_id")
    if active_job_id is not None and receipt_job_id is not None and active_job_id != receipt_job_id:
        return None
    if job_id is not None and (active_job_id or receipt_job_id) not in {None, job_id}:
        return None

    run_store = getattr(store, "run_store", None)
    if run_store is None:
        run_store = getattr(getattr(store, "dispatcher", None), "run_store", None)
    get_run = getattr(run_store, "get_run", None)
    # Branch auto-adoption is deliberately fail-closed when the existing Run
    # store is not available.  A source resolver alone cannot prove that an
    # OutputVersion was produced by this child Run.
    if not callable(get_run):
        return None
    try:
        try:
            run = await _maybe_await(get_run(scope, target_run_id))
        except TypeError:
            run = await _maybe_await(get_run(target_run_id))
    except (CanvasError, CanvasNotFound, ScopeViolation, KeyError, LookupError, ValueError):
        return None
    if run is None:
        return None
    actual_run_id = _mapping_value(run, "run_id", "id")
    if actual_run_id != target_run_id:
        return None
    for field_name in ("workspace_id", "project_id"):
        actual_scope = _mapping_value(run, field_name)
        if not isinstance(actual_scope, str) or actual_scope != str(getattr(scope, field_name)):
            return None
    status = _status_text(_mapping_value(run, "status"))
    if status not in {"succeeded", "completed", "success", "failed", "cancelled", "quarantined"}:
        return None
    if status in {"failed", "cancelled", "quarantined"}:
        return status, None
    expected_output_id = _mapping_value(run, "output_version_id")
    if not isinstance(expected_output_id, str) or not _OPAQUE.fullmatch(expected_output_id) or not expected_output_id.startswith("outv_"):
        return None
    output_asset_ids = _mapping_value(run, "output_asset_ids", default=()) or ()
    if not isinstance(output_asset_ids, (list, tuple, set)) or not output_asset_ids:
        return None
    output_asset_ids = tuple(str(item) for item in output_asset_ids)
    if any(not _OPAQUE.fullmatch(item) or not item.startswith("ast_") for item in output_asset_ids):
        return None
    binding = await _resolve_reconcile_binding(store, scope, node, run_id=target_run_id, job_id=job_id)
    if binding is None:
        return None
    if binding.source_type != "output_version" or binding.source_id != expected_output_id:
        return None
    if binding.run_id != target_run_id or binding.asset_id is None or binding.asset_id not in output_asset_ids:
        return None
    # The canonical output resolver supplies the checksum.  Requiring a
    # well-formed value here prevents an incomplete Run/OutputVersion snapshot
    # from being promoted merely because its IDs look plausible.
    if not isinstance(binding.source_checksum, str) or not _SHA256.fullmatch(binding.source_checksum):
        return None
    run_checksum = _mapping_value(run, "output_checksum", "output_version_checksum")
    if run_checksum is not None and (
        not isinstance(run_checksum, str)
        or not _SHA256.fullmatch(run_checksum)
        or run_checksum != binding.source_checksum
    ):
        return None
    if not await _validate_branch_output_media(store, scope, node, binding):
        return None
    return status, binding


async def _validate_branch_output_media(
    store: CanvasStore,
    scope: ScopeContext,
    node: CanvasNode,
    binding: CanvasSourceBinding,
) -> bool:
    """Require explicit canonical media evidence for a branch result."""

    expected_media = "video" if node.payload.get(_BRANCH_OPERATION_KEY) == "video_i2va" else "image"
    run_store = getattr(store, "run_store", None)
    if run_store is None:
        run_store = getattr(getattr(store, "dispatcher", None), "run_store", None)
    resolver = getattr(run_store, "resolve_output_version_reference", None)
    if not callable(resolver):
        resolver = getattr(run_store, "resolve_output_version_source", None)
    if not callable(resolver):
        return False
    try:
        try:
            resolved = await _maybe_await(
                resolver(
                    scope,
                    binding.source_id,
                    expected_checksum=binding.source_checksum,
                    expected_media=expected_media,
                )
            )
        except TypeError:
            try:
                resolved = await _maybe_await(
                    resolver(scope, binding.source_id, expected_checksum=binding.source_checksum)
                )
            except TypeError:
                resolved = await _maybe_await(resolver(scope, binding.source_id))
    except (CanvasError, CanvasNotFound, ScopeViolation, KeyError, LookupError, ValueError):
        return False
    if resolved is None:
        return False

    def field(name: str, default: Any = None) -> Any:
        return _mapping_value(resolved, name, default=default)

    if field("output_version_id", field("id")) != binding.source_id:
        return False
    if field("asset_id") != binding.asset_id:
        return False
    if field("run_id") != binding.run_id:
        return False
    checksum = field("checksum", field("source_checksum"))
    if checksum != binding.source_checksum:
        return False
    media = field("media")
    mime_type = field("mime_type")
    # Both values are canonical Asset metadata.  Requiring them explicitly
    # avoids guessing media from an ``outv_`` identifier or from a missing
    # provider field.
    if not isinstance(media, str) or media.strip().lower() != expected_media:
        return False
    if not isinstance(mime_type, str) or not mime_type.strip().lower().startswith(f"{expected_media}/"):
        return False
    state = _status_text(field("state"))
    if state is not None and state not in {"ready", "succeeded"}:
        return False
    for field_name in ("workspace_id", "project_id"):
        actual_scope = field(field_name)
        if actual_scope is not None and actual_scope != str(getattr(scope, field_name)):
            return False
    return True


async def _resolve_generic_run_store_binding(
    store: CanvasStore,
    scope: ScopeContext,
    *,
    run_id: str,
) -> CanvasSourceBinding | None:
    """Resolve a successful Run through an injected existing RunStore.

    ``PostgresCanvasStore`` has a transaction-aware implementation of this
    resolver.  Lightweight InMemory compositions still need the same
    canonical Run → OutputVersion → Asset proof when a RunStore is injected,
    so this compatibility path mirrors the checks without creating another
    media/queue store.
    """

    run_store = getattr(store, "run_store", None)
    if run_store is None:
        run_store = getattr(getattr(store, "dispatcher", None), "run_store", None)
    get_run = getattr(run_store, "get_run", None)
    if not callable(get_run) or not isinstance(run_id, str) or not run_id.startswith("run_"):
        return None
    try:
        try:
            run = await _maybe_await(get_run(scope, run_id))
        except TypeError:
            run = await _maybe_await(get_run(run_id))
    except (CanvasError, CanvasNotFound, ScopeViolation, KeyError, LookupError, ValueError):
        return None
    if run is None:
        return None
    if _mapping_value(run, "run_id", "id") != run_id:
        return None
    for field_name in ("workspace_id", "project_id"):
        actual_scope = _mapping_value(run, field_name)
        if not isinstance(actual_scope, str) or actual_scope != str(getattr(scope, field_name)):
            return None
    if _status_text(_mapping_value(run, "status")) not in {"succeeded", "completed", "success"}:
        return None
    output_version_id = _mapping_value(run, "output_version_id")
    output_asset_ids = _mapping_value(run, "output_asset_ids", default=()) or ()
    if not isinstance(output_version_id, str) or not output_version_id.startswith("outv_"):
        return None
    if not isinstance(output_asset_ids, (list, tuple, set)) or not output_asset_ids:
        return None
    output_asset_ids = tuple(str(item) for item in output_asset_ids)
    resolve_output = getattr(run_store, "resolve_output_version_reference", None)
    if not callable(resolve_output):
        resolve_output = getattr(run_store, "resolve_output_version_source", None)
    if not callable(resolve_output):
        return None
    try:
        try:
            resolved = await _maybe_await(resolve_output(scope, output_version_id))
        except TypeError:
            try:
                resolved = await _maybe_await(resolve_output(scope, output_version_id, expected_checksum=None))
            except TypeError:
                resolved = await _maybe_await(resolve_output(scope, output_version_id))
    except (CanvasError, CanvasNotFound, ScopeViolation, KeyError, LookupError, ValueError):
        return None
    if resolved is None:
        return None
    resolved_id = _mapping_value(resolved, "output_version_id", "id")
    resolved_run_id = _mapping_value(resolved, "run_id")
    asset_id = _mapping_value(resolved, "asset_id")
    checksum = _mapping_value(resolved, "checksum", "source_checksum")
    if resolved_id != output_version_id or resolved_run_id != run_id:
        return None
    if not isinstance(asset_id, str) or not asset_id.startswith("ast_") or asset_id not in output_asset_ids:
        return None
    if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
        return None
    run_checksum = _mapping_value(run, "output_checksum", "output_version_checksum")
    if run_checksum is not None and (
        not isinstance(run_checksum, str)
        or not _SHA256.fullmatch(run_checksum)
        or run_checksum != checksum
    ):
        return None
    for field_name in ("workspace_id", "project_id"):
        actual_scope = _mapping_value(resolved, field_name)
        if actual_scope is not None and actual_scope != str(getattr(scope, field_name)):
            return None
    try:
        return CanvasSourceBinding(
            source_type="output_version",
            source_id=output_version_id,
            source_checksum=checksum,
            run_id=run_id,
            asset_id=asset_id,
            output_version_id=output_version_id,
        )
    except (TypeError, ValueError):
        return None


async def _resolve_reconcile_binding(
    store: CanvasStore,
    scope: ScopeContext,
    node: CanvasNode,
    *,
    run_id: str | None,
    job_id: str | None,
) -> CanvasSourceBinding | None:
    """Ask the injected existing-domain resolver for one output binding."""

    run_store_resolver = getattr(store, "_resolve_run_store_binding", None)
    if callable(run_store_resolver) and getattr(store, "run_store", None) is not None and isinstance(run_id, str) and run_id.startswith("run_"):
        # A Postgres worker notification is authoritative only after the Run
        # and OutputVersion are re-read from the canonical store.  Do not fall
        # through to an unverified worker-provided output hint when this read
        # dependency is configured.
        return await run_store_resolver(scope, node, run_id=run_id, job_id=job_id)
    if isinstance(run_id, str) and run_id.startswith("run_") and getattr(store, "run_store", None) is not None:
        # InMemoryCanvasStore has no transaction-aware override, but an
        # injected RunStore still provides the authoritative Run/OutputVersion
        # boundary.  Do not let a broad source resolver bypass it.
        return await _resolve_generic_run_store_binding(store, scope, run_id=run_id)

    resolver = getattr(store, "source_resolver", None)
    if resolver is None:
        return None
    attempts: tuple[Callable[[], Any], ...] = (
        lambda: resolver(scope, node, run_id=run_id, job_id=job_id),
        lambda: resolver(scope, node, run_id, job_id),
        lambda: resolver(scope, node),
        lambda: resolver(scope, run_id, job_id),
    )
    value: Any = None
    for attempt in attempts:
        try:
            value = await _maybe_await(attempt())
            break
        except TypeError:
            continue
        except (KeyError, ValueError, CanvasNotFound, ScopeViolation):
            return None
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, CanvasSourceBinding):
        return value
    if isinstance(value, Mapping):
        raw = value.get("binding") or value.get("source") or value
        try:
            return raw if isinstance(raw, CanvasSourceBinding) else CanvasSourceBinding.model_validate(raw)
        except (TypeError, ValueError):
            return None
    for attribute in ("binding", "source_binding", "current_output", "output"):
        raw = getattr(value, attribute, None)
        if raw is not None:
            try:
                return raw if isinstance(raw, CanvasSourceBinding) else CanvasSourceBinding.model_validate(raw)
            except (TypeError, ValueError):
                return None
    return None


__all__ = [
    "CanvasAction", "CanvasActionRequest", "CanvasActionResult", "CanvasActionStatus", "CanvasActionType", "CanvasActorType",
    "CanvasAgentActionSpec", "CanvasAgentPlan", "CanvasAgentReviewedActionType", "CanvasBranchSource", "CanvasDocument", "CanvasEdge", "CanvasError", "CanvasEvent", "CanvasExecutionBinding",
    "CanvasExecutionDispatcher", "CanvasGraph", "CanvasGroup", "CanvasGroupLayout", "CanvasLayout", "CanvasNode", "CanvasNodeKind", "CanvasNodeLayout",
    "CanvasNodeStatus", "CanvasNotFound", "CanvasRevision", "CanvasRevisionConflict", "CanvasRevisionIntegrityError", "CanvasSourceBinding", "CanvasBinding", "CanvasStaleInput", "CanvasStore",
    "CanvasViewport", "InMemoryCanvasStore", "PostgresCanvasStore", "canonical_canvas_checksum", "canvas_revision_checksum",
    "internal_canvas_marker", "reconcile_canvas_bindings", "validate_canvas_graph",
]
