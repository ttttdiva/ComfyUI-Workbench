"""Operator contract for a Turbo definition derived from certified native H3.

The caller must resolve ``source`` through ``resolve_official_native_source`` in
its scoped Registry session.  A hash or a browser supplied flag alone is never
certification.  These helpers do not assert that Turbo code is loaded or ready.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from .comfy import comfy_unet_model_id
from .domain import DomainError
from .h3_execution import validate_h3_native_graph
from .h3_turbo import BASE_MODEL_FILENAME, build_h3_turbo_graph
from .workflow import WorkflowDefinitionInput, _assert_immutable_hashes

TURBO_BINDING_KEYS = frozenset({"turbo_mode", "turbo_source_workflow_version_id",
                                "turbo_source_render_profile_id", "turbo_source_graph_hash"})
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{7,160}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def _id(value: object) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _source_graph(source: Any, mode: str) -> dict[str, Any]:
    if mode not in ("T2VA", "I2VA") or getattr(source, "immutable", None) is not True:
        raise ValueError("Turbo requires an immutable native T2VA or I2VA source")
    try:
        _assert_immutable_hashes(source)
    except DomainError as exc:
        raise ValueError("native source hashes do not match") from exc
    graph = getattr(source, "compiled_graph_json", None)
    if not isinstance(graph, Mapping) or validate_h3_native_graph(graph, mode=mode):
        raise ValueError("invalid native source graph")
    source_def = getattr(source, "studio_definition_json", None)
    source_bindings = source_def.get("runtime_bindings", {}) if isinstance(source_def, Mapping) else None
    if not isinstance(source_bindings, Mapping) or source_bindings.get("video_vae_id", "official") != "official" or any(
        str(key).startswith(("pika_", "candidate_", "turbo_", "native_h3_official_")) for key in source_bindings
    ):
        raise ValueError("Turbo source must be the certified official native pipeline")
    candidate = deepcopy(dict(graph))
    condition = next(node for node in candidate.values() if node.get("class_type") == "MiniMaxH3ImageToVideo")
    inputs = condition["inputs"]
    if mode == "I2VA":
        original = inputs.get("first_frame")
        if original is not None and (not isinstance(original, list) or len(original) != 2 or original[1] != 0
                or not isinstance(original[0], str) or original[0] not in candidate
                or candidate[original[0]].get("class_type") != "LoadImage"):
            raise ValueError("invalid native first-frame binding")
        # The registry graph may leave the frame unbound; binder supplies it at execution.
        if "__studio_h3_turbo_contract_frame" in candidate:
            raise ValueError("reserved node id in native source")
        candidate["__studio_h3_turbo_contract_frame"] = {"class_type": "LoadImage", "inputs": {"image": "contract.png"}}
        inputs["first_frame"] = ["__studio_h3_turbo_contract_frame", 0]
    # Checks topology, exclusive pipeline, base model, sampler and AV graph.
    build_h3_turbo_graph(candidate, h3_mode=mode, generation_method="h3_turbo",
                         relay_hires=False, runtime_bindings={})
    return dict(graph)


def build_turbo_definition(*, source: Any, source_render_profile_id: str, mode: str) -> WorkflowDefinitionInput:
    """Build the operator registration payload from an independently certified row.

    Register the resulting definition with the normal immutable Workflow Registry,
    and create a scoped, verified Video/render profile with precisely the mode's
    roles. Runtime readiness still requires a separate trusted runtime receipt.
    """
    graph = _source_graph(source, mode)
    source_id = getattr(source, "id", None)
    source_hash = getattr(source, "compiled_graph_hash", None)
    if not _id(source_id) or not _id(source_render_profile_id) or not isinstance(source_hash, str) or not _SHA.fullmatch(source_hash):
        raise ValueError("invalid certified source identifiers")
    raw = getattr(source, "studio_definition_json", None)
    definition = WorkflowDefinitionInput.model_validate(raw)
    return definition.model_copy(update={
        "name": f"H3 Turbo {mode}",
        "description": "Certified native H3 source for Turbo execution",
        "graph_template": deepcopy(graph),
        "runtime_bindings": {"turbo_mode": mode, "turbo_source_workflow_version_id": source_id,
                             "turbo_source_render_profile_id": source_render_profile_id,
                             "turbo_source_graph_hash": source_hash},
    }, deep=True)


def validate_turbo_registry_contract(*, workflow: Any, source: Any, source_profile: Any, source_render_profile_id: str,
                                     selector_id: str, render_profile_id: str, profile_id: str,
                                     model_id: str, roles: Any) -> dict[str, Any]:
    """Validate Registry rows and issue server-only selector evidence.

    Both rows must be loaded from the same scope, and ``source`` must have been
    resolved with ``resolve_official_native_source``. The caller validates the
    selected profile/render row, capability, selector and scope relationships.
    """
    if getattr(workflow, "immutable", None) is not True:
        raise ValueError("Turbo workflow is not immutable")
    try:
        _assert_immutable_hashes(workflow)
    except DomainError as exc:
        raise ValueError("Turbo workflow hashes do not match") from exc
    definition = getattr(workflow, "studio_definition_json", None)
    bindings = definition.get("runtime_bindings") if isinstance(definition, Mapping) else None
    if not isinstance(bindings, Mapping) or set(bindings) != TURBO_BINDING_KEYS:
        raise ValueError("invalid Turbo definition binding")
    mode = bindings["turbo_mode"]
    graph = _source_graph(source, mode)
    source_hash = getattr(source, "compiled_graph_hash", None)
    workflow_graph = getattr(workflow, "compiled_graph_json", None)
    if (bindings["turbo_source_workflow_version_id"] != getattr(source, "id", None)
            or bindings["turbo_source_render_profile_id"] != source_render_profile_id
            or bindings["turbo_source_graph_hash"] != source_hash
            or getattr(workflow, "compiled_graph_hash", None) != source_hash
            or workflow_graph != graph or definition.get("graph_template") != graph):
        raise ValueError("Turbo workflow differs from its certified native source")
    expected_roles = [] if mode == "T2VA" else ["first_frame"]
    if (source_profile is None or getattr(source_profile, "enabled", None) is not True
            or getattr(source_profile, "verification", None) != "verified"
            or getattr(source_profile, "workflow_version_id", None) != getattr(source, "id", None)
            or getattr(source_profile, "render_profile_id", None) != source_render_profile_id
            or getattr(source_profile, "supported_binding_roles_json", None) != expected_roles
            or model_id not in (getattr(source_profile, "generation_model_ids_json", None) or ())
            or not _id(getattr(source_profile, "id", None))):
        raise ValueError("native source Video profile does not certify mode, model and roles")
    if (not isinstance(roles, (tuple, list)) or list(roles) != expected_roles
            or model_id != comfy_unet_model_id(BASE_MODEL_FILENAME)
            or not all(_id(value) for value in (selector_id, render_profile_id, profile_id,
                                                 source_render_profile_id, getattr(workflow, "id", None)))):
        raise ValueError("Turbo profile, model or roles do not match")
    return {"h3_turbo": True, "h3_mode": mode, "turbo_registry": {
        "mode": mode, "source_workflow_version_id": bindings["turbo_source_workflow_version_id"],
        "source_render_profile_id": source_render_profile_id, "source_video_profile_id": source_profile.id, "source_graph_hash": source_hash,
        "workflow_version_id": workflow.id, "compiled_graph_hash": source_hash, "selector_id": selector_id,
        "render_profile_id": render_profile_id, "profile_id": profile_id,
        "model_id": model_id, "roles": expected_roles}}
