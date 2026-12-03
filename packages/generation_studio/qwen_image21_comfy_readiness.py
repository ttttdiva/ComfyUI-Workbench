"""Read-only readiness contract for the local Qwen-Image-2.1 ComfyUI lane.

Eight immutable workflow definitions (four profiles x t2i / image-edit)
are hashed and registered through the core workflow module.  This module
only reads scoped registry records and compares them against the
server-owned expectations; it never registers, activates, or verifies a
version, and it never promotes a synthetic pass to runtime verified.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .domain import ScopeContext
from .moss_image_readiness import read_version, record_is_ready, refs_from_record
from .qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_EDIT_OPERATION,
    QWEN_IMAGE21_COMFY_OPERATIONS,
    QWEN_IMAGE21_COMFY_PROFILES,
    QWEN_IMAGE21_COMFY_T2I_OPERATION,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_missing_components,
    qwen_image21_comfy_workflow_key,
    resolve_qwen_image21_comfy_profile,
)
from .qwen_image21_comfy_workflows import qwen_image21_comfy_workflow_definition
from .workflow import canonical_json, definition_semantic_payload


class QwenImage21ComfyReadinessError(ValueError):
    """A trusted Qwen-Image-2.1 Comfy registry read failed the enqueue gate."""


def qwen_image21_comfy_definition_id(
    profile: QwenImage21ComfyProfile | str,
    operation: str,
) -> str:
    """Return the in-process registry definition ID for one expectation.

    This matches the ID ``ensure_builtin_qwen_image21_comfy_workflow``
    registers under in a ``WorkflowRegistry``.  Durable registries issue
    their own opaque IDs; readiness matches those records by hash and
    compares the recorded ID through the returned refs instead.
    """

    selected = resolve_qwen_image21_comfy_profile(profile)
    if selected is None:
        raise QwenImage21ComfyReadinessError(
            "unknown Qwen-Image-2.1 Comfy profile"
        )
    if operation not in QWEN_IMAGE21_COMFY_OPERATIONS:
        raise QwenImage21ComfyReadinessError(
            "unknown Qwen-Image-2.1 Comfy operation"
        )
    return f"wfd_{selected.key}_{operation}"


@dataclass(frozen=True)
class QwenImage21ComfyWorkflowExpectation:
    profile_key: str
    operation: str
    definition_id: str
    definition_hash: str
    compiled_graph_hash: str
    workflow_key: str

    @property
    def key(self) -> str:
        return f"{self.profile_key}:{self.operation}"

    @property
    def model_key(self) -> str:
        return self.profile_key

    @property
    def registry_family_key(self) -> str:
        return self.workflow_key


def expectation_for_profile(
    profile: QwenImage21ComfyProfile | str,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
) -> QwenImage21ComfyWorkflowExpectation:
    selected = resolve_qwen_image21_comfy_profile(profile)
    if selected is None:
        raise QwenImage21ComfyReadinessError(
            "unknown Qwen-Image-2.1 Comfy profile"
        )
    if operation not in QWEN_IMAGE21_COMFY_OPERATIONS:
        raise QwenImage21ComfyReadinessError(
            "unknown Qwen-Image-2.1 Comfy operation"
        )
    definition = qwen_image21_comfy_workflow_definition(selected, operation)
    return QwenImage21ComfyWorkflowExpectation(
        profile_key=selected.key,
        operation=operation,
        definition_id=f"wfd_{selected.key}_{operation}",
        definition_hash=hashlib.sha256(
            canonical_json(definition_semantic_payload(definition)).encode()
        ).hexdigest(),
        compiled_graph_hash=hashlib.sha256(
            canonical_json(definition.graph_template).encode()
        ).hexdigest(),
        workflow_key=qwen_image21_comfy_workflow_key(selected, operation),
    )


def _selection_value(selection: Any, name: str) -> Any:
    if isinstance(selection, Mapping):
        return selection.get(name)
    return getattr(selection, name, None)


def expectation_for_selection(
    selection: Any,
    operation: str | None = None,
) -> QwenImage21ComfyWorkflowExpectation | None:
    profile = resolve_qwen_image21_comfy_profile(selection)
    if profile is None:
        return None
    # The original selection.operation is always inspected, even when the
    # caller supplies an explicit override: a known t2i selection may still
    # be overridden to image_edit, but an unknown value (e.g. "video")
    # must never be masked by the override.
    raw_operation = _selection_value(selection, "operation")
    if raw_operation is not None and raw_operation not in QWEN_IMAGE21_COMFY_OPERATIONS:
        raise QwenImage21ComfyReadinessError("unknown Qwen-Image-2.1 Comfy operation")
    if operation is not None:
        # A caller-supplied operation is a formal override: the API decides
        # the mode from reference presence, so a catalog selection may still
        # carry its initial t2i binding while the run is an image edit.
        # The override is trusted here; the registry refs are still checked
        # strictly by validate_refs.
        if operation not in QWEN_IMAGE21_COMFY_OPERATIONS:
            raise QwenImage21ComfyReadinessError("unknown Qwen-Image-2.1 Comfy operation")
        return expectation_for_profile(profile, operation)
    workflow_operation: str | None = None
    workflow = _selection_value(selection, "workflow")
    if workflow is None:
        binding = _selection_value(selection, "workflow_binding")
        if isinstance(binding, Mapping):
            workflow = binding.get("workflow")
    if workflow == profile.workflow_edit:
        workflow_operation = QWEN_IMAGE21_COMFY_EDIT_OPERATION
    elif workflow == profile.workflow:
        workflow_operation = QWEN_IMAGE21_COMFY_T2I_OPERATION
    if (
        raw_operation is not None
        and workflow_operation is not None
        and raw_operation != workflow_operation
    ):
        raise QwenImage21ComfyReadinessError(
            "Qwen-Image-2.1 Comfy operation does not match the selected workflow"
        )
    resolved_operation = raw_operation or workflow_operation or QWEN_IMAGE21_COMFY_T2I_OPERATION
    return expectation_for_profile(profile, resolved_operation)


def all_expectations() -> dict[str, QwenImage21ComfyWorkflowExpectation]:
    result: dict[str, QwenImage21ComfyWorkflowExpectation] = {}
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        for operation in QWEN_IMAGE21_COMFY_OPERATIONS:
            expectation = expectation_for_profile(profile, operation)
            result[expectation.key] = expectation
    return result


def missing_components(
    capabilities: Any,
    selection: Any = None,
    *,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
) -> tuple[str, ...]:
    """Name the missing live components for one Qwen Comfy selection."""

    profile = (
        resolve_qwen_image21_comfy_profile(selection)
        if selection is not None
        else None
    )
    return qwen_image21_comfy_missing_components(
        capabilities, profile, operation=operation
    )


async def read_registered(
    registry: Any,
    scope: ScopeContext | None,
) -> tuple[dict[str, dict[str, Any]] | None, bool]:
    """Read all eight expected hashes with one scoped definition listing."""

    lister = getattr(registry, "list_definitions", None)
    getter = getattr(registry, "get_version", None)
    if not callable(lister) or not callable(getter) or scope is None:
        return None, False
    try:
        rows = lister(scope)
        if inspect.isawaitable(rows):
            rows = await rows
    except Exception:  # noqa: BLE001 - registry adapter errors are availability facts
        return {}, True
    if not isinstance(rows, (list, tuple)):
        return {}, True
    expected = all_expectations()
    by_hash = {item.definition_hash: item for item in expected.values()}
    ready: dict[str, dict[str, Any]] = {}
    matched = False
    for definition in rows:
        if not isinstance(definition, Mapping):
            continue
        for summary in definition.get("versions") or ():
            if not isinstance(summary, Mapping):
                continue
            expectation = by_hash.get(summary.get("definition_hash"))
            version_id = summary.get("workflow_version_id") or summary.get("version_id")
            if expectation is None or not isinstance(version_id, str):
                continue
            matched = True
            record, _ = await read_version(registry, scope, version_id)
            if record is not None and record_is_ready(
                record, expectation, version_id=version_id
            ):
                ready[expectation.key] = refs_from_record(
                    record, workflow_key=expectation.workflow_key
                )
    if getattr(registry, "is_fake", False) and not matched:
        return None, False
    return ready, True


async def validate_refs(
    registry: Any,
    scope: ScopeContext | None,
    expectation: QwenImage21ComfyWorkflowExpectation,
    refs: Mapping[str, Any],
) -> dict[str, Any]:
    version_id = refs.get("workflow_version_id") or refs.get("version_id")
    if not isinstance(version_id, str) or not version_id:
        raise QwenImage21ComfyReadinessError(
            "Qwen-Image-2.1 Comfy workflow is not registered for this topology."
        )
    record, durable_reader = await read_version(registry, scope, version_id)
    if record is None or not record_is_ready(
        record,
        expectation,
        version_id=version_id,
        allow_legacy_fake=not durable_reader,
    ):
        raise QwenImage21ComfyReadinessError(
            "Qwen-Image-2.1 Comfy workflow is not active or runtime verified."
        )
    expected_fields = {
        "workflow_definition_id": (
            record.get("workflow_definition_id") or record.get("definition_id")
        ),
        "workflow_definition_hash": (
            record.get("definition_hash") or record.get("workflow_definition_hash")
        ),
        "workflow_hash": record.get("compiled_graph_hash") or record.get("workflow_hash"),
        "compiled_graph_hash": record.get("compiled_graph_hash") or record.get("workflow_hash"),
        "compiler_version": record.get("compiler_version"),
        "workflow_key": expectation.workflow_key,
    }
    if any(
        key in refs and refs.get(key) is not None and value is not None and refs.get(key) != value
        for key, value in expected_fields.items()
    ):
        raise QwenImage21ComfyReadinessError(
            "Qwen-Image-2.1 Comfy workflow references do not match the selected profile or operation."
        )
    return refs_from_record(record, workflow_key=expectation.workflow_key)


__all__ = [
    "QwenImage21ComfyReadinessError",
    "QwenImage21ComfyWorkflowExpectation",
    "all_expectations",
    "expectation_for_profile",
    "expectation_for_selection",
    "missing_components",
    "qwen_image21_comfy_definition_id",
    "read_registered",
    "read_version",
    "record_is_ready",
    "refs_from_record",
    "validate_refs",
]
