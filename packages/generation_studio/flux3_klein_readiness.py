"""Read-only readiness contract for the local FLUX.3 Image Klein lane."""

from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from pydantic import BaseModel

from .domain import ScopeContext
from .flux3_klein_profiles import (
    FLUX3_KLEIN_FAMILY_ID,
    FLUX3_KLEIN_PROFILES,
    FLUX3_KLEIN_WORKFLOW,
    resolve_flux3_klein_profile,
)
from .flux3_klein_workflows import builtin_flux3_klein_workflow_definition
from .workflow import WorkflowRegistry, canonical_json, definition_semantic_payload

KLEIN_WORKFLOW_MODES = ("t2i", "image_edit")
_EDIT_OPERATIONS = frozenset({"image_edit", "edit", "region_edit", "layout"})

# The prompt-upsampled lane is a separate acceptance gate from the older
# direct-prompt graph.  Keep these facts here so a catalog/readiness caller can
# fail closed without importing the provisioning CLI or touching ComfyUI.
FLUX3_KLEIN_MIN_COMFY_VERSION = "0.41.3"
FLUX3_KLEIN_PINNED_FRONTEND_VERSION = "1.55.17"
FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION = "0.11.87"
FLUX3_KLEIN_TEXT_GENERATE_NODE = "TextGenerate"
FLUX3_KLEIN_UPSAMPLER_CATEGORY = "text_encoders"
FLUX3_KLEIN_UPSAMPLER_FILENAME = (
    "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors"
)
# This is the official file size, not a VRAM estimate or a load-time budget.
FLUX3_KLEIN_UPSAMPLER_SIZE_BYTES = 6_724_090_780
_VERSION_RE = re.compile(r"^v?(\d+)(?:\.(\d+))(?:\.(\d+))?(?:[.+-].*)?$")


class KleinReadinessError(ValueError):
    """A trusted Klein registry read failed the enqueue gate."""


@dataclass(frozen=True)
class KleinWorkflowExpectation:
    model_key: str
    variant: str
    mode: str
    definition_hash: str
    compiled_graph_hash: str

    @property
    def key(self) -> str:
        return f"{self.model_key}:{self.mode}"

    @property
    def registry_family_key(self) -> str:
        return f"{FLUX3_KLEIN_WORKFLOW}_{self.variant}_{self.mode}"


def workflow_mode(operation: str | None) -> str:
    return "image_edit" if operation in _EDIT_OPERATIONS else "t2i"


def expectation_for_profile(profile: Any, mode: str) -> KleinWorkflowExpectation:
    definition = builtin_flux3_klein_workflow_definition(
        variant=profile.variant,
        mode=mode,
    )
    return KleinWorkflowExpectation(
        model_key=profile.model_key,
        variant=profile.variant,
        mode=mode,
        definition_hash=hashlib.sha256(
            canonical_json(definition_semantic_payload(definition)).encode()
        ).hexdigest(),
        compiled_graph_hash=hashlib.sha256(
            canonical_json(definition.graph_template).encode()
        ).hexdigest(),
    )


def expectation_for_selection(
    selection: Mapping[str, Any], operation: str | None,
) -> KleinWorkflowExpectation | None:
    profile = resolve_flux3_klein_profile(selection)
    if profile is None:
        return None
    return expectation_for_profile(profile, workflow_mode(operation))


def all_expectations() -> dict[str, KleinWorkflowExpectation]:
    result: dict[str, KleinWorkflowExpectation] = {}
    for profile in FLUX3_KLEIN_PROFILES:
        for mode in KLEIN_WORKFLOW_MODES:
            expectation = expectation_for_profile(profile, mode)
            result[expectation.key] = expectation
    return result


def _version_tuple(value: Any) -> tuple[int, int, int] | None:
    if not isinstance(value, str):
        return None
    match = _VERSION_RE.fullmatch(value.strip())
    if match is None:
        return None
    return tuple(int(match.group(index) or 0) for index in range(1, 4))


def _capability_value(capabilities: Any, key: str, default: Any = None) -> Any:
    if isinstance(capabilities, Mapping):
        return capabilities.get(key, default)
    return getattr(capabilities, key, default)


def _node_classes(capabilities: Any) -> set[str]:
    raw = _capability_value(capabilities, "node_classes", ())
    if isinstance(raw, str):
        return {raw}
    if not isinstance(raw, (tuple, list, set, frozenset)):
        return set()
    return {item for item in raw if isinstance(item, str)}


def _live_enum_values(capabilities: Any, node: str, field: str) -> tuple[str, ...]:
    enums = _capability_value(capabilities, "node_input_enums", {})
    if not isinstance(enums, Mapping):
        return ()
    inputs = enums.get(node, {})
    if not isinstance(inputs, Mapping):
        return ()
    raw = inputs.get(field, ())
    if isinstance(raw, str):
        return (raw,)
    if not isinstance(raw, (tuple, list, set, frozenset)):
        return ()
    return tuple(item for item in raw if isinstance(item, str))


def _exact_or_unique_basename(values: tuple[str, ...], expected: str) -> str | None:
    if expected in values:
        return expected
    matches = [
        value
        for value in values
        if value.replace("\\", "/").rsplit("/", 1)[-1] == expected
    ]
    return matches[0] if len(matches) == 1 else None


def runtime_dependency_readiness(
    capabilities: Any,
    *,
    frontend_version: str | None = None,
    workflow_templates_version: str | None = None,
) -> dict[str, Any]:
    """Return JSON-safe facts for the prompt-upsampler acceptance gate.

    ``capabilities`` is deliberately duck typed so CPU fixtures can provide a
    mapping or :class:`ComfyCapabilities`.  This function only inspects the
    supplied snapshot; it never asks Comfy to load a model and never estimates
    VRAM from the upsampler's file size.
    """

    server_version = _capability_value(capabilities, "server_version")
    if not isinstance(server_version, str):
        server_version = None
    observed_frontend = frontend_version
    if observed_frontend is None:
        candidate = _capability_value(capabilities, "frontend_version")
        observed_frontend = candidate if isinstance(candidate, str) else None
    observed_templates = workflow_templates_version
    if observed_templates is None:
        candidate = _capability_value(capabilities, "workflow_templates_version")
        observed_templates = candidate if isinstance(candidate, str) else None

    issues: list[dict[str, Any]] = []
    missing: list[str] = []
    if _capability_value(capabilities, "available", True) is False:
        missing.append("comfy_unavailable")
        issues.append({
            "code": "comfy_unavailable",
            "message": "The ComfyUI capability snapshot is unavailable.",
            "action": "Wait for the owned ComfyUI runtime and refresh the read-only snapshot.",
            "retryable": True,
        })
    parsed_server = _version_tuple(server_version)
    minimum = _version_tuple(FLUX3_KLEIN_MIN_COMFY_VERSION)
    if parsed_server is None:
        missing.append("comfyui_version")
        issues.append({
            "code": "comfy_version_unknown",
            "message": "ComfyUI version cannot be verified for the FLUX.3 Klein upsampler lane.",
            "action": f"Run ComfyUI {FLUX3_KLEIN_MIN_COMFY_VERSION} or newer, then refresh readiness.",
            "retryable": True,
        })
    elif minimum is not None and parsed_server < minimum:
        missing.append(f"comfyui>={FLUX3_KLEIN_MIN_COMFY_VERSION}")
        issues.append({
            "code": "comfy_version_unsupported",
            "message": f"FLUX.3 Klein prompt upsampling requires ComfyUI {FLUX3_KLEIN_MIN_COMFY_VERSION} or newer.",
            "action": "Wait for the approved ComfyUI update window; do not downgrade a newer runtime.",
            "retryable": True,
        })
    elif parsed_server == minimum:
        if observed_frontend != FLUX3_KLEIN_PINNED_FRONTEND_VERSION:
            missing.append(
                f"comfyui-frontend-package=={FLUX3_KLEIN_PINNED_FRONTEND_VERSION}"
            )
            issues.append({
                "code": "frontend_version_mismatch",
                "message": (
                    f"ComfyUI {FLUX3_KLEIN_MIN_COMFY_VERSION} requires frontend "
                    f"{FLUX3_KLEIN_PINNED_FRONTEND_VERSION} for this gate."
                ),
                "action": "Align the frontend package during the approved update window.",
                "retryable": True,
            })
        if observed_templates != FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION:
            missing.append(
                "comfyui-workflow-templates=="
                f"{FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION}"
            )
            issues.append({
                "code": "workflow_templates_version_mismatch",
                "message": (
                    f"ComfyUI {FLUX3_KLEIN_MIN_COMFY_VERSION} requires workflow-templates "
                    f"{FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION} for this gate."
                ),
                "action": "Align workflow-templates during the approved update window.",
                "retryable": True,
            })

    nodes = _node_classes(capabilities)
    if FLUX3_KLEIN_TEXT_GENERATE_NODE not in nodes:
        missing.append(FLUX3_KLEIN_TEXT_GENERATE_NODE)
        issues.append({
            "code": "required_node_missing",
            "message": "The official TextGenerate node is unavailable in the live ComfyUI snapshot.",
            "action": "Use a compatible ComfyUI runtime and refresh the read-only capability snapshot.",
            "retryable": True,
        })

    upsampler_values = _live_enum_values(capabilities, "CLIPLoader", "clip_name")
    resolved_upsampler = _exact_or_unique_basename(
        upsampler_values, FLUX3_KLEIN_UPSAMPLER_FILENAME
    )
    if resolved_upsampler is None:
        missing.append(
            f"{FLUX3_KLEIN_UPSAMPLER_CATEGORY}/{FLUX3_KLEIN_UPSAMPLER_FILENAME}"
        )
        code = (
            "upsampler_ambiguous"
            if sum(
                value.replace("\\", "/").rsplit("/", 1)[-1]
                == FLUX3_KLEIN_UPSAMPLER_FILENAME
                for value in upsampler_values
            )
            > 1
            else "upsampler_missing"
        )
        issues.append({
            "code": code,
            "message": (
                "The official FLUX.3 Klein W4A8 prompt upsampler is missing or "
                "ambiguous in the live CLIPLoader model enum."
            ),
            "action": "Prepare the exact W4A8 file and refresh readiness; do not download it implicitly.",
            "retryable": True,
        })

    return {
        "ready": not issues,
        "available": not issues,
        "server_version": server_version,
        "frontend_version": observed_frontend,
        "workflow_templates_version": observed_templates,
        "required": {
            "comfyui_minimum": FLUX3_KLEIN_MIN_COMFY_VERSION,
            "frontend_when_exact_minimum": FLUX3_KLEIN_PINNED_FRONTEND_VERSION,
            "workflow_templates_when_exact_minimum": FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION,
            "text_generate_node": FLUX3_KLEIN_TEXT_GENERATE_NODE,
            "upsampler_category": FLUX3_KLEIN_UPSAMPLER_CATEGORY,
            "upsampler_filename": FLUX3_KLEIN_UPSAMPLER_FILENAME,
            "upsampler_size_bytes": FLUX3_KLEIN_UPSAMPLER_SIZE_BYTES,
        },
        "resolved_upsampler": resolved_upsampler,
        "missing": missing,
        "issues": issues,
    }


def missing_prompt_upsampler_components(capabilities: Any) -> tuple[str, ...]:
    """Return only the missing live facts for the official upsampler path."""

    report = runtime_dependency_readiness(capabilities)
    return tuple(str(item) for item in report["missing"])


def record_mapping(value: Any) -> dict[str, Any] | None:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    elif is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    if value is None:
        return None
    fields = (
        "workflow_definition_id", "definition_id", "workflow_version_id", "version_id",
        "definition_hash", "workflow_definition_hash", "compiled_graph_hash", "workflow_hash",
        "compiler_version", "immutable", "active", "verification", "capabilities",
    )
    result = {key: getattr(value, key, None) for key in fields}
    return result if any(item is not None for item in result.values()) else None


def record_is_ready(
    record: Mapping[str, Any],
    expectation: KleinWorkflowExpectation,
    *,
    version_id: str | None = None,
    allow_legacy_fake: bool = False,
) -> bool:
    record_version_id = record.get("workflow_version_id") or record.get("version_id")
    if version_id is not None and record_version_id != version_id:
        return False
    if (
        (record.get("definition_hash") or record.get("workflow_definition_hash"))
        != expectation.definition_hash
        or (record.get("compiled_graph_hash") or record.get("workflow_hash"))
        != expectation.compiled_graph_hash
    ):
        return False
    if allow_legacy_fake and all(
        key not in record for key in ("immutable", "active", "verification")
    ):
        return True
    return (
        record.get("immutable") is True
        and record.get("active") is True
        and record.get("verification") == "verified"
    )


def refs_from_record(record: Mapping[str, Any]) -> dict[str, Any]:
    refs = {
        "workflow_definition_id": (
            record.get("workflow_definition_id") or record.get("definition_id")
        ),
        "workflow_version_id": record.get("workflow_version_id") or record.get("version_id"),
        "workflow_definition_hash": (
            record.get("definition_hash") or record.get("workflow_definition_hash")
        ),
        "workflow_hash": record.get("compiled_graph_hash") or record.get("workflow_hash"),
        "compiled_graph_hash": record.get("compiled_graph_hash") or record.get("workflow_hash"),
        "compiler_version": record.get("compiler_version"),
        "workflow_key": FLUX3_KLEIN_WORKFLOW,
    }
    return {key: value for key, value in refs.items() if value is not None}


async def read_version(
    registry: Any,
    scope: ScopeContext | None,
    version_id: str,
) -> tuple[dict[str, Any] | None, bool]:
    """Read through the scoped API; legacy ``get`` is fake-only fallback."""

    if scope is None:
        return None, True
    getter = getattr(registry, "get_version", None)
    if callable(getter):
        try:
            value = getter(scope, version_id)
            if inspect.isawaitable(value):
                value = await value
        except Exception:  # noqa: BLE001 - registry adapters expose heterogeneous errors
            # WorkflowRegistry's old CPU fixture stores an unscoped record.
            # A durable InMemory/Postgres mapping that was returned above is
            # never reinterpreted through this fallback.
            if isinstance(registry, WorkflowRegistry):
                legacy = getattr(registry, "get", None)
                if callable(legacy):
                    try:
                        value = legacy(version_id)
                        if inspect.isawaitable(value):
                            value = await value
                    except Exception:  # noqa: BLE001 - fake registry lookup is best effort
                        return None, True
                    return record_mapping(value), False
            return None, True
        return record_mapping(value), True
    if not isinstance(registry, WorkflowRegistry):
        return None, False
    getter = getattr(registry, "get", None)
    if not callable(getter):
        return None, False
    try:
        value = getter(version_id)
        if inspect.isawaitable(value):
            value = await value
    except Exception:  # noqa: BLE001 - registry adapter errors are availability facts
        return None, False
    return record_mapping(value), False


async def read_registered(
    registry: Any,
    scope: ScopeContext | None,
) -> tuple[dict[str, dict[str, Any]] | None, bool]:
    """Read all four expected hashes with one scoped definition listing."""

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
            if record is not None and record_is_ready(record, expectation, version_id=version_id):
                ready[expectation.key] = refs_from_record(record)
    if getattr(registry, "is_fake", False) and not matched:
        return None, False
    return ready, True


async def validate_refs(
    registry: Any,
    scope: ScopeContext | None,
    expectation: KleinWorkflowExpectation,
    refs: Mapping[str, Any],
) -> dict[str, Any]:
    version_id = refs.get("workflow_version_id") or refs.get("version_id")
    if not isinstance(version_id, str) or not version_id:
        raise KleinReadinessError(
            "FLUX.3 Image Klein workflow is not registered for this topology."
        )
    record, durable_reader = await read_version(registry, scope, version_id)
    if record is None or not record_is_ready(
        record,
        expectation,
        version_id=version_id,
        allow_legacy_fake=not durable_reader,
    ):
        raise KleinReadinessError(
            "FLUX.3 Image Klein workflow is not active or runtime verified."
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
    }
    if any(
        key in refs and refs.get(key) is not None and value is not None and refs.get(key) != value
        for key, value in expected_fields.items()
    ):
        raise KleinReadinessError(
            "FLUX.3 Image Klein workflow references do not match the selected variant or mode."
        )
    return refs_from_record(record)


def project_catalog_readiness(
    catalog: Mapping[str, Any],
    readiness: Mapping[str, dict[str, Any]] | None,
    *,
    runtime_readiness: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if readiness is None:
        return dict(catalog)
    issue = {
        "code": "workflow_unavailable",
        "message": "FLUX.3 Image Klein workflow is not active or runtime verified.",
        "action": (
            "Verify the matching t2i and image-edit workflow versions, "
            "then refresh the catalog."
        ),
        "retryable": True,
    }
    dependency_issue = {
        "code": "runtime_dependency_unavailable",
        "message": "FLUX.3 Image Klein prompt upsampler dependencies are not ready.",
        "action": "Resolve the ComfyUI/TextGenerate/W4A8 readiness issues, then refresh the catalog.",
        "retryable": True,
    }
    dependencies_blocked = (
        isinstance(runtime_readiness, Mapping)
        and runtime_readiness.get("ready") is not True
    )
    model_ids = {profile.model_id for profile in FLUX3_KLEIN_PROFILES}
    result = dict(catalog)
    selections: list[Any] = []
    workflow_blocked = False
    for raw in result.get("selections") or ():
        item = dict(raw) if isinstance(raw, Mapping) else raw
        if not isinstance(item, dict) or item.get("model_id") not in model_ids:
            selections.append(item)
            continue
        profile = next(
            profile for profile in FLUX3_KLEIN_PROFILES
            if profile.model_id == item["model_id"]
        )
        ready = all(f"{profile.model_key}:{mode}" in readiness for mode in KLEIN_WORKFLOW_MODES)
        if not ready or dependencies_blocked:
            workflow_blocked = True
            issues = list(item.get("issues") or ())
            if not ready and not any(
                isinstance(row, Mapping) and row.get("code") == "workflow_unavailable"
                for row in issues
            ):
                issues.append(dict(issue))
            if dependencies_blocked and not any(
                isinstance(row, Mapping) and row.get("code") == dependency_issue["code"]
                for row in issues
            ):
                issues.append(dict(dependency_issue))
            item["issues"] = issues
            item["available"] = False
        selections.append(item)
    result["selections"] = selections
    by_model = {item.get("model_id"): item for item in selections if isinstance(item, Mapping)}
    models: list[Any] = []
    for raw in result.get("models") or ():
        item = dict(raw) if isinstance(raw, Mapping) else raw
        selected = by_model.get(item.get("model_id")) if isinstance(item, Mapping) else None
        if (
            isinstance(item, dict)
            and isinstance(selected, Mapping)
            and item.get("model_id") in model_ids
        ):
            item["available"] = bool(selected.get("available"))
            item["issues"] = list(selected.get("issues") or ())
        models.append(item)
    result["models"] = models
    families: list[Any] = []
    for raw in result.get("families") or ():
        item = dict(raw) if isinstance(raw, Mapping) else raw
        if isinstance(item, dict) and item.get("family_id") == FLUX3_KLEIN_FAMILY_ID:
            item["available"] = any(
                bool(by_model.get(model_id, {}).get("available"))
                for model_id in item.get("model_ids") or ()
                if isinstance(by_model.get(model_id), Mapping)
            )
            if not item["available"] and not any(
                isinstance(row, Mapping) and row.get("code") == "workflow_unavailable"
                for row in (item.get("issues") or ())
            ):
                item["issues"] = [*(item.get("issues") or ()), dict(issue)]
            if not item["available"] and dependencies_blocked and not any(
                isinstance(row, Mapping) and row.get("code") == dependency_issue["code"]
                for row in (item.get("issues") or ())
            ):
                item["issues"] = [*(item.get("issues") or ()), dict(dependency_issue)]
        families.append(item)
    result["families"] = families
    klein_engine_ids = {
        item.get("engine_id")
        for item in families
        if isinstance(item, Mapping) and item.get("family_id") == FLUX3_KLEIN_FAMILY_ID
    }
    if klein_engine_ids:
        family_by_engine: dict[Any, list[Mapping[str, Any]]] = {}
        for family in families:
            if isinstance(family, Mapping):
                family_by_engine.setdefault(family.get("engine_id"), []).append(family)
        engines = []
        for raw in result.get("engines") or ():
            item = dict(raw) if isinstance(raw, Mapping) else raw
            if isinstance(item, dict) and item.get("engine_id") in klein_engine_ids:
                item["available"] = any(
                    bool(family.get("available"))
                    for family in family_by_engine.get(item.get("engine_id"), ())
                )
            engines.append(item)
        result["engines"] = engines
    result["available"] = any(
        bool(item.get("available"))
        for item in selections
        if isinstance(item, Mapping)
    )
    if workflow_blocked and not any(
        isinstance(row, Mapping) and row.get("code") == "workflow_unavailable"
        for row in (result.get("issues") or ())
    ):
        result["issues"] = [*(result.get("issues") or ()), dict(issue)]
    if dependencies_blocked and not any(
        isinstance(row, Mapping) and row.get("code") == dependency_issue["code"]
        for row in (result.get("issues") or ())
    ):
        result["issues"] = [*(result.get("issues") or ()), dict(dependency_issue)]
    return result


__all__ = [
    "FLUX3_KLEIN_MIN_COMFY_VERSION",
    "FLUX3_KLEIN_PINNED_FRONTEND_VERSION",
    "FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION",
    "FLUX3_KLEIN_TEXT_GENERATE_NODE",
    "FLUX3_KLEIN_UPSAMPLER_CATEGORY",
    "FLUX3_KLEIN_UPSAMPLER_FILENAME",
    "FLUX3_KLEIN_UPSAMPLER_SIZE_BYTES",
    "KLEIN_WORKFLOW_MODES",
    "KleinReadinessError",
    "KleinWorkflowExpectation",
    "all_expectations",
    "expectation_for_selection",
    "missing_prompt_upsampler_components",
    "project_catalog_readiness",
    "read_registered",
    "read_version",
    "record_is_ready",
    "refs_from_record",
    "runtime_dependency_readiness",
    "validate_refs",
    "workflow_mode",
]
