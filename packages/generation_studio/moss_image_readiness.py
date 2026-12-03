"""Read-only readiness contract for the local MOSS-Image lane.

One immutable workflow definition is hashed and registered.  There is no
region, reference, or image-edit mode.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from pydantic import BaseModel

from .domain import ScopeContext
from .moss_image_profiles import (
    MOSS_ALL_PROFILES,
    MOSS_IMAGE_ENCODER_FILENAME,
    MOSS_IMAGE_FILENAME,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_VAE_FILENAME,
    MOSS_IMAGE_WORKFLOW,
    MOSS_KALOSCOPE_ADAPTER_FILENAME,
    MOSS_KALOSCOPE_ARTIST_BANK_FILENAME,
    MOSS_KALOSCOPE_DIT_FILENAME,
    MOSS_KALOSCOPE_ENCODER_FILENAME,
    MOSS_KALOSCOPE_ENCODER_FOLDER,
    MOSS_SERENITY_BF16_FILENAME,
    MOSS_SERENITY_ENCODER_FILENAME,
    MOSS_SERENITY_FILENAME,
    MOSS_SERENITY_VAE_FILENAME,
    moss_image_missing_components,
    resolve_moss_image_profile,
)
from .moss_image_workflows import (
    BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
    BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID,
    builtin_moss_image_workflow_definition,
)
from .workflow import WorkflowRegistry, canonical_json, definition_semantic_payload

MOSS_IMAGE_COMPONENT_FILES = {
    "dit": MOSS_IMAGE_FILENAME,
    "encoder": MOSS_IMAGE_ENCODER_FILENAME,
    "vae": MOSS_IMAGE_VAE_FILENAME,
}
MOSS_SERENITY_COMPONENT_FILES = {
    "dit": MOSS_SERENITY_FILENAME,
    "dit_bf16_alternative": MOSS_SERENITY_BF16_FILENAME,
    "encoder": MOSS_SERENITY_ENCODER_FILENAME,
    "vae": MOSS_SERENITY_VAE_FILENAME,
}
MOSS_KALOSCOPE_COMPONENT_FILES = {
    "dit": MOSS_KALOSCOPE_DIT_FILENAME,
    "encoder": MOSS_KALOSCOPE_ENCODER_FILENAME,
    "vae": MOSS_IMAGE_VAE_FILENAME,
    "style_adapter": f"kaloscope_adapters/{MOSS_KALOSCOPE_ADAPTER_FILENAME}",
    "artist_bank": f"kaloscope_style_banks/{MOSS_KALOSCOPE_ARTIST_BANK_FILENAME}",
    "style_encoder_config": f"kaloscope/{MOSS_KALOSCOPE_ENCODER_FOLDER}/config.json",
    "style_encoder": f"kaloscope/{MOSS_KALOSCOPE_ENCODER_FOLDER}/model.safetensors",
    "style_encoder_license": f"kaloscope/{MOSS_KALOSCOPE_ENCODER_FOLDER}/LICENSE.md",
}


class MossImageReadinessError(ValueError):
    """A trusted MOSS-Image registry read failed the enqueue gate."""


@dataclass(frozen=True)
class MossImageWorkflowExpectation:
    model_key: str
    definition_id: str
    definition_hash: str
    compiled_graph_hash: str
    workflow_key: str = MOSS_IMAGE_WORKFLOW

    @property
    def key(self) -> str:
        return self.model_key

    @property
    def registry_family_key(self) -> str:
        return self.workflow_key


def expectation_for_profile(profile: Any | None = None) -> MossImageWorkflowExpectation:
    selected = profile if profile is not None else MOSS_IMAGE_PROFILE
    definition = builtin_moss_image_workflow_definition(selected)
    return MossImageWorkflowExpectation(
        model_key=selected.model_key,
        definition_id=(
            getattr(selected, "workflow_definition_id", None)
            or (
                BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID
                if getattr(selected, "is_dmd", False)
                else BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID
            )
        ),
        definition_hash=hashlib.sha256(
            canonical_json(definition_semantic_payload(definition)).encode()
        ).hexdigest(),
        compiled_graph_hash=hashlib.sha256(
            canonical_json(definition.graph_template).encode()
        ).hexdigest(),
        workflow_key=getattr(selected, "workflow", MOSS_IMAGE_WORKFLOW),
    )


def expectation_for_selection(
    selection: Mapping[str, Any],
    operation: str | None = None,
) -> MossImageWorkflowExpectation | None:
    del operation
    profile = resolve_moss_image_profile(selection)
    if profile is None:
        return None
    return expectation_for_profile(profile)


def all_expectations() -> dict[str, MossImageWorkflowExpectation]:
    result: dict[str, MossImageWorkflowExpectation] = {}
    for profile in MOSS_ALL_PROFILES:
        expectation = expectation_for_profile(profile)
        result[expectation.key] = expectation
    return result


def missing_components(
    capabilities: Any,
    selection: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Name missing DiT, encoder, and VAE filenames for the MOSS-Image profile."""

    profile = resolve_moss_image_profile(selection) if selection is not None else MOSS_IMAGE_PROFILE
    if profile is None:
        profile = MOSS_IMAGE_PROFILE
    return moss_image_missing_components(capabilities, profile)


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
    expectation: MossImageWorkflowExpectation,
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


def refs_from_record(
    record: Mapping[str, Any],
    *,
    workflow_key: str = MOSS_IMAGE_WORKFLOW,
) -> dict[str, Any]:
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
        "workflow_key": workflow_key,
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
    """Read the one expected MOSS-Image hash with a scoped definition listing."""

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
                ready[expectation.key] = refs_from_record(
                    record,
                    workflow_key=expectation.registry_family_key,
                )
    if getattr(registry, "is_fake", False) and not matched:
        return None, False
    return ready, True


async def validate_refs(
    registry: Any,
    scope: ScopeContext | None,
    expectation: MossImageWorkflowExpectation,
    refs: Mapping[str, Any],
) -> dict[str, Any]:
    version_id = refs.get("workflow_version_id") or refs.get("version_id")
    if not isinstance(version_id, str) or not version_id:
        raise MossImageReadinessError(
            "MOSS-Image workflow is not registered for this topology."
        )
    record, durable_reader = await read_version(registry, scope, version_id)
    if record is None or not record_is_ready(
        record,
        expectation,
        version_id=version_id,
        allow_legacy_fake=not durable_reader,
    ):
        raise MossImageReadinessError(
            "MOSS-Image workflow is not active or runtime verified."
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
        raise MossImageReadinessError(
            "MOSS-Image workflow references do not match the selected profile."
        )
    return refs_from_record(record, workflow_key=expectation.registry_family_key)


__all__ = [
    "BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID",
    "MOSS_IMAGE_COMPONENT_FILES",
    "MOSS_SERENITY_COMPONENT_FILES",
    "MOSS_KALOSCOPE_COMPONENT_FILES",
    "MossImageReadinessError",
    "MossImageWorkflowExpectation",
    "all_expectations",
    "expectation_for_profile",
    "expectation_for_selection",
    "missing_components",
    "read_registered",
    "read_version",
    "record_is_ready",
    "refs_from_record",
    "validate_refs",
]
