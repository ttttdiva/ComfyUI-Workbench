"""P-H3-Image の scoped / immutable / active / verified enqueue gate。"""
from __future__ import annotations
import copy
import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .moss_image_readiness import read_version, record_is_ready, refs_from_record
from .ph3_image_profiles import PH3_IMAGE_SELECTION_ID, PH3_IMAGE_MODEL_ID, PH3_IMAGE_WORKFLOW
from .ph3_image_workflows import ph3_image_workflow_definition, PH3_IMAGE_DEFINITION_ID
from .workflow import WorkflowRegistry, canonical_json, definition_semantic_payload


@dataclass(frozen=True)
class Ph3ImageExpectation:
    definition_id: str
    definition_hash: str
    compiled_graph_hash: str


def ph3_image_expectation() -> Ph3ImageExpectation:
    definition = ph3_image_workflow_definition()
    return Ph3ImageExpectation(
        PH3_IMAGE_DEFINITION_ID,
        hashlib.sha256(canonical_json(definition_semantic_payload(definition)).encode()).hexdigest(),
        hashlib.sha256(canonical_json(definition.graph_template).encode()).hexdigest(),
    )


async def validate_ph3_image_refs(registry: Any, scope: Any, refs: Mapping[str, Any]) -> dict[str, Any]:
    version = refs.get("workflow_version_id") or refs.get("version_id")
    if not isinstance(version, str) or not version:
        raise ValueError("P-H3-Image workflow is not registered")
    record, durable = await read_version(registry, scope, version)
    expectation = ph3_image_expectation()
    if not record or not record_is_ready(record, expectation, version_id=version, allow_legacy_fake=not durable and isinstance(registry, WorkflowRegistry)):
        raise ValueError("P-H3-Image workflow is not immutable, active and verified")
    result = refs_from_record(record, workflow_key=PH3_IMAGE_WORKFLOW)
    if any(key in refs and refs[key] is not None and key in result and refs[key] != result[key] for key in result):
        raise ValueError("P-H3-Image workflow pins do not match the verified version")
    return result


async def read_ph3_image_refs(registry: Any, scope: Any) -> dict[str, Any] | None:
    if scope is None:
        return None
    expected = ph3_image_expectation()
    if isinstance(registry, WorkflowRegistry) and not callable(getattr(registry, "list_definitions", None)):
        versions = getattr(registry, "_definitions", {}).get(PH3_IMAGE_DEFINITION_ID, ())
        for record in versions:
            if record.definition_hash == expected.definition_hash:
                try:
                    return await validate_ph3_image_refs(registry, scope, {"workflow_version_id": record.version_id})
                except ValueError:
                    continue
        return None
    lister = getattr(registry, "list_definitions", None)
    if not callable(lister):
        return None
    try:
        rows = lister(scope)
        if inspect.isawaitable(rows):
            rows = await rows
        if not isinstance(rows, (tuple, list)):
            return None
        for definition in rows:
            if not isinstance(definition, Mapping):
                continue
            for summary in definition.get("versions") or ():
                if not isinstance(summary, Mapping) or summary.get("definition_hash") != expected.definition_hash:
                    continue
                version = summary.get("workflow_version_id") or summary.get("version_id")
                try:
                    return await validate_ph3_image_refs(registry, scope, {"workflow_version_id": version})
                except ValueError:
                    continue
    except Exception:
        return None
    return None


def project_ph3_image_readiness(snapshot: Mapping[str, Any], refs: Mapping[str, Any] | None) -> dict[str, Any]:
    result = copy.deepcopy(dict(snapshot))
    if refs is not None:
        return result
    issue = {"code": "workflow_unavailable", "message": "P-H3-Image の実機検証済みworkflowが未登録です。", "action": "対応依存を導入し、管理者の実機検証とworkflow有効化を完了してください。", "retryable": True}
    for key in ("selections", "models"):
        for row in result.get(key, ()):
            if row.get("image_model_selection_id", row.get("id")) == PH3_IMAGE_SELECTION_ID or row.get("model_id", row.get("id")) == PH3_IMAGE_MODEL_ID:
                row["available"] = False
                row["issues"] = [*(row.get("issues") or ()), issue]
    result["available"] = any(row.get("available") is True for row in result.get("selections", ()))
    return result
