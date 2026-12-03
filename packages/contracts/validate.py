"""Offline validation for Foundation contracts.

This validator intentionally has no network access.  It checks that the
OpenAPI document is 3.1, all JSON Schema documents are syntactically valid
Draft 2020-12 schemas, and public DTO properties do not accidentally expose a
credential, token, cookie, absolute path, or raw Comfy graph.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

try:
    import yaml
except ImportError:  # pragma: no cover - the check script reports this cleanly
    yaml = None  # type: ignore[assignment]


def _yaml_safe_load_unique(text: str) -> Any:
    """Parse YAML while failing closed on duplicate mapping keys."""

    if yaml is None:
        raise RuntimeError("PyYAML is required to parse OpenAPI")

    class UniqueKeyLoader(yaml.SafeLoader):  # type: ignore[misc, valid-type]
        def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
            mapping: dict[Any, Any] = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                if key in mapping:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key!r}",
                        key_node.start_mark,
                    )
                mapping[key] = self.construct_object(value_node, deep=deep)
            return mapping

    return yaml.load(text, Loader=UniqueKeyLoader)


try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment,misc]
else:
    from jsonschema.exceptions import SchemaError
    from referencing.exceptions import Unresolvable


SCHEMA_FILES = (
    "workflow-definition.schema.json",
    "execution-manifest.schema.json",
    "asset-metadata.schema.json",
    "provenance.schema.json",
    "output-version.schema.json",
    "structured-command.schema.json",
    # Authentication boundary DTOs.  Plaintext bootstrap/access/refresh
    # values are accepted only by their write-only issue/refresh envelopes;
    # current-session and revocation documents contain opaque IDs and expiry
    # state only.
    "auth-session-request.schema.json",
    "auth-token-response.schema.json",
    "auth-session.schema.json",
    "auth-refresh-request.schema.json",
    "auth-signout-request.schema.json",
    "auth-signout-response.schema.json",
    "auth-revocation-request.schema.json",
    "auth-revocation-receipt.schema.json",
    # Core image vertical-slice DTOs.  Keeping each production entity as an
    # independently validated document prevents an OpenAPI-only shape from
    # drifting away from the domain/Pydantic boundary.
    "image-generation-semantics.schema.json",
    "image-generation-request.schema.json",
    "image-generation-capabilities.schema.json",
    "image-generation-catalog.schema.json",
    "image-generation-response.schema.json",
    "preset.schema.json",
    "asset-upload.schema.json",
    "identity-pack.schema.json",
    "identity-pack-version.schema.json",
    "pattern.schema.json",
    "pattern-version.schema.json",
    "pattern-set.schema.json",
    "render-profile.schema.json",
    "workflow-selector.schema.json",
    "compose-preview.schema.json",
    "batch.schema.json",
    "gallery.schema.json",
    "compare.schema.json",
    "evaluation.schema.json",
    "evaluation-receipt.schema.json",
    "revision.schema.json",
    "manifest-diff.schema.json",
    # LLM Prompt Assistant transport shapes.  Domain semantics (consent,
    # capability allowlist, H3 rules, confirm-before-Run) are validated below
    # rather than being misrepresented as JSON Schema requirements.
    "assistant-capability.schema.json",
    "assistant-capabilities.schema.json",
    "assistant-version-refs.schema.json",
    "creative-prompt.schema.json",
    "image-creative-prompt.schema.json",
    "video-creative-prompt.schema.json",
    "generation-reference-pin.schema.json",
    "generation-prompt-pin.schema.json",
    "assistant-session.schema.json",
    "assistant-turn.schema.json",
    "assistant-edit-proposal.schema.json",
    "prompt-knowledge-profile.schema.json",
    "prompt-knowledge-profile-revision.schema.json",
    "prompt-guide.schema.json",
    "prompt-guide-revision.schema.json",
    "prompt-guide-lineage.schema.json",
    "prompt-diagnostic.schema.json",
    "prompt-generation-job.schema.json",
    "prompt-preview.schema.json",
    "prompt-draft.schema.json",
    "prompt-revision.schema.json",
    "manga-generation-manifest.schema.json",
    "manga-capabilities.schema.json",
    "manga-compile-request.schema.json",
    "manga-compile-response.schema.json",
    "workflow-proposal.schema.json",
    "h3-prompt.schema.json",
    "h3-guide-revision.schema.json",
    "h3-capabilities.schema.json",
    "h3-asset-binding.schema.json",
    "h3-prompt-pair.schema.json",
    "h3-base-plan.schema.json",
    "h3-reference-plan.schema.json",
    "h3-plan.schema.json",
    "h3-plan-job.schema.json",
    "h3-preview.schema.json",
    "h3-validation.schema.json",
    "h3-revision.schema.json",
    "h3-application.schema.json",
    "h3-history.schema.json",
    "h3-workflow-controls.schema.json",
    "pipeline-binding.schema.json",
    "pipeline-identity-source.schema.json",
    "pipeline-identity-binding.schema.json",
    "pipeline-crop.schema.json",
    "pipeline-settings.schema.json",
    "pipeline-stage-contract.schema.json",
    "pipeline-intermediate.schema.json",
    "pipeline-stage-run.schema.json",
    "pipeline-plan.schema.json",
    "pipeline-run.schema.json",
    "pipeline-manifest.schema.json",
    "pipeline-invalidation.schema.json",
    "pipeline-rerun.schema.json",
    "job.schema.json",
    "handoff-preview.schema.json",
    "handoff-receipt.schema.json",
    "handoff-import.schema.json",
    "retrieval-query.schema.json",
    "retrieval-case-summary.schema.json",
    "retrieval-search-page.schema.json",
    "analytics-rollup.schema.json",
    "analytics-report.schema.json",
    "case-source-ref.schema.json",
    "case-export-request.schema.json",
    "case-bundle-entry.schema.json",
    "case-bundle.schema.json",
    "case-scope-remap.schema.json",
    "case-import-entry.schema.json",
    "case-import-preview.schema.json",
    "case-receipt.schema.json",
    "case-import-record.schema.json",
    # Non-H3 video planning/execution surface.  The contracts are shared by
    # Desktop and Mobile; the backend implementation is validated separately
    # and may remain BLOCKED until a real runtime is available.
    "video-capability.schema.json",
    "video-capabilities.schema.json",
    "video-profile.schema.json",
    "video-profile-page.schema.json",
    "video-workflow-selection.schema.json",
    "video-stage-setting.schema.json",
    "video-asset-binding.schema.json",
    "video-media-settings.schema.json",
    "video-prompt-provenance.schema.json",
    "video-reuse-plan-request.schema.json",
    "video-plan.schema.json",
    "video-plan-requests.schema.json",
    "video-plan-job.schema.json",
    "video-preview.schema.json",
    "video-preview-request.schema.json",
    "video-apply-request.schema.json",
    "video-application.schema.json",
    "video-run-request.schema.json",
    "video-output.schema.json",
    "video-job.schema.json",
    "video-job-page.schema.json",
    "video-history.schema.json",
    "video-history-query.schema.json",
    "video-cancel-request.schema.json",
    "video-retry-request.schema.json",
    # Character Identity strategy/calibration contracts.
    "identity-strategy-profile.schema.json",
    "identity-strategy-profile-create.schema.json",
    "identity-strategy-profile-verify.schema.json",
    "identity-strategy-publish.schema.json",
    "identity-strategy-profile-page.schema.json",
)


def parse_h3_retention_markers(text: str) -> dict[str, dict[str, str]]:
    """Parse official ``(appears in [Shot …]): marker - rationale`` lines."""

    pattern = re.compile(
        r"(?P<label><(?:Subject|Picture|Video|Audio) [1-9][0-9]*>)"
        r"(?:\s*\([^)]*\))?\s*:\s*(?P<marker>[a-z_]+)"
        r"(?:\s*-\s*(?P<description>[^\n]+))?",
        re.IGNORECASE,
    )
    return {
        match.group("label"): {
            "marker": match.group("marker").lower(),
            "description": (match.group("description") or "").strip(),
        }
        for match in pattern.finditer(text or "")
    }
FORBIDDEN_PROPERTY_NAMES = {
    "token",
    "bootstrap_token",
    "access_token",
    "refresh_token",
    "cookie",
    "credential",
    "password",
    "secret",
    "absolute_path",
    "filesystem_path",
    "raw_graph",
    "raw_json",
}
ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")
PREFIX_PATTERNS = {
    "request_id": r"^req_[A-Za-z0-9_-]{8,160}$",
    "session_id": r"^ses_[A-Za-z0-9_-]{8,160}$",
    "family_id": r"^rtf_[A-Za-z0-9_-]{8,160}$",
    "principal_id": r"^prn_[A-Za-z0-9_-]{8,160}$",
    "workspace_id": r"^wsp_[A-Za-z0-9_-]{8,160}$",
    "project_id": r"^prj_[A-Za-z0-9_-]{8,160}$",
    "job_id": r"^run_[A-Za-z0-9_-]{8,160}$",
    "run_id": r"^run_[A-Za-z0-9_-]{8,160}$",
    "asset_id": r"^ast_[A-Za-z0-9_-]{8,160}$",
    "output_id": r"^out_[A-Za-z0-9_-]{8,160}$",
    "output_version_id": r"^outv_[A-Za-z0-9_-]{8,160}$",
    "manifest_id": r"^man_[A-Za-z0-9_-]{8,160}$",
    "command_id": r"^cmd_[A-Za-z0-9_-]{8,160}$",
    "identity_pack_id": r"^idp_[A-Za-z0-9_-]{8,160}$",
    "identity_version_id": r"^idv_[A-Za-z0-9_-]{8,160}$",
    "pattern_id": r"^pat_[A-Za-z0-9_-]{8,160}$",
    "pattern_version_id": r"^ptv_[A-Za-z0-9_-]{8,160}$",
    "pattern_set_id": r"^pts_[A-Za-z0-9_-]{8,160}$",
    "render_profile_id": r"^rpf_[A-Za-z0-9_-]{8,160}$",
    "image_model_selection_id": r"^ims_[A-Za-z0-9_-]{8,160}$",
    "selector_id": r"^wsl_[A-Za-z0-9_-]{8,160}$",
    "workflow_selector_id": r"^wsl_[A-Za-z0-9_-]{8,160}$",
    "compose_plan_id": r"^cmp_[A-Za-z0-9_-]{8,160}$",
    "batch_id": r"^bat_[A-Za-z0-9_-]{8,160}$",
    "batch_item_id": r"^bti_[A-Za-z0-9_-]{8,160}$",
    "prompt_id": r"^pmt_[A-Za-z0-9_-]{8,160}$",
    "gallery_id": r"^gal_[A-Za-z0-9_-]{8,160}$",
    "compare_id": r"^(?:cmpr|cpr)_[A-Za-z0-9_-]{8,160}$",
    "compare_receipt_id": r"^cwr_[A-Za-z0-9_-]{8,160}$",
    "evaluation_id": r"^eva_[A-Za-z0-9_-]{8,160}$",
    "revision_id": r"^rev_[A-Za-z0-9_-]{8,160}$",
    "promotion_id": r"^prm_[A-Za-z0-9_-]{8,160}$",
    "evaluator": r"^prn_[A-Za-z0-9_-]{8,160}$",
    "provider_id": r"^llp_[A-Za-z0-9_-]{8,160}$",
    "model_id": r"^lmd_[A-Za-z0-9_-]{8,160}$",
    "prompt_generation_job_id": r"^pgj_[A-Za-z0-9_-]{8,160}$",
    "prompt_draft_id": r"^pdr_[A-Za-z0-9_-]{8,160}$",
    "prompt_revision_id": r"^prv_[A-Za-z0-9_-]{8,160}$",
    "parent_prompt_revision_id": r"^prv_[A-Za-z0-9_-]{8,160}$",
    "system_instruction_version_id": r"^siv_[A-Za-z0-9_-]{8,160}$",
    "few_shot_set_version_id": r"^fsv_[A-Za-z0-9_-]{8,160}$",
    "output_format_version_id": r"^ofv_[A-Za-z0-9_-]{8,160}$",
    "workflow_proposal_id": r"^wfp_[A-Za-z0-9_-]{8,160}$",
    "h3_guide_revision_id": r"^h3g_[A-Za-z0-9_-]{8,160}$",
    "h3_job_id": r"^h3j_[A-Za-z0-9_-]{8,160}$",
    "h3_plan_id": r"^h3p_[A-Za-z0-9_-]{8,160}$",
    "h3_preview_id": r"^h3v_[A-Za-z0-9_-]{8,160}$",
    "h3_validation_id": r"^h3c_[A-Za-z0-9_-]{8,160}$",
    "h3_revision_id": r"^h3r_[A-Za-z0-9_-]{8,160}$",
    "h3_application_id": r"^h3a_[A-Za-z0-9_-]{8,160}$",
    "pipeline_id": r"^pip_[A-Za-z0-9_-]{8,160}$",
    "pipeline_run_id": r"^prun_[A-Za-z0-9_-]{8,160}$",
    "stage_run_id": r"^sgr_[A-Za-z0-9_-]{8,160}$",
    "reused_from_stage_run_id": r"^sgr_[A-Za-z0-9_-]{8,160}$",
    "pipeline_preset_id": r"^ppl_[A-Za-z0-9_-]{8,160}$",
    "generation_model_id": r"^gmd_[A-Za-z0-9_-]{8,160}$",
    "adapter_id": r"^wad_[A-Za-z0-9_-]{8,160}$",
    "preview_id": r"^(?:hpr|cip)_[A-Za-z0-9_-]{8,160}$",
    "receipt_id": r"^(?:hrec|crec)_[A-Za-z0-9_-]{8,160}$",
    "import_id": r"^(?:imp|cimp)_[A-Za-z0-9_-]{8,160}$",
    "bundle_id": r"^bun_[A-Za-z0-9_-]{8,160}$",
    "entry_id": r"^cbe_[A-Za-z0-9_-]{8,160}$",
    "source_entry_id": r"^cbe_[A-Za-z0-9_-]{8,160}$",
    "video_capability_id": r"^vcap_[A-Za-z0-9_-]{8,160}$",
    "video_profile_id": r"^vpf_[A-Za-z0-9_-]{8,160}$",
    "video_plan_id": r"^vpl_[A-Za-z0-9_-]{8,160}$",
    "video_preview_id": r"^vpv_[A-Za-z0-9_-]{8,160}$",
    "video_application_id": r"^vapp_[A-Za-z0-9_-]{8,160}$",
    "video_job_id": r"^vjob_[A-Za-z0-9_-]{8,160}$",
    "video_output_id": r"^vout_[A-Za-z0-9_-]{8,160}$",
    "strategy_profile_id": r"^isp_[A-Za-z0-9_-]{8,160}$",
    "assignment_id": r"^isa_[A-Za-z0-9_-]{8,160}$",
    "reference_id": r"^ref_[A-Za-z0-9_-]{8,160}$",
}


def _walk_properties(value: Any, where: str = "root", location: tuple[str, ...] = ()):
    if isinstance(value, dict):
        properties = value.get("properties")
        if isinstance(properties, dict):
            for name in properties:
                yield where, name, location
                yield from _walk_properties(properties[name], f"{where}.{name}", (*location, "properties", name))
        for key, child in value.items():
            if key not in {"properties"}:
                yield from _walk_properties(child, f"{where}.{key}", (*location, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_properties(child, f"{where}[{index}]", (*location, f"[{index}]"))


def _resolve_json_pointer(document: Any, fragment: str) -> bool:
    if fragment in {"", "#"}:
        return True
    if not fragment.startswith("#/"):
        return False
    current = document
    for encoded in fragment[2:].split("/"):
        key = encoded.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and key in current:
            current = current[key]
        elif isinstance(current, list) and key.isdigit() and int(key) < len(current):
            current = current[int(key)]
        else:
            return False
    return True


def _check_resolvable_refs(
    document: Any,
    label: str,
    documents_by_name: Mapping[str, Any],
    documents_by_id: Mapping[str, Any],
) -> list[str]:
    """Fail closed when an OpenAPI/JSON Schema `$ref` target is missing.

    Syntax-only validation does not notice a component accidentally nested
    below ``components.responses`` or a misspelled external schema URL.  This
    resolver deliberately supports the local pointer, canonical contract URL,
    and relative filename forms used by this repository without network I/O.
    """

    errors: list[str] = []

    def visit(value: Any, where: str, owner: Any) -> None:
        if isinstance(value, Mapping):
            reference = value.get("$ref")
            if isinstance(reference, str):
                target = owner
                fragment = ""
                if reference.startswith("#"):
                    fragment = reference
                else:
                    base, separator, suffix = reference.partition("#")
                    fragment = f"#{suffix}" if separator else ""
                    target = documents_by_id.get(base) or documents_by_name.get(Path(base).name)
                    if target is None:
                        errors.append(f"{label}: unresolved $ref at {where}: {reference}")
                        target = None
                if target is not None and not _resolve_json_pointer(target, fragment):
                    errors.append(f"{label}: unresolved $ref fragment at {where}: {reference}")
            for key, child in value.items():
                visit(child, f"{where}.{key}", owner)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{where}[{index}]", owner)

    visit(document, "root", document)
    return errors


def _check_no_forbidden_properties(document: Any, label: str) -> list[str]:
    errors: list[str] = []
    # 認証transportと管理者用provider設定入力だけが秘密値を受け取る。
    # provider入力の例外はfieldの正確な位置と入出力annotationに限定する。
    write_only_allowlist = {
        "json-schema/auth-session-request.schema.json": {"bootstrap_token"},
        "json-schema/auth-token-response.schema.json": {"access_token", "refresh_token"},
        "json-schema/auth-refresh-request.schema.json": {"refresh_token"},
        "json-schema/auth-signout-request.schema.json": {"refresh_token"},
    }
    allowed = write_only_allowlist.get(label, set())
    response_read_only = label == "json-schema/auth-token-response.schema.json"
    root_properties = document.get("properties", {}) if isinstance(document, Mapping) else {}
    provider_credential_properties = {}
    if label == "openapi.yaml" and isinstance(document, Mapping):
        provider_credential_properties = (
            document.get("components", {}).get("schemas", {})
            .get("ProviderCredentialUpdate", {}).get("properties", {})
        )
    for where, name, location in _walk_properties(document):
        if name.lower() in FORBIDDEN_PROPERTY_NAMES:
            property_schema = root_properties.get(name) if isinstance(root_properties, Mapping) else None
            annotation_ok = (
                isinstance(property_schema, Mapping)
                and (property_schema.get("readOnly") is True if response_read_only else property_schema.get("writeOnly") is True)
            )
            provider_input = (
                label == "openapi.yaml"
                and location == ("components", "schemas", "ProviderCredentialUpdate")
                and name == "credential"
                and isinstance(provider_credential_properties, Mapping)
                and isinstance(provider_credential_properties.get(name), Mapping)
                and provider_credential_properties[name].get("writeOnly") is True
                and provider_credential_properties[name].get("readOnly") is not True
            )
            if not provider_input and (name not in allowed or not isinstance(property_schema, Mapping) or not annotation_ok):
                errors.append(f"{label}: forbidden public property {where}.{name}")
        if ABSOLUTE_PATH.search(name):
            errors.append(f"{label}: absolute path-like property {where}.{name}")
    if label == "openapi.yaml":
        # componentの許可をresponseや別DTOへ$ref経由で拡張しない。
        # alias componentからの参照も拒否するため間接参照もfail-closed。
        reference = "#/components/schemas/ProviderCredentialUpdate"
        allowed_location = (
            "paths", "/api/v1/settings/llm/providers/{provider_id}/credential", "put",
            "requestBody", "content", "application/json", "schema",
        )

        def reference_uses(value: Any, location: tuple[str, ...] = ()):
            if isinstance(value, Mapping):
                for keyword in ("$ref", "$dynamicRef"):
                    target = value.get(keyword)
                    if isinstance(target, str):
                        if target.startswith("#"):
                            target = unquote(target)
                        yield target, location, keyword
                for key, child in value.items():
                    yield from reference_uses(child, (*location, key))
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    yield from reference_uses(child, (*location, f"[{index}]"))

        uses = list(reference_uses(document))
        targets = {target for target, _location, _keyword in uses}
        dependencies: dict[str, set[str]] = {}
        for target in targets:
            if not target.startswith("#/"):
                continue
            resolved = document
            for encoded in target[2:].split("/"):
                key = encoded.replace("~1", "/").replace("~0", "~")
                if isinstance(resolved, Mapping) and key in resolved:
                    resolved = resolved[key]
                elif isinstance(resolved, list) and key.isdigit() and int(key) < len(resolved):
                    resolved = resolved[int(key)]
                else:
                    resolved = None
                    break
            dependencies[target] = {child for child, _location, _keyword in reference_uses(resolved)}

        # 許可requestBodyへのJSON pointerや循環aliasも固定点で追跡する。
        credential_targets = {
            target for target in targets
            if target == reference or target.startswith(reference + "/")
        }
        while True:
            additional = {
                target for target, children in dependencies.items()
                if target not in credential_targets and children & credential_targets
            }
            if not additional:
                break
            credential_targets.update(additional)
        for target, location, keyword in uses:
            # OpenAPI正本は静的$refのみを使用する。動的scope/anchorの
            # 解決を未対応のまま許可せず、$dynamicRefはfail-closedにする。
            if keyword == "$dynamicRef":
                errors.append(f"{label}: unsupported dynamic schema reference at root.{'.'.join(location)}")
                continue
            if target.startswith("#") and not target.startswith("#/"):
                errors.append(f"{label}: unsupported non-pointer schema reference at root.{'.'.join(location)}")
                continue
            if target in credential_targets and (
                location != allowed_location or target != reference
            ):
                errors.append(
                    f"{label}: provider credential schema is request-only at root.{'.'.join(location)}"
                )
    return errors


def _check_prefix_schema(document: Any, label: str) -> list[str]:
    """Require endpoint/domain identifier fields to carry their server prefix."""
    errors: list[str] = []
    # Workstream 1 contracts intentionally use existing SessionId/opaque
    # references while permitting media-specific artifact/revision namespaces
    # (PromptDraft, VideoPlan, H3Plan).  Their Pydantic boundary performs the
    # precise validation; avoid applying the legacy one-prefix-per-field rule
    # to these standalone schema documents.
    if label in {
        "json-schema/creative-prompt.schema.json",
        "json-schema/image-creative-prompt.schema.json",
        "json-schema/video-creative-prompt.schema.json",
        "json-schema/generation-reference-pin.schema.json",
        "json-schema/generation-prompt-pin.schema.json",
        "json-schema/assistant-session.schema.json",
        "json-schema/assistant-turn.schema.json",
        "json-schema/assistant-edit-proposal.schema.json",
    }:
        return errors
    refs = {
        "request_id": "RequestId", "session_id": "SessionId", "principal_id": "PrincipalId",
        "family_id": "RefreshFamilyId",
        "workspace_id": "WorkspaceId", "project_id": "ProjectId", "job_id": "RunId", "run_id": "RunId",
        "asset_id": "AssetId", "output_id": "OutputId", "output_version_id": "OutputVersionId",
        "manifest_id": "ManifestId", "command_id": "CommandId",
        "identity_pack_id": "IdentityPackId", "identity_version_id": "IdentityVersionId",
        "pattern_id": "PatternId", "pattern_version_id": "PatternVersionId", "pattern_set_id": "PatternSetId",
        "render_profile_id": "RenderProfileId", "selector_id": "WorkflowSelectorId",
        "image_model_selection_id": "ImageModelSelectionId",
        "workflow_selector_id": "WorkflowSelectorId", "compose_plan_id": "ComposePlanId",
        "batch_id": "BatchId", "batch_item_id": "BatchItemId", "prompt_id": "PromptId",
        "gallery_id": "GalleryId", "evaluation_id": "EvaluationId",
        "compare_id": "CompareId", "comparison_id": "CompareId", "winner_gallery_id": "GalleryId",
        "revision_id": "RevisionId", "promotion_id": "PromotionId", "evaluator": "PrincipalId",
        "provider_id": "AssistantProviderId", "model_id": "AssistantModelId", "generation_model_id": "GenerationModelId",
        "prompt_generation_job_id": "PromptGenerationJobId",
        "prompt_draft_id": "PromptDraftId", "prompt_revision_id": "PromptRevisionId",
        "parent_prompt_revision_id": "PromptRevisionId",
        "system_instruction_version_id": "SystemInstructionVersionId",
        "few_shot_set_version_id": "FewShotSetVersionId", "output_format_version_id": "OutputFormatVersionId",
        "workflow_proposal_id": "WorkflowProposalId",
        "video_capability_id": "VideoCapabilityId",
        "video_profile_id": "VideoProfileId",
        "video_plan_id": "VideoPlanId",
        "video_preview_id": "VideoPreviewId",
        "video_application_id": "VideoApplicationId",
        "video_job_id": "VideoJobId",
        "video_output_id": "VideoOutputId",
        "strategy_profile_id": "IdentityStrategyProfileId",
        "assignment_id": "IdentitySlotAssignmentId",
        "reference_id": "IdentityReferenceId",
    }
    if label == "openapi.yaml":
        components = document.get("components", {}).get("schemas", {})
        for field, target in refs.items():
            for schema_name, schema in components.items():
                # Provider prompt ids are intentionally distinct from the
                # opaque Studio PromptId used by persisted batch records.
                # Workflow verification accepts a Comfy history/prompt id
                # (UUIDs and smoke fixtures), so keep this endpoint-specific
                # schema contract explicit instead of weakening the global
                # prompt_id prefix rule.
                schema_target = (
                    "ComfyPromptId"
                    if schema_name == "WorkflowVerifyRequest" and field == "prompt_id"
                    # Canvas revisions are semantic revisions, not the
                    # legacy asset/output RevisionId.  Keep the generic
                    # prefix rule strict while allowing the Canvas-specific
                    # opaque ID schema at this new API boundary.
                    else "CanvasRevisionId"
                    if schema_name == "CanvasRevision" and field == "revision_id"
                    # Canvas Agent jobs are durable PromptStore jobs.  Their
                    # public ``job_id`` is therefore pgj_* rather than the
                    # core RunId namespace used by legacy /jobs responses.
                    else "PromptGenerationJobId"
                    if schema_name == "CanvasAgentJob" and field == "job_id"
                    else "PresetRevisionId"
                    if schema_name in {"PresetRevision", "PresetLayerRevision"} and field == "revision_id"
                    else "PresetModelId"
                    if schema_name in {"PresetCreateRequest", "PresetPatchRequest", "PresetRevision", "ResolvedPreset"} and field == "model_id"
                    # Read-only settings span image/video/LLM providers; they
                    # are not caller-supplied Assistant generation selectors.
                    else "ProviderConfigurationId"
                    if schema_name == "ProviderConfigurationStatus" and field == "provider_id"
                    else target
                )
                schema_expected = f"#/components/schemas/{schema_target}"
                properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
                value = properties.get(field) if isinstance(properties, dict) else None
                # ImageExecutionSelection uses semantic catalog keys for
                # ``family_id``/``model_id``; they are not auth refresh-family
                # or assistant-model identifiers at this boundary.
                if schema_name == "ImageExecutionSelection" and field in {"family_id", "model_id"}:
                    continue
                refs_in_value = {value.get("$ref")} if isinstance(value, dict) and value.get("$ref") else {
                    item.get("$ref") for item in value.get("anyOf", []) if isinstance(item, dict)
                } if isinstance(value, dict) else set()
                if isinstance(value, dict) and schema_expected not in refs_in_value:
                    errors.append(f"{label}: {schema_name}.{field} must reference {schema_target}")
    else:
        properties = document.get("properties", {})
        local_aliases = {
            "AssistantProviderId": "providerId",
            "AssistantModelId": "modelId",
            "GenerationModelId": "generationModelId",
            "IdentityStrategyProfileId": "StrategyProfileId",
            "IdentitySlotAssignmentId": "SlotAssignmentId",
            "IdentityReferenceId": "ReferenceId",
        }
        # ``model_id`` means an LLM model on Assistant DTOs, but an image/
        # video generation model on Character Identity Strategy DTOs.  Keep
        # the endpoint-specific target explicit instead of accepting lmd_
        # through a permissive AssistantModelId special case.
        field_target_overrides = {}
        if label in {
            "json-schema/identity-strategy-profile.schema.json",
            "json-schema/identity-strategy-profile-create.schema.json",
        }:
            field_target_overrides["model_id"] = "GenerationModelId"
        for field, target in refs.items():
            target = field_target_overrides.get(field, target)
            value = properties.get(field) if isinstance(properties, dict) else None
            allowed = {f"#/$defs/{target[0].lower() + target[1:]}", f"#/$defs/{target}"}
            if target in local_aliases:
                allowed.add(f"#/$defs/{local_aliases[target]}")
            refs_in_value = set()
            if isinstance(value, dict):
                if value.get("$ref"):
                    refs_in_value.add(value["$ref"])
                for item in value.get("anyOf", []):
                    if isinstance(item, dict) and item.get("$ref"):
                        refs_in_value.add(item["$ref"])
            direct_patterns = set()
            if isinstance(value, dict):
                if isinstance(value.get("pattern"), str):
                    direct_patterns.add(value["pattern"])
                direct_patterns.update(
                    item["pattern"] for item in value.get("anyOf", [])
                    if isinstance(item, dict) and isinstance(item.get("pattern"), str)
                )
            expected_pattern = PREFIX_PATTERNS.get("generation_model_id" if target == "GenerationModelId" else field)
            # Prompt Knowledge targets the server-owned model catalog, which
            # may use provider-neutral IDs such as ``fake-v1`` or a vendor
            # endpoint alias in addition to public ``lmd_`` IDs.  Its schema
            # carries the bounded semantic model pattern directly.
            if label in {
                "json-schema/prompt-guide.schema.json",
                "json-schema/prompt-guide-revision.schema.json",
                "json-schema/prompt-guide-lineage.schema.json",
            } and field == "model_id":
                expected_pattern = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,127}$"
            if label == "json-schema/preset.schema.json" and field == "model_id":
                # Generation Presets are provider-neutral and may reference
                # an image catalog selection or a future engine family; they
                # are not Assistant LLM model IDs.
                expected_pattern = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,159}$"
            if isinstance(value, dict) and not (refs_in_value & allowed) and expected_pattern not in direct_patterns:
                errors.append(f"{label}: {field} must reference endpoint-specific {target}")
    return errors


def _check_semantic_schema_contracts(schemas: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    command = schemas.get("structured-command.schema.json", {})
    command_props = command.get("properties", {})
    if command_props.get("schema_version", {}).get("const") != "1.0":
        errors.append("structured-command: schema_version must be string '1.0'")
    if command_props.get("return_mode", {}).get("enum") != ["json", "redirect", "sse"]:
        errors.append("structured-command: return_mode enum must be json|redirect|sse")
    if command_props.get("status", {}).get("enum") != ["draft", "accepted", "rejected", "executing", "completed", "expired"]:
        errors.append("structured-command: status enum is not canonical")
    required = command.get("required", [])
    receipt = command_props.get("receipt_id", {})
    if "receipt_id" in required or not isinstance(receipt.get("anyOf"), list):
        errors.append("structured-command: receipt_id must be optional and nullable")
    output = schemas.get("output-version.schema.json", {})
    output_props = output.get("properties", {})
    if output_props.get("schema_version", {}).get("const") != "1.0":
        errors.append("output-version: schema_version must be string '1.0'")
    if output_props.get("immutable", {}).get("const") is not True:
        errors.append("output-version: immutable must be const true")
    if "asset_checksum" in output_props:
        errors.append("output-version: asset_checksum is not a canonical property; checksum is authoritative")
    if command_props.get("command_type", {}).get("enum") != ["generate", "reroll", "repair", "import_asset", "handoff"]:
        errors.append("structured-command: command_type enum is not canonical")
    constraints = command_props.get("constraints", {})
    if constraints.get("additionalProperties") is not False:
        errors.append("structured-command: constraints must forbid unknown properties")
    source_refs = command_props.get("source_refs", {})
    if source_refs.get("x-unique-by") != ["source_type", "source_ref_version_id"]:
        errors.append("structured-command: source_refs must declare x-unique-by source_type/source_ref_version_id")
    expected_decisions = ["Good", "Maybe", "Needs Revision", "Reject", "Favorite", "Winner", None]
    if output_props.get("decision", {}).get("enum") != expected_decisions:
        errors.append("output-version: decision enum is not canonical")
    batch = schemas.get("batch.schema.json", {})
    batch_items = batch.get("properties", {}).get("items", {}) if isinstance(batch, Mapping) else {}
    if batch_items.get("x-unique-by") != ["pattern_version_id", "seed"]:
        errors.append("batch: items must declare unique matrix key pattern_version_id/seed")

    # Authentication contracts intentionally split issuance/rotation inputs
    # from secret-free current-session and revocation DTOs.  Keep the
    # discriminator/required sets stable so generated clients cannot invent a
    # principal, role, policy, token digest, or persistence field.
    issue = schemas.get("auth-session-request.schema.json", {})
    issue_props = issue.get("properties", {}) if isinstance(issue, Mapping) else {}
    if set(issue.get("required", ())) != {"schema_version", "grant_type", "bootstrap_token"}:
        errors.append("auth-session-request: required fields are not canonical")
    if issue_props.get("schema_version", {}).get("const") != "1.0" or issue_props.get("grant_type", {}).get("const") != "bootstrap_token":
        errors.append("auth-session-request: schema_version/grant_type constants are not canonical")
    bootstrap = issue_props.get("bootstrap_token", {})
    if bootstrap.get("pattern") != r"^bst_[A-Za-z0-9_-]{16,256}$" or bootstrap.get("writeOnly") is not True:
        errors.append("auth-session-request: bootstrap_token must be writeOnly with the bootstrap prefix")
    if set(issue_props) & {"principal_id", "role", "policy_version", "generation", "access_token", "refresh_token"}:
        errors.append("auth-session-request: principal/role/policy/token fields must not be public inputs")
    if set(issue_props) & {"workspace_id", "project_id"}:
        errors.append("auth-session-request: scope must be resolved server-side")

    session = schemas.get("auth-session.schema.json", {})
    session_props = session.get("properties", {}) if isinstance(session, Mapping) else {}
    session_required = {"session_id", "family_id", "principal_id", "workspace_id", "project_id", "role", "policy_version", "generation", "access_expires_at", "refresh_expires_at"}
    if set(session.get("required", ())) != session_required:
        errors.append("auth-session: required fields are not canonical")
    if session_props.get("role", {}).get("enum") != ["owner", "editor", "viewer"]:
        errors.append("auth-session: role enum is not canonical")
    if session_props.get("policy_version", {}).get("minimum") != 1 or session_props.get("generation", {}).get("minimum") != 0:
        errors.append("auth-session: policy/generation minimums are not canonical")

    token = schemas.get("auth-token-response.schema.json", {})
    token_props = token.get("properties", {}) if isinstance(token, Mapping) else {}
    if set(token.get("required", ())) != {"schema_version", "token_type", "access_token", "refresh_token", "session"}:
        errors.append("auth-token-response: required fields are not canonical")
    if token_props.get("token_type", {}).get("const") != "Bearer":
        errors.append("auth-token-response: token_type must be Bearer")
    for field, pattern in (("access_token", r"^sta_[A-Za-z0-9_-]{32,160}$"), ("refresh_token", r"^str_[A-Za-z0-9_-]{48,200}$")):
        if token_props.get(field, {}).get("pattern") != pattern or token_props.get(field, {}).get("readOnly") is not True:
            errors.append(f"auth-token-response: {field} must be readOnly with the canonical opaque prefix")

    refresh = schemas.get("auth-refresh-request.schema.json", {})
    refresh_props = refresh.get("properties", {}) if isinstance(refresh, Mapping) else {}
    if set(refresh.get("required", ())) != {"schema_version", "refresh_token"}:
        errors.append("auth-refresh-request: required fields are not canonical")
    if refresh_props.get("refresh_token", {}).get("pattern") != r"^str_[A-Za-z0-9_-]{48,200}$" or refresh_props.get("refresh_token", {}).get("writeOnly") is not True:
        errors.append("auth-refresh-request: refresh_token must be writeOnly with the canonical opaque prefix")
    if set(refresh_props) & {"workspace_id", "project_id"}:
        errors.append("auth-refresh-request: scope must be derived from the persisted session")

    signout = schemas.get("auth-signout-request.schema.json", {})
    signout_props = signout.get("properties", {}) if isinstance(signout, Mapping) else {}
    if set(signout.get("required", ())) != {"schema_version", "refresh_token"}:
        errors.append("auth-signout-request: required fields are not canonical")
    if signout_props.get("refresh_token", {}).get("pattern") != r"^str_[A-Za-z0-9_-]{48,200}$" or signout_props.get("refresh_token", {}).get("writeOnly") is not True:
        errors.append("auth-signout-request: refresh_token must be writeOnly with the canonical opaque prefix")
    if signout_props.get("reason", {}).get("maxLength") != 200:
        errors.append("auth-signout-request: reason maxLength must be 200")
    if set(signout_props) & {"access_token", "family_id", "session_id", "workspace_id", "project_id"}:
        errors.append("auth-signout-request: sign-out must derive family from the refresh credential")

    signout_response = schemas.get("auth-signout-response.schema.json", {})
    signout_response_props = signout_response.get("properties", {}) if isinstance(signout_response, Mapping) else {}
    if set(signout_response.get("required", ())) != {"schema_version", "revoked"}:
        errors.append("auth-signout-response: required fields are not canonical")
    if signout_response_props.get("revoked", {}).get("type") != "boolean":
        errors.append("auth-signout-response: revoked must be boolean")

    revoke = schemas.get("auth-revocation-request.schema.json", {})
    revoke_props = revoke.get("properties", {}) if isinstance(revoke, Mapping) else {}
    if set(revoke.get("required", ())) != {"schema_version", "action", "idempotency_key"}:
        errors.append("auth-revocation-request: required fields are not canonical")
    if revoke_props.get("action", {}).get("enum") != ["session", "family"]:
        errors.append("auth-revocation-request: action enum is not canonical")
    if revoke_props.get("reason", {}).get("maxLength") != 200:
        errors.append("auth-revocation-request: reason maxLength must be 200")

    receipt = schemas.get("auth-revocation-receipt.schema.json", {})
    receipt_props = receipt.get("properties", {}) if isinstance(receipt, Mapping) else {}
    receipt_required = {"receipt_id", "action", "session_id", "family_id", "revoked", "revoked_at", "generation"}
    if set(receipt.get("required", ())) != receipt_required:
        errors.append("auth-revocation-receipt: required fields are not canonical")
    if receipt_props.get("action", {}).get("enum") != ["session", "family"] or receipt_props.get("generation", {}).get("minimum") != 0:
        errors.append("auth-revocation-receipt: action/generation contract is not canonical")

    # Compare/Evaluation is an append-only lineage surface. Keep the canonical
    # ordered snapshot/checksum/winner fence visible to generated clients.
    compare = schemas.get("compare.schema.json", {})
    compare_props = compare.get("properties", {}) if isinstance(compare, Mapping) else {}
    compare_required = {"compare_id", "workspace_id", "project_id", "group_by", "source_snapshots", "comparison_checksum", "immutable", "created_at"}
    if not compare or not compare_required <= set(compare.get("required", ())):
        errors.append("compare: immutable ordered source_snapshots/checksum fields are required")
    snapshots = compare_props.get("source_snapshots", {}) if isinstance(compare_props, Mapping) else {}
    if snapshots.get("$ref") != "#/$defs/SourceSnapshots":
        errors.append("compare: source_snapshots must use the canonical ordered SourceSnapshots definition")
    source_def = compare.get("$defs", {}).get("SourceSnapshots", {}) if isinstance(compare, Mapping) else {}
    if source_def.get("minItems") != 2 or source_def.get("uniqueItems") is not True:
        errors.append("compare: SourceSnapshots must contain at least two unique ordered sources")
    if compare_props.get("comparison_checksum", {}).get("$ref") != "#/$defs/Sha256":
        errors.append("compare: comparison_checksum must be a SHA-256 digest")
    if compare_props.get("immutable", {}).get("const") is not True:
        errors.append("compare: immutable must be const true")
    receipt_doc = schemas.get("evaluation-receipt.schema.json", {})
    receipt_required = {"receipt_id", "compare_id", "workspace_id", "project_id", "evaluator_principal_id", "gallery_ids", "source_snapshots", "comparison_checksum", "expected_comparison_checksum", "winner_gallery_id", "winner_source_snapshot", "evaluation_id", "idempotency_key", "request_digest", "decision_sequence", "immutable", "created_at"}
    if not receipt_doc or not receipt_required <= set(receipt_doc.get("required", ())):
        errors.append("evaluation-receipt: durable winner receipt fields are required")
    if receipt_doc and receipt_doc.get("properties", {}).get("immutable", {}).get("const") is not True:
        errors.append("evaluation-receipt: immutable must be const true")
    return errors


def _check_core_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Check that Phase 3 DTOs are discoverable from the canonical OpenAPI.

    OpenAPI external references point at the checked-in Draft 2020-12
    documents.  This keeps generated clients from accidentally using an
    ad-hoc FastAPI model or a provider/raw graph shape.
    """

    errors: list[str] = []
    components = document.get("components", {}) if isinstance(document, Mapping) else {}
    schemas = components.get("schemas", {}) if isinstance(components, Mapping) else {}
    required_components = {
        "IdentityPackId", "IdentityVersionId", "PatternId", "PatternVersionId", "PatternSetId", "ImageModelSelectionId",
        "RenderProfileId", "WorkflowSelectorId", "ComposePlanId", "BatchId", "BatchItemId", "PromptId", "ComfyPromptId",
        "GalleryId", "EvaluationId", "CompareId", "CompareReceiptId", "RevisionId", "PromotionId",
    }
    errors.extend(f"openapi.yaml missing core component schema {name}" for name in sorted(required_components - set(schemas)))
    external_refs = {
        "AssetMetadata": "asset-metadata.schema.json",
        "IdentityPack": "identity-pack.schema.json", "IdentityPackVersion": "identity-pack-version.schema.json",
        "Pattern": "pattern.schema.json", "PatternVersion": "pattern-version.schema.json", "PatternSet": "pattern-set.schema.json",
        "RenderProfile": "render-profile.schema.json", "ComposePreview": "compose-preview.schema.json",
        "Batch": "batch.schema.json", "Gallery": "gallery.schema.json",
        "Compare": "compare.schema.json", "ComparisonSet": "compare.schema.json", "EvaluationReceipt": "evaluation-receipt.schema.json", "CompareWinnerReceipt": "evaluation-receipt.schema.json", "ComparisonWinnerReceipt": "evaluation-receipt.schema.json",
        "Evaluation": "evaluation.schema.json", "Revision": "revision.schema.json", "ManifestDiff": "manifest-diff.schema.json",
        "WorkflowSelectorResolution": "workflow-selector.schema.json", "JobResponse": "job.schema.json",
        "ImageGenerationSemantics": "image-generation-semantics.schema.json",
        "ImageGenerationRequest": "image-generation-request.schema.json",
        "ImageGenerationCapabilitiesResponse": "image-generation-capabilities.schema.json",
        "ImageGenerationCatalog": "image-generation-catalog.schema.json",
        "ImageGenerationResponse": "image-generation-response.schema.json",
    }
    for name, filename in external_refs.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        expected = f"https://generation-studio.local/contracts/{filename}"
        if not isinstance(value, Mapping) or value.get("$ref") != expected:
            errors.append(f"openapi components must reference canonical {filename} for {name}")
    # The six-job matrix must be represented by a stable public Studio prompt
    # ID, not a provider prompt ID or an execution graph/path field.
    batch_item = schemas.get("BatchItem", {}) if isinstance(schemas, Mapping) else {}
    batch_props = batch_item.get("properties", {}) if isinstance(batch_item, Mapping) else {}
    if not isinstance(batch_props.get("prompt_id"), Mapping) or batch_props["prompt_id"].get("$ref") != "#/components/schemas/PromptId":
        errors.append("openapi BatchItem.prompt_id must reference the opaque PromptId schema")
    verify_request = schemas.get("WorkflowVerifyRequest", {}) if isinstance(schemas, Mapping) else {}
    verify_props = verify_request.get("properties", {}) if isinstance(verify_request, Mapping) else {}
    if not isinstance(verify_props.get("prompt_id"), Mapping) or verify_props["prompt_id"].get("$ref") != "#/components/schemas/ComfyPromptId":
        errors.append("openapi WorkflowVerifyRequest.prompt_id must reference ComfyPromptId")
    list_contracts = {
        "/api/v1/assets": "AssetPage",
        "/api/v1/jobs": "JobPage",
        "/api/v1/identity-packs": "IdentityPackPage",
        "/api/v1/patterns": "PatternPage",
        "/api/v1/batches": "BatchPage",
        "/api/v1/evaluations": "EvaluationPage",
        "/api/v1/evaluations/history": "EvaluationPage",
        "/api/v1/revisions": "RevisionPage",
        "/api/v1/compares": "ComparePage",
        "/api/v1/comparisons": "ComparePage",
    }
    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    registry_operations = {
        ("/api/v1/render-profiles", "get"): "listRenderProfiles",
        ("/api/v1/render-profiles", "post"): "createRenderProfile",
        ("/api/v1/render-profiles/{render_profile_id}/image-execution-binding", "post"): "bindRenderProfileImage",
        ("/api/v1/workflow-versions/{workflow_version_id}/validate", "post"): "validateWorkflowVersion",
        ("/api/v1/workflow-versions/{workflow_version_id}/verify", "post"): "verifyWorkflowVersion",
        ("/api/v1/workflow-definitions/{workflow_definition_id}/validate", "post"): "validateLatestWorkflowDefinition",
        ("/api/v1/workflow-definitions/{workflow_definition_id}/verify", "post"): "verifyLatestWorkflowDefinition",
        ("/api/v1/workflow-definitions/{workflow_definition_id}/versions/{workflow_version_id}/validate", "post"): "validateNestedWorkflowVersion",
        ("/api/v1/workflow-definitions/{workflow_definition_id}/versions/{workflow_version_id}/verify", "post"): "verifyNestedWorkflowVersion",
    }
    operation_ids: dict[str, str] = {}
    for (path, method), operation_id in registry_operations.items():
        operation = paths.get(path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        if not isinstance(operation, Mapping) or operation.get("operationId") != operation_id:
            errors.append(f"openapi {method.upper()} {path} must use operationId {operation_id}")
        previous = operation_ids.get(operation_id)
        if previous is not None and previous != f"{method.upper()} {path}":
            errors.append(f"openapi duplicate registry operationId {operation_id}")
        operation_ids[operation_id] = f"{method.upper()} {path}"
    for path, page_schema in list_contracts.items():
        operation = paths.get(path, {}).get("get", {}) if isinstance(paths, Mapping) else {}
        parameters = operation.get("parameters", []) if isinstance(operation, Mapping) else []
        refs = {item.get("$ref") for item in parameters if isinstance(item, Mapping)}
        required_refs = {
            "#/components/parameters/WorkspaceQuery", "#/components/parameters/ProjectQuery",
            "#/components/parameters/CursorQuery", "#/components/parameters/LimitQuery",
        }
        if not required_refs <= refs:
            errors.append(f"openapi {path} must publish scoped cursor pagination parameters")
        response_ref = (
            operation.get("responses", {}).get("200", {}).get("content", {})
            .get("application/json", {}).get("schema", {}).get("$ref")
            if isinstance(operation, Mapping) else None
        )
        if response_ref != f"#/components/schemas/{page_schema}":
            errors.append(f"openapi {path} must return {page_schema}")
    # Compare creation/winner operations are explicit checksum/idempotency
    # fences rather than a UI-only projection.
    compare_operations = {
        ("/api/v1/compares", "post"): ("CompareCreateRequest", "201", "Compare"),
        ("/api/v1/compares/{compare_id}", "get"): (None, "200", "Compare"),
        ("/api/v1/compares/{compare_id}/winner", "post"): ("CompareWinnerRequest", "200", "Compare"),
    }
    for (path, method), (request_schema, status_code, response_schema) in compare_operations.items():
        operation = paths.get(path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        if not isinstance(operation, Mapping) or not operation:
            errors.append(f"openapi {method.upper()} {path} must publish Compare operation")
            continue
        if request_schema is not None:
            body = operation.get("requestBody", {})
            body_schema = body.get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(body, Mapping) else {}
            if body.get("required") is not True or body_schema.get("$ref") != f"#/components/schemas/{request_schema}":
                errors.append(f"openapi {method.upper()} {path} must use {request_schema}")
        response = operation.get("responses", {}).get(status_code, {}) if isinstance(operation, Mapping) else {}
        response_schema_ref = response.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref") if isinstance(response, Mapping) else None
        if response_schema_ref != f"#/components/schemas/{response_schema}":
            errors.append(f"openapi {method.upper()} {path} must return {response_schema}")
    binding_path = "/api/v1/render-profiles/{render_profile_id}/image-execution-binding"
    binding_operation = paths.get(binding_path, {}).get("post", {}) if isinstance(paths, Mapping) else {}
    if not isinstance(binding_operation, Mapping) or binding_operation.get("operationId") != "bindRenderProfileImage":
        errors.append("openapi POST " + binding_path + " must use operationId bindRenderProfileImage")
    else:
        body = binding_operation.get("requestBody", {})
        body_schema = body.get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(body, Mapping) else {}
        if body.get("required") is not True or body_schema.get("$ref") != "#/components/schemas/RenderProfileImageBindingRequest":
            errors.append("openapi POST " + binding_path + " must use RenderProfileImageBindingRequest")
        response = binding_operation.get("responses", {}).get("200", {})
        response_schema_ref = response.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref") if isinstance(response, Mapping) else None
        if response_schema_ref != "#/components/schemas/RenderProfileImageBindingResponse":
            errors.append("openapi POST " + binding_path + " must return RenderProfileImageBindingResponse")
    compose_request = schemas.get("ComposePreviewRequest", {}) if isinstance(schemas, Mapping) else {}
    compose_props = compose_request.get("properties", {}) if isinstance(compose_request, Mapping) else {}
    compose_required = {"workspace_id", "project_id", "identity_version_id", "pattern_version_ids", "render_profile_id", "seeds"}
    if compose_required - set(compose_request.get("required", ())):
        errors.append("openapi ComposePreviewRequest is missing core scope/matrix fields")
    if not {"prompt", "negative_prompt", "idempotency_key"} <= set(compose_props):
        errors.append("openapi ComposePreviewRequest must expose prompt/negative_prompt/idempotency_key")
    compose_operation = paths.get("/api/v1/compose/preview", {}).get("post", {}) if isinstance(paths, Mapping) else {}
    compose_response_ref = compose_operation.get("responses", {}).get("200", {}).get("content", {}).get("application/json", {}).get("schema", {}).get("$ref") if isinstance(compose_operation, Mapping) else None
    if compose_response_ref != "#/components/schemas/ComposePreviewResponse":
        errors.append("openapi POST /api/v1/compose/preview must return ComposePreviewResponse")
    image_selection_schema = schemas.get("ImageModelSelectionId", {}) if isinstance(schemas, Mapping) else {}
    if not isinstance(image_selection_schema, Mapping) or image_selection_schema.get("pattern") != r"^ims_[A-Za-z0-9_-]{8,160}$":
        errors.append("openapi ImageModelSelectionId must use the canonical opaque catalog prefix")
    calibration_path = "/api/v1/identity-strategy-profiles/{strategy_profile_id}/calibration-evidence"
    calibration_operations = {
        "get": ("listCalibrationEvidence", None),
        "post": ("createCalibrationEvidence", "CalibrationEvidenceCreateRequest"),
    }
    for method, (operation_id, request_schema) in calibration_operations.items():
        operation = paths.get(calibration_path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        if not isinstance(operation, Mapping) or operation.get("operationId") != operation_id:
            errors.append(f"openapi {method.upper()} {calibration_path} must use operationId {operation_id}")
            continue
        if request_schema is not None:
            body = operation.get("requestBody", {})
            body_schema = body.get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(body, Mapping) else {}
            if body.get("required") is not True or body_schema.get("$ref") != f"#/components/schemas/{request_schema}":
                errors.append(f"openapi POST {calibration_path} must use {request_schema}")
    profile_paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    profile_get = profile_paths.get("/api/v1/render-profiles", {}).get("get", {}) if isinstance(profile_paths, Mapping) else {}
    profile_get_ref = profile_get.get("responses", {}).get("200", {}).get("content", {}).get("application/json", {}).get("schema", {}).get("items", {}).get("$ref") if isinstance(profile_get, Mapping) else None
    if profile_get_ref != "#/components/schemas/RenderProfileResponse":
        errors.append("openapi GET /api/v1/render-profiles must return RenderProfileResponse items")
    profile_post = profile_paths.get("/api/v1/render-profiles", {}).get("post", {}) if isinstance(profile_paths, Mapping) else {}
    profile_post_ref = profile_post.get("responses", {}).get("201", {}).get("content", {}).get("application/json", {}).get("schema", {}).get("$ref") if isinstance(profile_post, Mapping) else None
    if profile_post_ref != "#/components/schemas/RenderProfileResponse":
        errors.append("openapi POST /api/v1/render-profiles must return RenderProfileResponse")
    asset_parameters = paths.get("/api/v1/assets", {}).get("get", {}).get("parameters", ()) if isinstance(paths, Mapping) else ()
    asset_filter_names = {item.get("name") for item in asset_parameters if isinstance(item, Mapping)}
    if not {"kind", "mime_type"} <= asset_filter_names:
        errors.append("openapi GET /api/v1/assets must expose kind and mime_type filters")
    return errors


def _check_identity_strategy_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Pin Character Identity strategy/calibration routes to immutable DTOs.

    Strategy profiles are Studio-owned semantic selectors.  The public graph
    must expose only opaque IDs, scoped pages, calibration evidence and the
    publish request; raw workflow graphs, filesystem paths and credentials are
    intentionally absent from these routes.
    """

    errors: list[str] = []
    components = document.get("components", {}) if isinstance(document, Mapping) else {}
    schemas = components.get("schemas", {}) if isinstance(components, Mapping) else {}
    expected_external = {
        "IdentityStrategyProfile": "identity-strategy-profile.schema.json",
        "IdentityStrategyProfilePage": "identity-strategy-profile-page.schema.json",
        "IdentityStrategyProfileCreateRequest": "identity-strategy-profile-create.schema.json",
        "IdentityStrategyProfileVerifyRequest": "identity-strategy-profile-verify.schema.json",
        "IdentityStrategyPublishRequest": "identity-strategy-publish.schema.json",
    }
    for name, filename in expected_external.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        expected = f"https://generation-studio.local/contracts/{filename}"
        if not isinstance(value, Mapping) or value.get("$ref") != expected:
            errors.append(f"openapi identity component {name} must reference canonical {filename}")

    required_ids = {
        "IdentityStrategyProfileId": r"^isp_[A-Za-z0-9_-]{8,160}$",
        "IdentitySlotAssignmentId": r"^isa_[A-Za-z0-9_-]{8,160}$",
        "IdentityReferenceId": r"^ref_[A-Za-z0-9_-]{8,160}$",
        "GenerationModelId": r"^gmd_[A-Za-z0-9_-]{8,160}$",
    }
    for name, pattern in required_ids.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        if not isinstance(value, Mapping) or value.get("pattern") != pattern:
            errors.append(f"openapi missing canonical identity ID schema {name}")

    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    expected_methods = {
        "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles": {"get", "post"},
        "/api/v1/identity-strategy-profiles/{strategy_profile_id}": {"get"},
        "/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify": {"post"},
    }
    # Publishing is an existing identity-version operation, now explicitly
    # bound to a strategy profile and idempotency key.
    expected_methods["/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish"] = {"post"}
    for path, methods in expected_methods.items():
        operation = paths.get(path, {}) if isinstance(paths, Mapping) else {}
        for method in methods:
            if not isinstance(operation, Mapping) or method not in operation:
                errors.append(f"openapi missing identity strategy operation {method.upper()} {path}")

    def response_ref(path: str, method: str, status: str) -> str | None:
        value = paths.get(path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        response = value.get("responses", {}).get(status, {}) if isinstance(value, Mapping) else {}
        schema = response.get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(response, Mapping) else {}
        ref = schema.get("$ref") if isinstance(schema, Mapping) else None
        return ref if isinstance(ref, str) else None

    response_contracts = {
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles", "get", "200"): "IdentityStrategyProfilePage",
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles", "post", "201"): "IdentityStrategyProfile",
        ("/api/v1/identity-strategy-profiles/{strategy_profile_id}", "get", "200"): "IdentityStrategyProfile",
        ("/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify", "post", "200"): "IdentityStrategyProfile",
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish", "post", "200"): "IdentityPackVersion",
    }
    for (path, method, status), schema_name in response_contracts.items():
        if response_ref(path, method, status) != f"#/components/schemas/{schema_name}":
            errors.append(f"openapi {method.upper()} {path} must return {schema_name}")

    request_contracts = {
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles", "post"): "IdentityStrategyProfileCreateRequest",
        ("/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify", "post"): "IdentityStrategyProfileVerifyRequest",
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish", "post"): "IdentityStrategyPublishRequest",
    }
    for (path, method), schema_name in request_contracts.items():
        operation = paths.get(path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        body = operation.get("requestBody", {}) if isinstance(operation, Mapping) else {}
        body_schema = body.get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(body, Mapping) else {}
        if body.get("required") is not True:
            errors.append(f"openapi {method.upper()} {path} must require a typed request body")
        if not isinstance(body_schema, Mapping) or body_schema.get("$ref") != f"#/components/schemas/{schema_name}":
            errors.append(f"openapi {method.upper()} {path} must use {schema_name}")

    list_path = "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles"
    list_operation = paths.get(list_path, {}).get("get", {}) if isinstance(paths, Mapping) else {}
    refs = {item.get("$ref") for item in list_operation.get("parameters", ()) if isinstance(item, Mapping)}
    required_page_refs = {
        "#/components/parameters/WorkspaceQuery",
        "#/components/parameters/ProjectQuery",
        "#/components/parameters/CursorQuery",
        "#/components/parameters/LimitQuery",
    }
    if not required_page_refs <= refs:
        errors.append("openapi identity strategy list must publish scoped cursor pagination")

    # Identity strategy output is immutable and may carry only semantic
    # selectors/evidence.  Reject accidental transport fields in inline
    # OpenAPI components; canonical external schemas are checked separately.
    forbidden = {"raw_graph", "graph_json", "filesystem_path", "absolute_path", "secret", "token", "credential"}
    for name in expected_external:
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        if isinstance(value, Mapping) and forbidden & set(value):
            errors.append(f"openapi identity component {name} exposes a forbidden transport field")
    return errors


def _check_auth_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Require the canonical authentication resource graph and security split."""
    errors: list[str] = []
    components = document.get("components", {}) if isinstance(document, Mapping) else {}
    schemas = components.get("schemas", {}) if isinstance(components, Mapping) else {}
    external_refs = {
        "AuthSessionIssueRequest": "auth-session-request.schema.json",
        "AuthTokenResponse": "auth-token-response.schema.json",
        "AuthSession": "auth-session.schema.json",
        "AuthRefreshRequest": "auth-refresh-request.schema.json",
        "AuthSignOutRequest": "auth-signout-request.schema.json",
        "AuthSignOutResponse": "auth-signout-response.schema.json",
        "AuthRevocationRequest": "auth-revocation-request.schema.json",
        "AuthRevocationReceipt": "auth-revocation-receipt.schema.json",
    }
    for name, filename in external_refs.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        expected = f"https://generation-studio.local/contracts/{filename}"
        if not isinstance(value, Mapping) or value.get("$ref") != expected:
            errors.append(f"openapi components must reference canonical {filename} for {name}")

    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    required_operations = {
        ("/api/v1/auth/session", "post"),
        ("/api/v1/auth/session", "get"),
        ("/api/v1/auth/refresh", "post"),
        ("/api/v1/auth/signout", "post"),
        ("/api/v1/auth/revoke", "post"),
        ("/api/v1/auth/revoke-family", "post"),
    }
    for path, method in sorted(required_operations):
        if not isinstance(paths.get(path), Mapping) or method not in paths[path]:
            errors.append(f"openapi missing canonical auth operation {method.upper()} {path}")

    def operation(path: str, method: str) -> Mapping[str, Any]:
        value = paths.get(path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        return value if isinstance(value, Mapping) else {}

    def response_ref(path: str, method: str, status: str = "200") -> str | None:
        response = operation(path, method).get("responses", {}).get(status, {})
        content = response.get("content", {}) if isinstance(response, Mapping) else {}
        schema = content.get("application/json", {}).get("schema", {}) if isinstance(content, Mapping) else {}
        value = schema.get("$ref") if isinstance(schema, Mapping) else None
        return value if isinstance(value, str) else None

    def has_external_ref(schema: Any, reference: str) -> bool:
        if not isinstance(schema, Mapping):
            return False
        if schema.get("$ref") == reference:
            return True
        return any(isinstance(item, Mapping) and item.get("$ref") == reference for item in schema.get("allOf", ()))

    def fixed_action(schema: Any) -> str | None:
        if not isinstance(schema, Mapping):
            return None
        for item in schema.get("allOf", ()):
            if isinstance(item, Mapping):
                value = item.get("properties", {}).get("action", {}) if isinstance(item.get("properties"), Mapping) else {}
                if isinstance(value, Mapping) and isinstance(value.get("const"), str):
                    return value["const"]
        return None

    # Bootstrap issue and refresh authenticate with a one-time body credential;
    # all current/revocation operations require the global Bearer scheme.
    issue = operation("/api/v1/auth/session", "post")
    if issue.get("security") != []:
        errors.append("openapi POST /api/v1/auth/session must opt out of BearerAuth")
    issue_body = issue.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
    if not has_external_ref(issue_body, "https://generation-studio.local/contracts/auth-session-request.schema.json"):
        errors.append("openapi POST /api/v1/auth/session must use AuthSessionIssueRequest")
    if response_ref("/api/v1/auth/session", "post", "201") != "#/components/schemas/AuthTokenResponse":
        errors.append("openapi POST /api/v1/auth/session must return AuthTokenResponse")

    current = operation("/api/v1/auth/session", "get")
    if current.get("security") != [{"BearerAuth": []}]:
        errors.append("openapi GET /api/v1/auth/session must require BearerAuth")
    if response_ref("/api/v1/auth/session", "get") != "#/components/schemas/AuthSession":
        errors.append("openapi GET /api/v1/auth/session must return AuthSession")

    refresh = operation("/api/v1/auth/refresh", "post")
    if refresh.get("security") != []:
        errors.append("openapi POST /api/v1/auth/refresh must opt out of BearerAuth")
    refresh_body = refresh.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
    if not has_external_ref(refresh_body, "https://generation-studio.local/contracts/auth-refresh-request.schema.json"):
        errors.append("openapi POST /api/v1/auth/refresh must use AuthRefreshRequest")
    if response_ref("/api/v1/auth/refresh", "post") != "#/components/schemas/AuthTokenResponse":
        errors.append("openapi POST /api/v1/auth/refresh must return AuthTokenResponse")

    signout = operation("/api/v1/auth/signout", "post")
    if signout.get("security") != []:
        errors.append("openapi POST /api/v1/auth/signout must opt out of BearerAuth")
    signout_body = signout.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
    if not has_external_ref(signout_body, "https://generation-studio.local/contracts/auth-signout-request.schema.json"):
        errors.append("openapi POST /api/v1/auth/signout must use AuthSignOutRequest")
    if response_ref("/api/v1/auth/signout", "post") != "#/components/schemas/AuthSignOutResponse":
        errors.append("openapi POST /api/v1/auth/signout must return AuthSignOutResponse")

    for path in ("/api/v1/auth/revoke", "/api/v1/auth/revoke-family"):
        revoke_operation = operation(path, "post")
        if revoke_operation.get("security") != [{"BearerAuth": []}]:
            errors.append(f"openapi POST {path} must require BearerAuth")
        revoke_body = revoke_operation.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
        if not has_external_ref(revoke_body, "https://generation-studio.local/contracts/auth-revocation-request.schema.json"):
            errors.append(f"openapi POST {path} must use AuthRevocationRequest")
        expected_action = "session" if path.endswith("/revoke") else "family"
        if fixed_action(revoke_body) != expected_action:
            errors.append(f"openapi POST {path} must fix action={expected_action}")
        if response_ref(path, "post") != "#/components/schemas/AuthRevocationReceipt":
            errors.append(f"openapi POST {path} must return AuthRevocationReceipt")
    return errors


def _check_llm_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Require the canonical Prompt Assistant resources and typed refs."""
    errors: list[str] = []
    components = document.get("components", {}) if isinstance(document, Mapping) else {}
    schemas = components.get("schemas", {}) if isinstance(components, Mapping) else {}
    required_ids = {
        "AssistantProviderId", "AssistantModelId", "PromptGenerationJobId", "PromptDraftId",
        "PromptRevisionId", "SystemInstructionVersionId", "FewShotSetVersionId",
        "OutputFormatVersionId", "WorkflowProposalId",
    }
    errors.extend(f"openapi.yaml missing LLM component schema {name}" for name in sorted(required_ids - set(schemas)))
    external_refs = {
        "AssistantProviderCapability": "assistant-capability.schema.json",
        "AssistantCapabilitiesResponse": "assistant-capabilities.schema.json",
        "AssistantVersionRefs": "assistant-version-refs.schema.json",
        "PromptGenerationJob": "prompt-generation-job.schema.json",
        "WorkflowProposal": "workflow-proposal.schema.json",
        "H3Prompt": "h3-prompt.schema.json",
    }
    for name, filename in external_refs.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        if not isinstance(value, Mapping) or value.get("$ref") != f"https://generation-studio.local/contracts/{filename}":
            errors.append(f"openapi components must reference canonical {filename} for {name}")
    capability = schemas.get("AssistantCapabilityName", {}) if isinstance(schemas, Mapping) else {}
    expected_capabilities = [
        "structured_output", "system_instruction", "few_shot", "output_format", "target_cancel", "timeout",
        "idempotency", "image_prompt", "manga_plan", "video_prompt", "improve_prompt", "h3_base", "h3_reference",
    ]
    if capability.get("enum") != expected_capabilities:
        errors.append("openapi AssistantCapabilityName must use the server allowlist enum")
    purpose = schemas.get("AssistantPurpose", {}) if isinstance(schemas, Mapping) else {}
    expected_purposes = ["image_prompt", "manga_plan", "video_prompt", "improve_prompt", "h3_base", "h3_reference"]
    if purpose.get("enum") != expected_purposes:
        errors.append("openapi AssistantPurpose must use the canonical purpose enum")
    capability_response_ref = (
        document.get("paths", {}).get("/api/v1/assistant/capabilities", {}).get("get", {})
        .get("responses", {}).get("200", {}).get("content", {}).get("application/json", {})
        .get("schema", {}).get("$ref")
    )
    if capability_response_ref != "#/components/schemas/AssistantCapabilitiesResponse":
        errors.append("openapi assistant capabilities must return the current-scope envelope")
    job_list = document.get("paths", {}).get("/api/v1/prompt-generation-jobs", {}).get("get", {})
    job_list_ref = (
        job_list.get("responses", {}).get("200", {}).get("content", {})
        .get("application/json", {}).get("schema", {}).get("$ref")
        if isinstance(job_list, Mapping) else None
    )
    if job_list_ref != "#/components/schemas/PromptGenerationJobPage":
        errors.append("openapi prompt-generation job hydration must return PromptGenerationJobPage")
    return errors


def _check_h3_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Require the canonical H3 resource graph, not merely schema files."""
    errors: list[str] = []
    schemas = document.get("components", {}).get("schemas", {}) if isinstance(document, Mapping) else {}
    external_refs = {
        "H3GuideRevision": "h3-guide-revision.schema.json",
        "H3CapabilitiesResponse": "h3-capabilities.schema.json",
        "H3AssetBinding": "h3-asset-binding.schema.json",
        "H3BasePlan": "h3-base-plan.schema.json",
        "H3ReferencePlan": "h3-reference-plan.schema.json",
        "H3Plan": "h3-plan.schema.json",
        "H3PlanJob": "h3-plan-job.schema.json",
        "H3Preview": "h3-preview.schema.json",
        "H3Validation": "h3-validation.schema.json",
        "H3Revision": "h3-revision.schema.json",
        "H3Application": "h3-application.schema.json",
        "H3History": "h3-history.schema.json",
        "H3WorkflowControls": "h3-workflow-controls.schema.json",
    }
    for name, filename in external_refs.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        if not isinstance(value, Mapping) or value.get("$ref") != f"https://generation-studio.local/contracts/{filename}":
            errors.append(f"openapi components must reference canonical {filename} for {name}")
    required_operations = {
        ("/api/v1/h3/capabilities", "get"),
        ("/api/v1/h3/guides", "get"),
        ("/api/v1/h3/director-draft", "get"),
        ("/api/v1/h3/director-draft", "put"),
        ("/api/v1/h3/director-draft", "delete"),
        ("/api/v1/h3/jobs", "post"),
        ("/api/v1/h3/jobs/{h3_job_id}", "get"),
        ("/api/v1/h3/jobs/{h3_job_id}", "delete"),
        ("/api/v1/h3/plans/{h3_plan_id}", "get"),
        ("/api/v1/h3/plans/{h3_plan_id}/preview", "post"),
        ("/api/v1/h3/previews/{h3_preview_id}/validate", "post"),
        ("/api/v1/h3/previews/{h3_preview_id}/revisions", "post"),
        ("/api/v1/h3/revisions/{h3_revision_id}/apply", "post"),
        ("/api/v1/h3/applications/{h3_application_id}/confirm", "post"),
        ("/api/v1/h3/applications/{h3_application_id}", "get"),
        ("/api/v1/h3/history", "get"),
        ("/api/v1/h3/revisions/{h3_revision_id}/reuse", "post"),
        ("/api/v1/h3/runs/{run_id}/extend", "post"),
        ("/api/v1/h3/runs/{run_id}/continuation-chain", "get"),
    }
    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    for path, method in sorted(required_operations):
        if not isinstance(paths.get(path), Mapping) or method not in paths[path]:
            errors.append(f"openapi missing canonical H3 operation {method.upper()} {path}")
    revision_request = schemas.get("H3RevisionCreateRequest", {}) if isinstance(schemas, Mapping) else {}
    if revision_request.get("required") != ["idempotency_key"] or revision_request.get("anyOf") != [
        {"required": ["exact_output"]}, {"required": ["content"]},
    ]:
        errors.append("openapi H3 revision request must allow typed server-rendered content or an exact-output replay")
    validation_request = schemas.get("H3ValidationRequest", {}) if isinstance(schemas, Mapping) else {}
    validation_properties = validation_request.get("properties", {}) if isinstance(validation_request, Mapping) else {}
    if validation_request.get("required") != ["idempotency_key"] or "content" not in validation_properties or "expected_plan_checksum" not in validation_properties:
        errors.append("openapi H3 validation request must support typed edits with an optimistic plan checksum")
    proof_path = "/api/v1/h3-productions/{production_id}/initial-workflow-proof"
    proof_operation = paths.get(proof_path, {}).get("post", {}) if isinstance(paths, Mapping) else {}
    if not isinstance(proof_operation, Mapping) or proof_operation.get("operationId") != "submitH3InitialWorkflowProof":
        errors.append(f"openapi missing canonical H3 Production initial proof operation POST {proof_path}")
    if not isinstance(proof_operation, Mapping) or proof_operation.get("x-required-project-role") != ["owner", "admin"]:
        errors.append("openapi H3 Production initial proof must require Project owner/admin role")
    proof_request = schemas.get("H3InitialWorkflowProofRequest", {}) if isinstance(schemas, Mapping) else {}
    proof_properties = proof_request.get("properties", {}) if isinstance(proof_request, Mapping) else {}
    expected_proof_fields = {
        "expected_revision", "scene_id", "workflow_version_id",
        "expected_compiled_graph_hash", "idempotency_key",
    }
    if (proof_request.get("type") != "object"
            or proof_request.get("additionalProperties") is not False
            or proof_request.get("required") != [
                "expected_revision", "scene_id", "workflow_version_id",
                "expected_compiled_graph_hash", "idempotency_key",
            ]
            or set(proof_properties) != expected_proof_fields):
        errors.append("openapi H3 Production initial proof request must be strict and contain only the five typed fields")
    request_body_schema = (
        proof_operation.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
        if isinstance(proof_operation, Mapping) else {}
    )
    if request_body_schema.get("$ref") != "#/components/schemas/H3InitialWorkflowProofRequest":
        errors.append("openapi H3 Production initial proof must use H3InitialWorkflowProofRequest")
    return errors


def _check_pipeline_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Require the canonical three-stage pipeline resource graph."""
    errors: list[str] = []
    schemas = document.get("components", {}).get("schemas", {}) if isinstance(document, Mapping) else {}
    external_refs = {
        "PipelineBinding": "pipeline-binding.schema.json",
        "PipelineIdentitySource": "pipeline-identity-source.schema.json",
        "PipelineIdentityBinding": "pipeline-identity-binding.schema.json",
        "PipelineStageContract": "pipeline-stage-contract.schema.json",
        "PipelineIntermediate": "pipeline-intermediate.schema.json",
        "PipelineStageRun": "pipeline-stage-run.schema.json",
        "PipelinePlan": "pipeline-plan.schema.json",
        "PipelineRun": "pipeline-run.schema.json",
        "PipelineManifest": "pipeline-manifest.schema.json",
        "PipelineInvalidation": "pipeline-invalidation.schema.json",
        "PipelineRerunRequest": "pipeline-rerun.schema.json",
        "PipelineCrop": "pipeline-crop.schema.json",
        "PipelineSettings": "pipeline-settings.schema.json",
    }
    for name, filename in external_refs.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        if not isinstance(value, Mapping) or value.get("$ref") != f"https://generation-studio.local/contracts/{filename}":
            errors.append(f"openapi components must reference canonical {filename} for {name}")
    identity_asset_component = schemas.get("PipelineIdentityAssetBinding", {}) if isinstance(schemas, Mapping) else {}
    if not isinstance(identity_asset_component, Mapping) or identity_asset_component.get("$ref") != "https://generation-studio.local/contracts/pipeline-identity-binding.schema.json#/$defs/identityAssetBinding":
        errors.append("openapi PipelineIdentityAssetBinding must reference the canonical binding definition")
    required_operations = {
        ("/api/v1/pipelines", "post"),
        ("/api/v1/pipelines", "get"),
        ("/api/v1/pipelines/{pipeline_id}", "get"),
        ("/api/v1/pipelines/{pipeline_id}/runs", "post"),
        ("/api/v1/pipeline-runs", "get"),
        ("/api/v1/pipeline-runs/{pipeline_run_id}", "get"),
        ("/api/v1/pipeline-runs/{pipeline_run_id}/rerun", "post"),
        ("/api/v1/pipeline-runs/{pipeline_run_id}/invalidate", "post"),
        ("/api/v1/pipeline-runs/{pipeline_run_id}/cancel", "post"),
        ("/api/v1/pipeline-runs/{pipeline_run_id}/retry", "post"),
        ("/api/v1/pipeline-runs/{pipeline_run_id}/lineage", "get"),
        ("/api/v1/stage-runs/{stage_run_id}", "get"),
    }
    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    for path, method in sorted(required_operations):
        if not isinstance(paths.get(path), Mapping) or method not in paths[path]:
            errors.append(f"openapi missing canonical Pipeline operation {method.upper()} {path}")
    stage_type = schemas.get("PipelineStageType", {}) if isinstance(schemas, Mapping) else {}
    expected = ["composition", "identity_replace", "img2img", "inpaint", "repair", "upscale", "external_handoff", "custom"]
    if stage_type.get("enum") != expected:
        errors.append("openapi PipelineStageType must use the canonical closed stage vocabulary")
    run_request = schemas.get("PipelineRunCreateRequest", {}) if isinstance(schemas, Mapping) else {}
    run_request_properties = run_request.get("properties", {}) if isinstance(run_request, Mapping) else {}
    if run_request.get("required", ()) and "identity_source" not in run_request.get("required", ()):
        errors.append("openapi PipelineRunCreateRequest must require identity_source")
    if "identity_ref" in run_request_properties:
        errors.append("openapi PipelineRunCreateRequest must not accept raw identity_ref")
    identity_source_ref = run_request_properties.get("identity_source", {}) if isinstance(run_request_properties, Mapping) else {}
    if not isinstance(identity_source_ref, Mapping) or identity_source_ref.get("$ref") != "#/components/schemas/PipelineIdentitySource":
        errors.append("openapi PipelineRunCreateRequest.identity_source must use PipelineIdentitySource")
    run_settings = run_request.get("properties", {}).get("settings", {}) if isinstance(run_request, Mapping) else {}
    if run_settings.get("$ref") != "#/components/schemas/PipelineSettings":
        errors.append("openapi PipelineRunCreateRequest.settings must use typed PipelineSettings")
    for path, page in (("/api/v1/pipelines", "PipelinePlanPage"), ("/api/v1/pipeline-runs", "PipelineRunPage")):
        operation = paths.get(path, {}).get("get", {}) if isinstance(paths, Mapping) else {}
        refs = {item.get("$ref") for item in operation.get("parameters", ()) if isinstance(item, Mapping)}
        required = {
            "#/components/parameters/WorkspaceQuery", "#/components/parameters/ProjectQuery",
            "#/components/parameters/CursorQuery", "#/components/parameters/LimitQuery",
        }
        if not required <= refs:
            errors.append(f"openapi {path} must publish scoped cursor pagination parameters")
        response_ref = operation.get("responses", {}).get("200", {}).get("content", {}).get("application/json", {}).get("schema", {}).get("$ref")
        if response_ref != f"#/components/schemas/{page}":
            errors.append(f"openapi {path} must return {page}")
    return errors


def validate_workflow_proposal_semantics(document: Any) -> list[str]:
    """Validate lifecycle/uniqueness that the transport shape cannot express."""
    if not isinstance(document, Mapping):
        return ["workflow proposal must be an object"]
    errors: list[str] = []
    status = document.get("status")
    run_ids = document.get("run_ids") or []
    execution_refs = (document.get("compose_plan_id"), document.get("batch_id"))
    if status not in {"confirmed", "applied"} and (run_ids or any(value is not None for value in execution_refs)):
        errors.append("workflow proposal creates execution references before confirm")
    if status == "applied" and (not document.get("confirmed_by") or not document.get("confirmed_at") or not run_ids):
        errors.append("applied workflow proposal must retain confirmation and Run lineage")
    if status == "rejected" and (run_ids or any(value is not None for value in execution_refs)):
        errors.append("rejected workflow proposal must not create a Run")
    seen: set[tuple[Any, Any]] = set()
    for item in document.get("semantic_diff", []):
        if not isinstance(item, Mapping):
            continue
        key = (item.get("field"), item.get("name"))
        if key in seen:
            errors.append(f"workflow proposal duplicate semantic diff key {key}")
        seen.add(key)
    return errors


def validate_prompt_generation_job_semantics(document: Any) -> list[str]:
    if not isinstance(document, Mapping):
        return ["prompt generation job must be an object"]
    errors: list[str] = []
    status = document.get("status")
    draft_id = document.get("prompt_draft_id")
    error = document.get("error")
    if status == "succeeded" and not draft_id:
        errors.append("succeeded prompt generation job requires prompt_draft_id")
    if status in {"queued", "claimed", "running", "cancel_requested", "recovering"} and (draft_id is not None or error is not None):
        errors.append("non-terminal prompt generation job must not expose a result/error")
    if status in {"failed", "timed_out"} and not isinstance(error, Mapping):
        errors.append(f"{status} prompt generation job requires a typed error")
    media = document.get("media")
    purpose = document.get("purpose")
    allowed_purposes = {
        "image": {"image_prompt"},
        "improve": {"improve_prompt"},
        "video": {"video_prompt", "h3_base", "h3_reference"},
    }
    if purpose not in allowed_purposes.get(media, set()):
        errors.append("prompt generation media does not match purpose")
    version_refs = document.get("version_refs")
    output_format = version_refs.get("output_format") if isinstance(version_refs, Mapping) else None
    if not isinstance(output_format, Mapping) or output_format.get("purpose") != purpose:
        errors.append("prompt generation purpose does not match pinned output format")
    attempt = document.get("attempt")
    maximum = document.get("max_attempts")
    if isinstance(attempt, int) and isinstance(maximum, int) and attempt > maximum:
        errors.append("prompt generation attempt exceeds max_attempts")
    if status in {"claimed", "running"} and (not document.get("claimed_by") or not document.get("lease_expires_at")):
        errors.append("claimed/running prompt generation job requires a worker lease")
    if status == "cancel_requested" and not document.get("cancel_requested"):
        errors.append("cancel_requested status requires cancel_requested=true")
    return errors


def validate_assistant_capability_semantics(document: Any) -> list[str]:
    """Bind every advertised prompt purpose to one server-owned immutable ref bundle."""
    if not isinstance(document, Mapping):
        return ["assistant capability must be an object"]
    errors: list[str] = []
    purposes = {"image_prompt", "manga_plan", "video_prompt", "improve_prompt", "h3_base", "h3_reference"}
    advertised = {
        capability
        for model in document.get("models", [])
        if isinstance(model, Mapping) and model.get("enabled")
        for capability in model.get("capabilities", [])
        if capability in purposes
    }
    refs = document.get("version_refs")
    if not isinstance(refs, list):
        return ["assistant capability requires purpose-specific version_refs"]
    pinned: set[tuple[str, str]] = set()
    pinned_purposes: set[str] = set()
    for item in refs:
        if not isinstance(item, Mapping):
            errors.append("assistant capability version_refs item must be an object")
            continue
        purpose = item.get("purpose")
        instruction_profile = item.get("instruction_profile", "general")
        key = (purpose, instruction_profile)
        if isinstance(purpose, str) and isinstance(instruction_profile, str):
            if key in pinned:
                errors.append(
                    "assistant capability duplicate version_refs purpose/profile "
                    f"{purpose}/{instruction_profile}"
                )
            pinned.add(key)
            pinned_purposes.add(purpose)
        output_format = item.get("output_format")
        if not isinstance(output_format, Mapping) or output_format.get("purpose") != purpose:
            errors.append("assistant capability purpose does not match pinned output format")
    if advertised != pinned_purposes:
        errors.append("assistant capability purpose capabilities and version_refs must match")

    # Media support is server-owned catalog data. Remote API providers may
    # advertise typed image/video/H3 prompt planning when the provider adapter
    # and immutable prompt assets support those purposes; this does not grant
    # any media-rendering authority. Keep only provider-specific requirements
    # that describe a real runtime invariant.
    provider_id = document.get("provider_id")
    if provider_id == "llp_local_openai":
        required_local_video = {"video_prompt", "h3_base", "h3_reference"}
        if not required_local_video.issubset(advertised):
            errors.append("Local provider must advertise video_prompt, h3_base, and h3_reference")
        if not required_local_video.issubset(pinned_purposes):
            errors.append("Local provider must pin video_prompt, h3_base, and h3_reference version_refs")
    return errors


def validate_output_source_semantics(document: Any) -> list[str]:
    """Match the source discriminator to its opaque ID prefix."""
    if not isinstance(document, Mapping):
        return ["output source must be an object"]
    expected = {
        "batch": "bti_",
        "reroll": "run_",
        "retry": "run_",
        "workflow_proposal": "wfp_",
        "compose": "cmp_",
        "direct": "run_",
        "h3_application": "h3a_",
    }.get(document.get("source_type"))
    source_id = document.get("source_id")
    if expected is None or not isinstance(source_id, str) or not source_id.startswith(expected):
        return ["output source type does not match source_id prefix"]
    return []


def validate_job_h3_lineage_semantics(document: Any) -> list[str]:
    """Require an all-or-none H3 lineage and exact application source identity."""
    if not isinstance(document, Mapping):
        return ["job must be an object"]
    fields = ("purpose", "output_kind", "h3_application_id", "h3_revision_id", "h3_plan_id")
    values = [document.get(field) for field in fields]
    source = document.get("source")
    is_h3_source = isinstance(source, Mapping) and source.get("source_type") == "h3_application"
    if not any(value is not None for value in values) and not is_h3_source:
        return []
    errors: list[str] = []
    if any(value is None for value in values):
        errors.append("H3 job lineage fields must be present together")
    if document.get("purpose") not in {"h3_base", "h3_reference"} or document.get("output_kind") != "video":
        errors.append("H3 job lineage requires h3_base|h3_reference purpose and video output_kind")
    if not is_h3_source or source.get("source_id") != document.get("h3_application_id"):
        errors.append("H3 job lineage source must identify the same H3 application")
    return errors


def validate_job_video_lineage_semantics(document: Any) -> list[str]:
    """Require an all-or-none standalone Video Run lineage.

    Core Jobs are shared with H3 and image generation.  A ``video_prompt``
    Job must carry the three opaque video IDs together and must never mix
    them with H3 application lineage.  Non-video Jobs may omit these fields
    (or serialize them as null for backwards-compatible Pydantic clients).
    """

    if not isinstance(document, Mapping):
        return ["job must be an object"]
    errors: list[str] = []
    video_fields = ("video_plan_id", "video_application_id", "video_job_id")
    video_values = [document.get(field) for field in video_fields]
    video_present = any(value is not None for value in video_values)
    h3_fields = ("h3_application_id", "h3_revision_id", "h3_plan_id")
    h3_present = any(document.get(field) is not None for field in h3_fields)
    if video_present:
        if not all(isinstance(value, str) for value in video_values):
            errors.append("video Job lineage fields must be supplied together")
        if document.get("purpose") != "video_prompt" or document.get("output_kind") != "video":
            errors.append("standalone video Job requires video_prompt/video output")
        if h3_present:
            errors.append("standalone video Job cannot include H3 lineage")
        expected = {
            "video_plan_id": r"^vpl_[A-Za-z0-9_-]{8,160}$",
            "video_application_id": r"^vapp_[A-Za-z0-9_-]{8,160}$",
            "video_job_id": r"^vjob_[A-Za-z0-9_-]{8,160}$",
        }
        for field, pattern in expected.items():
            value = document.get(field)
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                errors.append(f"{field} has an invalid opaque prefix")
    elif document.get("purpose") == "video_prompt" or (
        document.get("output_kind") == "video" and not h3_present
    ):
        errors.append("standalone video Job requires video lineage fields")
    return errors


def validate_prompt_draft_semantics(document: Any) -> list[str]:
    if not isinstance(document, Mapping):
        return ["prompt draft must be an object"]
    content = document.get("content")
    output_format = document.get("output_format")
    if not isinstance(content, Mapping) or not isinstance(output_format, Mapping):
        return ["prompt draft requires typed content and output format"]
    media = document.get("media")
    kind = content.get("kind")
    allowed_purposes = {
        ("image", "image"): {"image_prompt"},
        # Improve uses the same typed image envelope, but keeps a distinct
        # versioned output-format purpose so it cannot be replayed as a new
        # image generation request.
        ("improve", "image"): {"improve_prompt"},
        # Legacy generic video_prompt is projected to an H3 Base-shaped
        # content envelope.  Explicit H3 requests pin their matching purpose.
        ("video", "h3_base"): {"video_prompt", "h3_base"},
        ("video", "h3_reference"): {"h3_reference"},
    }.get((media, kind), set())
    if not allowed_purposes or output_format.get("purpose") not in allowed_purposes:
        return ["prompt draft content kind does not match the pinned output format"]
    # Generic video_prompt is an intentionally loose compatibility envelope;
    # run the strict H3 timeline rules only for explicit H3 purposes.
    if kind in {"h3_base", "h3_reference"} and output_format.get("purpose") in {"h3_base", "h3_reference"}:
        return validate_h3_prompt_semantics(content)
    return []


def validate_h3_prompt_semantics(document: Any) -> list[str]:
    """Apply official H3 Base/Reference rules separately from JSON shape."""
    if not isinstance(document, Mapping):
        return ["H3 prompt must be an object"]
    errors: list[str] = []
    kind = document.get("kind")
    human_text = " ".join(
        str(value)
        for key, value in document.items()
        if key not in {"kind", "mode"}
    )
    # The structural prompt is English. CJK is permitted only inside explicit
    # dialogue or visible-text tags, where preserving the requested language
    # is the semantic intent rather than a provider instruction bypass.
    english_surface = re.sub(r"<d>.*?</d>", "", human_text, flags=re.DOTALL)
    english_surface = re.sub(r"<(?:text|visible_text)>.*?</(?:text|visible_text)>", "", english_surface, flags=re.DOTALL)
    # Quoted on-screen text is a preserved language payload in the official
    # guide even when it is not wrapped in a provider tag.  Strip only quoted
    # spans; structural CJK narration remains rejected below.
    english_surface = re.sub(r'"[^"\r\n]*"|“[^”\r\n]*”|\'[^\'\r\n]*\'|‘[^’\r\n]*’', "", english_surface, flags=re.DOTALL)
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", english_surface):
        errors.append("H3 prompt content must be English")

    def validate_timeline(text: str, *, label: str) -> None:
        """Validate rules which are deliberately not encoded in JSON Schema.

        H3 exact output remains plain text, so shot/cut/dialogue semantics are
        checked here rather than pretending the provider output is JSON.
        """
        shot_tokens = list(re.finditer(r"\[Shot\s+[^\]]+\]", text))
        shot_numbers = [int(match.group(1)) for match in re.finditer(r"\[Shot ([1-9][0-9]*)\]", text)]
        timed_shots = re.findall(r"\[Shot ([2-9][0-9]*)\] At ([0-5][0-9]):([0-5][0-9])\.(\d{3})", text)
        if not shot_tokens or len(shot_tokens) != len(shot_numbers):
            errors.append(f"{label} requires valid [Shot N] markers")
        elif shot_numbers != list(range(1, len(shot_numbers) + 1)):
            errors.append(f"{label} shot numbers must be contiguous and ordered")
        elif re.search(r"\[Shot 1\]\s+At\s+", text):
            errors.append(f"{label} Shot 1 must not have a timestamp")
        elif len(timed_shots) != max(0, len(shot_numbers) - 1):
            errors.append(f"{label} later shot timestamps must use '[Shot N] At MM:SS.mmm'")
        else:
            milliseconds = [
                ((int(minutes) * 60 + int(seconds)) * 1000 + int(fraction))
                for _, minutes, seconds, fraction in timed_shots
            ]
            if milliseconds != sorted(milliseconds) or len(milliseconds) != len(set(milliseconds)):
                errors.append(f"{label} shot timestamps must increase")

        lower = text.lower()
        if re.search(r"</?(?:cut|scene[_ -]?transition)>", lower) or "</cutoff>" in lower or "</scenetrans>" in lower:
            errors.append(f"{label} cuts must use standalone <scenetrans> or <cutoff> markers")
        for marker in ("<scenetrans>", "<cutoff>"):
            if marker in lower and not timed_shots:
                errors.append(f"{label} {marker} requires a timestamped shot")
        shot_segments = re.split(r"(?=\[shot [1-9][0-9]*\])", lower)
        if any(segment.count("<scenetrans>") > 1 or segment.count("<cutoff>") > 1 for segment in shot_segments):
            errors.append(f"{label} allows at most one transition/cutoff marker per shot")
        if "<scenetrans>" in lower and len(shot_numbers) < 2:
            errors.append(f"{label} <scenetrans> requires audio continuity across at least two shots")
        if "<cutoff>" in lower and "<d>" not in text:
            errors.append(f"{label} <cutoff> is valid only for truncated dialogue or lyrics")
        if len(shot_numbers) > 1:
            later_shot_text = text[shot_tokens[1].start():]
            if not re.search(r"\b(?:camera|shot)\s+(?:cuts|transitions|changes|switches)\s+to\b", later_shot_text, re.IGNORECASE):
                errors.append(f"{label} later shots require an explicit cut or transition expression")

        if text.count("<d>") != text.count("</d>"):
            errors.append(f"{label} dialogue markers must be balanced")
        dialogue_blocks = re.findall(r"<d>(.*?)</d>", text, re.DOTALL)
        if any(not re.match(r"^\[[A-Za-z][A-Za-z -]{1,32}\]\s+\S", block) for block in dialogue_blocks):
            errors.append(f"{label} dialogue must use <d>[Language] exact text</d>")
        speaker_ids = re.findall(r"\(S[1-9][0-9]*(?:,S[1-9][0-9]*)*\)", human_text)
        if ("<d>" in text or "</d>" in text) and not speaker_ids:
            errors.append(f"{label} dialogue requires a stable (S1) speaker ID")
        if re.search(r"\((?:Speaker|S0|S[^1-9])[^)]*\)", human_text):
            errors.append(f"{label} speaker references must use '(S1)' or '(S1,S2)'")
    if kind == "h3_base":
        mode = document.get("mode")
        alignment = document.get("alignment_instruction")
        if mode == "T2VA" and alignment is not None:
            errors.append("H3 Base T2VA must not contain an alignment instruction")
        exact_i2va = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        if mode == "I2VA" and alignment != exact_i2va:
            errors.append("H3 Base I2VA alignment instruction must use the official exact sentence")
        fl_match = re.fullmatch(
            r"How the reference pictures align with the target video — Picture 1 \(from Shot 1\) aligns with the 0\.00-second mark of the target video; Picture 2 \(from Shot ([1-9][0-9]*)\) aligns with the ([0-9]+\.[0-9]{2})-second mark of the target video\.",
            str(alignment or ""),
        )
        if mode == "FL2VA" and fl_match is None:
            errors.append("H3 Base FL2VA alignment instruction must use the official exact sentence")
        l_match = re.fullmatch(
            r"How the reference pictures align with the target video — <Picture 1> \(from \[Shot ([1-9][0-9]*)\]\) aligns with the ([0-9]+\.[0-9]{2})-second mark of the target video\.",
            str(alignment or ""),
        )
        if mode == "L2VA" and l_match is None:
            errors.append("H3 Base L2VA alignment instruction must use the official exact sentence")
        core = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
        if any(not str(document.get(field, "")).strip() for field in core):
            errors.append("H3 Base requires all three core fields")
        if [key for key in document if key in core] != list(core):
            errors.append("H3 Base core fields must retain the official order")
        description = str(document.get("integrated_multimodal_description", ""))
        validate_timeline(description, label="H3 Base")
        shot_tokens = list(re.finditer(r"\[Shot ([1-9][0-9]*)\]", description))
        shot_segments = [
            description[token.start() : (shot_tokens[index + 1].start() if index + 1 < len(shot_tokens) else len(description))]
            for index, token in enumerate(shot_tokens)
        ]
        if mode == "I2VA" and (not shot_segments or "<Picture 1>" not in shot_segments[0]):
            errors.append("H3 Base I2VA must begin from <Picture 1> in Shot 1")
        if mode == "FL2VA" and (
            not shot_segments
            or "<Picture 1>" not in shot_segments[0]
            or "<Picture 2>" not in shot_segments[-1]
        ):
            errors.append("H3 Base FL2VA must transition from Picture 1 to Picture 2 in the final shot")
        if mode == "L2VA" and (not shot_segments or "<Picture 1>" not in shot_segments[-1]):
            errors.append("H3 Base L2VA must converge to <Picture 1> in the final shot")
        if not re.search(r"\bcamera\b[^.]{0,100}\b(?:zoom|push|pull|pan|truck|tilt|pedestal|arc|track|static|shake|mov|cut|transition|switch|chang|hold)", description, re.IGNORECASE):
            errors.append("H3 Base integrated description requires explicit camera motion or a static shot")
        if "[reference generation]" in " ".join(str(document.get(field, "")) for field in core).lower():
            errors.append("H3 Base must not contain the reference-generation task prefix")
        if any("<d>" in str(document.get(field, "")) for field in ("overall_soundscape", "non_diegetic_music")):
            errors.append("H3 Base dialogue belongs only in integrated_multimodal_description")
        shot_numbers = [int(value) for value in re.findall(r"\[Shot ([1-9][0-9]*)\]", description)]
        later_times = [
            (int(minutes) * 60 + int(seconds)) + int(fraction) / 1000
            for _, minutes, seconds, fraction in re.findall(r"\[Shot ([2-9][0-9]*)\] At ([0-5][0-9]):([0-5][0-9])\.(\d{3})", description)
        ]
        match = fl_match if mode == "FL2VA" else l_match if mode == "L2VA" else None
        if match and shot_numbers:
            final_shot, duration = int(match.group(1)), float(match.group(2))
            if final_shot != max(shot_numbers) or (later_times and duration <= max(later_times)):
                errors.append(f"H3 Base {mode} alignment must reference the final shot and a duration after the last cut")
    elif kind == "h3_reference":
        sections = (
            "subject_definitions", "summary", "retention_analysis", "detailed_description",
            "overall_soundscape", "non_diegetic_music",
        )
        if [key for key in document if key in sections] != list(sections):
            errors.append("H3 Reference sections must retain the official six-section order")
        summary = str(document.get("summary", ""))
        task_prefix = re.match(r"^\[([^\]]+)\]", summary)
        allowed_tasks = {
            "keyframe completion", "reference generation", "video editing",
            "video continuation", "audio reuse", "audio reference",
        }
        task_values = [value.strip().lower() for value in task_prefix.group(1).split("+")] if task_prefix else []
        if not task_values or len(task_values) != len(set(task_values)) or any(value not in allowed_tasks for value in task_values):
            errors.append("H3 Reference summary must start with a valid task-type prefix")
        for field in sections[2:]:
            if "[reference generation]" in str(document.get(field, "")).lower():
                errors.append("H3 Reference task prefix is allowed only in summary")
                break
        retention = str(document.get("retention_analysis", ""))
        allowed_retention = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
        allowed_audio = ("fully_copy", "partially_copy", "reference", "weak_reference")
        labels = [str(value.get("label", "")) for value in document.get("subject_definitions", []) if isinstance(value, Mapping)]
        outside_definitions = " ".join(str(document.get(field, "")) for field in sections[1:])
        if not labels or any(label not in outside_definitions for label in labels):
            errors.append("H3 Reference labels must be used by the six-section prompt")
        if len(labels) != len(set(labels)):
            errors.append("H3 Reference labels must be unique")
        parsed_retention = parse_h3_retention_markers(retention)
        for label in labels:
            marker_set = allowed_audio if label.startswith("<Audio ") else allowed_retention
            marker = parsed_retention.get(label, {}).get("marker")
            if marker not in marker_set:
                marker_kind = "audio" if label.startswith("<Audio ") else "retention"
                errors.append(f"H3 Reference {label} lacks a {marker_kind} marker")
        audio_labels = [label for label in labels if label.startswith("<Audio ")]
        audio_text = " ".join(str(document.get(field, "")) for field in ("detailed_description", "overall_soundscape", "non_diegetic_music"))
        if any(label not in audio_text for label in audio_labels):
            errors.append("H3 Reference audio labels must be bound in an audio section")
        detail = str(document.get("detailed_description", ""))
        shot_one_at = detail.find("[Shot 1]")
        style_intro = detail[:shot_one_at] if shot_one_at > 0 else ""
        if not style_intro.strip() or not re.search(
            r"\b(?:style|cinematic|live-action|animated|animation|watercolor|claymation|vintage film|3D CG)\b",
            style_intro,
            re.IGNORECASE,
        ):
            errors.append("H3 Reference detailed_description must start with a visual style introduction")
        validate_timeline(detail, label="H3 Reference")
        if not re.search(r"\bcamera\b[^.]{0,100}\b(?:zoom|push|pull|pan|truck|tilt|pedestal|arc|track|static|shake|mov|cut|transition|switch|chang|hold)", detail, re.IGNORECASE):
            errors.append("H3 Reference detailed_description requires explicit camera motion or a static shot")
        if any("<d>" in str(document.get(field, "")) for field in ("overall_soundscape", "non_diegetic_music")):
            errors.append("H3 Reference dialogue belongs only in detailed_description")
    else:
        errors.append("unknown H3 prompt kind")
    return errors


def validate_h3_plan_semantics(document: Any) -> list[str]:
    """Validate typed asset bindings against the selected H3 Base mode."""
    if not isinstance(document, Mapping):
        return ["H3 plan must be an object"]
    content_fields = {
        key: value for key, value in document.items()
        if key in {
            "kind", "mode", "alignment_instruction", "integrated_multimodal_description", "overall_soundscape",
            "non_diegetic_music", "subject_definitions", "summary", "retention_analysis", "detailed_description",
        }
    }
    errors = validate_h3_prompt_semantics(content_fields)
    if document.get("kind") != "h3_base":
        return errors
    bindings = document.get("asset_bindings", [])
    if not isinstance(bindings, list):
        return errors
    actual = {
        (item.get("label"), item.get("role"))
        for item in bindings if isinstance(item, Mapping)
    }
    required = {
        "T2VA": set(),
        "I2VA": {("<Picture 1>", "first_frame")},
        "FL2VA": {("<Picture 1>", "first_frame"), ("<Picture 2>", "last_frame")},
        "L2VA": {("<Picture 1>", "last_frame")},
    }.get(document.get("mode"), set())
    if not required <= actual:
        errors.append(f"H3 Base {document.get('mode')} is missing its official Picture binding roles")
    if document.get("mode") == "T2VA" and any(role in {"first_frame", "last_frame"} for _, role in actual):
        errors.append("H3 Base T2VA must not carry frame-alignment bindings")
    return errors


def _validate_pipeline_safe_tree(value: Any, path: str, errors: list[str]) -> None:
    """Reject execution payloads that do not belong in the semantic pipeline DTO."""

    raw_names = {"raw_graph", "graph", "nodes", "links", "path", "filepath", "file_path", "cwd", "command", "shell"}
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if lowered in FORBIDDEN_PROPERTY_NAMES or lowered in raw_names or any(term in lowered for term in ("api_key", "private_key", "access_token")):
                errors.append(f"pipeline DTO contains forbidden field {path}.{key}")
            _validate_pipeline_safe_tree(child, f"{path}.{key}", errors)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_pipeline_safe_tree(child, f"{path}[{index}]", errors)
    elif isinstance(value, str) and (ABSOLUTE_PATH.search(value) or value.lower().startswith("file://")):
        errors.append(f"pipeline DTO contains an absolute/path-like value at {path}")


def validate_pipeline_crop_semantics(value: Any) -> list[str]:
    """Validate a normalized crop rectangle, including cross-field bounds."""

    if not isinstance(value, Mapping):
        return ["pipeline crop must be an object"]
    errors: list[str] = []
    fields = ("x", "y", "width", "height")
    for field in fields:
        number = value.get(field)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(float(number)):
            errors.append(f"pipeline crop {field} must be a finite number")
    if errors:
        return errors
    x, y, width, height = (float(value[field]) for field in fields)
    if not 0 <= x <= 1 or not 0 <= y <= 1:
        errors.append("pipeline crop x and y must be normalized to [0, 1]")
    if not 0 < width <= 1 or not 0 < height <= 1:
        errors.append("pipeline crop width and height must be normalized to (0, 1]")
    if x + width > 1:
        errors.append("pipeline crop x + width must be <= 1")
    if y + height > 1:
        errors.append("pipeline crop y + height must be <= 1")
    return errors


def validate_pipeline_settings_semantics(value: Any) -> list[str]:
    """Validate typed settings while retaining safe scalar extension controls."""

    if not isinstance(value, Mapping):
        return ["pipeline settings must be an object"]
    errors: list[str] = []
    _validate_pipeline_safe_tree(value, "pipeline.settings", errors)
    if "crop" in value and value.get("crop") is not None:
        errors.extend(validate_pipeline_crop_semantics(value.get("crop")))
    for field in ("skip_optional_stages", "pin_intermediate"):
        stages = value.get(field)
        if stages is None:
            continue
        if not isinstance(stages, (list, tuple)) or len(stages) > 3 or any(
            isinstance(item, bool) or not isinstance(item, int) or item not in {1, 2, 3} for item in stages
        ) or len(set(stages)) != len(stages):
            errors.append(f"pipeline settings {field} must contain unique stage indices 1..3")
    return errors


def validate_pipeline_plan_semantics(document: Any) -> list[str]:
    """Validate the deliberate three-stage boundary separately from JSON shape."""

    if not isinstance(document, Mapping):
        return ["pipeline plan must be an object"]
    errors: list[str] = []
    _validate_pipeline_safe_tree(document, "pipeline", errors)
    if not str(document.get("workspace_id", "")).startswith("wsp_") or not str(document.get("project_id", "")).startswith("prj_"):
        errors.append("pipeline plan must carry current-scope opaque workspace/project IDs")
    pattern = document.get("pattern_ref")
    if not isinstance(pattern, Mapping) or pattern.get("ref_type") != "pattern" or not str(pattern.get("ref_id", "")).startswith("ptv_"):
        errors.append("pipeline plan requires a checksum-pinned Pattern Version")
    stages = document.get("stage_contracts")
    if not isinstance(stages, list) or len(stages) != 3 or [item.get("stage_index") for item in stages if isinstance(item, Mapping)] != [1, 2, 3]:
        return errors + ["pipeline plan requires exactly three ordered stage contracts"]
    if any(not isinstance(item, Mapping) for item in stages):
        return errors + ["pipeline stage contract must be an object"]
    stage1, stage2, stage3 = stages
    if stage1.get("stage_type") != "composition" or stage1.get("required") is not True or stage1.get("optional") is not False:
        errors.append("Stage 1 must be required composition")
    if stage1.get("constraints", {}).get("identity_neutral") is not True:
        errors.append("Stage 1 composition must be identity-neutral")
    if "identity" in stage1.get("inputs", ()) or any("identity" in str(key).lower() for key in stage1.get("bindings", {})):
        errors.append("Stage 1 must not bind a Character Identity")
    if stage2.get("stage_type") != "identity_replace" or not {"composition_draft", "identity"}.issubset(set(stage2.get("inputs", ()))):
        errors.append("Stage 2 must replace identity from a composition draft")
    preserve = set(stage2.get("constraints", {}).get("preserve", ()))
    if not {"pose", "camera", "framing", "background_layout"}.issubset(preserve):
        errors.append("Stage 2 must preserve pose/camera/framing/background layout")
    if stage3.get("stage_type") not in {"img2img", "inpaint", "repair", "upscale"}:
        errors.append("Stage 3 must be a polish/repair adapter")
    for stage in stages:
        if stage.get("optional") is True and stage.get("required") is True:
            errors.append("a pipeline stage cannot be both optional and required")
    return errors


def validate_pipeline_invalidation_semantics(document: Any) -> list[str]:
    if not isinstance(document, Mapping):
        return ["pipeline invalidation must be an object"]
    errors: list[str] = []
    _validate_pipeline_safe_tree(document, "invalidation", errors)
    start = document.get("from_stage")
    indices = document.get("invalidated_stage_indices")
    if start not in {1, 2, 3} or list(indices or ()) != list(range(int(start or 4), 4)):
        errors.append("invalidation must include only the selected stage and its downstream stages")
    for intermediate in document.get("retained_intermediates", ()):
        metadata = intermediate.get("cas_ref", {}).get("metadata", {}) if isinstance(intermediate, Mapping) else {}
        if isinstance(metadata, Mapping) and isinstance(metadata.get("stage_index"), int) and metadata["stage_index"] >= int(start or 0):
            errors.append("invalidation cannot retain an intermediate from the invalidated range")
    return errors


def validate_pipeline_rerun_semantics(parent: Any, child: Any, from_stage: int) -> list[str]:
    """Ensure a partial rerun retains immutable upstream stage outputs/checksums."""

    if not isinstance(parent, Mapping) or not isinstance(child, Mapping):
        return ["pipeline rerun parent and child must be objects"]
    errors: list[str] = []
    _validate_pipeline_safe_tree(child, "rerun", errors)
    if from_stage not in {1, 2, 3}:
        return errors + ["rerun from_stage must be 1, 2, or 3"]
    if child.get("parent_run_id") != parent.get("run_id"):
        errors.append("partial rerun must retain parent Run lineage")
    if child.get("invalidation_from_stage") != from_stage or list(child.get("invalidated_stage_indices", ())) != list(range(from_stage, 4)):
        errors.append("partial rerun invalidation range is inconsistent")
    parent_stages = {item.get("stage_index"): item for item in parent.get("stage_runs", ()) if isinstance(item, Mapping)}
    child_stages = {item.get("stage_index"): item for item in child.get("stage_runs", ()) if isinstance(item, Mapping)}
    for index in range(1, from_stage):
        old = parent_stages.get(index, {})
        new = child_stages.get(index, {})
        if old.get("stage_run_id") != new.get("stage_run_id") or old.get("output_refs") != new.get("output_refs"):
            errors.append(f"Stage {index} output/checksum changed during downstream-only rerun")
    if from_stage == 2 and parent.get("identity_ref") != child.get("identity_ref"):
        # A different identity is the one allowed upstream-independent change.
        stage1 = child_stages.get(1, {})
        if stage1.get("input_refs") != parent_stages.get(1, {}).get("input_refs"):
            errors.append("same composition/different identity must not alter Stage 1 inputs")
    return errors


def validate_h3_workflow_controls_semantics(controls: Any, registry: Any | None = None) -> list[str]:
    """Validate selector allowlists separately from the transport shape."""
    if not isinstance(controls, Mapping):
        return ["H3 workflow controls must be an object"]
    errors: list[str] = []
    _validate_pipeline_safe_tree(controls, "h3.workflow_controls", errors)
    stages = controls.get("stage_settings", ())
    stage_names = [item.get("stage") for item in stages if isinstance(item, Mapping)] if isinstance(stages, list) else []
    if len(stage_names) != len(set(stage_names)):
        errors.append("H3 workflow controls contain duplicate stage settings")
    if controls.get("adapter_strength") is not None and controls.get("adapter_id") is None:
        errors.append("H3 workflow control adapter_strength requires adapter_id")
    if registry is None:
        return errors
    if not isinstance(registry, Mapping):
        return errors + ["H3 selector control registry must be an object"]
    supported = set(registry.get("supported_controls", ()))
    field_to_capability = {
        "variation": "variation", "strength": "strength", "denoise": "denoise", "seed": "seed",
        "reference_strength": "reference_strength", "pipeline_preset_id": "pipeline_preset",
        "generation_model_id": "model", "adapter_id": "adapter", "adapter_strength": "adapter",
        "h3_upscale": "h3_upscale",
        "stage_settings": "stage_settings",
    }
    for field, capability in field_to_capability.items():
        value = controls.get(field)
        if field == "stage_settings":
            active = bool(value)
        elif field == "h3_upscale":
            active = isinstance(value, Mapping) and value.get("enabled") is True
        else:
            active = value is not None
        if active and capability not in supported:
            errors.append(f"H3 selector does not support control {capability}")
    allowlists = {
        "pipeline_preset_id": set(registry.get("pipeline_preset_ids", ())),
        "generation_model_id": set(registry.get("model_ids", ())),
        "adapter_id": set(registry.get("adapter_ids", ())),
    }
    for field, allowed in allowlists.items():
        if controls.get(field) is not None and controls.get(field) not in allowed:
            errors.append(f"H3 workflow control {field} is not server-allowlisted")
    stage_registry = {
        item.get("stage"): item for item in registry.get("stage_controls", ()) if isinstance(item, Mapping)
    }
    for item in stages if isinstance(stages, list) else ():
        if not isinstance(item, Mapping):
            continue
        allowed = stage_registry.get(item.get("stage"))
        if not isinstance(allowed, Mapping):
            errors.append(f"H3 stage {item.get('stage')} is not server-allowlisted")
            continue
        supported_stage = set(allowed.get("supported_controls", ()))
        for field in ("enabled", "strength", "denoise", "generation_model_id", "adapter_id"):
            capability = {"generation_model_id": "model", "adapter_id": "adapter"}.get(field, field)
            active = field == "enabled" or item.get(field) is not None
            if active and capability not in supported_stage:
                errors.append(f"H3 stage {item.get('stage')} does not support {capability}")
        if item.get("generation_model_id") is not None and item.get("generation_model_id") not in set(allowed.get("model_ids", ())):
            errors.append(f"H3 stage {item.get('stage')} model is not allowlisted")
        if item.get("adapter_id") is not None and item.get("adapter_id") not in set(allowed.get("adapter_ids", ())):
            errors.append(f"H3 stage {item.get('stage')} adapter is not allowlisted")
    return errors


def validate_h3_binding_lineage_semantics(plan: Any, revision: Any, application: Any) -> list[str]:
    """Ensure execution lineage retains the exact checksum-pinned binding snapshot."""
    if not all(isinstance(value, Mapping) for value in (plan, revision, application)):
        return ["H3 binding lineage resources must be objects"]
    expected = plan.get("asset_bindings")
    if not isinstance(expected, list):
        return ["H3 plan must expose asset_bindings"]
    errors: list[str] = []
    if revision.get("asset_bindings") != expected:
        errors.append("H3 revision asset binding snapshot diverges from its plan")
    if application.get("asset_bindings") != expected:
        errors.append("H3 application asset binding snapshot diverges from its plan")
    return errors


def validate_h3_exact_output(exact_output: Any, kind: str) -> list[str]:
    """Validate official plain-text labels/order without parsing it as JSON."""
    if not isinstance(exact_output, str) or not exact_output.strip():
        return ["H3 exact output must be non-empty plain text"]
    fields = (
        ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
        if kind == "h3_base"
        else ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music")
        if kind == "h3_reference"
        else ()
    )
    if not fields:
        return ["unknown H3 exact output kind"]
    labels = [f"{field}:" for field in fields]
    positions = [exact_output.find(label) for label in labels]
    errors: list[str] = []
    if any(position < 0 for position in positions) or any(exact_output.count(label) != 1 for label in labels):
        errors.append(f"H3 {kind} exact output must contain each official field label exactly once")
    elif positions != sorted(positions):
        errors.append(f"H3 {kind} exact output field labels are out of order")
    if exact_output.lstrip().startswith(("{", "[{") ):
        errors.append("H3 exact output must be plain text, not the internal JSON plan")
    return errors


def _check_transfer_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Pin retrieval analysis dimensions and mutating transfer idempotency."""
    errors: list[str] = []
    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    analytics = paths.get("/api/v1/retrieval/analytics", {}).get("post", {})
    group_by = (
        analytics.get("requestBody", {}).get("content", {}).get("application/json", {})
        .get("schema", {}).get("properties", {}).get("group_by", {})
    )
    expected_groups = ["overall", "workflow", "model", "tag", "dimension", "parameter", "stage", "decision"]
    if group_by.get("maxItems") != len(expected_groups) or group_by.get("items", {}).get("enum") != expected_groups:
        errors.append("openapi retrieval analytics group_by must use the canonical overall/workflow/model/tag/dimension/parameter/stage/decision vocabulary")
    for path in (
        "/api/v1/handoffs/receipts/{receipt_id}/rollback",
        "/api/v1/cases/receipts/{receipt_id}/rollback",
    ):
        body = (
            paths.get(path, {}).get("post", {}).get("requestBody", {}).get("content", {})
            .get("application/json", {}).get("schema", {})
        )
        if "idempotency_key" not in body.get("required", ()):
            errors.append(f"openapi {path} must require an idempotency_key")
    return errors


def _check_video_openapi_contract(document: Mapping[str, Any]) -> list[str]:
    """Pin the non-H3 video resource graph to typed, scope-safe DTOs."""

    errors: list[str] = []
    components = document.get("components", {}) if isinstance(document, Mapping) else {}
    schemas = components.get("schemas", {}) if isinstance(components, Mapping) else {}
    expected_external = {
        "VideoCapabilitiesResponse": "video-capabilities.schema.json",
        "VideoCapability": "video-capability.schema.json",
        "VideoProfile": "video-profile.schema.json",
        "VideoProfilePage": "video-profile-page.schema.json",
        "VideoWorkflowSelection": "video-workflow-selection.schema.json",
        "VideoStageSetting": "video-stage-setting.schema.json",
        "VideoAssetBinding": "video-asset-binding.schema.json",
        "VideoMediaSettings": "video-media-settings.schema.json",
        "VideoPromptProvenance": "video-prompt-provenance.schema.json",
        "VideoReusePlanRequest": "video-reuse-plan-request.schema.json",
        "VideoPlan": "video-plan.schema.json",
        "VideoPlanCreateRequest": "video-plan-requests.schema.json",
        "VideoPlanJob": "video-plan-job.schema.json",
        "VideoPreview": "video-preview.schema.json",
        "VideoPreviewRequest": "video-preview-request.schema.json",
        "VideoApplyRequest": "video-apply-request.schema.json",
        "VideoApplication": "video-application.schema.json",
        "VideoRunRequest": "video-run-request.schema.json",
        "VideoOutput": "video-output.schema.json",
        "VideoJob": "video-job.schema.json",
        "VideoJobPage": "video-job-page.schema.json",
        "VideoHistoryPage": "video-history.schema.json",
        "VideoCancelRequest": "video-cancel-request.schema.json",
        "VideoRetryRequest": "video-retry-request.schema.json",
    }
    for name, filename in expected_external.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        expected = f"https://generation-studio.local/contracts/{filename}"
        if not isinstance(value, Mapping) or value.get("$ref") != expected:
            errors.append(f"openapi video component {name} must reference canonical {filename}")

    required_ids = {
        "VideoCapabilityId": r"^vcap_[A-Za-z0-9_-]{8,160}$",
        "VideoProfileId": r"^vpf_[A-Za-z0-9_-]{8,160}$",
        "VideoPlanId": r"^vpl_[A-Za-z0-9_-]{8,160}$",
        "VideoPreviewId": r"^vpv_[A-Za-z0-9_-]{8,160}$",
        "VideoApplicationId": r"^vapp_[A-Za-z0-9_-]{8,160}$",
        "VideoJobId": r"^vjob_[A-Za-z0-9_-]{8,160}$",
        "VideoOutputId": r"^vout_[A-Za-z0-9_-]{8,160}$",
    }
    for name, pattern in required_ids.items():
        value = schemas.get(name, {}) if isinstance(schemas, Mapping) else {}
        if not isinstance(value, Mapping) or value.get("pattern") != pattern:
            errors.append(f"openapi missing canonical video ID schema {name}")

    paths = document.get("paths", {}) if isinstance(document, Mapping) else {}
    expected_methods = {
        "/api/v1/video/capabilities": {"get"},
        "/api/v1/video/profiles": {"get"},
        "/api/v1/video/plans/natural": {"post"},
        "/api/v1/video/plans/manual": {"post"},
        "/api/v1/video/plans/{video_plan_id}": {"get"},
        "/api/v1/video/plans/{video_plan_id}/reuse": {"post"},
        "/api/v1/video/plans/{video_plan_id}/preview": {"post"},
        "/api/v1/video/previews/{video_preview_id}/apply": {"post"},
        "/api/v1/video/applications/{video_application_id}/run": {"post"},
        "/api/v1/video/jobs": {"get"},
        "/api/v1/video/jobs/{video_job_id}": {"get"},
        "/api/v1/video/jobs/{video_job_id}/cancel": {"post"},
        "/api/v1/video/jobs/{video_job_id}/retry": {"post"},
        "/api/v1/video/history": {"get"},
    }
    for path, methods in expected_methods.items():
        operation = paths.get(path, {}) if isinstance(paths, Mapping) else {}
        for method in methods:
            if not isinstance(operation, Mapping) or method not in operation:
                errors.append(f"openapi missing video operation {method.upper()} {path}")

    def response_ref(path: str, method: str, status: str) -> str | None:
        value = paths.get(path, {}).get(method, {}) if isinstance(paths, Mapping) else {}
        response = value.get("responses", {}).get(status, {}) if isinstance(value, Mapping) else {}
        schema = response.get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(response, Mapping) else {}
        ref = schema.get("$ref") if isinstance(schema, Mapping) else None
        return ref if isinstance(ref, str) else None

    response_contracts = {
        ("/api/v1/video/capabilities", "get", "200"): "VideoCapabilitiesResponse",
        ("/api/v1/video/profiles", "get", "200"): "VideoProfilePage",
        ("/api/v1/video/plans/natural", "post", "202"): "VideoPlanJob",
        ("/api/v1/video/plans/manual", "post", "201"): "VideoPlan",
        ("/api/v1/video/plans/{video_plan_id}", "get", "200"): "VideoPlan",
        ("/api/v1/video/plans/{video_plan_id}/reuse", "post", "201"): "VideoPlan",
        ("/api/v1/video/plans/{video_plan_id}/preview", "post", "200"): "VideoPreview",
        ("/api/v1/video/previews/{video_preview_id}/apply", "post", "202"): "VideoApplication",
        ("/api/v1/video/applications/{video_application_id}/run", "post", "202"): "VideoJob",
        ("/api/v1/video/jobs", "get", "200"): "VideoJobPage",
        ("/api/v1/video/jobs/{video_job_id}", "get", "200"): "VideoJob",
        ("/api/v1/video/jobs/{video_job_id}/cancel", "post", "202"): "VideoJob",
        ("/api/v1/video/jobs/{video_job_id}/retry", "post", "202"): "VideoJob",
        ("/api/v1/video/history", "get", "200"): "VideoHistoryPage",
    }
    for (path, method, status), schema_name in response_contracts.items():
        if response_ref(path, method, status) != f"#/components/schemas/{schema_name}":
            errors.append(f"openapi {method.upper()} {path} must return {schema_name}")

    for path in ("/api/v1/video/capabilities", "/api/v1/video/profiles", "/api/v1/video/jobs", "/api/v1/video/history"):
        operation = paths.get(path, {}).get("get", {}) if isinstance(paths, Mapping) else {}
        refs = {item.get("$ref") for item in operation.get("parameters", ()) if isinstance(item, Mapping)}
        required = {"#/components/parameters/WorkspaceQuery", "#/components/parameters/ProjectQuery"}
        if not required <= refs:
            errors.append(f"openapi {path} must remain current-scope")
        if path != "/api/v1/video/capabilities" and not {"#/components/parameters/CursorQuery", "#/components/parameters/LimitQuery"} <= refs:
            errors.append(f"openapi {path} must publish cursor pagination")
        if path == "/api/v1/video/history" and "#/components/parameters/VideoHistoryStatusQuery" not in refs:
            errors.append("openapi /api/v1/video/history must publish a typed status filter")

    for path in (
        "/api/v1/video/plans/natural", "/api/v1/video/plans/manual",
        "/api/v1/video/plans/{video_plan_id}/reuse",
        "/api/v1/video/plans/{video_plan_id}/preview", "/api/v1/video/previews/{video_preview_id}/apply",
        "/api/v1/video/applications/{video_application_id}/run", "/api/v1/video/jobs/{video_job_id}/cancel",
        "/api/v1/video/jobs/{video_job_id}/retry",
    ):
        operation = paths.get(path, {}).get("post", {}) if isinstance(paths, Mapping) else {}
        body = operation.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {}) if isinstance(operation, Mapping) else {}
        if not isinstance(body, Mapping) or not isinstance(body.get("$ref"), str):
            errors.append(f"openapi {path} must use a canonical typed request schema")
    return errors


def _validate_video_prompt_provenance(document: Mapping[str, Any], provenance: Any) -> list[str]:
    """Validate the immutable assistant lineage embedded in a natural plan.

    The JSON Schema pins field shape and identifier prefixes.  These checks
    correlate the provenance to the plan so a provider/model or context can
    not be silently substituted after an assistant revision was generated.
    """

    if not isinstance(provenance, Mapping):
        return ["natural video plan requires prompt_provenance"]
    errors: list[str] = []
    source = provenance.get("source")
    parent_revision = provenance.get("parent_prompt_revision_id")
    if source == "generated" and parent_revision is not None:
        errors.append("generated prompt provenance must not have a parent revision")
    if source in {"edited", "reused"} and not isinstance(parent_revision, str):
        errors.append("edited/reused prompt provenance requires a parent revision")
    if source not in {"generated", "edited", "reused"}:
        errors.append("prompt provenance source is invalid")
    current_revision = provenance.get("prompt_revision_id")
    if parent_revision is not None and parent_revision == current_revision:
        errors.append("prompt provenance parent revision must differ from current revision")

    checksum_pattern = re.compile(r"^[a-f0-9]{64}$")
    for field in ("input_checksum", "output_checksum"):
        value = provenance.get(field)
        if not isinstance(value, str) or not checksum_pattern.fullmatch(value):
            errors.append(f"prompt provenance {field} must be a SHA-256 checksum")

    expected_provider = document.get("provider_id")
    expected_model = document.get("model_id")
    if not isinstance(expected_provider, str) or provenance.get("provider_id") != expected_provider:
        errors.append("prompt provenance provider_id must match the video plan")
    if not isinstance(expected_model, str) or provenance.get("model_id") != expected_model:
        errors.append("prompt provenance model_id must match the video plan")

    refs = provenance.get("context_refs")
    asset_ids = provenance.get("context_asset_ids")
    output_ids = provenance.get("context_output_version_ids")
    if not isinstance(refs, list) or not isinstance(asset_ids, list) or not isinstance(output_ids, list):
        errors.append("prompt provenance context refs and ID arrays are required")
    else:
        ref_assets = {item.get("source_id") for item in refs if isinstance(item, Mapping) and item.get("source_type") == "asset"}
        ref_outputs = {item.get("source_id") for item in refs if isinstance(item, Mapping) and item.get("source_type") == "output_version"}
        if ref_assets != set(asset_ids):
            errors.append("prompt provenance context_asset_ids must match asset context_refs")
        if ref_outputs != set(output_ids):
            errors.append("prompt provenance context_output_version_ids must match output context_refs")
        if len(ref_assets) != len([item for item in refs if isinstance(item, Mapping) and item.get("source_type") == "asset"]):
            errors.append("prompt provenance asset context refs must be unique")
        if len(ref_outputs) != len([item for item in refs if isinstance(item, Mapping) and item.get("source_type") == "output_version"]):
            errors.append("prompt provenance output context refs must be unique")

    raw_ref = provenance.get("raw_output_ref")
    if isinstance(raw_ref, Mapping):
        if raw_ref.get("source_type") == "prompt_revision" and raw_ref.get("source_id") not in {current_revision, parent_revision}:
            errors.append("prompt provenance raw prompt revision ref must match current or parent revision")
        if not isinstance(raw_ref.get("checksum"), str) or not checksum_pattern.fullmatch(raw_ref["checksum"]):
            errors.append("prompt provenance raw_output_ref must pin a SHA-256 checksum")
    elif raw_ref is not None:
        errors.append("prompt provenance raw_output_ref must be an object or null")

    version_refs = document.get("version_refs")
    if not isinstance(version_refs, Mapping):
        errors.append("prompt provenance requires version-pinned assistant refs")
    else:
        output_format = version_refs.get("output_format")
        if isinstance(output_format, Mapping) and output_format.get("purpose") not in {"video_prompt", "improve_prompt"}:
            errors.append("video prompt provenance requires a video output format ref")
    return errors


def validate_video_plan_semantics(document: Any) -> list[str]:
    """Validate cross-field invariants for a typed non-H3 video plan.

    JSON Schema intentionally handles transport shape only.  This function
    rejects mismatched Picture/Video/Audio roles, checksum-free bindings,
    duplicate stage controls, unsafe media settings, and scope drift before a
    plan can become an application or Run.
    """

    if not isinstance(document, Mapping):
        return ["video plan must be an object"]
    errors: list[str] = []
    if document.get("purpose") != "video_prompt":
        errors.append("video plan purpose must be video_prompt")
    mode = document.get("mode")
    if mode == "natural" and not isinstance(document.get("natural_request"), str):
        errors.append("natural video plan requires natural_request")
    if mode == "natural" and not isinstance(document.get("version_refs"), Mapping):
        errors.append("natural video plan requires version-pinned assistant refs")
    if mode == "natural":
        errors.extend(_validate_video_prompt_provenance(document, document.get("prompt_provenance")))
    if mode == "manual" and not isinstance(document.get("prompt"), str):
        errors.append("manual video plan requires prompt")
    if mode == "manual" and document.get("version_refs") not in (None, {}):
        errors.append("manual video plan must not claim unobserved assistant refs")
    if mode == "manual" and document.get("prompt_provenance") is not None:
        errors.append("manual video plan must not claim prompt provenance")
    selection = document.get("workflow_selection")
    if not isinstance(selection, Mapping):
        errors.append("video plan requires typed workflow_selection")
    else:
        required_selection = (
            "workflow_selector_id", "workflow_version_id", "render_profile_id", "generation_model_id",
            "stage_settings", "named_parameters",
        )
        for field in required_selection:
            if field not in selection:
                errors.append(f"video workflow_selection missing {field}")
        stages = selection.get("stage_settings", [])
        if isinstance(stages, list):
            seen_stages: set[Any] = set()
            for stage in stages:
                if not isinstance(stage, Mapping):
                    continue
                name = stage.get("stage")
                if name in seen_stages:
                    errors.append("video stage_settings must be unique by stage")
                seen_stages.add(name)
                for field in ("strength", "denoise"):
                    value = stage.get(field)
                    if value is not None and (not isinstance(value, (int, float)) or not 0 <= value <= 1):
                        errors.append(f"video {field} must be between 0 and 1")

    def check_binding(binding: Any, index: int) -> None:
        if not isinstance(binding, Mapping):
            errors.append(f"video asset binding {index} must be an object")
            return
        role = binding.get("role")
        media_type = binding.get("media_type")
        expected = {
            "first_frame": ("image", "Picture"), "last_frame": ("image", "Picture"),
            "reference_picture": ("image", "Picture"), "reference_video": ("video", "Video"),
            "reference_audio": ("audio", "Audio"),
        }.get(role)
        if expected is None:
            errors.append(f"video asset binding {index} has unknown role")
        else:
            expected_media, label_prefix = expected
            if media_type != expected_media:
                errors.append(f"video {role} binding must use media_type={expected_media}")
            label = binding.get("label")
            if not isinstance(label, str) or not re.fullmatch(rf"<{label_prefix} [1-9][0-9]*>", label):
                errors.append(f"video {role} binding label must use <{label_prefix} N>")
        checksum_value = binding.get("source_checksum")
        if not isinstance(checksum_value, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum_value):
            errors.append(f"video asset binding {index} must pin a SHA-256 checksum")

    bindings = document.get("asset_bindings", [])
    if not isinstance(bindings, list):
        errors.append("video asset_bindings must be an array")
    else:
        for index, binding in enumerate(bindings):
            check_binding(binding, index)

    media = document.get("media_settings")
    if not isinstance(media, Mapping):
        errors.append("video plan requires media_settings")
    else:
        duration = media.get("duration_ms")
        fps = media.get("fps")
        if not isinstance(duration, int) or duration <= 0:
            errors.append("video duration_ms must be positive")
        if not isinstance(fps, (int, float)) or fps <= 0:
            errors.append("video fps must be positive")
        audio = media.get("audio")
        if isinstance(audio, Mapping) and audio.get("enabled") and audio.get("codec") == "none":
            errors.append("enabled video audio cannot use codec=none")
        poster = media.get("poster")
        if (
            isinstance(poster, Mapping)
            and poster.get("mode") == "source_asset"
            and (
                not isinstance(poster.get("asset_id"), str)
                or not isinstance(poster.get("source_checksum"), str)
            )
        ):
            errors.append("source_asset poster requires asset_id and source_checksum")
    if not isinstance(document.get("plan_checksum"), str) and "plan_checksum" in document:
        errors.append("video plan checksum must be a string")
    return errors


def validate_video_output_semantics(document: Any) -> list[str]:
    """Check immutable video output route and lineage relationships."""

    if not isinstance(document, Mapping):
        return ["video output must be an object"]
    errors: list[str] = []
    if document.get("immutable") is not True:
        errors.append("video output must be immutable")
    asset_id = document.get("asset_id")
    if document.get("content_url") != f"/api/v1/assets/{asset_id}/content":
        errors.append("video output content_url must reference its asset_id")
    if document.get("mime_type") not in {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "video/other"}:
        errors.append("video output mime_type must be a video MIME type")
    lineage = document.get("lineage")
    if not isinstance(lineage, Mapping):
        errors.append("video output requires lineage")
    else:
        if lineage.get("video_plan_id") is None or lineage.get("video_application_id") is None:
            errors.append("video output lineage must point to plan and application")
    return errors


def validate_identity_strategy_semantics(document: Any, *, for_publish: bool = False) -> list[str]:
    """Validate immutable Identity Strategy profile gates and provenance.

    JSON Schema describes the wire shape; these cross-field checks keep an
    unverified adapter/model/workflow combination from being published and
    ensure every slot references the exact immutable Identity Version refs.
    """

    if not isinstance(document, Mapping):
        return ["identity strategy profile must be an object"]
    errors: list[str] = []
    if document.get("immutable") is not True:
        errors.append("identity strategy profile must be immutable")
    checksum = document.get("checksum")
    if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
        errors.append("identity strategy checksum must be a lowercase SHA-256")
    assignments = document.get("slot_assignments")
    seen_assignments: set[str] = set()
    if not isinstance(assignments, list):
        errors.append("identity strategy slot_assignments must be an array")
    else:
        for index, assignment in enumerate(assignments):
            if not isinstance(assignment, Mapping):
                errors.append(f"identity strategy slot assignment {index} must be an object")
                continue
            assignment_id = assignment.get("assignment_id")
            if not isinstance(assignment_id, str) or not re.fullmatch(r"isa_[A-Za-z0-9_-]{8,160}", assignment_id):
                errors.append(f"identity strategy slot assignment {index} requires an opaque isa_ ID")
            elif assignment_id in seen_assignments:
                errors.append(f"identity strategy slot assignment {assignment_id} is duplicated")
            else:
                seen_assignments.add(assignment_id)
            reference_ids = assignment.get("reference_ids")
            if not isinstance(reference_ids, list) or not reference_ids:
                errors.append(f"identity strategy slot assignment {index} requires reference_ids")
            elif len(reference_ids) != len(set(reference_ids)):
                errors.append(f"identity strategy slot assignment {index} reference_ids must be unique")
            else:
                for reference_id in reference_ids:
                    if not isinstance(reference_id, str) or not re.fullmatch(r"ref_[A-Za-z0-9_-]{8,160}", reference_id):
                        errors.append(f"identity strategy slot assignment {index} has a non-reference ID")
    calibration_status = document.get("calibration_status")
    calibration_results = document.get("calibration_results")
    if calibration_status == "verified":
        if not isinstance(calibration_results, Mapping) or not calibration_results:
            errors.append("verified identity strategy requires calibration_results")
        if not isinstance(document.get("calibrated_at"), str):
            errors.append("verified identity strategy requires calibrated_at")
    if for_publish:
        if document.get("compatibility_status") != "verified":
            errors.append("publishing an identity strategy requires verified compatibility")
        if calibration_status != "verified":
            errors.append("publishing an identity strategy requires verified calibration")
    forbidden = {"raw_graph", "graph_json", "filesystem_path", "absolute_path", "secret", "token", "credential"}
    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if str(key).lower() in forbidden:
                    errors.append(f"identity strategy exposes forbidden field {key}")
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(document)
    return errors


def validate_asset_content_route_semantics(document: Any) -> list[str]:
    """Bind a server-issued relative content URL to the immutable Asset ID."""

    if not isinstance(document, Mapping):
        return ["Asset metadata must be an object"]
    asset_id = document.get("asset_id")
    content_url = document.get("content_url")
    if not isinstance(asset_id, str) or content_url != f"/api/v1/assets/{asset_id}/content":
        return ["Asset content_url must be the canonical route for asset_id"]
    return []


def validate_job_asset_route_semantics(document: Any) -> list[str]:
    """Keep hydrated Job output IDs and protected content routes aligned."""

    if not isinstance(document, Mapping):
        return ["Job must be an object"]
    ids = document.get("output_asset_ids")
    routes = document.get("output_asset_urls")
    if not isinstance(ids, list) or not isinstance(routes, list):
        return ["Job output asset IDs/routes must be arrays"]
    expected = [f"/api/v1/assets/{asset_id}/content" for asset_id in ids]
    return [] if routes == expected else ["Job output_asset_urls must positionally match output_asset_ids"]


def validate_retrieval_query_semantics(document: Any) -> list[str]:
    """Validate filter relationships that JSON Schema cannot compare."""

    if not isinstance(document, Mapping):
        return ["retrieval query must be an object"]
    errors: list[str] = []
    score_min = document.get("score_min")
    score_max = document.get("score_max")
    if isinstance(score_min, (int, float)) and isinstance(score_max, (int, float)) and score_min > score_max:
        errors.append("retrieval score_min must not exceed score_max")
    created_after = document.get("created_after")
    created_before = document.get("created_before")
    if isinstance(created_after, str) and isinstance(created_before, str):
        try:
            start = datetime.fromisoformat(created_after)
            end = datetime.fromisoformat(created_before)
            if start > end:
                errors.append("retrieval created_after must not exceed created_before")
        except ValueError:
            # The JSON Schema format checker reports malformed timestamps.
            pass
    if document.get("tag_mode") == "all" and not document.get("tags"):
        errors.append("retrieval tag_mode=all requires at least one tag")
    return errors


def validate_case_scope_remap_semantics(document: Any, source_ids: set[str] | None = None) -> list[str]:
    """Require one-to-one, type-preserving remaps over selected bundle IDs."""

    if not isinstance(document, Mapping):
        return ["Case scope remap must be an object"]
    id_map = document.get("id_map")
    if not isinstance(id_map, Mapping):
        return ["Case scope remap id_map must be an object"]
    errors: list[str] = []
    targets: set[str] = set()
    for source, target in id_map.items():
        if not isinstance(source, str) or not isinstance(target, str):
            errors.append("Case scope remap IDs must be strings")
            continue
        source_prefix = source.split("_", 1)[0]
        target_prefix = target.split("_", 1)[0]
        if source_prefix != target_prefix:
            errors.append(f"Case scope remap must preserve source type: {source_prefix}->{target_prefix}")
        if source_ids is not None and source not in source_ids:
            errors.append(f"Case scope remap references an unknown source ID: {source}")
        if target in targets:
            errors.append(f"Case scope remap target is duplicated: {target}")
        targets.add(target)
    return errors


def validate_analytics_report_semantics(document: Any) -> list[str]:
    """Cross-check report sample and explicit status bucket totals."""

    if not isinstance(document, Mapping):
        return ["analytics report must be an object"]
    errors: list[str] = []
    buckets = document.get("status_buckets")
    sample_size = document.get("sample_size")
    if isinstance(buckets, Mapping) and isinstance(sample_size, int):
        values = tuple(buckets.get(key) for key in ("succeeded", "failed", "cancelled", "quarantined"))
        if all(isinstance(value, int) for value in values) and sum(values) != sample_size:
            errors.append("analytics status_buckets must sum to sample_size")
    return errors


def validate_structured_command_semantics(document: Any, schema: dict[str, Any]) -> list[str]:
    """Apply semantic constraints that Draft 2020-12 cannot express.

    ``uniqueItems`` compares complete objects, while the domain and database
    enforce uniqueness on the ``(source_type, source_ref_version_id)``
    projection.  The vendor extension in the canonical schema documents that
    key and this validator rejects both exact duplicates and checksum
    conflicts for it.
    """

    errors: list[str] = []
    if not isinstance(document, Mapping):
        return errors
    source_schema = schema.get("properties", {}).get("source_refs", {})
    unique_by = source_schema.get("x-unique-by")
    if not isinstance(unique_by, list) or not unique_by:
        return errors
    source_refs = document.get("source_refs")
    if not isinstance(source_refs, list):
        return errors
    seen: dict[tuple[Any, ...], tuple[int, Any]] = {}
    for index, source_ref in enumerate(source_refs):
        if not isinstance(source_ref, Mapping):
            continue
        key = tuple(source_ref.get(field) for field in unique_by)
        if any(value is None for value in key):
            continue
        checksum = source_ref.get("checksum")
        previous = seen.get(key)
        if previous is None:
            seen[key] = (index, checksum)
            continue
        previous_index, previous_checksum = previous
        if previous_checksum != checksum:
            errors.append(
                "structured-command source_refs checksum conflict for "
                f"{tuple(unique_by)} at indexes {previous_index} and {index}"
            )
        else:
            errors.append(
                "structured-command source_refs duplicate for "
                f"{tuple(unique_by)} at indexes {previous_index} and {index}"
            )
    return errors


def _validate_contract_samples(schemas: dict[str, Any]) -> list[str]:
    """Exercise each JSON Schema with a minimal, prefix-correct instance."""
    if Draft202012Validator is None:
        return []
    zero = "0" * 64
    ids = {
        prefix: f"{prefix}_" + "a" * 12
        for prefix in (
            "wfd", "wfv", "cap", "ast", "out", "outv", "man", "run", "wsp", "prj", "cmd", "prn", "rec", "ses", "rtf", "arv",
            "idp", "idv", "pat", "ptv", "pts", "rpf", "wsl", "cmp", "bat", "bti", "pmt", "gal", "cpr", "cwr", "eva", "rev", "prm",
            "isp", "isa", "ref",
            "llp", "lmd", "pgj", "pdr", "prv", "siv", "fsv", "ofv", "wfp", "wrk",
            "h3g", "h3j", "h3p", "h3v", "h3c", "h3r", "h3a",
            "pip", "prun", "sgr", "stg", "ppl", "gmd", "wad",
            "hpr", "hrec", "imp", "bun", "cbe", "cip", "crec", "cimp",
            "vcap", "vpf", "vpl", "vpv", "vapp", "vjob", "vout",
        )
    }
    now = "2026-08-08T00:00:00Z"
    h3_workflow_controls = {
        "variation": 0.25, "strength": 1.0, "denoise": 0.4, "seed": 101,
        "reference_strength": 0.8, "pipeline_preset_id": ids["ppl"],
        "generation_model_id": ids["gmd"], "adapter_id": ids["wad"],
        "duration_seconds": 10.0, "adapter_strength": 0.65,
        "stage_settings": [{"stage": "repair", "enabled": True, "strength": 0.7,
                            "denoise": 0.25, "generation_model_id": ids["gmd"], "adapter_id": ids["wad"]}],
    }
    pipeline_binding = {"ref_type": "pattern", "ref_id": ids["ptv"], "checksum": zero, "role": "pattern"}
    pipeline_identity = {"ref_type": "identity", "ref_id": ids["idv"], "checksum": zero, "role": "identity"}
    pipeline_identity_source = {"source_type": "identity_version", "source_id": ids["idv"], "mode": "change"}
    pipeline_identity_binding = {
        "source_type": "identity_version",
        "identity_version_id": ids["idv"],
        "identity_version_checksum": zero,
        "backing_assets": [{"asset_id": ids["ast"], "checksum": zero}],
        "workspace_id": ids["wsp"],
        "project_id": ids["prj"],
        "ready": True,
        "binding_checksum": zero,
    }
    pipeline_crop = {"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.7}
    pipeline_settings = {
        "crop": pipeline_crop, "denoise": 0.25, "skip_optional_stages": [], "pin_intermediate": [1],
    }
    pipeline_stages = [
        {
            "stage_id": ids["stg"], "stage_index": 1, "stage_type": "composition",
            "adapter": "fake.composition.v1", "workflow_definition_version": ids["wfv"],
            "inputs": ["pattern"], "outputs": ["composition_draft"], "bindings": {},
            "constraints": {"identity_neutral": True}, "capability_requirements": [], "retry_policy": {},
            "optional": False, "required": True,
        },
        {
            "stage_id": ids["stg"] + "b", "stage_index": 2, "stage_type": "identity_replace",
            "adapter": "fake.identity_replace.v1", "workflow_definition_version": ids["wfv"],
            "inputs": ["composition_draft", "identity"], "outputs": ["character_replaced"], "bindings": {},
            "constraints": {"preserve": ["pose", "camera", "framing", "background_layout"]},
            "capability_requirements": [], "retry_policy": {}, "optional": False, "required": True,
        },
        {
            "stage_id": ids["stg"] + "c", "stage_index": 3, "stage_type": "repair",
            "adapter": "fake.repair.v1", "workflow_definition_version": ids["wfv"],
            "inputs": ["character_replaced"], "outputs": ["final_output"], "bindings": {},
            "constraints": {"repair": True}, "capability_requirements": [], "retry_policy": {},
            "optional": True, "required": False,
        },
    ]
    pipeline_intermediate = {
        "output_id": ids["out"], "asset_id": ids["ast"], "checksum": zero,
        "stage_run_id": ids["sgr"], "manifest_id": ids["man"], "kind": "intermediate",
        "source_output_id": None, "pinned": True,
        "cas_ref": {"asset_id": ids["ast"], "checksum": zero, "storage_key": "cas/" + zero,
                    "kind": "intermediate", "stage_run_id": ids["sgr"], "pinned": True,
                    "metadata": {"stage_index": 1}},
    }
    pipeline_stage_run = {
        "stage_run_id": ids["sgr"], "pipeline_run_id": ids["prun"], "run_id": ids["run"],
        "stage_index": 1, "stage_type": "composition", "contract": pipeline_stages[0],
        "input_refs": [pipeline_binding], "output_refs": [pipeline_intermediate], "manifest_id": ids["man"],
        "status": "succeeded", "attempt": 1, "fencing_token": 1, "lease_owner": None,
        "lease_expires_at": None, "cancel_requested": False, "error_code": None, "error_detail": None,
        "skipped": False, "pinned_intermediate": True, "reused_from_stage_run_id": None,
        "invalidated_reason": None,
    }
    samples: dict[str, Any] = {
        "provenance.schema.json": {"value": 1, "provenance": "exact"},
        "workflow-definition.schema.json": {
            "schema_version": "1.0", "workflow_id": ids["wfd"], "version": 1, "label": "fake",
            "definition_hash": zero, "inputs": [], "outputs": [{"name": "image", "kind": "image", "required": True}],
            "capabilities": [ids["cap"]], "compiler_version": "fake/1",
        },
        "execution-manifest.schema.json": {
            "schema_version": "1.0", "manifest_id": ids["man"], "run_id": ids["run"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "created_at": now,
            "workflow": {"workflow_id": ids["wfd"], "version": 1, "definition_hash": zero, "compiled_graph_hash": zero},
            "inputs": [{"type": "asset", "id": ids["ast"], "checksum": zero}],
            "outputs": [], "parameters": {"prompt": "", "negative_prompt": "", "seed": 1},
            "image_semantics": {"characters": [], "preserve_character_order": True, "image_to_image": None, "inpaint": None, "vibes": []},
            "compiler_version": "fake/1", "manifest_checksum": zero,
        },
        "image-generation-semantics.schema.json": {
            "characters": [{
                "label": "Mika",
                "prompt": "girl, red hair",
                "negative_prompt": "blue hair",
                "position": {"x": 0.25, "y": 0.55},
            }],
            "preserve_character_order": True,
            "image_to_image": None,
            "inpaint": None,
            "vibes": [],
        },
        "asset-metadata.schema.json": {
            "schema_version": "1.0", "asset_id": ids["ast"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "kind": "image", "mime_type": "image/png", "checksum": zero, "byte_size": 1,
            "content_url": f"/api/v1/assets/{ids['ast']}/content",
            "storage_key": "objects/sha256/00/00/" + zero, "state": "ready",
            "provenance": {"checksum": {"value": zero, "provenance": "exact"}}, "created_at": now,
        },
        "output-version.schema.json": {
            "schema_version": "1.0", "output_id": "out_" + "a" * 12, "output_version_id": ids["outv"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "asset_id": ids["ast"], "run_id": ids["run"],
            "manifest_id": ids["man"], "version": 1, "checksum": zero,
            "immutable": True, "created_at": now,
        },
        "structured-command.schema.json": {
            "schema_version": "1.0", "command_id": ids["cmd"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "principal_id": ids["prn"], "command_type": "generate",
            "source_refs": [{"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero}],
            "constraints": {}, "idempotency_key": "foundation-sample-001", "return_mode": "json",
            "input_checksum": zero, "status": "draft", "receipt_id": None,
        },
        "auth-session-request.schema.json": {
            "schema_version": "1.0", "grant_type": "bootstrap_token",
            "bootstrap_token": "bst_" + "b" * 16,
        },
        "auth-session.schema.json": {
            "session_id": ids["ses"], "family_id": ids["rtf"], "principal_id": ids["prn"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "role": "editor",
            "policy_version": 1, "generation": 0,
            "access_expires_at": now, "refresh_expires_at": "2026-09-08T00:00:00Z",
        },
        "auth-token-response.schema.json": {
            "schema_version": "1.0", "token_type": "Bearer",
            "access_token": "sta_" + "a" * 32, "refresh_token": "str_" + "b" * 48,
            "session": {
                "session_id": ids["ses"], "family_id": ids["rtf"], "principal_id": ids["prn"],
                "workspace_id": ids["wsp"], "project_id": ids["prj"], "role": "editor",
                "policy_version": 1, "generation": 0,
                "access_expires_at": now, "refresh_expires_at": "2026-09-08T00:00:00Z",
            },
        },
        "auth-refresh-request.schema.json": {
            "schema_version": "1.0", "refresh_token": "str_" + "c" * 48,
        },
        "auth-signout-request.schema.json": {
            "schema_version": "1.0", "refresh_token": "str_" + "d" * 48,
            "reason": "user_sign_out",
        },
        "auth-signout-response.schema.json": {
            "schema_version": "1.0", "revoked": True,
        },
        "auth-revocation-request.schema.json": {
            "schema_version": "1.0", "action": "session", "session_id": ids["ses"],
            "reason": "operator_request", "idempotency_key": "auth-revoke-sample-001",
        },
        "auth-revocation-receipt.schema.json": {
            "receipt_id": ids["arv"], "action": "session", "session_id": ids["ses"],
            "family_id": None, "revoked": True, "revoked_at": now, "generation": 0,
        },
        "asset-upload.schema.json": {
            "schema_version": "1.0", "asset_id": ids["ast"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "kind": "image", "mime_type": "image/png", "filename": "reference.png", "checksum": zero, "byte_size": 1,
            "storage_key": "objects/sha256/00/00/" + zero, "state": "ready",
            "provenance": {"checksum": {"value": zero, "provenance": "exact"}}, "created_at": now,
        },
        "identity-pack.schema.json": {
            "identity_pack_id": ids["idp"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "label": "character",
            "promptless": True,
            "references": [
                {"reference_id": ids["ref"], "asset_id": ids["ast"], "role": "face", "weight": 1.0, "decision": "approved"},
                {"reference_id": ids["ref"] + "b", "asset_id": ids["ast"], "role": "body", "weight": 0.8, "decision": "approved"},
                {"reference_id": ids["ref"] + "c", "asset_id": ids["ast"], "role": "style", "weight": 0.5, "decision": "rejected"},
            ],
            "created_at": now,
        },
        "identity-pack-version.schema.json": {
            "identity_version_id": ids["idv"], "identity_pack_id": ids["idp"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "version": 1, "checksum": zero, "immutable": True,
            "references": [
                {"reference_id": ids["ref"], "asset_id": ids["ast"], "role": "face", "weight": 1.0, "decision": "approved"},
                {"reference_id": ids["ref"] + "b", "asset_id": ids["ast"], "role": "body", "weight": 0.8, "decision": "approved"},
                {"reference_id": ids["ref"] + "c", "asset_id": ids["ast"], "role": "style", "weight": 0.5, "decision": "rejected"},
            ],
            "strategy_profile_id": None, "traits": [], "must_preserve": [], "may_vary": [], "avoid": [],
            "prompt": "", "negative_prompt": "", "lora_asset_id": None,
            "status": "draft", "created_at": now,
        },
        "identity-strategy-profile.schema.json": {
            "strategy_profile_id": ids["isp"], "identity_version_id": ids["idv"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "version": 1, "adapter_id": "adapter.fake.identity.v1", "model_id": "gmd_aaaaaaaaaaaa", "workflow_version_id": ids["wfv"],
            "compatibility_status": "unverified", "compatibility": {}, "reference_strength": 1.0,
            "slot_assignments": [{"assignment_id": ids["isa"], "slot": "subject", "reference_ids": [ids["ref"]], "weight": 1.0, "required": True}],
            "calibration_status": "unverified", "calibration_results": {}, "prompt": "", "negative_prompt": "", "lora_asset_id": None,
            "checksum": zero, "immutable": True, "created_at": now, "calibrated_at": None,
        },
        "identity-strategy-profile-create.schema.json": {
            "adapter_id": "adapter.fake.identity.v1", "model_id": "gmd_aaaaaaaaaaaa", "workflow_version_id": ids["wfv"],
            "compatibility_status": "unverified", "compatibility": {}, "reference_strength": 1.0,
            "slot_assignments": [], "calibration_status": "unverified", "calibration_results": {}, "prompt": "", "negative_prompt": "", "lora_asset_id": None,
            "idempotency_key": "identity-strategy-create-001",
        },
        "identity-strategy-profile-verify.schema.json": {
            "calibration_results": {"source": "fake", "score": 0.9}, "compatibility": {"compatible": True}, "idempotency_key": "identity-strategy-verify-001",
        },
        "identity-strategy-publish.schema.json": {"strategy_profile_id": ids["isp"], "successor_version_id": None, "idempotency_key": "identity-strategy-publish-001"},
        "identity-strategy-profile-page.schema.json": {"scope": {"workspace_id": ids["wsp"], "project_id": ids["prj"]}, "items": [], "next_cursor": None},
        "pattern.schema.json": {
            "pattern_id": ids["pat"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "label": "pattern",
            "versions": [], "created_at": now,
        },
        "pattern-version.schema.json": {
            "pattern_version_id": ids["ptv"], "pattern_id": ids["pat"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "version": 1, "checksum": zero, "immutable": True,
            "definition": {"take": ["keep pose"], "do_not_take": ["bad crop"], "composition": {"pose": "standing"}, "character_slots": ["slot_aaaaaaaaaaaa"]},
            "status": "draft", "created_at": now,
        },
        "pattern-set.schema.json": {
            "pattern_set_id": ids["pts"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "label": "set",
            "pattern_version_ids": [ids["ptv"]], "ordering": [ids["ptv"]], "keep_change_preview": {"keep": {"pose": ["keep"]}}, "status": "draft", "created_at": now,
        },
        "render-profile.schema.json": {
            "render_profile_id": ids["rpf"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "label": "fake profile",
            "workflow_version_id": ids["wfv"], "capability_ids": [ids["cap"]], "available": True, "enabled": True, "created_at": now,
        },
        "workflow-selector.schema.json": {
            "selector_id": ids["wsl"], "render_profile_id": ids["rpf"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "workflow_version_id": ids["wfv"], "capability_ids": [ids["cap"]], "preflight": "ready",
        },
        "compose-preview.schema.json": {
            "compose_plan_id": ids["cmp"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "identity_version_id": ids["idv"],
            "pattern_version_ids": [ids["ptv"]], "render_profile_id": ids["rpf"],
            "matrix": [{"pattern_version_id": ids["ptv"], "seed": 1, "item_key": "cmpi_aaaaaaaaaaaa"}], "immutable": True, "created_at": now,
        },
        "batch.schema.json": {
            "batch_id": ids["bat"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "compose_plan_id": ids["cmp"], "status": "preview",
            "items": [{"batch_item_id": ids["bti"], "prompt_id": ids["pmt"], "pattern_version_id": ids["ptv"], "identity_version_id": ids["idv"], "seed": 1, "status": "ingested", "output_version_id": ids["outv"], "source": {"source_type": "batch", "source_id": ids["bti"], "manifest_id": ids["man"], "parent_run_id": None}}],
            "total": 1, "completed": 0, "failed": 0, "cancelled": 0, "created_at": now, "updated_at": now,
        },
        "gallery.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "items": [], "has_more": False,
        },
        "compare.schema.json": {
            "compare_id": ids["cpr"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "group_by": "pattern", "gallery_ids": [ids["gal"], ids["gal"] + "b"],
            "source_snapshots": [
                {"gallery_id": ids["gal"], "source_type": "output_version", "source_id": ids["outv"], "checksum": zero,
                 "workspace_id": ids["wsp"], "project_id": ids["prj"], "immutable": True, "backing_asset_id": ids["ast"], "backing_asset_checksum": zero,
                 "output_version_id": ids["outv"], "run_id": ids["run"], "manifest_id": ids["man"], "pattern_version_id": ids["ptv"], "stage": "final", "state": "ready"},
                {"gallery_id": ids["gal"] + "b", "source_type": "asset", "source_id": ids["ast"], "checksum": zero,
                 "workspace_id": ids["wsp"], "project_id": ids["prj"], "immutable": True, "backing_asset_id": ids["ast"], "backing_asset_checksum": zero, "stage": "input", "state": "ready"},
            ],
            "comparison_checksum": zero, "winner_gallery_id": None, "winner": None, "winner_snapshot": None,
            "evaluation_id": None, "receipt_id": None, "receipt_lineage": None,
            "idempotency_key": None, "request_digest": None, "immutable": True, "status": "open", "created_at": now, "updated_at": None,
        },
        "evaluation-receipt.schema.json": {
            "receipt_id": ids["cwr"], "compare_id": ids["cpr"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "evaluator_principal_id": ids["prn"],
            "gallery_ids": [ids["gal"], ids["gal"] + "b"],
            "source_snapshots": [
                {"gallery_id": ids["gal"], "source_type": "output_version", "source_id": ids["outv"], "checksum": zero, "workspace_id": ids["wsp"], "project_id": ids["prj"], "immutable": True},
                {"gallery_id": ids["gal"] + "b", "source_type": "asset", "source_id": ids["ast"], "checksum": zero, "workspace_id": ids["wsp"], "project_id": ids["prj"], "immutable": True},
            ],
            "comparison_checksum": zero, "expected_comparison_checksum": zero, "winner_gallery_id": ids["gal"],
            "winner_source_snapshot": {"gallery_id": ids["gal"], "source_type": "output_version", "source_id": ids["outv"], "checksum": zero, "workspace_id": ids["wsp"], "project_id": ids["prj"], "immutable": True},
            "evaluation_id": ids["eva"], "idempotency_key": "compare-winner-sample-001", "request_digest": zero, "decision_sequence": 1, "immutable": True, "created_at": now,
        },
        "evaluation.schema.json": {
            "evaluation_id": ids["eva"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "source_snapshot": {"gallery_id": ids["gal"], "source_type": "output_version", "source_id": ids["outv"], "checksum": zero, "workspace_id": ids["wsp"], "project_id": ids["prj"], "immutable": True},
            "decision": "Good", "score": 1.0, "reason": "fixture", "dimension": {"overall": 1.0}, "tags": ["fixture"],
            "evaluator": ids["prn"], "winner": True, "created_at": now,
        },
        "revision.schema.json": {
            "revision_id": ids["rev"], "parent_run_id": ids["run"], "child_run_id": ids["run"], "parent_manifest_id": ids["man"], "child_manifest_id": ids["man"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "kind": "reroll", "changes": {"seed": 2}, "seed_only": True, "created_at": now,
        },
        "manifest-diff.schema.json": {
            "parent_manifest_id": ids["man"], "child_manifest_id": ids["man"], "changed": {"seed": {"before": 1, "after": 2}}, "unchanged": ["identity_version_id"], "seed_only": True,
        },
        "assistant-capability.schema.json": {
            "provider_id": ids["llp"], "server_issued": True, "label": "Fake provider", "provider_kind": "fake", "kind": "fake",
            "requires_credential": False, "requires_external_egress": False, "managed_runtime": False, "supports_cost_budget": False, "enabled": True,
            "models": [{"model_id": ids["lmd"], "server_issued": True, "verification": "fake", "label": "Fake model", "capabilities": ["structured_output", "image_prompt"], "enabled": True}],
            "version_refs": [{
                "purpose": "image_prompt",
                "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero, "label": "Image system instruction v1"},
                "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero, "label": "Image few-shot set v1"},
                "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "label": "Image output format v1", "purpose": "image_prompt"},
            }],
            "evidence": {"verification": "fake", "source": "runtime"},
        },
        "assistant-capabilities.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "verified_at": now,
            "providers": [{
                "provider_id": ids["llp"], "server_issued": True, "label": "Fake provider", "provider_kind": "fake", "kind": "fake",
                "requires_credential": False, "requires_external_egress": False, "managed_runtime": False, "supports_cost_budget": False, "enabled": True,
                "models": [{"model_id": ids["lmd"], "server_issued": True, "verification": "fake", "label": "Fake model", "capabilities": ["structured_output", "image_prompt"], "enabled": True}],
                "version_refs": [{
                    "purpose": "image_prompt",
                    "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero, "label": "Image system instruction v1"},
                    "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero, "label": "Image few-shot set v1"},
                    "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "label": "Image output format v1", "purpose": "image_prompt"},
                }],
                "evidence": {"verification": "fake", "source": "runtime"},
            }],
        },
        "assistant-version-refs.schema.json": {
            "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
            "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
            "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "image_prompt"},
        },
        "prompt-generation-job.schema.json": {
            "prompt_generation_job_id": ids["pgj"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "provider_id": ids["llp"], "model_id": ids["lmd"], "media": "image", "purpose": "image_prompt", "status": "succeeded",
            "attempt": 1, "max_attempts": 3, "recovery_count": 0, "cancel_requested": False,
            "version_refs": {
                "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
                "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
                "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "image_prompt"},
            },
            "input_checksum": zero, "idempotency_key": "llm-contract-sample-001", "prompt_draft_id": ids["pdr"],
            "error": None, "created_at": now, "updated_at": now,
        },
        "prompt-preview.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "status": "ready",
            "content": {"kind": "image", "subject": "subject", "scene": "scene", "style": "style", "composition": "centered", "lighting": "soft", "negative_constraints": [], "reference_bindings": []},
            "rendered_preview": "subject. scene. style. centered. soft", "input_checksum": zero, "output_checksum": zero, "validation_errors": [],
        },
        "prompt-draft.schema.json": {
            "prompt_draft_id": ids["pdr"], "prompt_generation_job_id": ids["pgj"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "media": "image", "provider_id": ids["llp"], "model_id": ids["lmd"], "status": "validated",
            "content": {"kind": "image", "subject": "subject", "scene": "scene", "style": "style", "composition": "centered", "lighting": "soft", "negative_constraints": [], "reference_bindings": []},
            "context_refs": [], "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
            "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
            "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "image_prompt"},
            "input_checksum": zero, "output_checksum": zero, "current_revision_id": None, "created_at": now, "updated_at": now,
        },
        "prompt-revision.schema.json": {
            "prompt_revision_id": ids["prv"], "prompt_draft_id": ids["pdr"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "revision": 1, "immutable": True, "source": "edited", "parent_revision_id": None, "reuse_source_revision_id": None,
            "provider_id": ids["llp"], "model_id": ids["lmd"],
            "content": {"kind": "image", "subject": "subject", "scene": "scene", "style": "style", "composition": "centered", "lighting": "soft", "negative_constraints": [], "reference_bindings": []},
            "context_refs": [], "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
            "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
            "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "image_prompt"},
            "input_checksum": zero, "output_checksum": zero, "created_at": now,
        },
        "workflow-proposal.schema.json": {
            "workflow_proposal_id": ids["wfp"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "prompt_draft_id": ids["pdr"], "prompt_revision_id": ids["prv"],
            "parent_prompt_revision_id": None, "context_refs": [], "context_checksum": zero,
            "workflow_selector_id": ids["wsl"], "operation": "generate", "status": "validated",
            "semantic_diff": [{"field": "seed", "name": "seed", "before": 1, "after": 2}], "proposal_checksum": zero,
            "confirmed_by": None, "confirmed_at": None, "rejection_reason": None, "compose_plan_id": None, "batch_id": None, "run_ids": [],
            "created_at": now, "updated_at": now,
        },
        "h3-prompt.schema.json": {
            "kind": "h3_base", "mode": "T2VA", "integrated_multimodal_description": "[Shot 1] Live-action, cinematic, a camera pushes in toward a subject.",
            "overall_soundscape": "Natural room ambience.", "non_diegetic_music": "A subtle orchestral score.",
        },
        "h3-guide-revision.schema.json": {
            "h3_guide_revision_id": ids["h3g"], "guide_type": "base", "version": 1,
            "source": "minimax-h3-official-base", "source_checksum": zero, "status": "active",
            "retrieved_at": now, "created_at": now,
        },
        "h3-capabilities.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "guides": [
                {"h3_guide_revision_id": ids["h3g"], "guide_type": "base", "version": 1, "source": "minimax-h3-official-base", "source_checksum": zero, "status": "active", "retrieved_at": now, "created_at": now},
                {"h3_guide_revision_id": ids["h3g"] + "b", "guide_type": "reference", "version": 1, "source": "minimax-h3-official-reference", "source_checksum": zero, "status": "active", "retrieved_at": now, "created_at": now},
            ],
            "verified_selectors": [{
                "workflow_selector_id": ids["wsl"], "label": "Verified H3 video workflow",
                "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"],
                "verification": "verified", "enabled": True,
                "preferred": True, "preferred_generation_model_id": ids["gmd"],
                "control_registry": {
                    "supported_controls": ["variation", "strength", "denoise", "seed", "reference_strength", "pipeline_preset", "stage_settings", "model", "adapter"],
                    "pipeline_preset_ids": [ids["ppl"]], "model_ids": [ids["gmd"]], "adapter_ids": [ids["wad"]],
                    "stage_controls": [{"stage": "repair", "supported_controls": ["enabled", "strength", "denoise", "model", "adapter"],
                                        "model_ids": [ids["gmd"]], "adapter_ids": [ids["wad"]]}],
                },
            }],
            "verified_at": now,
        },
        "h3-asset-binding.schema.json": {
            "source_type": "asset", "source_id": ids["ast"], "media_type": "picture",
            "source_checksum": zero, "label": "<Picture 1>", "role": "reference",
        },
        "h3-base-plan.schema.json": {
            "h3_plan_id": ids["h3p"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "provider_id": ids["llp"], "model_id": ids["lmd"], "h3_guide_revision_id": ids["h3g"],
            "status": "draft", "natural_request": "Create a safe cinematic scene.", "asset_bindings": [],
            "workflow_controls": h3_workflow_controls,
            "plan_checksum": zero, "created_at": now, "updated_at": now, "kind": "h3_base", "mode": "T2VA",
            "alignment_instruction": None,
            "integrated_multimodal_description": "[Shot 1] Live-action, cinematic, a camera pushes in toward a subject.",
            "overall_soundscape": "Natural room ambience.", "non_diegetic_music": "A subtle orchestral score.",
        },
        "h3-reference-plan.schema.json": {
            "h3_plan_id": ids["h3p"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "provider_id": ids["llp"], "model_id": ids["lmd"], "h3_guide_revision_id": ids["h3g"],
            "status": "draft", "natural_request": "Create a safe reference scene.", "asset_bindings": [],
            "workflow_controls": h3_workflow_controls,
            "plan_checksum": zero, "created_at": now, "updated_at": now, "kind": "h3_reference",
            "section_order": ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"],
            "subject_definitions": [{"label": "<Subject 1>", "description": "A safe subject."}],
            "summary": "[reference generation] A scene with <Subject 1>.",
            "retention_analysis": "<Subject 1>: fully_preserved.",
            "detailed_description": "The target video uses a cinematic style. [Shot 1] A camera pushes in toward <Subject 1>.",
            "overall_soundscape": "Natural room ambience.", "non_diegetic_music": "A subtle orchestral score.",
        },
        "h3-plan.schema.json": {
            "h3_plan_id": ids["h3p"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "provider_id": ids["llp"], "model_id": ids["lmd"], "h3_guide_revision_id": ids["h3g"],
            "status": "draft", "natural_request": "Create a safe cinematic scene.", "asset_bindings": [],
            "workflow_controls": h3_workflow_controls,
            "plan_checksum": zero, "created_at": now, "updated_at": now, "kind": "h3_base", "mode": "T2VA",
            "alignment_instruction": None,
            "integrated_multimodal_description": "[Shot 1] Live-action, cinematic, a camera pushes in toward a subject.",
            "overall_soundscape": "Natural room ambience.", "non_diegetic_music": "A subtle orchestral score.",
        },
        "h3-plan-job.schema.json": {
            "h3_job_id": ids["h3j"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "kind": "h3_base", "provider_id": ids["llp"], "model_id": ids["lmd"], "status": "succeeded",
            "workflow_controls": h3_workflow_controls,
            "h3_plan_id": ids["h3p"], "error_code": None, "created_at": now, "updated_at": now,
        },
        "h3-preview.schema.json": {
            "h3_preview_id": ids["h3v"], "h3_plan_id": ids["h3p"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "kind": "h3_base", "output_format": "plain_text", "exact_output": "integrated_multimodal_description: [Shot 1] A subject moves.",
            "internal_plan_checksum": zero, "h3_guide_revision_id": ids["h3g"], "validation_state": "valid", "created_at": now,
        },
        "h3-validation.schema.json": {
            "h3_validation_id": ids["h3c"], "h3_preview_id": ids["h3v"], "valid": True, "errors": [],
            "validated_plan_checksum": zero,
            "h3_guide_revision_id": ids["h3g"], "validator_version": "h3-semantic-1", "validated_at": now,
        },
        "h3-revision.schema.json": {
            "h3_revision_id": ids["h3r"], "h3_plan_id": ids["h3p"], "h3_preview_id": ids["h3v"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "revision": 1, "parent_revision_id": None,
            "reuse_source_revision_id": None, "kind": "h3_base", "output_format": "plain_text",
            "asset_bindings": [],
            "exact_output": "integrated_multimodal_description: [Shot 1] A subject moves.", "output_checksum": zero,
            "internal_plan_checksum": zero, "provider_id": ids["llp"], "model_id": ids["lmd"],
            "h3_guide_revision_id": ids["h3g"], "immutable": True, "created_at": now,
        },
        "h3-application.schema.json": {
            "h3_application_id": ids["h3a"], "h3_revision_id": ids["h3r"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "workflow_selector_id": ids["wsl"], "workflow_proposal_id": ids["wfp"], "status": "awaiting_confirmation",
            "run_id": None, "created_at": now, "confirmed_at": None, "proposal_checksum": zero,
            "semantic_diff": {"keep": ["guide_revision"], "change": ["prompt"]},
            "named_inputs": {"prompt": "safe exact H3 output"}, "reference_bindings": {},
            "asset_bindings": [],
            "workflow_controls": h3_workflow_controls,
        },
        "h3-history.schema.json": {"items": [], "next_cursor": None},
        "h3-workflow-controls.schema.json": h3_workflow_controls,
        "pipeline-binding.schema.json": pipeline_binding,
        "pipeline-identity-source.schema.json": pipeline_identity_source,
        "pipeline-identity-binding.schema.json": pipeline_identity_binding,
        "pipeline-crop.schema.json": pipeline_crop,
        "pipeline-settings.schema.json": pipeline_settings,
        "pipeline-stage-contract.schema.json": pipeline_stages[0],
        "pipeline-intermediate.schema.json": pipeline_intermediate,
        "pipeline-stage-run.schema.json": pipeline_stage_run,
        "pipeline-plan.schema.json": {
            "pipeline_id": ids["pip"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "pattern_ref": pipeline_binding, "stage_contracts": pipeline_stages,
            "idempotency_key": "pipeline-plan-sample-001", "plan_checksum": zero,
            "created_at": now, "name": "three-stage sample",
        },
        "pipeline-run.schema.json": {
            "pipeline_run_id": ids["prun"], "run_id": ids["run"], "pipeline_id": ids["pip"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "identity_source": pipeline_identity_source, "identity_binding": pipeline_identity_binding,
            "status": "running", "stage_runs": [pipeline_stage_run], "parent_run_id": None,
            "invalidation_from_stage": None, "invalidated_stage_indices": [],
            "idempotency_key": "pipeline-run-sample-001", "request_checksum": zero, "seed": 101,
            "settings": pipeline_settings, "cancel_requested": False, "final_output_ref": None,
            "created_at": now,
        },
        "pipeline-invalidation.schema.json": {
            "pipeline_run_id": ids["prun"], "from_stage": 2,
            "affected_stage_run_ids": [ids["sgr"] + "b", ids["sgr"] + "c"],
            "invalidated_stage_indices": [2, 3], "retained_intermediates": [pipeline_intermediate],
            "reason": "identity", "invalidation_checksum": zero, "created_at": now,
        },
        "pipeline-rerun.schema.json": {
            "from_stage": 2, "mode": "from_stage", "identity_source": pipeline_identity_source,
            "skip_optional_stages": [], "pin_intermediate": [1],
            "expected_stage_checksums": {"1": zero}, "idempotency_key": "pipeline-rerun-sample-001",
        },
        "job.schema.json": {
            "job_id": ids["run"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "status": "succeeded", "progress": 1,
            "created_at": now, "updated_at": now, "attempt": 1, "cancel_requested": False,
            "output_asset_ids": [ids["ast"]], "output_asset_urls": [f"/api/v1/assets/{ids['ast']}/content"],
            "output_version_ids": [ids["outv"]], "pattern_version_id": ids["ptv"], "identity_version_id": ids["idv"],
            "source": {"source_type": "batch", "source_id": ids["bti"], "manifest_id": ids["man"], "parent_run_id": None},
        },
        "handoff-preview.schema.json": {
            "preview_id": ids["hpr"],
            "command": {
                "schema_version": "1.0", "command_id": ids["cmd"], "workspace_id": ids["wsp"],
                "project_id": ids["prj"], "principal_id": ids["prn"], "command_type": "handoff",
                "source_refs": [{"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None}],
                "constraints": {"keep": ["composition"], "change": ["lighting"], "weights": {"lighting": 0.5}},
                "idempotency_key": "handoff-sample-001", "return_mode": "json", "input_checksum": zero,
                "status": "draft", "expires_at": None, "receipt_id": None,
            },
            "command_digest": zero, "source_checksums": [zero],
            "bundle": {"schema_version": "1.0", "command_type": "handoff"},
            "expires_at": None, "created_at": now,
        },
        "handoff-receipt.schema.json": {
            "receipt_id": ids["hrec"], "command_id": ids["cmd"], "workspace_id": ids["wsp"],
            "project_id": ids["prj"], "principal_id": ids["prn"], "action": "confirm", "status": "confirmed",
            "command_digest": zero, "idempotency_key": "handoff-sample-001", "source_checksums": [zero],
            "reason": None, "imported_asset_id": None, "parent_receipt_id": None, "created_at": now,
        },
        "handoff-import.schema.json": {
            "import_id": ids["imp"], "receipt_id": ids["hrec"], "command_id": ids["cmd"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "asset_id": ids["ast"],
            "checksum": zero, "mime_type": "image/png", "byte_size": 10, "status": "imported",
            "created_at": now, "rolled_back_at": None,
        },
        "retrieval-query.schema.json": {
            "text": "portrait", "decision": ["Good"], "score_min": 0.5, "score_max": 1,
            "tags": ["portrait"], "tag_mode": "all", "dimensions": {"identity": 0.8},
            "workflow_key": "portrait", "workflow_version": "v1", "model_checksums": [zero],
            "seed": 7, "created_after": now, "created_before": None, "stage": "composition",
            "pattern_id": ids["pat"], "identity_id": ids["idp"], "parameters": {"denoise": 0.5},
            "include_quarantined": False, "limit": 50, "cursor": None, "order": "desc", "reason": None,
        },
        "retrieval-case-summary.schema.json": {
            "case_id": ids["eva"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "evaluation_id": ids["eva"], "output_version_id": ids["outv"], "output_id": ids["out"],
            "asset_id": ids["ast"], "run_id": ids["run"], "manifest_id": ids["man"], "decision": "Good",
            "score": 0.9, "reason": "accepted", "dimensions": {"identity": 0.9}, "tags": ["portrait"],
            "workflow_key": "portrait", "workflow_version": "v1", "model_checksums": [zero], "seed": 7,
            "stage": "composition", "pattern_id": ids["pat"], "identity_id": ids["idp"],
            "parameters": {"denoise": 0.5}, "status": "succeeded", "created_at": now,
        },
        "retrieval-search-page.schema.json": {
            "items": [], "next_cursor": None, "query_digest": zero, "total": 0, "as_of": now,
        },
        "analytics-rollup.schema.json": {
            "group_by": "overall", "key": "all", "case_count": 1, "success_count": 1,
            "failure_count": 0, "cancelled_count": 0, "quarantined_count": 0, "accepted_count": 1,
            "accepted_denominator": 1, "acceptance_rate": 1, "average_score": 0.9,
            "decision_counts": {"Good": 1},
        },
        "analytics-report.schema.json": {
            "definition_version": "analytics.v1", "accepted_denominator_definition": "Distinct evaluated cases excluding failed, cancelled, and quarantined.",
            "query_digest": zero, "as_of": now, "sample_size": 1,
            "status_buckets": {"succeeded": 1, "failed": 0, "cancelled": 0, "quarantined": 0},
            "rollups": [],
        },
        "case-source-ref.schema.json": {"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None},
        "case-export-request.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "principal_id": ids["prn"],
            "source_refs": [{"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None}],
            "policy": "metadata_only", "idempotency_key": "case-export-sample-001", "expires_at": None,
        },
        "case-bundle-entry.schema.json": {
            "entry_id": ids["cbe"], "source_ref": {"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None},
            "metadata": {"kind": "image"}, "byte_size": 10, "content_base64": None,
        },
        "case-bundle.schema.json": {
            "schema_version": "1.0", "compatibility": "generation-studio/case-bundle/1", "bundle_id": ids["bun"],
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "principal_id": ids["prn"], "policy": "metadata_only",
            "idempotency_key": "case-export-sample-001", "entries": [{"entry_id": ids["cbe"], "source_ref": {"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None}, "metadata": {}, "byte_size": 10, "content_base64": None}],
            "created_at": now, "expires_at": None, "canonical_digest": zero,
        },
        "case-scope-remap.schema.json": {
            "source_workspace_id": ids["wsp"], "source_project_id": ids["prj"], "source_principal_id": ids["prn"],
            "target_workspace_id": ids["wsp"], "target_project_id": ids["prj"], "target_principal_id": ids["prn"], "id_map": {},
        },
        "case-import-entry.schema.json": {
            "source_entry_id": ids["cbe"], "source_ref": {"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None},
            "metadata": {}, "byte_size": 10, "content_base64": None, "target_workspace_id": ids["wsp"], "target_project_id": ids["prj"],
        },
        "case-import-preview.schema.json": {
            "preview_id": ids["cip"], "bundle_id": ids["bun"], "bundle_digest": zero, "operation_digest": zero,
            "target_workspace_id": ids["wsp"], "target_project_id": ids["prj"], "target_principal_id": ids["prn"],
            "remap": {"source_workspace_id": ids["wsp"], "source_project_id": ids["prj"], "source_principal_id": ids["prn"], "target_workspace_id": ids["wsp"], "target_project_id": ids["prj"], "target_principal_id": ids["prn"], "id_map": {}},
            "entries": [{"source_entry_id": ids["cbe"], "source_ref": {"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": None}, "metadata": {}, "byte_size": 10, "content_base64": None, "target_workspace_id": ids["wsp"], "target_project_id": ids["prj"]}],
            "created_at": now, "expires_at": None,
        },
        "case-receipt.schema.json": {
            "receipt_id": ids["crec"], "action": "confirm", "status": "confirmed", "bundle_id": ids["bun"],
            "bundle_digest": zero, "operation_digest": zero, "idempotency_key": "case-import-sample-001",
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "principal_id": ids["prn"],
            "imported_record_ids": [ids["cimp"]], "parent_receipt_id": None, "created_at": now,
        },
        "case-import-record.schema.json": {
            "import_id": ids["cimp"], "receipt_id": ids["crec"], "bundle_id": ids["bun"], "source_entry_id": ids["cbe"],
            "asset_id": ids["ast"], "checksum": zero, "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "principal_id": ids["prn"], "byte_size": 10, "status": "imported", "created_at": now, "rolled_back_at": None,
        },
        "video-stage-setting.schema.json": {
            "stage": "composition", "enabled": True, "strength": 0.8, "denoise": 0.25, "seed": 101,
            "generation_model_id": ids["gmd"], "adapter_id": ids["wad"],
            "named_parameters": [{"name": "motion_scale", "value": 0.5}],
        },
        "video-workflow-selection.schema.json": {
            "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"],
            "generation_model_id": ids["gmd"], "adapter_id": ids["wad"], "pipeline_preset_id": ids["ppl"],
            "stage_settings": [{
                "stage": "composition", "enabled": True, "strength": 0.8, "denoise": 0.25, "seed": 101,
                "generation_model_id": ids["gmd"], "adapter_id": ids["wad"], "named_parameters": [],
            }],
            "named_parameters": [{"name": "motion_scale", "value": 0.5}], "verified": True,
        },
        "video-asset-binding.schema.json": {
            "source_type": "asset", "source_id": ids["ast"], "source_checksum": zero,
            "media_type": "image", "role": "first_frame", "label": "<Picture 1>",
        },
        "video-media-settings.schema.json": {
            "duration_ms": 8000, "fps": 24, "width": 1280, "height": 720, "codec": "h264",
            "audio": {"enabled": True, "codec": "aac", "sample_rate_hz": 48000, "channels": 2},
            "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
        },
        "video-prompt-provenance.schema.json": {
            "source": "generated", "prompt_generation_job_id": ids["pgj"], "prompt_draft_id": ids["pdr"],
            "prompt_revision_id": ids["prv"], "parent_prompt_revision_id": None,
            "input_checksum": zero, "output_checksum": zero, "provider_id": ids["llp"], "model_id": ids["lmd"],
            "raw_output_ref": {"source_type": "prompt_revision", "source_id": ids["prv"], "checksum": zero},
            "context_asset_ids": [], "context_output_version_ids": [], "context_refs": [],
        },
        "video-reuse-plan-request.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "purpose": "video_prompt",
            "source_prompt_revision_id": ids["prv"], "expected_source_plan_checksum": zero,
            "expected_source_revision_checksum": zero, "natural_request": "Reuse the previous camera move.",
            "prompt": None, "provider_id": ids["llp"], "model_id": ids["lmd"], "version_refs": {
                "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
                "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
                "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "video_prompt"},
            },
            "workflow_selection": {
                "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"],
                "generation_model_id": ids["gmd"], "adapter_id": None, "pipeline_preset_id": None,
                "stage_settings": [], "named_parameters": [], "verified": True,
            },
            "asset_bindings": [], "media_settings": {
                "duration_ms": 4000, "fps": 24, "width": 1280, "height": 720, "codec": "h264",
                "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
                "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
            },
            "idempotency_key": "video-reuse-plan-sample-001",
        },
        "video-capability.schema.json": {
            "video_capability_id": ids["vcap"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "name": "image_to_video", "label": "Image to video", "kind": "workflow", "enabled": True,
            "verification": "blocked", "workflow_selector_ids": [ids["wsl"]], "workflow_version_ids": [ids["wfv"]],
            "render_profile_ids": [ids["rpf"]], "generation_model_ids": [ids["gmd"]], "adapter_ids": [ids["wad"]],
            "pipeline_preset_ids": [ids["ppl"]], "supported_binding_roles": ["first_frame", "last_frame", "reference_audio"],
            "observed_at": now,
        },
        "video-capabilities.schema.json": {
            "scope": {"workspace_id": ids["wsp"], "project_id": ids["prj"]},
            "capabilities": [], "server_time": now,
        },
        "video-profile.schema.json": {
            "video_profile_id": ids["vpf"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "label": "Fake video profile",
            "purpose": "video_prompt", "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"],
            "generation_model_ids": [ids["gmd"]], "adapter_ids": [ids["wad"]], "pipeline_preset_ids": [ids["ppl"]],
            "supported_binding_roles": ["first_frame", "last_frame", "reference_picture", "reference_video", "reference_audio"],
            "supported_codecs": ["h264", "webm"], "supports_audio": True, "supports_poster": True,
            "verification": "blocked", "enabled": True, "created_at": now,
        },
        "video-profile-page.schema.json": {"scope": {"workspace_id": ids["wsp"], "project_id": ids["prj"]}, "items": [], "next_cursor": None},
        "video-plan.schema.json": {
            "video_plan_id": ids["vpl"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "purpose": "video_prompt", "mode": "natural",
            "natural_request": "Create a slow cinematic river shot.", "prompt": "A cinematic tracking shot of a paper boat on a river.", "provider_id": ids["llp"], "model_id": ids["lmd"], "version_refs": {
                "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
                "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
                "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "video_prompt"},
            },
            "prompt_provenance": {
                "source": "generated", "prompt_generation_job_id": ids["pgj"], "prompt_draft_id": ids["pdr"],
                "prompt_revision_id": ids["prv"], "parent_prompt_revision_id": None,
                "input_checksum": zero, "output_checksum": zero, "provider_id": ids["llp"], "model_id": ids["lmd"],
                "raw_output_ref": {"source_type": "prompt_revision", "source_id": ids["prv"], "checksum": zero},
                "context_asset_ids": [], "context_output_version_ids": [], "context_refs": [],
            },
            "workflow_selection": {
                "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"], "generation_model_id": ids["gmd"],
                "adapter_id": ids["wad"], "pipeline_preset_id": ids["ppl"], "stage_settings": [], "named_parameters": [], "verified": True,
            },
            "asset_bindings": [], "media_settings": {
                "duration_ms": 4000, "fps": 24, "width": 1280, "height": 720, "codec": "h264",
                "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
                "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
            },
            "status": "draft", "plan_checksum": zero, "idempotency_key": "video-plan-sample-001", "created_at": now, "updated_at": now,
        },
        "video-plan-requests.schema.json": {
            "workspace_id": ids["wsp"], "project_id": ids["prj"], "purpose": "video_prompt", "mode": "natural",
            "natural_request": "Create a slow cinematic river shot.", "provider_id": ids["llp"], "model_id": ids["lmd"], "version_refs": {
                "system_instruction": {"system_instruction_version_id": ids["siv"], "version": 1, "checksum": zero},
                "few_shot_set": {"few_shot_set_version_id": ids["fsv"], "version": 1, "checksum": zero},
                "output_format": {"output_format_version_id": ids["ofv"], "version": 1, "checksum": zero, "purpose": "video_prompt"},
            },
            "workflow_selection": {
                "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"], "generation_model_id": ids["gmd"],
                "adapter_id": None, "pipeline_preset_id": None, "stage_settings": [], "named_parameters": [], "verified": True,
            }, "asset_bindings": [], "media_settings": {
                "duration_ms": 4000, "fps": 24, "width": 1280, "height": 720, "codec": "h264",
                "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
                "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
            }, "idempotency_key": "video-plan-natural-sample-001",
        },
        "video-plan-job.schema.json": {
            "video_job_id": ids["vjob"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "purpose": "video_prompt", "mode": "natural",
            "provider_id": ids["llp"], "model_id": ids["lmd"], "status": "queued", "video_plan_id": None, "error_code": None, "created_at": now, "updated_at": now,
        },
        "video-preview.schema.json": {
            "video_preview_id": ids["vpv"], "video_plan_id": ids["vpl"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "purpose": "video_prompt",
            "prompt": "A cinematic tracking shot of a paper boat on a river.", "workflow_selection": {
                "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"], "generation_model_id": ids["gmd"],
                "adapter_id": None, "pipeline_preset_id": None, "stage_settings": [], "named_parameters": [], "verified": True,
            }, "asset_bindings": [], "media_settings": {
                "duration_ms": 4000, "fps": 24, "width": 1280, "height": 720, "codec": "h264",
                "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
                "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
            }, "plan_checksum": zero, "preview_checksum": zero, "validation_state": "valid", "validation_errors": [],
            "rendered_preview": "video_prompt: A cinematic tracking shot of a paper boat on a river.", "created_at": now,
        },
        "video-preview-request.schema.json": {"idempotency_key": "video-preview-sample-001", "expected_plan_checksum": None},
        "video-apply-request.schema.json": {"idempotency_key": "video-apply-sample-001", "expected_preview_checksum": zero, "confirmed": True},
        "video-application.schema.json": {
            "video_application_id": ids["vapp"], "video_plan_id": ids["vpl"], "video_preview_id": ids["vpv"], "workspace_id": ids["wsp"], "project_id": ids["prj"],
            "purpose": "video_prompt", "prompt": "A cinematic tracking shot of a paper boat on a river.", "workflow_selection": {
                "workflow_selector_id": ids["wsl"], "workflow_version_id": ids["wfv"], "render_profile_id": ids["rpf"], "generation_model_id": ids["gmd"],
                "adapter_id": None, "pipeline_preset_id": None, "stage_settings": [], "named_parameters": [], "verified": True,
            }, "asset_bindings": [], "media_settings": {
                "duration_ms": 4000, "fps": 24, "width": 1280, "height": 720, "codec": "h264",
                "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
                "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
            }, "status": "awaiting_confirmation", "proposal_checksum": zero, "semantic_diff": [], "idempotency_key": "video-application-sample-001", "run_id": None, "created_at": now, "confirmed_at": None,
        },
        "video-run-request.schema.json": {"proposal_checksum": zero, "idempotency_key": "video-run-sample-001"},
        "video-output.schema.json": {
            "video_output_id": ids["vout"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "asset_id": ids["ast"], "output_version_id": ids["outv"], "run_id": ids["run"], "manifest_id": ids["man"],
            "version": 1, "checksum": zero, "mime_type": "video/mp4", "content_url": f"/api/v1/assets/{ids['ast']}/content", "duration_ms": 4000, "fps": 24, "codec": "h264",
            "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None}, "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
            "lineage": {"video_plan_id": ids["vpl"], "video_application_id": ids["vapp"], "source_asset_ids": [], "source_output_version_ids": [], "parent_output_version_id": None}, "immutable": True, "created_at": now,
        },
        "video-job.schema.json": {
            "video_job_id": ids["vjob"], "run_id": ids["run"], "workspace_id": ids["wsp"], "project_id": ids["prj"], "purpose": "video_prompt", "video_plan_id": ids["vpl"], "video_application_id": ids["vapp"],
            "retry_of_video_job_id": None, "status": "queued", "progress": 0, "attempt": 1, "cancel_requested": False, "error": None, "outputs": [], "created_at": now, "updated_at": now,
        },
        "video-job-page.schema.json": {"scope": {"workspace_id": ids["wsp"], "project_id": ids["prj"]}, "items": [], "next_cursor": None},
        "video-history.schema.json": {"scope": {"workspace_id": ids["wsp"], "project_id": ids["prj"]}, "items": [], "next_cursor": None},
        "video-history-query.schema.json": {"limit": 50, "status": "queued"},
        "video-cancel-request.schema.json": {"idempotency_key": "video-cancel-sample-001"},
        "video-retry-request.schema.json": {"idempotency_key": "video-retry-sample-001", "expected_attempt": 1},
    }
    store: dict[str, Any] = {}
    for name, schema in schemas.items():
        if isinstance(schema, dict):
            if isinstance(schema.get("$id"), str):
                store[schema["$id"]] = schema
            store[name] = schema
            store[f"https://generation-studio.local/contracts/{name}"] = schema
    errors: list[str] = []
    for name, sample in samples.items():
        schema = schemas.get(name)
        if schema is None:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                resolver = __import__("jsonschema").RefResolver.from_schema(schema, store=store)
            validator = Draft202012Validator(schema, resolver=resolver)
            errors.extend(f"{name} sample: {error.message}" for error in validator.iter_errors(sample))
            if name == "structured-command.schema.json":
                errors.extend(validate_structured_command_semantics(sample, schema))
        except (SchemaError, Unresolvable, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{name} sample validation failed: {type(exc).__name__}")

    video_plan_sample = samples.get("video-plan.schema.json")
    if isinstance(video_plan_sample, Mapping):
        errors.extend(
            f"video-plan semantic sample: {error}"
            for error in validate_video_plan_semantics(video_plan_sample)
        )

    identity_strategy_sample = samples.get("identity-strategy-profile.schema.json")
    if isinstance(identity_strategy_sample, Mapping):
        errors.extend(
            f"identity strategy profile semantic sample: {error}"
            for error in validate_identity_strategy_semantics(identity_strategy_sample)
        )
        unverified = deepcopy(identity_strategy_sample)
        unverified["immutable"] = False
        if not validate_identity_strategy_semantics(unverified):
            errors.append("identity strategy immutable negative case unexpectedly accepted")
        duplicate_assignment = deepcopy(identity_strategy_sample)
        if isinstance(duplicate_assignment.get("slot_assignments"), list) and duplicate_assignment["slot_assignments"]:
            duplicate_assignment["slot_assignments"].append(deepcopy(duplicate_assignment["slot_assignments"][0]))
            if validate_identity_strategy_semantics(duplicate_assignment):
                # A duplicate ID is deliberately rejected by the semantic gate.
                pass
            else:
                errors.append("identity strategy duplicate assignment negative case unexpectedly accepted")
    identity_create_sample = samples.get("identity-strategy-profile-create.schema.json")
    if (
        isinstance(identity_create_sample, Mapping)
        and "idempotency_key" not in identity_create_sample
    ):
        errors.append("identity strategy create sample must include idempotency_key")
    identity_verify_sample = samples.get("identity-strategy-profile-verify.schema.json")
    if (
        isinstance(identity_verify_sample, Mapping)
        and "idempotency_key" not in identity_verify_sample
    ):
        errors.append("identity strategy verify sample must include idempotency_key")
    identity_publish_sample = samples.get("identity-strategy-publish.schema.json")
    if (
        isinstance(identity_publish_sample, Mapping)
        and (
            not identity_publish_sample.get("strategy_profile_id")
            or "idempotency_key" not in identity_publish_sample
        )
    ):
        errors.append("identity strategy publish sample must bind profile and idempotency_key")

    # JSON Schema cannot express uniqueness over a projection of matrix item
    # fields. Exercise the same `(pattern_version_id, seed)` invariant used
    # by Batch/DB writers so a duplicate matrix cannot silently fan out.
    batch_sample = samples.get("batch.schema.json")
    if isinstance(batch_sample, Mapping):
        items = batch_sample.get("items", [])
        if isinstance(items, list) and items:
            duplicate = dict(items[0])
            duplicate["batch_item_id"] = ids["bti"] + "b"
            duplicate["prompt_id"] = ids["pmt"] + "b"
            keys = [(item.get("pattern_version_id"), item.get("seed")) for item in [*items, duplicate] if isinstance(item, Mapping)]
            if len(keys) == len(set(keys)):
                errors.append("batch duplicate matrix negative case was not detected")

    # Keep the machine-readable contract as strict as the Pydantic domain:
    # empty/oversized source references and unsafe constraint labels must be
    # rejected before a handoff reaches the API boundary.
    command_schema = schemas.get("structured-command.schema.json")
    command_sample = samples.get("structured-command.schema.json")
    if isinstance(command_schema, dict) and isinstance(command_sample, dict):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            command_resolver = __import__("jsonschema").RefResolver.from_schema(command_schema, store=store)
        command_validator = Draft202012Validator(command_schema, resolver=command_resolver)
        sample_ref = command_sample["source_refs"][0]
        negative_cases: dict[str, dict[str, Any]] = {
            "empty_source_refs": {"source_refs": []},
            "empty_keep_label": {"constraints": {"keep": [""]}},
            "empty_weight_key": {"constraints": {"weights": {"": 0.5}}},
            "path_keep_label": {"constraints": {"keep": ["../escape"]}},
            "path_weight_key": {"constraints": {"weights": {"C:/secret": 0.5}}},
            "empty_role": {"source_refs": [{**sample_ref, "role": ""}]},
            "path_role": {"source_refs": [{**sample_ref, "role": "../escape"}]},
            "absolute_role": {"source_refs": [{**sample_ref, "role": "C:/secret"}]},
            "nul_role": {"source_refs": [{**sample_ref, "role": "\x00"}]},
            "duplicate_source_ref_checksum": {
                "source_refs": [sample_ref, {**sample_ref, "checksum": "f" * 64}]
            },
            "too_many_source_refs": {
                "source_refs": [
                    {"source_type": "asset", "source_ref_version_id": f"ast_{index:012d}", "checksum": zero}
                    for index in range(65)
                ]
            },
        }
        for case, patch in negative_cases.items():
            candidate = deepcopy(command_sample)
            candidate.update(patch)
            if (
                command_validator.is_valid(candidate)
                and case != "duplicate_source_ref_checksum"
            ):
                errors.append(f"structured-command negative case unexpectedly accepted: {case}")
            if case == "duplicate_source_ref_checksum" and not validate_structured_command_semantics(candidate, command_schema):
                errors.append("structured-command semantic duplicate/checksum conflict was not rejected")
    proposal_sample = samples.get("workflow-proposal.schema.json")
    if isinstance(proposal_sample, Mapping):
        errors.extend(f"workflow-proposal sample: {error}" for error in validate_workflow_proposal_semantics(proposal_sample))
    h3_sample = samples.get("h3-prompt.schema.json")
    if isinstance(h3_sample, Mapping):
        errors.extend(f"h3-prompt sample: {error}" for error in validate_h3_prompt_semantics(h3_sample))
    for h3_plan_name in ("h3-base-plan.schema.json", "h3-reference-plan.schema.json"):
        h3_plan_sample = samples.get(h3_plan_name)
        if isinstance(h3_plan_sample, Mapping):
            errors.extend(f"{h3_plan_name} semantic sample: {error}" for error in validate_h3_plan_semantics(h3_plan_sample))
    job_sample = samples.get("prompt-generation-job.schema.json")
    if isinstance(job_sample, Mapping):
        errors.extend(f"prompt-generation-job sample: {error}" for error in validate_prompt_generation_job_semantics(job_sample))
        for media, purpose in (("image", "video_prompt"), ("video", "improve_prompt"), ("improve", "image_prompt")):
            candidate = deepcopy(job_sample)
            candidate["media"] = media
            candidate["purpose"] = purpose
            candidate["version_refs"]["output_format"]["purpose"] = purpose
            if not validate_prompt_generation_job_semantics(candidate):
                errors.append(f"prompt-generation-job media/purpose negative case unexpectedly accepted: {media}/{purpose}")
    capability_sample = samples.get("assistant-capability.schema.json")
    if isinstance(capability_sample, Mapping):
        errors.extend(f"assistant-capability sample: {error}" for error in validate_assistant_capability_semantics(capability_sample))
        missing_ref = deepcopy(capability_sample)
        missing_ref["version_refs"] = []
        if not validate_assistant_capability_semantics(missing_ref):
            errors.append("assistant-capability missing purpose version_refs negative case unexpectedly accepted")
        mismatched_ref = deepcopy(capability_sample)
        mismatched_ref["version_refs"][0]["output_format"]["purpose"] = "video_prompt"
        if not validate_assistant_capability_semantics(mismatched_ref):
            errors.append("assistant-capability output purpose mismatch negative case unexpectedly accepted")
    core_job_sample = samples.get("job.schema.json")
    if isinstance(core_job_sample, Mapping):
        errors.extend(f"job asset route sample: {error}" for error in validate_job_asset_route_semantics(core_job_sample))
        errors.extend(f"job source sample: {error}" for error in validate_output_source_semantics(core_job_sample.get("source")))
        errors.extend(f"job H3 lineage sample: {error}" for error in validate_job_h3_lineage_semantics(core_job_sample))
        errors.extend(f"job video lineage sample: {error}" for error in validate_job_video_lineage_semantics(core_job_sample))
        h3_job = deepcopy(core_job_sample)
        h3_job.update({
            "purpose": "h3_base", "output_kind": "video", "h3_application_id": ids["h3a"],
            "h3_revision_id": ids["h3r"], "h3_plan_id": ids["h3p"],
            "source": {"source_type": "h3_application", "source_id": ids["h3a"], "manifest_id": ids["man"], "parent_run_id": None},
        })
        job_schema = schemas.get("job.schema.json")
        if isinstance(job_schema, Mapping):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                resolver = __import__("jsonschema").RefResolver.from_schema(job_schema, store=store)
            if not Draft202012Validator(job_schema, resolver=resolver).is_valid(h3_job):
                errors.append("job H3 lineage canonical sample does not satisfy job.schema.json")
        errors.extend(f"job H3 lineage sample: {error}" for error in validate_job_h3_lineage_semantics(h3_job))
        video_job = deepcopy(core_job_sample)
        video_job.update({
            "purpose": "video_prompt",
            "output_kind": "video",
            "video_plan_id": "vpl_aaaaaaaaaaaa",
            "video_application_id": "vapp_aaaaaaaaaaaa",
            "video_job_id": "vjob_aaaaaaaaaaaa",
            "source": {"source_type": "direct", "source_id": ids["run"], "manifest_id": ids["man"], "parent_run_id": None},
            "h3_application_id": None,
            "h3_revision_id": None,
            "h3_plan_id": None,
        })
        if isinstance(job_schema, Mapping) and Draft202012Validator is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                resolver = __import__("jsonschema").RefResolver.from_schema(job_schema, store=store)
            if not Draft202012Validator(job_schema, resolver=resolver).is_valid(video_job):
                errors.append("job standalone video lineage canonical sample does not satisfy job.schema.json")
        errors.extend(f"job video lineage sample: {error}" for error in validate_job_video_lineage_semantics(video_job))
        partial_video = deepcopy(video_job)
        partial_video["video_application_id"] = None
        if not validate_job_video_lineage_semantics(partial_video):
            errors.append("job partial video lineage negative case unexpectedly accepted")
        mixed_video = deepcopy(video_job)
        mixed_video["h3_application_id"] = "h3a_aaaaaaaaaaaa"
        if not validate_job_video_lineage_semantics(mixed_video):
            errors.append("job mixed H3/video lineage negative case unexpectedly accepted")
        mismatch = deepcopy(h3_job)
        mismatch["source"]["source_id"] = "h3a_bbbbbbbbbbbb"
        if not validate_job_h3_lineage_semantics(mismatch):
            errors.append("job H3 source/application mismatch negative case unexpectedly accepted")
        bad_asset_route = deepcopy(core_job_sample)
        bad_asset_route["output_asset_urls"] = ["/api/v1/assets/ast_bbbbbbbbbbbb/content"]
        if not validate_job_asset_route_semantics(bad_asset_route):
            errors.append("job output Asset route mismatch negative case unexpectedly accepted")
    asset_metadata_sample = samples.get("asset-metadata.schema.json")
    if isinstance(asset_metadata_sample, Mapping):
        errors.extend(
            f"asset content route sample: {error}"
            for error in validate_asset_content_route_semantics(asset_metadata_sample)
        )
        wrong_content_route = deepcopy(asset_metadata_sample)
        wrong_content_route["content_url"] = "/api/v1/assets/ast_bbbbbbbbbbbb/content"
        if not validate_asset_content_route_semantics(wrong_content_route):
            errors.append("Asset content_url mismatch negative case unexpectedly accepted")
    batch_sample = samples.get("batch.schema.json")
    if isinstance(batch_sample, Mapping):
        for item in batch_sample.get("items", []):
            if isinstance(item, Mapping):
                errors.extend(f"batch source sample: {error}" for error in validate_output_source_semantics(item.get("source")))
    draft_sample = samples.get("prompt-draft.schema.json")
    if isinstance(draft_sample, Mapping):
        errors.extend(f"prompt-draft sample: {error}" for error in validate_prompt_draft_semantics(draft_sample))
    pipeline_plan_sample = samples.get("pipeline-plan.schema.json")
    if isinstance(pipeline_plan_sample, Mapping):
        errors.extend(f"pipeline-plan sample: {error}" for error in validate_pipeline_plan_semantics(pipeline_plan_sample))
        unsafe = deepcopy(pipeline_plan_sample)
        unsafe["stage_contracts"][0]["bindings"] = {"raw_graph": {"1": {"class_type": "SaveImage"}}}
        if not validate_pipeline_plan_semantics(unsafe):
            errors.append("pipeline-plan raw graph negative case unexpectedly accepted")
    pipeline_crop_sample = samples.get("pipeline-crop.schema.json")
    if isinstance(pipeline_crop_sample, Mapping):
        errors.extend(f"pipeline-crop sample: {error}" for error in validate_pipeline_crop_semantics(pipeline_crop_sample))
        overflow = deepcopy(pipeline_crop_sample)
        overflow["x"] = 0.6
        overflow["width"] = 0.5
        if not validate_pipeline_crop_semantics(overflow):
            errors.append("pipeline-crop overflow negative case unexpectedly accepted")
    pipeline_settings_sample = samples.get("pipeline-settings.schema.json")
    if isinstance(pipeline_settings_sample, Mapping):
        errors.extend(f"pipeline-settings sample: {error}" for error in validate_pipeline_settings_semantics(pipeline_settings_sample))
        invalid_settings = deepcopy(pipeline_settings_sample)
        invalid_settings["crop"] = {"x": 0.9, "y": 0, "width": 0.2, "height": 1}
        if not validate_pipeline_settings_semantics(invalid_settings):
            errors.append("pipeline-settings invalid crop negative case unexpectedly accepted")
    invalidation_sample = samples.get("pipeline-invalidation.schema.json")
    if isinstance(invalidation_sample, Mapping):
        errors.extend(f"pipeline-invalidation sample: {error}" for error in validate_pipeline_invalidation_semantics(invalidation_sample))
        upstream = deepcopy(invalidation_sample)
        upstream["invalidated_stage_indices"] = [1, 2, 3]
        if not validate_pipeline_invalidation_semantics(upstream):
            errors.append("pipeline invalidation upstream negative case unexpectedly accepted")
    h3_controls_sample = samples.get("h3-workflow-controls.schema.json")
    h3_capabilities_sample = samples.get("h3-capabilities.schema.json")
    if isinstance(h3_controls_sample, Mapping) and isinstance(h3_capabilities_sample, Mapping):
        selector = next(iter(h3_capabilities_sample.get("verified_selectors", ())), {})
        registry = selector.get("control_registry", {}) if isinstance(selector, Mapping) else {}
        errors.extend(
            f"h3-workflow-controls sample: {error}"
            for error in validate_h3_workflow_controls_semantics(h3_controls_sample, registry)
        )
        unknown = deepcopy(h3_controls_sample)
        unknown["generation_model_id"] = "gmd_notallowlisted"
        if not validate_h3_workflow_controls_semantics(unknown, registry):
            errors.append("H3 workflow controls unknown model negative case unexpectedly accepted")
        duplicate = deepcopy(h3_controls_sample)
        duplicate["stage_settings"].append(deepcopy(duplicate["stage_settings"][0]))
        if not validate_h3_workflow_controls_semantics(duplicate, registry):
            errors.append("H3 workflow controls duplicate stage negative case unexpectedly accepted")
    retrieval_query_sample = samples.get("retrieval-query.schema.json")
    if isinstance(retrieval_query_sample, Mapping):
        errors.extend(
            f"retrieval-query semantic sample: {error}"
            for error in validate_retrieval_query_semantics(retrieval_query_sample)
        )
        reversed_scores = deepcopy(retrieval_query_sample)
        reversed_scores.update({"score_min": 0.9, "score_max": 0.1})
        if not validate_retrieval_query_semantics(reversed_scores):
            errors.append("retrieval-query reversed score range negative case unexpectedly accepted")
        empty_all_tags = deepcopy(retrieval_query_sample)
        empty_all_tags.update({"tags": [], "tag_mode": "all"})
        if not validate_retrieval_query_semantics(empty_all_tags):
            errors.append("retrieval-query empty all-tags negative case unexpectedly accepted")
        reversed_dates = deepcopy(retrieval_query_sample)
        reversed_dates.update({"created_after": "2026-08-09T00:00:00Z", "created_before": "2026-08-08T00:00:00Z"})
        if not validate_retrieval_query_semantics(reversed_dates):
            errors.append("retrieval-query reversed date range negative case unexpectedly accepted")
    case_remap_sample = samples.get("case-scope-remap.schema.json")
    if isinstance(case_remap_sample, Mapping):
        errors.extend(
            f"case-scope-remap semantic sample: {error}"
            for error in validate_case_scope_remap_semantics(case_remap_sample)
        )
        wrong_type = deepcopy(case_remap_sample)
        wrong_type["id_map"] = {ids["ast"]: ids["outv"]}
        if not validate_case_scope_remap_semantics(wrong_type, {ids["ast"]}):
            errors.append("Case scope remap type mismatch negative case unexpectedly accepted")
        unknown_source = deepcopy(case_remap_sample)
        unknown_source["id_map"] = {"ast_bbbbbbbbbbbb": "ast_cccccccccccc"}
        if not validate_case_scope_remap_semantics(unknown_source, {ids["ast"]}):
            errors.append("Case scope remap unknown source negative case unexpectedly accepted")
    analytics_sample = samples.get("analytics-report.schema.json")
    if isinstance(analytics_sample, Mapping):
        errors.extend(
            f"analytics-report semantic sample: {error}"
            for error in validate_analytics_report_semantics(analytics_sample)
        )
        inconsistent_buckets = deepcopy(analytics_sample)
        inconsistent_buckets["sample_size"] = 2
        if not validate_analytics_report_semantics(inconsistent_buckets):
            errors.append("analytics status bucket total negative case unexpectedly accepted")
    h3_plan_lineage = samples.get("h3-base-plan.schema.json")
    h3_revision_lineage = samples.get("h3-revision.schema.json")
    h3_application_lineage = samples.get("h3-application.schema.json")
    if all(isinstance(value, Mapping) for value in (h3_plan_lineage, h3_revision_lineage, h3_application_lineage)):
        errors.extend(
            f"H3 binding lineage sample: {error}"
            for error in validate_h3_binding_lineage_semantics(h3_plan_lineage, h3_revision_lineage, h3_application_lineage)
        )

    # Revocation discriminators must not accept a null target (or both target
    # fields).  Exercise the fail-closed branches because a broad nullable
    # base property otherwise makes the conditional `required` clauses look
    # correct while still accepting an unusable request/receipt.
    revoke_request = samples.get("auth-revocation-request.schema.json")
    revoke_receipt = samples.get("auth-revocation-receipt.schema.json")
    for name, sample in (("auth-revocation-request.schema.json", revoke_request), ("auth-revocation-receipt.schema.json", revoke_receipt)):
        schema = schemas.get(name)
        if not isinstance(sample, Mapping) or not isinstance(schema, Mapping):
            continue
        invalid = deepcopy(sample)
        invalid["session_id"] = None
        invalid["family_id"] = None
        # ``RefResolver`` is retained here for compatibility with the
        # repository's canonical-ID store (the newer ``referencing`` API does
        # not accept the same plain mapping).  jsonschema emits a deprecation
        # warning when the compatibility class is accessed; suppress only
        # that warning at this construction site so validator failures remain
        # visible to callers and the contract check stays stderr-clean.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"jsonschema\.RefResolver is deprecated.*",
                category=DeprecationWarning,
            )
            resolver = __import__("jsonschema").RefResolver.from_schema(schema, store=store)
        if Draft202012Validator(schema, resolver=resolver).is_valid(invalid):
            errors.append(f"{name} null revocation target negative case unexpectedly accepted")
    return errors


def _join_effective_route_path(prefix: str, path: str) -> str:
    """Join an include-router prefix to a concrete route path.

    Route parameter names are part of the contract and must be preserved
    verbatim.  This helper therefore normalizes only the slash at the join
    boundary; it never rewrites ``{parameter}`` segments.
    """

    if not prefix:
        return path
    if not path:
        return prefix
    return f"{prefix.rstrip('/')}/{path.lstrip('/')}"


def _included_router_prefix(include_context: Any) -> str:
    """Read the effective prefix recorded by FastAPI's lazy include context.

    FastAPI has represented include context both as mapping-like state and as
    an attribute-bearing object.  Support both shapes, but fail closed if a
    non-string prefix is encountered instead of silently weakening contract
    validation.
    """

    if isinstance(include_context, Mapping):
        prefix = include_context.get("prefix", "")
    else:
        prefix = getattr(include_context, "prefix", "")

    if prefix is None:
        return ""
    if not isinstance(prefix, str):
        raise TypeError(
            "FastAPI included-router prefix must be a string, "
            f"got {type(prefix).__name__}"
        )
    return prefix


def _iter_effective_http_routes(
    routes: Iterable[Any],
    *,
    prefix: str = "",
    router_stack: frozenset[int] = frozenset(),
) -> Iterator[tuple[str, frozenset[str]]]:
    """Yield concrete effective HTTP ``(path, methods)`` pairs.

    FastAPI 0.141 can retain ``include_router`` operations in ``app.routes`` as
    private ``_IncludedRouter`` containers.  Those containers have no concrete
    ``path``; their ``original_router`` plus ``include_context`` describe the
    effective child routes.  Recurse through that structure while retaining
    include prefixes.

    Detection deliberately uses the observable attributes rather than
    importing FastAPI's private ``_IncludedRouter`` class.  Reusing the same
    APIRouter under multiple sibling prefixes remains valid; only a cycle in
    the active recursion branch is rejected.
    """

    for route in routes:
        original_router = getattr(route, "original_router", None)
        include_context = getattr(route, "include_context", None)

        if original_router is not None and include_context is not None:
            child_routes = getattr(original_router, "routes", None)
            if child_routes is None:
                raise TypeError(
                    "FastAPI included router exposes original_router without routes"
                )

            router_id = id(original_router)
            if router_id in router_stack:
                raise RuntimeError("cycle detected while expanding FastAPI included routers")

            include_prefix = _included_router_prefix(include_context)
            effective_prefix = _join_effective_route_path(prefix, include_prefix)
            yield from _iter_effective_http_routes(
                child_routes,
                prefix=effective_prefix,
                router_stack=router_stack | {router_id},
            )
            continue

        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if not isinstance(path, str) or not methods:
            continue

        effective_path = _join_effective_route_path(prefix, path)
        effective_methods = frozenset(str(method).upper() for method in methods)
        if effective_methods:
            yield effective_path, effective_methods


def _collect_effective_route_methods(
    routes: Iterable[Any],
) -> dict[str, set[str]]:
    """Flatten concrete and lazy FastAPI routes without losing method data.

    Exact effective paths are deduplicated by unioning their method sets.  This
    safely handles an endpoint being visible both as a concrete top-level route
    and through a lazy included router, while preserving GET/POST/etc. contract
    differences for routes that intentionally share a path.
    """

    mounted: dict[str, set[str]] = {}
    for path, methods in _iter_effective_http_routes(routes):
        mounted.setdefault(path, set()).update(methods)
    return mounted


def _cross_validate_backend_and_domain(root: Path) -> list[str]:
    """Run real Pydantic/domain samples and inspect the mounted FastAPI routes.

    A missing/incompatible backend is a *blocker* rather than a syntax error;
    callers receive exit code 2 so the PowerShell receipt records BLOCKED.
    """
    blockers: list[str] = []
    try:
        import importlib
        import sys as _sys

        root_text = str(root)
        if root_text not in _sys.path:
            _sys.path.insert(0, root_text)
        domain = importlib.import_module("generation_studio.domain")
        from pydantic import ValidationError

        zero = "0" * 64
        ids = {
            prefix: domain.opaque_id(prefix)
            for prefix in (
                "prn", "ses", "wsp", "prj", "run", "wfd", "wfv", "ast", "man", "outv", "out", "cmd",
                "idp", "idv", "pat", "ptv", "pts", "rpf", "wsl", "cmp", "bat", "bti", "pmt", "gal", "cpr", "cwr", "eva", "rev", "prm",
                "llp", "lmd", "pgj", "pdr", "prv", "siv", "fsv", "ofv", "wfp",
                "h3g", "h3j", "h3p", "h3v", "h3c", "h3r", "h3a",
            )
        }
        scope = domain.ScopeContext(
            principal_id=ids["prn"], session_id=ids["ses"], workspace_id=ids["wsp"],
            project_id=ids["prj"], role=domain.MembershipRole.OWNER,
        )
        asset_fields = getattr(domain.AssetMetadata, "model_fields", {})
        asset_route = {"content_url": f"/api/v1/assets/{ids['ast']}/content"} if "content_url" in asset_fields else {}
        asset = domain.AssetMetadata(
            asset_id=ids["ast"], workspace_id=ids["wsp"], project_id=ids["prj"],
            checksum=zero, mime_type="image/png", byte_size=1, storage_key="objects/sha256/00/00/" + zero,
            provenance={"checksum": domain.ProvenanceKind.EXACT}, **asset_route,
        )
        if "content_url" not in asset_fields:
            blockers.append("domain AssetMetadata fields missing: content_url")
        manifest = domain.ExecutionManifest(
            manifest_id=ids["man"], run_id=ids["run"], scope=scope,
            workflow_definition_id=ids["wfd"], workflow_version_id=ids["wfv"],
            workflow_hash=zero, compiled_graph_hash=zero, compiler_version="foundation",
        )
        output = domain.OutputVersion(
            output_version_id=ids["outv"], output_id=ids["out"], workspace_id=ids["wsp"],
            project_id=ids["prj"], asset_id=ids["ast"], run_id=ids["run"], manifest_id=ids["man"],
            version=1, checksum=zero, immutable=True,
        )
        for name, value in (("asset", asset), ("manifest", manifest), ("output", output)):
            dumped = value.model_dump(mode="json")
            if any(key.lower() in FORBIDDEN_PROPERTY_NAMES for key in dumped):
                blockers.append(f"domain {name} sample exposes a forbidden DTO key")
        # StructuredCommand is intentionally checked for the canonical field
        # vocabulary, not merely constructed with the legacy defaults.
        command_fields = getattr(domain.StructuredCommand, "model_fields", {})
        schema_field = command_fields.get("schema_version")
        if schema_field is None or schema_field.default != "1.0":
            blockers.append("domain StructuredCommand schema_version is not '1.0'")
        return_values = {str(item.value) for item in domain.ReturnMode}
        if return_values != {"json", "redirect", "sse"}:
            blockers.append("domain ReturnMode does not match json|redirect|sse")
        status_field = command_fields.get("status")
        status_annotation = str(getattr(status_field, "annotation", ""))
        if not all(item in status_annotation for item in ("draft", "accepted", "rejected", "executing", "completed", "expired")):
            blockers.append("domain StructuredCommand status vocabulary is not canonical")
        command_type_field = command_fields.get("command_type")
        command_type_annotation = str(getattr(command_type_field, "annotation", ""))
        if not all(item in command_type_annotation for item in ("generate", "reroll", "repair", "import_asset", "handoff")):
            blockers.append("domain StructuredCommand command_type vocabulary is not canonical")
        constraints_field = command_fields.get("constraints")
        constraints_annotation = str(getattr(constraints_field, "annotation", ""))
        if "StructuredCommandConstraints" not in constraints_annotation:
            blockers.append("domain StructuredCommand constraints shape is not canonical")
        receipt_field = command_fields.get("receipt_id")
        if receipt_field is None or getattr(receipt_field, "default", None) is not None or getattr(receipt_field, "default_factory", None) is not None:
            blockers.append("domain StructuredCommand receipt_id must be optional/null until a receipt exists")
        base_ref = domain.SourceRef(source_type=domain.SourceRefType.ASSET, source_ref_version_id=ids["ast"], checksum=zero)
        command_base = {
            "workspace_id": ids["wsp"],
            "project_id": ids["prj"],
            "principal_id": ids["prn"],
            "command_type": "generate",
            "source_refs": (base_ref,),
            "idempotency_key": "contract-negative-1",
            "input_checksum": zero,
        }
        invalid_commands: dict[str, dict[str, Any]] = {
            "empty_source_refs": {"source_refs": ()},
            "too_many_source_refs": {
                "source_refs": tuple(
                    domain.SourceRef(source_type=domain.SourceRefType.ASSET, source_ref_version_id=f"ast_{index:012d}", checksum=zero)
                    for index in range(65)
                )
            },
            "empty_keep_label": {"constraints": {"keep": ("",)}},
            "empty_weight_key": {"constraints": {"weights": {"": 0.5}}},
            "path_keep_label": {"constraints": {"keep": ("../escape",)}},
            "path_weight_key": {"constraints": {"weights": {"C:/secret": 0.5}}},
            "empty_role": {"source_refs": ({"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": ""},)},
            "path_role": {"source_refs": ({"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": "../escape"},)},
            "absolute_role": {"source_refs": ({"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": "C:/secret"},)},
            "nul_role": {"source_refs": ({"source_type": "asset", "source_ref_version_id": ids["ast"], "checksum": zero, "role": "\x00"},)},
            "duplicate_source_ref_checksum": {
                "source_refs": (
                    base_ref,
                    domain.SourceRef(source_type=domain.SourceRefType.ASSET, source_ref_version_id=ids["ast"], checksum="f" * 64),
                )
            },
        }
        for case, patch in invalid_commands.items():
            candidate = dict(command_base)
            candidate.update(patch)
            try:
                domain.StructuredCommand(**candidate)
            except ValidationError:
                continue
            blockers.append(f"domain StructuredCommand negative case unexpectedly accepted: {case}")

        # Phase 3 core-image domain samples.  These are intentionally built
        # from the real Pydantic classes rather than dicts so contracts cannot
        # pass while the API/domain has a stale field name or prefix.
        core_classes = (
            "IdentityReference", "CharacterIdentityPack", "CharacterIdentityVersion", "Pattern", "PatternVersion",
            "PatternSet", "RenderProfile", "WorkflowSelector", "ComposePlan", "Batch", "BatchItem", "Evaluation",
            "Revision", "GalleryItem",
        )
        missing_core = [name for name in core_classes if not hasattr(domain, name)]
        if missing_core:
            blockers.append("domain core image classes unavailable: " + ",".join(missing_core))
        else:
            try:
                refs = tuple(
                    domain.IdentityReference(asset_id=ids["ast"], role=role, weight=weight)
                    for role, weight in (("face", 1.0), ("body", 0.8), ("style", 0.5))
                )
                pack = domain.CharacterIdentityPack(pack_id=ids["idp"], workspace_id=ids["wsp"], project_id=ids["prj"], name="fixture")
                identity_version = domain.CharacterIdentityVersion(
                    version_id=ids["idv"], pack_id=ids["idp"], workspace_id=ids["wsp"], project_id=ids["prj"], version=1, references=refs,
                )
                pattern = domain.Pattern(pattern_id=ids["pat"], workspace_id=ids["wsp"], project_id=ids["prj"], name="fixture")
                pattern_version = domain.PatternVersion(
                    version_id=ids["ptv"], pattern_id=ids["pat"], workspace_id=ids["wsp"], project_id=ids["prj"], version=1,
                    character_slots=("slot_aaaaaaaaaaaa",), take=("keep pose",), do_not_take=("bad crop",),
                )
                pattern_set = domain.PatternSet(
                    set_id=ids["pts"], workspace_id=ids["wsp"], project_id=ids["prj"], name="fixture",
                    pattern_version_ids=(ids["ptv"],), ordering=(ids["ptv"],), keep_preview={"pose": ("keep",)}, change_preview={"seed": ("change",)},
                )
                profile = domain.RenderProfile(
                    profile_id=ids["rpf"], workspace_id=ids["wsp"], project_id=ids["prj"], name="fixture", workflow_version_id=ids["wfv"],
                )
                selector = domain.WorkflowSelector(
                    selector_id=ids["wsl"], profile_id=ids["rpf"], workflow_version_id=ids["wfv"], enabled=False, verification="unverified",
                )
                compose = domain.ComposePlan(
                    compose_id=ids["cmp"], workspace_id=ids["wsp"], project_id=ids["prj"], identity_version_id=ids["idv"],
                    pattern_version_ids=(ids["ptv"],), render_profile_id=ids["rpf"], seeds=(101, 202), prompt="",
                )
                batch = domain.Batch(
                    batch_id=ids["bat"], workspace_id=ids["wsp"], project_id=ids["prj"], compose_id=ids["cmp"], identity_version_id=ids["idv"],
                    pattern_version_ids=(ids["ptv"],), seeds=(101, 202), idempotency_key="contract-core-001", plan_checksum=zero,
                )
                batch_item = domain.BatchItem(
                    item_id=ids["bti"], batch_id=ids["bat"], workspace_id=ids["wsp"], project_id=ids["prj"], identity_version_id=ids["idv"],
                    pattern_version_id=ids["ptv"], render_profile_id=ids["rpf"], seed=101, run_id=ids["run"], manifest_id=ids["man"],
                )
                evaluation = domain.Evaluation(
                    evaluation_id=ids["eva"], workspace_id=ids["wsp"], project_id=ids["prj"], source_type=domain.EvaluationSourceType.OUTPUT_VERSION,
                    source_id=ids["outv"], decision=domain.OutputDecision.GOOD, reason="fixture", dimensions={"overall": 1.0}, notes="fixture",
                    evaluator_principal_id=ids["prn"], winner=True,
                )
                revision = domain.Revision(
                    revision_id=ids["rev"], workspace_id=ids["wsp"], project_id=ids["prj"], parent_run_id=ids["run"], child_run_id=ids["run"],
                    change_type="seed_only", diff={"seed": 202}, preserved_manifest_id=ids["man"],
                )
                gallery = domain.GalleryItem(
                    gallery_id=ids["gal"], workspace_id=ids["wsp"], project_id=ids["prj"], asset_id=ids["ast"], output_version_id=ids["outv"],
                    pattern_version_id=ids["ptv"], checksum=zero,
                )
                core_values = (pack, identity_version, pattern, pattern_version, pattern_set, profile, selector, compose, batch, batch_item, evaluation, revision, gallery)
                for value in core_values:
                    dumped = value.model_dump(mode="json")
                    if any(key.lower() in FORBIDDEN_PROPERTY_NAMES for key in dumped):
                        blockers.append(f"domain core DTO {type(value).__name__} exposes a forbidden property")
            except (ValidationError, ValueError, TypeError, AttributeError) as exc:
                blockers.append(f"domain core image sample construction failed: {type(exc).__name__}")

        try:
            from generation_studio import llm as llm_domain

            llm_classes = (
                "ProviderCapability", "PromptAssetBundle", "PromptRequest", "PromptOutput",
                "PromptGenerationJob", "PromptDraft", "PromptRevision", "WorkflowProposal",
            )
            missing_llm = [name for name in llm_classes if not hasattr(llm_domain, name)]
            if missing_llm:
                blockers.append("domain LLM assistant classes unavailable: " + ",".join(missing_llm))
            else:
                required_llm_fields = {
                    "PromptAssetBundle": {"purpose", "asset_family"},
                    "PromptRequest": {"purpose"},
                    "PromptGenerationJob": {
                        "purpose", "attempt", "max_attempts", "recovery_count", "cancel_requested",
                        "claimed_by", "lease_expires_at", "cancellation_requested_at", "last_recovered_at",
                    },
                    "WorkflowProposal": {
                        "draft_id", "prompt_revision_id", "parent_revision_id", "context_refs",
                        "context_checksum", "proposal_checksum",
                    },
                }
                for class_name, expected_fields in required_llm_fields.items():
                    model_fields = set(getattr(getattr(llm_domain, class_name), "model_fields", {}))
                    missing_fields = sorted(expected_fields - model_fields)
                    if missing_fields:
                        blockers.append(f"domain LLM {class_name} fields missing: {','.join(missing_fields)}")
                proposal_fields = getattr(llm_domain.WorkflowProposal, "model_fields", {})
                for field_name in ("proposal_checksum", "context_checksum"):
                    field = proposal_fields.get(field_name)
                    if field is not None and (not field.is_required() or getattr(field, "default", None) is None):
                        blockers.append(f"domain LLM WorkflowProposal.{field_name} must be required and non-null")
                bundle_purpose = getattr(llm_domain.PromptAssetBundle, "model_fields", {}).get("purpose")
                if bundle_purpose is not None and not bundle_purpose.is_required():
                    blockers.append("domain LLM PromptAssetBundle.purpose must be version-pinned, not a fallback default")
                bundle = llm_domain.PromptAssetLoader().load("image", purpose="image_prompt")
                if not (
                    re.fullmatch(PREFIX_PATTERNS["system_instruction_version_id"], bundle.system_instruction_id)
                    and re.fullmatch(PREFIX_PATTERNS["few_shot_set_version_id"], bundle.few_shot_set_id)
                    and re.fullmatch(PREFIX_PATTERNS["output_format_version_id"], bundle.output_format_id)
                    and set(bundle.checksums) == {"system", "few_shot", "output_format"}
                    and all(re.fullmatch(r"[a-f0-9]{64}", value) for value in bundle.checksums.values())
                ):
                    blockers.append("domain LLM prompt asset bundle does not preserve opaque IDs/checksums")
                prompt_request = llm_domain.PromptRequest(
                    media="image", purpose="image_prompt", request="safe contract sample", provider_id="fake", model_id="fake-v1",
                    system_instruction_version=1, few_shot_version=1, output_format_version=1,
                    idempotency_key="llm-domain-sample-001",
                )
                prompt_output = llm_domain.PromptOutput(positive="safe output", negative="watermark")
                revision = llm_domain.PromptRevision(
                    revision_id=ids["prv"], draft_id=ids["pdr"], revision=1, output=prompt_output,
                    provider_id="fake", model_id="fake-v1", system_instruction_version=1,
                    few_shot_version=1, output_format_version=1,
                )
                draft = llm_domain.PromptDraft(
                    draft_id=ids["pdr"], job_id=ids["pgj"], workspace_id=ids["wsp"], project_id=ids["prj"],
                    input=prompt_request, current_revision_id=ids["prv"], revisions=(revision,),
                )
                job = llm_domain.PromptGenerationJob(
                    job_id=ids["pgj"], workspace_id=ids["wsp"], project_id=ids["prj"], principal_id=ids["prn"],
                    request=prompt_request, provider_id="fake", model_id="fake-v1", system_instruction_id=bundle.system_instruction_id,
                    few_shot_set_id=bundle.few_shot_set_id, output_format_id=bundle.output_format_id, request_digest=zero,
                    purpose="image_prompt", status="succeeded", draft_id=ids["pdr"], attempt=1, max_attempts=3,
                    recovery_count=0, cancel_requested=False, claimed_by=None, lease_expires_at=None,
                    cancellation_requested_at=None, last_recovered_at=None,
                )
                invalid_claim = job.model_dump(mode="json")
                invalid_claim.update({"status": "running", "claimed_by": "not-a-worker", "lease_owner": "not-a-worker", "lease_expires_at": datetime.now(UTC).isoformat()})
                try:
                    llm_domain.PromptGenerationJob.model_validate(invalid_claim)
                except ValidationError:
                    pass
                else:
                    blockers.append("domain LLM PromptGenerationJob accepts a non-opaque claimed_by worker ID")
                proposal = llm_domain.WorkflowProposal(
                    proposal_id=ids["wfp"], workspace_id=ids["wsp"], project_id=ids["prj"], draft_id=ids["pdr"],
                    prompt_revision_id=ids["prv"], parent_revision_id=None, context_refs=(), context_checksum=zero, proposal_checksum=zero,
                    workflow_version_id=ids["wfv"], render_profile_id=ids["rpf"],
                    semantic_diff=({"field": "seed", "name": "seed", "before": 1, "after": 2},),
                )
                capability = llm_domain.ProviderCapability(provider_id="fake", model_id="fake-v1")
                for value in (bundle, prompt_request, prompt_output, revision, draft, job, proposal, capability):
                    serialized = json.dumps(value.model_dump(mode="json"), ensure_ascii=False).lower()
                    if any(f'"{key}"' in serialized for key in FORBIDDEN_PROPERTY_NAMES):
                        blockers.append(f"domain LLM DTO {type(value).__name__} exposes a forbidden property")
        except (ImportError, ModuleNotFoundError, ValidationError, ValueError, TypeError, AttributeError) as exc:
            blockers.append(f"domain LLM assistant sample construction failed: {type(exc).__name__}")

        try:
            from generation_studio import h3 as h3_domain

            required_h3_classes = {
                "H3Guide", "H3AssetBinding", "H3BaseContent", "H3ReferenceContent", "H3Job",
                "H3Plan", "H3Preview", "H3Validation", "H3PlanRevision", "H3Application",
            }
            missing_h3 = sorted(name for name in required_h3_classes if not hasattr(h3_domain, name))
            if missing_h3:
                blockers.append("domain H3 classes unavailable: " + ",".join(missing_h3))
            else:
                binding_checksum = h3_domain.H3AssetBinding.model_fields.get("source_checksum")
                if binding_checksum is None or not binding_checksum.is_required():
                    blockers.append("domain H3AssetBinding.source_checksum must be a required immutable snapshot")
                for class_name in ("H3PlanRevision", "H3Application"):
                    if "asset_bindings" not in getattr(getattr(h3_domain, class_name), "model_fields", {}):
                        blockers.append(f"domain {class_name} must retain checksum-pinned asset_bindings")
                base_content = h3_domain.H3BaseContent(
                    mode="T2VA",
                    integrated_multimodal_description=(
                        "[Shot 1] Live-action, cinematic, a medium shot frames a subject while the camera pushes in at slow speed."
                    ),
                    overall_soundscape="Natural room ambience.",
                    non_diegetic_music="Sparse piano notes at a slow tempo.",
                )
                reference_content = h3_domain.H3ReferenceContent(
                    subject_definitions=(h3_domain.H3ReferenceSubject(label="<Subject 1>", description="A safe subject."),),
                    summary="[reference generation] A safe scene with <Subject 1>.",
                    retention_analysis="<Subject 1>: fully_preserved.",
                    detailed_description=(
                        "The target video uses a cinematic live-action style. [Shot 1] A medium shot frames <Subject 1> while the camera holds a static shot."
                    ),
                    overall_soundscape="Natural room ambience.",
                    non_diegetic_music="Sparse piano notes at a slow tempo.",
                )
                for content in (base_content, reference_content):
                    semantic_errors = h3_domain.validate_h3_content(content)
                    if semantic_errors:
                        blockers.append(f"domain H3 valid {content.kind} sample failed semantic validation")
                    contract_errors = validate_h3_prompt_semantics(content.model_dump(mode="json", exclude_none=True))
                    if contract_errors:
                        blockers.append(f"domain H3 {content.kind} diverges from contract semantic validator: {contract_errors[0]}")
                    exact_errors = validate_h3_exact_output(h3_domain.render_h3_plain(content), content.kind)
                    if exact_errors:
                        blockers.append(f"domain H3 {content.kind} exact renderer diverges from contract: {exact_errors[0]}")
                parity_cases = (
                    ({
                        "kind": "h3_base", "mode": "T2VA", "alignment_instruction": None,
                        "integrated_multimodal_description": (
                            "[Shot 1] Live-action cinematic framing; the camera holds static on (S1), who says "
                            "<d>[Japanese] こんにちは</d>. <scenetrans> "
                            "[Shot 2] At 00:02.000 The camera cuts to <visible_text>東京</visible_text>. <scenetrans>"
                        ),
                        "overall_soundscape": "Natural room ambience.",
                        "non_diegetic_music": "Sparse piano notes.",
                    }, True, "tagged CJK/per-shot transitions"),
                    ({
                        "kind": "h3_base", "mode": "FL2VA",
                        "alignment_instruction": (
                            "How the reference pictures align with the target video - Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                            "Picture 2 (from Shot 2) aligns with the 4.00-second mark of the target video."
                        ),
                        "integrated_multimodal_description": (
                            "[Shot 1] Live-action cinematic framing; the camera holds static. "
                            "[Shot 2] At 00:02.000 The camera cuts to a close-up."
                        ),
                        "overall_soundscape": "Natural room ambience.",
                        "non_diegetic_music": "Sparse piano notes.",
                    }, False, "exact em-dash alignment"),
                )
                for document, expected_valid, label in parity_cases:
                    contract_valid = not validate_h3_prompt_semantics(document)
                    domain_valid = not h3_domain.validate_h3_content(document)
                    if contract_valid != expected_valid:
                        blockers.append(f"contract H3 parity fixture has incorrect expectation: {label}")
                    if domain_valid != contract_valid:
                        blockers.append(f"domain H3 validator diverges from canonical contract: {label}")
                h3_domain.H3AssetBinding(
                    source_type="asset", source_id=ids["ast"], source_checksum=zero,
                    media_type="picture", label="<Picture 1>", role="reference",
                )
                for invalid_binding in (
                    {"source_type": "asset", "source_id": ids["run"], "source_checksum": zero, "media_type": "picture", "label": "<Picture 1>", "role": "reference"},
                    {"source_type": "asset", "source_id": "C:/private/frame.png", "source_checksum": zero, "media_type": "picture", "label": "<Picture 1>", "role": "reference"},
                    {"source_type": "asset", "source_id": ids["ast"], "source_checksum": zero, "media_type": "audio", "label": "<Audio 1>", "role": "reference"},
                ):
                    try:
                        h3_domain.H3AssetBinding.model_validate(invalid_binding)
                    except (ValidationError, ValueError):
                        pass
                    else:
                        blockers.append("domain H3AssetBinding accepts wrong-prefix/path/media-role input")
                        break
                validation_fields = set(getattr(h3_domain.H3Validation, "model_fields", {}))
                if "validated_plan_checksum" not in validation_fields:
                    blockers.append("domain H3Validation does not expose the checksum of validated typed content")
                else:
                    validation = h3_domain.H3Validation(
                        validation_id=ids["h3c"], preview_id=ids["h3v"], workspace_id=ids["wsp"], project_id=ids["prj"],
                        valid=True, errors=(), validated_plan_checksum=zero, guide_revision_id=ids["h3g"],
                    )
                    validation_document = json.loads(json.dumps(h3_domain.validation_payload(validation), default=lambda value: value.isoformat()))
                    validation_schema = json.loads((root / "packages/contracts/json-schema/h3-validation.schema.json").read_text(encoding="utf-8"))
                    if Draft202012Validator is not None and not Draft202012Validator(validation_schema).is_valid(validation_document):
                        blockers.append("domain H3Validation payload does not round-trip through canonical h3-validation.schema.json")
        except (ImportError, ModuleNotFoundError, ValidationError, ValueError, TypeError, AttributeError) as exc:
            blockers.append(f"domain H3 sample construction failed: {type(exc).__name__}")

        try:
            from generation_studio import pipeline as pipeline_domain

            required_pipeline = {
                "PipelineRef", "CasAssetRef", "PipelineOutputRef", "PipelineStageContract",
                "PipelinePlan", "PipelineStageRun", "PipelineRun", "InMemoryPipelineStore",
                "default_stage_contracts",
            }
            missing_pipeline = sorted(name for name in required_pipeline if not hasattr(pipeline_domain, name))
            if missing_pipeline:
                blockers.append("domain Pipeline classes unavailable: " + ",".join(missing_pipeline))
            else:
                expected_stage_types = {
                    "composition", "identity_replace", "img2img", "inpaint", "repair",
                    "upscale", "external_handoff", "custom",
                }
                stage_field = pipeline_domain.PipelineStageContract.model_fields.get("stage_type")
                annotation = getattr(stage_field, "annotation", None)
                actual_stage_types = set(getattr(annotation, "__args__", ()))
                if actual_stage_types != expected_stage_types:
                    blockers.append(
                        "domain PipelineStageContract stage_type vocabulary mismatch: "
                        + ",".join(sorted(str(value) for value in actual_stage_types ^ expected_stage_types))
                    )
                stage_docs = [item.model_dump(mode="json") for item in pipeline_domain.default_stage_contracts()]
                plan_document = {
                    "pipeline_id": "pip_aaaaaaaaaaaa", "workspace_id": ids["wsp"], "project_id": ids["prj"],
                    "pattern_ref": {"ref_type": "pattern", "ref_id": ids["ptv"], "checksum": zero, "role": "pattern"},
                    "stage_contracts": stage_docs, "idempotency_key": "pipeline-domain-sample-001",
                    "plan_checksum": zero, "created_at": datetime.now(UTC).isoformat(), "name": "sample",
                }
                semantic_errors = validate_pipeline_plan_semantics(plan_document)
                if semantic_errors:
                    blockers.append("domain Pipeline defaults diverge from semantic contract: " + semantic_errors[0])
                pipeline_schema = json.loads((root / "packages/contracts/json-schema/pipeline-plan.schema.json").read_text(encoding="utf-8"))
                if Draft202012Validator is not None:
                    schema_store = {}
                    for schema_path in (root / "packages/contracts/json-schema").glob("pipeline-*.schema.json"):
                        schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
                        schema_store[schema_doc["$id"]] = schema_doc
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        resolver = __import__("jsonschema").RefResolver.from_schema(pipeline_schema, store=schema_store)
                    if not Draft202012Validator(pipeline_schema, resolver=resolver).is_valid(plan_document):
                        blockers.append("domain Pipeline plan does not round-trip through canonical pipeline-plan.schema.json")
                for unsafe in (
                    {"ref_type": "asset", "ref_id": "C:/private/source.png", "checksum": zero},
                    {"ref_type": "asset", "ref_id": ids["run"], "checksum": zero},
                ):
                    try:
                        pipeline_domain.PipelineRef.model_validate(unsafe)
                    except (ValidationError, ValueError):
                        pass
                    else:
                        blockers.append("domain PipelineRef accepts path or wrong-prefix input")
                        break
        except (ImportError, ModuleNotFoundError, ValidationError, ValueError, TypeError, AttributeError) as exc:
            blockers.append(f"domain Pipeline sample construction failed: {type(exc).__name__}")
    except (ImportError, ModuleNotFoundError, ValidationError, AttributeError, ValueError) as exc:
        blockers.append(f"Pydantic/domain cross-validation unavailable: {type(exc).__name__}")

    try:
        from apps.api import main as api_module

        app = api_module.app
        h3_validation_request_model = getattr(api_module, "H3ValidationRequest", None)
        if h3_validation_request_model is None:
            blockers.append("backend H3ValidationRequest model is unavailable")
        else:
            h3_validation_request_fields = set(getattr(h3_validation_request_model, "model_fields", {}))
            missing_h3_validation_fields = sorted({"idempotency_key", "content", "expected_plan_checksum"} - h3_validation_request_fields)
            if missing_h3_validation_fields:
                blockers.append("backend H3ValidationRequest fields missing: " + ",".join(missing_h3_validation_fields))
        h3_revision_request_model = getattr(api_module, "H3RevisionCreateRequest", None)
        if h3_revision_request_model is None:
            blockers.append("backend H3RevisionCreateRequest model is unavailable")
        else:
            exact_field = getattr(h3_revision_request_model, "model_fields", {}).get("exact_output")
            if exact_field is None or exact_field.is_required():
                blockers.append("backend H3RevisionCreateRequest must accept typed content without caller-rendered exact_output")
        job_fields = set(getattr(api_module.JobResponse, "model_fields", {}))
        required_job_fields = {
            "output_version_ids", "output_asset_urls", "pattern_version_id", "identity_version_id", "source",
            "purpose", "output_kind", "h3_application_id", "h3_revision_id", "h3_plan_id",
        }
        missing_job_fields = sorted(required_job_fields - job_fields)
        if missing_job_fields:
            blockers.append("backend JobResponse fields missing: " + ",".join(missing_job_fields))
        else:
            try:
                canonical_job = api_module.JobResponse.model_validate({
                    "job_id": "run_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
                    "status": "succeeded", "progress": 1, "created_at": "2026-08-08T00:00:00Z", "updated_at": "2026-08-08T00:00:00Z",
                    "attempt": 1, "cancel_requested": False, "output_asset_ids": ["ast_aaaaaaaaaaaa"],
                    "output_asset_urls": ["/api/v1/assets/ast_aaaaaaaaaaaa/content"],
                    "output_version_ids": ["outv_aaaaaaaaaaaa"], "pattern_version_id": "ptv_aaaaaaaaaaaa",
                    "identity_version_id": "idv_aaaaaaaaaaaa",
                    "source": {"source_type": "direct", "source_id": "run_aaaaaaaaaaaa", "manifest_id": "man_aaaaaaaaaaaa", "parent_run_id": None},
                }).model_dump(mode="json")
                job_schema = json.loads((root / "packages/contracts/json-schema/job.schema.json").read_text(encoding="utf-8"))
                if Draft202012Validator is not None and not Draft202012Validator(job_schema).is_valid(canonical_job):
                    blockers.append("backend JobResponse does not round-trip through canonical job.schema.json")
                invalid_job = dict(canonical_job)
                invalid_job["source"] = {"source_type": "direct", "source_id": "ast_aaaaaaaaaaaa", "manifest_id": "man_aaaaaaaaaaaa"}
                try:
                    api_module.JobResponse.model_validate(invalid_job)
                except ValidationError:
                    pass
                else:
                    blockers.append("backend JobResponse accepts a source_type/source_id prefix mismatch")
                h3_job = dict(canonical_job)
                h3_job.update({
                    "purpose": "h3_base", "output_kind": "video",
                    "h3_application_id": "h3a_aaaaaaaaaaaa", "h3_revision_id": "h3r_aaaaaaaaaaaa",
                    "h3_plan_id": "h3p_aaaaaaaaaaaa",
                    "source": {"source_type": "h3_application", "source_id": "h3a_aaaaaaaaaaaa", "manifest_id": "man_aaaaaaaaaaaa", "parent_run_id": None},
                })
                canonical_h3_job = api_module.JobResponse.model_validate(h3_job).model_dump(mode="json")
                if Draft202012Validator is not None and not Draft202012Validator(job_schema).is_valid(canonical_h3_job):
                    blockers.append("backend H3 JobResponse does not round-trip through canonical job.schema.json")
                if validate_job_h3_lineage_semantics(canonical_h3_job):
                    blockers.append("backend H3 JobResponse violates H3 lineage semantics")
                mismatched_h3 = dict(h3_job)
                mismatched_h3["source"] = {**h3_job["source"], "source_id": "h3a_bbbbbbbbbbbb"}
                try:
                    api_module.JobResponse.model_validate(mismatched_h3)
                except ValidationError:
                    pass
                else:
                    blockers.append("backend JobResponse accepts cross-resource H3 application lineage")
            except (ValidationError, ValueError, TypeError, AttributeError) as exc:
                blockers.append(f"backend JobResponse canonical sample failed: {type(exc).__name__}")
        capabilities_model = getattr(api_module, "AssistantCapabilitiesResponse", None)
        if capabilities_model is None:
            blockers.append("backend AssistantCapabilitiesResponse model is unavailable")
        else:
            capability_fields = set(getattr(capabilities_model, "model_fields", {}))
            missing_capability_fields = sorted({"workspace_id", "project_id", "providers", "verified_at"} - capability_fields)
            if missing_capability_fields:
                blockers.append("backend AssistantCapabilitiesResponse fields missing: " + ",".join(missing_capability_fields))
            try:
                from fastapi.testclient import TestClient

                capability_schema = json.loads((root / "packages/contracts/json-schema/assistant-capability.schema.json").read_text(encoding="utf-8"))
                request_refs_schema = json.loads((root / "packages/contracts/json-schema/assistant-version-refs.schema.json").read_text(encoding="utf-8"))
                with TestClient(api_module.create_app(scope=scope)) as client:
                    response = client.get("/api/v1/assistant/capabilities")
                if response.status_code != 200:
                    blockers.append(f"backend assistant capabilities HTTP sample failed: {response.status_code}")
                else:
                    envelope = response.json()
                    if (envelope.get("workspace_id"), envelope.get("project_id")) != (scope.workspace_id, scope.project_id):
                        blockers.append("backend assistant capabilities response is not current-scope")
                    providers = envelope.get("providers")
                    if not isinstance(providers, list) or not providers:
                        blockers.append("backend assistant capabilities response has no providers")
                    else:
                        for provider in providers:
                            if Draft202012Validator is not None and not Draft202012Validator(capability_schema).is_valid(provider):
                                blockers.append("backend assistant provider does not round-trip through capability schema")
                                continue
                            for error in validate_assistant_capability_semantics(provider):
                                blockers.append("backend assistant capability semantic mismatch: " + error)
                            for selection in provider.get("version_refs", []):
                                request_refs = {
                                    name: {key: value for key, value in selection[name].items() if key != "label"}
                                    for name in ("system_instruction", "few_shot_set", "output_format")
                                }
                                if Draft202012Validator is not None and not Draft202012Validator(request_refs_schema).is_valid(request_refs):
                                    blockers.append("backend capability version_refs cannot be used as a job request")
            except (ValidationError, ValueError, TypeError, AttributeError, KeyError) as exc:
                blockers.append(f"backend assistant capabilities cross-validation failed: {type(exc).__name__}")

        # Core WIP image execution binding and Compose preview fields must be
        # discoverable at the same HTTP boundary as their OpenAPI contracts.
        binding_request_model = getattr(api_module, "RenderProfileImageBindingRequest", None)
        if binding_request_model is None:
            blockers.append("backend RenderProfileImageBindingRequest model is unavailable")
        else:
            missing = sorted({"image_model_selection_id", "idempotency_key"} - set(getattr(binding_request_model, "model_fields", {})))
            if missing:
                blockers.append("backend RenderProfileImageBindingRequest fields missing: " + ",".join(missing))
        compose_request_model = getattr(api_module, "ComposePreviewRequest", None)
        if compose_request_model is None:
            blockers.append("backend ComposePreviewRequest model is unavailable")
        else:
            missing = sorted({"workspace_id", "project_id", "identity_version_id", "pattern_version_ids", "render_profile_id", "seeds", "prompt", "negative_prompt", "idempotency_key"} - set(getattr(compose_request_model, "model_fields", {})))
            if missing:
                blockers.append("backend ComposePreviewRequest fields missing: " + ",".join(missing))

        expected_methods = {
            "/api/v1/health": {"GET"},
            "/api/v1/capabilities": {"GET"},
            "/api/v1/session": {"GET"},
            "/api/v1/workspaces": {"GET", "POST"},
            "/api/v1/projects": {"GET", "POST"},
            "/api/v1/jobs": {"GET", "POST"},
            "/api/v1/jobs/{run_id}": {"GET"},
            "/api/v1/jobs/{run_id}/cancel": {"POST"},
            "/api/v1/jobs/{run_id}/retry": {"POST"},
            "/api/v1/assets": {"GET", "POST"},
            "/api/v1/assets/upload": {"POST"},
            "/api/v1/assets/{asset_id}/content": {"GET"},
            "/api/v1/identity-packs": {"GET", "POST"},
            "/api/v1/identity-packs/{identity_pack_id}": {"GET"},
            "/api/v1/identity-packs/{identity_pack_id}/versions": {"POST"},
            "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish": {"POST"},
            "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles": {"GET", "POST"},
            "/api/v1/identity-strategy-profiles/{strategy_profile_id}": {"GET"},
            "/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify": {"POST"},
            "/api/v1/identity-strategy-profiles/{strategy_profile_id}/calibration-evidence": {"GET", "POST"},
            "/api/v1/patterns": {"GET", "POST"},
            "/api/v1/patterns/{pattern_id}": {"GET"},
            "/api/v1/patterns/{pattern_id}/versions": {"POST"},
            "/api/v1/patterns/{pattern_id}/versions/{pattern_version_id}/promote-good": {"POST"},
            "/api/v1/pattern-sets": {"POST"},
            "/api/v1/pattern-sets/{pattern_set_id}/promote": {"POST"},
            "/api/v1/render-profiles": {"GET", "POST"},
            "/api/v1/render-profiles/{render_profile_id}/image-execution-binding": {"POST"},
            "/api/v1/workflow-selectors/resolve": {"POST"},
            "/api/v1/compose/preview": {"POST"},
            "/api/v1/batches": {"GET", "POST"},
            "/api/v1/batches/{batch_id}": {"GET"},
            "/api/v1/batches/{batch_id}/cancel": {"POST"},
            "/api/v1/batches/{batch_id}/items/{batch_item_id}/retry": {"POST"},
            "/api/v1/gallery": {"GET"},
            "/api/v1/compares": {"GET", "POST"},
            "/api/v1/compares/{compare_id}": {"GET"},
            "/api/v1/compares/{compare_id}/winner": {"POST"},
            "/api/v1/comparisons": {"GET", "POST"},
            "/api/v1/comparisons/{compare_id}": {"GET"},
            "/api/v1/comparisons/{compare_id}/winner": {"POST"},
            "/api/v1/evaluations": {"GET", "POST"},
            "/api/v1/evaluations/history": {"GET"},
            "/api/v1/evaluations/{evaluation_id}": {"GET"},
            "/api/v1/jobs/{run_id}/reroll": {"POST"},
            "/api/v1/revisions": {"GET", "POST"},
            "/api/v1/revisions/{revision_id}": {"GET"},
            "/api/v1/manifests/{manifest_id}/diff": {"GET"},
            "/api/v1/manga/capabilities": {"GET"},
            "/api/v1/manga/compile": {"POST"},
            "/api/v1/assistant/capabilities": {"GET"},
            "/api/v1/assistant/artifacts/{artifact_id}": {"GET"},
            "/api/v1/assistant/artifacts/{artifact_id}/start-over": {"POST"},
            "/api/v1/assistant/sessions": {"POST"},
            "/api/v1/assistant/sessions/{session_id}": {"GET"},
            "/api/v1/assistant/proposals": {"POST"},
            "/api/v1/assistant/proposals/{proposal_id}": {"GET"},
            "/api/v1/assistant/proposals/{proposal_id}/apply": {"POST"},
            "/api/v1/assistant/proposals/{proposal_id}/discard": {"POST"},
            "/api/v1/prompt-generation-jobs": {"GET", "POST"},
            "/api/v1/prompt-generation-jobs/{prompt_generation_job_id}": {"GET"},
            "/api/v1/prompt-generation-jobs/{prompt_generation_job_id}/cancel": {"POST"},
            "/api/v1/workflow-proposals": {"POST"},
            "/api/v1/workflow-proposals/{workflow_proposal_id}": {"GET"},
            "/api/v1/workflow-proposals/{workflow_proposal_id}/confirm": {"POST"},
            "/api/v1/workflow-proposals/{workflow_proposal_id}/reject": {"POST"},
            "/api/v1/workflow-proposals/{workflow_proposal_id}/apply": {"POST"},
            "/api/v1/assistant/events": {"GET"},
            "/api/v1/events": {"GET"},
            "/api/v1/video/capabilities": {"GET"},
            "/api/v1/video/profiles": {"GET"},
            "/api/v1/video/plans/natural": {"POST"},
            "/api/v1/video/plans/manual": {"POST"},
            "/api/v1/video/plans/{video_plan_id}": {"GET"},
            "/api/v1/video/plans/{video_plan_id}/preview": {"POST"},
            "/api/v1/video/previews/{video_preview_id}/apply": {"POST"},
            "/api/v1/video/applications/{video_application_id}/run": {"POST"},
            "/api/v1/video/jobs": {"GET"},
            "/api/v1/video/jobs/{video_job_id}": {"GET"},
            "/api/v1/video/jobs/{video_job_id}/cancel": {"POST"},
            "/api/v1/video/jobs/{video_job_id}/retry": {"POST"},
            "/api/v1/video/history": {"GET"},
            "/api/v1/h3/guides": {"GET"},
            "/api/v1/h3/capabilities": {"GET"},
            "/api/v1/h3-productions/{production_id}/initial-workflow-proof": {"POST"},
            "/api/v1/h3/director-draft": {"GET", "PUT", "DELETE"},
            "/api/v1/h3/jobs": {"POST"},
            "/api/v1/h3/jobs/{h3_job_id}": {"GET", "DELETE"},
            "/api/v1/h3/plans/{h3_plan_id}": {"GET"},
            "/api/v1/h3/plans/{h3_plan_id}/preview": {"POST"},
            "/api/v1/h3/previews/{h3_preview_id}/validate": {"POST"},
            "/api/v1/h3/previews/{h3_preview_id}/revisions": {"POST"},
            "/api/v1/h3/revisions/{h3_revision_id}/apply": {"POST"},
            "/api/v1/h3/applications/{h3_application_id}/confirm": {"POST"},
            "/api/v1/h3/history": {"GET"},
            "/api/v1/h3/revisions/{h3_revision_id}/reuse": {"POST"},
            "/api/v1/pipelines": {"GET", "POST"},
            "/api/v1/pipelines/{pipeline_id}": {"GET"},
            "/api/v1/pipelines/{pipeline_id}/runs": {"POST"},
            "/api/v1/pipeline-runs": {"GET"},
            "/api/v1/pipeline-runs/{pipeline_run_id}": {"GET"},
            "/api/v1/pipeline-runs/{pipeline_run_id}/rerun": {"POST"},
            "/api/v1/pipeline-runs/{pipeline_run_id}/invalidate": {"POST"},
            "/api/v1/pipeline-runs/{pipeline_run_id}/cancel": {"POST"},
            "/api/v1/pipeline-runs/{pipeline_run_id}/retry": {"POST"},
            "/api/v1/pipeline-runs/{pipeline_run_id}/lineage": {"GET"},
            "/api/v1/stage-runs/{stage_run_id}": {"GET"},
            "/api/v1/presets": {"GET", "POST"},
            "/api/v1/presets/resolve": {"POST"},
            "/api/v1/presets/{preset_id}": {"GET", "PATCH", "DELETE"},
            "/api/v1/presets/{preset_id}/revisions/{revision}": {"GET"},
            "/api/v1/variation-components": {"GET", "POST"},
            "/api/v1/variation-components/bulk": {"POST"},
            "/api/v1/variation-components/validate-template": {"POST"},
            "/api/v1/variation-components/{component_id}": {"GET"},
            "/api/v1/variation-components/{component_id}/revisions": {"POST"},
            "/api/v1/variation-components/{component_id}/archive": {"POST"},
            "/api/v1/variation-components/{component_id}/restore": {"POST"},
            "/api/v1/variation-programs": {"GET", "POST"},
            # The shared FastAPI handler uses ``resource_id`` for both
            # Program and Schema paths so one function can satisfy the path
            # parameter binding rule; the concrete URL remains stable.
            "/api/v1/variation-programs/{resource_id}": {"GET"},
            "/api/v1/variation-programs/{resource_id}/revisions": {"POST"},
            "/api/v1/variation-programs/{resource_id}/archive": {"POST"},
            "/api/v1/variation-programs/{resource_id}/restore": {"POST"},
            "/api/v1/variation-prompt-schemas": {"GET", "POST"},
            "/api/v1/variation-prompt-schemas/{resource_id}": {"GET"},
            "/api/v1/variation-prompt-schemas/{resource_id}/revisions": {"POST"},
            "/api/v1/variation-prompt-schemas/{resource_id}/archive": {"POST"},
            "/api/v1/variation-prompt-schemas/{resource_id}/restore": {"POST"},
            "/api/v1/variation-program-previews": {"GET", "POST"},
            "/api/v1/variation-program-previews/{preview_id}": {"GET"},
            "/api/v1/variation-program-previews/{preview_id}/reroll": {"POST"},
            "/api/v1/variation-program-previews/{preview_id}/submit": {"POST"},
            "/api/v1/handoffs/preview": {"POST"},
            "/api/v1/handoffs/previews/{preview_id}/confirm": {"POST"},
            "/api/v1/handoffs/previews/{preview_id}/reject": {"POST"},
            "/api/v1/handoffs/receipts/{receipt_id}/return": {"POST"},
            "/api/v1/handoffs/receipts/{receipt_id}/rollback": {"POST"},
            "/api/v1/handoffs/receipts/{receipt_id}": {"GET"},
            "/api/v1/handoffs/imports/{import_id}": {"GET"},
            "/api/v1/retrieval/search": {"POST"},
            "/api/v1/retrieval/analytics": {"POST"},
            "/api/v1/retrieval/rebuild": {"POST"},
            "/api/v1/cases/export": {"POST"},
            "/api/v1/cases/import/preview": {"POST"},
            "/api/v1/cases/import/previews/{preview_id}/confirm": {"POST"},
            "/api/v1/cases/receipts/{receipt_id}/rollback": {"POST"},
            "/api/v1/cases/receipts/{receipt_id}": {"GET"},
            "/api/v1/cases/imports/{import_id}": {"GET"},
        }
        # FastAPI 0.141/Starlette 1.6 may retain ``include_router`` operations
        # as lazy ``_IncludedRouter`` containers.  Validate the concrete
        # effective route graph rather than only top-level ``route.path``.
        mounted = _collect_effective_route_methods(app.routes)
        for path in sorted(set(expected_methods) - set(mounted)):
            blockers.append(f"backend route is not mounted: {path}")
        for path, methods in expected_methods.items():
            actual = mounted.get(path, set())
            missing_methods = sorted(methods - actual)
            if missing_methods:
                blockers.append(f"backend route methods missing: {path} ({','.join(missing_methods)})")
    except (ImportError, ModuleNotFoundError, AttributeError) as exc:
        blockers.append(f"FastAPI backend cross-validation unavailable: {type(exc).__name__}")
    return blockers


def _cross_validate_transfer_domains(root: Path, schemas: Mapping[str, Any]) -> list[str]:
    """Keep Handoff/Retrieval/Case service DTOs aligned with canonical wire schemas."""

    blockers: list[str] = []
    try:
        import sys as _sys

        root_text = str(root)
        if root_text not in _sys.path:
            _sys.path.insert(0, root_text)
        from generation_studio import case_bundle, handoff, retrieval

        expected_models = {
            handoff.HandoffPreview: set(schemas["handoff-preview.schema.json"]["properties"]),
            handoff.HandoffReceipt: set(schemas["handoff-receipt.schema.json"]["properties"]),
            handoff.HandoffImportRecord: set(schemas["handoff-import.schema.json"]["properties"]),
            case_bundle.CaseBundle: set(schemas["case-bundle.schema.json"]["properties"]),
            case_bundle.CaseImportPreview: set(schemas["case-import-preview.schema.json"]["properties"]),
            case_bundle.CaseReceipt: set(schemas["case-receipt.schema.json"]["properties"]),
            case_bundle.ImportedCaseRecord: set(schemas["case-import-record.schema.json"]["properties"]),
        }
        for model, expected in expected_models.items():
            actual = set(getattr(model, "model_fields", {}))
            if actual != expected:
                blockers.append(
                    f"domain {model.__name__} fields diverge from canonical schema: "
                    f"missing={','.join(sorted(expected - actual)) or '-'};extra={','.join(sorted(actual - expected)) or '-'}"
                )

        dataclass_fields = {
            retrieval.SearchPage: {"items", "next_cursor", "query_digest", "total", "as_of"},
            retrieval.AnalyticsRollup: {
                "group_by", "key", "case_count", "success_count", "failure_count", "cancelled_count",
                "quarantined_count", "accepted_count", "accepted_denominator", "acceptance_rate",
                "average_score", "decision_counts",
            },
            retrieval.AnalyticsReport: {
                "definition_version", "accepted_denominator_definition", "query_digest", "as_of",
                "sample_size", "status_buckets", "rollups",
            },
        }
        for model, expected in dataclass_fields.items():
            actual = set(getattr(model, "__dataclass_fields__", {}))
            if actual != expected:
                blockers.append(
                    f"domain {model.__name__} fields diverge from canonical schema: "
                    f"missing={','.join(sorted(expected - actual)) or '-'};extra={','.join(sorted(actual - expected)) or '-'}"
                )

        # Both manual return and compensating rollback are writes.  This
        # source-level assertion complements runtime tests and prevents a
        # same-scope VIEWER authorization regression from being hidden by an
        # API adapter.
        import inspect
        for method_name in ("import_return", "rollback"):
            source = inspect.getsource(getattr(handoff.HandoffService, method_name))
            if "can_write" not in source and "_check_write_scope" not in source:
                blockers.append(f"domain HandoffService.{method_name} does not enforce write permission")
    except (ImportError, KeyError, AttributeError, TypeError) as exc:
        blockers.append(f"Handoff/Retrieval/Case domain cross-validation unavailable: {type(exc).__name__}")
    return blockers


def validate(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    blockers: list[str] = []
    openapi: Any = None
    contracts = root / "packages" / "contracts"
    openapi_path = contracts / "openapi.yaml"
    if yaml is None:
        return [], ["PyYAML is required to validate openapi.yaml"]
    if not openapi_path.is_file():
        errors.append(f"missing {openapi_path.as_posix()}")
    else:
        try:
            openapi = _yaml_safe_load_unique(openapi_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:  # pragma: no cover
            errors.append(f"openapi.yaml parse failed: {exc}")
            openapi = None
        if isinstance(openapi, dict):
            if openapi.get("openapi") != "3.1.0":
                errors.append("openapi.yaml must declare openapi: 3.1.0")
            if not isinstance(openapi.get("paths"), dict):
                errors.append("openapi.yaml has no paths object")
            security_schemes = openapi.get("components", {}).get("securitySchemes", {}) if isinstance(openapi.get("components"), dict) else {}
            if "BearerAuth" not in security_schemes:
                errors.append("openapi.yaml must define components.securitySchemes.BearerAuth")
            if openapi.get("security") != [{"BearerAuth": []}]:
                errors.append("openapi.yaml must protect operations with global BearerAuth")
            health_security = openapi.get("paths", {}).get("/api/v1/health", {}).get("get", {}).get("security")
            if health_security != []:
                errors.append("openapi.yaml health route must explicitly opt out of BearerAuth")
            schemas = openapi.get("components", {}).get("schemas", {}) if isinstance(openapi.get("components"), dict) else {}
            for schema_name, external in (
                ("StructuredCommand", "structured-command.schema.json"),
                ("OutputVersion", "output-version.schema.json"),
            ):
                reference = schemas.get(schema_name, {}).get("$ref") if isinstance(schemas.get(schema_name), dict) else None
                if reference != f"https://generation-studio.local/contracts/{external}":
                    errors.append(f"openapi components must reference canonical {external}")
            required_paths = {
                "/api/v1/health",
                "/api/v1/capabilities",
                "/api/v1/session",
                "/api/v1/auth/session",
                "/api/v1/auth/refresh",
                "/api/v1/auth/revoke",
                "/api/v1/auth/revoke-family",
                "/api/v1/workspaces",
                "/api/v1/projects",
                "/api/v1/jobs",
                "/api/v1/jobs/{run_id}",
                "/api/v1/jobs/{run_id}/cancel",
                "/api/v1/jobs/{run_id}/retry",
                "/api/v1/assets",
                "/api/v1/assets/upload",
                "/api/v1/assets/{asset_id}/content",
                "/api/v1/identity-packs",
                "/api/v1/identity-packs/{identity_pack_id}",
                "/api/v1/identity-packs/{identity_pack_id}/versions",
                "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish",
                "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles",
                "/api/v1/identity-strategy-profiles/{strategy_profile_id}",
                "/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify",
                "/api/v1/identity-strategy-profiles/{strategy_profile_id}/calibration-evidence",
                "/api/v1/patterns",
                "/api/v1/patterns/{pattern_id}",
                "/api/v1/patterns/{pattern_id}/versions",
                "/api/v1/patterns/{pattern_id}/versions/{pattern_version_id}/promote-good",
                "/api/v1/pattern-sets",
                "/api/v1/pattern-sets/{pattern_set_id}/promote",
                "/api/v1/render-profiles",
                "/api/v1/render-profiles/{render_profile_id}/image-execution-binding",
                "/api/v1/workflow-definitions",
                "/api/v1/workflow-definitions/{workflow_definition_id}",
                "/api/v1/workflow-definitions/{workflow_definition_id}/versions",
                "/api/v1/workflow-definitions/{workflow_definition_id}/validate",
                "/api/v1/workflow-definitions/{workflow_definition_id}/verify",
                "/api/v1/workflow-definitions/{workflow_definition_id}/versions/{workflow_version_id}/validate",
                "/api/v1/workflow-definitions/{workflow_definition_id}/versions/{workflow_version_id}/verify",
                "/api/v1/workflow-versions/{workflow_version_id}",
                "/api/v1/workflow-versions/{workflow_version_id}/validate",
                "/api/v1/workflow-versions/{workflow_version_id}/verify",
                "/api/v1/workflow-selectors/resolve",
                "/api/v1/compose/preview",
                "/api/v1/batches",
                "/api/v1/batches/{batch_id}",
                "/api/v1/batches/{batch_id}/cancel",
                "/api/v1/batches/{batch_id}/items/{batch_item_id}/retry",
                "/api/v1/gallery",
                "/api/v1/evaluations",
                "/api/v1/evaluations/history",
                "/api/v1/evaluations/{evaluation_id}",
                "/api/v1/jobs/{run_id}/reroll",
                "/api/v1/revisions",
                "/api/v1/revisions/{revision_id}",
                "/api/v1/manifests/{manifest_id}/diff",
                "/api/v1/manga/capabilities",
                "/api/v1/manga/compile",
                "/api/v1/assistant/capabilities",
                "/api/v1/assistant/artifacts/{artifact_id}",
                "/api/v1/assistant/artifacts/{artifact_id}/start-over",
                "/api/v1/assistant/sessions",
                "/api/v1/assistant/sessions/{session_id}",
                "/api/v1/assistant/proposals",
                "/api/v1/assistant/proposals/{proposal_id}",
                "/api/v1/assistant/proposals/{proposal_id}/apply",
                "/api/v1/assistant/proposals/{proposal_id}/discard",
                "/api/v1/prompt-generation-jobs",
                "/api/v1/prompt-generation-jobs/{prompt_generation_job_id}",
                "/api/v1/prompt-generation-jobs/{prompt_generation_job_id}/cancel",
                "/api/v1/workflow-proposals",
                "/api/v1/workflow-proposals/{workflow_proposal_id}",
                "/api/v1/workflow-proposals/{workflow_proposal_id}/confirm",
                "/api/v1/workflow-proposals/{workflow_proposal_id}/reject",
                "/api/v1/workflow-proposals/{workflow_proposal_id}/apply",
                "/api/v1/assistant/events",
                "/api/v1/events",
                "/api/v1/video/capabilities",
                "/api/v1/video/profiles",
                "/api/v1/video/plans/natural",
                "/api/v1/video/plans/manual",
                "/api/v1/video/plans/{video_plan_id}",
                "/api/v1/video/plans/{video_plan_id}/preview",
                "/api/v1/video/previews/{video_preview_id}/apply",
                "/api/v1/video/applications/{video_application_id}/run",
                "/api/v1/video/jobs",
                "/api/v1/video/jobs/{video_job_id}",
                "/api/v1/video/jobs/{video_job_id}/cancel",
                "/api/v1/video/jobs/{video_job_id}/retry",
                "/api/v1/video/history",
                "/api/v1/handoffs/preview",
                "/api/v1/handoffs/previews/{preview_id}/confirm",
                "/api/v1/handoffs/previews/{preview_id}/reject",
                "/api/v1/handoffs/receipts/{receipt_id}/return",
                "/api/v1/handoffs/receipts/{receipt_id}/rollback",
                "/api/v1/handoffs/receipts/{receipt_id}",
                "/api/v1/handoffs/imports/{import_id}",
                "/api/v1/retrieval/search",
                "/api/v1/retrieval/analytics",
                "/api/v1/retrieval/rebuild",
                "/api/v1/cases/export",
                "/api/v1/cases/import/preview",
                "/api/v1/cases/import/previews/{preview_id}/confirm",
                "/api/v1/cases/receipts/{receipt_id}/rollback",
                "/api/v1/cases/receipts/{receipt_id}",
                "/api/v1/cases/imports/{import_id}",
                "/api/v1/presets",
                "/api/v1/presets/resolve",
                "/api/v1/presets/{preset_id}",
                "/api/v1/presets/{preset_id}/revisions/{revision}",
                "/api/v1/variation-components",
                "/api/v1/variation-components/bulk",
                "/api/v1/variation-components/validate-template",
                "/api/v1/variation-components/{component_id}",
                "/api/v1/variation-components/{component_id}/revisions",
                "/api/v1/variation-components/{component_id}/archive",
                "/api/v1/variation-components/{component_id}/restore",
                "/api/v1/variation-programs",
                "/api/v1/variation-programs/{program_id}",
                "/api/v1/variation-programs/{program_id}/revisions",
                "/api/v1/variation-programs/{program_id}/archive",
                "/api/v1/variation-programs/{program_id}/restore",
                "/api/v1/variation-prompt-schemas",
                "/api/v1/variation-prompt-schemas/{schema_id}",
                "/api/v1/variation-prompt-schemas/{schema_id}/revisions",
                "/api/v1/variation-prompt-schemas/{schema_id}/archive",
                "/api/v1/variation-prompt-schemas/{schema_id}/restore",
                "/api/v1/variation-program-previews",
                "/api/v1/variation-program-previews/{preview_id}",
                "/api/v1/variation-program-previews/{preview_id}/reroll",
                "/api/v1/variation-program-previews/{preview_id}/submit",
            }
            missing = sorted(required_paths - set(openapi.get("paths", {})))
            errors.extend(f"openapi.yaml missing path {path}" for path in missing)
            noncanonical = sorted(
                path for path in openapi.get("paths", {}) if not path.startswith("/api/v1/")
            )
            errors.extend(f"openapi.yaml has non-canonical path {path}" for path in noncanonical)
            serialized = json.dumps(openapi, ensure_ascii=False)
            if '"canceled"' in serialized:
                errors.append("openapi.yaml must not publish legacy status 'canceled'")
            errors.extend(_check_no_forbidden_properties(openapi, "openapi.yaml"))
            errors.extend(_check_prefix_schema(openapi, "openapi.yaml"))
            errors.extend(_check_auth_openapi_contract(openapi))
            errors.extend(_check_core_openapi_contract(openapi))
            errors.extend(_check_identity_strategy_openapi_contract(openapi))
            errors.extend(_check_llm_openapi_contract(openapi))
            errors.extend(_check_h3_openapi_contract(openapi))
            errors.extend(_check_pipeline_openapi_contract(openapi))
            errors.extend(_check_transfer_openapi_contract(openapi))
            errors.extend(_check_video_openapi_contract(openapi))

    schema_dir = contracts / "json-schema"
    documents: dict[str, Any] = {}
    for filename in SCHEMA_FILES:
        path = schema_dir / filename
        label = f"json-schema/{filename}"
        if not path.is_file():
            errors.append(f"missing {path.as_posix()}")
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            errors.append(f"{label} parse failed: {exc}")
            continue
        documents[filename] = document
        if not isinstance(document, dict) or document.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            errors.append(f"{label} must declare Draft 2020-12")
        if Draft202012Validator is not None:
            try:
                Draft202012Validator.check_schema(document)
            except SchemaError as exc:  # pragma: no cover
                errors.append(f"{label} is not a valid JSON Schema: {exc}")
        else:
            blockers.append("jsonschema package is not installed; schema semantics were not checked")
        errors.extend(_check_no_forbidden_properties(document, label))
        errors.extend(_check_prefix_schema(document, label))
    documents_by_id = {
        document["$id"]: document
        for document in documents.values()
        if isinstance(document, Mapping) and isinstance(document.get("$id"), str)
    }
    for filename, document in documents.items():
        errors.extend(_check_resolvable_refs(document, f"json-schema/{filename}", documents, documents_by_id))
    if isinstance(openapi, Mapping):
        errors.extend(_check_resolvable_refs(openapi, "openapi.yaml", documents, documents_by_id))
    errors.extend(_check_semantic_schema_contracts(documents))
    errors.extend(_validate_contract_samples(documents))
    blockers.extend(_cross_validate_transfer_domains(root, documents))
    blockers.extend(_cross_validate_backend_and_domain(root))
    return errors, blockers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    errors, blockers = validate(args.root.resolve())
    if errors:
        for error in errors:
            print(f"ERROR {error}")
        print(f"CONTRACTS FAIL ({len(errors)} errors)")
        return 1
    if blockers:
        for blocker in blockers:
            print(f"BLOCKED {blocker}")
        print(f"CONTRACTS BLOCKED ({len(blockers)} blockers)")
        return 2
    print(f"CONTRACTS PASS ({len(SCHEMA_FILES)} JSON Schemas + OpenAPI 3.1 + backend/domain samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
