from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from packages.contracts.validate import validate_h3_binding_lineage_semantics, validate_h3_workflow_controls_semantics
from generation_studio.h3 import H3WorkflowControls
from tests.h3_contract.test_h3_semantic_contract import _schema_errors


def _controls() -> dict:
    return {
        "variation": 0.25,
        "strength": 1.0,
        "denoise": 0.4,
        "seed": 101,
        "reference_strength": 0.8,
        "pipeline_preset_id": "ppl_aaaaaaaaaaaa",
        "generation_model_id": "gmd_aaaaaaaaaaaa",
        "adapter_id": "wad_aaaaaaaaaaaa",
        "duration_seconds": 10.0,
        "adapter_strength": 0.65,
        "stage_settings": [{
            "stage": "repair",
            "enabled": True,
            "strength": 0.7,
            "denoise": 0.25,
            "generation_model_id": "gmd_aaaaaaaaaaaa",
            "adapter_id": "wad_aaaaaaaaaaaa",
        }],
    }


def _registry() -> dict:
    return {
        "supported_controls": [
            "variation", "strength", "denoise", "seed", "reference_strength",
            "pipeline_preset", "stage_settings", "model", "adapter",
        ],
        "pipeline_preset_ids": ["ppl_aaaaaaaaaaaa"],
        "model_ids": ["gmd_aaaaaaaaaaaa"],
        "adapter_ids": ["wad_aaaaaaaaaaaa"],
        "stage_controls": [{
            "stage": "repair",
            "supported_controls": ["enabled", "strength", "denoise", "model", "adapter"],
            "model_ids": ["gmd_aaaaaaaaaaaa"],
            "adapter_ids": ["wad_aaaaaaaaaaaa"],
        }],
    }


def test_typed_workflow_controls_shape_and_selector_allowlist() -> None:
    controls = _controls()
    assert _schema_errors("h3-workflow-controls.schema.json", controls) == []
    assert validate_h3_workflow_controls_semantics(controls, _registry()) == []


def test_workflow_controls_reject_adapter_strength_without_adapter_id() -> None:
    orphan_strength = deepcopy(_controls())
    orphan_strength["adapter_id"] = None
    message = "adapter_strength requires adapter_id"
    assert _schema_errors("h3-workflow-controls.schema.json", orphan_strength)
    assert any(message in item for item in validate_h3_workflow_controls_semantics(orphan_strength))
    assert any(message in item for item in validate_h3_workflow_controls_semantics(orphan_strength, _registry()))


def test_workflow_controls_accept_adapter_id_and_strength_combinations() -> None:
    controls = _controls()
    assert _schema_errors("h3-workflow-controls.schema.json", controls) == []
    assert validate_h3_workflow_controls_semantics(controls, _registry()) == []

    adapter_only = deepcopy(controls)
    adapter_only["adapter_strength"] = None
    assert _schema_errors("h3-workflow-controls.schema.json", adapter_only) == []
    assert validate_h3_workflow_controls_semantics(adapter_only, _registry()) == []

    both_null = deepcopy(controls)
    both_null["adapter_id"] = None
    both_null["adapter_strength"] = None
    assert _schema_errors("h3-workflow-controls.schema.json", both_null) == []
    assert validate_h3_workflow_controls_semantics(both_null, _registry()) == []


def test_h3_workflow_controls_pydantic_rejects_orphan_adapter_strength() -> None:
    orphan = deepcopy(_controls())
    orphan["adapter_id"] = None
    with pytest.raises(ValidationError, match="workflow_controls.adapter_strength requires adapter_id"):
        H3WorkflowControls.model_validate(orphan)


def test_h3_workflow_controls_pydantic_accepts_adapter_strength_combinations() -> None:
    controls = _controls()
    validated = H3WorkflowControls.model_validate(controls)
    assert validated.adapter_id == controls["adapter_id"]
    assert validated.adapter_strength == controls["adapter_strength"]

    adapter_only = deepcopy(controls)
    adapter_only["adapter_strength"] = None
    validated_only = H3WorkflowControls.model_validate(adapter_only)
    assert validated_only.adapter_id == adapter_only["adapter_id"]
    assert validated_only.adapter_strength is None

    both_null = deepcopy(controls)
    both_null["adapter_id"] = None
    both_null["adapter_strength"] = None
    validated_null = H3WorkflowControls.model_validate(both_null)
    assert validated_null.adapter_id is None
    assert validated_null.adapter_strength is None


def test_workflow_controls_reject_ranges_paths_unknown_registry_ids_and_duplicates() -> None:
    for field, value in (
        ("variation", 1.01), ("strength", 2.01), ("denoise", -0.01),
        ("seed", -1), ("reference_strength", 2.01),
        ("pipeline_preset_id", "C:/private/preset.json"),
        ("generation_model_id", "gmd_short"), ("adapter_id", "secret-provider-key"),
    ):
        candidate = deepcopy(_controls())
        candidate[field] = value
        assert _schema_errors("h3-workflow-controls.schema.json", candidate), field

    unknown = deepcopy(_controls())
    unknown["generation_model_id"] = "gmd_notallowlisted"
    assert validate_h3_workflow_controls_semantics(unknown, _registry())

    duplicate = deepcopy(_controls())
    duplicate["stage_settings"].append(deepcopy(duplicate["stage_settings"][0]))
    assert validate_h3_workflow_controls_semantics(duplicate, _registry())

    unsupported = deepcopy(_registry())
    unsupported["supported_controls"].remove("reference_strength")
    assert validate_h3_workflow_controls_semantics(_controls(), unsupported)


def test_job_plan_application_contracts_snapshot_controls() -> None:
    controls = _controls()
    now = "2026-08-08T00:00:00Z"
    zero = "0" * 64
    job = {
        "h3_job_id": "h3j_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "kind": "h3_base", "provider_id": "llp_aaaaaaaaaaaa", "model_id": "lmd_aaaaaaaaaaaa",
        "workflow_controls": controls, "status": "succeeded", "h3_plan_id": "h3p_aaaaaaaaaaaa",
        "error_code": None, "created_at": now, "updated_at": now,
    }
    assert _schema_errors("h3-plan-job.schema.json", job) == []

    application = {
        "h3_application_id": "h3a_aaaaaaaaaaaa", "h3_revision_id": "h3r_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "workflow_selector_id": "wsl_aaaaaaaaaaaa", "workflow_proposal_id": "wfp_aaaaaaaaaaaa",
        "status": "awaiting_confirmation", "run_id": None, "created_at": now, "confirmed_at": None,
        "proposal_checksum": zero, "semantic_diff": {"keep": ["guide_revision"], "change": ["prompt"]},
        "named_inputs": {"prompt": "safe exact output", "variation": 0.25, "seed": 101},
        "reference_bindings": {}, "workflow_controls": controls,
        "asset_bindings": [],
    }
    assert _schema_errors("h3-application.schema.json", application) == []

    missing = deepcopy(application)
    missing.pop("workflow_controls")
    assert _schema_errors("h3-application.schema.json", missing)


def test_asset_binding_checksum_snapshot_is_identical_across_lineage() -> None:
    binding = {
        "source_type": "asset", "source_id": "ast_aaaaaaaaaaaa", "source_checksum": "0" * 64,
        "media_type": "picture", "label": "<Picture 1>", "role": "reference",
    }
    assert _schema_errors("h3-asset-binding.schema.json", binding) == []
    plan = {"asset_bindings": [binding]}
    revision = {"asset_bindings": [deepcopy(binding)]}
    application = {"asset_bindings": [deepcopy(binding)]}
    assert validate_h3_binding_lineage_semantics(plan, revision, application) == []
    application["asset_bindings"][0]["source_checksum"] = "f" * 64
    assert validate_h3_binding_lineage_semantics(plan, revision, application)
