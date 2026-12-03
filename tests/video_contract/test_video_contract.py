from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator, RefResolver

from packages.contracts.validate import (
    validate_identity_strategy_semantics,
    validate_job_video_lineage_semantics,
    validate_video_output_semantics,
    validate_video_plan_semantics,
)


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = ROOT / "packages" / "contracts" / "json-schema"
CONTRACT_ROOT = ROOT / "packages" / "contracts"


def _documents() -> tuple[dict[str, Any], dict[str, Any]]:
    by_name: dict[str, Any] = {}
    by_id: dict[str, Any] = {}
    for path in SCHEMA_ROOT.glob("*.schema.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        by_name[path.name] = document
        if isinstance(document.get("$id"), str):
            by_id[document["$id"]] = document
    return by_name, by_id


def _validate(name: str, value: Any) -> list[str]:
    by_name, by_id = _documents()
    schema = by_name[name]
    store = {**by_name, **by_id}
    resolver = RefResolver.from_schema(schema, store=store)
    return [error.message for error in Draft202012Validator(schema, resolver=resolver).iter_errors(value)]


def _media() -> dict[str, Any]:
    return {
        "duration_ms": 4000,
        "fps": 24,
        "width": 1280,
        "height": 720,
        "codec": "h264",
        "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
        "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
    }


def _plan() -> dict[str, Any]:
    return {
        "video_plan_id": "vpl_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "purpose": "video_prompt",
        "mode": "manual",
        "natural_request": None,
        "prompt": "A cinematic tracking shot of a paper boat on a river.",
        "provider_id": "llp_aaaaaaaaaaaa",
        "model_id": "lmd_aaaaaaaaaaaa",
        "version_refs": None,
        "prompt_provenance": None,
        "workflow_selection": {
            "workflow_selector_id": "wsl_aaaaaaaaaaaa",
            "workflow_version_id": "wfv_aaaaaaaaaaaa",
            "render_profile_id": "rpf_aaaaaaaaaaaa",
            "generation_model_id": "gmd_aaaaaaaaaaaa",
            "adapter_id": None,
            "pipeline_preset_id": None,
            "stage_settings": [],
            "named_parameters": [],
            "verified": True,
        },
        "asset_bindings": [{
            "source_type": "asset",
            "source_id": "ast_aaaaaaaaaaaa",
            "source_checksum": "0" * 64,
            "media_type": "image",
            "role": "first_frame",
            "label": "<Picture 1>",
        }],
        "media_settings": _media(),
        "status": "draft",
        "plan_checksum": "0" * 64,
        "idempotency_key": "video-contract-plan-001",
        "created_at": "2026-08-08T00:00:00Z",
        "updated_at": "2026-08-08T00:00:00Z",
    }


def test_all_video_schemas_are_draft_2020_and_resolve_offline() -> None:
    by_name, by_id = _documents()
    expected = {
        "video-capability.schema.json", "video-capabilities.schema.json", "video-profile.schema.json",
        "video-profile-page.schema.json", "video-workflow-selection.schema.json", "video-stage-setting.schema.json",
        "video-asset-binding.schema.json", "video-media-settings.schema.json", "video-prompt-provenance.schema.json", "video-reuse-plan-request.schema.json", "video-plan.schema.json",
        "video-plan-requests.schema.json", "video-plan-job.schema.json", "video-preview.schema.json",
        "video-preview-request.schema.json", "video-apply-request.schema.json", "video-application.schema.json",
        "video-run-request.schema.json", "video-output.schema.json", "video-job.schema.json", "video-job-page.schema.json",
        "video-history.schema.json", "video-history-query.schema.json", "video-cancel-request.schema.json", "video-retry-request.schema.json",
    }
    assert expected <= set(by_name)
    store = {**by_name, **by_id}
    for name in sorted(expected):
        schema = by_name[name]
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        Draft202012Validator.check_schema(schema)
        RefResolver.from_schema(schema, store=store)


def test_video_plan_schema_and_semantic_validator_cover_typed_bindings() -> None:
    plan = _plan()
    assert _validate("video-plan.schema.json", plan) == []
    assert validate_video_plan_semantics(plan) == []

    invalid = json.loads(json.dumps(plan))
    invalid["asset_bindings"][0].update({"media_type": "audio", "role": "first_frame", "label": "<Audio 1>"})
    assert validate_video_plan_semantics(invalid)

    invalid = json.loads(json.dumps(plan))
    invalid["workflow_selection"]["stage_settings"] = [
        {"stage": "repair", "enabled": True, "strength": 0.5, "denoise": 0.2, "seed": None, "generation_model_id": None, "adapter_id": None, "named_parameters": []},
        {"stage": "repair", "enabled": True, "strength": 0.5, "denoise": 0.2, "seed": None, "generation_model_id": None, "adapter_id": None, "named_parameters": []},
    ]
    assert validate_video_plan_semantics(invalid)


def _natural_plan() -> dict[str, Any]:
    plan = _plan()
    plan.update({
        "mode": "natural",
        "natural_request": "Create a slow cinematic river shot.",
        "version_refs": {
            "system_instruction": {"system_instruction_version_id": "siv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64},
            "few_shot_set": {"few_shot_set_version_id": "fsv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64},
            "output_format": {"output_format_version_id": "ofv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64, "purpose": "video_prompt"},
        },
        "prompt_provenance": {
            "source": "generated",
            "prompt_generation_job_id": "pgj_aaaaaaaaaaaa",
            "prompt_draft_id": "pdr_aaaaaaaaaaaa",
            "prompt_revision_id": "prv_aaaaaaaaaaaa",
            "parent_prompt_revision_id": None,
            "input_checksum": "0" * 64,
            "output_checksum": "1" * 64,
            "provider_id": "llp_aaaaaaaaaaaa",
            "model_id": "lmd_aaaaaaaaaaaa",
            "raw_output_ref": {"source_type": "prompt_revision", "source_id": "prv_aaaaaaaaaaaa", "checksum": "1" * 64},
            "context_asset_ids": ["ast_aaaaaaaaaaaa"],
            "context_output_version_ids": [],
            "context_refs": [{"source_type": "asset", "source_id": "ast_aaaaaaaaaaaa", "role": "reference"}],
        },
    })
    return plan


def test_video_prompt_provenance_is_immutable_and_correlated_to_natural_plan() -> None:
    plan = _natural_plan()
    assert _validate("video-prompt-provenance.schema.json", plan["prompt_provenance"]) == []
    assert _validate("video-plan.schema.json", plan) == []
    assert validate_video_plan_semantics(plan) == []

    invalid = json.loads(json.dumps(plan))
    invalid["prompt_provenance"] = None
    assert _validate("video-plan.schema.json", invalid)
    assert validate_video_plan_semantics(invalid)

    invalid = json.loads(json.dumps(plan))
    invalid["prompt_provenance"]["provider_id"] = "llp_bbbbbbbbbbbb"
    assert validate_video_plan_semantics(invalid)

    invalid = json.loads(json.dumps(plan))
    invalid["prompt_provenance"]["context_asset_ids"] = []
    assert validate_video_plan_semantics(invalid)

    invalid = json.loads(json.dumps(plan))
    invalid["prompt_provenance"]["raw_output_ref"]["source_id"] = "prv_bbbbbbbbbbbb"
    assert validate_video_plan_semantics(invalid)

    reused = json.loads(json.dumps(plan))
    reused["prompt_provenance"]["source"] = "reused"
    reused["prompt_provenance"]["parent_prompt_revision_id"] = "prv_bbbbbbbbbbbb"
    reused["prompt_provenance"]["raw_output_ref"]["source_id"] = "prv_bbbbbbbbbbbb"
    assert validate_video_plan_semantics(reused) == []

    manual = _plan()
    manual["prompt_provenance"] = plan["prompt_provenance"]
    assert _validate("video-plan.schema.json", manual)
    assert validate_video_plan_semantics(manual)


def test_video_reuse_request_pins_source_plan_and_revision_checksums() -> None:
    request = {
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "purpose": "video_prompt",
        "source_prompt_revision_id": "prv_aaaaaaaaaaaa",
        "expected_source_plan_checksum": "0" * 64,
        "expected_source_revision_checksum": "1" * 64,
        "natural_request": "Reuse the previous camera motion with a warmer grade.",
        "prompt": None,
        "provider_id": "llp_aaaaaaaaaaaa",
        "model_id": "lmd_aaaaaaaaaaaa",
        "version_refs": {
            "system_instruction": {"system_instruction_version_id": "siv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64},
            "few_shot_set": {"few_shot_set_version_id": "fsv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64},
            "output_format": {"output_format_version_id": "ofv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64, "purpose": "video_prompt"},
        },
        "workflow_selection": _plan()["workflow_selection"],
        "asset_bindings": [],
        "media_settings": _media(),
        "idempotency_key": "video-reuse-contract-001",
    }
    assert _validate("video-reuse-plan-request.schema.json", request) == []
    for field, value in (("source_prompt_revision_id", "rev_bad"), ("expected_source_plan_checksum", "not-a-checksum"), ("expected_source_revision_checksum", "f" * 63)):
        invalid = json.loads(json.dumps(request))
        invalid[field] = value
        assert _validate("video-reuse-plan-request.schema.json", invalid)


def test_video_output_lineage_and_scope_route_are_typed() -> None:
    output = {
        "video_output_id": "vout_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "asset_id": "ast_aaaaaaaaaaaa",
        "output_version_id": "outv_aaaaaaaaaaaa",
        "run_id": "run_aaaaaaaaaaaa",
        "manifest_id": "man_aaaaaaaaaaaa",
        "version": 1,
        "checksum": "0" * 64,
        "mime_type": "video/mp4",
        "content_url": "/api/v1/assets/ast_aaaaaaaaaaaa/content",
        "duration_ms": 4000,
        "fps": 24,
        "codec": "h264",
        "audio": {"enabled": False, "codec": "none", "sample_rate_hz": None, "channels": None},
        "poster": {"enabled": True, "mode": "first_frame", "timestamp_ms": None, "asset_id": None, "source_checksum": None},
        "lineage": {"video_plan_id": "vpl_aaaaaaaaaaaa", "video_application_id": "vapp_aaaaaaaaaaaa", "source_asset_ids": [], "source_output_version_ids": [], "parent_output_version_id": None},
        "immutable": True,
        "created_at": "2026-08-08T00:00:00Z",
    }
    assert _validate("video-output.schema.json", output) == []
    assert validate_video_output_semantics(output) == []
    wrong_route = dict(output, content_url="/api/v1/assets/ast_bbbbbbbbbbbb/content")
    assert validate_video_output_semantics(wrong_route)


def test_video_job_retry_lineage_is_optional_nullable_and_typed() -> None:
    job = {
        "video_job_id": "vjob_aaaaaaaaaaaa",
        "run_id": "run_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "purpose": "video_prompt",
        "video_plan_id": "vpl_aaaaaaaaaaaa",
        "video_application_id": "vapp_aaaaaaaaaaaa",
        "retry_of_video_job_id": None,
        "status": "queued",
        "progress": 0,
        "attempt": 1,
        "cancel_requested": False,
        "error": None,
        "outputs": [],
        "created_at": "2026-08-08T00:00:00Z",
        "updated_at": "2026-08-08T00:00:00Z",
    }
    assert _validate("video-job.schema.json", job) == []
    retried = dict(job, retry_of_video_job_id="vjob_bbbbbbbbbbbb")
    assert _validate("video-job.schema.json", retried) == []
    invalid = dict(job, retry_of_video_job_id="run_bbbbbbbbbbbb")
    assert _validate("video-job.schema.json", invalid)


def _identity_strategy_profile() -> dict[str, Any]:
    return {
        "strategy_profile_id": "isp_aaaaaaaaaaaa",
        "identity_version_id": "idv_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "version": 1,
        "adapter_id": "adapter.fake.identity.v1",
        "model_id": "gmd_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "compatibility_status": "verified",
        "compatibility": {"status": "measured"},
        "reference_strength": 0.8,
        "slot_assignments": [{
            "assignment_id": "isa_aaaaaaaaaaaa",
            "slot": "subject-main",
            "reference_ids": ["ref_aaaaaaaaaaaa"],
            "weight": 0.9,
            "required": True,
        }],
        "calibration_status": "verified",
        "calibration_results": {"score": 0.91},
        "prompt": "",
        "negative_prompt": "",
        "lora_asset_id": None,
        "checksum": "0" * 64,
        "immutable": True,
        "created_at": "2026-08-08T00:00:00Z",
        "calibrated_at": "2026-08-08T00:00:01Z",
    }


def test_identity_strategy_profile_schema_and_publish_gates_are_typed() -> None:
    profile = _identity_strategy_profile()
    assert _validate("identity-strategy-profile.schema.json", profile) == []
    assert validate_identity_strategy_semantics(profile) == []

    llm_model = dict(profile, model_id="lmd_aaaaaaaaaaaa")
    assert _validate("identity-strategy-profile.schema.json", llm_model)

    invalid = json.loads(json.dumps(profile))
    invalid["immutable"] = False
    assert validate_identity_strategy_semantics(invalid)

    invalid = json.loads(json.dumps(profile))
    invalid["calibration_status"] = "verified"
    invalid["calibrated_at"] = None
    assert validate_identity_strategy_semantics(invalid)

    create = {
        "adapter_id": "adapter.fake.identity.v1",
        "model_id": "gmd_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "slot_assignments": [{
            # isa_ is server-assigned on create and must not be required in a request.
            "slot": "subject-main",
            "reference_ids": ["ref_aaaaaaaaaaaa"],
        }],
        "idempotency_key": "identity-strategy-create-001",
    }
    assert _validate("identity-strategy-profile-create.schema.json", create) == []
    with_assignment_id = json.loads(json.dumps(create))
    with_assignment_id["slot_assignments"][0]["assignment_id"] = "isa_client_supplied"
    assert _validate("identity-strategy-profile-create.schema.json", with_assignment_id)


def test_openapi_publishes_identity_strategy_routes_and_typed_mutations() -> None:
    openapi = yaml.safe_load((CONTRACT_ROOT / "openapi.yaml").read_text(encoding="utf-8"))
    paths = openapi["paths"]
    expected = {
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles", "get"),
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles", "post"),
        ("/api/v1/identity-strategy-profiles/{strategy_profile_id}", "get"),
        ("/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify", "post"),
        ("/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish", "post"),
    }
    assert all(method in paths[path] for path, method in expected)
    schemas = openapi["components"]["schemas"]
    assert schemas["GenerationModelId"]["pattern"] == r"^gmd_[A-Za-z0-9_-]{8,160}$"
    for name, filename in {
        "IdentityStrategyProfile": "identity-strategy-profile.schema.json",
        "IdentityStrategyProfilePage": "identity-strategy-profile-page.schema.json",
        "IdentityStrategyProfileCreateRequest": "identity-strategy-profile-create.schema.json",
        "IdentityStrategyProfileVerifyRequest": "identity-strategy-profile-verify.schema.json",
        "IdentityStrategyPublishRequest": "identity-strategy-publish.schema.json",
    }.items():
        assert schemas[name]["$ref"].endswith("/" + filename)
    publish = paths["/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish"]["post"]
    assert publish["requestBody"]["required"] is True
    assert publish["requestBody"]["content"]["application/json"]["schema"]["$ref"] == "#/components/schemas/IdentityStrategyPublishRequest"
    assert "raw_graph" not in json.dumps(openapi)
    assert "filesystem_path" not in json.dumps(openapi)


def test_generic_job_video_lineage_is_all_or_none_and_h3_exclusive() -> None:
    job = {
        "job_id": "run_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "status": "succeeded",
        "progress": 1,
        "created_at": "2026-08-08T00:00:00Z",
        "updated_at": "2026-08-08T00:00:00Z",
        "attempt": 1,
        "cancel_requested": False,
        "output_asset_ids": ["ast_aaaaaaaaaaaa"],
        "output_asset_urls": ["/api/v1/assets/ast_aaaaaaaaaaaa/content"],
        "output_version_ids": ["outv_aaaaaaaaaaaa"],
        "pattern_version_id": None,
        "identity_version_id": None,
        "source": {"source_type": "direct", "source_id": "run_aaaaaaaaaaaa", "manifest_id": "man_aaaaaaaaaaaa", "parent_run_id": None},
        "purpose": "video_prompt",
        "output_kind": "video",
        "video_plan_id": "vpl_aaaaaaaaaaaa",
        "video_application_id": "vapp_aaaaaaaaaaaa",
        "video_job_id": "vjob_aaaaaaaaaaaa",
        "h3_application_id": None,
        "h3_revision_id": None,
        "h3_plan_id": None,
    }
    assert _validate("job.schema.json", job) == []
    assert validate_job_video_lineage_semantics(job) == []

    partial = dict(job, video_application_id=None)
    assert validate_job_video_lineage_semantics(partial)
    mixed = dict(job, h3_application_id="h3_aaaaaaaaaaaa")
    assert validate_job_video_lineage_semantics(mixed)


def test_openapi_publishes_all_video_routes_and_canonical_external_components() -> None:
    openapi = yaml.safe_load((CONTRACT_ROOT / "openapi.yaml").read_text(encoding="utf-8"))
    paths = openapi["paths"]
    expected = {
        ("/api/v1/video/capabilities", "get"), ("/api/v1/video/profiles", "get"),
        ("/api/v1/video/plans/natural", "post"), ("/api/v1/video/plans/manual", "post"),
        ("/api/v1/video/plans/{video_plan_id}", "get"), ("/api/v1/video/plans/{video_plan_id}/reuse", "post"),
        ("/api/v1/video/plans/{video_plan_id}/preview", "post"),
        ("/api/v1/video/previews/{video_preview_id}/apply", "post"), ("/api/v1/video/applications/{video_application_id}/run", "post"),
        ("/api/v1/video/jobs", "get"), ("/api/v1/video/jobs/{video_job_id}", "get"),
        ("/api/v1/video/jobs/{video_job_id}/cancel", "post"), ("/api/v1/video/jobs/{video_job_id}/retry", "post"),
        ("/api/v1/video/history", "get"),
    }
    assert all(method in paths[path] for path, method in expected)
    schemas = openapi["components"]["schemas"]
    assert schemas["VideoReusePlanRequest"]["$ref"].endswith("/video-reuse-plan-request.schema.json")
    assert schemas["VideoPromptProvenance"]["$ref"].endswith("/video-prompt-provenance.schema.json")
    assert schemas["VideoPlan"]["$ref"].endswith("/video-plan.schema.json")
    assert schemas["VideoOutput"]["$ref"].endswith("/video-output.schema.json")
    history_parameters = paths["/api/v1/video/history"]["get"]["parameters"]
    assert {item.get("$ref") for item in history_parameters} >= {
        "#/components/parameters/CursorQuery",
        "#/components/parameters/LimitQuery",
        "#/components/parameters/VideoHistoryStatusQuery",
    }
    assert "raw_graph" not in json.dumps(openapi)
    assert "filesystem_path" not in json.dumps(openapi)
