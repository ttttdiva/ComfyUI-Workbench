from __future__ import annotations

from copy import deepcopy

from packages.contracts.validate import validate_job_h3_lineage_semantics, validate_output_source_semantics
from tests.h3_contract.test_h3_semantic_contract import _schema_errors


def _job() -> dict:
    return {
        "job_id": "run_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "status": "succeeded", "progress": 1, "created_at": "2026-08-08T00:00:00Z",
        "updated_at": "2026-08-08T00:00:00Z", "attempt": 1, "cancel_requested": False,
        "output_asset_ids": ["ast_aaaaaaaaaaaa"],
        "output_asset_urls": ["/api/v1/assets/ast_aaaaaaaaaaaa/content"],
        "output_version_ids": ["outv_aaaaaaaaaaaa"],
        "pattern_version_id": None, "identity_version_id": None,
        "purpose": "h3_reference", "output_kind": "video",
        "h3_application_id": "h3a_aaaaaaaaaaaa", "h3_revision_id": "h3r_aaaaaaaaaaaa",
        "h3_plan_id": "h3p_aaaaaaaaaaaa",
        "source": {"source_type": "h3_application", "source_id": "h3a_aaaaaaaaaaaa",
                   "manifest_id": "man_aaaaaaaaaaaa", "parent_run_id": None},
    }


def test_generic_job_exposes_complete_h3_reload_lineage() -> None:
    job = _job()
    assert _schema_errors("job.schema.json", job) == []
    assert validate_output_source_semantics(job["source"]) == []
    assert validate_job_h3_lineage_semantics(job) == []


def test_h3_job_lineage_rejects_partial_wrong_prefix_and_cross_resource_source() -> None:
    partial = deepcopy(_job())
    partial.pop("h3_revision_id")
    assert _schema_errors("job.schema.json", partial)
    assert validate_job_h3_lineage_semantics(partial)

    wrong_prefix = deepcopy(_job())
    wrong_prefix["source"] = {**wrong_prefix["source"], "source_id": "run_aaaaaaaaaaaa"}
    assert _schema_errors("job.schema.json", wrong_prefix)
    assert validate_output_source_semantics(wrong_prefix["source"])

    other_application = deepcopy(_job())
    other_application["source"]["source_id"] = "h3a_bbbbbbbbbbbb"
    assert _schema_errors("job.schema.json", other_application) == []
    assert validate_job_h3_lineage_semantics(other_application)
