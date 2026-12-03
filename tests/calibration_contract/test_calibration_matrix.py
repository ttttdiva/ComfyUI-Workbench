"""Typed Calibration / Compatibility Matrix contract tests."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from generation_studio.domain import (
    CalibrationEvidence,
    CalibrationEvidenceStatus,
    IdentityStrategyProfile,
)
from generation_studio.models import CalibrationEvidenceRecord

ROOT = Path(__file__).resolve().parents[2]


def _base(*, status: str = "measured", success: bool | None = True) -> dict[str, object]:
    payload: dict[str, object] = {
        "calibration_id": "cal_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "strategy_profile_id": "isp_aaaaaaaaaaaa",
        "identity_version_id": "idv_aaaaaaaaaaaa",
        "identity_version_checksum": "a" * 64,
        "pattern_version_id": "ptv_aaaaaaaaaaaa",
        "pattern_version_checksum": "b" * 64,
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "render_profile_binding_checksum": "c" * 64,
        "image_model_selection_id": "ims_aaaaaaaaaaaa",
        "image_model_descriptor_id": "imd_aaaaaaaaaaaa",
        "workflow_definition_id": "wfd_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "workflow_key": "core.image",
        "workflow_definition_hash": "d" * 64,
        "compiled_graph_hash": "e" * 64,
        "model_checksum": "f" * 64,
        "reference_mode": "primary",
        "status": status,
        "success": success,
        "score": 0.91 if success is not None else None,
        "dimensions": {"identity": 0.92, "composition": 0.9} if success is not None else {},
        "seed": 7 if success is not None else None,
        "output_checksum": "1" * 64 if success else None,
        "run_id": "run_aaaaaaaaaaaa" if success is not None else None,
        "manifest_id": "man_aaaaaaaaaaaa" if success else None,
        "output_version_id": "outv_aaaaaaaaaaaa" if success else None,
        "output_asset_id": "ast_aaaaaaaaaaaa" if success else None,
        "principal_id": "prn_aaaaaaaaaaaa",
        "idempotency_key": "calibration-contract-001",
    }
    if status == "unmeasured":
        payload.update(
            success=None,
            score=None,
            dimensions={},
            seed=None,
            output_checksum=None,
            run_id=None,
            manifest_id=None,
            output_version_id=None,
            output_asset_id=None,
            model_checksum=None,
            identity_version_checksum=None,
            pattern_version_checksum=None,
            render_profile_binding_checksum=None,
        )
    elif status == "estimated":
        payload.update(
            run_id=None,
            manifest_id=None,
            output_version_id=None,
            output_asset_id=None,
            output_checksum=None,
            idempotency_key="calibration-contract-estimated",
        )
    return payload


def test_measured_entry_is_typed_and_server_checksummed() -> None:
    evidence = CalibrationEvidence(**_base())
    assert evidence.status is CalibrationEvidenceStatus.MEASURED
    assert evidence.measurement_status is CalibrationEvidenceStatus.MEASURED
    assert evidence.workflow_hash == evidence.workflow_definition_hash
    assert len(evidence.request_digest) == 64
    assert len(evidence.evidence_checksum) == 64
    assert evidence.publishable is True


def test_strategy_revision_checksum_is_provenance_not_replay_input() -> None:
    first = CalibrationEvidence(**_base(), strategy_profile_checksum="0" * 64)
    replay_after_profile_embed = CalibrationEvidence(**_base(), strategy_profile_checksum="1" * 64)
    assert first.request_digest == replay_after_profile_embed.request_digest
    assert first.evidence_checksum != replay_after_profile_embed.evidence_checksum


def test_unmeasured_entry_is_explicit_but_cannot_publish() -> None:
    evidence = CalibrationEvidence(**_base(status="unmeasured", success=None))
    assert evidence.status is CalibrationEvidenceStatus.UNMEASURED
    profile = IdentityStrategyProfile(
        strategy_profile_id=evidence.strategy_profile_id,
        identity_version_id=evidence.identity_version_id,
        workspace_id=evidence.workspace_id,
        project_id=evidence.project_id,
        workflow_version_id=evidence.workflow_version_id,
        adapter_id="adapter.identity",
        model_id="gmd_aaaaaaaaaaaa",
        compatibility_status="verified",
        calibration_status="verified",
        calibrated_at=datetime.now(UTC),
        calibration_evidence=(evidence,),
    )
    assert profile.publishable is False


def test_estimated_entry_is_not_a_runtime_receipt_or_publish_certificate() -> None:
    evidence = CalibrationEvidence(**_base(status="estimated", success=True))
    assert evidence.status is CalibrationEvidenceStatus.ESTIMATED
    assert evidence.run_id is None and evidence.output_version_id is None
    profile = IdentityStrategyProfile(
        strategy_profile_id=evidence.strategy_profile_id,
        identity_version_id=evidence.identity_version_id,
        workspace_id=evidence.workspace_id,
        project_id=evidence.project_id,
        workflow_version_id=evidence.workflow_version_id,
        adapter_id="adapter.identity",
        model_id="gmd_aaaaaaaaaaaa",
        compatibility_status="verified",
        calibration_status="verified",
        calibrated_at=datetime.now(UTC),
        calibration_evidence=(evidence,),
    )
    assert profile.publishable is False


def test_measured_entry_requires_runtime_and_source_pins() -> None:
    missing = _base()
    missing["run_id"] = None
    with pytest.raises(ValueError, match="run_id"):
        CalibrationEvidence(**missing)
    missing = _base()
    missing["model_checksum"] = None
    with pytest.raises(ValueError, match="model checksum"):
        CalibrationEvidence(**missing)
    invalid_dimensions = _base()
    invalid_dimensions["dimensions"] = {"identity": float("nan")}
    with pytest.raises(ValueError, match="between 0 and 1"):
        CalibrationEvidence(**invalid_dimensions)


def test_profile_rejects_evidence_outside_scope_or_strategy() -> None:
    evidence = CalibrationEvidence(**_base())
    with pytest.raises(ValueError, match="outside identity strategy scope"):
        IdentityStrategyProfile(
            strategy_profile_id=evidence.strategy_profile_id,
            identity_version_id=evidence.identity_version_id,
            workspace_id=evidence.workspace_id,
            project_id="prj_bbbbbbbbbbbb",
            workflow_version_id=evidence.workflow_version_id,
            adapter_id="adapter.identity",
            model_id="gmd_aaaaaaaaaaaa",
            calibration_evidence=(evidence,),
        )


def test_calibration_record_has_scope_fks_checks_and_idempotency() -> None:
    columns = {column.name for column in CalibrationEvidenceRecord.__table__.columns}
    assert {
        "strategy_profile_id",
        "identity_version_checksum",
        "pattern_version_checksum",
        "render_profile_binding_checksum",
        "image_model_selection_id",
        "image_model_descriptor_id",
        "workflow_key",
        "workflow_definition_hash",
        "compiled_graph_hash",
        "model_checksum",
        "reference_mode",
        "status",
        "success",
        "score",
        "dimensions_json",
        "seed",
        "output_checksum",
        "run_id",
        "manifest_id",
        "output_version_id",
        "output_asset_id",
        "evidence_checksum",
        "idempotency_key",
        "request_digest",
    } <= columns
    constraints = {item.name for item in CalibrationEvidenceRecord.__table__.constraints if item.name}
    assert {"uq_calibration_evidence_idempotency", "ck_calibration_evidence_status", "ck_calibration_evidence_measured_receipt"} <= constraints


def test_calibration_migration_is_postgres_gated_and_offline_renderable() -> None:
    source = (ROOT / "db/migrations/versions/0038_calibration_matrix.py").read_text(encoding="utf-8")
    assert 'revision: str = "0038_calibration_matrix"' in source
    assert 'down_revision: str | None = "0037_core_image_execution_binding"' in source
    assert "CREATE TABLE IF NOT EXISTS calibration_evidence" in source
    assert "REFERENCES projects (workspace_id, id)" in source
    env = {**os.environ, "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"}
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", "upgrade", "0037_core_image_execution_binding:0038_calibration_matrix", "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    sql = result.stdout.lower()
    assert "create table if not exists calibration_evidence" in sql
    assert "measured" in sql and "estimated" in sql and "unmeasured" in sql
    assert "uq_calibration_evidence_idempotency" in sql
