from __future__ import annotations

import json
import base64
from datetime import datetime, timedelta, timezone

import pytest

from generation_studio.retrieval import (
    ANALYTICS_DEFINITION_VERSION,
    ACCEPTED_DENOMINATOR_DEFINITION,
    CursorError,
    RebuildAuthorizationError,
    RetrievalError,
    RetrievalProjection,
    RetrievalScope,
    SnapshotError,
)


T0 = datetime(2026, 8, 8, 0, 0, tzinfo=timezone.utc)
SCOPE = {"workspace_id": "wsp_demo", "project_id": "prj_demo"}
OTHER = {"workspace_id": "wsp_other", "project_id": "prj_other"}


def _records():
    outputs = [
        {
            **SCOPE,
            "output_version_id": "outv_a",
            "output_id": "out_a",
            "asset_id": "ast_a",
            "run_id": "run_a",
            "manifest_id": "man_a",
            "created_at": T0,
            "status": "succeeded",
        },
        {
            **SCOPE,
            "output_version_id": "outv_b",
            "output_id": "out_b",
            "asset_id": "ast_b",
            "run_id": "run_b",
            "manifest_id": "man_b",
            "created_at": T0 + timedelta(seconds=1),
            "status": "failed",
        },
        {
            **SCOPE,
            "output_version_id": "outv_c",
            "output_id": "out_c",
            "asset_id": "ast_c",
            "run_id": "run_c",
            "manifest_id": "man_c",
            "created_at": T0 + timedelta(seconds=2),
            "status": "cancelled",
        },
        {
            **SCOPE,
            "output_version_id": "outv_q",
            "output_id": "out_q",
            "asset_id": "ast_q",
            "run_id": "run_q",
            "manifest_id": "man_q",
            "created_at": T0 + timedelta(seconds=3),
            "status": "quarantined",
        },
        {
            **SCOPE,
            "output_version_id": "outv_stale",
            "output_id": "out_stale",
            "asset_id": "ast_stale",
            "run_id": "run_stale",
            "manifest_id": "man_stale",
            "created_at": T0 + timedelta(seconds=4),
            "status": "succeeded",
            "stale": True,
        },
        {**OTHER, "output_version_id": "outv_other", "output_id": "out_other", "asset_id": "ast_other", "run_id": "run_other", "manifest_id": "man_other", "created_at": T0, "status": "succeeded"},
    ]
    manifests = [
        {**SCOPE, "manifest_id": "man_a", "run_id": "run_a", "workflow_version_id": "wfv_portrait", "workflow_key": "portrait", "model_checksums": ("model_a",), "seed": 7, "stage": "stage_1", "parameters": {"denoise": 0.5}},
        {**SCOPE, "manifest_id": "man_b", "run_id": "run_b", "workflow_version_id": "wfv_portrait", "workflow_key": "portrait", "model_checksums": ("model_a",), "seed": 8, "stage": "stage_2"},
        {**SCOPE, "manifest_id": "man_c", "run_id": "run_c", "workflow_version_id": "wfv_video", "workflow_key": "video", "model_checksums": ("model_b",), "seed": 7, "stage": "stage_1"},
        {**SCOPE, "manifest_id": "man_q", "run_id": "run_q", "workflow_version_id": "wfv_portrait", "workflow_key": "portrait", "model_checksums": ("model_a",), "seed": 9, "stage": "stage_1"},
    ]
    evaluations = [
        {**SCOPE, "evaluation_id": "eva_a", "source_type": "output_version", "source_id": "outv_a", "decision": "Good", "score": 0.9, "reason": "portrait lighting is consistent", "dimensions": {"identity": 0.95}, "tags": ("portrait", "winner"), "created_at": T0},
        {**SCOPE, "evaluation_id": "eva_b", "source_type": "output_version", "source_id": "outv_b", "decision": "Reject", "score": 0.1, "reason": "failed composition", "dimensions": {"identity": 0.1}, "tags": ("portrait",), "created_at": T0 + timedelta(seconds=1)},
        {**SCOPE, "evaluation_id": "eva_c", "source_type": "output_version", "source_id": "outv_c", "decision": "Maybe", "score": 0.4, "reason": "cancelled before render", "dimensions": {"identity": 0.4}, "tags": ("video",), "created_at": T0 + timedelta(seconds=2)},
        {**SCOPE, "evaluation_id": "eva_q", "source_type": "output_version", "source_id": "outv_q", "decision": "Reject", "score": 0.2, "reason": "quarantine", "dimensions": {"identity": 0.2}, "tags": ("portrait",), "created_at": T0 + timedelta(seconds=3)},
        {**SCOPE, "evaluation_id": "eva_stale", "source_type": "output_version", "source_id": "outv_stale", "decision": "Good", "score": 1, "reason": "old", "created_at": T0 + timedelta(seconds=4)},
    ]
    return evaluations, outputs, manifests


def _service() -> RetrievalProjection:
    evaluations, outputs, manifests = _records()
    return RetrievalProjection(evaluations=evaluations, outputs=outputs, manifests=manifests)


def test_retrieval_001_lexical_filters_and_keyset_cursor():
    service = _service()
    first = service.search(SCOPE, {"q": "portrait", "tags": ["portrait"], "min_score": 0.2, "include_quarantined": True, "limit": 1})
    assert len(first.items) == 1
    assert first.items[0].case_id == "eva_q" or first.items[0].case_id == "eva_a"
    assert first.next_cursor
    second = service.search(SCOPE, {"q": "portrait", "tags": ["portrait"], "min_score": 0.2, "include_quarantined": True, "limit": 1, "cursor": first.next_cursor})
    assert len(second.items) == 1
    assert first.items[0].case_id != second.items[0].case_id
    assert second.total == first.total
    assert all(item.case_id != "eva_stale" for item in (*first.items, *second.items))
    with pytest.raises(CursorError):
        service.search(SCOPE, {"q": "video", "cursor": first.next_cursor})


def test_retrieval_001_scope_and_public_redaction():
    evaluations, outputs, manifests = _records()
    evaluations.append({**SCOPE, "evaluation_id": "eva_secret", "source_id": "outv_a", "decision": "Good", "reason": r"C:\private\token=should-not-return", "created_at": T0 + timedelta(seconds=10)})
    service = RetrievalProjection(evaluations=evaluations, outputs=outputs, manifests=manifests)
    page = service.search(SCOPE, {"reason": "redacted", "include_quarantined": True})
    assert page.items[0].reason == "[redacted]"
    assert "prompt" not in page.items[0].to_public_dict()
    assert service.search(OTHER).items[0].workspace_id == OTHER["workspace_id"]
    assert all(item.workspace_id != SCOPE["workspace_id"] for item in service.search(OTHER).items)


def test_analytics_001_definition_denominator_and_distinct_statuses():
    service = _service()
    report = service.analytics(SCOPE)
    assert report.definition_version == ANALYTICS_DEFINITION_VERSION
    assert report.accepted_denominator_definition == ACCEPTED_DENOMINATOR_DEFINITION
    overall = next(item for item in report.rollups if item.group_by == "overall")
    assert overall.case_count == 4  # stale excluded, quarantine retained for analytics
    assert overall.success_count == 1
    assert overall.failure_count == 1
    assert overall.cancelled_count == 1
    assert overall.quarantined_count == 1
    assert overall.accepted_count == 1
    assert overall.accepted_denominator == 1
    assert overall.acceptance_rate == pytest.approx(1)
    workflow = next(item for item in report.rollups if item.group_by == "workflow" and item.key == "portrait")
    assert workflow.failure_count == 1


def test_restart_serialization_and_idempotent_rebuild():
    service = _service()
    receipt_1 = service.rebuild()
    receipt_2 = service.rebuild()
    assert receipt_1.projection_hash == receipt_2.projection_hash
    assert not receipt_2.rebuilt
    snapshot = service.serialize_state()
    restored = RetrievalProjection.from_state(snapshot)
    assert restored.projection_hash == service.projection_hash
    assert restored.search(SCOPE).to_public_dict() == service.search(SCOPE).to_public_dict()
    with pytest.raises(SnapshotError):
        RetrievalProjection.from_state(json.loads(snapshot) | {"projection_hash": "0" * 64})


def test_cursor_is_bound_to_projection_hash_and_read_point():
    service = _service()
    first = service.search(SCOPE, {"include_quarantined": True, "limit": 1})
    assert first.next_cursor
    payload = json.loads(base64.urlsafe_b64decode(first.next_cursor + "=" * (-len(first.next_cursor) % 4)))
    assert payload["projection_hash"] == service.projection_hash
    assert payload["read_point"] == first.as_of.isoformat()

    evaluations, outputs, manifests = _records()
    outputs[0] = {**outputs[0], "status": "failed"}
    service.rebuild(outputs=outputs)
    with pytest.raises(CursorError):
        service.search(SCOPE, {"include_quarantined": True, "limit": 1, "cursor": first.next_cursor})


def test_parameter_keys_are_sanitized_in_source_and_rejected_in_queries():
    evaluations, outputs, manifests = _records()
    evaluations[0] = {
        **evaluations[0],
        "parameters": {
            "denoise": 0.6,
            "checkpoint_path": r"C:\\private\\model.safetensors",
            "api_key": "sk_secret_should_not_return",
        },
    }
    service = RetrievalProjection(evaluations=evaluations, outputs=outputs, manifests=manifests)
    row = next(item for item in service.search(SCOPE, {"include_quarantined": True}).items if item.case_id == "eva_a")
    # Manifest-level parameters are authoritative when the same key appears;
    # the source-only unsafe keys must still be absent from the public card.
    assert row.parameters["denoise"] == 0.5
    assert "checkpoint_path" not in row.parameters
    assert "api_key" not in row.parameters
    with pytest.raises(RetrievalError):
        service.search(SCOPE, {"parameters": {r"C:\\private\\secret": 1}})


def test_analytics_group_by_is_canonical_and_decision_is_not_acceptance_enum():
    service = _service()
    report = service.analytics(SCOPE, group_by=("workflow_key", "stage", "decision"))
    groups = {row.group_by for row in report.rollups}
    assert "workflow" in groups
    assert "stage" in groups
    assert "decision" in groups
    assert "workflow_key" not in groups
    assert "accepted" not in groups
    decision = next(row for row in report.rollups if row.group_by == "decision" and row.key == "Good")
    assert decision.decision_counts == {"Good": 1}


def test_rebuild_policy_requires_admin_scope_context():
    evaluations, outputs, manifests = _records()
    calls: list[tuple[str, str]] = []

    def policy(scope, actor):
        calls.append((scope.workspace_id, str(actor)))
        return actor == "admin"

    service = RetrievalProjection(
        evaluations=evaluations,
        outputs=outputs,
        manifests=manifests,
        rebuild_policy=policy,
    )
    assert service.cases == ()
    with pytest.raises(RebuildAuthorizationError):
        service.rebuild(scope=SCOPE, actor="member")
    receipt = service.rebuild(scope=SCOPE, actor="admin")
    assert receipt.record_count == 5  # includes the other scope in the shared fake projection
    assert calls == [(SCOPE["workspace_id"], "member"), (SCOPE["workspace_id"], "admin")]


def test_restore_rejects_noncanonical_rows_and_duplicate_references():
    snapshot = _service().export_state()
    reordered = {**snapshot, "cases": list(reversed(snapshot["cases"]))}
    reordered["projection_hash"] = __import__("hashlib").sha256(
        json.dumps(reordered["cases"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(SnapshotError):
        RetrievalProjection.from_state(reordered)

    rows = list(snapshot["cases"])
    rows[1] = {**rows[1], "evaluation_id": rows[0]["evaluation_id"], "case_id": "eva_duplicate"}
    duplicate_ref = {**snapshot, "cases": rows}
    duplicate_ref["projection_hash"] = __import__("hashlib").sha256(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(SnapshotError):
        RetrievalProjection.from_state(duplicate_ref)
