from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue

from apps.api.main import EvaluationCreateRequest, create_app


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_evaluation_decision_only",
        session_id="ses_evaluation_decision_only",
        workspace_id="wsp_evaluation_decision_only",
        project_id="prj_evaluation_decision_only",
        role=MembershipRole.OWNER,
    )


def _source(scope: ScopeContext, checksum: str) -> dict[str, object]:
    return {
        "source_type": "asset",
        "source_id": "ast_evaluation_decision_only",
        "checksum": checksum,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "immutable": True,
    }


def _payload(scope: ScopeContext, checksum: str, *, key: str = "evaluation-decision-only-001") -> dict[str, object]:
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "source_snapshot": _source(scope, checksum),
        "decision": "Favorite",
        "score": None,
        "reason": "manual favorite",
        "notes": "decision-only review",
        "dimension": {},
        "dimensions": {},
        "tags": [],
        "winner": False,
        "idempotency_key": key,
    }


def _uncommented_payload(scope: ScopeContext, checksum: str, *, key: str) -> dict[str, object]:
    payload = _payload(scope, checksum, key=key)
    payload.pop("reason")
    payload.pop("notes")
    payload["decision"] = "Good"
    return payload


@pytest.mark.asyncio
async def test_evaluation_api_accepts_unscored_decision_and_reloads_with_empty_dimensions() -> None:
    scope = _scope()
    checksum = "a" * 64
    app = create_app(scope=scope, queue=InMemoryRunQueue())
    core = app.state.studio.core_store
    core.register_asset(
        {
            "asset_id": "ast_evaluation_decision_only",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": checksum,
            "mime_type": "image/png",
            "byte_size": 1,
            "state": "ready",
            "storage_key": "assets/ast_evaluation_decision_only",
        }
    )

    with TestClient(app) as client:
        stale = client.post(
            "/api/v1/evaluations",
            json=_payload(scope, "b" * 64, key="evaluation-decision-only-stale"),
        )
        assert stale.status_code == 409, stale.text
        assert len(core.evaluations) == 0

        created = client.post("/api/v1/evaluations", json=_payload(scope, checksum))
        assert created.status_code == 201, created.text
        body = created.json()
        evaluation_id = body["evaluation_id"]
        assert body.get("score") is None
        assert body["dimension"] == {}
        assert body["dimensions"] == {}
        assert len(core.evaluations) == 1

        restored = client.get(f"/api/v1/evaluations/{evaluation_id}")
        assert restored.status_code == 200, restored.text
        restored_body = restored.json()
        assert restored_body["evaluation_id"] == evaluation_id
        assert restored_body.get("score") is None
        assert restored_body["dimension"] == {}
        assert restored_body["dimensions"] == {}
        assert restored_body["source_snapshot"]["checksum"] == checksum

        listed = client.get("/api/v1/evaluations")
        assert listed.status_code == 200, listed.text
        assert any(item.get("evaluation_id") == evaluation_id for item in listed.json()["items"])

        uncommented = client.post(
            "/api/v1/evaluations",
            json=_uncommented_payload(scope, checksum, key="evaluation-decision-only-good-002"),
        )
        assert uncommented.status_code == 201, uncommented.text
        uncommented_body = uncommented.json()
        assert uncommented_body.get("reason") == uncommented_body.get("notes")
        assert uncommented_body["dimension"] == {}
        assert uncommented_body["dimensions"] == {}
        assert uncommented_body.get("score") is None
        assert len(core.evaluations) == 2


def test_evaluation_request_keeps_comment_requirement_for_compare_lineage() -> None:
    scope = _scope()
    payload = _uncommented_payload(scope, "a" * 64, key="evaluation-compare-comment-required")
    payload["compare_id"] = "cmpr_evaluation_decision_only"
    payload["source_snapshots"] = [_source(scope, "a" * 64), _source(scope, "a" * 64)]

    with pytest.raises(ValueError, match="reason or notes"):
        EvaluationCreateRequest.model_validate(payload)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_evaluation_request_rejects_non_finite_or_out_of_range_dimensions(value: float) -> None:
    scope = _scope()
    payload = _payload(scope, "a" * 64, key=f"evaluation-dimension-{str(value).replace('.', '_')}")
    payload["dimension"] = {"overall": value}
    payload["dimensions"] = {"overall": value}

    with pytest.raises(ValueError):
        EvaluationCreateRequest.model_validate(payload)

    # Keep the test assertion explicit for the values that JSON transports can
    # encode without relying on a client-specific NaN/Infinity policy.
    if math.isfinite(value):
        assert value < 0 or value > 1
