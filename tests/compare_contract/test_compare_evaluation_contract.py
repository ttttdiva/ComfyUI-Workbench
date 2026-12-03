"""Focused Compare/Evaluation durability and fail-closed contracts.

These tests intentionally exercise the Core store boundary rather than the
web presentation.  Compare is a server-owned, immutable selection of at
least two Gallery rows.  Every source is snapshotted (including its checksum)
before a winner can be committed, and Evaluation history is append-only.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from generation_studio import models
from generation_studio.core import CoreNotFound, InMemoryCoreStore
from generation_studio.domain import (
    DomainError,
    GalleryItem,
    IdempotencyConflict,
    MembershipRole,
    PatternVersion,
    ScopeContext,
    ScopeViolation,
    opaque_id,
    pattern_version_reference_checksum,
)
from generation_studio.queue import InMemoryRunQueue

CHECKSUM_RE = re.compile(r"^[a-f0-9]{64}$")


def _id(prefix: str, index: int = 1) -> str:
    # Keep IDs deterministic in unit assertions while satisfying the opaque
    # identifier minimum length used by the domain models.
    return f"{prefix}_compare_contract_{index:04d}"


def _scope(
    workspace_id: str = _id("wsp"),
    project_id: str = _id("prj"),
    principal_id: str = _id("prn"),
    role: MembershipRole = MembershipRole.OWNER,
) -> ScopeContext:
    return ScopeContext(
        principal_id=principal_id,
        session_id=_id("ses"),
        workspace_id=workspace_id,
        project_id=project_id,
        role=role,
    )


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _error_types() -> tuple[type[Exception], ...]:
    return (CoreNotFound, ScopeViolation, DomainError, ValueError)


def _gallery(scope: ScopeContext, index: int, *, checksum: str | None = None) -> GalleryItem:
    return GalleryItem(
        gallery_id=_id("gal", index),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        asset_id=_id("ast", index),
        # The unit fake registers canonical assets below; leaving optional
        # output/run links unset makes the source resolver exercise the same
        # immutable Asset snapshot path without inventing a provider row.
        output_version_id=None,
        run_id=None,
        pattern_version_id=_id("ptv", index),
        identity_version_id=_id("idv", index),
        kind="final",
        checksum=checksum or (chr(ord("a") + index - 1) * 64),
        created_at=datetime(2026, 9, 2, 0, 0, index, tzinfo=UTC),
    )


async def _store_with_gallery(count: int = 3) -> tuple[InMemoryCoreStore, ScopeContext, list[GalleryItem]]:
    scope = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue())
    rows = [_gallery(scope, index) for index in range(1, count + 1)]
    for row in rows:
        store.register_asset(
            {
                "asset_id": row.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": row.checksum,
                "mime_type": "image/png",
                "byte_size": 1,
                "state": "ready",
                "storage_key": f"assets/{row.asset_id}",
            }
        )
    for row in rows:
        await store.record_gallery_item(scope, row)
    return store, scope, rows


def _compare_id(compare: Any) -> str:
    value = _field(compare, "compare_id") or _field(compare, "comparison_id")
    assert isinstance(value, str) and value
    return value


def _comparison_checksum(compare: Any) -> str:
    value = _field(compare, "comparison_checksum") or _field(compare, "checksum")
    assert isinstance(value, str) and CHECKSUM_RE.fullmatch(value), value
    return value


def _snapshots(compare: Any) -> list[Any]:
    value = _field(compare, "source_snapshots") or _field(compare, "snapshots")
    assert isinstance(value, (list, tuple)), value
    return list(value)


def _winner_receipt_id(receipt: Any) -> str:
    value = _field(receipt, "receipt_id") or _field(receipt, "evaluation_id")
    assert isinstance(value, str) and value
    return value


def test_compare_winner_typed_intent_cannot_disagree_with_legacy_gallery_id() -> None:
    """Dual winner aliases must identify the same opaque Gallery source."""

    from apps.api.main import CompareWinnerRequest

    with pytest.raises(ValueError):
        CompareWinnerRequest(
            gallery_id=_id("gal", 1),
            winner={"source_type": "gallery", "source_id": _id("gal", 2)},
            expected_comparison_checksum="a" * 64,
            idempotency_key="compare-intent-mismatch-001",
        )
    with pytest.raises(ValueError):
        CompareWinnerRequest(
            winner={"source_type": "gallery", "source_id": "gal_short"},
            expected_comparison_checksum="a" * 64,
            idempotency_key="compare-intent-invalid-001",
        )
    with pytest.raises(ValueError):
        CompareWinnerRequest(
            winner={"source_type": "gallery", "source_id": _id("gal", 1), "ui_label": "not-authority"},
            expected_comparison_checksum="a" * 64,
            idempotency_key="compare-intent-extra-001",
        )


@pytest.mark.asyncio
async def test_direct_pattern_source_winner_preserves_typed_source_and_evaluation() -> None:
    """Internal PatternVersion intents remain first-class through winner save."""

    store, scope, rows = await _store_with_gallery(2)
    pattern = PatternVersion(
        version_id=_id("ptv", 80),
        pattern_id=_id("pat", 80),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        version=1,
        pose="front",
        composition="stable",
    )
    pattern_checksum = pattern_version_reference_checksum(pattern)
    store.pattern_versions[pattern.version_id] = pattern
    store.gallery[rows[0].gallery_id] = rows[0].model_copy(
        update={"pattern_version_id": pattern.version_id, "checksum": pattern_checksum}
    )
    compare = await store.create_compare(
        scope,
        {
            "sources": [
                {"source_type": "pattern_version", "source_id": pattern.version_id},
                {"source_type": "gallery", "source_id": rows[1].gallery_id},
            ],
            "group_by": "pattern",
        },
    )
    receipt = await store.commit_compare_winner(
        scope,
        _compare_id(compare),
        {
            "gallery_id": rows[0].gallery_id,
            "expected_comparison_checksum": _comparison_checksum(compare),
            "idempotency_key": "compare-direct-pattern-winner-001",
        },
    )
    assert _field(receipt.winner_source_snapshot, "source_type") == "pattern_version"
    assert _field(receipt.winner_source_snapshot, "source_id") == pattern.version_id
    evaluation = await store.get_evaluation(scope, _field(receipt, "evaluation_id"))
    assert evaluation.source_type.value == "pattern_version"
    assert evaluation.source_id == pattern.version_id


@pytest.mark.asyncio
async def test_direct_stage_source_winner_preserves_typed_source_and_evaluation() -> None:
    """Internal Stage intents keep scope fields through winner Evaluation."""

    store, scope, rows = await _store_with_gallery(2)
    stage_id = _id("sgr", 81)
    output_id = _id("out", 81)
    run_id = _id("run", 81)
    manifest_id = _id("man", 81)
    stage_checksum = rows[0].checksum
    store.gallery[rows[0].gallery_id] = rows[0].model_copy(update={"run_id": run_id, "checksum": stage_checksum})

    async def resolve_stage(_scope: ScopeContext, _source_type: str, requested_stage_id: str) -> Mapping[str, Any] | None:
        if requested_stage_id != stage_id:
            return None
        return {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "stage_id": stage_id,
            "run_id": run_id,
            "stage_index": 1,
            "status": "succeeded",
            "output_refs": [
                {
                    "output_id": output_id,
                    "asset_id": rows[0].asset_id,
                    "checksum": stage_checksum,
                    "manifest_id": manifest_id,
                }
            ],
        }

    store.resolve_stage_source = resolve_stage  # type: ignore[attr-defined]
    compare = await store.create_compare(
        scope,
        {
            "sources": [
                {"source_type": "stage", "source_id": stage_id},
                {"source_type": "gallery", "source_id": rows[1].gallery_id},
            ],
            "group_by": "stage",
        },
    )
    receipt = await store.commit_compare_winner(
        scope,
        _compare_id(compare),
        {
            "gallery_id": rows[0].gallery_id,
            "expected_comparison_checksum": _comparison_checksum(compare),
            "idempotency_key": "compare-direct-stage-winner-001",
        },
    )
    assert _field(receipt.winner_source_snapshot, "source_type") == "stage"
    assert _field(receipt.winner_source_snapshot, "source_id") == stage_id
    assert _field(receipt.winner_source_snapshot, "pipeline_output_id") == output_id
    evaluation = await store.get_evaluation(scope, _field(receipt, "evaluation_id"))
    assert evaluation.source_type.value == "stage"
    assert evaluation.source_id == stage_id


@pytest.mark.asyncio
async def test_compare_requires_two_sources_and_snapshot_deterministically() -> None:
    first, scope, rows = await _store_with_gallery(3)
    second, second_scope, second_rows = await _store_with_gallery(3)

    one = {"gallery_ids": [rows[0].gallery_id], "group_by": "pattern"}
    with pytest.raises(_error_types()):
        await first.create_compare(scope, one)

    payload = {"gallery_ids": [rows[0].gallery_id, rows[1].gallery_id], "group_by": "pattern"}
    compare = await first.create_compare(scope, payload)
    assert len(_snapshots(compare)) == 2
    assert [_field(item, "source_id") for item in _snapshots(compare)] == [rows[0].asset_id, rows[1].asset_id]
    gallery_projection = [_field(item, "gallery_id") for item in _snapshots(compare)]
    assert gallery_projection in ([], [None, None], [rows[0].gallery_id, rows[1].gallery_id])
    assert all(_field(item, "workspace_id") == scope.workspace_id for item in _snapshots(compare))
    assert all(_field(item, "project_id") == scope.project_id for item in _snapshots(compare))
    assert all(_field(item, "immutable", True) is True for item in _snapshots(compare))
    assert all(CHECKSUM_RE.fullmatch(str(_field(item, "checksum"))) for item in _snapshots(compare))

    # A new process with the same immutable Gallery inputs must derive exactly
    # the same canonical comparison checksum; timestamps/random compare IDs
    # are not part of the digest.
    compare_again = await second.create_compare(
        second_scope,
        {"gallery_ids": [second_rows[0].gallery_id, second_rows[1].gallery_id], "group_by": "pattern"},
    )
    assert _comparison_checksum(compare) == _comparison_checksum(compare_again)
    assert [_jsonable(item) for item in _snapshots(compare)] == [_jsonable(item) for item in _snapshots(compare_again)]


@pytest.mark.asyncio
async def test_compare_source_resolution_is_fail_closed_for_missing_foreign_and_stale_rows() -> None:
    store, scope, rows = await _store_with_gallery(2)
    foreign_scope = _scope(_id("wsp", 2), _id("prj", 2), _id("prn", 2))
    foreign = _gallery(foreign_scope, 9, checksum="f" * 64)
    await store.record_gallery_item(foreign_scope, foreign)

    for gallery_ids in (
        [rows[0].gallery_id, _id("gal", 99)],
        [rows[0].gallery_id, foreign.gallery_id],
    ):
        with pytest.raises(_error_types()):
            await store.create_compare(scope, {"gallery_ids": gallery_ids, "group_by": "pattern"})

    compare = await store.create_compare(
        scope,
        {"gallery_ids": [rows[0].gallery_id, rows[1].gallery_id], "group_by": "pattern"},
    )
    # Gallery is immutable at the API boundary, but a changed backing row is a
    # realistic concurrent/stale source.  Winner commit must re-resolve and
    # reject it rather than trusting the old in-memory snapshot.
    store.gallery[rows[0].gallery_id] = rows[0].model_copy(update={"checksum": "e" * 64})
    with pytest.raises(_error_types()):
        await store.commit_compare_winner(
            scope,
            _compare_id(compare),
            {
                "gallery_id": rows[0].gallery_id,
                "expected_comparison_checksum": _comparison_checksum(compare),
                "idempotency_key": "compare-stale-source-001",
            },
        )


@pytest.mark.asyncio
async def test_winner_membership_checksum_fence_and_idempotent_replay() -> None:
    store, scope, rows = await _store_with_gallery(3)
    compare = await store.create_compare(
        scope,
        {"gallery_ids": [rows[0].gallery_id, rows[1].gallery_id], "group_by": "pattern"},
    )
    compare_id = _compare_id(compare)
    checksum = _comparison_checksum(compare)

    with pytest.raises(_error_types()):
        await store.commit_compare_winner(
            scope,
            compare_id,
            {"gallery_id": rows[2].gallery_id, "expected_comparison_checksum": checksum, "idempotency_key": "compare-winner-001"},
        )
    with pytest.raises(_error_types()):
        await store.commit_compare_winner(
            scope,
            compare_id,
            {"gallery_id": rows[0].gallery_id, "expected_comparison_checksum": "0" * 64, "idempotency_key": "compare-winner-002"},
        )
    with pytest.raises(_error_types()):
        await store.commit_compare_winner(
            scope,
            compare_id,
            {
                "gallery_id": rows[0].gallery_id,
                "expected_comparison_checksum": checksum,
                "expected_winner_checksum": "0" * 64,
                "idempotency_key": "compare-winner-002b",
            },
        )

    payload = {"gallery_id": rows[0].gallery_id, "expected_comparison_checksum": checksum, "idempotency_key": "compare-winner-003"}
    receipt = await store.commit_compare_winner(scope, compare_id, payload)
    replay = await store.commit_compare_winner(scope, compare_id, payload)
    assert _winner_receipt_id(receipt) == _winner_receipt_id(replay)
    assert _field(replay, "comparison_checksum") == checksum
    with pytest.raises(IdempotencyConflict):
        await store.commit_compare_winner(
            scope,
            compare_id,
            {**payload, "gallery_id": rows[1].gallery_id},
        )


@pytest.mark.asyncio
async def test_evaluation_history_is_append_only_and_stage_source_is_typed() -> None:
    store, scope, rows = await _store_with_gallery(2)
    source = {
        "source_type": "asset",
        "source_id": rows[0].asset_id,
        "checksum": rows[0].checksum,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "backing_asset_id": rows[0].asset_id,
        "backing_asset_checksum": rows[0].checksum,
        "immutable": True,
    }
    base = {
        "source_snapshot": source,
        "source_snapshots": [source],
        "source_type": "asset",
        "source_id": rows[0].asset_id,
        "asset_id": rows[0].asset_id,
        "decision": "Good",
        "score": 0.9,
        "reason": "stable source",
        "notes": "first immutable note",
        "dimension": {"overall": 0.9},
        "dimensions": {"overall": 0.9},
        "tags": ["contract"],
        "evaluator_principal_id": scope.principal_id,
    }
    first = await store.create_evaluation(scope, {**base, "idempotency_key": "evaluation-history-001"})
    second = await store.create_evaluation(
        scope,
        {**base, "decision": "Needs Revision", "reason": "new review", "notes": "second immutable note", "idempotency_key": "evaluation-history-002"},
    )
    assert first.evaluation_id != second.evaluation_id
    history, _ = await store.list_evaluations(scope)
    assert {item.evaluation_id for item in history} >= {first.evaluation_id, second.evaluation_id}
    hydrated_first = await store.get_evaluation(scope, first.evaluation_id)
    assert hydrated_first.decision.value == "Good"
    assert hydrated_first.notes == "first immutable note"

    # Stage references are first-class Evaluation sources, not a display-only
    # string.  The snapshot remains typed and scope-bound.
    stage_id = _id("sgr", 1)
    stage_asset_id = _id("ast", 20)
    stage_checksum = "b" * 64
    store.register_asset(
        {
            "asset_id": stage_asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": stage_checksum,
            "mime_type": "image/png",
            "byte_size": 1,
            "state": "ready",
            "storage_key": f"assets/{stage_asset_id}",
        }
    )

    async def resolve_stage(_scope: ScopeContext, _source_type: str, requested_stage_id: str) -> Mapping[str, Any] | None:
        if requested_stage_id != stage_id:
            return None
        return {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "stage_id": stage_id,
            "run_id": _id("run", 20),
            "status": "succeeded",
            "output_refs": [{"asset_id": stage_asset_id, "checksum": stage_checksum, "manifest_id": _id("man", 20)}],
        }

    # A stage ID is not self-authenticating.  The fake must have an explicit
    # server-owned resolver, otherwise a caller-supplied snapshot is rejected.
    store.resolve_stage_source = resolve_stage  # type: ignore[attr-defined]
    stage_source = {
        "source_type": "stage",
        "source_id": stage_id,
        "stage_id": stage_id,
        "checksum": stage_checksum,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "immutable": True,
    }
    with pytest.raises(_error_types()):
        await store.create_evaluation(
            scope,
            {
                "source_snapshot": {**stage_source, "checksum": "c" * 64},
                "source_type": "stage",
                "source_id": stage_id,
                "decision": "Maybe",
                "reason": "forged stage checksum",
                "notes": "must be rejected",
                "dimension": {"overall": 0.1},
                "evaluator_principal_id": scope.principal_id,
                "idempotency_key": "evaluation-stage-forged-001",
            },
        )
    stage_eval = await store.create_evaluation(
        scope,
        {
            "source_snapshot": stage_source,
            "source_snapshots": [stage_source],
            "source_type": "stage",
            "source_id": stage_id,
            "stage": stage_id,
            "decision": "Maybe",
            "reason": "stage review",
            "notes": "stage source is durable",
            "dimension": {"overall": 0.5},
            "dimensions": {"overall": 0.5},
            "evaluator_principal_id": scope.principal_id,
            "idempotency_key": "evaluation-stage-001",
        },
    )
    assert stage_eval.source_type.value == "stage"
    assert stage_eval.source_id == stage_id


@pytest.mark.asyncio
async def test_winner_receipt_is_secret_free() -> None:
    store, scope, rows = await _store_with_gallery(2)
    compare = await store.create_compare(scope, {"gallery_ids": [rows[0].gallery_id, rows[1].gallery_id], "group_by": "pattern"})
    receipt = await store.commit_compare_winner(
        scope,
        _compare_id(compare),
        {"gallery_id": rows[1].gallery_id, "expected_comparison_checksum": _comparison_checksum(compare), "idempotency_key": "compare-secret-free-001"},
    )
    body = json.dumps(_jsonable(receipt), sort_keys=True).lower()
    for token in ("authorization", "bearer", "api_key", "access_token", "password", "secret", "private_key"):
        assert token not in body
    # Receipts may carry opaque source IDs and SHA-256 values, but never local
    # filesystem paths or provider payloads.
    assert not re.search(r"(?:[a-z]:[\\/]|^/|\\\\)", body)


@pytest.mark.asyncio
async def test_compare_api_create_get_and_winner_reuses_core_contract() -> None:
    """The public Compare API must expose the same immutable Core snapshot."""

    from apps.api.main import create_app

    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(scope=scope, queue=queue)
    core = app.state.studio.core_store
    rows = [_gallery(scope, 1), _gallery(scope, 2)]
    for row in rows:
        core.register_asset(
            {
                "asset_id": row.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": row.checksum,
                "mime_type": "image/png",
                "byte_size": 1,
                "state": "ready",
                "storage_key": f"assets/{row.asset_id}",
            }
        )
        await core.record_gallery_item(scope, row)

    with TestClient(app) as client:
        created = client.post(
            "/api/v1/compares",
            json={
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "gallery_ids": [row.gallery_id for row in rows],
                "group_by": "pattern",
            },
        )
        assert created.status_code in {200, 201}, created.text
        body = created.json()
        compare_id = body["compare_id"]
        checksum = body["comparison_checksum"]
        assert len(body["source_snapshots"]) == 2
        assert [item.get("gallery_id") for item in body["source_snapshots"]] == [row.gallery_id for row in rows]

        restored = client.get(f"/api/v1/compares/{compare_id}")
        assert restored.status_code == 200, restored.text
        assert restored.json()["comparison_checksum"] == checksum
        canonical_restored = client.get(f"/api/v1/comparisons/{compare_id}")
        assert canonical_restored.status_code == 200, canonical_restored.text
        assert canonical_restored.json()["comparison_checksum"] == checksum
        intent_compare = client.post(
            "/api/v1/comparisons",
            json={
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "sources": [
                    {"source_type": "gallery", "source_id": rows[0].gallery_id},
                    {"source_type": "gallery", "source_id": rows[1].gallery_id},
                ],
                "group_by": "pattern",
            },
        )
        assert intent_compare.status_code == 201, intent_compare.text

        winner = client.post(
            f"/api/v1/compares/{compare_id}/winner",
            json={
                "gallery_id": rows[1].gallery_id,
                "expected_comparison_checksum": checksum,
                "idempotency_key": "compare-api-winner-001",
            },
        )
        assert winner.status_code in {200, 201}, winner.text
        winner_body = winner.json()
        assert winner_body.get("winner_gallery_id") == rows[1].gallery_id
        assert winner_body.get("comparison_checksum") == checksum

        replay = client.post(
            f"/api/v1/compares/{compare_id}/winner",
            json={
                "gallery_id": rows[1].gallery_id,
                "expected_comparison_checksum": checksum,
                "idempotency_key": "compare-api-winner-001",
            },
        )
        assert replay.status_code in {200, 201}, replay.text
        assert replay.json().get("receipt_id") == winner_body.get("receipt_id")


@pytest.mark.asyncio
async def test_compare_api_serializes_pure_pattern_source_without_inventing_backing_pair() -> None:
    """Typed PatternVersion snapshots remain serializable without Gallery CAS facts."""

    from apps.api.main import create_app

    scope = _scope()
    app = create_app(scope=scope, queue=InMemoryRunQueue())
    core = app.state.studio.core_store
    rows = [_gallery(scope, index) for index in range(1, 3)]
    pattern = PatternVersion(
        version_id=_id("ptv", 90),
        pattern_id=_id("pat", 90),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        version=1,
        pose="front",
        composition="stable",
    )
    core.pattern_versions[pattern.version_id] = pattern
    rows[0] = rows[0].model_copy(update={"pattern_version_id": pattern.version_id, "checksum": pattern_version_reference_checksum(pattern)})
    for row in rows:
        core.register_asset(
            {
                "asset_id": row.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": row.checksum,
                "mime_type": "image/png",
                "byte_size": 1,
                "state": "ready",
                "storage_key": f"assets/{row.asset_id}",
            }
        )
        await core.record_gallery_item(scope, row)

    compare = await core.create_compare(
        scope,
        {
            "sources": [
                {"source_type": "pattern_version", "source_id": pattern.version_id},
                {"source_type": "gallery", "source_id": rows[1].gallery_id},
            ],
            "group_by": "pattern",
        },
    )
    compare_id = _compare_id(compare)
    compare_body = _jsonable(compare)
    pattern_snapshot = compare_body["source_snapshots"][0]
    with TestClient(app) as client:
        assert pattern_snapshot["source_type"] == "pattern_version"
        assert pattern_snapshot["source_id"] == pattern.version_id
        restored = client.get(f"/api/v1/comparisons/{compare_id}")
        assert restored.status_code == 200, restored.text
        restored_pattern = restored.json()["source_snapshots"][0]
        assert restored_pattern["source_type"] == "pattern_version"
        assert "backing_asset_id" not in restored_pattern
        winner = client.post(
            f"/api/v1/comparisons/{compare_id}/winner",
            json={
                "gallery_id": rows[0].gallery_id,
                "expected_comparison_checksum": compare_body["comparison_checksum"],
                "idempotency_key": "compare-api-pattern-winner-001",
            },
        )
        assert winner.status_code in {200, 201}, winner.text
        assert winner.json()["evaluation"]["source_snapshot"]["source_type"] == "pattern_version"


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_postgres_restart_api_get_restores_compare_and_evaluation_lineage() -> None:
    """A fresh API/Core process reads Compare/Evaluation from PostgreSQL.

    The test only uses disposable, generated IDs and skips when the dedicated
    acceptance database is not configured.  It does not use SQLite as a
    substitute for the production restart gate.
    """

    from sqlalchemy import select

    from apps.api.main import create_app

    url = os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"]
    engine = create_async_engine(url)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        membership = await session.scalar(
            select(models.ProjectMembership)
            .join(
                models.Project,
                (models.Project.workspace_id == models.ProjectMembership.workspace_id)
                & (models.Project.id == models.ProjectMembership.project_id),
            )
            .where(models.Project.archived.is_(False), models.ProjectMembership.role.in_(("owner", "admin", "editor")))
            .order_by(models.ProjectMembership.created_at)
        )
    if membership is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")

    scope = ScopeContext(
        principal_id=str(membership.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(membership.workspace_id),
        project_id=str(membership.project_id),
        role=MembershipRole(str(membership.role)),
    )
    # Use fresh IDs so the test can be rerun against the shared dedicated DB.
    suffix = opaque_id("cmp").split("_", 1)[1]
    asset_ids = [f"ast_cmp_pg_{suffix}_{index:02d}" for index in (1, 2)]
    gallery_ids = [f"gal_cmp_pg_{suffix}_{index:02d}" for index in (1, 2)]
    checksums = ["c" * 64, "d" * 64]
    compare_id: str | None = None
    evaluation_id: str | None = None
    receipt_id: str | None = None
    evaluation_ids: list[str] = []
    receipt_ids: list[str] = []
    try:
        async with factory() as session:
            for asset_id, checksum in zip(asset_ids, checksums):
                session.add(
                    models.Asset(
                        id=asset_id,
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id,
                        checksum=checksum,
                        mime_type="image/png",
                        byte_size=1,
                        storage_key=f"assets/{asset_id}",
                        state="ready",
                        source="upload",
                    )
                )
            await session.commit()

        first_app = create_app(scope=scope, queue=InMemoryRunQueue(), database_url=url)
        first_core = first_app.state.studio.core_store
        gallery_rows = [
            GalleryItem(
                gallery_id=gallery_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or "",
                asset_id=asset_id,
                kind="final",
                checksum=checksum,
                created_at=datetime(2026, 9, 2, 0, 0, index, tzinfo=UTC),
            )
            for index, (gallery_id, asset_id, checksum) in enumerate(zip(gallery_ids, asset_ids, checksums), start=1)
        ]
        for row in gallery_rows:
            await first_core.record_gallery_item(scope, row)
        compare = await first_core.create_compare(scope, {"gallery_ids": gallery_ids, "group_by": "pattern"})
        compare_id = _compare_id(compare)
        async with factory() as session:
            await session.execute(
                models.Asset.__table__.update()
                .where(
                    models.Asset.id == asset_ids[0],
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                )
                .values(checksum="e" * 64)
            )
            await session.commit()
        with pytest.raises(_error_types()):
            await first_core.commit_compare_winner(
                scope,
                compare_id,
                {"gallery_id": gallery_ids[0], "expected_comparison_checksum": _comparison_checksum(compare), "idempotency_key": f"pg-compare-stale-{suffix}"},
            )
        async with factory() as session:
            await session.execute(
                models.Asset.__table__.update()
                .where(
                    models.Asset.id == asset_ids[0],
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                )
                .values(checksum=checksums[0])
            )
            await session.commit()
        winner = await first_core.commit_compare_winner(
            scope,
            compare_id,
            {"gallery_id": gallery_ids[0], "expected_comparison_checksum": _comparison_checksum(compare), "idempotency_key": f"pg-compare-winner-{suffix}"},
        )
        evaluation_id = _field(winner, "evaluation_id")
        receipt_id = _field(winner, "receipt_id")
        if isinstance(evaluation_id, str):
            evaluation_ids.append(evaluation_id)
        if isinstance(receipt_id, str):
            receipt_ids.append(receipt_id)
        second_winner = await first_core.commit_compare_winner(
            scope,
            compare_id,
            {"gallery_id": gallery_ids[1], "expected_comparison_checksum": _comparison_checksum(compare), "idempotency_key": f"pg-compare-winner-2-{suffix}"},
        )
        assert _field(second_winner, "decision_sequence") == 2
        assert _field(second_winner, "receipt_id") != receipt_id
        if isinstance(_field(second_winner, "evaluation_id"), str):
            evaluation_ids.append(_field(second_winner, "evaluation_id"))
        if isinstance(_field(second_winner, "receipt_id"), str):
            receipt_ids.append(_field(second_winner, "receipt_id"))

        # Fresh app state, fresh Core instance, same database.  The GET must
        # hydrate the immutable snapshots and winner/evaluation lineage.
        second_app = create_app(scope=scope, queue=InMemoryRunQueue(), database_url=url)
        with TestClient(second_app) as client:
            restored = client.get(f"/api/v1/compares/{compare_id}")
            assert restored.status_code == 200, restored.text
            restored_body = restored.json()
            assert restored_body["compare_id"] == compare_id
            assert restored_body["comparison_checksum"] == _comparison_checksum(compare)
            assert restored_body["winner_gallery_id"] == gallery_ids[1]
            assert len(restored_body["source_snapshots"]) == 2
            assert restored_body.get("decision_sequence") == 2
            assert restored_body.get("receipt_lineage", {}).get("decision_sequence") == 2

            evaluations = client.get("/api/v1/evaluations")
            assert evaluations.status_code == 200, evaluations.text
            returned_evaluation_ids = {item.get("evaluation_id") for item in evaluations.json().get("items", [])}
            assert set(evaluation_ids).issubset(returned_evaluation_ids)
            for evaluation_id_value in evaluation_ids:
                detail = client.get(f"/api/v1/evaluations/{evaluation_id_value}")
                assert detail.status_code == 200, detail.text
                detail_body = detail.json()
                assert len(detail_body.get("source_snapshots", [])) == 2
                assert detail_body.get("notes")
    finally:
        # Compare/evaluation rows are intentionally append-only; clean only
        # this generated fixture so the shared acceptance DB stays reusable.
        async with factory() as session:
            for table, ids in (
                (models.CompareWinnerReceiptRecord, receipt_ids or ([receipt_id] if receipt_id else [])),
                (models.EvaluationRecord, evaluation_ids or ([evaluation_id] if evaluation_id else [])),
                (models.ComparisonSourceSnapshotRecord, [compare_id] if compare_id else []),
                (models.ComparisonSetRecord, [compare_id] if compare_id else []),
                (models.GalleryItemRecord, gallery_ids),
                (models.Asset, asset_ids),
            ):
                if ids:
                    id_column = table.compare_id if table is models.ComparisonSourceSnapshotRecord else table.id
                    await session.execute(delete(table).where(id_column.in_(ids), table.workspace_id == scope.workspace_id, table.project_id == scope.project_id))
            await session.commit()
        await engine.dispose()
