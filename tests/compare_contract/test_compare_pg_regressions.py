"""Dedicated PostgreSQL regressions for Compare/Evaluation source fences.

These tests deliberately exercise the durable store rather than the fake Core
projection.  They are skipped when the dedicated acceptance database is not
configured; SQLite is not a substitute for these restart/locking contracts.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from generation_studio import models
from generation_studio.core import CoreNotFound, PostgresCoreStore
from generation_studio.domain import (
    DomainError,
    GalleryItem,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.pipeline import InMemoryPipelineStore, PostgresPipelineStore
from generation_studio.queue import InMemoryRunQueue


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _compare_id(value: Any) -> str:
    result = _field(value, "compare_id") or _field(value, "comparison_id")
    assert isinstance(result, str) and result
    return result


def _checksum(value: Any) -> str:
    result = _field(value, "comparison_checksum") or _field(value, "checksum")
    assert isinstance(result, str) and len(result) == 64
    return result


async def _writable_scope(factory: async_sessionmaker[Any]) -> ScopeContext | None:
    async with factory() as session:
        row = await session.scalar(
            select(models.ProjectMembership)
            .join(
                models.Project,
                (models.Project.workspace_id == models.ProjectMembership.workspace_id)
                & (models.Project.id == models.ProjectMembership.project_id),
            )
            .where(
                models.Project.archived.is_(False),
                models.ProjectMembership.role.in_(("owner", "admin", "editor")),
            )
            .order_by(models.ProjectMembership.created_at, models.ProjectMembership.principal_id)
        )
    if row is None:
        return None
    return ScopeContext(
        principal_id=str(row.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(row.workspace_id),
        project_id=str(row.project_id),
        role=MembershipRole(str(row.role)),
    )


async def _second_scope(factory: async_sessionmaker[Any], first: ScopeContext) -> ScopeContext | None:
    async with factory() as session:
        row = await session.scalar(
            select(models.ProjectMembership)
            .where(
                models.ProjectMembership.workspace_id == first.workspace_id,
                models.ProjectMembership.project_id == first.project_id,
                models.ProjectMembership.principal_id != first.principal_id,
                models.ProjectMembership.role.in_(("owner", "admin", "editor")),
            )
            .order_by(models.ProjectMembership.created_at, models.ProjectMembership.principal_id)
        )
    if row is None:
        return None
    return ScopeContext(
        principal_id=str(row.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=first.workspace_id,
        project_id=first.project_id,
        role=MembershipRole(str(row.role)),
    )


async def _open_pg() -> tuple[Any, async_sessionmaker[Any], ScopeContext]:
    url = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")
    if not url:
        pytest.skip("dedicated PostgreSQL URL not configured")
    engine = create_async_engine(url)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")
    return engine, factory, scope


async def _seed_gallery(
    factory: async_sessionmaker[Any],
    scope: ScopeContext,
    *,
    count: int = 2,
    asset_checksums: list[str] | None = None,
    output_versions: list[dict[str, str] | None] | None = None,
    pattern_version_ids: list[str | None] | None = None,
) -> dict[str, list[str]]:
    """Insert only canonical Asset rows; Gallery rows go through Core."""

    suffix = opaque_id("cmp").split("_", 1)[1]
    asset_ids = [f"ast_cmp_reg_{suffix}_{index:02d}" for index in range(1, count + 1)]
    gallery_ids = [f"gal_cmp_reg_{suffix}_{index:02d}" for index in range(1, count + 1)]
    checksums = asset_checksums or [hashlib.sha256(f"compare-regression:{suffix}:{index}".encode()).hexdigest() for index in range(1, count + 1)]
    if len(checksums) != count:
        raise ValueError("asset checksum count does not match gallery count")
    output_versions = output_versions or [None] * count
    pattern_version_ids = pattern_version_ids or [None] * count
    async with factory() as session:
        for index, (asset_id, checksum) in enumerate(zip(asset_ids, checksums), start=1):
            session.add(
                models.Asset(
                    id=asset_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum=checksum,
                    mime_type="image/png",
                    byte_size=1,
                    storage_key=f"compare-regressions/{asset_id}",
                    state="ready",
                    source="upload",
                    metadata_json={},
                    provenance_json={},
                )
            )
        await session.commit()

    store = PostgresCoreStore(factory, InMemoryRunQueue())
    rows: list[GalleryItem] = []
    for index, (gallery_id, asset_id, checksum) in enumerate(zip(gallery_ids, asset_ids, checksums), start=1):
        output = output_versions[index - 1]
        rows.append(
            GalleryItem(
                gallery_id=gallery_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or "",
                asset_id=asset_id,
                output_version_id=output.get("output_version_id") if output else None,
                run_id=output.get("run_id") if output else None,
                pattern_version_id=pattern_version_ids[index - 1],
                kind="final",
                # Gallery checksum may be the semantic OutputVersion checksum;
                # for plain Assets it is the CAS checksum.
                checksum=output.get("output_checksum", checksum) if output else checksum,
                created_at=datetime(2026, 9, 2, 0, 0, index, tzinfo=UTC),
            )
        )
    for row in rows:
        await store.record_gallery_item(scope, row)
    return {
        "asset_ids": asset_ids,
        "gallery_ids": gallery_ids,
        "asset_checksums": checksums,
    }


async def _cleanup_compare_fixture(
    factory: async_sessionmaker[Any],
    scope: ScopeContext,
    *,
    compare_ids: list[str] | None = None,
    gallery_ids: list[str] | None = None,
    asset_ids: list[str] | None = None,
    evaluation_ids: list[str] | None = None,
    receipt_ids: list[str] | None = None,
    output_version_ids: list[str] | None = None,
    output_ids: list[str] | None = None,
    run_ids: list[str] | None = None,
    idempotency_ids: list[str] | None = None,
    manifest_ids: list[str] | None = None,
    pattern_version_ids: list[str] | None = None,
    pattern_ids: list[str] | None = None,
) -> None:
    compare_ids = [value for value in (compare_ids or []) if value]
    gallery_ids = [value for value in (gallery_ids or []) if value]
    asset_ids = [value for value in (asset_ids or []) if value]
    evaluation_ids = [value for value in (evaluation_ids or []) if value]
    receipt_ids = [value for value in (receipt_ids or []) if value]
    output_version_ids = [value for value in (output_version_ids or []) if value]
    output_ids = [value for value in (output_ids or []) if value]
    run_ids = [value for value in (run_ids or []) if value]
    idempotency_ids = [value for value in (idempotency_ids or []) if value]
    manifest_ids = [value for value in (manifest_ids or []) if value]
    pattern_version_ids = [value for value in (pattern_version_ids or []) if value]
    pattern_ids = [value for value in (pattern_ids or []) if value]
    async with factory() as session:
        if evaluation_ids or compare_ids:
            predicate = models.EvaluationRecord.workspace_id == scope.workspace_id
            predicate &= models.EvaluationRecord.project_id == scope.project_id
            if evaluation_ids:
                predicate &= models.EvaluationRecord.id.in_(evaluation_ids)
            else:
                predicate &= models.EvaluationRecord.compare_id.in_(compare_ids)
            await session.execute(delete(models.EvaluationRecord).where(predicate))
        if receipt_ids or compare_ids:
            predicate = models.CompareWinnerReceiptRecord.workspace_id == scope.workspace_id
            predicate &= models.CompareWinnerReceiptRecord.project_id == scope.project_id
            if receipt_ids:
                predicate &= models.CompareWinnerReceiptRecord.id.in_(receipt_ids)
            else:
                predicate &= models.CompareWinnerReceiptRecord.compare_id.in_(compare_ids)
            await session.execute(delete(models.CompareWinnerReceiptRecord).where(predicate))
        if compare_ids:
            await session.execute(
                delete(models.ComparisonSourceSnapshotRecord).where(
                    models.ComparisonSourceSnapshotRecord.workspace_id == scope.workspace_id,
                    models.ComparisonSourceSnapshotRecord.project_id == scope.project_id,
                    models.ComparisonSourceSnapshotRecord.compare_id.in_(compare_ids),
                )
            )
            await session.execute(
                delete(models.ComparisonSetRecord).where(
                    models.ComparisonSetRecord.workspace_id == scope.workspace_id,
                    models.ComparisonSetRecord.project_id == scope.project_id,
                    models.ComparisonSetRecord.id.in_(compare_ids),
                )
            )
        if gallery_ids:
            await session.execute(
                delete(models.GalleryItemRecord).where(
                    models.GalleryItemRecord.workspace_id == scope.workspace_id,
                    models.GalleryItemRecord.project_id == scope.project_id,
                    models.GalleryItemRecord.id.in_(gallery_ids),
                )
            )
        if output_version_ids:
            await session.execute(
                delete(models.OutputVersion).where(
                    models.OutputVersion.workspace_id == scope.workspace_id,
                    models.OutputVersion.project_id == scope.project_id,
                    models.OutputVersion.id.in_(output_version_ids),
                )
            )
        if output_ids:
            await session.execute(
                delete(models.Output).where(
                    models.Output.workspace_id == scope.workspace_id,
                    models.Output.project_id == scope.project_id,
                    models.Output.id.in_(output_ids),
                )
            )
        if manifest_ids:
            # Outputs and OutputVersions reference the manifest; remove it
            # only after those child rows have been removed.
            if run_ids:
                await session.execute(
                    update(models.Run)
                    .where(
                        models.Run.workspace_id == scope.workspace_id,
                        models.Run.project_id == scope.project_id,
                        models.Run.id.in_(run_ids),
                    )
                    .values(manifest_id=None)
                )
            await session.execute(
                delete(models.ExecutionManifest).where(
                    models.ExecutionManifest.workspace_id == scope.workspace_id,
                    models.ExecutionManifest.project_id == scope.project_id,
                    models.ExecutionManifest.id.in_(manifest_ids),
                )
            )
        if run_ids:
            await session.execute(
                delete(models.Run).where(
                    models.Run.workspace_id == scope.workspace_id,
                    models.Run.project_id == scope.project_id,
                    models.Run.id.in_(run_ids),
                )
            )
        # ``Run.idempotency_id`` is a RESTRICT FK to the generic receipt.  It
        # is safe to remove the receipt after its Run has been removed.
        if idempotency_ids:
            await session.execute(
                delete(models.IdempotencyKey).where(
                    models.IdempotencyKey.workspace_id == scope.workspace_id,
                    models.IdempotencyKey.project_id == scope.project_id,
                    models.IdempotencyKey.id.in_(idempotency_ids),
                )
            )
        if pattern_ids:
            # Break the Pattern -> latest PatternVersion pointer before the
            # immutable version row is removed (the FK is RESTRICT).
            await session.execute(
                update(models.PatternRecord)
                .where(
                    models.PatternRecord.workspace_id == scope.workspace_id,
                    models.PatternRecord.project_id == scope.project_id,
                    models.PatternRecord.id.in_(pattern_ids),
                )
                .values(latest_version_id=None)
            )
        if pattern_version_ids:
            await session.execute(
                delete(models.PatternVersionRecord).where(
                    models.PatternVersionRecord.workspace_id == scope.workspace_id,
                    models.PatternVersionRecord.project_id == scope.project_id,
                    models.PatternVersionRecord.id.in_(pattern_version_ids),
                )
            )
        if pattern_ids:
            await session.execute(
                delete(models.PatternRecord).where(
                    models.PatternRecord.workspace_id == scope.workspace_id,
                    models.PatternRecord.project_id == scope.project_id,
                    models.PatternRecord.id.in_(pattern_ids),
                )
            )
        if asset_ids:
            await session.execute(
                delete(models.Asset).where(
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                    models.Asset.id.in_(asset_ids),
                )
            )
        await session.commit()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_compare_create_idempotency_replays_and_conflicts_after_restart() -> None:
    """Create idempotency is durable and body-bound across a fresh process."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    try:
        fixture = await _seed_gallery(factory, scope)
        payload = {
            "gallery_ids": fixture["gallery_ids"],
            "group_by": "pattern",
            "idempotency_key": f"cmp-create-replay-{opaque_id('key').split('_', 1)[1]}",
        }
        first_store = PostgresCoreStore(factory, InMemoryRunQueue())
        first = await first_store.create_compare(scope, payload)
        compare_ids.append(_compare_id(first))

        # New Core state must use the durable create receipt rather than its
        # empty process-local idempotency dictionary.
        restarted = PostgresCoreStore(factory, InMemoryRunQueue())
        replay = await restarted.create_compare(scope, payload)
        compare_ids.append(_compare_id(replay))
        assert _compare_id(replay) == _compare_id(first)
        assert _field(replay, "idempotency_key") == payload["idempotency_key"]

        with pytest.raises(IdempotencyConflict):
            await restarted.create_compare(
                scope,
                {
                    **payload,
                    "gallery_ids": list(reversed(fixture["gallery_ids"])),
                },
            )
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=list(set(compare_ids)),
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
            )
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_compare_create_replays_after_source_mutation() -> None:
    """A response-loss retry returns the immutable Compare after source trashing."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    try:
        fixture = await _seed_gallery(factory, scope)
        payload = {
            "gallery_ids": fixture["gallery_ids"],
            "group_by": "pattern",
            "idempotency_key": f"cmp-create-mutation-{opaque_id('key').split('_', 1)[1]}",
        }
        first = await PostgresCoreStore(factory, InMemoryRunQueue()).create_compare(scope, payload)
        compare_ids.append(_compare_id(first))
        async with factory() as session:
            await session.execute(
                update(models.Asset)
                .where(
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                    models.Asset.id == fixture["asset_ids"][0],
                )
                .values(state="trashed")
            )
            await session.commit()

        restarted = PostgresCoreStore(factory, InMemoryRunQueue())
        replay = await restarted.create_compare(scope, payload)
        compare_ids.append(_compare_id(replay))
        assert _compare_id(replay) == _compare_id(first)
        assert _checksum(replay) == _checksum(first)
        with pytest.raises(IdempotencyConflict):
            await restarted.create_compare(scope, {**payload, "group_by": "seed"})
        with pytest.raises(IdempotencyConflict):
            await restarted.create_compare(scope, {**payload, "gallery_ids": list(reversed(fixture["gallery_ids"]))})
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=list(set(compare_ids)),
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
            )
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_same_raw_idempotency_key_is_isolated_by_principal() -> None:
    """Two principals may reuse a raw key without cross-tenant replay."""

    engine, factory, scope_a = await _open_pg()
    scope_b = await _second_scope(factory, scope_a)
    if scope_b is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL project has no second writable principal")
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    receipt_ids: list[str] = []
    evaluation_ids: list[str] = []
    try:
        fixture = await _seed_gallery(factory, scope_a)
        create_key = f"cmp-principal-isolation-{opaque_id('key').split('_', 1)[1]}"
        winner_key = f"cmp-principal-winner-isolation-{opaque_id('key').split('_', 1)[1]}"
        store_a = PostgresCoreStore(factory, InMemoryRunQueue())
        store_b = PostgresCoreStore(factory, InMemoryRunQueue())
        payload = {"gallery_ids": fixture["gallery_ids"], "group_by": "pattern", "idempotency_key": create_key}
        compare_a = await store_a.create_compare(scope_a, payload)
        compare_b = await store_b.create_compare(scope_b, payload)
        compare_ids.extend((_compare_id(compare_a), _compare_id(compare_b)))
        assert _compare_id(compare_a) != _compare_id(compare_b)

        checksum = _checksum(compare_a)
        receipt_a = await store_a.commit_compare_winner(
            scope_a,
            _compare_id(compare_a),
            {"gallery_id": fixture["gallery_ids"][0], "expected_comparison_checksum": checksum, "idempotency_key": winner_key},
        )
        receipt_b = await store_b.commit_compare_winner(
            scope_b,
            # The second principal intentionally writes the first principal's
            # comparison: the raw winner key is the same, but the evaluator
            # principal is different and must not replay/conflict across the
            # security boundary.
            _compare_id(compare_a),
            {"gallery_id": fixture["gallery_ids"][1], "expected_comparison_checksum": checksum, "idempotency_key": winner_key},
        )
        receipt_ids.extend((str(_field(receipt_a, "receipt_id")), str(_field(receipt_b, "receipt_id"))))
        evaluation_ids.extend((str(_field(receipt_a, "evaluation_id")), str(_field(receipt_b, "evaluation_id"))))
        assert _field(receipt_a, "receipt_id") != _field(receipt_b, "receipt_id")
        assert _field(receipt_a, "evaluator_principal_id") == scope_a.principal_id
        assert _field(receipt_b, "evaluator_principal_id") == scope_b.principal_id
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope_a,
                compare_ids=list(set(compare_ids)),
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
                receipt_ids=list(set(receipt_ids)),
                evaluation_ids=list(set(evaluation_ids)),
            )
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_winner_same_key_changed_decision_body_is_a_conflict() -> None:
    """Winner idempotency covers decision metadata, not only membership."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    receipt_ids: list[str] = []
    evaluation_ids: list[str] = []
    try:
        fixture = await _seed_gallery(factory, scope)
        store = PostgresCoreStore(factory, InMemoryRunQueue())
        compare = await store.create_compare(
            scope,
            {
                "gallery_ids": fixture["gallery_ids"],
                "group_by": "pattern",
                "idempotency_key": f"cmp-winner-body-{opaque_id('key').split('_', 1)[1]}",
            },
        )
        compare_ids.append(_compare_id(compare))
        raw_key = f"cmp-winner-request-{opaque_id('key').split('_', 1)[1]}"
        winner_payload = {
            "gallery_id": fixture["gallery_ids"][0],
            "expected_comparison_checksum": _checksum(compare),
            "idempotency_key": raw_key,
            "decision": "Good",
            "notes": "first durable decision",
            "dimensions": {"identity": 0.9},
            "reason": "stable",
        }
        receipt = await store.commit_compare_winner(scope, _compare_id(compare), winner_payload)
        receipt_ids.append(str(_field(receipt, "receipt_id")))
        evaluation_ids.append(str(_field(receipt, "evaluation_id")))

        # A response-loss retry with the same principal/key/body must replay
        # the immutable receipt before touching mutable source rows.  This is
        # intentionally exercised after a backing Asset mutation.
        async with factory() as session:
            await session.execute(
                update(models.Asset)
                .where(
                    models.Asset.id == fixture["asset_ids"][0],
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                )
                .values(checksum=hashlib.sha256(f"compare-winner-replay-mutation:{fixture['asset_ids'][0]}".encode()).hexdigest())
            )
            await session.commit()
        replay = await PostgresCoreStore(factory, InMemoryRunQueue()).commit_compare_winner(
            scope,
            _compare_id(compare),
            winner_payload,
        )
        assert _field(replay, "receipt_id") == _field(receipt, "receipt_id")
        with pytest.raises(IdempotencyConflict):
            await PostgresCoreStore(factory, InMemoryRunQueue()).commit_compare_winner(
                scope,
                _compare_id(compare),
                {**winner_payload, "notes": "changed after response loss"},
            )
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=compare_ids,
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
                receipt_ids=receipt_ids,
                evaluation_ids=evaluation_ids,
            )
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_concurrent_winners_allocate_distinct_decision_sequences() -> None:
    """Concurrent winner requests remain append-only and sequence-unique."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    receipt_ids: list[str] = []
    evaluation_ids: list[str] = []
    try:
        fixture = await _seed_gallery(factory, scope, count=3)
        setup_store = PostgresCoreStore(factory, InMemoryRunQueue())
        compare = await setup_store.create_compare(
            scope,
            {
                "gallery_ids": fixture["gallery_ids"],
                "group_by": "pattern",
                "idempotency_key": f"cmp-concurrent-{opaque_id('key').split('_', 1)[1]}",
            },
        )
        compare_id = _compare_id(compare)
        compare_ids.append(compare_id)
        checksum = _checksum(compare)
        store_a = PostgresCoreStore(factory, InMemoryRunQueue())
        store_b = PostgresCoreStore(factory, InMemoryRunQueue())
        results = await asyncio.gather(
            store_a.commit_compare_winner(
                scope,
                compare_id,
                {
                    "gallery_id": fixture["gallery_ids"][0],
                    "expected_comparison_checksum": checksum,
                    "idempotency_key": f"cmp-concurrent-a-{opaque_id('key').split('_', 1)[1]}",
                },
            ),
            store_b.commit_compare_winner(
                scope,
                compare_id,
                {
                    "gallery_id": fixture["gallery_ids"][1],
                    "expected_comparison_checksum": checksum,
                    "idempotency_key": f"cmp-concurrent-b-{opaque_id('key').split('_', 1)[1]}",
                },
            ),
            return_exceptions=True,
        )
        errors = [item for item in results if isinstance(item, BaseException)]
        if errors:
            raise AssertionError(f"concurrent winner requests failed: {errors!r}")
        sequences = sorted(int(_field(item, "decision_sequence")) for item in results)
        assert sequences == [1, 2]
        for item in results:
            receipt_id = _field(item, "receipt_id")
            evaluation_id = _field(item, "evaluation_id")
            if isinstance(receipt_id, str):
                receipt_ids.append(receipt_id)
            if isinstance(evaluation_id, str):
                evaluation_ids.append(evaluation_id)
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=compare_ids,
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
                receipt_ids=list(set(receipt_ids)),
                evaluation_ids=list(set(evaluation_ids)),
            )
        await engine.dispose()


async def _seed_output_version_fixture(
    factory: async_sessionmaker[Any], scope: ScopeContext
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Create one OutputVersion whose semantic checksum differs from CAS."""

    suffix = opaque_id("cmp").split("_", 1)[1]
    asset_ids = [f"ast_cmp_outv_{suffix}_01", f"ast_cmp_outv_{suffix}_02"]
    gallery_ids = [f"gal_cmp_outv_{suffix}_01", f"gal_cmp_outv_{suffix}_02"]
    output_id = f"out_cmp_outv_{suffix}_01"
    output_version_id = f"outv_cmp_outv_{suffix}_01"
    run_id = f"run_cmp_outv_{suffix}_01"
    manifest_id = f"man_cmp_outv_{suffix}_01"
    idem_id = f"idem_cmp_outv_{suffix}_01"
    semantic_checksum = hashlib.sha256(f"compare-output-semantic:{suffix}".encode()).hexdigest()
    cas_checksum = hashlib.sha256(f"compare-output-cas:{suffix}".encode()).hexdigest()
    plain_checksum = hashlib.sha256(f"compare-output-plain:{suffix}".encode()).hexdigest()

    async with factory() as session:
        session.add(
            models.IdempotencyKey(
                id=idem_id,
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                key=f"compare-output-version-{suffix}",
                request_digest="1" * 64,
                purpose="image_prompt",
                response_json={},
            )
        )
        session.add(
            models.Asset(
                id=asset_ids[0],
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                checksum=cas_checksum,
                mime_type="image/png",
                byte_size=1,
                storage_key=f"compare-regressions/{asset_ids[0]}",
                state="ready",
                source="upload",
                metadata_json={},
                provenance_json={},
            )
        )
        session.add(
            models.Asset(
                id=asset_ids[1],
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                checksum=plain_checksum,
                mime_type="image/png",
                byte_size=1,
                storage_key=f"compare-regressions/{asset_ids[1]}",
                state="ready",
                source="upload",
                metadata_json={},
                provenance_json={},
            )
        )
        # A remote manifest avoids requiring a workflow registry row merely to
        # exercise immutable OutputVersion source resolution.
        session.add(
            models.Run(
                id=run_id,
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                idempotency_key=f"compare-output-run-{suffix}",
                request_digest="2" * 64,
                request_json={},
                status="queued",
                attempt=1,
                output_pending=False,
                idempotency_id=idem_id,
            )
        )
        # Composite manifest/run FKs are not always inferred by SQLAlchemy's
        # unit-of-work sorter; flush the parent explicitly before children.
        await session.flush()
        session.add(
            models.ExecutionManifest(
                id=manifest_id,
                run_id=run_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                executor_kind="remote_image",
                provider_id="compare-regression-provider",
                model_id="compare-regression-model",
                manifest_json={"acceptance": "compare-output-version"},
                immutable=True,
            )
        )
        session.add(
            models.Output(
                id=output_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                asset_id=asset_ids[0],
                run_id=run_id,
                manifest_id=manifest_id,
                checksum=cas_checksum,
                winner=False,
            )
        )
        session.add(
            models.OutputVersion(
                id=output_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                output_id=output_id,
                version=1,
                asset_id=asset_ids[0],
                run_id=run_id,
                manifest_id=manifest_id,
                checksum=semantic_checksum,
                provenance_json={"acceptance": "compare-output-version"},
                immutable=True,
            )
        )
        await session.flush()
        await session.execute(
            update(models.Run)
            .where(
                models.Run.id == run_id,
                models.Run.workspace_id == scope.workspace_id,
                models.Run.project_id == scope.project_id,
            )
            .values(manifest_id=manifest_id)
        )
        await session.commit()

    store = PostgresCoreStore(factory, InMemoryRunQueue())
    await store.record_gallery_item(
        scope,
        GalleryItem(
            gallery_id=gallery_ids[0],
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            asset_id=asset_ids[0],
            output_version_id=output_version_id,
            run_id=run_id,
            kind="final",
            checksum=semantic_checksum,
            created_at=datetime(2026, 9, 2, 0, 0, 1, tzinfo=UTC),
        ),
    )
    await store.record_gallery_item(
        scope,
        GalleryItem(
            gallery_id=gallery_ids[1],
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            asset_id=asset_ids[1],
            kind="final",
            checksum=plain_checksum,
            created_at=datetime(2026, 9, 2, 0, 0, 2, tzinfo=UTC),
        ),
    )
    fixture = {"asset_ids": asset_ids, "gallery_ids": gallery_ids}
    resources = {
        "output_id": output_id,
        "output_version_id": output_version_id,
        "run_id": run_id,
        "manifest_id": manifest_id,
        "idempotency_id": idem_id,
        "semantic_checksum": semantic_checksum,
        "cas_checksum": cas_checksum,
        "plain_checksum": plain_checksum,
    }
    return fixture, resources


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_output_version_semantic_checksum_may_differ_from_backing_asset() -> None:
    """OutputVersion and CAS checksums are separate immutable facts."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    resources: dict[str, str] | None = None
    compare_ids: list[str] = []
    try:
        fixture, resources = await _seed_output_version_fixture(factory, scope)
        store = PostgresCoreStore(factory, InMemoryRunQueue())
        compare = await store.create_compare(
            scope,
            {"gallery_ids": fixture["gallery_ids"], "group_by": "pattern", "idempotency_key": f"cmp-outv-{opaque_id('key').split('_', 1)[1]}"},
        )
        compare_ids.append(_compare_id(compare))
        snapshots = list(_field(compare, "source_snapshots") or ())
        output_snapshot = snapshots[0]
        assert _field(output_snapshot, "source_type") == "output_version"
        assert _field(output_snapshot, "checksum") == resources["semantic_checksum"]
        assert _field(output_snapshot, "backing_asset_checksum") == resources["cas_checksum"]
        assert _field(output_snapshot, "checksum") != _field(output_snapshot, "backing_asset_checksum")

        # A mutation after Compare start must be caught by the source fence,
        # even though the backing Asset itself did not change.
        async with factory() as session:
            await session.execute(
                update(models.OutputVersion)
                .where(
                    models.OutputVersion.id == resources["output_version_id"],
                    models.OutputVersion.workspace_id == scope.workspace_id,
                    models.OutputVersion.project_id == scope.project_id,
                )
                .values(checksum="d" * 64)
            )
            await session.commit()
        with pytest.raises((CoreNotFound, DomainError, ValueError)):
            await store.commit_compare_winner(
                scope,
                _compare_id(compare),
                {
                    "gallery_id": fixture["gallery_ids"][0],
                    "expected_comparison_checksum": _checksum(compare),
                    "idempotency_key": f"cmp-outv-stale-{opaque_id('key').split('_', 1)[1]}",
                },
            )
    finally:
        if fixture is not None and resources is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=compare_ids,
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
                output_version_ids=[resources["output_version_id"]],
                output_ids=[resources["output_id"]],
                run_ids=[resources["run_id"]],
                idempotency_ids=[resources["idempotency_id"]],
                manifest_ids=[resources["manifest_id"]],
            )
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_pipeline_intermediate_snapshot_keeps_output_and_stage_lineage() -> None:
    """Pipeline intermediate intent pins both output ID and stage run ID."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    pipeline_ids: list[str] = []
    try:
        # Build a valid pipeline aggregate in the in-memory domain, then
        # persist that exact typed aggregate through the PostgreSQL repository.
        pattern_id = opaque_id("ptv")
        identity_id = opaque_id("idv")
        pattern_checksum = hashlib.sha256(f"compare-pipeline-pattern:{pattern_id}".encode()).hexdigest()
        identity_checksum = hashlib.sha256(f"compare-pipeline-identity:{identity_id}".encode()).hexdigest()
        fake = InMemoryPipelineStore()
        await fake.register_source(scope, "pattern", pattern_id, pattern_checksum)
        await fake.register_source(scope, "identity", identity_id, identity_checksum)
        plan = await fake.create_pipeline(
            scope,
            {"pattern_ref": {"ref_type": "pattern", "ref_id": pattern_id, "checksum": pattern_checksum}},
            idempotency_key=f"cmp-pipeline-plan-{opaque_id('key').split('_', 1)[1]}",
        )
        run = await fake.create_run(
            scope,
            plan.pipeline_id,
            identity_ref={"ref_type": "identity", "ref_id": identity_id, "checksum": identity_checksum},
            idempotency_key=f"cmp-pipeline-run-{opaque_id('key').split('_', 1)[1]}",
            execute=False,
        )
        stage = next(item for item in run.stage_runs if item.stage_index == 1)
        worker_id = opaque_id("wrk")
        claimed = await fake.claim_stage(scope.model_copy(update={"role": MembershipRole.WORKER}), stage.stage_run_id, worker_id)
        output, manifest = fake._make_output(scope, run, claimed)
        completed = await fake.complete_stage(
            scope.model_copy(update={"role": MembershipRole.WORKER}),
            claimed.stage_run_id,
            worker_id,
            claimed.fencing_token,
            output=output,
            execution_manifest=manifest.execution_manifest,
        )
        # The Compare stage fence requires a succeeded pipeline aggregate.  A
        # single intermediate completion leaves later stages queued in the
        # fake, so mark only the aggregate status as succeeded for this
        # isolated source-lineage fixture.
        run = run.model_copy(update={"status": "succeeded"})
        fake.runs[next(key for key in fake.runs if key[1] == run.pipeline_run_id)] = run
        # Persist the generated pipeline aggregate in dependency order.  The
        # production repository normally reaches these rows through separate
        # plan/run/stage transactions; keeping explicit flushes here avoids
        # relying on SQLAlchemy's composite-FK sorter in a test fixture.
        async with factory() as session:
            session.add(
                models.PipelinePlanRecord(
                    id=plan.pipeline_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    pattern_ref_json=plan.pattern_ref.model_dump(mode="json"),
                    stage_contracts_json=[item.model_dump(mode="json") for item in plan.stage_contracts],
                    plan_json=plan.model_dump(mode="json"),
                    idempotency_key=plan.idempotency_key,
                    plan_checksum=plan.plan_checksum,
                )
            )
            await session.flush()
            session.add(
                models.PipelineRunRecord(
                    id=run.pipeline_run_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    pipeline_id=plan.pipeline_id,
                    run_id=run.run_id,
                    parent_run_id=run.parent_run_id,
                    status=run.status,
                    request_checksum=run.request_checksum,
                    idempotency_key=run.idempotency_key,
                    identity_ref_json=run.identity_ref.model_dump(mode="json"),
                    run_json=run.model_dump(mode="json"),
                )
            )
            await session.flush()
            for stage_row in run.stage_runs:
                session.add(
                    models.PipelineStageRunRecord(
                        id=stage_row.stage_run_id,
                        principal_id=scope.principal_id,
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id,
                        pipeline_run_id=run.pipeline_run_id,
                        stage_index=stage_row.stage_index,
                        status=stage_row.status,
                        stage_json=stage_row.model_dump(mode="json"),
                        fencing_token=stage_row.fencing_token,
                        lease_owner=stage_row.lease_owner,
                        lease_expires_at=stage_row.lease_expires_at,
                    )
                )
            await session.flush()
            for stage_row in run.stage_runs:
                if stage_row.manifest is not None:
                    manifest_row = stage_row.manifest
                    session.add(
                        models.PipelineManifestRecord(
                            id=manifest_row.manifest_id,
                            principal_id=scope.principal_id,
                            workspace_id=scope.workspace_id,
                            project_id=scope.project_id,
                            pipeline_run_id=run.pipeline_run_id,
                            stage_run_id=stage_row.stage_run_id,
                            manifest_checksum=manifest_row.manifest_checksum,
                            parent_manifest_id=manifest_row.parent_manifest_id,
                            manifest_json=manifest_row.model_dump(mode="json"),
                        )
                    )
                    for output_row in stage_row.output_refs:
                        session.add(
                            models.PipelineOutputRecord(
                                id=output_row.output_id,
                                principal_id=scope.principal_id,
                                workspace_id=scope.workspace_id,
                                project_id=scope.project_id,
                                pipeline_run_id=run.pipeline_run_id,
                                stage_run_id=stage_row.stage_run_id,
                                manifest_id=output_row.manifest_id,
                                asset_id=output_row.asset_id,
                                checksum=output_row.checksum,
                                output_json=output_row.model_dump(mode="json"),
                                pinned=output_row.pinned,
                            )
                        )
            await session.commit()
        pipeline_ids.extend((plan.pipeline_id, run.pipeline_run_id))

        # Core Gallery projection points at the pipeline output Asset.  A
        # direct pipeline_output intent must resolve this projection without
        # letting the browser provide checksums or lineage fields.
        fixture = await _seed_gallery(
            factory,
            scope,
            # Keep the temporary gallery Assets on distinct checksums; the
            # Pipeline output Asset is inserted separately below and the
            # scoped Asset checksum constraint forbids duplicates.
            asset_checksums=[
                hashlib.sha256(f"compare-pipeline-gallery:{output.asset_id}:1".encode()).hexdigest(),
                hashlib.sha256(f"compare-pipeline-gallery:{output.asset_id}:2".encode()).hexdigest(),
            ],
            output_versions=[None, None],
        )
        # PipelineOutputRecord intentionally has only an opaque asset ID.  A
        # Core Asset projection is required before the Gallery composite FK
        # can be retargeted to that immutable output asset.
        async with factory() as session:
            session.add(
                models.Asset(
                    id=output.asset_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum=output.checksum,
                    mime_type="image/png",
                    byte_size=1,
                    storage_key=f"compare-regressions/{output.asset_id}",
                    state="ready",
                    source="pipeline",
                    metadata_json={},
                    provenance_json={},
                )
            )
            await session.commit()
        # Replace the first Gallery's generated Asset with the persisted
        # pipeline output Asset so pipeline_output -> Gallery lookup is exact.
        async with factory() as session:
            await session.execute(
                update(models.GalleryItemRecord)
                .where(
                    models.GalleryItemRecord.id == fixture["gallery_ids"][0],
                    models.GalleryItemRecord.workspace_id == scope.workspace_id,
                    models.GalleryItemRecord.project_id == scope.project_id,
                )
                .values(asset_id=output.asset_id, checksum=output.checksum)
            )
            await session.commit()
        # The pipeline root's run_id is a separate opaque lineage key from the
        # PipelineRunRecord id.  Materialise a minimal Core Run row so the
        # winner fence can lock and verify that exact root lineage.
        core_idem_id = opaque_id("idem")
        core_key = f"compare-pipeline-core-run-{opaque_id('key').split('_', 1)[1]}"
        async with factory() as session:
            session.add(
                models.IdempotencyKey(
                    id=core_idem_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    key=core_key,
                    request_digest="5" * 64,
                    purpose="image_prompt",
                    response_json={},
                )
            )
            session.add(
                models.Run(
                    id=run.run_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    idempotency_key=core_key,
                    request_digest="6" * 64,
                    request_json={},
                    status="succeeded",
                    attempt=1,
                    output_pending=False,
                    idempotency_id=core_idem_id,
                )
            )
            await session.commit()
        async with factory() as session:
            await session.execute(
                update(models.GalleryItemRecord)
                .where(
                    models.GalleryItemRecord.id == fixture["gallery_ids"][0],
                    models.GalleryItemRecord.workspace_id == scope.workspace_id,
                    models.GalleryItemRecord.project_id == scope.project_id,
                )
                .values(run_id=run.run_id)
            )
            await session.commit()
        core = PostgresCoreStore(factory, InMemoryRunQueue())
        core.pipeline_store = PostgresPipelineStore(factory)
        compare = await core.create_compare(
            scope,
            {
                "sources": [
                    # Core's internal canonical intent is the stage; the
                    # persisted snapshot must carry the exact intermediate
                    # PipelineOutput id as well as this stage_run id.
                    {"source_type": "stage", "source_id": completed.stage_run_id},
                    {"source_type": "gallery", "source_id": fixture["gallery_ids"][1]},
                ],
                "group_by": "stage",
            },
        )
        compare_ids.append(_compare_id(compare))
        snapshots = list(_field(compare, "source_snapshots") or ())
        first_snapshot = snapshots[0]
        assert _field(first_snapshot, "pipeline_output_id") == output.output_id
        assert _field(first_snapshot, "stage_id") == completed.stage_run_id
        assert _field(first_snapshot, "run_id") == run.run_id
        assert _field(first_snapshot, "stage_index") == completed.stage_index

        # Once the comparison has been opened, a worker may still mutate the
        # stage (for example by quarantine/retry).  Winner commit must resolve
        # that stage/output lineage again rather than trusting the old
        # Gallery projection.
        async with factory() as session:
            await session.execute(
                update(models.PipelineStageRunRecord)
                .where(
                    models.PipelineStageRunRecord.id == completed.stage_run_id,
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                )
                .values(status="failed")
            )
            await session.commit()
        with pytest.raises((CoreNotFound, DomainError, ValueError)):
            await core.commit_compare_winner(
                scope,
                _compare_id(compare),
                {
                    "gallery_id": fixture["gallery_ids"][0],
                    "expected_comparison_checksum": _checksum(compare),
                    "idempotency_key": f"cmp-pipeline-stage-stale-{opaque_id('key').split('_', 1)[1]}",
                },
            )
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=compare_ids,
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"] + ([output.asset_id] if "output" in locals() else []),
            )
        # Pipeline rows have no Compare FK but are scoped and generated; clean
        # them best-effort in dependency order so a failed assertion still
        # leaves the acceptance DB reusable.
        if pipeline_ids:
            async with factory() as session:
                await session.execute(delete(models.PipelineOutputRecord).where(models.PipelineOutputRecord.pipeline_run_id.in_(pipeline_ids), models.PipelineOutputRecord.workspace_id == scope.workspace_id, models.PipelineOutputRecord.project_id == scope.project_id))
                await session.execute(delete(models.PipelineManifestRecord).where(models.PipelineManifestRecord.pipeline_run_id.in_(pipeline_ids), models.PipelineManifestRecord.workspace_id == scope.workspace_id, models.PipelineManifestRecord.project_id == scope.project_id))
                await session.execute(delete(models.PipelineStageRunRecord).where(models.PipelineStageRunRecord.pipeline_run_id.in_(pipeline_ids), models.PipelineStageRunRecord.workspace_id == scope.workspace_id, models.PipelineStageRunRecord.project_id == scope.project_id))
                await session.execute(delete(models.PipelineRunRecord).where(models.PipelineRunRecord.id.in_(pipeline_ids), models.PipelineRunRecord.workspace_id == scope.workspace_id, models.PipelineRunRecord.project_id == scope.project_id))
                await session.execute(delete(models.PipelinePlanRecord).where(models.PipelinePlanRecord.id.in_(pipeline_ids), models.PipelinePlanRecord.workspace_id == scope.workspace_id, models.PipelinePlanRecord.project_id == scope.project_id))
                await session.execute(delete(models.PipelineSourceRecord).where(models.PipelineSourceRecord.workspace_id == scope.workspace_id, models.PipelineSourceRecord.project_id == scope.project_id, models.PipelineSourceRecord.ref_id.in_((pattern_id, identity_id))))
                if "core_idem_id" in locals():
                    await session.execute(delete(models.Run).where(models.Run.id == run.run_id, models.Run.workspace_id == scope.workspace_id, models.Run.project_id == scope.project_id))
                    await session.execute(delete(models.IdempotencyKey).where(models.IdempotencyKey.id == core_idem_id, models.IdempotencyKey.workspace_id == scope.workspace_id, models.IdempotencyKey.project_id == scope.project_id))
                await session.commit()
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_pattern_version_mutation_after_compare_start_is_rejected() -> None:
    """Compare pins PatternVersion semantics, not only a Gallery Asset."""

    engine, factory, scope = await _open_pg()
    fixture: dict[str, list[str]] | None = None
    compare_ids: list[str] = []
    pattern_id = opaque_id("pat")
    pattern_version_id = opaque_id("ptv")
    try:
        from generation_studio.domain import (
            PatternVersion,
            pattern_version_reference_checksum,
        )

        version = PatternVersion(
            version_id=pattern_version_id,
            pattern_id=pattern_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            version=1,
            pose="front",
            composition="stable",
        )
        pattern_checksum = pattern_version_reference_checksum(version)
        async with factory() as session:
            session.add(
                models.PatternRecord(
                    id=pattern_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    label="Compare regression pattern",
                    status="draft",
                )
            )
            session.add(
                models.PatternVersionRecord(
                    id=pattern_version_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    pattern_id=pattern_id,
                    version=1,
                    definition_json=version.model_dump(mode="json"),
                    source_type=None,
                    source_asset_id=None,
                    source_output_version_id=None,
                    checksum=pattern_checksum,
                    status="draft",
                    immutable=True,
                )
            )
            await session.flush()
            await session.execute(
                update(models.PatternRecord)
                .where(
                    models.PatternRecord.id == pattern_id,
                    models.PatternRecord.workspace_id == scope.workspace_id,
                    models.PatternRecord.project_id == scope.project_id,
                )
                .values(latest_version_id=pattern_version_id)
            )
            await session.commit()

        fixture = await _seed_gallery(
            factory,
            scope,
            # For a direct PatternVersion intent the Gallery checksum is the
            # semantic pattern pin (there is no pattern backing Asset).
            asset_checksums=[
                pattern_checksum,
                hashlib.sha256(f"compare-pattern-gallery:{pattern_version_id}:2".encode()).hexdigest(),
            ],
            pattern_version_ids=[pattern_version_id, None],
        )
        store = PostgresCoreStore(factory, InMemoryRunQueue())
        compare = await store.create_compare(
            scope,
            {
                "sources": [
                    {"source_type": "pattern_version", "source_id": pattern_version_id},
                    {"source_type": "gallery", "source_id": fixture["gallery_ids"][1]},
                ],
                "group_by": "pattern",
                "idempotency_key": f"cmp-pattern-{opaque_id('key').split('_', 1)[1]}",
            },
        )
        compare_ids.append(_compare_id(compare))

        # Mutating definition_json is intentionally performed directly in the
        # acceptance fixture: it simulates a bad migration/operator and proves
        # that the winner fence does not rely on the DB immutable flag alone.
        changed = version.model_copy(update={"composition": "mutated-after-compare"}).model_dump(mode="json")
        async with factory() as session:
            await session.execute(
                update(models.PatternVersionRecord)
                .where(
                    models.PatternVersionRecord.id == pattern_version_id,
                    models.PatternVersionRecord.workspace_id == scope.workspace_id,
                    models.PatternVersionRecord.project_id == scope.project_id,
                )
                .values(definition_json=changed)
            )
            await session.commit()
        with pytest.raises((CoreNotFound, DomainError, ValueError)):
            await store.commit_compare_winner(
                scope,
                _compare_id(compare),
                {
                    "gallery_id": fixture["gallery_ids"][0],
                    "expected_comparison_checksum": _checksum(compare),
                    "idempotency_key": f"cmp-pattern-stale-{opaque_id('key').split('_', 1)[1]}",
                },
            )
    finally:
        if fixture is not None:
            await _cleanup_compare_fixture(
                factory,
                scope,
                compare_ids=compare_ids,
                gallery_ids=fixture["gallery_ids"],
                asset_ids=fixture["asset_ids"],
                pattern_version_ids=[pattern_version_id],
                pattern_ids=[pattern_id],
            )
        await engine.dispose()
