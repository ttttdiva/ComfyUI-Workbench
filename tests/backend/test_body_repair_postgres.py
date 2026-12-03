from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from generation_studio.body_repair import (
    BodyRepairCleanupPolicy,
    BodyRepairConflict,
    body_repair_cleanup_payload,
)
from generation_studio.body_repair_postgres import PostgresBodyRepairStore
from generation_studio.domain import MembershipRole, ScopeContext, body_digest


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_pg_repair123",
        session_id="ses_pg_repair123",
        workspace_id="wsp_pg_repair123",
        project_id="prj_pg_repair123",
        role=MembershipRole.OWNER,
    )


def _source(checksum: str = "a" * 64) -> dict[str, object]:
    return {
        "output_version_id": "outv_pg_source123",
        "output_id": "out_pg_source123",
        "asset_id": "ast_pg_source123",
        "checksum": checksum,
        "width": 512,
        "height": 512,
    }


def _pin(checksum: str = "b" * 64) -> dict[str, str]:
    return {
        "artifact_id": "pdr_pg_pin12345",
        "revision_id": "prv_pg_pin12345",
        "revision_checksum": checksum,
        "media": "image",
    }


def _legacy_row(source: dict[str, object], digest: str, cleanup: dict[str, object]) -> dict[str, object]:
    return {
        "id": "brp_pg_legacy123",
        "status": "detect_queued",
        "revision": 1,
        "source_output_version_id": source["output_version_id"],
        "source_output_id": source["output_id"],
        "source_asset_id": source["asset_id"],
        "source_checksum": source["checksum"],
        "source_width": source["width"],
        "source_height": source["height"],
        "persons_json": [],
        "selected_person_index": None,
        "observed_mask_asset_id": None,
        "inferred_mask_asset_id": None,
        "auto_mask_asset_id": None,
        "final_mask_asset_id": None,
        "overlay_asset_id": None,
        "cleanup_json": cleanup,
        "detect_model_json": {},
        "analyze_model_json": {},
        "generation_json": {},
        "repair_run_id": None,
        "result_output_version_id": None,
        "warnings_json": [],
        "error_code": None,
        "error_message": None,
        "create_request_digest": digest,
    }


class _Result:
    def __init__(self, row: dict[str, object]) -> None:
        self.row = row

    def mappings(self) -> "_Result":
        return self

    def first(self) -> dict[str, object]:
        return self.row


class _Session:
    def __init__(self, row: dict[str, object]) -> None:
        self.row = row
        self.execute = AsyncMock(return_value=_Result(row))

    def begin(self) -> "_Session":
        return self

    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None


class _SessionFactory:
    def __init__(self, row: dict[str, object]) -> None:
        self.session = _Session(row)

    def __call__(self) -> _Session:
        return self.session


def _legacy_digest(source: dict[str, object], cleanup: dict[str, object]) -> str:
    return body_digest(
        {
            "source_output_version_id": source["output_version_id"],
            "source_output_id": source["output_id"],
            "source_asset_id": source["asset_id"],
            "source_checksum": source["checksum"],
            "source_width": source["width"],
            "source_height": source["height"],
            "cleanup": cleanup,
        }
    )


@pytest.mark.asyncio
async def test_postgres_replays_old_cleanup_digest_without_persisting_new_pin() -> None:
    source = _source()
    legacy_cleanup = body_repair_cleanup_payload(BodyRepairCleanupPolicy())
    row = _legacy_row(source, _legacy_digest(source, legacy_cleanup), legacy_cleanup)
    factory = _SessionFactory(row)
    store = PostgresBodyRepairStore(factory)

    replay = await store.create_plan(
        _scope(),
        source=source,
        cleanup=BodyRepairCleanupPolicy(
            continuation_creation_artifact_pin=_pin(),
        ),
        idempotency_key="body-repair-pg-legacy-001",
    )

    assert replay.plan_id == row["id"]
    assert replay.cleanup.continuation_creation_artifact_pin is None
    factory.session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_postgres_new_pin_and_source_changes_remain_strict() -> None:
    source = _source()
    existing_pin = _pin()
    existing_cleanup = body_repair_cleanup_payload(
        BodyRepairCleanupPolicy(
            continuation_creation_artifact_pin=existing_pin,
        )
    )
    row = _legacy_row(source, _legacy_digest(source, existing_cleanup), existing_cleanup)
    store = PostgresBodyRepairStore(_SessionFactory(row))

    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await store.create_plan(
            _scope(),
            source=source,
            cleanup=BodyRepairCleanupPolicy(
                continuation_creation_artifact_pin=_pin("c" * 64),
            ),
            idempotency_key="body-repair-pg-strict-001",
        )

    legacy_cleanup = body_repair_cleanup_payload(BodyRepairCleanupPolicy())
    legacy_row = _legacy_row(source, _legacy_digest(source, legacy_cleanup), legacy_cleanup)
    legacy_store = PostgresBodyRepairStore(_SessionFactory(legacy_row))
    changed_source = _source("d" * 64)
    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await legacy_store.create_plan(
            _scope(),
            source=changed_source,
            cleanup=BodyRepairCleanupPolicy(
                continuation_creation_artifact_pin=_pin(),
            ),
            idempotency_key="body-repair-pg-source-001",
        )

    policy_source = _source()
    policy_cleanup = body_repair_cleanup_payload(BodyRepairCleanupPolicy())
    policy_row = _legacy_row(
        policy_source,
        _legacy_digest(policy_source, policy_cleanup),
        policy_cleanup,
    )
    policy_store = PostgresBodyRepairStore(_SessionFactory(policy_row))
    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await policy_store.create_plan(
            _scope(),
            source=policy_source,
            cleanup=BodyRepairCleanupPolicy(
                observed_guard_px=5,
                continuation_creation_artifact_pin=_pin(),
            ),
            idempotency_key="body-repair-pg-policy-001",
        )

    policy_only_store = PostgresBodyRepairStore(
        _SessionFactory(
            _legacy_row(
                policy_source,
                _legacy_digest(policy_source, policy_cleanup),
                policy_cleanup,
            )
        )
    )
    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await policy_only_store.create_plan(
            _scope(),
            source=policy_source,
            cleanup=BodyRepairCleanupPolicy(observed_guard_px=5),
            idempotency_key="body-repair-pg-policy-002",
        )
