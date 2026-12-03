"""独立受入: 専用PostgreSQLで正式Sequence RunStoreの再送を確認。実画像送信なし。"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
from generation_studio.domain import ScopeContext
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.drawing_plan_execution import DrawingPlanExecutionService
from generation_studio.repository import PostgresRunStore
from generation_studio.sequence import SequenceConflict
from generation_studio.sequence_postgres import PostgresSequenceService
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.backend.test_drawing_plan_execution_review import Registry, setup


class PgRegistry(Registry):
    def resolve(self, selection_id):
        return {**super().resolve(selection_id), "engine_id": "ien_syntheticreview", "family_id": "ifm_syntheticreview", "model_id": "imd_syntheticreview"}


URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required")


@pytest.mark.asyncio
async def test_formal_runstore_receipt_replays_same_drawing_plan_request(tmp_path):
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_runstore_acceptance",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    try:
        # Obtain only a synthetic validated plan from the small unit fixture.
        memory_id, _, memory_exec = await setup(
            lambda request: {"run_id": request.run_id, "status": "queued"}
        )
        plan = (await memory_exec.plan_service.get_drawing_plan(memory_id))["plan"]
        runs = PostgresRunStore(factory)
        sequence = PostgresSequenceService(
            factory, run_store=runs, selection_resolver=PgRegistry()
        ).for_scope(scope)
        saved_sequence = await sequence.create(
            {
                "id": "seq_dp_formal_runstore",
                "title": "Synthetic replay",
                "image_model_selection_id": "ims_syntheticreview",
                "items": [
                    {
                        "item_id": "sqi_pg1",  # B追補 1794018724: 対象ページ pg1 の対応 item を用意する。
                        "title": "River",
                        "description": "synthetic only",
                        "visual_prompt": "river",
                    }
                ],
            }
        )
        plans = DrawingPlanService(sequence)
        saved = await plans.save_drawing_plan(
            saved_sequence.id, plan, sequence_revision=saved_sequence.revision
        )

        # These are the existing Postgres Sequence async hooks, backed by actual RunStore SQL.
        def execution():
            return DrawingPlanExecutionService(
                plans,
                selection_resolver=PgRegistry(),
                run_queue_hook=sequence._queue_existing_run,
                run_lookup=sequence._reconcile_existing_run,
            )

        kwargs = {
            "page_ids": ["pg1"],
            "confirm": True,
            "expected_sequence_revision": saved["sequence_revision"],
        }
        first = await execution().execute(saved_sequence.id, **kwargs)
        (tmp_path / "runstore-first-result.json").write_text(
            json.dumps(first, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert first["pages"][0]["status"] == "queued", first
        durable = await runs.get_run(scope, first["pages"][0]["run_id"])
        assert durable.run_id == first["pages"][0]["run_id"]
        second = await execution().execute(saved_sequence.id, **kwargs)
        (tmp_path / "runstore-second-result.json").write_text(
            json.dumps(second, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert second["pages"][0]["status"] == "reused", second
        assert second["pages"][0]["run_id"] == durable.run_id
    finally:
        await engine.dispose()


async def _setup_case(sequence_id: str, *, item_ids: tuple[str, ...] = ("pg1",)):
    """正式 RunStore 受入の共通準備。B追補 1794021875 の反例用。"""
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_runstore_acceptance",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    memory_id, _, memory_exec = await setup(
        lambda request: {"run_id": request.run_id, "status": "queued"}
    )
    plan = (await memory_exec.plan_service.get_drawing_plan(memory_id))["plan"]
    runs = PostgresRunStore(factory)
    root = PostgresSequenceService(factory, run_store=runs, selection_resolver=PgRegistry())
    sequence = root.for_scope(scope)
    created = await sequence.create(
        {
            "id": sequence_id,
            "title": "Synthetic replay",
            "image_model_selection_id": "ims_syntheticreview",
            "items": [
                {
                    "item_id": f"sqi_{page_id}",
                    "title": "River",
                    "description": "synthetic only",
                    "visual_prompt": "river",
                }
                for page_id in item_ids
            ],
        }
    )
    plans = DrawingPlanService(sequence)
    saved = await plans.save_drawing_plan(
        created.id, plan, sequence_revision=created.revision
    )
    return {
        "engine": engine,
        "factory": factory,
        "scope": scope,
        "plan": plan,
        "runs": runs,
        "root": root,
        "sequence": sequence,
        "created": created,
        "plans": plans,
        "saved": saved,
        "scenario_id": getattr(created, "scenario_id", None) or created.id,
    }


def _execution(case, *, sequence=None, plans=None):
    sequence = sequence if sequence is not None else case["sequence"]
    plans = plans if plans is not None else case["plans"]
    return DrawingPlanExecutionService(
        plans,
        selection_resolver=PgRegistry(),
        run_queue_hook=sequence._queue_existing_run,
        run_lookup=sequence._reconcile_existing_run,
    )


async def _run_count(case, scene_ids=("sqi_pg1",)) -> int:
    runs = await case["runs"].list_runs_for_sequence(
        case["scope"], case["scenario_id"], list(scene_ids)
    )
    return len(runs)


@pytest.mark.asyncio
async def test_formal_runstore_replay_with_explicit_operation_key():
    """明示 operation_idempotency_key でも同一要求の再実行は reused になる。"""
    case = await _setup_case("seq_dp_runstore_explicit_key")
    try:
        kwargs = {
            "page_ids": ["pg1"],
            "confirm": True,
            "operation_idempotency_key": "replay-explicit-key-1",
            "expected_sequence_revision": case["saved"]["sequence_revision"],
        }
        first = await _execution(case).execute(case["created"].id, **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        assert await _run_count(case) == 1
        second = await _execution(case).execute(case["created"].id, **kwargs)
        assert second["pages"][0]["status"] == "reused", second
        assert second["pages"][0]["run_id"] == first["pages"][0]["run_id"]
        assert await _run_count(case) == 1
    finally:
        await case["engine"].dispose()


@pytest.mark.asyncio
async def test_formal_runstore_replay_after_service_recreation():
    """サービスを再生成しても同一要求の再実行は初回受領を reused として返す。"""
    case = await _setup_case("seq_dp_runstore_recreated_service")
    try:
        kwargs = {
            "page_ids": ["pg1"],
            "confirm": True,
            "expected_sequence_revision": case["saved"]["sequence_revision"],
        }
        first = await _execution(case).execute(case["created"].id, **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        assert await _run_count(case) == 1
        fresh_root = PostgresSequenceService(
            case["factory"], run_store=case["runs"], selection_resolver=PgRegistry()
        )
        fresh_sequence = fresh_root.for_scope(case["scope"])
        fresh_plans = DrawingPlanService(fresh_sequence)
        second = await _execution(
            case, sequence=fresh_sequence, plans=fresh_plans
        ).execute(case["created"].id, **kwargs)
        assert second["pages"][0]["status"] == "reused", second
        assert second["pages"][0]["run_id"] == first["pages"][0]["run_id"]
        assert await _run_count(case) == 1
    finally:
        await case["engine"].dispose()


@pytest.mark.asyncio
async def test_formal_runstore_stale_revision_after_user_edit_is_rejected():
    """ユーザー編集で計画が変わった後の旧 revision 再実行は拒否し、queue 0。"""
    case = await _setup_case("seq_dp_runstore_user_edit")
    try:
        kwargs = {
            "page_ids": ["pg1"],
            "confirm": True,
            "expected_sequence_revision": case["saved"]["sequence_revision"],
        }
        first = await _execution(case).execute(case["created"].id, **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        assert await _run_count(case) == 1
        current = await case["plans"].get_drawing_plan(case["created"].id)
        edited = copy.deepcopy(case["plan"])
        edited["pages"][0]["panels"][0]["instant"] = "River at dusk, edited."
        await case["plans"].save_drawing_plan(
            case["created"].id, edited, sequence_revision=current["sequence_revision"]
        )
        with pytest.raises(SequenceConflict):
            await _execution(case).execute(case["created"].id, **kwargs)
        assert await _run_count(case) == 1
    finally:
        await case["engine"].dispose()


@pytest.mark.asyncio
async def test_formal_runstore_stale_revision_after_model_change_is_rejected():
    """モデル選択が変わった後の旧 revision 再実行は拒否し、queue 0。"""
    case = await _setup_case("seq_dp_runstore_model_change")
    try:
        kwargs = {
            "page_ids": ["pg1"],
            "confirm": True,
            "expected_sequence_revision": case["saved"]["sequence_revision"],
        }
        first = await _execution(case).execute(case["created"].id, **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        assert await _run_count(case) == 1
        with pytest.raises(SequenceConflict):
            await _execution(case).execute(
                case["created"].id,
                page_ids=["pg1"],
                confirm=True,
                image_model_selection_id="ims_other_model",
                expected_sequence_revision=case["saved"]["sequence_revision"],
            )
        assert await _run_count(case) == 1
    finally:
        await case["engine"].dispose()


@pytest.mark.asyncio
async def test_formal_runstore_stale_revision_after_page_change_is_rejected():
    """対象ページが変わった後の旧 revision 再実行は拒否し、queue 0。"""
    case = await _setup_case("seq_dp_runstore_page_change", item_ids=("pg1", "pg2"))
    try:
        kwargs = {
            "page_ids": ["pg1"],
            "confirm": True,
            "expected_sequence_revision": case["saved"]["sequence_revision"],
        }
        first = await _execution(case).execute(case["created"].id, **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        assert await _run_count(case, ("sqi_pg1",)) == 1
        with pytest.raises(SequenceConflict):
            await _execution(case).execute(
                case["created"].id,
                page_ids=["pg2"],
                confirm=True,
                expected_sequence_revision=case["saved"]["sequence_revision"],
            )
        assert await _run_count(case, ("sqi_pg1",)) == 1
        assert await _run_count(case, ("sqi_pg2",)) == 0
    finally:
        await case["engine"].dispose()
