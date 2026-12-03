"""使い捨てPostgreSQLでのみ作画計画の初回snapshot保存とplanner接続を確認する。"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.drawing_plan_planner import (
    DrawingPlanPlannerValidationError,
    DrawingPlanPlanningPending,
    PromptStoreDrawingPlanProvider,
)
from generation_studio.manuscript_source import build_manuscript_source
from generation_studio.sequence import SequenceConflict
from generation_studio.sequence_postgres import PostgresSequenceService
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.backend.test_drawing_plan import TEXT_A, TEXT_B, SelectionRegistry, _document, _plan
from tests.backend.test_drawing_plan_planner import _FakeDrawingPlanPromptStore, _range, _request

_DATABASE_URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not _DATABASE_URL, reason="専用PostgreSQL runnerから実行する受入試験"
)


def _scope(role=MembershipRole.EDITOR):
    return ScopeContext(
        principal_id="prn_core_contract_editor",
        session_id="ses_drawing_plan_planner_pg",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role=role,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_chars", [0, 70_000], ids=["short", "long"])
async def test_planner_first_snapshot_pending_recreate_resume_on_postgres(tail_chars):
    url = make_url(_DATABASE_URL)
    assert url.host == "127.0.0.1" and url.database == "core_contract_fixture"
    engine = create_async_engine(_DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.connect() as connection:
            assert (
                await connection.scalar(text("select current_database()"))
                == "core_contract_fixture"
            )

        def fresh(scope=None):
            return PostgresSequenceService(
                factory, selection_resolver=SelectionRegistry()
            ).for_scope(scope or _scope())

        service = fresh()
        sequence = await service.create(
            {
                "id": f"seq_drawing_plan_planner_pg_{tail_chars}",
                "title": "作画計画の初回snapshot合成PG受入",
                "image_model_selection_id": "ims_fake",
                "provenance": {"external_keep": {"test": True}},
                "items": [
                    {
                        "item_id": "sqi_drawing_plan_planner_pg",
                        "title": "保持する既存場面",
                        "description": "合成データ",
                        "visual_prompt": "geometric shapes",
                    }
                ],
            }
        )
        source = _document()
        first_sha = "snapshot-sha"
        if tail_chars:
            source = build_manuscript_source(
                {
                    "work": {"id": "w1", "title": "長編の合成原稿"},
                    "episodes": [
                        {
                            "id": "a",
                            "body": TEXT_A + ("雪\n\U0001f30a " * 20_000)[:tail_chars],
                            "current_rev_no": 3,
                        },
                        {"id": "b", "body": TEXT_B, "current_rev_no": 1},
                    ],
                    "characters": [],
                },
                "w1",
                "long-snapshot-sha",
            )
            first_sha = "long-snapshot-sha"
        ranges = [_range(source, "a", 0, len(TEXT_A))]
        plan = _plan(source)
        plan["source_ranges"] = ranges
        plans = DrawingPlanService(service)
        store = _FakeDrawingPlanPromptStore(plan)
        store.session_factory = object()
        scope = _scope()
        created_jobs: list[str] = []
        deadline = datetime.now(UTC) + timedelta(minutes=5)
        provider = PromptStoreDrawingPlanProvider(
            store,
            scope=scope,
            drawing_plan_service=plans,
            on_job_created=created_jobs.append,
            overall_deadline=deadline,
        )
        request = _request(
            source,
            sequence_id=sequence.id,
            sequence_revision=sequence.revision,
            source_ranges=ranges,
        )
        # 計画なし初回全文: PromptJob 作成前に snapshot が保存され、pending になる。
        with pytest.raises(DrawingPlanPlanningPending) as caught:
            await provider.plan_drawing_plan(request)
        job_id = caught.value.job_id
        assert created_jobs == [job_id]
        assert len(store.requests) == 1
        saved = await plans.get_source_snapshot(sequence.id)
        assert saved is not None
        assert saved["snapshot_sha256"] == first_sha
        assert saved["source_document"] == source
        saved_revision = saved["sequence_revision"]

        # worker が job を完了させる。
        await store.process_job(scope, job_id, worker_id="wrk_drawing_plan_planner")

        # service と provider を作り直し、同じ job / 同じ snapshot で再開する。
        plans2 = DrawingPlanService(fresh())
        resumed = await PromptStoreDrawingPlanProvider(
            store, scope=scope, recovery_job_id=job_id, drawing_plan_service=plans2
        ).plan_drawing_plan(
            _request(
                source,
                sequence_id=sequence.id,
                sequence_revision=saved_revision,
                source_ranges=ranges,
            )
        )
        assert len(store.requests) == 1
        assert resumed["source"]["prompt_generation_job_id"] == job_id
        assert resumed["sequence_revision"] == saved_revision
        assert resumed["source_snapshot_sha256"] == first_sha
        assert resumed["plan"]["source_document"] == source
        saved2 = await plans2.get_source_snapshot(sequence.id)
        assert saved2 is not None
        assert saved2["snapshot_sha256"] == first_sha
        assert saved2["snapshot_revision"] == 1

        # 別版を保存しても、古い SHA は古い版を返す。未知 SHA は None。
        latest_document = build_manuscript_source(
            {
                "work": {"id": "w1", "title": "星の旅"},
                "episodes": [
                    {
                        "id": "a",
                        "title": "出発",
                        "body": "朝日が昇る。\n「行こう」と旅人は言った。\n彼は歩き出した。\n新しい一文。",
                        "body_etag": "etag-a2",
                        "current_rev_no": 4,
                    },
                    {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
                ],
                "characters": [],
            },
            "w1",
            "snapshot-latest",
        )
        second = await plans2.save_source_snapshot(
            sequence.id, latest_document, sequence_revision=saved_revision
        )
        assert second["snapshot_revision"] == 2
        old = await plans2.get_source_snapshot(sequence.id, snapshot_sha256=first_sha)
        assert old is not None
        assert old["source_document"] == source
        assert old["snapshot_revision"] == 1
        assert await plans2.get_source_snapshot(sequence.id, snapshot_sha256="0" * 64) is None

        # 同 SHA・別本文の保存は競合になり、PromptJob は作らない。
        tampered = build_manuscript_source(
            {
                "work": {"id": "w1", "title": "星の旅"},
                "episodes": [
                    {"id": "a", "title": "出発", "body": "改ざんされた本文。", "body_etag": "etag-a"},
                    {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
                ],
                "characters": [],
            },
            "w1",
            first_sha,
        )
        with pytest.raises(SequenceConflict) as conflict:
            await plans2.save_source_snapshot(
                sequence.id, tampered, sequence_revision=second["sequence_revision"]
            )
        assert getattr(conflict.value, "code", None) == "source_snapshot_sha_conflict"
        with pytest.raises(SequenceConflict):
            await PromptStoreDrawingPlanProvider(
                store, scope=scope, drawing_plan_service=plans2
            ).plan_drawing_plan(
                _request(
                    tampered,
                    sequence_id=sequence.id,
                    sequence_revision=second["sequence_revision"],
                )
            )
        assert len(store.requests) == 1

        # 復旧時に最新版を渡すと、job の pin と不一致で再送せず拒否される。
        with pytest.raises(DrawingPlanPlannerValidationError):
            await PromptStoreDrawingPlanProvider(
                store, scope=scope, recovery_job_id=job_id, drawing_plan_service=plans2
            ).plan_drawing_plan(
                _request(
                    latest_document,
                    sequence_id=sequence.id,
                    sequence_revision=second["sequence_revision"],
                )
            )
        assert len(store.requests) == 1
    finally:
        await engine.dispose()
