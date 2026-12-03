"""使い捨てPostgreSQLでのみ作画計画の本番保存境界を確認する。"""

from __future__ import annotations

import os
from copy import deepcopy

import pytest
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.manuscript_source import build_manuscript_source
from generation_studio.sequence import SequenceConflict, SequenceNotFound
from generation_studio.sequence_postgres import PostgresSequenceService
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.backend.test_drawing_plan import TEXT_A, TEXT_B, SelectionRegistry, _document, _plan

_DATABASE_URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(
    not _DATABASE_URL, reason="専用PostgreSQL runnerから実行する受入試験"
)


def _scope(role=MembershipRole.EDITOR):
    return ScopeContext(
        principal_id="prn_core_contract_editor",
        session_id="ses_drawing_plan_acceptance",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role=role,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_chars", [0, 70_000], ids=["short", "long"])
async def test_drawing_plan_real_postgres_roundtrip_cas_and_scope(tail_chars):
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
                "id": f"seq_drawing_plan_pg_acceptance_{tail_chars}",
                "title": "作画計画の合成PG受入",
                "image_model_selection_id": "ims_fake",
                "provenance": {"external_keep": {"test": True}},
                "items": [
                    {
                        "item_id": "sqi_drawing_plan_pg_acceptance",
                        "title": "保持する既存場面",
                        "description": "合成データ",
                        "visual_prompt": "geometric shapes",
                    }
                ],
            }
        )
        source = _document()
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
        plan = _plan(source)
        plans = DrawingPlanService(service)
        first = await plans.save_drawing_plan(
            sequence.id, plan, sequence_revision=sequence.revision
        )
        reloaded = await DrawingPlanService(fresh()).get_drawing_plan(sequence.id)
        assert reloaded["plan_sha256"] == first["plan_sha256"]
        assert reloaded["plan"]["source_document"] == source
        assert reloaded["plan_revision"] == 1

        edited = deepcopy(plan)
        edited["title"] = "編集後の合成計画"
        second = await DrawingPlanService(fresh()).save_drawing_plan(
            sequence.id, edited, sequence_revision=reloaded["sequence_revision"]
        )
        assert second["plan_revision"] == 2
        assert second["versions"][0]["sha256"] == first["plan_sha256"]
        restored = await fresh().get(sequence.id)
        assert restored.provenance["external_keep"] == {"test": True}
        assert [item.item_id for item in restored.items] == ["sqi_drawing_plan_pg_acceptance"]

        with pytest.raises(SequenceConflict):
            await DrawingPlanService(fresh()).save_drawing_plan(
                sequence.id, plan, sequence_revision=sequence.revision
            )
        with pytest.raises(ScopeViolation):
            await DrawingPlanService(fresh(_scope(MembershipRole.VIEWER))).save_drawing_plan(
                sequence.id, plan, sequence_revision=second["sequence_revision"]
            )
        foreign = _scope().model_copy(
            update={
                "workspace_id": "wsp_drawing_plan_foreign",
                "project_id": "prj_drawing_plan_foreign",
            }
        )
        with pytest.raises(SequenceNotFound):
            await DrawingPlanService(fresh(foreign)).get_drawing_plan(sequence.id)
        unchanged = await DrawingPlanService(fresh()).get_drawing_plan(sequence.id)
        assert unchanged["plan_sha256"] == second["plan_sha256"]
        assert unchanged["plan_revision"] == 2
    finally:
        await engine.dispose()
