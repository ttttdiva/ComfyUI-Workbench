"""Independent acceptance: queued drawing Runs become Sequence history.

Dedicated disposable PostgreSQL only (GENERATION_STUDIO_TEST_DATABASE_URL).
No real image generation.  The dots projection test pins the single-run
reload case; this file pins resend, regeneration, restart, projection-save
mid-failure, adopted-version retention, multi-panel mapping, and the
no-implicit-isolated-page rule.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from generation_studio.domain import ScopeContext
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.drawing_plan_execution import (
    DrawingPlanExecutionError,
    DrawingPlanExecutionService,
)
from generation_studio.repository import PostgresRunStore
from generation_studio.sequence_postgres import PostgresSequenceService
from tests.backend.test_drawing_plan_execution import _doc, _page, _panel, _plan
from tests.backend.test_drawing_plan_execution_review import setup as review_setup
from tests.backend.test_drawing_plan_runstore_acceptance import PgRegistry

URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required")


def _scope(session_id: str) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id=session_id,
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )


async def _fixture(sequence_id: str, *, session_id: str, adopted: str | None = None):
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = _scope(session_id)
    _memory_id, _revision, memory_exec = await review_setup(
        lambda request: {"run_id": request.run_id, "status": "queued"}
    )
    plan = (await memory_exec.plan_service.get_drawing_plan(_memory_id))["plan"]
    runs = PostgresRunStore(factory)
    sequence = PostgresSequenceService(
        factory, run_store=runs, selection_resolver=PgRegistry()
    ).for_scope(scope)
    item: dict[str, object] = {
        "item_id": "sqi_pg1",
        "title": "Page 1",
        "description": "synthetic only",
        "visual_prompt": "river",
    }
    if adopted is not None:
        item["overrides"] = {"adopted_output_version_id": adopted}
    created = await sequence.create(
        {
            "id": sequence_id,
            "title": "Synthetic projection connection",
            "image_model_selection_id": "ims_syntheticreview",
            "items": [item],
        }
    )
    plans = DrawingPlanService(sequence)
    saved = await plans.save_drawing_plan(created.id, plan, sequence_revision=created.revision)

    def new_sequence():
        return PostgresSequenceService(
            factory, run_store=runs, selection_resolver=PgRegistry()
        ).for_scope(scope)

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
    return engine, runs, sequence, plans, saved, new_sequence, execution, kwargs


@pytest.mark.asyncio
async def test_resend_does_not_duplicate_run_in_sequence_history():
    engine, _runs, _sequence, _plans, _saved, new_sequence, execution, kwargs = await _fixture(
        "seq_dp_proj_resend", session_id="ses_dp_proj_resend"
    )
    try:
        first = await execution().execute("seq_dp_proj_resend", **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        # The next read heals the projection (revision advances); re-execute
        # with the freshly observed revision, as a real client does.
        current = await new_sequence().get("seq_dp_proj_resend")
        assert current is not None
        kwargs = {**kwargs, "expected_sequence_revision": current.revision}
        second = await execution().execute("seq_dp_proj_resend", **kwargs)
        assert second["pages"][0]["status"] == "reused", second
        assert second["pages"][0]["run_id"] == first["pages"][0]["run_id"]
        reloaded = await new_sequence().get("seq_dp_proj_resend")
        assert reloaded is not None
        item = next(entry for entry in reloaded.items if entry.item_id == "sqi_pg1")
        assert [run.run_id for run in item.runs] == [first["pages"][0]["run_id"]]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_regeneration_appends_and_preserves_adopted_version():
    engine, _runs, _sequence, _plans, _saved, new_sequence, execution, kwargs = await _fixture(
        "seq_dp_proj_regen", session_id="ses_dp_proj_regen", adopted="outv_adopted"
    )
    try:
        first = await execution().execute("seq_dp_proj_regen", **kwargs)
        assert first["pages"][0]["status"] == "queued", first
        # The next read heals the projection (revision advances); re-execute
        # with the freshly observed revision, as a real client does.
        current = await new_sequence().get("seq_dp_proj_regen")
        assert current is not None
        kwargs = {**kwargs, "expected_sequence_revision": current.revision}
        second = await execution().execute("seq_dp_proj_regen", regenerate=True, **kwargs)
        assert second["pages"][0]["status"] == "queued", second
        assert second["pages"][0]["run_id"] != first["pages"][0]["run_id"]
        reloaded = await new_sequence().get("seq_dp_proj_regen")
        assert reloaded is not None
        item = next(entry for entry in reloaded.items if entry.item_id == "sqi_pg1")
        assert [run.run_id for run in item.runs] == [
            first["pages"][0]["run_id"],
            second["pages"][0]["run_id"],
        ]
        assert item.overrides.get("adopted_output_version_id") == "outv_adopted"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_projection_save_mid_failure_heals_on_reload():
    engine, runs, sequence, plans, saved, new_sequence, _execution, _kwargs = await _fixture(
        "seq_dp_proj_midfail", session_id="ses_dp_proj_midfail"
    )
    try:
        service = DrawingPlanExecutionService(
            plans,
            selection_resolver=PgRegistry(),
            run_queue_hook=sequence._queue_existing_run,
            run_lookup=sequence._reconcile_existing_run,
        )
        pins = await service._load_pins(
            "seq_dp_proj_midfail",
            expected_sequence_revision=saved["sequence_revision"],
            image_model_selection_id=None,
        )
        selection = await service._resolve_selection(str(pins["image_model_selection_id"]))
        targets = service._render_targets(pins, selection, page_ids=["pg1"], adapter=None, material_resolver=None)
        request, _key, _digest = service._build_request(
            pins, selection, targets[0], regenerate=False,
            operation_idempotency_key=None, seed=None, previous_run_id=None,
        )
        # Run committed to the Run store; the projection save never ran.
        receipt = await sequence._queue_existing_run(request)
        run_id = str(receipt["run_id"])
        assert (await runs.get_run(_scope("ses_dp_proj_midfail"), run_id)).run_id == run_id
        reloaded = await new_sequence().get("seq_dp_proj_midfail")
        assert reloaded is not None
        item = next(entry for entry in reloaded.items if entry.item_id == "sqi_pg1")
        assert [run.run_id for run in item.runs] == [run_id]
        # A second reload does not duplicate the healed Run.
        again = await new_sequence().get("seq_dp_proj_midfail")
        assert again is not None
        again_item = next(entry for entry in again.items if entry.item_id == "sqi_pg1")
        assert [run.run_id for run in again_item.runs] == [run_id]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_multi_panel_page_maps_to_one_item_in_order():
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = _scope("ses_dp_proj_panels")
    doc = _doc()
    page = _page("pg1", 1, [_panel("pn1", 1, doc), _panel("pn2", 2, doc)])
    plan = _plan(doc, [page])
    plan["render_method"] = "individual_panels"
    runs = PostgresRunStore(factory)
    sequence = PostgresSequenceService(
        factory, run_store=runs, selection_resolver=PgRegistry()
    ).for_scope(scope)
    try:
        created = await sequence.create(
            {
                "id": "seq_dp_proj_panels",
                "title": "Synthetic multi-panel",
                "image_model_selection_id": "ims_syntheticreview",
                "items": [
                    {
                        "item_id": "sqi_pg1",
                        "title": "Page 1",
                        "description": "synthetic only",
                        "visual_prompt": "river",
                    }
                ],
            }
        )
        plans = DrawingPlanService(sequence)
        saved = await plans.save_drawing_plan(created.id, plan, sequence_revision=created.revision)
        service = DrawingPlanExecutionService(
            plans,
            selection_resolver=PgRegistry(),
            run_queue_hook=sequence._queue_existing_run,
            run_lookup=sequence._reconcile_existing_run,
        )
        result = await service.execute(
            "seq_dp_proj_panels",
            page_ids=["pg1"],
            confirm=True,
            expected_sequence_revision=saved["sequence_revision"],
        )
        assert [page_result["status"] for page_result in result["pages"]] == ["queued", "queued"], result
        assert len({page_result["run_id"] for page_result in result["pages"]}) == 2
        assert len({page_result["idempotency_key"] for page_result in result["pages"]}) == 2
        assert {page_result["item_id"] for page_result in result["pages"]} == {"sqi_pg1"}
        reloaded = await PostgresSequenceService(
            factory, run_store=runs, selection_resolver=PgRegistry()
        ).for_scope(scope).get("seq_dp_proj_panels")
        assert reloaded is not None
        item = next(entry for entry in reloaded.items if entry.item_id == "sqi_pg1")
        assert [run.run_id for run in item.runs] == [page_result["run_id"] for page_result in result["pages"]]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_unconnected_page_is_rejected_before_queue():
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = _scope("ses_dp_proj_isolated")
    _memory_id, _revision, memory_exec = await review_setup(
        lambda request: {"run_id": request.run_id, "status": "queued"}
    )
    plan = (await memory_exec.plan_service.get_drawing_plan(_memory_id))["plan"]
    runs = PostgresRunStore(factory)
    sequence = PostgresSequenceService(
        factory, run_store=runs, selection_resolver=PgRegistry()
    ).for_scope(scope)
    try:
        created = await sequence.create(
            {
                "id": "seq_dp_proj_isolated",
                "title": "Synthetic isolated page",
                "image_model_selection_id": "ims_syntheticreview",
                "items": [
                    {
                        "item_id": "sqi_dp_runstore",
                        "title": "River",
                        "description": "synthetic only",
                        "visual_prompt": "river",
                    }
                ],
            }
        )
        plans = DrawingPlanService(sequence)
        saved = await plans.save_drawing_plan(created.id, plan, sequence_revision=created.revision)
        service = DrawingPlanExecutionService(
            plans,
            selection_resolver=PgRegistry(),
            run_queue_hook=sequence._queue_existing_run,
            run_lookup=sequence._reconcile_existing_run,
        )
        # B追補 1794018724: 対応 item が無いページは queue 前に全体を拒否
        # する。孤立した page id の Run は作らない（旧版は queue して
        # item 履歴へ投影しない、という弱い保証だった）。
        with pytest.raises(DrawingPlanExecutionError) as excinfo:
            await service.execute(
                "seq_dp_proj_isolated",
                page_ids=["pg1"],
                confirm=True,
                expected_sequence_revision=saved["sequence_revision"],
            )
        assert excinfo.value.code == "sequence_item_not_connected"
        assert excinfo.value.details["page_ids"] == ["pg1"]
        reloaded = await PostgresSequenceService(
            factory, run_store=runs, selection_resolver=PgRegistry()
        ).for_scope(scope).get("seq_dp_proj_isolated")
        assert reloaded is not None
        assert [entry.item_id for entry in reloaded.items] == ["sqi_dp_runstore"]
        assert reloaded.items[0].runs == ()
    finally:
        await engine.dispose()
