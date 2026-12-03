from __future__ import annotations
import json, os
from pathlib import Path
import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from generation_studio.domain import ScopeContext
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.drawing_plan_execution import DrawingPlanExecutionService
from generation_studio.repository import PostgresRunStore
from generation_studio.sequence_postgres import PostgresSequenceService
from tests.backend.test_drawing_plan_execution_review import setup
from tests.backend.test_drawing_plan_runstore_acceptance import PgRegistry
URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required")

@pytest.mark.asyncio
async def test_queued_drawing_run_is_reachable_in_sequence_after_service_reload(tmp_path):
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = ScopeContext(principal_id="prn_core_contract_owner",session_id="ses_dp_projection_acceptance",workspace_id="wsp_core_contract_fixture",project_id="prj_core_contract_fixture",role="owner")
    try:
        mem_id, _, mem_exec = await setup(lambda req: {"run_id":req.run_id,"status":"queued"})
        plan = (await mem_exec.plan_service.get_drawing_plan(mem_id))["plan"]
        runs = PostgresRunStore(factory)
        def new_sequence():
            return PostgresSequenceService(factory,run_store=runs,selection_resolver=PgRegistry()).for_scope(scope)
        sequence = new_sequence()
        created = await sequence.create({"id":"seq_dp_projection","title":"Synthetic projection","image_model_selection_id":"ims_syntheticreview","items":[{"item_id":"sqi_pg1","title":"Page 1","description":"synthetic only","visual_prompt":"river"}]})
        plans = DrawingPlanService(sequence)
        saved = await plans.save_drawing_plan(created.id,plan,sequence_revision=created.revision)
        service = DrawingPlanExecutionService(plans,selection_resolver=PgRegistry(),run_queue_hook=sequence._queue_existing_run,run_lookup=sequence._reconcile_existing_run)
        result = await service.execute(created.id,page_ids=["pg1"],confirm=True,expected_sequence_revision=saved["sequence_revision"])
        assert result["pages"][0]["status"] == "queued",result
        run_id = result["pages"][0]["run_id"]
        assert (await runs.get_run(scope,run_id)).run_id == run_id
        reloaded = await new_sequence().get(created.id)
        item = next(item for item in reloaded.items if item.item_id == "sqi_pg1")
        evidence = {"scope":"formal RunStore and Sequence; disposable PostgreSQL only","run_id":run_id,"returned_item_id":result["pages"][0]["item_id"],"reloaded_item_run_ids":[run.run_id for run in item.runs],"reloaded_item_output_ids":[output.output_version_id for output in item.outputs],"image_runs":0,"external_calls":0}
        (tmp_path / "runstore-sequence-projection-receipt.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
        assert run_id in evidence["reloaded_item_run_ids"],"Canonical Run was queued but is unreachable from Sequence history after reload"
    finally:
        await engine.dispose()
