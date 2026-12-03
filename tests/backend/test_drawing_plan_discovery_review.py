"""Independent boundary review of Run discovery. Synthetic data only."""
import asyncio
from types import SimpleNamespace
from generation_studio.drawing_plan_execution import DrawingPlanExecutionError
from generation_studio.sequence_postgres import PostgresSequenceService
from tests.backend.test_drawing_plan_execution import _Queue,_doc,_page,_panel,_plan,_setup
from tests.backend.test_drawing_plan_projection_unit import _single_page_plan,_receipt

def test_page_without_sequence_item_must_not_queue_orphan_run():
    doc=_doc(); queue=_Queue()
    plan=_plan(doc,[_page("pg9",9,[_panel("pn9",1,doc)])])
    _,service,sequence_id,revision=_setup(plan,queue=queue)
    try:
        asyncio.run(service.execute(sequence_id,page_ids=["pg9"],confirm=True,expected_sequence_revision=revision))
    except DrawingPlanExecutionError:
        pass
    assert queue.requests == [], "Unmapped standalone page queued an unreachable Run"

def test_newest_first_discovery_preserves_regeneration_parent_outputs():
    queue=_Queue()
    sequences,service,sequence_id,revision=_setup(_single_page_plan(_doc()),queue=queue)
    asyncio.run(service.execute(sequence_id,page_ids=["pg1"],confirm=True,expected_sequence_revision=revision))
    parent=queue.requests[0]
    child=parent.model_copy(update={"run_id":parent.run_id+"_child","idempotency_key":parent.idempotency_key+"-child","regeneration_of_run_id":parent.run_id})
    receipts=[_receipt(child,status="succeeded",output_version_ids=("outv_child",)),_receipt(parent,status="succeeded",output_version_ids=("outv_parent",))]
    sequences.async_run_discovery_hook=lambda _id:receipts
    refreshed=asyncio.run(sequences.refresh_runs_async(sequence_id))
    projected=next(run for run in refreshed.items[0].runs if run.run_id==child.run_id)
    assert projected.parent_output_version_ids == ("outv_parent",), "Newest-first receipts lost regeneration lineage"

def test_other_sequences_cannot_hide_run_after_project_scan_limit():
    queue=_Queue()
    sequences,service,sequence_id,revision=_setup(_single_page_plan(_doc()),queue=queue)
    asyncio.run(service.execute(sequence_id,page_ids=["pg1"],confirm=True,expected_sequence_revision=revision))
    request=queue.requests[0]
    unrelated=[SimpleNamespace(run_id="run_unrelated_"+str(i),status="queued",request_json={"scenario_id":"seq_other","scene_id":"sqi_other"},request_digest="other",output_asset_ids=[]) for i in range(1000)]
    target=SimpleNamespace(run_id=request.run_id,status="queued",request_json=request.to_request_dict(),request_digest="target",output_asset_ids=[])
    rows=[*unrelated,target]
    class Store:
        def list_runs(self,scope,limit=100,cursor=None):
            offset=int(cursor or 0);chunk=rows[offset:offset+limit];end=offset+len(chunk)
            return chunk,str(end) if end<len(rows) else None
    receiver=SimpleNamespace(run_store=Store(),_service=sequences,_require_scope=lambda:object())
    found=asyncio.run(PostgresSequenceService._discover_missing_runs(receiver,sequence_id))
    assert request.run_id in [row["run_id"] for row in found], "Unrelated project Runs permanently hid this Sequence receipt"
