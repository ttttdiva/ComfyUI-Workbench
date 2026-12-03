"""Independent direct-service authorization test, synthetic disposable PG only."""
import os
import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from generation_studio.domain import MembershipRole, ScopeViolation
from generation_studio.drawing_plan import DrawingPlanService, DrawingPlanPayloadStore
from generation_studio.sequence_postgres import PostgresSequenceService
from generation_studio.storage import CasStorage
from tests.backend.test_drawing_plan_postgres_acceptance import _scope
from tests.backend.test_drawing_plan import SelectionRegistry, _document, _plan

URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="disposable PG required")

@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["snapshot", "plan"])
async def test_viewer_rejection_precedes_any_payload_write(tmp_path, operation):
    u = make_url(URL)
    assert u.host == "127.0.0.1" and u.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    class CountingPayloadStore(DrawingPlanPayloadStore):
        calls = 0
        def put(self, payload):
            self.calls += 1
            return super().put(payload)
    payload = CountingPayloadStore(CasStorage(tmp_path / "isolated-cas"))
    try:
        owner = PostgresSequenceService(factory, selection_resolver=SelectionRegistry()).for_scope(_scope())
        sequence = await owner.create({"id": f"seq_auth_before_cas_{operation}", "title": "Synthetic authorization", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_pg1", "title": "Page 1", "visual_prompt": "geometric forms"}]})
        viewer = PostgresSequenceService(factory, selection_resolver=SelectionRegistry()).for_scope(_scope(MembershipRole.VIEWER))
        plans = DrawingPlanService(viewer, payload_store=payload)
        with pytest.raises(ScopeViolation):
            if operation == "snapshot":
                await plans.save_source_snapshot(sequence.id, _document(), sequence_revision=sequence.revision)
            else:
                await plans.save_drawing_plan(sequence.id, _plan(_document()), sequence_revision=sequence.revision)
        assert payload.calls == 0, "unauthorized callers must not write any manuscript/plan CAS bytes"
        unchanged = await owner.get(sequence.id)
        assert unchanged.revision == sequence.revision
    finally:
        await engine.dispose()
