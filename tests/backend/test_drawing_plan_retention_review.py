"""Independent fail-closed checks for the new manuscript retention boundary."""
from types import SimpleNamespace
import pytest
from generation_studio.drawing_plan_retention import collect_drawing_plan_checksums
from apps.worker.runner import StudioWorker

@pytest.mark.parametrize("provenance", [
    {"drawing_plan_source": {"current": {"payload": {"storage_key":"objects/sha256/bad","checksum":None,"byte_size":1}}, "versions":[]}},
    {"drawing_plan_source": {"current": {"payload": {"checksum":"bad-checksum"}}, "versions":[]}},
    {"drawing_plan_source": "corrupt-envelope"},
])
def test_corrupt_known_payload_provenance_is_not_a_complete_gc_snapshot(provenance):
    with pytest.raises(Exception):
        collect_drawing_plan_checksums([provenance])

@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["scope_only", "none", "invalid_checksum"])
async def test_incomplete_all_scope_reference_set_never_reaches_cas_deletion(failure):
    calls = []
    class Store:
        async def list_asset_checksums(self, scope):
            assert scope is None
            return set()
        async def list_drawing_plan_checksums(self, scope):
            if failure == "scope_only":
                if scope is None:
                    raise TypeError("this provider cannot produce an all-scope snapshot")
                return {"a" * 64}
            if failure == "none":
                return None
            return {"invalid"}
    worker = object.__new__(StudioWorker)
    worker.store = Store()
    worker.scope = SimpleNamespace(project_id="synthetic-current-project")
    worker.config = SimpleNamespace(storage_reconcile_seconds=0, orphan_retention_seconds=604800)
    worker._last_storage_reconcile = 0
    worker.storage = SimpleNamespace(reconcile_orphans=lambda **kwargs: calls.append(kwargs))
    try:
        await worker.reconcile_storage()
    except Exception:
        pass
    assert calls == [], "incomplete/failed global references must not authorize shared CAS deletion"
