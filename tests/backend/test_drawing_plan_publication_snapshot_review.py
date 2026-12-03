"""Independent stale-reference-snapshot publication race using synthetic CAS."""
import time
from unittest.mock import patch
import pytest
from generation_studio.storage import CasStorage
from generation_studio.drawing_plan import DrawingPlanService, DrawingPlanPayloadStore
from tests.backend.test_drawing_plan import _service, _create_sequence, _document

@pytest.mark.asyncio
async def test_old_gc_snapshot_cannot_delete_payload_after_successful_publication(tmp_path):
    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    abandoned = payloads.put(document)
    with patch("generation_studio.storage.time.time", return_value=time.time() - 8 * 86400):
        cas.record_orphan(abandoned["storage_key"], abandoned["checksum"], reason="synthetic-old-failed-save")
    original = _service()
    sequence = _create_sequence(original)
    # GC has already captured all durable references, then pauses before CAS sweep.
    old_gc_snapshot = set()
    plans = DrawingPlanService(original, payload_store=payloads)
    saved = await plans.save_source_snapshot(sequence.id, document, sequence_revision=sequence.revision)
    # The metadata commit succeeds and publication() exits before the paused sweep resumes.
    gc_result = cas.reconcile_orphans(
        referenced_checksums=old_gc_snapshot,
        delete_unreferenced=True,
        retention_seconds=7 * 86400,
    )
    assert gc_result["deleted"] == 0, "a stale pre-publication snapshot must not delete a successful committed payload"
    restored = await plans.get_source_snapshot(sequence.id, snapshot_sha256=saved["snapshot_sha256"])
    assert restored["source_document"] == document

@pytest.mark.asyncio
async def test_worker_stale_reference_query_cannot_delete_newly_committed_payload(tmp_path):
    from types import SimpleNamespace
    from apps.worker.runner import StudioWorker
    cas = CasStorage(tmp_path / "worker-isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    abandoned = payloads.put(document)
    with patch("generation_studio.storage.time.time", return_value=time.time() - 8 * 86400):
        cas.record_orphan(abandoned["storage_key"], abandoned["checksum"], reason="synthetic-old-failed-save")
    sequences = _service()
    sequence = _create_sequence(sequences)
    plans = DrawingPlanService(sequences, payload_store=payloads)
    class InterleavedStore:
        async def list_asset_checksums(self, scope):
            assert scope is None
            return set()
        async def list_drawing_plan_checksums(self, scope):
            assert scope is None
            # A global query snapshot was read before an API process commits.
            snapshot = set()
            await plans.save_source_snapshot(sequence.id, document, sequence_revision=sequence.revision)
            return snapshot
    worker = object.__new__(StudioWorker)
    worker.store = InterleavedStore()
    worker.scope = SimpleNamespace(project_id="synthetic-project")
    worker.config = SimpleNamespace(storage_reconcile_seconds=0, orphan_retention_seconds=7 * 86400)
    worker._last_storage_reconcile = 0
    worker.storage = cas
    await worker.reconcile_storage()
    restored = await plans.get_source_snapshot(sequence.id, snapshot_sha256=document["snapshot_sha256"])
    assert restored["source_document"] == document
