"""Independent metadata-publication race using synthetic, isolated CAS."""
import time
from unittest.mock import patch
import pytest
from generation_studio.storage import CasStorage
from generation_studio.drawing_plan import DrawingPlanService, DrawingPlanPayloadStore
from tests.backend.test_drawing_plan import _service, _create_sequence, _document

@pytest.mark.asyncio
async def test_gc_cannot_remove_reused_old_payload_before_sequence_commit(tmp_path):
    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    abandoned = payloads.put(document)
    # Simulate a historical failed publication. The same bytes are now reused
    # by a fresh authorized save while the worker's reference snapshot is old.
    with patch("generation_studio.storage.time.time", return_value=time.time() - 8 * 86400):
        cas.record_orphan(abandoned["storage_key"], abandoned["checksum"], reason="synthetic-old-failed-save")
    original = _service()
    sequence = _create_sequence(original)
    gc_results = []
    class InterleavedSequence:
        def __getattr__(self, name):
            return getattr(original, name)
        def get(self, identifier):
            return original.get(identifier)
        def update(self, identifier, update):
            gc_results.append(cas.reconcile_orphans(referenced_checksums=set(), delete_unreferenced=True, retention_seconds=7 * 86400))
            return original.update(identifier, update)
    plans = DrawingPlanService(InterleavedSequence(), payload_store=payloads)
    saved = await plans.save_source_snapshot(sequence.id, document, sequence_revision=sequence.revision)
    restored = await plans.get_source_snapshot(sequence.id, snapshot_sha256=saved["snapshot_sha256"])
    assert restored["source_document"] == document
    assert all(result["deleted"] == 0 for result in gc_results)
