"""Independent cross-instance publication/GC and cleanup-failure checks."""
import asyncio
from contextlib import contextmanager
import threading
import time
from unittest.mock import patch
import pytest
from generation_studio.storage import CasStorage
from generation_studio.drawing_plan import DrawingPlanService, DrawingPlanPayloadStore
from tests.backend.test_drawing_plan import _service, _create_sequence, _document

def _setup(tmp_path):
    writer=CasStorage(tmp_path/"cas")
    payloads=DrawingPlanPayloadStore(writer)
    document=_document()
    abandoned=payloads.put(document)
    with patch("generation_studio.storage.time.time",return_value=time.time()-8*86400):
        writer.record_orphan(abandoned["storage_key"],abandoned["checksum"],reason="synthetic-abandoned")
    sequences=_service()
    sequence=_create_sequence(sequences)
    return writer,payloads,document,abandoned,DrawingPlanService(sequences,payload_store=payloads),sequence

@pytest.mark.asyncio
async def test_another_cas_instance_with_cached_journal_cannot_delete_committed_source(tmp_path):
    writer,payloads,document,abandoned,plans,sequence=_setup(tmp_path)
    collector=CasStorage(tmp_path/"cas")
    ready=threading.Event()
    resume=threading.Event()
    original_lock=collector._cross_process_publish_lock
    @contextmanager
    def pause_before_delete_lock(checksum):
        ready.set()
        assert resume.wait(10),"synthetic GC interleave timed out"
        with original_lock(checksum):
            yield
    collector._cross_process_publish_lock=pause_before_delete_lock
    results=[]
    errors=[]
    def collect():
        try:
            results.append(collector.reconcile_orphans(referenced_checksums=set(),delete_unreferenced=True,retention_seconds=7*86400))
        except BaseException as error:
            errors.append(error)
    thread=threading.Thread(target=collect,daemon=True)
    thread.start()
    try:
        assert await asyncio.to_thread(ready.wait,10),"GC did not reach journal-based deletion"
        # A correct implementation may serialize the save behind GC. Release the pause
        # from a separate thread, so the test permits that safe ordering too.
        threading.Timer(0.25,resume.set).start()
        saved=await plans.save_source_snapshot(sequence.id,document,sequence_revision=sequence.revision)
    finally:
        resume.set()
        thread.join(10)
    assert not thread.is_alive()
    assert not errors,repr(errors)
    assert results and results[0]["deleted"]==0,"GC's cached old journal must not defeat a successful publication in another CAS instance"
    restored=await plans.get_source_snapshot(sequence.id,snapshot_sha256=saved["snapshot_sha256"])
    assert restored["source_document"]==document

@pytest.mark.asyncio
async def test_failed_orphan_cleanup_keeps_successful_publication_protected(tmp_path,monkeypatch):
    writer,payloads,document,abandoned,plans,sequence=_setup(tmp_path)
    def fail_forget(_checksum):
        raise OSError("synthetic journal replacement failure")
    monkeypatch.setattr(writer,"forget_orphan",fail_forget)
    saved=await plans.save_source_snapshot(sequence.id,document,sequence_revision=sequence.revision)
    result=writer.reconcile_orphans(referenced_checksums=set(),delete_unreferenced=True,retention_seconds=7*86400)
    assert result["deleted"]==0,"failed post-commit cleanup must not release the last publication protection"
    restored=await plans.get_source_snapshot(sequence.id,snapshot_sha256=saved["snapshot_sha256"])
    assert restored["source_document"]==document
