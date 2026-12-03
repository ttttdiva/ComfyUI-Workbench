from __future__ import annotations

import asyncio
import os
import time

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.storage import CasStorage, CasUploadSink


@pytest.mark.asyncio
async def test_same_checksum_failed_metadata_cannot_delete_successful_upload(tmp_path) -> None:
    """A losing metadata transaction must not remove a shared CAS object.

    Both sinks finalize the same digest.  The first sink simulates a failed
    DB transaction while the second waits to persist its Asset row.  The
    publication lease leaves the object in place for the winner.
    """

    storage = CasStorage(tmp_path / "cas")
    first = CasUploadSink(storage, mime_type="image/png")
    second = CasUploadSink(storage, mime_type="image/png")
    await first.write(b"same-content")
    await second.write(b"same-content")

    first_result = await first.finalize()
    assert first_result.created_new is True

    waiting = asyncio.create_task(second.finalize())
    await asyncio.sleep(0)
    assert not waiting.done(), "the second metadata commit must wait on the publication lease"

    # The first DB write failed.  Because the second finalized sink is
    # waiting, cleanup is conservative and leaves the object for its commit.
    assert await first.cleanup_published() is False
    await first.release_publication()

    second_result = await waiting
    assert second_result.created_new is False
    assert storage.verify(second_result.storage_key, second_result.checksum)
    await second.release_publication()


@pytest.mark.asyncio
async def test_separate_storage_instances_keep_cross_process_publication_safe(tmp_path) -> None:
    """Durable marker/lock protection also covers separate API processes."""

    first_storage = CasStorage(tmp_path / "cas")
    second_storage = CasStorage(tmp_path / "cas")
    first = CasUploadSink(first_storage, mime_type="image/png")
    second = CasUploadSink(second_storage, mime_type="image/png")
    await first.write(b"cross-process-content")
    await second.write(b"cross-process-content")
    await asyncio.gather(first.finalize(), second.finalize())

    assert await first.cleanup_published() is False
    await first.release_publication()
    await second.release_publication()
    assert first.published_object_key is not None
    assert first.published_checksum is not None
    assert first_storage.verify(first.published_object_key, first.published_checksum)


def test_orphan_reconciler_requires_authoritative_reference_snapshot(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    obj = storage.ingest(b"orphan-content", mime_type="image/png")
    storage.record_orphan(obj.storage_key, obj.checksum, reason="metadata_rollback")

    # A normal compaction must not guess whether a different process has an
    # Asset row.  Supplying the authoritative DB snapshot resolves the receipt
    # while retaining the object.
    kept = storage.reconcile_orphans(referenced_checksums={obj.checksum}, retention_seconds=0)
    assert kept["resolved"] == 1
    assert storage.verify(obj.storage_key, obj.checksum)

    storage.record_orphan(obj.storage_key, obj.checksum, reason="metadata_rollback")
    deleted = storage.reconcile_orphans(delete_unreferenced=True, retention_seconds=0)
    assert deleted["deleted"] == 1
    assert not (storage.root / obj.storage_key).exists()


def test_orphan_reconciler_recovers_crash_stale_marker_without_journal(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    obj = storage.ingest(b"crash-marker-content", mime_type="image/png")
    marker = storage.create_publication_marker(obj.checksum)
    stale = time.time() - 3600
    os.utime(marker, (stale, stale))

    retained = storage.reconcile_orphans(referenced_checksums={obj.checksum}, retention_seconds=0)
    assert retained["markers_removed"] == 1
    assert storage.verify(obj.storage_key, obj.checksum)
    assert not marker.exists()

    marker = storage.create_publication_marker(obj.checksum)
    os.utime(marker, (stale, stale))
    first_pass = storage.reconcile_orphans(delete_unreferenced=True, retention_seconds=0)
    assert first_pass["markers_removed"] == 1
    assert storage.verify(obj.storage_key, obj.checksum)
    second_pass = storage.reconcile_orphans(delete_unreferenced=True, retention_seconds=0)
    assert second_pass["deleted"] == 1


class _MaintenanceStore:
    is_fake = False

    def __init__(self, checksums: set[str]) -> None:
        self.checksums = checksums

    async def list_asset_checksums(self, scope=None) -> set[str]:
        assert scope is None
        return set(self.checksums)

    async def list_drawing_plan_checksums(self, scope=None) -> set[str]:
        # The worker requires both reference providers; this store holds
        # no drawing-plan payloads, so its drawing-plan set is empty.
        assert scope is None
        return set()


@pytest.mark.asyncio
async def test_worker_startup_reconciles_cas_from_durable_asset_snapshot(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    obj = storage.ingest(b"worker-maintenance-content", mime_type="image/png")
    storage.record_orphan(obj.storage_key, obj.checksum, reason="metadata_rollback")
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )
    worker = StudioWorker(
        _MaintenanceStore({obj.checksum}),
        FakeComfyAdapter(),
        storage,
        scope,
        WorkerConfig("wrk-maintenance", orphan_retention_seconds=0, storage_reconcile_seconds=1),
    )
    result = await worker.reconcile_storage()
    assert result is not None and result["resolved"] == 1
    assert storage.verify(obj.storage_key, obj.checksum)
