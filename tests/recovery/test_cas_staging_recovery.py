from __future__ import annotations

import os
import time

import pytest

from generation_studio.storage import CasStorage, CasUploadSink


def test_orphan_reconciler_removes_only_stale_upload_staging_files(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    stale = storage.quarantine / "upl_recovery_stale_0001"
    stale.write_bytes(b"partial upload")
    old = time.time() - 3600
    os.utime(stale, (old, old))
    active = storage.quarantine / "upl_recovery_active_0001"
    active.write_bytes(b"active upload")
    unrelated = storage.quarantine / "operator-note.txt"
    unrelated.write_bytes(b"do not delete")

    result = storage.reconcile_orphans(retention_seconds=60)

    assert result["staging_removed"] == 1
    assert not stale.exists()
    assert active.exists()
    assert unrelated.exists()


def test_orphan_reconciler_finds_rename_before_marker_orphan(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    obj = storage.ingest(b"rename-before-marker", mime_type="image/png")
    old = time.time() - 3600
    object_path = storage.root / obj.storage_key
    os.utime(object_path, (old, old))

    # The authoritative empty Asset snapshot proves this digest is not
    # referenced.  The object was deliberately left without a journal or
    # publication marker, modelling a process kill immediately after CAS
    # rename and before metadata bookkeeping.
    first = storage.reconcile_orphans(
        referenced_checksums=set(),
        delete_unreferenced=True,
        retention_seconds=0,
    )
    assert first["journaled"] == 1
    assert first["deleted"] == 0
    assert object_path.exists()

    result = storage.reconcile_orphans(
        referenced_checksums=set(),
        delete_unreferenced=True,
        retention_seconds=0,
    )

    assert result["deleted"] == 1
    assert not object_path.exists()


def test_orphan_reconciler_never_scans_without_authoritative_snapshot(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    obj = storage.ingest(b"unscoped-cas-object", mime_type="image/png")
    object_path = storage.root / obj.storage_key
    old = time.time() - 3600
    os.utime(object_path, (old, old))

    result = storage.reconcile_orphans(delete_unreferenced=True, retention_seconds=0)

    assert result["deleted"] == 0
    assert object_path.exists()


@pytest.mark.asyncio
async def test_orphan_reconciler_does_not_remove_active_sink(tmp_path) -> None:
    storage = CasStorage(tmp_path / "cas")
    sink = CasUploadSink(storage, mime_type="image/png")
    await sink.write(b"active")

    result = storage.reconcile_orphans(retention_seconds=0)

    assert result["staging_removed"] == 0
    assert sink.path.exists()
    await sink.abort()
    assert not sink.path.exists()
