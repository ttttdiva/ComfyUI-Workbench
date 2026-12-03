from __future__ import annotations

import io

import pytest

from generation_studio.storage import CasStorage, StorageError


def test_cas_atomic_ingest_and_dedupe(tmp_path) -> None:
    storage = CasStorage(tmp_path)
    one = storage.ingest(io.BytesIO(b"image"), mime_type="image/png", metadata={"width": 1})
    two = storage.ingest(b"image", mime_type="image/png")
    assert one.checksum == two.checksum
    assert one.storage_key == two.storage_key
    assert storage.verify(one.storage_key, one.checksum)
    assert not any(str(tmp_path) in value for value in one.__dict__.values() if isinstance(value, str))


def test_cas_rejects_traversal_and_secret(tmp_path) -> None:
    storage = CasStorage(tmp_path)
    with pytest.raises(StorageError):
        storage.open("objects/../secret")
    with pytest.raises(ValueError):
        storage.ingest(b"x", mime_type="image/png", metadata={"api_token": "secret"})


def test_cas_forget_orphan_removes_only_matching_entries(tmp_path) -> None:
    storage = CasStorage(tmp_path)
    first = storage.ingest(b"first", mime_type="image/png")
    second = storage.ingest(b"second", mime_type="image/png")
    storage.record_orphan(first.storage_key, first.checksum, reason="synthetic")
    storage.record_orphan(second.storage_key, second.checksum, reason="synthetic")
    assert storage.forget_orphan(first.checksum) == 1
    journal = storage.quarantine / ".orphan-journal.jsonl"
    assert first.checksum not in journal.read_text(encoding="utf-8")
    assert second.checksum in journal.read_text(encoding="utf-8")
    assert storage.forget_orphan(first.checksum) == 0
    assert storage.forget_orphan(second.checksum) == 1
    assert not journal.exists()
    assert storage.forget_orphan(second.checksum) == 0
