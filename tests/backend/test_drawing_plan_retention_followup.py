"""GC保持の追補反例: publication失敗/並列GC/同SHA/真orphan。

独立レビュー test_drawing_plan_retention_review.py /
test_drawing_plan_publication_review.py は変更せず、ここに後続の反例を
追加する。対象は publication marker による保存中の保護と、修正後も真
orphan が従来どおり回収されること。
"""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.drawing_plan import DrawingPlanPayloadStore, DrawingPlanService
from generation_studio.storage import CasStorage

from apps.worker.runner import StudioWorker
from tests.backend.test_drawing_plan import (
    _create_sequence,
    _document,
    _plan,
    _service,
)


def _markers(cas: CasStorage) -> list:
    return list(cas.quarantine.glob(".publish-*.marker"))


def _present(cas: CasStorage, obj) -> bool:
    try:
        return bool(cas.verify(obj.storage_key, obj.checksum))
    except Exception:  # noqa: BLE001
        return False


class _FakeStore:
    """Asset / drawing-plan 参照集合を返す worker 用 fake store。"""

    def __init__(self, *, assets=frozenset(), plans=frozenset()):
        self._assets = set(assets)
        self._plans = set(plans)

    async def list_asset_checksums(self, scope=None):
        return set(self._assets)

    async def list_drawing_plan_checksums(self, scope=None):
        return set(self._plans)


def _worker(store, cas: CasStorage) -> StudioWorker:
    worker = StudioWorker(
        store=store,
        adapter=None,
        storage=cas,
        scope=ScopeContext(
            principal_id="prn_followup_test",
            session_id="ses_followup_test",
            workspace_id="wsp_followup_test",
            project_id="prj_followup_test",
            role=MembershipRole.WORKER,
        ),
    )
    worker._last_storage_reconcile = 0.0
    return worker


@pytest.mark.asyncio
async def test_failed_save_releases_publication_marker_and_allows_retry(tmp_path):
    """保存が Sequence update で失敗しても marker は残らず、再試行できる。"""

    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    original = _service()
    sequence = _create_sequence(original)

    class FailingSequence:
        def __getattr__(self, name):
            return getattr(original, name)

        def get(self, identifier):
            return original.get(identifier)

        def update(self, identifier, update):
            raise RuntimeError("synthetic sequence update failure")

    plans = DrawingPlanService(FailingSequence(), payload_store=payloads)
    with pytest.raises(RuntimeError):
        await plans.save_source_snapshot(
            sequence.id, document, sequence_revision=sequence.revision
        )
    assert _markers(cas) == []
    retry = DrawingPlanService(original, payload_store=payloads)
    saved = await retry.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    restored = await retry.get_source_snapshot(
        sequence.id, snapshot_sha256=saved["snapshot_sha256"]
    )
    assert restored["source_document"] == document
    assert _markers(cas) == []


@pytest.mark.asyncio
async def test_parallel_gc_and_same_payload_reuse_during_save(tmp_path):
    """保存中に GC が 2 回並列で走っても、同 SHA の再利用 payload は残る。"""

    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    first_service = _service()
    first = _create_sequence(first_service)
    plans_first = DrawingPlanService(first_service, payload_store=payloads)
    saved_first = await plans_first.save_source_snapshot(
        first.id, document, sequence_revision=first.revision
    )

    second_service = _service()
    second = second_service.create(
        {
            "id": "seq_dp2",
            "title": "Plan",
            "image_model_selection_id": "ims_fake",
            "items": [
                {
                    "item_id": "sqi_dp2",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        }
    )
    gc_results = []

    class InterleavedSequence:
        def __getattr__(self, name):
            return getattr(second_service, name)

        def get(self, identifier):
            return second_service.get(identifier)

        def update(self, identifier, update):
            for _ in range(2):
                gc_results.append(
                    cas.reconcile_orphans(
                        referenced_checksums=set(),
                        delete_unreferenced=True,
                        retention_seconds=7 * 86400,
                    )
                )
            return second_service.update(identifier, update)

    plans_second = DrawingPlanService(InterleavedSequence(), payload_store=payloads)
    saved_second = await plans_second.save_source_snapshot(
        second.id, document, sequence_revision=second.revision
    )
    assert len(gc_results) == 2
    assert all(result["deleted"] == 0 for result in gc_results)
    restored_first = await plans_first.get_source_snapshot(
        first.id, snapshot_sha256=saved_first["snapshot_sha256"]
    )
    restored_second = await plans_second.get_source_snapshot(
        second.id, snapshot_sha256=saved_second["snapshot_sha256"]
    )
    assert restored_first["source_document"] == document
    assert restored_second["source_document"] == document
    assert _markers(cas) == []


@pytest.mark.asyncio
async def test_gc_cannot_remove_plan_payloads_before_sequence_commit(tmp_path):
    """計画保存でも plan・原稿の両 payload が commit まで保護される。"""

    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    original = _service()
    sequence = _create_sequence(original)
    plans = DrawingPlanService(original, payload_store=payloads)
    saved_snap = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    gc_results = []

    class InterleavedSequence:
        def __getattr__(self, name):
            return getattr(original, name)

        def get(self, identifier):
            return original.get(identifier)

        def update(self, identifier, update):
            gc_results.append(
                cas.reconcile_orphans(
                    referenced_checksums=set(),
                    delete_unreferenced=True,
                    retention_seconds=7 * 86400,
                )
            )
            return original.update(identifier, update)

    plans_interleaved = DrawingPlanService(InterleavedSequence(), payload_store=payloads)
    saved = await plans_interleaved.save_drawing_plan(
        sequence.id,
        _plan(document),
        sequence_revision=saved_snap["sequence_revision"],
    )
    assert all(result["deleted"] == 0 for result in gc_results)
    fetched = await plans.get_drawing_plan(sequence.id)
    assert fetched["plan_sha256"] == saved["plan_sha256"]
    assert fetched["plan"]["source_document"] == document
    assert _markers(cas) == []


@pytest.mark.asyncio
async def test_true_orphan_still_collected_with_valid_snapshot(tmp_path):
    """修正後も、完全な参照集合のもとで真 orphan は従来どおり回収される。"""

    cas = CasStorage(tmp_path / "cas")
    plan_obj = cas.ingest(b'{"plan": "current"}', mime_type="application/json")
    orphan_obj = cas.ingest(b'{"orphan": true}', mime_type="application/json")
    store = _FakeStore(assets=set(), plans={plan_obj.checksum})
    worker = _worker(store, cas)
    now = time.time()
    with patch("generation_studio.storage.time.time", return_value=now + 8 * 86400):
        first = await worker.reconcile_storage()
    assert first["journaled"] == 1
    assert first["deleted"] == 0
    assert _present(cas, plan_obj)
    assert _present(cas, orphan_obj)
    worker._last_storage_reconcile = 0.0
    with patch("generation_studio.storage.time.time", return_value=now + 16 * 86400):
        second = await worker.reconcile_storage()
    assert second["scanned"] == 1
    assert second["deleted"] == 1
    assert _present(cas, plan_obj)
    assert not _present(cas, orphan_obj)


@pytest.mark.asyncio
async def test_successful_publication_forgets_stale_orphan_journal(tmp_path):
    """旧 journal がある payload の正常 commit 後、stale GC は削除しない。

    commit 前に取得された stale な参照集合で GC が再開しても、成功済み
    の保存は残る。marker は解放され、古い journal 行は commit 時に消える。
    """

    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    abandoned = payloads.put(document)
    with patch("generation_studio.storage.time.time", return_value=time.time() - 8 * 86400):
        cas.record_orphan(
            abandoned["storage_key"], abandoned["checksum"], reason="synthetic-old-failed-save"
        )
    original = _service()
    sequence = _create_sequence(original)
    plans = DrawingPlanService(original, payload_store=payloads)
    saved = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    assert _markers(cas) == []
    journal = cas.quarantine / ".orphan-journal.jsonl"
    assert not journal.exists() or saved["payload_checksum"] not in journal.read_text(
        encoding="utf-8"
    )
    gc_result = cas.reconcile_orphans(
        referenced_checksums=set(),
        delete_unreferenced=True,
        retention_seconds=7 * 86400,
    )
    assert gc_result["deleted"] == 0
    restored = await plans.get_source_snapshot(
        sequence.id, snapshot_sha256=saved["snapshot_sha256"]
    )
    assert restored["source_document"] == document


@pytest.mark.asyncio
async def test_parallel_same_checksum_saves_survive_post_commit_stale_gc(tmp_path):
    """同 SHA の並列保存でも、旧 journal・commit 後 stale GC で消えない。"""

    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    abandoned = payloads.put(document)
    with patch("generation_studio.storage.time.time", return_value=time.time() - 8 * 86400):
        cas.record_orphan(
            abandoned["storage_key"], abandoned["checksum"], reason="synthetic-old-failed-save"
        )
    first_service = _service()
    first = _create_sequence(first_service)
    plans_first = DrawingPlanService(first_service, payload_store=payloads)
    saved_first = await plans_first.save_source_snapshot(
        first.id, document, sequence_revision=first.revision
    )

    second_service = _service()
    second = second_service.create(
        {
            "id": "seq_dp2",
            "title": "Plan",
            "image_model_selection_id": "ims_fake",
            "items": [
                {
                    "item_id": "sqi_dp2",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        }
    )
    gc_results = []

    class InterleavedSequence:
        def __getattr__(self, name):
            return getattr(second_service, name)

        def get(self, identifier):
            return second_service.get(identifier)

        def update(self, identifier, update):
            for _ in range(2):
                gc_results.append(
                    cas.reconcile_orphans(
                        referenced_checksums=set(),
                        delete_unreferenced=True,
                        retention_seconds=7 * 86400,
                    )
                )
            return second_service.update(identifier, update)

    plans_second = DrawingPlanService(InterleavedSequence(), payload_store=payloads)
    saved_second = await plans_second.save_source_snapshot(
        second.id, document, sequence_revision=second.revision
    )
    assert len(gc_results) == 2
    assert all(result["deleted"] == 0 for result in gc_results)
    post_commit = cas.reconcile_orphans(
        referenced_checksums=set(),
        delete_unreferenced=True,
        retention_seconds=7 * 86400,
    )
    assert post_commit["deleted"] == 0
    restored_first = await plans_first.get_source_snapshot(
        first.id, snapshot_sha256=saved_first["snapshot_sha256"]
    )
    restored_second = await plans_second.get_source_snapshot(
        second.id, snapshot_sha256=saved_second["snapshot_sha256"]
    )
    assert restored_first["source_document"] == document
    assert restored_second["source_document"] == document
    assert _markers(cas) == []


@pytest.mark.asyncio
async def test_failed_forget_keeps_publication_marker(tmp_path, monkeypatch):
    """forget 失敗時は marker を残し、stale GC から成功済み保存を守る。"""

    cas = CasStorage(tmp_path / "isolated-cas")
    payloads = DrawingPlanPayloadStore(cas)
    document = _document()
    abandoned = payloads.put(document)
    with patch("generation_studio.storage.time.time", return_value=time.time() - 8 * 86400):
        cas.record_orphan(
            abandoned["storage_key"], abandoned["checksum"], reason="synthetic-old-failed-save"
        )
    original = _service()
    sequence = _create_sequence(original)
    plans = DrawingPlanService(original, payload_store=payloads)

    def fail_forget(_checksum):
        raise OSError("synthetic journal replacement failure")

    monkeypatch.setattr(cas, "forget_orphan", fail_forget)
    saved = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    markers = _markers(cas)
    assert len(markers) == 1
    gc_result = cas.reconcile_orphans(
        referenced_checksums=set(),
        delete_unreferenced=True,
        retention_seconds=7 * 86400,
    )
    assert gc_result["deleted"] == 0
    restored = await plans.get_source_snapshot(
        sequence.id, snapshot_sha256=saved["snapshot_sha256"]
    )
    assert restored["source_document"] == document
    monkeypatch.undo()
    with patch("generation_studio.storage.time.time", return_value=time.time() + 8 * 86400):
        fresh = cas.reconcile_orphans(
            referenced_checksums={saved["payload_checksum"]},
            delete_unreferenced=True,
            retention_seconds=7 * 86400,
        )
    assert fresh["deleted"] == 0
    assert _markers(cas) == []
    assert restored["source_document"] == document
