"""作画計画 payload の GC 参照集合と worker 合流の unit 受入。"""

from __future__ import annotations

import hashlib
import time
from unittest.mock import patch

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.drawing_plan_retention import (
    DrawingPlanRetentionError,
    collect_drawing_plan_checksums,
)
from generation_studio.storage import CasStorage

from apps.worker.runner import StudioWorker


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ref(checksum: str) -> dict[str, object]:
    return {
        "storage_key": f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}",
        "checksum": checksum,
        "byte_size": 3,
    }


def _present(cas: CasStorage, obj: object) -> bool:
    try:
        return bool(cas.verify(obj.storage_key, obj.checksum))
    except Exception:  # noqa: BLE001
        return False


def test_collect_current_versions_source_document_and_snapshots():
    plan_current = _sha("plan-current")
    plan_old = _sha("plan-old")
    document = _sha("document")
    snapshot_current = _sha("snapshot-current")
    snapshot_old = _sha("snapshot-old")
    provenance = {
        "drawing_plan": {
            "current": {"revision": 2, "payload": _ref(plan_current)},
            "versions": [{"revision": 1, "payload": _ref(plan_old)}],
            "source_document": {**_ref(document), "snapshot_sha256": "snap"},
        },
        "drawing_plan_source": {
            "current": {"revision": 2, "payload": _ref(snapshot_current)},
            "versions": [{"revision": 1, "payload": _ref(snapshot_old)}],
        },
        "external_keep": {"test": True},
    }
    assert collect_drawing_plan_checksums([provenance]) == {
        plan_current,
        plan_old,
        document,
        snapshot_current,
        snapshot_old,
    }


def test_collect_ignores_legacy_inline_entries():
    """正当な旧 inline 形式の版だけが集計対象外になる。"""

    good = _sha("good")
    provenance = {
        "drawing_plan": {
            "current": {"revision": 1, "plan": {"schema": "drawing_plan.v1"}},
            "versions": [
                {"revision": 0, "plan": {"schema": "drawing_plan.v1"}},
                {"revision": 0, "payload": _ref(good)},
            ],
        },
        "drawing_plan_source": {
            "current": {"revision": 1, "plan": {"schema": "drawing_plan_source.v1"}},
            "versions": [],
        },
    }
    assert collect_drawing_plan_checksums([provenance, None, {}]) == {good}


@pytest.mark.parametrize(
    "provenance",
    [
        # 既知の payload 参照が破損している場合は、その版だけ飛ばさず止める。
        {"drawing_plan": {"current": {"payload": {"checksum": None}}, "versions": []}},
        {"drawing_plan": {"current": {"payload": {"checksum": "not-hex"}}, "versions": []}},
        {"drawing_plan": {"current": {"payload": "not-a-mapping"}, "versions": []}},
        {
            "drawing_plan": {
                "current": {
                    "payload": {
                        "storage_key": "objects/sha256/bad",
                        "checksum": None,
                        "byte_size": 1,
                    }
                },
                "versions": [],
            }
        },
        # payload 参照も inline plan も持たない版は破損として止める。
        {"drawing_plan": {"current": {"revision": 1}, "versions": []}},
        {"drawing_plan": {"current": {"plan": "not-a-mapping"}, "versions": []}},
        # envelope / current / versions の型・schema 不一致は破損として止める。
        {"drawing_plan": {"current": "not-a-mapping", "versions": []}},
        {"drawing_plan": {"current": None, "versions": ["not-a-mapping"]}},
        {"drawing_plan": {"current": None, "versions": "not-a-list"}},
        {"drawing_plan_source": "not-a-mapping"},
        # source_document 参照の破損も止める。
        {
            "drawing_plan": {
                "current": {"revision": 1, "payload": _ref(_sha("good"))},
                "source_document": {"checksum": "not-hex"},
                "versions": [],
            }
        },
    ],
)
def test_collect_raises_on_corrupt_known_envelope_or_reference(provenance):
    with pytest.raises(DrawingPlanRetentionError):
        collect_drawing_plan_checksums([provenance])


def test_collect_deduplicates_across_provenances():
    checksum = _sha("shared")
    first = {"drawing_plan": {"current": {"payload": _ref(checksum)}, "versions": []}}
    second = {"drawing_plan_source": {"current": {"payload": _ref(checksum)}, "versions": []}}
    assert collect_drawing_plan_checksums([first, second]) == {checksum}


class _FakeStore:
    """Asset / drawing-plan 参照集合を返す worker 用 fake store。"""

    def __init__(self, *, assets=frozenset(), plans=frozenset(), fail_plans=False, has_plans=True):
        self._assets = set(assets)
        self._plans = set(plans)
        self._fail_plans = fail_plans
        self._has_plans = has_plans

    async def list_asset_checksums(self, scope=None):
        return set(self._assets)

    async def list_drawing_plan_checksums(self, scope=None):
        if self._fail_plans:
            raise RuntimeError("drawing-plan reference snapshot failed")
        return set(self._plans)


class _FakeStoreWithoutPlans:
    """drawing-plan 参照集合を持たない旧 store。"""

    def __init__(self, *, assets=frozenset()):
        self._assets = set(assets)

    async def list_asset_checksums(self, scope=None):
        return set(self._assets)


def _worker_scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_retention_test",
        session_id="ses_retention_test",
        workspace_id="wsp_retention_test",
        project_id="prj_retention_test",
        role=MembershipRole.WORKER,
    )


def _make_worker(store, cas: CasStorage) -> StudioWorker:
    worker = StudioWorker(store=store, adapter=None, storage=cas, scope=_worker_scope())
    worker._last_storage_reconcile = 0.0
    return worker


@pytest.mark.asyncio
async def test_reconcile_storage_keeps_drawing_plan_payloads_and_collects_true_orphan(tmp_path):
    cas = CasStorage(tmp_path / "cas")
    plan_obj = cas.ingest(b'{"plan": "current"}', mime_type="application/json")
    asset_obj = cas.ingest(b'{"asset": "image"}', mime_type="application/json")
    orphan_obj = cas.ingest(b'{"orphan": true}', mime_type="application/json")
    store = _FakeStore(assets={asset_obj.checksum}, plans={plan_obj.checksum})
    worker = _make_worker(store, cas)
    now = time.time()
    with patch("generation_studio.storage.time.time", return_value=now + 8 * 86400):
        first = await worker.reconcile_storage()
    assert first["journaled"] == 1
    assert first["deleted"] == 0
    assert _present(cas, plan_obj)
    assert _present(cas, asset_obj)
    assert _present(cas, orphan_obj)
    worker._last_storage_reconcile = 0.0
    with patch("generation_studio.storage.time.time", return_value=now + 16 * 86400):
        second = await worker.reconcile_storage()
    assert second["scanned"] == 1
    assert second["deleted"] == 1
    assert _present(cas, plan_obj)
    assert _present(cas, asset_obj)
    assert not _present(cas, orphan_obj)


@pytest.mark.asyncio
async def test_reconcile_storage_fails_closed_when_plan_reference_snapshot_fails(tmp_path):
    cas = CasStorage(tmp_path / "cas")
    orphan_obj = cas.ingest(b'{"orphan": true}', mime_type="application/json")
    store = _FakeStore(fail_plans=True)
    worker = _make_worker(store, cas)
    now = time.time()
    with (
        patch("generation_studio.storage.time.time", return_value=now + 16 * 86400),
        pytest.raises(RuntimeError),
    ):
        await worker.reconcile_storage()
    assert _present(cas, orphan_obj)


@pytest.mark.asyncio
async def test_reconcile_storage_skips_tick_without_plan_reference_provider(tmp_path):
    cas = CasStorage(tmp_path / "cas")
    orphan_obj = cas.ingest(b'{"orphan": true}', mime_type="application/json")
    store = _FakeStoreWithoutPlans()
    worker = _make_worker(store, cas)
    now = time.time()
    with patch("generation_studio.storage.time.time", return_value=now + 16 * 86400):
        assert await worker.reconcile_storage() is None
    assert _present(cas, orphan_obj)
