"""専用使い捨てPostgreSQLでのみ作画計画 payload の GC 保持を確認する。

独立再現 (gc-independent-repro.py) と同じ合成経過 (8日後に journal、
16日後に 2回目の回収) で、正式 PG 参照集合が現行/旧原稿/計画を守り、
無関係の真 orphan だけを従来どおり回収することを示す。
"""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from unittest.mock import patch

import pytest
from generation_studio import models as generation_studio_models
from generation_studio.domain import MembershipRole
from generation_studio.drawing_plan import DrawingPlanPayloadStore, DrawingPlanService
from generation_studio.drawing_plan_retention import (
    DrawingPlanRetentionError,
    collect_drawing_plan_checksums,
)
from generation_studio.manuscript_source import build_manuscript_source
from generation_studio.repository import PostgresRunStore
from generation_studio.sequence import SequenceConflict
from generation_studio.sequence_postgres import PostgresSequenceService
from generation_studio.storage import CasStorage
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.worker.runner import StudioWorker
from tests.backend.test_drawing_plan import TEXT_A, TEXT_B, SelectionRegistry, _document, _plan
from tests.backend.test_drawing_plan_postgres_acceptance import _scope

_DATABASE_URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not _DATABASE_URL, reason="disposable PG required")


def _document_v2():
    snapshot = {
        "work": {"id": "w1", "title": "星の旅"},
        "episodes": [
            {
                "id": "a",
                "title": "出発",
                "body": TEXT_A + "改訂。",
                "body_etag": "etag-a2",
                "current_rev_no": 4,
            },
            {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
        ],
        "characters": [],
    }
    return build_manuscript_source(snapshot, "w1", "snapshot-sha-v2")


def _document_uncommitted():
    snapshot = {
        "work": {"id": "w1", "title": "星の旅"},
        "episodes": [
            {
                "id": "a",
                "title": "出発",
                "body": TEXT_A + "未保存。",
                "body_etag": "etag-a3",
                "current_rev_no": 5,
            },
            {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
        ],
        "characters": [],
    }
    return build_manuscript_source(snapshot, "w1", "snapshot-sha-uncommitted")


def _present(cas: CasStorage, obj) -> bool:
    # cas.ingest は属性を持つ object、payload_store.put は dict を返す。
    if isinstance(obj, dict):
        storage_key = obj["storage_key"]
        checksum = obj["checksum"]
    else:
        storage_key = obj.storage_key
        checksum = obj.checksum
    try:
        return bool(cas.verify(storage_key, checksum))
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.asyncio
async def test_drawing_plan_gc_keeps_referenced_payloads_across_scopes(tmp_path):
    url = make_url(_DATABASE_URL)
    assert url.host == "127.0.0.1" and url.database == "core_contract_fixture"
    engine = create_async_engine(_DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    cas = CasStorage(tmp_path / "synthetic-cas")
    payload_store = DrawingPlanPayloadStore(cas)
    try:
        def fresh(scope=None):
            return PostgresSequenceService(
                factory, selection_resolver=SelectionRegistry()
            ).for_scope(scope or _scope())

        # Sequence A (fixture project): snapshot v1 -> plan v1 -> plan v2 -> snapshot v2。
        service_a = fresh()
        seq_a = await service_a.create(
            {
                "id": "seq_drawing_plan_retention_a",
                "title": "作画計画の GC 保持受入 A",
                "image_model_selection_id": "ims_fake",
                "items": [
                    {
                        "item_id": "sqi_retention_a",
                        "title": "保持する既存場面",
                        "description": "合成データ",
                        "visual_prompt": "geometric shapes",
                    }
                ],
            }
        )
        plans_a = DrawingPlanService(service_a, payload_store=payload_store)
        doc_v1 = _document()
        snap1 = await plans_a.save_source_snapshot(
            seq_a.id, doc_v1, sequence_revision=seq_a.revision
        )
        plan1 = await DrawingPlanService(
            fresh(), payload_store=payload_store
        ).save_drawing_plan(seq_a.id, _plan(doc_v1), sequence_revision=snap1["sequence_revision"])
        edited = deepcopy(_plan(doc_v1))
        edited["title"] = "編集後の合成計画"
        plan2 = await DrawingPlanService(
            fresh(), payload_store=payload_store
        ).save_drawing_plan(seq_a.id, edited, sequence_revision=plan1["sequence_revision"])
        doc_v2 = _document_v2()
        snap2 = await DrawingPlanService(
            fresh(), payload_store=payload_store
        ).save_source_snapshot(seq_a.id, doc_v2, sequence_revision=plan2["sequence_revision"])

        # Sequence B (異 project): 同じ参照集合に全 scope で含まれること。
        # Sequence B は fixture とは別 project に置くため、fixture seed が
        # 作る project とは別に project 行を先に作る (canvases の FK)。
        async with factory() as session:
            session.add(
                generation_studio_models.Project(
                    id="prj_drawing_plan_retention_b",
                    workspace_id=_scope().workspace_id,
                    name="GC 保持受入 B",
                    archived=False,
                )
            )
            await session.commit()
        scope_b = _scope().model_copy(update={"project_id": "prj_drawing_plan_retention_b"})
        service_b = fresh(scope_b)
        seq_b = await service_b.create(
            {
                "id": "seq_drawing_plan_retention_b",
                "title": "作画計画の GC 保持受入 B",
                "image_model_selection_id": "ims_fake",
                "items": [
                    {
                        "item_id": "sqi_retention_b",
                        "title": "別 project の場面",
                        "description": "合成データ",
                        "visual_prompt": "geometric shapes",
                    }
                ],
            }
        )
        plans_b = DrawingPlanService(service_b, payload_store=payload_store)
        snap_b = await plans_b.save_source_snapshot(
            seq_b.id, doc_v1, sequence_revision=seq_b.revision
        )
        # B の計画は A の計画 v1 と内容が同一だと content-addressed で
        # 同じ checksum になるため、title を変えて別 payload にする。
        plan_b_doc = deepcopy(_plan(doc_v1))
        plan_b_doc["title"] = "別 project の合成計画"
        plan_b = await DrawingPlanService(
            fresh(scope_b), payload_store=payload_store
        ).save_drawing_plan(seq_b.id, plan_b_doc, sequence_revision=snap_b["sequence_revision"])

        # Sequence C: 壊れた plan envelope と有効な source snapshot を持つ。
        # 壊れた参照は集計で飛ばさず、参照 snapshot 全体の完全性が不明と
        # して削除を止める (fail closed)。有効な参照だけを残して集計を続
        # けることはしない。
        service_c = fresh()
        seq_c = await service_c.create(
            {
                "id": "seq_drawing_plan_retention_c",
                "title": "作画計画の GC 保持受入 C",
                "image_model_selection_id": "ims_fake",
                "items": [
                    {
                        "item_id": "sqi_retention_c",
                        "title": "壊れた参照の場面",
                        "description": "合成データ",
                        "visual_prompt": "geometric shapes",
                    }
                ],
            }
        )
        snap_c = await DrawingPlanService(
            service_c, payload_store=payload_store
        ).save_source_snapshot(seq_c.id, doc_v1, sequence_revision=seq_c.revision)
        assert snap_c["snapshot_sha256"] == doc_v1["snapshot_sha256"]
        current_c = await fresh().get(seq_c.id)
        await service_c.update(
            seq_c.id,
            {
                "provenance": {
                    "drawing_plan": {
                        "current": None,
                        "versions": ["junk", {"payload": {"checksum": "not-hex"}}],
                    }
                },
                "revision": current_c.revision,
            },
        )

        # 壊れた envelope がある間は参照集合の取得自体が止まり、worker の
        # 回収も削除なしで止まる。参照済みの現行/旧原稿/計画は全て残る。
        run_store = PostgresRunStore(factory)
        with pytest.raises(DrawingPlanRetentionError):
            await run_store.list_drawing_plan_checksums(None)
        worker_broken = StudioWorker(
            store=run_store,
            adapter=None,
            storage=cas,
            scope=_scope(MembershipRole.WORKER),
        )
        worker_broken._last_storage_reconcile = 0.0
        broken_now = time.time()
        with (
            patch("generation_studio.storage.time.time", return_value=broken_now + 16 * 86400),
            pytest.raises(DrawingPlanRetentionError),
        ):
            await worker_broken.reconcile_storage()
        reloaded_after_broken = await DrawingPlanService(
            fresh(), payload_store=payload_store
        ).get_drawing_plan(seq_a.id)
        assert reloaded_after_broken["plan_sha256"] == plan2["plan_sha256"]
        # 壊れた envelope を有効な空の envelope へ戻し、以降の受入を続ける。
        # canvas_revisions は append-only の履歴で参照集合は全 revision を
        # 集計するため、update による復元だけでは古い破損 envelope が残り
        # 参照集合は不完全のままになる。破損行は子 revision から参照されて
        # おり削除できないため、合成で注入した破損 envelope 自体を有効な
        # 空の envelope へ書き戻して修復する（製品の履歴削除ではない）。
        current_c = await fresh().get(seq_c.id)
        await service_c.update(
            seq_c.id,
            {
                "provenance": {
                    "drawing_plan": {"current": None, "versions": []},
                },
                "revision": current_c.revision,
            },
        )
        async with factory() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT id, graph_json FROM canvas_revisions "
                        "WHERE graph_json::text LIKE '%junk%'"
                    )
                )
            ).all()
            assert rows, "injected corrupt revision row not found"
            for row_id, graph in rows:
                changed = False
                for node in graph.get("nodes", []):
                    sequence = (node.get("payload") or {}).get("generation_sequence") or {}
                    provenance = sequence.get("provenance") or {}
                    envelope = provenance.get("drawing_plan")
                    if (
                        isinstance(envelope, dict)
                        and envelope.get("versions")
                        == ["junk", {"payload": {"checksum": "not-hex"}}]
                    ):
                        provenance["drawing_plan"] = {"current": None, "versions": []}
                        changed = True
                if changed:
                    await session.execute(
                        text(
                            "UPDATE canvas_revisions SET graph_json = :graph "
                            "WHERE id = :id"
                        ),
                        {"graph": json.dumps(graph), "id": row_id},
                    )
            await session.commit()

        # 保存途中失敗: 古い revision の保存は競合で止まり、既存版は変わらない。
        with pytest.raises(SequenceConflict):
            await DrawingPlanService(
                fresh(), payload_store=payload_store
            ).save_drawing_plan(seq_a.id, _plan(doc_v1), sequence_revision=seq_a.revision)
        assert (await fresh().get(seq_a.id)).revision == snap2["sequence_revision"]

        # 真 orphan 2件: 直接 ingest したものと、provenance へ commit されず
        # put だけされたもの (保存途中失敗の残骸に相当)。
        orphan = cas.ingest(b'{"synthetic_orphan":true}', mime_type="application/json")
        uncommitted_doc = _document_uncommitted()
        uncommitted = payload_store.put(uncommitted_doc)

        # 正式 PG 参照集合: 全 scope で A/B/C の payload を含み、
        # scope 指定では他 project を含まないこと。
        run_store = PostgresRunStore(factory)
        referenced = await run_store.list_drawing_plan_checksums(None)
        provenance_a = (await fresh().get(seq_a.id)).provenance
        provenance_b = (await fresh(scope_b).get(seq_b.id)).provenance
        provenance_c = (await fresh().get(seq_c.id)).provenance
        expected_a = collect_drawing_plan_checksums([provenance_a])
        expected_b = collect_drawing_plan_checksums([provenance_b])
        expected_c = collect_drawing_plan_checksums([provenance_c])
        assert expected_a and expected_a <= referenced
        assert expected_b and expected_b <= referenced
        assert expected_c and expected_c <= referenced
        assert expected_c <= expected_a  # C の snapshot は A の原稿 v1 と同一内容
        scoped_a = await run_store.list_drawing_plan_checksums(_scope())
        assert expected_a <= scoped_a
        # B の計画 payload は A の scope には含まれない (原稿 v1 の checksum は
        # A と共有のため、計画 checksum で scope 分離を確認する)。
        plan_b_checksum = provenance_b["drawing_plan"]["current"]["payload"]["checksum"]
        assert plan_b_checksum in referenced
        assert plan_b_checksum not in scoped_a

        # 実 worker 経由の 2pass 回収 (独立再現と同じ 8日/16日経過)。
        worker = StudioWorker(
            store=run_store,
            adapter=None,
            storage=cas,
            scope=_scope(MembershipRole.WORKER),
        )
        worker._last_storage_reconcile = 0.0
        now = time.time()
        with patch("generation_studio.storage.time.time", return_value=now + 8 * 86400):
            first = await worker.reconcile_storage()
        assert first["journaled"] == 2
        assert first["deleted"] == 0
        assert _present(cas, orphan)
        assert _present(cas, uncommitted)
        worker._last_storage_reconcile = 0.0
        with patch("generation_studio.storage.time.time", return_value=now + 16 * 86400):
            second = await worker.reconcile_storage()
        assert second["scanned"] == 2
        assert second["deleted"] == 2
        assert not _present(cas, orphan)
        assert not _present(cas, uncommitted)

        # 再起動相当 (fresh service) でも現行/旧原稿/計画が全て読めること。
        reloaded_a = await DrawingPlanService(fresh(), payload_store=payload_store).get_drawing_plan(seq_a.id)
        assert reloaded_a["plan_sha256"] == plan2["plan_sha256"]
        assert reloaded_a["plan_revision"] == 2
        assert reloaded_a["plan"]["source_document"] == doc_v1
        old_snapshot = await DrawingPlanService(fresh(), payload_store=payload_store).get_source_snapshot(
            seq_a.id, snapshot_sha256=doc_v1["snapshot_sha256"]
        )
        assert old_snapshot["source_document"] == doc_v1
        latest_snapshot = await DrawingPlanService(fresh(), payload_store=payload_store).get_source_snapshot(seq_a.id)
        assert latest_snapshot["source_document"] == doc_v2
        reloaded_b = await DrawingPlanService(fresh(scope_b), payload_store=payload_store).get_drawing_plan(seq_b.id)
        assert reloaded_b["plan_sha256"] == plan_b["plan_sha256"]
        reloaded_c = await DrawingPlanService(fresh(), payload_store=payload_store).get_source_snapshot(
            seq_c.id, snapshot_sha256=doc_v1["snapshot_sha256"]
        )
        assert reloaded_c["source_document"] == doc_v1

        # 保存途中失敗の再試行: 同じ内容は同じ checksum で再作成され、保存できる。
        current_a = await fresh().get(seq_a.id)
        retried = await DrawingPlanService(
            fresh(), payload_store=payload_store
        ).save_source_snapshot(
            seq_a.id, uncommitted_doc, sequence_revision=current_a.revision
        )
        assert retried["snapshot_sha256"] == uncommitted_doc["snapshot_sha256"]
        assert _present(cas, uncommitted)
    finally:
        await engine.dispose()
