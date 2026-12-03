"""B追補 1794018724 の境界テスト: 未接続ページは queue 前に全体拒否。

- ページ item を1つも持たない単独 Sequence も例外としない。
- prepare/execute とも同じ対応検証を行う。
- 既存 73 の短文→6枚の StoryboardAutomation は別経路で、本境界の
  対象外。ここでは対応 item を持つ 6ページ計画が従来どおり全ページ
  queue されることを確認する。
- 実外部 LLM・課金生成・実 DB は使わない。
"""

from __future__ import annotations

import asyncio

import pytest

from generation_studio.drawing_plan_execution import DrawingPlanExecutionError
from tests.backend.test_drawing_plan_execution import (
    _Queue,
    _doc,
    _page,
    _panel,
    _plan,
    _setup,
)


def _two_page_plan(doc, *, render_method="page_direct"):
    plan = _plan(
        doc,
        [
            _page("pg1", 1, [_panel("pn1", 1, doc)]),
            _page("pg2", 2, [_panel("pn2", 1, doc)]),
        ],
        characters=[],
    )
    plan["render_method"] = render_method
    return plan


def test_zero_page_items_rejects_whole_execution_before_queue() -> None:
    doc = _doc()
    queue = _Queue()
    # Sequence は item を持つが、ページに対応する item は1つも無い。
    _, service, sequence_id, revision = _setup(
        _two_page_plan(doc), item_id="sqi_other", queue=queue
    )
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.execute(
                sequence_id, confirm=True, expected_sequence_revision=revision
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg1", "pg2"]
    # connected_item_ids は Sequence の全 sqi_ item（対応するページは無い）。
    assert excinfo.value.details["connected_item_ids"] == ["sqi_other"]
    assert queue.requests == []


def test_zero_page_items_rejects_prepare_before_queue() -> None:
    doc = _doc()
    queue = _Queue()
    _, service, sequence_id, revision = _setup(
        _two_page_plan(doc), item_id="sqi_other", queue=queue
    )
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.prepare_execution(
                sequence_id, confirm=True, expected_sequence_revision=revision
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg1", "pg2"]
    assert queue.requests == []


def test_partial_shortage_rejects_whole_execution_before_queue() -> None:
    doc = _doc()
    queue = _Queue()
    # sqi_pg1 のみ。pg2 に対応する item は無い。
    _, service, sequence_id, revision = _setup(_two_page_plan(doc), queue=queue)
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.execute(
                sequence_id, confirm=True, expected_sequence_revision=revision
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg2"]
    assert excinfo.value.details["connected_item_ids"] == ["sqi_pg1"]
    assert queue.requests == []


def test_partial_shortage_rejects_prepare_before_queue() -> None:
    doc = _doc()
    queue = _Queue()
    _, service, sequence_id, revision = _setup(_two_page_plan(doc), queue=queue)
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.prepare_execution(
                sequence_id, confirm=True, expected_sequence_revision=revision
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg2"]
    assert queue.requests == []


def test_individual_panel_without_item_is_rejected() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _two_page_plan(doc, render_method="individual_panels")
    _, service, sequence_id, revision = _setup(
        plan, item_id="sqi_other", queue=queue
    )
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.execute(
                sequence_id,
                page_ids=["pg1"],
                confirm=True,
                expected_sequence_revision=revision,
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg1"]
    assert queue.requests == []


def test_individual_panel_with_item_queues_each_panel() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(
        doc,
        [_page("pg1", 1, [_panel("pn1", 1, doc), _panel("pn2", 2, doc)])],
        characters=[],
    )
    plan["render_method"] = "individual_panels"
    _, service, sequence_id, revision = _setup(plan, queue=queue)
    result = asyncio.run(
        service.execute(
            sequence_id,
            page_ids=["pg1"],
            confirm=True,
            expected_sequence_revision=revision,
        )
    )
    assert [page["status"] for page in result["pages"]] == ["queued", "queued"]
    assert {page["item_id"] for page in result["pages"]} == {"sqi_pg1"}
    assert len(queue.requests) == 2


def test_six_connected_pages_queue_unchanged() -> None:
    doc = _doc()
    queue = _Queue()
    pages = [_page(f"pg{i}", i, [_panel(f"pn{i}", 1, doc)]) for i in range(1, 7)]
    plan = _plan(doc, pages, characters=[])
    _, service, sequence_id, revision = _setup(
        plan,
        queue=queue,
        extra_item_ids=tuple(f"sqi_pg{i}" for i in range(2, 7)),
    )
    result = asyncio.run(
        service.execute(sequence_id, confirm=True, expected_sequence_revision=revision)
    )
    assert [page["status"] for page in result["pages"]] == ["queued"] * 6
    assert [request.scene_id for request in queue.requests] == [
        f"sqi_pg{i}" for i in range(1, 7)
    ]
    assert result["status"] == "done"

def test_individual_panel_without_item_is_rejected_by_prepare() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _two_page_plan(doc, render_method="individual_panels")
    _, service, sequence_id, revision = _setup(
        plan, item_id="sqi_other", queue=queue
    )
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.prepare_execution(
                sequence_id,
                page_ids=["pg1"],
                confirm=True,
                expected_sequence_revision=revision,
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg1"]
    assert queue.requests == []


def test_filtered_partial_shortage_rejects_whole_execution() -> None:
    doc = _doc()
    queue = _Queue()
    # page_ids で pg1/pg2 を指定しても、pg2 未対応なら指定全体を拒否する。
    _, service, sequence_id, revision = _setup(_two_page_plan(doc), queue=queue)
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(
            service.execute(
                sequence_id,
                page_ids=["pg1", "pg2"],
                confirm=True,
                expected_sequence_revision=revision,
            )
        )
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg2"]
    assert queue.requests == []
