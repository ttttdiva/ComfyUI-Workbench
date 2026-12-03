"""RunStore projection connection: unit tests (no PostgreSQL).

Covers the domain refresh discovery (fake discovery hook) and the
fail-closed receipt check in the execution boundary.
"""

from __future__ import annotations

import asyncio
from typing import Any

from tests.backend.test_drawing_plan_execution import (
    _Queue,
    _doc,
    _page,
    _panel,
    _plan,
    _setup,
)
from tests.backend.test_drawing_plan_execution_review import setup as review_setup


def _single_page_plan(doc: dict[str, Any]) -> dict[str, Any]:
    return _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])])


def _receipt(request: Any, *, status: str = "queued", output_version_ids: tuple[str, ...] = ()) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "run_id": request.run_id,
        "status": status,
        "request_json": request.to_request_dict(),
    }
    if output_version_ids:
        receipt["output_version_ids"] = list(output_version_ids)
    return receipt


def test_discovery_attaches_queued_run_on_refresh() -> None:
    queue = _Queue()
    sequences, svc, seq_id, revision = _setup(_single_page_plan(_doc()), queue=queue)
    result = asyncio.run(svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision))
    assert result["pages"][0]["status"] == "queued", result
    request = queue.requests[0]
    assert request.scene_id == "sqi_pg1", request
    # The Run was queued but never projected into item history.
    assert sequences.get(seq_id).items[0].runs == ()
    sequences.async_run_discovery_hook = lambda _sequence_id: [_receipt(request)]
    refreshed = asyncio.run(sequences.refresh_runs_async(seq_id))
    item = refreshed.items[0]
    assert [run.run_id for run in item.runs] == [request.run_id]
    assert item.runs[0].status == "queued"
    # A second refresh does not duplicate the Run.
    again = asyncio.run(sequences.refresh_runs_async(seq_id))
    assert len(again.items[0].runs) == 1


def test_discovery_ignores_run_with_same_key_but_other_run_id() -> None:
    queue = _Queue()
    sequences, svc, seq_id, revision = _setup(_single_page_plan(_doc()), queue=queue)
    asyncio.run(svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision))
    request = queue.requests[0]
    sequences.async_run_discovery_hook = lambda _sequence_id: [_receipt(request)]
    asyncio.run(sequences.refresh_runs_async(seq_id))
    assert len(sequences.get(seq_id).items[0].runs) == 1
    # Same idempotency key under a different run id is the same operation.
    other = dict(_receipt(request))
    other["run_id"] = "run_other00000000000000000000000001"
    sequences.async_run_discovery_hook = lambda _sequence_id: [other]
    again = asyncio.run(sequences.refresh_runs_async(seq_id))
    assert len(again.items[0].runs) == 1
    assert again.items[0].runs[0].run_id == request.run_id


def test_discovery_ignores_bare_page_id_run() -> None:
    queue = _Queue()
    sequences, svc, seq_id, revision = _setup(_single_page_plan(_doc()), queue=queue)
    asyncio.run(svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision))
    request = queue.requests[0]
    # A Run whose stored request names a bare page id (no Sequence item)
    # is not turned into item history by discovery.
    bare = request.model_copy(
        update={
            "run_id": request.run_id + "_bare",
            "scene_id": "pg9",
            "idempotency_key": request.idempotency_key + "-bare",
        }
    )
    sequences.async_run_discovery_hook = lambda _sequence_id: [_receipt(bare)]
    refreshed = asyncio.run(sequences.refresh_runs_async(seq_id))
    assert len(refreshed.items) == 1
    assert refreshed.items[0].runs == ()


def test_discovery_repairs_lineage_when_parent_arrives_later() -> None:
    queue = _Queue()
    sequences, svc, seq_id, revision = _setup(_single_page_plan(_doc()), queue=queue)
    asyncio.run(svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision))
    parent = queue.requests[0]
    child = parent.model_copy(
        update={
            "run_id": parent.run_id + "_child",
            "idempotency_key": parent.idempotency_key + "-child",
            "regeneration_of_run_id": parent.run_id,
        }
    )
    child_receipt = _receipt(child, status="succeeded", output_version_ids=("outv_child",))
    parent_receipt = _receipt(parent, status="succeeded", output_version_ids=("outv_parent",))
    # The child is discovered first, while its parent is not yet known.
    sequences.async_run_discovery_hook = lambda _sequence_id: [child_receipt]
    asyncio.run(sequences.refresh_runs_async(seq_id))
    # Once the parent arrives, the child's lineage is restored from it.
    sequences.async_run_discovery_hook = lambda _sequence_id: [child_receipt, parent_receipt]
    refreshed = asyncio.run(sequences.refresh_runs_async(seq_id))
    projected = next(run for run in refreshed.items[0].runs if run.run_id == child.run_id)
    assert projected.parent_output_version_ids == ("outv_parent",)


def test_discovery_projects_outputs_so_adopt_works() -> None:
    queue = _Queue()
    sequences, svc, seq_id, revision = _setup(_single_page_plan(_doc()), queue=queue)
    asyncio.run(svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision))
    request = queue.requests[0]
    sequences.async_run_discovery_hook = lambda _sequence_id: [
        _receipt(request, status="succeeded", output_version_ids=("outv_adopted",))
    ]
    refreshed = asyncio.run(sequences.refresh_runs_async(seq_id))
    item = refreshed.items[0]
    assert [output.output_version_id for output in item.outputs] == ["outv_adopted"]
    adopted = sequences.adopt_output(seq_id, "sqi_pg1", "outv_adopted")
    adopted_item = next(entry for entry in adopted.items if entry.item_id == "sqi_pg1")
    assert adopted_item.overrides.get("adopted_output_version_id") == "outv_adopted"
    assert len(adopted_item.runs) == 1


def test_unverifiable_receipt_is_not_reused() -> None:
    async def _run() -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
        calls: list[Any] = []

        def queue(request: Any) -> dict[str, Any]:
            calls.append(request)
            return {"run_id": request.run_id, "status": "queued"}

        seq_id, revision, svc = await review_setup(
            queue, lookup=lambda _key: {"run_id": "run_bogus", "status": "queued"}
        )
        first = await svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision)
        second = await svc.execute(seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision)
        return first, second, calls

    first, second, calls = asyncio.run(_run())
    assert first["pages"][0]["status"] == "unknown", first
    assert first["pages"][0]["error"]["code"] == "receipt_unverifiable", first
    assert second["pages"][0]["status"] == "unknown", second
    assert calls == []
