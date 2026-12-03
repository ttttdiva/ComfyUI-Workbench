"""Independent review tests: no external provider, GPU, DB, or existing data."""

from __future__ import annotations

import pytest
from generation_studio.drawing_plan import DrawingPlanService, validate_drawing_plan
from generation_studio.drawing_plan_execution import DrawingPlanExecutionService
from generation_studio.manuscript_source import build_manuscript_source
from generation_studio.sequence import InMemorySequenceStore, SequenceService


class Registry:
    def resolve(self, selection_id):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {},
        }


async def setup(queue, lookup=None):
    seqs = SequenceService(store=InMemorySequenceStore(), selection_resolver=Registry())
    seq = seqs.create(
        {
            "id": "seq_review",
            "title": "Review",
            "image_model_selection_id": "ims_fake",
            # B追補 1794018724: 対象ページの sqi_pg1 / sqi_pg2 を用意する。
            # 旧 sqi_review は generic な item で、製品互換要件ではない。
            "items": [
                {
                    "item_id": "sqi_pg1",
                    "title": "Page 1",
                    "description": "river",
                    "visual_prompt": "river",
                },
                {
                    "item_id": "sqi_pg2",
                    "title": "Page 2",
                    "description": "river",
                    "visual_prompt": "river",
                },
            ],
        }
    )
    doc = build_manuscript_source(
        {
            "work": {"id": "w_review", "title": "River"},
            "episodes": [
                {
                    "id": "e_review",
                    "title": "River",
                    "body": "The river flows. The sun sets.",
                    "current_rev_no": 1,
                }
            ],
            "characters": [],
        },
        "w_review",
        "review-snapshot",
    )
    passage = doc["passages"][0]
    source_range = {
        "episode_id": "e_review",
        "start": 0,
        "end": len(passage["text"]),
        "text_sha256": passage["text_sha256"],
    }
    plan = {
        "schema": "drawing_plan.v1",
        "plan_id": "dp_review",
        "title": "Silent river",
        "mode": "manga",
        "render_method": "page_direct",
        "dialogue_policy": "faithful",
        "source_document": doc,
        "source_ranges": [source_range],
        "characters": [],
        "utterances": [],
        "utterance_inventory_status": "confirmed",
        "unconfirmed_utterances": [],
        "adaptation_decisions": [],
        "pages": [
            {
                "id": f"pg{i}",
                "ordinal": i,
                "reading_direction": "rtl",
                "layout": "single",
                "panels": [
                    {
                        "id": f"pn{i}",
                        "reading_order": 1,
                        "purpose": "Landscape",
                        "instant": f"River at moment {i}",
                        "composition": "wide view",
                        "source_ranges": [source_range],
                        "appearances": [],
                        "dialogues": [],
                    }
                ],
            }
            for i in (1, 2)
        ],
    }
    validation = validate_drawing_plan(plan)
    assert validation["valid"] and not validation["needs_confirmation"], validation
    plans = DrawingPlanService(seqs)
    saved = await plans.save_drawing_plan(seq.id, plan, sequence_revision=seq.revision)
    svc = DrawingPlanExecutionService(
        plans, selection_resolver=Registry(), run_queue_hook=queue, run_lookup=lookup
    )
    return seq.id, saved["sequence_revision"], svc


@pytest.mark.asyncio
async def test_user_operation_key_is_namespaced_per_page():
    requests = []

    def queue(request):
        requests.append(request)
        return {"run_id": request.run_id, "status": "queued"}

    seq_id, revision, svc = await setup(queue)
    result = await svc.execute(
        seq_id,
        confirm=True,
        operation_idempotency_key="user-op-1",
        expected_sequence_revision=revision,
    )
    assert len(requests) == 2, result
    assert len({r.idempotency_key for r in requests}) == 2, (
        "one operation key must not collide across pages"
    )


@pytest.mark.asyncio
async def test_new_manga_requires_initial_plan_review_even_without_validation_warnings():
    requests = []

    def queue(request):
        requests.append(request)
        return {"run_id": request.run_id, "status": "queued"}

    seq_id, revision, svc = await setup(queue)
    result = await svc.execute(seq_id, expected_sequence_revision=revision)
    assert not requests, result
    assert result["status"] == "needs_confirmation"


@pytest.mark.asyncio
async def test_unknown_send_is_not_blindly_repeated_by_new_service_instance():
    calls = []

    def queue(request):
        calls.append(request.idempotency_key)
        raise TimeoutError("synthetic uncertain submission")

    seq_id, revision, svc = await setup(queue, lookup=lambda _key: None)
    first = await svc.execute(
        seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision
    )
    recreated = DrawingPlanExecutionService(
        svc.plan_service,
        selection_resolver=Registry(),
        run_queue_hook=queue,
        run_lookup=lambda _key: None,
    )
    second = await recreated.execute(
        seq_id, page_ids=["pg1"], confirm=True, expected_sequence_revision=revision
    )
    assert first["pages"][0]["status"] == "unknown"
    assert len(calls) == 1, {"calls": calls, "first": first["status"], "second": second["status"]}
