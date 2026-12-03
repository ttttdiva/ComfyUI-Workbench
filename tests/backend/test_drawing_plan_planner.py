"""作画計画のLLM生成（fake PromptStoreのみ）。

実外部LLM・実課金画像生成は行わない。計画候補の生成だけを試験し、
Sequence への保存（正式計画への採用）や画像Runは発生しないことを確認する。
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.drawing_plan import (
    DrawingPlanService,
    drawing_plan_sha256,
    validate_drawing_plan,
)
from generation_studio.drawing_plan_planner import (
    DRAWING_PLAN_PLANNER_CONTRACT_VERSION,
    DRAWING_PLAN_REQUEST_PHRASE,
    DrawingPlanPlannerError,
    DrawingPlanPlannerRequest,
    DrawingPlanPlannerScopeError,
    DrawingPlanPlannerValidationError,
    DrawingPlanPlanningPending,
    PromptStoreDrawingPlanProvider,
    _parse_drawing_plan_json,
    drawing_plan_job_sequence_id,
)
from generation_studio.llm import InMemoryPromptStore
from generation_studio.manuscript_source import build_manuscript_source, select_manuscript_ranges
from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceConflict,
    SequenceService,
)

from apps.api import drawing_plan_planning_routes as planning_routes
from apps.api.drawing_plan_planning_routes import create_drawing_plan_planning_router

TEXT_A = "朝日が昇る。\n「行こう」と旅人は言った。\n彼は歩き出した。"
TEXT_B = "海が広がっていた。波の音だけが聞こえた。"
U1_TEXT = "「行こう」と旅人は言った。"
U2_TEXT = "彼は歩き出した。"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _document():
    snapshot = {
        "work": {"id": "w1", "title": "星の旅"},
        "episodes": [
            {
                "id": "a",
                "title": "出発",
                "body": TEXT_A,
                "body_etag": "etag-a",
                "current_rev_no": 3,
            },
            {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
        ],
        "characters": [],
    }
    return build_manuscript_source(snapshot, "w1", "snapshot-sha")


def _range(document, episode_id, start, end):
    passage = next(p for p in document["passages"] if p["episode_id"] == episode_id)
    return {
        "episode_id": episode_id,
        "start": start,
        "end": end,
        "text_sha256": passage["text_sha256"],
    }


def _full_range(document, episode_id):
    passage = next(p for p in document["passages"] if p["episode_id"] == episode_id)
    return _range(document, episode_id, 0, len(passage["text"]))


def _plan(document, **overrides):
    u1_start = TEXT_A.index(U1_TEXT)
    u1_end = u1_start + len(U1_TEXT)
    u2_start = TEXT_A.index(U2_TEXT)
    u2_end = u2_start + len(U2_TEXT)
    plan = {
        "schema": "drawing_plan.v1",
        "plan_id": "dp1",
        "title": "出発の作画",
        "mode": "manga",
        "render_method": "page_direct",
        "dialogue_policy": "preserve_all",
        "source_document": document,
        "source_ranges": [_full_range(document, "a")],
        "characters": [
            {
                "id": "ch1",
                "name": "旅人",
                "appearance": "外套を着た旅人",
                "material_refs": [{"id": "mat1", "revision": 2}],
            },
        ],
        "utterances": [
            {
                "id": "u1",
                "source_ranges": [_range(document, "a", u1_start, u1_end)],
                "kind": "spoken",
                "speaker_character_id": "ch1",
            },
            {
                "id": "u2",
                "source_ranges": [_range(document, "a", u2_start, u2_end)],
                "kind": "inner",
                "speaker_character_id": None,
            },
        ],
        "pages": [
            {
                "id": "pg1",
                "ordinal": 1,
                "reading_direction": "rtl",
                "layout": "layout-2col",
                "panels": [
                    {
                        "id": "pn1",
                        "reading_order": 1,
                        "purpose": "出発の決意",
                        "instant": "旅人が振り返る",
                        "composition": "見上げる構図",
                        "source_ranges": [_range(document, "a", u1_start, u1_end)],
                        "appearances": [
                            {
                                "id": "ap1",
                                "character_id": "ch1",
                                "action": "歩く",
                                "expression": "決意",
                                "clothing": "外套",
                                "props": "杖",
                                "placement": "中央",
                                "source_ranges": [],
                            }
                        ],
                        "dialogues": [
                            {
                                "id": "d1",
                                "text": "「行こう」",
                                "kind": "spoken",
                                "speaker_character_id": "ch1",
                                "utterance_spans": [{"utterance_id": "u1", "start": 0, "end": 5}],
                                "placement": "上",
                            },
                            {
                                "id": "d2",
                                "text": "と旅人は言った。",
                                "kind": "spoken",
                                "speaker_character_id": "ch1",
                                "utterance_spans": [
                                    {"utterance_id": "u1", "start": 5, "end": len(U1_TEXT)}
                                ],
                                "placement": "下",
                            },
                            {
                                "id": "d3",
                                "text": U2_TEXT,
                                "kind": "inner",
                                "speaker_character_id": None,
                                "utterance_spans": [
                                    {"utterance_id": "u2", "start": 0, "end": len(U2_TEXT)}
                                ],
                                "placement": "下",
                            },
                        ],
                    }
                ],
            }
        ],
        "adaptation_decisions": [
            {
                "id": "ad1",
                "action": "preserve",
                "source_ranges": [],
                "utterance_ids": ["u1"],
                "target_ids": ["pn1"],
                "reason": "",
            }
        ],
        "utterance_inventory_status": "partial",
        "unconfirmed_utterances": [],
    }
    plan.update(overrides)
    return plan


def _scope(suffix: str) -> ScopeContext:
    return ScopeContext(
        principal_id=f"prn_drawing_plan_{suffix}",
        session_id=f"ses_drawing_plan_{suffix}",
        workspace_id=f"wsp_drawing_plan_{suffix}",
        project_id=f"prj_drawing_plan_{suffix}",
        role=MembershipRole.OWNER,
    )


def _auth_scope(request):
    return _scope(request.headers.get("x-drawing-plan-scope", "a"))


def _request(document, **overrides):
    values = {
        "sequence_id": "seq_drawing_plan",
        "sequence_revision": 1,
        "source_document": document,
        "source_ranges": [_full_range(document, "a")],
        "characters": [
            {
                "id": "ch1",
                "name": "旅人",
                "appearance": "外套を着た旅人",
                "material_refs": [{"id": "mat1", "revision": 2}],
            }
        ],
        "mode": "manga",
        "render_method": "page_direct",
        "dialogue_policy": "preserve_all",
        "direction": "出発の場面を描く",
        "provider_id": "drawing-selected",
        "model_id": "drawing-model",
        "operation_idempotency_key": "drawing-plan-operation-01",
    }
    values.update(overrides)
    return DrawingPlanPlannerRequest.model_validate(values)


class _FakeDrawingPlanPromptStore:
    """正式 PromptRequest / 保存 Revision を通す fake PromptStore。"""

    def __init__(self, plan: dict) -> None:
        self.requests = []
        self.jobs: dict[str, SimpleNamespace] = {}
        self.drafts: dict[str, SimpleNamespace] = {}
        self._seq = 0
        self.plan = plan
        self.repair_plan: dict | None = None
        provider_row = SimpleNamespace(
            provider_id="llp_drawing_selected",
            model_id="model_drawing_selected",
            public_provider_id="drawing-selected",
            public_model_id="drawing-model",
            provider_kind="local_openai",
            local_only=True,
            status="available",
            enabled=True,
            default=True,
        )
        self.providers = SimpleNamespace(capabilities=lambda: (provider_row,))
        self.session_factory = None

    def _positive_for(self, request) -> str:
        key = str(getattr(request, "idempotency_key", "") or "")
        if key.endswith("-plan-repair") and self.repair_plan is not None:
            return json.dumps(self.repair_plan, ensure_ascii=False)
        return json.dumps(self.plan, ensure_ascii=False)

    def succeed(self, job: SimpleNamespace) -> SimpleNamespace:
        draft_id = str(job.job_id).replace("pgj_", "pdr_", 1)
        revision = SimpleNamespace(
            revision_id=str(job.job_id).replace("pgj_", "prv_", 1),
            draft_id=draft_id,
            revision=1,
            output=SimpleNamespace(
                structured_content=None, positive=self._positive_for(job.request)
            ),
            canonical_checksum="b" * 64,
            input_checksum="a" * 64,
        )
        self.drafts[draft_id] = SimpleNamespace(
            draft_id=draft_id,
            job_id=job.job_id,
            current_revision_id=revision.revision_id,
            input_checksum="a" * 64,
            revisions=(revision,),
        )
        job.status = "succeeded"
        job.draft_id = draft_id
        job.request_digest = "a" * 64
        return job

    async def create_job(self, _scope, request):
        for job in self.jobs.values():
            if str(getattr(job.request, "idempotency_key", "")) == str(
                getattr(request, "idempotency_key", "")
            ):
                return job
        self._seq += 1
        job = SimpleNamespace(
            job_id=f"pgj_drawing_plan_{self._seq}",
            draft_id=None,
            status="queued",
            request=request,
            request_digest="a" * 64,
        )
        self.jobs[job.job_id] = job
        self.requests.append(request)
        return job

    async def process_job(self, _scope, job_id, *, worker_id):
        del worker_id
        return self.succeed(self.jobs[job_id])

    async def get_job(self, _scope, job_id):
        return self.jobs[job_id]

    async def get_draft(self, _scope, draft_id):
        return self.drafts[draft_id]

    async def cancel_job(self, _scope, job_id):
        job = self.jobs[job_id]
        job.status = "cancelled"
        return job


def _expected_request_id(request, provider_id, model_id):
    from generation_studio.drawing_plan_planner import _characters_digest, _ranges_digest

    digest_payload = {
        "contract_version": DRAWING_PLAN_PLANNER_CONTRACT_VERSION,
        "sequence_id": request.sequence_id,
        "sequence_revision": request.sequence_revision,
        "direction": request.direction,
        "title": request.title,
        "source_snapshot_sha256": request.source_document.get("snapshot_sha256"),
        "source_ranges_digest": _ranges_digest(
            [item.model_dump(mode="json") for item in request.source_ranges]
        ),
        "characters_digest": _characters_digest(
            [item.model_dump(mode="json") for item in request.characters]
        ),
        "mode": request.mode,
        "render_method": request.render_method,
        "dialogue_policy": request.dialogue_policy,
        "provider_id": provider_id,
        "model_id": model_id,
        "operation_idempotency_key": request.operation_idempotency_key,
    }
    return (
        "drawing-plan-"
        + hashlib.sha256(
            json.dumps(
                digest_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()[:48]
    )


@pytest.mark.asyncio
async def test_plan_succeeds_through_formal_prompt_request_and_saved_revision() -> None:
    document = _document()
    plan = _plan(document)
    store = _FakeDrawingPlanPromptStore(plan)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("success"))
    request = _request(document)

    result = await provider.plan_drawing_plan(request)

    captured = store.requests[-1]
    assert captured.media == "image"
    assert captured.purpose == "image_prompt"
    assert captured.provider_id == "llp_drawing_selected"
    assert captured.model_id == "model_drawing_selected"
    assert captured.idempotency_key == _expected_request_id(
        request, "llp_drawing_selected", "model_drawing_selected"
    )
    prompt_payload = json.loads(captured.request.split("\n", 1)[1])
    assert prompt_payload["contract_version"] == DRAWING_PLAN_PLANNER_CONTRACT_VERSION
    assert prompt_payload["sequence_id"] == "seq_drawing_plan"
    assert prompt_payload["plan_id"] == result["plan_id"]
    assert prompt_payload["source_snapshot_sha256"] == "snapshot-sha"
    assert "source_document" not in prompt_payload
    selections = prompt_payload["selections"]
    assert [item["text"] for item in selections] == [TEXT_A]
    assert TEXT_B not in captured.request
    assert prompt_payload["characters"][0]["material_refs"] == [{"id": "mat1", "revision": 2}]

    assert result["plan"]["schema"] == "drawing_plan.v1"
    assert result["plan"]["source_document"] == document
    assert "revision" not in result["plan"]
    assert "sha256" not in result["plan"]
    assert result["validation"]["valid"] is True
    assert result["validation"]["utterance_inventory_status"] == "partial"
    assert result["plan_sha256"] == validate_drawing_plan(result["plan"])["plan_sha256"]
    assert result["source_snapshot_sha256"] == "snapshot-sha"
    source = result["source"]
    assert source["provider_id"] == "llp_drawing_selected"
    assert source["model_id"] == "model_drawing_selected"
    assert source["prompt_generation_job_id"] == "pgj_drawing_plan_1"
    assert source["prompt_draft_id"] == "pdr_drawing_plan_1"
    assert source["prompt_revision_id"] == "prv_drawing_plan_1"
    assert source["prompt_input_checksum"] == "a" * 64
    assert source["prompt_revision_checksum"] == "b" * 64
    assert source["prompt_revision_number"] == 1
    assert source["assistant_artifact_id"] == "pdr_drawing_plan_1"
    assert source["assistant_revision_id"] == "prv_drawing_plan_1"
    assert source["operation_idempotency_key"] == "drawing-plan-operation-01"
    assert result["repair_attempted"] is False
    assert result["unprocessed_ranges"] == []
    assert result["unused_characters"] == []


@pytest.mark.asyncio
async def test_provider_model_selection_is_recorded_and_unlisted_is_rejected(monkeypatch) -> None:
    document = _document()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("selection"))
    monkeypatch.setenv("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER", "drawing-selected")
    monkeypatch.setenv("GENERATION_STUDIO_ASSISTANT_LLM_MODEL", "drawing-model")
    request = _request(document, provider_id=None, model_id=None)
    result = await provider.plan_drawing_plan(request)
    assert result["source"]["provider_id"] == "llp_drawing_selected"
    assert result["source"]["model_id"] == "model_drawing_selected"
    monkeypatch.delenv("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER")
    monkeypatch.delenv("GENERATION_STUDIO_ASSISTANT_LLM_MODEL")

    bad = _request(document, provider_id="llp_unknown", model_id="model_unknown")
    with pytest.raises(DrawingPlanPlannerError):
        await provider.plan_drawing_plan(bad)
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_scope_limit_returns_unprocessed_ranges_and_chunks() -> None:
    long_text = "あ" * 20_000
    document = build_manuscript_source(
        {
            "work": {"id": "w-long", "title": "長い原稿"},
            "episodes": [{"id": "a", "title": "長編", "body": long_text}],
        },
        "w-long",
        "snapshot-long",
    )
    store = _FakeDrawingPlanPromptStore(_plan(_document()))
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("scope"))
    request = _request(document, source_ranges=[_full_range(document, "a")], characters=[])

    with pytest.raises(DrawingPlanPlannerScopeError) as caught:
        await provider.plan_drawing_plan(request)
    assert caught.value.code == "drawing_plan_scope_too_large"
    assert caught.value.unprocessed_ranges
    assert caught.value.unprocessed_ranges[0]["episode_id"] == "a"
    assert caught.value.suggested_chunks
    rejoined = "".join(
        item["text"]
        for item in select_manuscript_ranges(document, caught.value.suggested_chunks)["selections"]
    )
    assert rejoined == long_text
    assert store.requests == []


@pytest.mark.asyncio
async def test_model_source_document_is_not_overwritten() -> None:
    document = _document()
    tampered = build_manuscript_source(
        {
            "work": {"id": "w1", "title": "星の旅"},
            "episodes": [
                {"id": "a", "title": "出発", "body": "改ざんされた本文。", "body_etag": "etag-a"},
                {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
            ],
            "characters": [],
        },
        "w1",
        "snapshot-tampered",
    )
    returned = _plan(document, source_document=tampered)
    store = _FakeDrawingPlanPromptStore(returned)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("tamper"))

    result = await provider.plan_drawing_plan(_request(document))

    assert result["plan"]["source_document"] == document
    assert result["plan"]["source_document"]["passages"][0]["text"] == TEXT_A
    assert result["plan_sha256"] == drawing_plan_sha256(result["plan"])


class _MalformedFirstStore(_FakeDrawingPlanPromptStore):
    def _positive_for(self, request) -> str:
        key = str(getattr(request, "idempotency_key", "") or "")
        if key.endswith("-plan-repair") and self.repair_plan is not None:
            return super()._positive_for(request)
        return '{"pages":[{"id":"pg1",'


@pytest.mark.asyncio
async def test_malformed_first_output_queues_one_repair_job() -> None:
    document = _document()
    store = _MalformedFirstStore(_plan(document))
    store.repair_plan = _plan(document)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("repair"))

    result = await provider.plan_drawing_plan(_request(document))

    assert result["validation"]["valid"] is True
    assert result["repair_attempted"] is True
    assert len(store.requests) == 2
    assert store.requests[1].idempotency_key == store.requests[0].idempotency_key + "-plan-repair"
    repair_payload = json.loads(store.requests[1].request.split("\n", 1)[1].rsplit("\n", 1)[0])
    assert repair_payload["previous_errors"][0]["code"] == "malformed_json"
    assert "drawing_plan_id=" in store.requests[1].request


@pytest.mark.asyncio
async def test_malformed_repair_output_fails_closed_without_third_job() -> None:
    document = _document()
    store = _MalformedFirstStore(_plan(document))
    store._positive_for = lambda request: '{"pages":[{"id":"pg1",'
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("repair2"))

    with pytest.raises(DrawingPlanPlannerValidationError):
        await provider.plan_drawing_plan(_request(document))
    assert len(store.requests) == 2


class _WrongRangesFirstStore(_FakeDrawingPlanPromptStore):
    def _positive_for(self, request) -> str:
        key = str(getattr(request, "idempotency_key", "") or "")
        if key.endswith("-plan-repair") and self.repair_plan is not None:
            return super()._positive_for(request)
        broken = dict(self.plan)
        broken["source_ranges"] = []
        return json.dumps(broken, ensure_ascii=False)


@pytest.mark.asyncio
async def test_structure_error_triggers_one_repair_then_succeeds() -> None:
    document = _document()
    store = _WrongRangesFirstStore(_plan(document))
    store.repair_plan = _plan(document)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("structure"))

    result = await provider.plan_drawing_plan(_request(document))

    assert result["validation"]["valid"] is True
    assert result["repair_attempted"] is True
    assert len(store.requests) == 2
    repair_payload = json.loads(store.requests[1].request.split("\n", 1)[1].rsplit("\n", 1)[0])
    assert repair_payload["previous_errors"][0]["code"] == "source_ranges_mismatch"


class _AlwaysUnknownCharacterStore(_FakeDrawingPlanPromptStore):
    def _positive_for(self, request) -> str:
        broken = json.loads(json.dumps(self.plan, ensure_ascii=False))
        broken["characters"] = [
            {"id": "chX", "name": "知らない人物", "appearance": "不明", "material_refs": []}
        ]
        return json.dumps(broken, ensure_ascii=False)


@pytest.mark.asyncio
async def test_unknown_character_and_material_ref_fail_after_repair() -> None:
    document = _document()
    store = _AlwaysUnknownCharacterStore(_plan(document))
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("unknown-char"))

    with pytest.raises(DrawingPlanPlannerValidationError) as caught:
        await provider.plan_drawing_plan(_request(document))
    assert any(issue["code"] == "unknown_character" for issue in caught.value.issues)
    assert len(store.requests) == 2


@pytest.mark.asyncio
async def test_resend_reuses_same_prompt_job() -> None:
    document = _document()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("resend"))
    request = _request(document)

    first = await provider.plan_drawing_plan(request)
    second = await provider.plan_drawing_plan(request)

    assert len(store.requests) == 1
    assert len(store.jobs) == 1
    assert (
        second["source"]["prompt_generation_job_id"] == first["source"]["prompt_generation_job_id"]
    )
    assert second["source"]["prompt_revision_id"] == first["source"]["prompt_revision_id"]
    assert second["plan_sha256"] == first["plan_sha256"]


@pytest.mark.asyncio
async def test_recovery_reuses_completed_job_without_resubmission() -> None:
    document = _document()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    scope = _scope("recovery")
    request = _request(document, operation_idempotency_key="drawing-plan-recovery-01")
    await PromptStoreDrawingPlanProvider(store, scope=scope).plan_drawing_plan(request)
    job_id = next(iter(store.jobs))

    recovered = await PromptStoreDrawingPlanProvider(
        store, scope=scope, recovery_job_id=job_id
    ).plan_drawing_plan(request.model_copy(update={"sequence_revision": 2}))

    assert len(store.requests) == 1
    assert recovered["sequence_revision"] == 2
    assert recovered["plan_sha256"] is not None
    with pytest.raises(DrawingPlanPlannerValidationError):
        await PromptStoreDrawingPlanProvider(
            store, scope=scope, recovery_job_id=job_id
        ).plan_drawing_plan(
            request.model_copy(update={"sequence_revision": 2, "direction": "different"})
        )
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_old_version_and_model_change_are_detected_on_recovery() -> None:
    document = _document()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    second_row = SimpleNamespace(
        provider_id="llp_drawing_v2",
        model_id="model_drawing_v2",
        public_provider_id="drawing-v2",
        public_model_id="drawing-model-v2",
        provider_kind="local_openai",
        local_only=True,
        status="available",
        enabled=True,
        default=False,
    )
    first_row = store.providers.capabilities()[0]
    store.providers = SimpleNamespace(capabilities=lambda: (first_row, second_row))
    scope = _scope("version")
    request = _request(document, operation_idempotency_key="drawing-plan-version-01")
    await PromptStoreDrawingPlanProvider(store, scope=scope).plan_drawing_plan(request)
    job_id = next(iter(store.jobs))

    with pytest.raises(DrawingPlanPlannerValidationError):
        await PromptStoreDrawingPlanProvider(
            store, scope=scope, recovery_job_id=job_id
        ).plan_drawing_plan(
            request.model_copy(update={"provider_id": "drawing-v2", "model_id": "drawing-model-v2"})
        )

    changed = build_manuscript_source(
        {
            "work": {"id": "w1", "title": "星の旅"},
            "episodes": [
                {"id": "a", "title": "出発", "body": TEXT_A + "つづく。", "body_etag": "etag-a2"},
                {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
            ],
            "characters": [],
        },
        "w1",
        "snapshot-changed",
    )
    with pytest.raises(DrawingPlanPlannerValidationError):
        await PromptStoreDrawingPlanProvider(
            store, scope=scope, recovery_job_id=job_id
        ).plan_drawing_plan(_request(changed, operation_idempotency_key="drawing-plan-version-01"))
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_unknown_speaker_stays_null_and_is_flagged() -> None:
    document = _document()
    plan = _plan(document)
    plan["pages"][0]["panels"][0]["dialogues"][2]["speaker_character_id"] = "ch1"
    store = _FakeDrawingPlanPromptStore(plan)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("speaker"))

    result = await provider.plan_drawing_plan(_request(document))

    assert result["validation"]["valid"] is True
    utterances = {item["id"]: item for item in result["plan"]["utterances"]}
    assert utterances["u2"]["speaker_character_id"] is None
    assert any(
        item["code"] == "dialogue_speaker_unconfirmed"
        for item in result["validation"]["needs_confirmation"]
    )
    assert result["plan"]["utterance_inventory_status"] == "partial"


@pytest.mark.asyncio
async def test_real_in_memory_store_fails_closed_without_synthesis() -> None:
    document = _document()
    store = InMemoryPromptStore()
    rows = list(store.providers.capabilities())
    fake_row = next(
        row
        for row in rows
        if str(getattr(row, "provider_kind", "") or "") == "fake"
        or str(getattr(row, "provider_id", "") or "") == "fake"
    )
    provider_id = str(fake_row.provider_id)
    model_id = str(fake_row.model_id)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope("real"))
    request = _request(
        document,
        provider_id=provider_id,
        model_id=model_id,
        operation_idempotency_key="real-store-01",
    )

    with pytest.raises(DrawingPlanPlannerValidationError):
        await provider.plan_drawing_plan(request)
    assert len(store.jobs) == 2
    assert all(job.request.purpose == "image_prompt" for job in store.jobs.values())


def test_parse_drawing_plan_json_handles_fences_think_and_stray_closers() -> None:
    assert _parse_drawing_plan_json('```json\n{"plan_id": "dp1"}\n```') == {"plan_id": "dp1"}
    assert _parse_drawing_plan_json('<think>考える</think> {"plan_id": "dp1"}') == {
        "plan_id": "dp1"
    }
    parsed = _parse_drawing_plan_json(
        '{"scenes":[{"ordinal":1,"constraints":["a","b"}]},{"ordinal":2,"constraints":["c"}]}]}'
    )
    assert [scene["constraints"] for scene in parsed["scenes"]] == [["a", "b"], ["c"]]


@pytest.mark.parametrize("raw", ['{"a": }', '{"pages":[{"id":"pg1",', "no json"])
def test_parse_drawing_plan_json_fails_closed(raw: str) -> None:
    with pytest.raises(DrawingPlanPlannerValidationError):
        _parse_drawing_plan_json(raw)


def _route_service():
    service = SequenceService(store=InMemorySequenceStore())
    sequence = service.create(
        {
            "id": "seq_drawing_plan",
            "image_model_selection_id": "ims_drawing_plan",
            "character": {"name": "旅人", "positive_prompt": "外套を着た旅人"},
            "provenance": {},
            "items": [
                {
                    "item_id": "sqi_drawing_plan_1",
                    "title": "Original 1",
                    "description": "Original scene",
                    "visual_prompt": "original prompt",
                }
            ],
        }
    )
    return service, sequence


def _route_client(service, store):
    app = FastAPI()
    app.include_router(
        create_drawing_plan_planning_router(
            service,
            auth_dependency=_auth_scope,
            prompt_store=store,
        )
    )
    return TestClient(app)


def _route_body(document, **overrides):
    body = {
        "source_document": document,
        "source_ranges": [_full_range(document, "a")],
        "characters": [
            {
                "id": "ch1",
                "name": "旅人",
                "appearance": "外套を着た旅人",
                "material_refs": [{"id": "mat1", "revision": 2}],
            }
        ],
        "mode": "manga",
        "render_method": "page_direct",
        "dialogue_policy": "preserve_all",
        "direction": "出発の場面を描く",
        "provider_id": "drawing-selected",
        "model_id": "drawing-model",
        "operation_idempotency_key": "drawing-plan-route-01",
    }
    body.update(overrides)
    return body


def test_route_plans_and_keeps_sequence_read_only_without_image_runs() -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)

    response = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route"},
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["plan"]["schema"] == "drawing_plan.v1"
    assert payload["validation"]["valid"] is True
    assert payload["source"]["prompt_generation_job_id"] == "pgj_drawing_plan_1"

    saved = service.get(sequence.id)
    # 原稿 snapshot の保存で revision が1つ進む（正式計画の採用・画像Runは無い）。
    assert saved.revision == sequence.revision + 1
    assert saved.items[0].runs == ()
    assert all(request.purpose == "image_prompt" for request in store.requests)


@pytest.mark.asyncio
async def test_route_plan_does_not_adopt_or_save() -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    response = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-noadopt"},
    )
    assert response.status_code == 201, response.text
    assert await DrawingPlanService(service).get_drawing_plan(sequence.id) is None


def test_route_job_status_and_recovery_reuse_the_same_job() -> None:
    document = _document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    planned = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-status"},
    )
    assert planned.status_code == 201, planned.text
    job_id = planned.json()["source"]["prompt_generation_job_id"]

    status_response = client.get(
        f"/api/v1/sequences/seq_drawing_plan/drawing-plan/jobs/{job_id}",
        headers={"x-drawing-plan-scope": "route-status"},
    )
    assert status_response.status_code == 200, status_response.text
    assert status_response.json()["status"] == "succeeded"

    recovered = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document, recovery_job_id=job_id),
        headers={"x-drawing-plan-scope": "route-status"},
    )
    assert recovered.status_code == 201, recovered.text
    assert len(store.requests) == 1


@pytest.fixture
def _short_wait(monkeypatch):
    # 合成pendingを330秒待たず同じ公開待機設定で再現する。
    monkeypatch.setattr(
        planning_routes,
        "PromptStoreDrawingPlanProvider",
        partial(
            planning_routes.PromptStoreDrawingPlanProvider,
            wait_seconds=0.01,
            poll_seconds=0.001,
        ),
    )


def test_route_pending_returns_saved_revision_and_snapshot_handle(_short_wait) -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    store.session_factory = object()
    client = _route_client(service, store)
    response = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document, sequence_revision=sequence.revision),
        headers={"x-drawing-plan-scope": "route-pending-handle"},
    )
    assert response.status_code == 202, response.text
    handle = response.json()["detail"]
    assert handle["code"] == "drawing_plan_planning_pending"
    assert handle["job_id"] == next(iter(store.jobs))
    assert handle["sequence_revision"] == service.get(sequence.id).revision
    assert handle["source_snapshot_sha256"] == document["snapshot_sha256"]


def test_route_job_status_rejects_other_sequence() -> None:
    document = _document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    planned = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-job-binding"},
    )
    assert planned.status_code == 201, planned.text
    job_id = planned.json()["source"]["prompt_generation_job_id"]
    other = service.create(
        {
            "id": "seq_other_binding",
            "image_model_selection_id": "ims_drawing_plan",
            "items": [
                {
                    "item_id": "sqi_other",
                    "title": "Other",
                    "description": "Synthetic",
                    "visual_prompt": "other",
                }
            ],
        }
    )
    result = client.get(
        f"/api/v1/sequences/{other.id}/drawing-plan/jobs/{job_id}",
        headers={"x-drawing-plan-scope": "route-job-binding"},
    )
    assert result.status_code == 404, result.text


def _stored_job_text(
    *,
    purpose: str = "image_prompt",
    sequence_id: str = "seq_drawing_plan",
    contract_version: str = DRAWING_PLAN_PLANNER_CONTRACT_VERSION,
    repair: bool = False,
) -> SimpleNamespace:
    payload = {
        "contract_version": contract_version,
        "sequence_id": sequence_id,
        "sequence_revision": 2,
        "source_snapshot_sha256": "snapshot-sha",
    }
    text = f"{DRAWING_PLAN_REQUEST_PHRASE}. rules\n" + json.dumps(payload, ensure_ascii=False)
    if repair:
        text += "\ndrawing_plan_id=dp_test sequence_revision=2 source_snapshot_sha256=" + "a" * 64
    return SimpleNamespace(
        purpose=purpose,
        request=text,
        idempotency_key="drawing-plan-test" + ("-plan-repair" if repair else ""),
    )


def _stored_job(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(job_id="pgj_test", request=_stored_job_text(**kwargs))


def test_drawing_plan_job_sequence_id_accepts_planning_and_repair_jobs() -> None:
    assert drawing_plan_job_sequence_id(_stored_job()) == "seq_drawing_plan"
    assert drawing_plan_job_sequence_id(_stored_job(repair=True)) == "seq_drawing_plan"


def test_drawing_plan_job_sequence_id_rejects_foreign_jobs() -> None:
    assert drawing_plan_job_sequence_id(_stored_job(purpose="storyboard")) is None
    assert drawing_plan_job_sequence_id(_stored_job(contract_version="other.v9")) is None
    assert drawing_plan_job_sequence_id(_stored_job(sequence_id="")) is None
    assert drawing_plan_job_sequence_id(SimpleNamespace(job_id="pgj_x", request=None)) is None
    assert drawing_plan_job_sequence_id(SimpleNamespace(job_id="pgj_y")) is None


def test_route_rejects_unknown_sequence_revision_conflict_and_scope() -> None:
    document = _document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)

    missing = client.post(
        "/api/v1/sequences/seq_missing/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-err"},
    )
    assert missing.status_code == 404, missing.text

    conflict = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document, sequence_revision=99),
        headers={"x-drawing-plan-scope": "route-err"},
    )
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["detail"]["code"] == "sequence_revision_conflict"

    long_text = "あ" * 20_000
    long_document = build_manuscript_source(
        {
            "work": {"id": "w-long", "title": "長い原稿"},
            "episodes": [{"id": "a", "title": "長編", "body": long_text}],
        },
        "w-long",
        "snapshot-long",
    )
    too_large = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(
            long_document, source_ranges=[_full_range(long_document, "a")], characters=[]
        ),
        headers={"x-drawing-plan-scope": "route-err"},
    )
    assert too_large.status_code == 422, too_large.text
    assert too_large.json()["detail"]["code"] == "drawing_plan_scope_too_large"
    assert too_large.json()["detail"]["unprocessed_ranges"]
    assert too_large.json()["detail"]["suggested_chunks"]
    assert store.requests == []


def test_route_returns_503_when_prompt_store_is_not_configured() -> None:
    document = _document()
    service, _sequence = _route_service()
    app = FastAPI()
    app.include_router(create_drawing_plan_planning_router(service, auth_dependency=_auth_scope))
    client = TestClient(app)
    response = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-503"},
    )
    assert response.status_code == 503, response.text


@pytest.mark.asyncio
async def test_route_source_document_defaults_to_saved_plan_pin() -> None:
    document = _document()
    service, sequence = _route_service()
    plans = DrawingPlanService(service)
    saved = await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    assert saved["plan_revision"] == 1
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)

    body = _route_body(document)
    body.pop("source_document")
    response = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=body,
        headers={"x-drawing-plan-scope": "route-pin"},
    )
    assert response.status_code == 201, response.text
    assert response.json()["plan"]["source_document"] == document
    assert response.json()["source_snapshot_sha256"] == "snapshot-sha"

def _snapshot_provider(store, service, **kwargs):
    """DrawingPlanService 経由で snapshot を保存する provider を作る。"""

    plans = DrawingPlanService(service)
    provider = PromptStoreDrawingPlanProvider(
        store,
        scope=kwargs.pop("scope", _scope("snapshot")),
        drawing_plan_service=plans,
        **kwargs,
    )
    return plans, provider


def _tampered_document():
    """同じ snapshot_sha256 で本文だけが違う原稿（同SHA競合の材料）。"""

    return build_manuscript_source(
        {
            "work": {"id": "w1", "title": "星の旅"},
            "episodes": [
                {"id": "a", "title": "出発", "body": "改ざんされた本文。", "body_etag": "etag-a"},
                {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
            ],
            "characters": [],
        },
        "w1",
        "snapshot-sha",
    )


def _latest_document():
    """初回とは別本文の新しい原稿（最新版への置換を試す材料）。"""

    return build_manuscript_source(
        {
            "work": {"id": "w1", "title": "星の旅"},
            "episodes": [
                {
                    "id": "a",
                    "title": "出発",
                    "body": "朝日が昇る。\n「行こう」と旅人は言った。\n彼は歩き出した。\n新しい一文。",
                    "body_etag": "etag-a2",
                    "current_rev_no": 4,
                },
                {"id": "b", "title": "海", "body": TEXT_B, "body_etag": "etag-b"},
            ],
            "characters": [],
        },
        "w1",
        "snapshot-latest",
    )


@pytest.mark.asyncio
async def test_first_full_text_is_saved_before_prompt_job() -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    plans, provider = _snapshot_provider(store, service, scope=_scope("first-save"))

    result = await provider.plan_drawing_plan(_request(document))

    assert len(store.requests) == 1
    prompt_payload = json.loads(store.requests[0].request.split("\n", 1)[1])
    assert prompt_payload["sequence_revision"] == 2
    assert prompt_payload["source_snapshot_sha256"] == "snapshot-sha"
    assert result["sequence_revision"] == 2
    saved = await plans.get_source_snapshot(sequence.id)
    assert saved is not None
    assert saved["snapshot_sha256"] == "snapshot-sha"
    assert saved["snapshot_revision"] == 1
    assert saved["unchanged"] is False
    assert saved["source_document"] == document
    assert saved["sequence_revision"] == 2
    assert service.get(sequence.id).revision == 2
    assert await plans.get_drawing_plan(sequence.id) is None


class _FailingSnapshotService:
    """save_source_snapshot が常に競合で失敗する DrawingPlanService 代替。"""

    def __init__(self) -> None:
        self.save_calls = 0

    async def save_source_snapshot(self, sequence_id, source_document, *, sequence_revision):
        self.save_calls += 1
        conflict = SequenceConflict("source snapshot sha is already bound to a different document")
        conflict.code = "source_snapshot_sha_conflict"
        raise conflict

    async def get_source_snapshot(self, sequence_id, *, snapshot_sha256=None):
        return None


@pytest.mark.asyncio
async def test_save_failure_creates_no_prompt_job() -> None:
    document = _document()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    failing = _FailingSnapshotService()
    provider = PromptStoreDrawingPlanProvider(
        store, scope=_scope("save-fail"), drawing_plan_service=failing
    )

    with pytest.raises(SequenceConflict):
        await provider.plan_drawing_plan(_request(document))
    assert failing.save_calls == 1
    assert store.requests == []
    assert store.jobs == {}


@pytest.mark.asyncio
async def test_pending_then_service_recreation_resumes_same_job_and_snapshot() -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    store.session_factory = object()
    scope = _scope("pending-resume")
    created_jobs: list[str] = []
    deadline = datetime.now(UTC) + timedelta(minutes=5)
    plans, provider = _snapshot_provider(
        store,
        service,
        scope=scope,
        on_job_created=created_jobs.append,
        overall_deadline=deadline,
    )
    request = _request(document)
    with pytest.raises(DrawingPlanPlanningPending) as caught:
        await provider.plan_drawing_plan(request)
    job_id = caught.value.job_id
    assert created_jobs == [job_id]
    assert len(store.requests) == 1
    saved = await plans.get_source_snapshot(sequence.id)
    assert saved is not None
    assert saved["snapshot_sha256"] == "snapshot-sha"

    # worker が job を完了させる（service 再作成の前に完了している想定）。
    await store.process_job(scope, job_id, worker_id="wrk_drawing_plan_planner")

    # service と provider を作り直し、同じ job / 同じ snapshot で再開する。
    plans2 = DrawingPlanService(service)
    resumed = await PromptStoreDrawingPlanProvider(
        store, scope=scope, recovery_job_id=job_id, drawing_plan_service=plans2
    ).plan_drawing_plan(request.model_copy(update={"sequence_revision": 2}))
    assert len(store.requests) == 1
    assert resumed["source"]["prompt_generation_job_id"] == job_id
    assert resumed["sequence_revision"] == 2
    assert resumed["plan"]["source_document"] == document
    saved2 = await plans2.get_source_snapshot(sequence.id)
    assert saved2 is not None
    assert saved2["snapshot_sha256"] == "snapshot-sha"
    assert saved2["snapshot_revision"] == 1


@pytest.mark.asyncio
async def test_pending_carries_saved_revision_and_snapshot_handle() -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    store.session_factory = object()
    scope = _scope("pending-handle")
    created_jobs: list[str] = []
    deadline = datetime.now(UTC) + timedelta(minutes=5)
    _plans, provider = _snapshot_provider(
        store,
        service,
        scope=scope,
        on_job_created=created_jobs.append,
        overall_deadline=deadline,
    )
    with pytest.raises(DrawingPlanPlanningPending) as caught:
        await provider.plan_drawing_plan(_request(document))
    assert caught.value.job_id == created_jobs[0]
    assert caught.value.sequence_revision == service.get(sequence.id).revision
    assert caught.value.sequence_revision == 2
    assert caught.value.source_snapshot_sha256 == "snapshot-sha"


@pytest.mark.asyncio
async def test_recovery_with_latest_document_is_rejected() -> None:
    document = _document()
    latest = _latest_document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    scope = _scope("recovery-latest")
    plans, provider = _snapshot_provider(store, service, scope=scope)
    await provider.plan_drawing_plan(_request(document))
    job_id = next(iter(store.jobs))
    assert len(store.requests) == 1

    with pytest.raises(DrawingPlanPlannerValidationError):
        await PromptStoreDrawingPlanProvider(
            store, scope=scope, recovery_job_id=job_id, drawing_plan_service=plans
        ).plan_drawing_plan(_request(latest, sequence_revision=2))
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_long_document_snapshot_and_all_versions_are_readable() -> None:
    long_text = TEXT_A + ("雪\n\U0001f30a " * 20_000)[:70_000]
    long_document = build_manuscript_source(
        {
            "work": {"id": "w-long", "title": "長編の合成原稿"},
            "episodes": [{"id": "a", "title": "長編", "body": long_text, "current_rev_no": 3}],
            "characters": [],
        },
        "w-long",
        "long-snapshot-sha",
    )
    service, sequence = _route_service()
    plans = DrawingPlanService(service)
    first = await plans.save_source_snapshot(
        sequence.id, _document(), sequence_revision=sequence.revision
    )
    assert first["unchanged"] is False
    assert first["snapshot_revision"] == 1
    second = await plans.save_source_snapshot(
        sequence.id, long_document, sequence_revision=first["sequence_revision"]
    )
    assert second["snapshot_revision"] == 2
    assert second["snapshot_sha256"] == "long-snapshot-sha"

    old = await plans.get_source_snapshot(sequence.id, snapshot_sha256="snapshot-sha")
    assert old is not None
    assert old["source_document"] == _document()
    assert old["snapshot_revision"] == 1
    latest = await plans.get_source_snapshot(sequence.id)
    assert latest is not None
    assert latest["snapshot_sha256"] == "long-snapshot-sha"
    assert latest["source_document"] == long_document
    assert latest["source_document"]["passages"][0]["text"] == long_text
    assert await plans.get_source_snapshot(sequence.id, snapshot_sha256="0" * 64) is None

    # 長文全文は保存済みで、収まる範囲だけを計画する。
    small_range = _range(long_document, "a", 0, len(TEXT_A))
    plan = _plan(long_document)
    plan["source_ranges"] = [small_range]
    store = _FakeDrawingPlanPromptStore(plan)
    _, provider = _snapshot_provider(store, service, scope=_scope("long-plan"))
    result = await provider.plan_drawing_plan(
        _request(long_document, sequence_revision=3, source_ranges=[small_range])
    )
    assert result["sequence_revision"] == 3
    assert result["source_snapshot_sha256"] == "long-snapshot-sha"
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_old_sha_returns_old_version_and_same_sha_conflict_has_no_job() -> None:
    document = _document()
    tampered = _tampered_document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    plans, provider = _snapshot_provider(store, service, scope=_scope("sha-conflict"))
    await provider.plan_drawing_plan(_request(document))
    assert len(store.requests) == 1

    with pytest.raises(SequenceConflict) as caught:
        await plans.save_source_snapshot(
            sequence.id, tampered, sequence_revision=2
        )
    assert getattr(caught.value, "code", None) == "source_snapshot_sha_conflict"
    with pytest.raises(SequenceConflict):
        await provider.plan_drawing_plan(_request(tampered, sequence_revision=2))
    assert len(store.requests) == 1
    old = await plans.get_source_snapshot(sequence.id, snapshot_sha256="snapshot-sha")
    assert old is not None
    assert old["source_document"] == document


@pytest.mark.asyncio
async def test_route_saves_first_snapshot_before_planning() -> None:
    document = _document()
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    response = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-first-save"},
    )
    assert response.status_code == 201, response.text
    assert response.json()["sequence_revision"] == 2
    assert response.json()["source_snapshot_sha256"] == "snapshot-sha"
    assert len(store.requests) == 1
    plans = DrawingPlanService(service)
    saved = await plans.get_source_snapshot(sequence.id)
    assert saved is not None
    assert saved["snapshot_sha256"] == "snapshot-sha"
    assert saved["source_document"] == document
    assert await plans.get_drawing_plan(sequence.id) is None
    assert service.get(sequence.id).items[0].runs == ()


@pytest.mark.asyncio
async def test_route_save_conflict_returns_409_without_job() -> None:
    document = _document()
    tampered = _tampered_document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    first = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-conflict"},
    )
    assert first.status_code == 201, first.text
    conflict = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(tampered, sequence_revision=2),
        headers={"x-drawing-plan-scope": "route-conflict"},
    )
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["detail"]["code"] == "source_snapshot_sha_conflict"
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_route_recovery_with_latest_document_is_rejected() -> None:
    document = _document()
    latest = _latest_document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    planned = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-recovery-latest"},
    )
    assert planned.status_code == 201, planned.text
    job_id = planned.json()["source"]["prompt_generation_job_id"]
    rejected = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(latest, recovery_job_id=job_id),
        headers={"x-drawing-plan-scope": "route-recovery-latest"},
    )
    assert rejected.status_code == 422, rejected.text
    assert len(store.requests) == 1


def test_route_recovery_without_source_document_uses_job_pin() -> None:
    document = _document()
    service, _sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document))
    client = _route_client(service, store)
    planned = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=_route_body(document),
        headers={"x-drawing-plan-scope": "route-pin-recovery"},
    )
    assert planned.status_code == 201, planned.text
    job_id = planned.json()["source"]["prompt_generation_job_id"]
    body = _route_body(document)
    body.pop("source_document")
    body["recovery_job_id"] = job_id
    recovered = client.post(
        "/api/v1/sequences/seq_drawing_plan/drawing-plan/plan",
        json=body,
        headers={"x-drawing-plan-scope": "route-pin-recovery"},
    )
    assert recovered.status_code == 201, recovered.text
    assert recovered.json()["source"]["prompt_generation_job_id"] == job_id
    assert len(store.requests) == 1
