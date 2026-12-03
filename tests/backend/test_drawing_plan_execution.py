"""作画計画→Run 接続（drawing_plan_execution）の fake transport テスト。

実外部 LLM・課金生成・実 DB は使わず、キュー hook と照会を fake で
差し替えて正式な境界契約（公開 get 契約・build_scene_run_request・
冪等キー・受領照合・不明状態・初回確認）だけを検証する。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from generation_studio.drawing_plan import DrawingPlanError, DrawingPlanService
from generation_studio.drawing_plan_execution import (
    DrawingPlanExecutionError,
    DrawingPlanExecutionService,
)
from generation_studio.manuscript_source import build_manuscript_source
from generation_studio.sequence import (
    ImageStructuredCapabilities,
    InMemorySequenceStore,
    SequenceConflict,
    SequenceService,
)

BODY = "行くよ、待って。川が光っている。"


class _Registry:
    """selection_resolver の fake。resolve() が選択 dict を返す。"""

    def __init__(
        self,
        *,
        provider_id: str = "fake",
        capabilities: ImageStructuredCapabilities | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.capabilities = capabilities

    def resolve(self, selection_id: str) -> dict[str, Any]:
        resolved: dict[str, Any] = {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": self.provider_id,
            "provider_model_id": (
                "nai-diffusion-4-5-full" if self.provider_id == "novelai" else "fake-model"
            ),
            "settings": {},
        }
        if self.capabilities is not None:
            resolved["structured_capabilities"] = self.capabilities
        return resolved


def _doc() -> dict[str, Any]:
    return build_manuscript_source(
        {
            "work": {"id": "w_exec", "title": "River"},
            "episodes": [
                {
                    "id": "e_exec",
                    "title": "River",
                    "body": BODY,
                    "current_rev_no": 1,
                }
            ],
            "characters": [],
        },
        "w_exec",
        "exec-snapshot",
    )


def _range(doc: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    passage = doc["passages"][0]
    return {
        "episode_id": "e_exec",
        "start": start,
        "end": end,
        "text_sha256": passage["text_sha256"],
    }


def _full_range(doc: dict[str, Any]) -> dict[str, Any]:
    return _range(doc, 0, len(doc["passages"][0]["text"]))


def _substring_range(doc: dict[str, Any], needle: str) -> dict[str, Any]:
    text = doc["passages"][0]["text"]
    start = text.index(needle)
    return _range(doc, start, start + len(needle))


def _panel(
    panel_id: str,
    order: int,
    doc: dict[str, Any],
    *,
    appearances: list[dict[str, Any]] | None = None,
    dialogues: list[dict[str, Any]] | None = None,
    instant: str = "River at moment 1",
) -> dict[str, Any]:
    return {
        "id": panel_id,
        "reading_order": order,
        "purpose": "Landscape",
        "instant": instant,
        "composition": "wide view",
        "source_ranges": [_full_range(doc)],
        "appearances": appearances or [],
        "dialogues": dialogues or [],
    }


def _appearance(appearance_id: str, character_id: str) -> dict[str, Any]:
    return {
        "id": appearance_id,
        "character_id": character_id,
        "action": "standing",
        "expression": "calm",
        "clothing": "",
        "props": "",
        "placement": "center",
    }


def _plan(
    doc: dict[str, Any],
    pages: list[dict[str, Any]],
    *,
    characters: list[dict[str, Any]] | None = None,
    utterances: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "drawing_plan.v1",
        "plan_id": "dp_exec",
        "title": "River plan",
        "mode": "manga",
        "render_method": "page_direct",
        "dialogue_policy": "faithful",
        "source_document": doc,
        "source_ranges": [_full_range(doc)],
        "characters": characters
        if characters is not None
        else [
            {"id": "char_a", "name": "Aoi", "appearance": "blue hair"},
            {"id": "char_b", "name": "Ren", "appearance": "black hair"},
        ],
        "utterances": utterances or [],
        "utterance_inventory_status": "confirmed",
        "unconfirmed_utterances": [],
        "adaptation_decisions": [],
        "pages": pages,
    }


def _page(page_id: str, ordinal: int, panels: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": page_id,
        "ordinal": ordinal,
        "reading_direction": "rtl",
        "layout": "single",
        "panels": panels,
    }


class _Queue:
    """fake の Run 境界。受領を保持し、保存済み request_json も返す。"""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.requests: list[Any] = []
        self.receipts: dict[str, dict[str, Any]] = {}
        self.error = error

    def hook(self, request: Any) -> dict[str, Any]:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        receipt = {
            "run_id": request.run_id,
            "status": "queued",
            "output_version_ids": [f"outv_{request.run_id}"],
            "request_json": request.to_request_dict(),
        }
        self.receipts[request.idempotency_key] = receipt
        return receipt

    def lookup(self, key: str) -> dict[str, Any] | None:
        return self.receipts.get(key)


def _setup(
    plan: dict[str, Any],
    *,
    provider_id: str = "fake",
    capabilities: ImageStructuredCapabilities | None = None,
    sequence_id: str = "seq_exec",
    item_id: str = "sqi_pg1",
    extra_item_ids: tuple[str, ...] = (),
    queue: _Queue | None = None,
) -> tuple[SequenceService, DrawingPlanExecutionService, str, int]:
    registry = _Registry(provider_id=provider_id, capabilities=capabilities)
    sequences = SequenceService(store=InMemorySequenceStore(), selection_resolver=registry)
    sequence = sequences.create(
        {
            "id": sequence_id,
            "title": "作画計画テスト",
            "image_model_selection_id": "ims_exec",
            "items": [
                {
                    "item_id": item_id,
                    "title": "1ページ目",
                    "description": "river",
                    "visual_prompt": "river",
                    "overrides": {"adopted_output_version_id": "outv_adopted"},
                },
                *(
                    {
                        "item_id": extra_id,
                        "title": f"{index + 2}ページ目",
                        "description": "river",
                        "visual_prompt": "river",
                        "overrides": {},
                    }
                    for index, extra_id in enumerate(extra_item_ids)
                ),
            ],
        }
    )
    plans = DrawingPlanService(sequences)
    saved = asyncio.run(
        plans.save_drawing_plan(sequence.id, plan, sequence_revision=sequence.revision)
    )
    queue = queue if queue is not None else _Queue()
    service = DrawingPlanExecutionService(
        plans,
        selection_resolver=registry,
        run_queue_hook=queue.hook,
        run_lookup=queue.lookup,
    )
    return sequences, service, sequence.id, int(saved["sequence_revision"])


def _dialogue_plan(doc: dict[str, Any]) -> dict[str, Any]:
    utterances = [
        {
            "id": "u1",
            "kind": "spoken",
            "speaker_character_id": "char_a",
            "source_ranges": [_substring_range(doc, "行くよ")],
        },
        {
            "id": "u2",
            "kind": "spoken",
            "speaker_character_id": "char_b",
            "source_ranges": [_substring_range(doc, "待って")],
        },
    ]
    dialogues_pn1 = [
        {
            "id": "d1",
            "text": "行くよ",
            "kind": "spoken",
            "speaker_character_id": "char_a",
            "placement": "balloon",
            "utterance_spans": [{"utterance_id": "u1", "start": 0, "end": 3}],
        }
    ]
    dialogues_pn2 = [
        {
            "id": "d2",
            "text": "待って",
            "kind": "spoken",
            "speaker_character_id": "char_b",
            "placement": "balloon",
            "utterance_spans": [{"utterance_id": "u2", "start": 0, "end": 3}],
        }
    ]
    page = _page(
        "pg1",
        1,
        [
            _panel(
                "pn1",
                1,
                doc,
                appearances=[_appearance("ap1", "char_a")],
                dialogues=dialogues_pn1,
            ),
            _panel(
                "pn2",
                2,
                doc,
                appearances=[_appearance("ap2", "char_a"), _appearance("ap3", "char_b")],
                dialogues=dialogues_pn2,
                instant="River at moment 2",
            ),
        ],
    )
    return _plan(doc, [page], utterances=utterances)


def test_same_character_two_panels_dialogue_correspondence_novelai() -> None:
    doc = _doc()
    queue = _Queue()
    _, service, sequence_id, _ = _setup(
        _dialogue_plan(doc), provider_id="novelai", queue=queue
    )
    result = asyncio.run(service.execute(sequence_id, confirm=True))

    assert result["status"] == "done"
    assert len(queue.requests) == 1
    request = queue.requests[0]
    characters = request.image_semantics.characters
    # 同一人物が2コマに登場し、登場ごとのプロンプトが残る
    assert [c.label for c in characters].count("char_a") == 2
    assert [c.label for c in characters].count("char_b") == 1
    page = result["pages"][0]
    by_key = {
        (entry["panel_id"], entry["character_id"]): entry
        for entry in page["correspondences"]
    }
    assert by_key[("pn1", "char_a")]["dialogue_texts"] == ["行くよ"]
    assert by_key[("pn2", "char_a")]["dialogue_texts"] == []
    assert by_key[("pn2", "char_b")]["dialogue_texts"] == ["待って"]
    # 台詞は話者の人物プロンプトにだけ Text: として付く（正式 NovelAI payload）
    for entry in page["correspondences"]:
        prompt = characters[entry["character_prompt_index"]].prompt
        for text in entry["dialogue_texts"]:
            assert f"Text: {text}" in prompt
    a_prompts = [c.prompt for c in characters if c.label == "char_a"]
    assert sum("Text: 行くよ" in prompt for prompt in a_prompts) == 1
    assert all("待って" not in prompt for prompt in a_prompts)
    assert "行くよ" in request.dialogue and "待って" in request.dialogue


def test_silent_page_without_characters() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)
    result = asyncio.run(service.execute(sequence_id, confirm=True))

    page = result["pages"][0]
    assert page["status"] == "queued"
    assert page["silent"] is True
    assert page["character_prompt_count"] == 0
    assert len(queue.requests) == 1


def test_repeated_layout_pages_queue_independently() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(
        doc,
        [
            _page("pg1", 1, [_panel("pn1", 1, doc, appearances=[_appearance("ap1", "char_a")])]),
            _page("pg2", 2, [_panel("pn2", 1, doc, appearances=[_appearance("ap2", "char_a")])]),
        ],
    )
    _, service, sequence_id, _ = _setup(plan, queue=queue, extra_item_ids=("sqi_pg2",))
    result = asyncio.run(service.execute(sequence_id, confirm=True))

    assert [page["status"] for page in result["pages"]] == ["queued", "queued"]
    assert len(queue.requests) == 2
    assert queue.requests[0].idempotency_key != queue.requests[1].idempotency_key


def test_capability_shortage_is_unsupported() -> None:
    doc = _doc()
    queue = _Queue()
    capabilities = ImageStructuredCapabilities(multi_character=True, max_character_prompts=1)
    plan = _plan(
        doc,
        [
            _page(
                "pg1",
                1,
                [
                    _panel(
                        "pn1",
                        1,
                        doc,
                        appearances=[
                            _appearance("ap1", "char_a"),
                            _appearance("ap2", "char_b"),
                        ],
                    )
                ],
            )
        ],
    )
    _, service, sequence_id, _ = _setup(
        plan, provider_id="novelai", capabilities=capabilities, queue=queue
    )
    result = asyncio.run(service.execute(sequence_id, confirm=True))

    page = result["pages"][0]
    assert page["status"] == "unsupported"
    assert any(item["code"] == "capability_unsupported" for item in page["unsupported"])
    assert queue.requests == []


def test_unresolved_material_blocks_generation() -> None:
    doc = _doc()
    queue = _Queue()
    characters = [
        {
            "id": "char_a",
            "name": "Aoi",
            "appearance": "blue hair",
            "material_refs": [{"id": "mat_missing", "revision": 3}],
        }
    ]
    plan = _plan(
        doc,
        [_page("pg1", 1, [_panel("pn1", 1, doc, appearances=[_appearance("ap1", "char_a")])])],
        characters=characters,
    )
    _, service, sequence_id, _ = _setup(plan, queue=queue)

    blocked = asyncio.run(service.execute(sequence_id, confirm=False))
    assert blocked["status"] == "needs_confirmation"
    assert any(
        item["code"] == "material_unconfirmed" for item in blocked["needs_confirmation"]
    )
    assert queue.requests == []

    # 確認を付けた場合は進めるが、未確認素材はページ結果に明示され続ける
    # （黙って落とさない）。
    confirmed = asyncio.run(service.execute(sequence_id, confirm=True))
    assert confirmed["pages"][0]["status"] == "queued"
    assert any(
        item["code"] == "material_unconfirmed"
        for item in confirmed["pages"][0]["needs_confirmation"]
    )
    assert len(queue.requests) == 1

    # 素材が存在しないと解決された場合は検証エラーで止まる
    with pytest.raises(DrawingPlanError):
        asyncio.run(
            service.execute(
                sequence_id,
                confirm=True,
                material_resolver=lambda _material_id, _revision: False,
            )
        )
    assert len(queue.requests) == 1


def test_stale_sequence_revision_is_rejected() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, revision = _setup(plan, queue=queue)

    with pytest.raises(SequenceConflict):
        asyncio.run(
            service.execute(
                sequence_id, confirm=True, expected_sequence_revision=revision + 10
            )
        )
    assert queue.requests == []


def test_prepare_is_script_only_and_creates_no_runs() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)
    result = asyncio.run(service.prepare_execution(sequence_id, confirm=True))

    assert result["pages"][0]["request_digest"]
    assert result["pages"][0].get("run_id") is None
    assert queue.requests == []


def test_initial_review_is_standard_for_new_manga_plan() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)

    result = asyncio.run(service.execute(sequence_id))
    assert result["status"] == "needs_confirmation"
    entry = next(
        item
        for item in result["needs_confirmation"]
        if item["code"] == "initial_plan_review_required"
    )
    assert entry["page_ids"] == ["pg1"]
    assert entry["page_count"] == 1
    assert queue.requests == []

    confirmed = asyncio.run(service.execute(sequence_id, confirm=True))
    assert confirmed["pages"][0]["status"] == "queued"
    assert len(queue.requests) == 1


def test_same_key_reused_and_conflicting_key_rejected() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)

    first = asyncio.run(
        service.execute(sequence_id, confirm=True, operation_idempotency_key="op-x")
    )
    assert first["pages"][0]["status"] == "queued"
    key = first["pages"][0]["idempotency_key"]
    assert "op-x" in key and sequence_id in key and "pg1" in key

    second = asyncio.run(
        service.execute(sequence_id, confirm=True, operation_idempotency_key="op-x")
    )
    assert second["pages"][0]["status"] == "reused"
    assert len(queue.requests) == 1

    conflict = asyncio.run(
        service.execute(sequence_id, confirm=True, operation_idempotency_key="op-x", seed=123)
    )
    assert conflict["pages"][0]["status"] == "conflict"
    assert conflict["pages"][0]["error"]["code"] == "operation_key_conflict"
    assert len(queue.requests) == 1


def test_user_key_is_namespaced_per_sequence() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)
    _, service2, sequence_id2, _ = _setup(plan, sequence_id="seq_exec2", queue=queue)

    first = asyncio.run(
        service.execute(sequence_id, confirm=True, operation_idempotency_key="op-shared")
    )
    second = asyncio.run(
        service2.execute(sequence_id2, confirm=True, operation_idempotency_key="op-shared")
    )
    assert first["pages"][0]["status"] == "queued"
    assert second["pages"][0]["status"] == "queued"
    assert first["pages"][0]["idempotency_key"] != second["pages"][0]["idempotency_key"]
    assert len(queue.requests) == 2


def test_unknown_send_is_never_resent() -> None:
    doc = _doc()
    queue = _Queue(error=TimeoutError("gateway timeout"))
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)

    first = asyncio.run(service.execute(sequence_id, confirm=True))
    assert first["pages"][0]["status"] == "unknown"
    assert first["pages"][0]["resent"] is False

    # サービスを作り直しても、同じ計画サービス配下では再送しない
    recreated = DrawingPlanExecutionService(
        service.plan_service,
        selection_resolver=_Registry(),
        run_queue_hook=queue.hook,
        run_lookup=queue.lookup,
    )
    second = asyncio.run(recreated.execute(sequence_id, confirm=True))
    assert second["pages"][0]["status"] == "unknown"
    assert second["pages"][0].get("queue_calls", 0) == 0
    assert second["pages"][0]["send_previously_unknown"] is True
    assert len(queue.requests) == 1


def test_regeneration_preserves_adopted_outputs() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    sequences, service, sequence_id, _ = _setup(plan, queue=queue)
    before = sequences.get(sequence_id).model_dump()

    first = asyncio.run(service.execute(sequence_id, confirm=True))
    first_run_id = first["pages"][0]["run_id"]
    assert first["pages"][0]["output_version_ids"] == [f"outv_{first_run_id}"]

    regenerated = asyncio.run(service.execute(sequence_id, confirm=True, regenerate=True))
    page = regenerated["pages"][0]
    assert page["status"] == "queued"
    assert page["regeneration_of_run_id"] == first_run_id
    assert page["output_version_ids"] == [f"outv_{page['run_id']}"]
    # 既存 Run の受領と採用版は書き換わらない。Sequence 自体も変更しない。
    base_key = first["pages"][0]["idempotency_key"]
    assert queue.receipts[base_key]["output_version_ids"] == [f"outv_{first_run_id}"]
    after = sequences.get(sequence_id).model_dump()
    assert after["items"] == before["items"]


def test_item_mapping_uses_handoff_item_id() -> None:
    doc = _doc()
    queue = _Queue()
    plan = _plan(doc, [_page("pg1", 1, [_panel("pn1", 1, doc)])], characters=[])
    _, service, sequence_id, _ = _setup(plan, queue=queue)
    result = asyncio.run(service.execute(sequence_id, confirm=True))

    assert queue.requests[0].scene_id == "sqi_pg1"
    assert result["pages"][0]["item_id"] == "sqi_pg1"

    # ページ item を持たない単独 Sequence も例外としない（B追補
    # 1794018724 の設計判断）。対応する item が無いページは queue 前に
    # 全体を拒否し、孤立した page id のまま queue しない。
    queue2 = _Queue()
    _, service2, sequence_id2, _ = _setup(
        plan, sequence_id="seq_exec3", item_id="sqi_other", queue=queue2
    )
    with pytest.raises(DrawingPlanExecutionError) as excinfo2:
        asyncio.run(service2.execute(sequence_id2, confirm=True))
    assert excinfo2.value.code == "sequence_item_not_connected"
    assert excinfo2.value.details["page_ids"] == ["pg1"]
    assert queue2.requests == []

    # ページ item を持つ Sequence（86 引継ぎ構造）で対応する item が
    # 無いページは、孤立した page id のまま queue せず、未接続を明示
    # して queue 前に停止する。
    queue3 = _Queue()
    _, service3, sequence_id3, _ = _setup(
        plan, sequence_id="seq_exec4", item_id="sqi_pg2", queue=queue3
    )
    with pytest.raises(DrawingPlanExecutionError) as excinfo:
        asyncio.run(service3.execute(sequence_id3, confirm=True))
    assert excinfo.value.code == "sequence_item_not_connected"
    assert excinfo.value.details["page_ids"] == ["pg1"]
    assert queue3.requests == []


def test_generic_adapter_dialogue_is_explicitly_unsupported() -> None:
    doc = _doc()
    queue = _Queue()
    _, service, sequence_id, _ = _setup(_dialogue_plan(doc), queue=queue)
    result = asyncio.run(service.execute(sequence_id, confirm=True))

    page = result["pages"][0]
    assert page["status"] == "unsupported"
    assert any(
        item["code"] == "dialogue_rendering_unsupported" for item in page["unsupported"]
    )
    assert queue.requests == []
