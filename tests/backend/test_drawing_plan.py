import hashlib
import json
from copy import deepcopy

import pytest
from generation_studio.drawing_plan import (
    DrawingPlanError,
    DrawingPlanService,
    drawing_plan_sha256,
    validate_drawing_plan,
)
from generation_studio.manuscript_source import build_manuscript_source
from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceConflict,
    SequenceError,
    SequenceNotFound,
    SequenceService,
)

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
    has_episode_b = any(p["episode_id"] == "b" for p in document["passages"])
    b_range = [_full_range(document, "b")] if has_episode_b else []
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
            },
            {
                "id": "pg2",
                "ordinal": 2,
                "reading_direction": "rtl",
                "layout": "layout-2col",
                "panels": [
                    {
                        "id": "pn2",
                        "reading_order": 1,
                        "purpose": "静かな海",
                        "instant": "波だけの場面",
                        "composition": "水平線",
                        "source_ranges": b_range,
                        "appearances": [],
                        "dialogues": [],
                    }
                ],
            },
        ],
        "adaptation_decisions": [
            {
                "id": "ad1",
                "action": "preserve",
                "source_ranges": [],
                "utterance_ids": ["u1"],
                "target_ids": ["pn1"],
                "reason": "",
            },
        ],
        "utterance_inventory_status": "confirmed",
    }
    plan.update(overrides)
    return plan


def _codes(result):
    return [error["code"] for error in result["errors"]]


def test_valid_plan_passes():
    document = _document()
    result = validate_drawing_plan(_plan(document))
    assert result["valid"] is True
    assert result["errors"] == []
    assert result["plan_sha256"]
    assert result["source_snapshot_sha256"] == "snapshot-sha"
    # 素材の実在・scope は未接続のため未確認として返す（エラーではない）。
    assert [item["code"] for item in result["needs_confirmation"]] == ["material_unconfirmed"]
    # 話者不明は null のまま、無言ページ・同一レイアウトの反復も許される。
    assert result["utterance_inventory_status"] == "confirmed"


def test_invalid_schema_and_enums_are_specific_errors():
    document = _document()
    plan = _plan(document, schema="drawing_plan.v999", mode="anime")
    plan["render_method"] = "freeform"
    plan["dialogue_policy"] = "loose"
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert "invalid_schema" in _codes(result)
    assert _codes(result).count("invalid_enum") == 3


def test_duplicate_ids_are_rejected():
    document = _document()
    plan = _plan(document)
    plan["characters"].append(
        {"id": "ch1", "name": "別人", "appearance": "", "material_refs": []}
    )
    plan["pages"][0]["panels"][0]["id"] = "ch1"
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert _codes(result).count("duplicate_id") == 2


def test_unknown_references_are_specific_errors():
    document = _document()
    plan = _plan(document)
    plan["utterances"][0]["speaker_character_id"] = "chX"
    plan["pages"][0]["panels"][0]["appearances"][0]["character_id"] = "chX"
    plan["pages"][0]["panels"][0]["dialogues"][0]["utterance_spans"] = [
        {"utterance_id": "uX", "start": 0, "end": 1}
    ]
    plan["adaptation_decisions"][0]["target_ids"] = ["pnX"]
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    codes = _codes(result)
    assert codes.count("unknown_character") == 2
    assert "unknown_utterance" in codes
    assert "unknown_target" in codes


def test_old_sha_unknown_episode_and_bad_offsets():
    document = _document()
    plan = _plan(document)
    stale = dict(plan["source_ranges"][0])
    stale["text_sha256"] = "0" * 64
    plan["source_ranges"] = [stale]
    result = validate_drawing_plan(plan)
    assert "manuscript_sha_mismatch" in _codes(result)

    plan = _plan(document)
    plan["utterances"][0]["source_ranges"] = [
        {"episode_id": "z", "start": 0, "end": 1, "text_sha256": "x"}
    ]
    assert "unknown_episode" in _codes(validate_drawing_plan(plan))

    plan = _plan(document)
    bad = dict(plan["utterances"][0]["source_ranges"][0])
    bad["end"] = 9999
    plan["utterances"][0]["source_ranges"] = [bad]
    assert "range_out_of_bounds" in _codes(validate_drawing_plan(plan))

    plan = _plan(document)
    bad = dict(plan["utterances"][0]["source_ranges"][0])
    bad["start"] = "0"
    plan["utterances"][0]["source_ranges"] = [bad]
    assert "invalid_offset" in _codes(validate_drawing_plan(plan))


def test_duplicate_reading_order_only_within_same_page():
    document = _document()
    plan = _plan(document)
    panel = dict(plan["pages"][0]["panels"][0])
    panel["id"] = "pn1b"
    panel["dialogues"] = []
    plan["pages"][0]["panels"].append(panel)
    result = validate_drawing_plan(plan)
    assert "duplicate_reading_order" in _codes(result)
    # 別ページで同じ読み順は許される（基本計画の pn1/pn2 は共に 1）。
    assert validate_drawing_plan(_plan(document))["valid"] is True


def test_preserve_all_text_mismatch():
    document = _document()
    plan = _plan(document)
    plan["pages"][0]["panels"][0]["dialogues"][0]["text"] = "行こう"
    result = validate_drawing_plan(plan)
    assert "dialogue_text_mismatch" in _codes(result)


def test_preserve_all_coverage_gap_and_overlap():
    document = _document()
    plan = _plan(document)
    del plan["pages"][0]["panels"][0]["dialogues"][1]
    assert "dialogue_coverage_gap" in _codes(validate_drawing_plan(plan))

    plan = _plan(document)
    first = plan["pages"][0]["panels"][0]["dialogues"][0]
    first["utterance_spans"] = [{"utterance_id": "u1", "start": 0, "end": 6}]
    first["text"] = "「行こう」と"
    assert "dialogue_coverage_overlap" in _codes(validate_drawing_plan(plan))


def test_preserve_all_merge_is_allowed():
    document = _document()
    plan = _plan(document)
    panel = plan["pages"][0]["panels"][0]
    panel["dialogues"] = [
        {
            "id": "d-merge",
            "text": U1_TEXT + U2_TEXT,
            "kind": "spoken",
            "speaker_character_id": "ch1",
            "utterance_spans": [
                {"utterance_id": "u1", "start": 0, "end": len(U1_TEXT)},
                {"utterance_id": "u2", "start": 0, "end": len(U2_TEXT)},
            ],
            "placement": "下",
        }
    ]
    assert validate_drawing_plan(plan)["valid"] is True


def test_preserve_all_partial_skips_unconfirmed_utterance():
    document = _document()
    plan = _plan(
        document,
        utterance_inventory_status="partial",
        unconfirmed_utterances=[{"utterance_id": "u2", "reason": "内心か地の文か未確定"}],
    )
    del plan["pages"][0]["panels"][0]["dialogues"][2]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    codes = [item["code"] for item in result["needs_confirmation"]]
    assert "utterance_inventory_unconfirmed" in codes
    assert "unconfirmed_utterance" in codes
    # 枠組み照合と一覧全体の確認未完了は別項目として返す。
    assert result["unconfirmed_utterances"] == [
        {"utterance_id": "u2", "reason": "内心か地の文か未確定"}
    ]


def test_faithful_policy_allows_shortening():
    document = _document()
    plan = _plan(document, dialogue_policy="faithful")
    panel = plan["pages"][0]["panels"][0]
    panel["dialogues"][0]["text"] = "行こう"
    del panel["dialogues"][1]
    assert validate_drawing_plan(plan)["valid"] is True


def test_whitespace_is_not_stripped():
    snapshot = {
        "work": {"id": "w1", "title": "空白"},
        "episodes": [{"id": "a", "title": "空白", "body": "  「行こう」  "}],
        "characters": [],
    }
    document = build_manuscript_source(snapshot, "w1", "sha-ws")
    plan = _plan(document)
    plan["utterances"] = [
        {
            "id": "u1",
            "source_ranges": [_full_range(document, "a")],
            "kind": "spoken",
            "speaker_character_id": None,
        }
    ]
    plan["pages"][0]["panels"][0]["source_ranges"] = [_full_range(document, "a")]
    plan["pages"][0]["panels"][0]["dialogues"] = [
        {
            "id": "d1",
            "text": "  「行こう」  ",
            "kind": "spoken",
            "speaker_character_id": None,
            "utterance_spans": [{"utterance_id": "u1", "start": 0, "end": 9}],
            "placement": "上",
        }
    ]
    assert validate_drawing_plan(plan)["valid"] is True
    plan["pages"][0]["panels"][0]["dialogues"][0]["text"] = "「行こう」"
    assert "dialogue_text_mismatch" in _codes(validate_drawing_plan(plan))


def test_newline_and_emoji_offsets_are_code_points():
    body = "旅人😀は言った。\n「行こう」"
    snapshot = {
        "work": {"id": "w1", "title": "絵文字"},
        "episodes": [{"id": "a", "title": "絵文字", "body": body}],
        "characters": [],
    }
    document = build_manuscript_source(snapshot, "w1", "sha-emoji")
    start = body.index("「行こう」")
    plan = _plan(document)
    plan["source_ranges"] = [_range(document, "a", 0, len(body))]
    plan["utterances"] = [
        {
            "id": "u1",
            "source_ranges": [_range(document, "a", start, len(body))],
            "kind": "spoken",
            "speaker_character_id": None,
        }
    ]
    plan["pages"][0]["panels"][0]["source_ranges"] = [_range(document, "a", 0, len(body))]
    plan["pages"][0]["panels"][0]["dialogues"] = [
        {
            "id": "d1",
            "text": "「行こう」",
            "kind": "spoken",
            "speaker_character_id": None,
            "utterance_spans": [{"utterance_id": "u1", "start": 0, "end": 5}],
            "placement": "上",
        }
    ]
    plan["pages"][1]["panels"][0]["source_ranges"] = []
    assert validate_drawing_plan(plan)["valid"] is True


def test_material_resolver_states():
    document = _document()
    assert validate_drawing_plan(_plan(document), material_resolver=lambda _id, _rev: True)[
        "needs_confirmation"
    ] == []
    result = validate_drawing_plan(_plan(document), material_resolver=lambda _id, _rev: False)
    assert "material_not_found" in _codes(result)
    result = validate_drawing_plan(_plan(document), material_resolver=lambda _id, _rev: None)
    assert [item["code"] for item in result["needs_confirmation"]] == ["material_unconfirmed"]


def test_adaptation_decision_reason_required():
    document = _document()
    plan = _plan(document)
    plan["adaptation_decisions"] = [
        {
            "id": "ad2",
            "action": "shorten",
            "source_ranges": [],
            "utterance_ids": ["u1"],
            "target_ids": ["d1"],
            "reason": "",
        }
    ]
    assert "missing_reason" in _codes(validate_drawing_plan(plan))
    # addition は確定事実ではなく提案として扱い、理由付きで保持できる。
    plan["adaptation_decisions"] = [
        {
            "id": "ad3",
            "action": "addition",
            "source_ranges": [],
            "utterance_ids": [],
            "target_ids": ["pn1"],
            "reason": "原作にない小道具の追加提案",
        }
    ]
    assert validate_drawing_plan(plan)["valid"] is True


def test_sha_excludes_revision():
    document = _document()
    plan = _plan(document)
    assert drawing_plan_sha256(plan) == drawing_plan_sha256({**plan, "revision": 99})
    assert drawing_plan_sha256(plan) != drawing_plan_sha256({**plan, "title": "別名"})


class SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {},
        }


def _service():
    return SequenceService(
        store=InMemorySequenceStore(), selection_resolver=SelectionRegistry()
    )


def _create_sequence(service):
    return service.create(
        {
            "id": "seq_dp1",
            "title": "Plan",
            "image_model_selection_id": "ims_fake",
            "items": [
                {
                    "item_id": "sqi_dp1",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        }
    )


@pytest.mark.asyncio
async def test_service_save_get_roundtrip():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    saved = await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    assert saved["plan_revision"] == 1
    assert saved["unchanged"] is False
    assert saved["plan"]["revision"] == 1
    # 内容SHAは正規化済み計画（既定値を含む）に対するもの。
    assert saved["plan_sha256"] == validate_drawing_plan(_plan(document))["plan_sha256"]
    assert saved["plan_sha256"] == saved["plan"]["sha256"]
    assert saved["plan"]["source_document"]["snapshot_sha256"] == "snapshot-sha"
    assert saved["versions"] == []
    fetched = await plans.get_drawing_plan(sequence.id)
    assert fetched is not None
    assert fetched["plan"]["title"] == "出発の作画"
    assert fetched["sequence_revision"] == sequence.revision + 1


@pytest.mark.asyncio
async def test_service_save_same_content_is_idempotent():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    first = await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    second = await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=first["sequence_revision"]
    )
    assert second["unchanged"] is True
    assert second["plan_revision"] == 1
    assert second["sequence_revision"] == first["sequence_revision"]
    assert second["versions"] == []
    assert service.get(sequence.id).revision == first["sequence_revision"]


@pytest.mark.asyncio
async def test_service_save_edit_adds_version():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    first = await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    edited = _plan(document, title="出発の作画・改訂")
    second = await plans.save_drawing_plan(
        sequence.id, edited, sequence_revision=first["sequence_revision"]
    )
    assert second["unchanged"] is False
    assert second["plan_revision"] == 2
    assert second["plan_sha256"] != first["plan_sha256"]
    assert [item["revision"] for item in second["versions"]] == [1]
    assert second["versions"][0]["sha256"] == first["plan_sha256"]
    assert second["sequence_revision"] == first["sequence_revision"] + 1


@pytest.mark.asyncio
async def test_service_save_stale_revision_conflicts():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    with pytest.raises(SequenceConflict) as excinfo:
        await plans.save_drawing_plan(
            sequence.id, _plan(document), sequence_revision=sequence.revision
        )
    assert getattr(excinfo.value, "code", "") == "sequence_revision_conflict"


@pytest.mark.asyncio
async def test_service_save_invalid_plan_raises():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    plan = _plan(_document())
    plan["mode"] = "anime"
    with pytest.raises(DrawingPlanError) as excinfo:
        await plans.save_drawing_plan(
            sequence.id, plan, sequence_revision=sequence.revision
        )
    assert any(error["code"] == "invalid_enum" for error in excinfo.value.errors)
    assert service.get(sequence.id).revision == sequence.revision


@pytest.mark.asyncio
async def test_service_get_missing_plan_returns_none():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    assert await plans.get_drawing_plan(sequence.id) is None
    with pytest.raises(SequenceNotFound):
        await plans.get_drawing_plan("seq_missing")


@pytest.mark.asyncio
async def test_service_save_preserves_other_provenance_and_items():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    service.update(
        sequence.id,
        {"provenance": {"external_keep": {"x": 1}}, "revision": sequence.revision},
    )
    current = service.get(sequence.id)
    saved = await plans.save_drawing_plan(
        sequence.id, _plan(_document()), sequence_revision=current.revision
    )
    updated = service.get(sequence.id)
    assert updated.provenance["external_keep"] == {"x": 1}
    assert updated.provenance["drawing_plan"]["current"]["revision"] == 1
    assert [item.item_id for item in updated.items] == ["sqi_dp1"]
    assert updated.revision == saved["sequence_revision"]


def test_duplicate_episode_id_in_source_document_is_machine_error():
    document = _document()
    plan = _plan(document, dialogue_policy="faithful")
    duplicated = dict(document["passages"][0])
    plan["source_document"] = {**document, "passages": [*document["passages"], duplicated]}
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert "duplicate_id" in _codes(result)
    # _utterance_text が重複で ManuscriptError を None に隠しても、
    # 原稿全体の検査（選択失敗）が欠落しない。
    assert "manuscript_selection_failed" in _codes(result)


def _type_error_cases():
    def pages_int(plan):
        plan["pages"] = 42

    def pages_dict(plan):
        plan["pages"] = {"pg1": {}}

    def pages_item_int(plan):
        plan["pages"] = [42]

    def panels_int(plan):
        plan["pages"][0]["panels"] = 42

    def dialogues_int(plan):
        plan["pages"][0]["panels"][0]["dialogues"] = 42

    def speaker_list(plan):
        plan["utterances"][0]["speaker_character_id"] = []

    def speaker_dict(plan):
        plan["utterances"][0]["speaker_character_id"] = {}

    def speaker_number(plan):
        plan["utterances"][0]["speaker_character_id"] = 42

    def utterance_ids_object(plan):
        plan["adaptation_decisions"][0]["utterance_ids"] = [{}]

    def utterance_ids_number(plan):
        plan["adaptation_decisions"][0]["utterance_ids"] = [42]

    def target_ids_list(plan):
        plan["adaptation_decisions"][0]["target_ids"] = [[]]

    def episode_id_list(plan):
        plan["utterances"][0]["source_ranges"][0]["episode_id"] = []

    def ranges_item_int(plan):
        plan["utterances"][0]["source_ranges"] = [42]

    def dialogue_speaker_list(plan):
        plan["pages"][0]["panels"][0]["dialogues"][0]["speaker_character_id"] = []

    def spans_item_int(plan):
        plan["pages"][0]["panels"][0]["dialogues"][0]["utterance_spans"] = [42]

    def pages_null(plan):
        plan["pages"] = None

    def utterances_null(plan):
        plan["utterances"] = None

    def characters_null(plan):
        plan["characters"] = None

    def passages_null(plan):
        plan["source_document"] = {**plan["source_document"], "passages": None}

    def source_ranges_int(plan):
        plan["source_ranges"] = 42

    return [
        ("pages=42", pages_int),
        ("pages=dict", pages_dict),
        ("pages=[42]", pages_item_int),
        ("panels=42", panels_int),
        ("dialogues=42", dialogues_int),
        ("speaker=[]", speaker_list),
        ("speaker={}", speaker_dict),
        ("speaker=42", speaker_number),
        ("utterance_ids=[{}]", utterance_ids_object),
        ("utterance_ids=[42]", utterance_ids_number),
        ("target_ids=[[]]", target_ids_list),
        ("episode_id=[]", episode_id_list),
        ("source_ranges=[42]", ranges_item_int),
        ("dialogue speaker=[]", dialogue_speaker_list),
        ("utterance_spans=[42]", spans_item_int),
        ("pages=None", pages_null),
        ("utterances=None", utterances_null),
        ("characters=None", characters_null),
        ("passages=None", passages_null),
        ("source_ranges=42", source_ranges_int),
    ]


def test_malformed_json_types_are_structured_errors_not_crashes():
    document = _document()
    for label, mutate in _type_error_cases():
        plan = _plan(document)
        mutate(plan)
        # TypeError で落ちず、構造化された invalid_type で valid=false になる。
        result = validate_drawing_plan(plan)
        assert result["valid"] is False, label
        assert "invalid_type" in _codes(result), label


def test_dialogue_kind_must_use_utterance_kind_contract():
    document = _document()
    plan = _plan(document)
    plan["pages"][0]["panels"][0]["dialogues"][0]["kind"] = "not-a-kind"
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert "invalid_enum" in _codes(result)


def _confirmation_codes(result):
    return {item["code"]: item["message"] for item in result["needs_confirmation"]}


def test_dialogue_speaker_change_needs_confirmation():
    document = _document()
    plan = _plan(document)
    plan["characters"].append(
        {"id": "ch2", "name": "案内人", "appearance": "案内人", "material_refs": []}
    )
    plan["pages"][0]["panels"][0]["dialogues"][0]["speaker_character_id"] = "ch2"
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    confirmations = _confirmation_codes(result)
    assert "dialogue_speaker_mismatch" in confirmations
    message = confirmations["dialogue_speaker_mismatch"]
    assert "u1" in message and "ch1" in message and "ch2" in message


def test_dialogue_speaker_dropped_to_null_needs_confirmation():
    document = _document()
    plan = _plan(document)
    plan["pages"][0]["panels"][0]["dialogues"][0]["speaker_character_id"] = None
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    confirmations = _confirmation_codes(result)
    assert "dialogue_speaker_dropped" in confirmations
    assert "u1" in confirmations["dialogue_speaker_dropped"]
    assert "ch1" in confirmations["dialogue_speaker_dropped"]


def test_dialogue_kind_mismatch_needs_confirmation():
    document = _document()
    plan = _plan(document)
    plan["pages"][0]["panels"][0]["dialogues"][0]["kind"] = "inner"
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    confirmations = _confirmation_codes(result)
    assert "dialogue_kind_mismatch" in confirmations
    message = confirmations["dialogue_kind_mismatch"]
    assert "u1" in message and "spoken" in message and "inner" in message


def test_multi_speaker_merge_shows_conflict_without_rewrite():
    document = _document()
    plan = _plan(document)
    plan["characters"].append(
        {"id": "ch2", "name": "案内人", "appearance": "案内人", "material_refs": []}
    )
    plan["utterances"][1]["speaker_character_id"] = "ch2"
    panel = plan["pages"][0]["panels"][0]
    panel["dialogues"] = [
        {
            "id": "d-merge",
            "text": U1_TEXT + U2_TEXT,
            "kind": "spoken",
            "speaker_character_id": "ch1",
            "utterance_spans": [
                {"utterance_id": "u1", "start": 0, "end": len(U1_TEXT)},
                {"utterance_id": "u2", "start": 0, "end": len(U2_TEXT)},
            ],
            "placement": "下",
        }
    ]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    confirmations = _confirmation_codes(result)
    assert "dialogue_multiple_speakers" in confirmations
    assert "ch1" in confirmations["dialogue_multiple_speakers"]
    assert "ch2" in confirmations["dialogue_multiple_speakers"]
    assert "dialogue_speaker_mismatch" in confirmations
    assert "dialogue_kind_mismatch" in confirmations
    # 強制的な同一話者への書換えはしない。計画は入力どおり保持される。
    saved_dialogue = result["normalized_plan"]["pages"][0]["panels"][0]["dialogues"][0]
    assert saved_dialogue["speaker_character_id"] == "ch1"
    assert result["normalized_plan"]["utterances"][1]["speaker_character_id"] == "ch2"


def test_unknown_speaker_assignment_is_confirmation_not_determination():
    document = _document()
    plan = _plan(document)
    # u2 の話者は原文では不明。dialogue 側で ch1 を指定した場合は、確定扱いに
    # せず「話者推定の提案」として要確認に返す（1793993714 の追加指摘 B）。
    # 原文の null は書き換えず、dialogue 側の指定もそのまま保持する。
    plan["pages"][0]["panels"][0]["dialogues"][2]["speaker_character_id"] = "ch1"
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    confirmations = _confirmation_codes(result)
    assert "dialogue_speaker_unconfirmed" in confirmations
    message = confirmations["dialogue_speaker_unconfirmed"]
    assert "u2" in message and "ch1" in message
    assert "dialogue_kind_mismatch" not in confirmations
    assert result["normalized_plan"]["utterances"][1]["speaker_character_id"] is None
    saved_dialogue = result["normalized_plan"]["pages"][0]["panels"][0]["dialogues"][2]
    assert saved_dialogue["speaker_character_id"] == "ch1"
    assert plan["utterances"][1]["speaker_character_id"] is None


@pytest.mark.asyncio
async def test_service_save_invalid_plan_keeps_existing_version():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    saved = await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    invalid = _plan(document, mode="anime")
    with pytest.raises(DrawingPlanError):
        await plans.save_drawing_plan(
            sequence.id, invalid, sequence_revision=saved["sequence_revision"]
        )
    fetched = await plans.get_drawing_plan(sequence.id)
    assert fetched is not None
    assert fetched["plan_revision"] == 1
    assert fetched["plan"]["title"] == "出発の作画"
    assert fetched["plan_sha256"] == saved["plan_sha256"]
    assert fetched["sequence_revision"] == saved["sequence_revision"]
    assert service.get(sequence.id).revision == saved["sequence_revision"]


def _faithful_confirmation_codes(result):
    return [
        item["code"]
        for item in result["needs_confirmation"]
        if item["code"].startswith("faithful_")
    ]


def test_faithful_omission_without_decision_needs_confirmation():
    document = _document()
    plan = _plan(document, dialogue_policy="faithful")
    plan["adaptation_decisions"] = []
    plan["pages"][0]["panels"][0]["dialogues"] = []
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    messages = [
        item["message"]
        for item in result["needs_confirmation"]
        if item["code"] == "faithful_utterance_omitted"
    ]
    assert any("u1" in message for message in messages)
    assert any("u2" in message for message in messages)


def test_faithful_omission_with_reasoned_omit_decision_is_allowed():
    document = _document()
    plan = _plan(document, dialogue_policy="faithful")
    plan["pages"][0]["panels"][0]["dialogues"] = []
    plan["adaptation_decisions"] = [
        {
            "id": "ad-omit",
            "action": "omit",
            "source_ranges": [],
            "utterance_ids": ["u1", "u2"],
            "target_ids": ["pn1"],
            "reason": "地の文として絵で表現する",
        }
    ]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    assert _faithful_confirmation_codes(result) == []


def test_faithful_partial_coverage_and_text_change_need_decisions():
    document = _document()
    plan = _plan(document, dialogue_policy="faithful")
    panel = plan["pages"][0]["panels"][0]
    panel["dialogues"][0]["text"] = "行こう"
    del panel["dialogues"][1]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    codes = _faithful_confirmation_codes(result)
    assert "faithful_utterance_unprocessed" in codes
    assert "faithful_dialogue_text_altered" in codes
    # 理由付きの短縮判断があれば同じ変更でも確認は出ない。
    plan["adaptation_decisions"] = [
        {
            "id": "ad-shorten",
            "action": "shorten",
            "source_ranges": [],
            "utterance_ids": ["u1"],
            "target_ids": ["d1"],
            "reason": "吹き出しに収めるため短縮",
        }
    ]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    assert _faithful_confirmation_codes(result) == []


def test_faithful_merge_needs_reasoned_merge_decision():
    document = _document()
    plan = _plan(document, dialogue_policy="faithful")
    panel = plan["pages"][0]["panels"][0]
    panel["dialogues"] = [
        {
            "id": "d-merge",
            "text": U1_TEXT + U2_TEXT,
            "kind": "spoken",
            "speaker_character_id": "ch1",
            "utterance_spans": [
                {"utterance_id": "u1", "start": 0, "end": len(U1_TEXT)},
                {"utterance_id": "u2", "start": 0, "end": len(U2_TEXT)},
            ],
            "placement": "下",
        }
    ]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    assert "faithful_merge_unexplained" in _faithful_confirmation_codes(result)
    plan["adaptation_decisions"] = [
        {
            "id": "ad-merge",
            "action": "merge",
            "source_ranges": [],
            "utterance_ids": ["u1", "u2"],
            "target_ids": ["d-merge"],
            "reason": "一つの吹き出しにまとめる",
        }
    ]
    result = validate_drawing_plan(plan)
    assert result["valid"] is True
    assert "faithful_merge_unexplained" not in _faithful_confirmation_codes(result)


def _long_document():
    return build_manuscript_source(
        {
            "work": {"id": "w1", "title": "長編の合成原稿"},
            "episodes": [
                {
                    "id": "a",
                    "body": TEXT_A + ("雪\n\U0001f30a " * 20_000)[:70_000],
                    "current_rev_no": 3,
                },
                {"id": "b", "body": TEXT_B, "current_rev_no": 1},
            ],
            "characters": [],
        },
        "w1",
        "long-snapshot-sha",
    )


@pytest.mark.asyncio
async def test_service_long_document_keeps_all_versions_outside_provenance():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _long_document()
    plan = _plan(document)
    first = await plans.save_drawing_plan(sequence.id, plan, sequence_revision=sequence.revision)
    assert first["plan_revision"] == 1
    edited = deepcopy(plan)
    edited["title"] = "編集後の合成計画"
    second = await DrawingPlanService(service).save_drawing_plan(
        sequence.id, edited, sequence_revision=first["sequence_revision"]
    )
    assert second["plan_revision"] == 2
    assert second["versions"][0]["sha256"] == first["plan_sha256"]
    # 別インスタンスから再読込しても全文と全版が戻る。
    reloaded = await DrawingPlanService(service).get_drawing_plan(sequence.id)
    assert reloaded["plan"]["source_document"] == document
    assert reloaded["plan"]["title"] == "編集後の合成計画"
    assert [item["revision"] for item in reloaded["versions"]] == [1]
    stored = service.get(sequence.id)
    assert [item.item_id for item in stored.items] == ["sqi_dp1"]
    # provenance の envelope は参照だけなので上限へ当たらない。
    envelope = stored.provenance["drawing_plan"]
    encoded = json.dumps(envelope, ensure_ascii=False)
    assert len(encoded.encode("utf-8")) < 200_000
    assert envelope["current"]["payload"]["storage_key"]
    assert "plan" not in envelope["current"]
    assert envelope["source_document"]["snapshot_sha256"] == "long-snapshot-sha"


@pytest.mark.asyncio
async def test_service_reads_legacy_inline_envelope():
    service = _service()
    sequence = _create_sequence(service)
    document = _document()
    plan = _plan(document)
    plan_sha = drawing_plan_sha256(plan)
    stored_plan = {**plan, "revision": 1, "sha256": plan_sha}
    legacy = {
        "schema": "drawing_plan.v1",
        "source_document": document,
        "source_snapshot_sha256": "snapshot-sha",
        "current": {
            "revision": 1,
            "sha256": plan_sha,
            "plan": stored_plan,
            "sequence_revision": sequence.revision + 1,
            "updated_at": "2026-11-07T00:00:00+00:00",
        },
        "versions": [],
    }
    service.update(
        sequence.id,
        {"provenance": {"drawing_plan": legacy}, "revision": sequence.revision},
    )
    fetched = await DrawingPlanService(service).get_drawing_plan(sequence.id)
    assert fetched is not None
    assert fetched["plan"]["title"] == "出発の作画"
    assert fetched["plan_sha256"] == plan_sha
    assert fetched["plan"]["source_document"]["snapshot_sha256"] == "snapshot-sha"


@pytest.mark.asyncio
async def test_source_snapshot_save_get_and_versions():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    assert await plans.get_source_snapshot(sequence.id) is None
    document = _document()
    saved = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    assert saved["snapshot_revision"] == 1
    assert saved["snapshot_id"] == "dpsnap_1"
    assert saved["snapshot_sha256"] == "snapshot-sha"
    assert saved["unchanged"] is False
    # 計画が無くても、別インスタンスから同じ版・SHAで解決できる。
    fetched = await DrawingPlanService(service).get_source_snapshot(sequence.id)
    assert fetched["source_document"] == document
    assert fetched["snapshot_revision"] == 1
    # 同じ内容の再保存は版を増やさない。
    again = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=saved["sequence_revision"]
    )
    assert again["unchanged"] is True
    assert again["snapshot_revision"] == 1
    # 古い Sequence revision は競合にする。
    with pytest.raises(SequenceConflict):
        await plans.save_source_snapshot(sequence.id, document, sequence_revision=sequence.revision)
    # 別の原稿は新しい版になり、旧版も SHA で解決できる。
    other = _long_document()
    updated = await plans.save_source_snapshot(
        sequence.id, other, sequence_revision=again["sequence_revision"]
    )
    assert updated["snapshot_revision"] == 2
    assert updated["snapshot_sha256"] == "long-snapshot-sha"
    by_sha = await plans.get_source_snapshot(sequence.id, snapshot_sha256="snapshot-sha")
    assert by_sha["source_document"] == document
    assert by_sha["snapshot_revision"] == 1
    latest = await plans.get_source_snapshot(sequence.id)
    assert latest["source_document"] == other


@pytest.mark.asyncio
async def test_source_snapshot_rejects_invalid_document():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    broken = deepcopy(_document())
    broken["passages"][0]["text"] = "改ざんされた本文"
    with pytest.raises(DrawingPlanError):
        await plans.save_source_snapshot(sequence.id, broken, sequence_revision=sequence.revision)
    assert await plans.get_source_snapshot(sequence.id) is None


def _rebound_document():
    """_document と同じ snapshot_sha256 で、発話のない章だけ本文が異なる原稿。

    章 a は同一なので、この原稿に対する計画も検証を通過する。本文の
    canonical bytes が変わるため payload checksum は変わる。
    """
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
            {
                "id": "b",
                "title": "海",
                "body": "海が広がっていた。波の音だけが聞こえた。やがて空が晴れた。",
                "body_etag": "etag-b2",
            },
        ],
        "characters": [],
    }
    return build_manuscript_source(snapshot, "w1", "snapshot-sha")


@pytest.mark.asyncio
async def test_source_snapshot_same_sha_different_body_is_rejected():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    saved = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    # 本文と章ごとの text_sha256 は正しく付け替えたが snapshot_sha256 は同じ。
    rebound = _rebound_document()
    assert rebound["snapshot_sha256"] == document["snapshot_sha256"]
    assert rebound != document
    with pytest.raises(SequenceConflict) as excinfo:
        await plans.save_source_snapshot(
            sequence.id, rebound, sequence_revision=saved["sequence_revision"]
        )
    assert getattr(excinfo.value, "code", "") == "source_snapshot_sha_conflict"
    # 拒否で Sequence は進まず、SHA 指定の解決は元の本文・版のまま固定される。
    assert service.get(sequence.id).revision == saved["sequence_revision"]
    by_sha = await DrawingPlanService(service).get_source_snapshot(
        sequence.id, snapshot_sha256="snapshot-sha"
    )
    assert by_sha["snapshot_revision"] == 1
    assert by_sha["source_document"] == document
    latest = await plans.get_source_snapshot(sequence.id)
    assert latest["snapshot_revision"] == 1
    assert latest["source_document"] == document


@pytest.mark.asyncio
async def test_source_snapshot_resend_of_old_version_reuses_it():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    first = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    other = _long_document()
    updated = await plans.save_source_snapshot(
        sequence.id, other, sequence_revision=first["sequence_revision"]
    )
    assert updated["snapshot_revision"] == 2
    # 旧版と同 SHA・同内容の再送は既存版を再利用し、新しい版を作らない。
    resent = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=updated["sequence_revision"]
    )
    assert resent["unchanged"] is True
    assert resent["snapshot_revision"] == 1
    assert resent["snapshot_id"] == "dpsnap_1"
    assert service.get(sequence.id).revision == updated["sequence_revision"]
    latest = await plans.get_source_snapshot(sequence.id)
    assert latest["snapshot_revision"] == 2
    assert latest["source_document"] == other


@pytest.mark.asyncio
async def test_rejected_snapshot_save_writes_no_cas_object(tmp_path):
    from generation_studio.drawing_plan import DrawingPlanPayloadStore
    from generation_studio.storage import CasStorage

    service = _service()
    sequence = _create_sequence(service)
    cas_root = tmp_path / "cas"
    plans = DrawingPlanService(
        service, payload_store=DrawingPlanPayloadStore(CasStorage(cas_root))
    )

    def object_count() -> int:
        return sum(1 for path in (cas_root / "objects").rglob("*") if path.is_file())

    document = _document()
    saved = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    count_after_save = object_count()
    assert count_after_save == 1
    # SHA 競合の拒否では CAS へ書かない。
    with pytest.raises(SequenceConflict):
        await plans.save_source_snapshot(
            sequence.id, _rebound_document(), sequence_revision=saved["sequence_revision"]
        )
    # 検証エラー・revision 競合の拒否でも CAS へ書かない。
    broken = deepcopy(document)
    broken["passages"][0]["text"] = "改ざんされた本文"
    with pytest.raises(DrawingPlanError):
        await plans.save_source_snapshot(
            sequence.id, broken, sequence_revision=saved["sequence_revision"]
        )
    with pytest.raises(SequenceConflict):
        await plans.save_source_snapshot(
            sequence.id, _long_document(), sequence_revision=sequence.revision
        )
    assert object_count() == count_after_save


@pytest.mark.asyncio
async def test_plan_save_rejected_when_snapshot_sha_bound_to_other_body():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    saved = await plans.save_source_snapshot(
        sequence.id, document, sequence_revision=sequence.revision
    )
    rebound_plan = _plan(_rebound_document())
    assert validate_drawing_plan(rebound_plan)["valid"] is True
    with pytest.raises(SequenceConflict) as excinfo:
        await plans.save_drawing_plan(
            sequence.id, rebound_plan, sequence_revision=saved["sequence_revision"]
        )
    assert getattr(excinfo.value, "code", "") == "source_snapshot_sha_conflict"
    assert await plans.get_drawing_plan(sequence.id) is None
    by_sha = await plans.get_source_snapshot(sequence.id, snapshot_sha256="snapshot-sha")
    assert by_sha["source_document"] == document


@pytest.mark.asyncio
async def test_plan_document_rebinding_between_plan_saves_is_rejected():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    first = await plans.save_drawing_plan(
        sequence.id, _plan(_document()), sequence_revision=sequence.revision
    )
    rebound_plan = _plan(_rebound_document(), title="差し替え後の計画")
    assert validate_drawing_plan(rebound_plan)["valid"] is True
    with pytest.raises(SequenceConflict) as excinfo:
        await plans.save_drawing_plan(
            sequence.id, rebound_plan, sequence_revision=first["sequence_revision"]
        )
    assert getattr(excinfo.value, "code", "") == "source_snapshot_sha_conflict"
    fetched = await plans.get_drawing_plan(sequence.id)
    assert fetched["plan_revision"] == 1
    assert fetched["plan"]["title"] == "出発の作画"


@pytest.mark.asyncio
async def test_source_snapshot_byte_size_tamper_is_rejected():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    await plans.save_source_snapshot(
        sequence.id, _document(), sequence_revision=sequence.revision
    )
    stored = service.get(sequence.id)
    envelope = deepcopy(stored.provenance["drawing_plan_source"])
    envelope["current"]["payload"]["byte_size"] += 1
    service.update(
        sequence.id,
        {"provenance": {"drawing_plan_source": envelope}, "revision": stored.revision},
    )
    with pytest.raises(SequenceError):
        await DrawingPlanService(service).get_source_snapshot(sequence.id)


@pytest.mark.asyncio
async def test_plan_byte_size_tamper_is_rejected():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    await plans.save_drawing_plan(
        sequence.id, _plan(_document()), sequence_revision=sequence.revision
    )
    stored = service.get(sequence.id)
    envelope = deepcopy(stored.provenance["drawing_plan"])
    envelope["current"]["payload"]["byte_size"] += 1
    service.update(
        sequence.id,
        {"provenance": {"drawing_plan": envelope}, "revision": stored.revision},
    )
    with pytest.raises(SequenceError):
        await DrawingPlanService(service).get_drawing_plan(sequence.id)


@pytest.mark.asyncio
async def test_plan_payload_swap_is_rejected_by_plan_sha():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    document = _document()
    await plans.save_drawing_plan(
        sequence.id, _plan(document), sequence_revision=sequence.revision
    )
    # 参照先を、checksum / byte_size が自己整合する別の正常な payload へ
    # 差し替えても、plan SHA の再計算で検出する。
    other_ref = plans.payload_store.put(_plan(document, title="差し替え計画"))
    stored = service.get(sequence.id)
    envelope = deepcopy(stored.provenance["drawing_plan"])
    envelope["current"]["payload"] = other_ref
    service.update(
        sequence.id,
        {"provenance": {"drawing_plan": envelope}, "revision": stored.revision},
    )
    with pytest.raises(SequenceError):
        await DrawingPlanService(service).get_drawing_plan(sequence.id)


@pytest.mark.asyncio
async def test_source_snapshot_payload_swap_is_rejected():
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    await plans.save_source_snapshot(
        sequence.id, _document(), sequence_revision=sequence.revision
    )
    # snapshot の参照先を別の正常な原稿 payload へ差し替えても、解決した
    # 本文の snapshot_sha256 と handle の不一致で検出する。
    other_ref = plans.payload_store.put(_long_document())
    stored = service.get(sequence.id)
    envelope = deepcopy(stored.provenance["drawing_plan_source"])
    envelope["current"]["payload"] = other_ref
    service.update(
        sequence.id,
        {"provenance": {"drawing_plan_source": envelope}, "revision": stored.revision},
    )
    with pytest.raises(SequenceError):
        await DrawingPlanService(service).get_source_snapshot(
            sequence.id, snapshot_sha256="snapshot-sha"
        )
