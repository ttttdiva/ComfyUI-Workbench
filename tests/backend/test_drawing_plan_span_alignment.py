import copy

import pytest
from generation_studio import drawing_plan_planner as candidate
from generation_studio.manuscript_source import select_manuscript_ranges

from tests.backend.test_drawing_plan_planner import _document, _plan


def fixture():
    doc = _document()
    plan = _plan(doc)
    utterance = plan["utterances"][0]
    source = select_manuscript_ranges(doc, utterance["source_ranges"])["selections"][0]["text"]
    dialogue = plan["pages"][0]["panels"][0]["dialogues"][0]
    dialogue["text"] = source[7:20]
    dialogue["utterance_spans"] = [{"utterance_id": utterance["id"], "start": 0, "end": 13}]
    plan["unconfirmed_utterances"] = [{"utterance_id": utterance["id"], "reason": "existing"}]
    return doc, plan, dialogue


def test_unique_shift_and_idempotent():
    doc, plan, dialogue = fixture()
    before = copy.deepcopy(plan)
    original_ids = [x["utterance_id"] for x in plan["unconfirmed_utterances"]]
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert dialogue["utterance_spans"][0]["start"] == 7
    assert dialogue["utterance_spans"][0]["end"] == 13
    assert [x["utterance_id"] for x in plan["unconfirmed_utterances"]] == original_ids
    assert plan["unconfirmed_utterances"][0]["reason"].startswith("existing")
    assert "0..13 -> 7..13; exact match" in plan["unconfirmed_utterances"][0]["reason"]
    assert before["pages"][0]["panels"][0]["dialogues"][0]["utterance_spans"][0]["start"] == 0
    fixed = copy.deepcopy(plan)
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert plan == fixed


@pytest.mark.parametrize("variant", ["unlisted", "no_match", "unknown", "duplicate", "multi_span", "multi_range", "bad_hash", "bounds", "bool", "long_reason"])
def test_ambiguous_cases_remain_unchanged(variant):
    doc, plan, dialogue = fixture()
    span = dialogue["utterance_spans"][0]
    utt = plan["utterances"][0]
    if variant == "unlisted":
        plan["unconfirmed_utterances"] = []
    elif variant == "no_match":
        dialogue["text"] = "not present"
    elif variant == "unknown":
        span["utterance_id"] = "unknown"
    elif variant == "duplicate":
        plan["utterances"].append(copy.deepcopy(utt))
    elif variant == "multi_span":
        dialogue["utterance_spans"].append(copy.deepcopy(span))
    elif variant == "multi_range":
        utt["source_ranges"].append(copy.deepcopy(utt["source_ranges"][0]))
    elif variant == "bad_hash":
        utt["source_ranges"][0]["text_sha256"] = "0" * 64
    elif variant == "bounds":
        span["end"] = 100000
    elif variant == "bool":
        span["start"] = True
    elif variant == "long_reason":
        plan["unconfirmed_utterances"][0]["reason"] = "x" * 16000
    before = copy.deepcopy(plan)
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert plan == before


def synthetic_document(text):
    from generation_studio.manuscript_source import build_manuscript_source

    return build_manuscript_source(
        {"work": {"id": "w1", "title": "fixture"}, "episodes": [{"id": "a", "title": "fixture", "body": text}], "characters": []},
        "w1", "synthetic",
    )


def simple_plan(doc, dialogue_text, start, end):
    from tests.backend.test_drawing_plan_planner import _full_range

    full = _full_range(doc, "a")
    dialogue = {"id": "d1", "text": dialogue_text, "utterance_spans": [{"utterance_id": "u1", "start": start, "end": end}]}
    plan = {"utterances": [{"id": "u1", "source_ranges": [full]}], "unconfirmed_utterances": [{"utterance_id": "u1", "reason": "prior"}], "pages": [{"panels": [{"dialogues": [dialogue]}]}]}
    return plan, dialogue


@pytest.mark.parametrize("source,text", [("abcabcX", "abc"), ("aaaaX", "aaa")])
def test_repeated_and_overlapping_matches_untouched(source, text):
    doc = synthetic_document(source)
    plan, _ = simple_plan(doc, text, 1, 2)
    before = copy.deepcopy(plan)
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert plan == before


def test_unicode_offsets_are_codepoints_not_utf16():
    special = "".join(map(chr, [0x96EA, 0x201C, 0x8A9E, 0x201D, 0x5C, 0x0A, 0x1F680]))
    assert chr(0x201C) in special and chr(0x201D) in special and chr(0x5C) in special and chr(10) in special
    assert len(special.encode("utf-16-le")) // 2 == len(special) + 1
    source = "abc" + special + "xyz"
    doc = synthetic_document(source)
    plan, dialogue = simple_plan(doc, special, 0, len(special))
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert dialogue["text"] == special
    assert dialogue["utterance_spans"][0]["start"] == 3
    assert dialogue["utterance_spans"][0]["end"] == 3 + len(special)


def test_full_passage_shift_thirteen_codepoints():
    from tests.backend.test_drawing_plan_planner import _full_range

    doc, plan, dialogue = fixture()
    plan["utterances"][0]["source_ranges"] = [_full_range(doc, "a")]
    source = doc["passages"][0]["text"]
    dialogue["text"] = source[7:20]
    assert len(dialogue["text"]) == 13
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert dialogue["utterance_spans"][0]["start"] == 7
    assert dialogue["utterance_spans"][0]["end"] == 20


def test_formal_coverage_counterexample_never_adds_unconfirmed():
    from generation_studio.drawing_plan import validate_drawing_plan

    doc, plan, dialogue = fixture()
    plan["unconfirmed_utterances"] = []
    before = copy.deepcopy(plan)
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert plan == before
    original_codes = {item["code"] for item in validate_drawing_plan(plan)["errors"]}
    assert "dialogue_text_mismatch" in original_codes
    naive = copy.deepcopy(plan)
    naive["unconfirmed_utterances"] = [{"utterance_id": "u1", "reason": "naive"}]
    naive_codes = {item["code"] for item in validate_drawing_plan(naive)["errors"]}
    assert original_codes - naive_codes
    assert dialogue["utterance_spans"][0]["start"] == 0


def test_output_mapping_and_normalization_do_not_mutate_either_path():
    import json
    from types import SimpleNamespace

    from tests.backend.test_drawing_plan_planner import (
        _FakeDrawingPlanPromptStore,
        _request,
        _scope,
    )

    doc, plan, _ = fixture()
    provider = candidate.PromptStoreDrawingPlanProvider(_FakeDrawingPlanPromptStore({}), scope=_scope("span"))
    request = _request(doc)
    for structured in (False, True):
        original = copy.deepcopy(plan)
        output = SimpleNamespace(positive=json.dumps(plan, ensure_ascii=False), structured_content=plan if structured else None)
        mapped = provider._plan_mapping_from_output(output)
        provider._normalize_plan(request, mapped, plan_id="dp1", document=doc)
        assert plan == original
        if structured:
            assert output.structured_content == original
        else:
            assert json.loads(output.positive) == original


def test_other_speaker_error_is_not_repaired():
    from generation_studio.drawing_plan import validate_drawing_plan

    doc, plan, dialogue = fixture()
    dialogue["speaker_character_id"] = "unknown-speaker"
    candidate._align_existing_unconfirmed_spans(plan, doc)
    errors = {item["code"] for item in validate_drawing_plan(plan)["errors"]}
    assert "unknown_character" in errors


def test_corrected_reason_survives_formal_route_save_get():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from apps.api.drawing_plan_planning_routes import create_drawing_plan_planning_router
    from apps.api.drawing_plan_routes import create_drawing_plan_router
    from tests.backend.test_drawing_plan_planner import (
        _auth_scope,
        _FakeDrawingPlanPromptStore,
        _route_body,
        _route_service,
    )

    doc, plan, _ = fixture()
    original = copy.deepcopy(plan)
    service, sequence = _route_service()
    store = _FakeDrawingPlanPromptStore(plan)
    app = FastAPI()
    app.include_router(create_drawing_plan_planning_router(service, auth_dependency=_auth_scope, prompt_store=store))
    app.include_router(create_drawing_plan_router(service, auth_dependency=_auth_scope))
    base = f"/api/v1/sequences/{sequence.id}/drawing-plan"
    with TestClient(app) as client:
        response = client.post(base + "/plan", json=_route_body(doc, sequence_revision=sequence.revision))
        assert response.status_code == 201
        proposal = response.json()
        saved = client.put(base, json={"sequence_revision": proposal["sequence_revision"], "plan": proposal["plan"]})
        assert saved.status_code == 200
        fetched = client.get(base)
        assert fetched.status_code == 200
        data = fetched.json()
        assert data["plan_sha256"] == saved.json()["plan_sha256"] == proposal["plan_sha256"]
        entries = data["plan"]["unconfirmed_utterances"]
        assert [x["utterance_id"] for x in entries] == [x["utterance_id"] for x in original["unconfirmed_utterances"]]
        assert entries[0]["reason"].startswith("existing") and "0..13 -> 7..13; exact match" in entries[0]["reason"]
        assert data["plan"]["utterance_inventory_status"] == "partial"
        assert plan == original


def test_material_failure_remains_after_alignment():
    from generation_studio.drawing_plan import validate_drawing_plan

    doc, plan, _ = fixture()
    candidate._align_existing_unconfirmed_spans(plan, doc)
    errors = {x["code"] for x in validate_drawing_plan(plan, material_resolver=lambda *_: False)["errors"]}
    assert "material_not_found" in errors


def test_reason_near_limit_fails_closed():
    doc, plan, _ = fixture()
    plan["unconfirmed_utterances"][0]["reason"] = "x" * 15999
    before = copy.deepcopy(plan)
    candidate._align_existing_unconfirmed_spans(plan, doc)
    assert plan == before
