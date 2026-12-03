"""作画計画の公開JSON境界と翻案追跡を独立した合成入力で確認する。"""

from copy import deepcopy

import pytest
from generation_studio.drawing_plan import validate_drawing_plan

from tests.backend.test_drawing_plan import _document, _plan


def _paths(value, prefix=()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield (*prefix, key)
            yield from _paths(child, (*prefix, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield (*prefix, index)
            yield from _paths(child, (*prefix, index))


def test_json_type_mutations_always_return_a_structured_result():
    """LLM／HTTPからの不正なJSON型を500相当の例外へ漏らさない。"""
    base = _plan(_document())
    assert validate_drawing_plan(base)["valid"] is True
    exercised = 0
    for path in _paths(base):
        for replacement in (None, True, 42, [], {}, "bad"):
            candidate = deepcopy(base)
            parent = candidate
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = replacement
            try:
                result = validate_drawing_plan(candidate)
            except Exception as exc:  # noqa: BLE001 - 全例外を入力パス付きの試験失敗にする。
                pytest.fail(
                    f"JSON field {path!r} with {type(replacement).__name__} "
                    f"raised {type(exc).__name__}"
                )
            assert isinstance(result["valid"], bool), path
            assert isinstance(result["errors"], list), path
            assert isinstance(result["needs_confirmation"], list), path
            exercised += 1
    assert exercised >= 500


def _non_material_findings(result):
    return [
        item
        for item in [*result["errors"], *result["needs_confirmation"]]
        if item["code"] != "material_unconfirmed"
    ]


def test_faithful_cannot_silently_omit_every_registered_utterance():
    plan = _plan(_document())
    plan["dialogue_policy"] = "faithful"
    plan["adaptation_decisions"] = []
    plan["pages"][0]["panels"][0]["dialogues"] = []
    result = validate_drawing_plan(plan)
    findings = _non_material_findings(result)
    assert findings, "忠実寄り翻案の全発話省略には対応と理由の確認が必要"
    rendered = str(findings)
    assert "u1" in rendered and "u2" in rendered


def test_unknown_source_speaker_is_not_silently_confirmed_by_dialogue():
    plan = _plan(_document())
    plan["utterances"][0]["speaker_character_id"] = None
    result = validate_drawing_plan(plan)
    findings = _non_material_findings(result)
    assert findings, "原文の不明話者を台詞側で推定した場合は確認が必要"
    assert plan["utterances"][0]["speaker_character_id"] is None
