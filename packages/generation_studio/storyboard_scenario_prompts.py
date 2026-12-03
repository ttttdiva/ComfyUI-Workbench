"""Stage A（シナリオ）/ Stage B（場面選定）のLLM指示文。

- 1行目は指示（改行なし）、2行目以降はJSON。復旧は最初の改行で分割する。
- 素材は component_id・label・pose人数だけ。テンプレ本文は渡さない。
- 指示文が日本語なら本文を日本語で書くよう明示する。
- 16KB（UTF-8 byte）判定は共有関数を使う。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .storyboard_materials import (
    StoryboardMaterialRole,
    _latest_by_component,
    pose_party_size_and_template,
)
from .storyboard_prompt_contract import (
    STORYBOARD_PROMPT_MAX_BYTES,
    STORYBOARD_STAGE_REQUEST_MARKER,
    output_language_instruction,
    storyboard_prompt_too_large,
)
from .storyboard_scenario import SCENARIO_MAX_BEATS, StoryboardScenario

MAX_OPTIONS_PER_ROLE = 40
BEAT_SUMMARY_MAX_CHARS = 80


class StoryboardScenarioPromptError(ValueError):
    """Stage A/B の指示文が作れない（大きすぎる等）。"""


def material_identity_options(candidates_by_role: Mapping[Any, Any]) -> dict[str, list[dict[str, Any]]]:
    """役割ごとの素材 identity 一覧（テンプレ本文なし）。"""

    result: dict[str, list[dict[str, Any]]] = {}
    for raw_role, rows in candidates_by_role.items():
        role = raw_role if isinstance(raw_role, StoryboardMaterialRole) else StoryboardMaterialRole(str(raw_role))
        items: list[dict[str, Any]] = []
        for model, ref in _latest_by_component(tuple(rows))[:MAX_OPTIONS_PER_ROLE]:
            item: dict[str, Any] = {"component_id": ref.component_id, "label": ref.label}
            if role is StoryboardMaterialRole.POSE:
                item["party_size"] = int(pose_party_size_and_template(model)[0])
            items.append(item)
        result[role.value] = items
    return result


def _language(direction: str) -> str:
    instruction = output_language_instruction(direction)
    return f" {instruction}" if instruction else ""


# 16KB に収まるまで、役割ごとの候補数 → beat要約の長さの順に段階的に減らす。
_BUDGET_LEVELS: tuple[tuple[int, int | None], ...] = (
    (MAX_OPTIONS_PER_ROLE, None),
    (MAX_OPTIONS_PER_ROLE, BEAT_SUMMARY_MAX_CHARS * 2),
    (24, BEAT_SUMMARY_MAX_CHARS),
    (16, BEAT_SUMMARY_MAX_CHARS),
    (10, 60),
    (6, 40),
    (3, 24),
)


def _reduce_materials(materials: Any, limit: int, direction: str) -> Any:
    if not isinstance(materials, Mapping):
        return materials
    reduced: dict[str, Any] = {}
    for role, rows in materials.items():
        items = list(rows or ())
        # direction に書かれた素材（例: 体位）は削らずに先頭へ残す。
        pinned = [row for row in items if isinstance(row, Mapping) and row.get("label") and str(row["label"]) in direction]
        rest = [row for row in items if not any(row is item for item in pinned)]
        reduced[role] = (pinned + rest)[: max(limit, len(pinned))]
    return reduced


def _reduce_scenario(scenario: Any, limit: int | None) -> Any:
    if limit is None or not isinstance(scenario, Mapping):
        return scenario
    data = dict(scenario)
    data["synopsis"] = str(data.get("synopsis") or "")[: limit * 2]
    data["beats"] = [
        {**beat, "summary": str(beat.get("summary") or "")[:limit]} if isinstance(beat, Mapping) else beat
        for beat in data.get("beats") or ()
    ]
    return data


def _compose(head: str, payload: Mapping[str, Any]) -> str:
    if "\n" in head:
        raise StoryboardScenarioPromptError("instruction line must not contain a newline")
    direction = str(payload.get("direction") or "")
    for option_limit, summary_limit in _BUDGET_LEVELS:
        candidate = dict(payload)
        if "materials" in candidate:
            candidate["materials"] = _reduce_materials(candidate["materials"], option_limit, direction)
        if "scenario" in candidate:
            candidate["scenario"] = _reduce_scenario(candidate["scenario"], summary_limit)
        text = head + "\n" + json.dumps(candidate, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if not storyboard_prompt_too_large(text):
            return text
    raise StoryboardScenarioPromptError(
        f"Storyboard scenario prompt exceeds {STORYBOARD_PROMPT_MAX_BYTES} bytes even after reducing "
        "material options and beat summaries; shorten the direction"
    )


def _repair_note(repair: str) -> str:
    """修正依頼（1回だけの再試行）。違反の要約は安全なreasonから作った1行だけを入れる。"""

    text = " ".join(str(repair or "").split())[:300]
    if not text:
        return ""
    return f" 再出力: 前回の出力は不正だった（{text}）。指摘を直し、同じ形式のJSONだけを出力し直す。"


def scenario_prompt(
    *, direction: str, scene_count: int, materials: Mapping[str, Any], context: Mapping[str, Any], repair: str = ""
) -> str:
    """Stage A: 物語全体（beats + cast）を書かせる。"""

    min_beats = int(scene_count)
    max_beats = min(SCENARIO_MAX_BEATS, max(min_beats, min_beats * 2))
    head = (
        f"{STORYBOARD_STAGE_REQUEST_MARKER} (scenario). Stage A: まず物語全体のシナリオだけをJSONで書く。"
        " 形式: {\"title\",\"synopsis\",\"cast\":[{\"id\",\"label\",\"role\",\"component_id\"?,\"adult\":true}],"
        "\"beats\":[{\"ordinal\",\"summary\",\"location\",\"cast_refs\",\"pose_candidates\",\"outfit_state\",\"emotion\"}]}。"
        f" beats は {min_beats}〜{max_beats} 個、ordinal は1から昇順。summary は{BEAT_SUMMARY_MAX_CHARS}文字以内。登場人物は全員成人（adult:true）。"
        " 相手役は一般的な成人として本文で描写し、素材にない人物の component_id は書かない。"
        " 起承転結で場面・ポーズ・衣装の状態（着衣→はだけ→脱衣など）が自然に変化するようにする。"
        " 下のJSONの direction・materials・context に従い、素材は label で参照する。"
        + _language(direction)
        + _repair_note(repair)
    )
    payload = {
        "direction": direction,
        "scene_count": int(scene_count),
        "min_beats": min_beats,
        "max_beats": max_beats,
        "materials": dict(materials),
        "context": dict(context),
    }
    return _compose(head, payload)


def scene_selection_prompt(
    *, direction: str, scenario: StoryboardScenario, scene_count: int, materials: Mapping[str, Any], repair: str = ""
) -> str:
    """Stage B: シナリオから N 場面を選び、場面ごとのポーズ・衣装状態・人数・castを決めさせる。"""

    head = (
        f"{STORYBOARD_STAGE_REQUEST_MARKER} (scene selection). Stage B: シナリオから画像にする {int(scene_count)} 場面を選ぶ。"
        " 形式: {\"scenes\":[{\"ordinal\",\"beat_ref\",\"pose\",\"outfit\"?,\"outfit_state\",\"party_size\",\"cast_refs\",\"expression\"?}]}。"
        " ordinal は1から連番、beat_ref は beats の ordinal で厳密に昇順。"
        " pose は materials.pose の label（人数 party_size が場面の人数と一致するもの）か \"draw\"。"
        " direction に書かれたポーズは少なくとも1場面ずつ使う。"
        " cast_refs は cast の id を party_size 人分。outfit_state は衣装の状態を短く書く。"
        + _language(direction)
        + _repair_note(repair)
    )
    payload = {
        "direction": direction,
        "scene_count": int(scene_count),
        "scenario": scenario.model_dump(mode="json"),
        "materials": dict(materials),
    }
    return _compose(head, payload)


__all__ = [
    "BEAT_SUMMARY_MAX_CHARS",
    "MAX_OPTIONS_PER_ROLE",
    "StoryboardScenarioPromptError",
    "material_identity_options",
    "scenario_prompt",
    "scene_selection_prompt",
]
