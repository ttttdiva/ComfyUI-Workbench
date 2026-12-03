"""Stage B: シナリオのbeatからN場面を選び、場面ごとに素材を解決する。

指示文に Pose / 衣装が複数あっても、sequence全体ではなく場面ごとに1件へ
解決する（従来の一括解決は contradiction = HTTP 409 だった）。人数・castは
server側の scene_selection[ordinal] が正（追記2 案3）。候補は1回だけ読む。
保存行には素材の id / label / 人数だけを持ち、テンプレ本文は含めない。
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

from .storyboard_materials import (
    StoryboardMaterialRef,
    StoryboardMaterialResolutionError,
    StoryboardMaterialRole,
    StoryboardMaterialSelection,
    _candidates_by_role,
    _latest_by_component,
    _resolve_marker_component,
    _scan_unmarked_component,
    choose_storyboard_material,
    parse_planner_direction_markers,
    parse_planner_direction_party_size,
    pose_party_size_and_template,
)

SCENE_SELECTION_CONTRACT_VERSION = "storyboard_scene_selection.v1"
MULTI_VALUE_ROLES: tuple[StoryboardMaterialRole, ...] = (
    StoryboardMaterialRole.POSE,
    StoryboardMaterialRole.OUTFIT,
)
_DRAW_WORDS = frozenset({"", "draw", "none", "null", "auto", "抽選"})
_STORY_ID_LIMIT = 176

Candidates = Mapping[StoryboardMaterialRole | str, Sequence[tuple[Any, StoryboardMaterialRef]]]


class StoryboardSceneSelectionError(ValueError):
    """Stage B出力が不正で、場面を確定できない。"""


def _normalize_candidates(candidates_by_role: Candidates) -> dict[StoryboardMaterialRole, tuple[tuple[Any, StoryboardMaterialRef], ...]]:
    result: dict[StoryboardMaterialRole, tuple[tuple[Any, StoryboardMaterialRef], ...]] = {}
    for raw_role, rows in candidates_by_role.items():
        role = raw_role if isinstance(raw_role, StoryboardMaterialRole) else StoryboardMaterialRole(str(raw_role))
        result[role] = tuple(rows)
    return result


def _pose_size(model: Any) -> int:
    return int(pose_party_size_and_template(model)[0])


def resolve_direction_material_pool(
    direction: str,
    candidates_by_role: Candidates,
) -> tuple[dict[StoryboardMaterialRole, StoryboardMaterialRef], dict[StoryboardMaterialRole, tuple[StoryboardMaterialRef, ...]], int | None]:
    """指示文の明示素材を解決する。Pose/衣装は複数可（pool）、他roleは1件だけ。

    不明・曖昧は従来どおり StoryboardMaterialResolutionError。Pose の人数は
    指示文に人数語があるときだけ照合する（呼出し側は場面ごとにも照合する）。
    """

    text = str(direction or "")
    normalized = _normalize_candidates(candidates_by_role)
    pins: dict[StoryboardMaterialRole, StoryboardMaterialRef] = {}
    pools: dict[StoryboardMaterialRole, tuple[StoryboardMaterialRef, ...]] = {}
    if not text.strip():
        return pins, pools, None
    party_size = parse_planner_direction_party_size(text)
    markers = parse_planner_direction_markers(text)
    for role in StoryboardMaterialRole:
        rows = normalized.get(role, ())
        if role in MULTI_VALUE_ROLES:
            found: dict[str, tuple[Any, StoryboardMaterialRef]] = {}
            for value in markers.get(role, ()):
                model, ref = _resolve_marker_component(role, value, rows)
                found.setdefault(ref.component_id, (model, ref))
            if not found:
                # 明示marker（ポーズ:/衣装:）だけがpoolになる。markerなしの本文一致は
                # 従来どおり1件だけ許し、複数一致は ambiguous で止める。
                scanned = _scan_unmarked_component(role, text, rows)
                if scanned is not None:
                    found[scanned[1].component_id] = scanned
            if role is StoryboardMaterialRole.POSE and party_size is not None:
                for model, _ref in found.values():
                    if _pose_size(model) != party_size:
                        raise StoryboardMaterialResolutionError(role.value, "party_size", "pinned pose party_size does not match the requested count")
            refs = tuple(ref for _model, ref in found.values())
            if len(refs) == 1:
                pins[role] = refs[0]
            elif refs:
                pools[role] = refs
            continue
        marker_pin = None
        if role in markers:
            resolved = [_resolve_marker_component(role, value, rows) for value in markers[role]]
            if len({pair[1].component_id for pair in resolved}) > 1:
                raise StoryboardMaterialResolutionError(role.value, "contradiction")
            marker_pin = resolved[0]
        scan_pin = _scan_unmarked_component(role, text, rows)
        if marker_pin is not None and scan_pin is not None and marker_pin[1].component_id != scan_pin[1].component_id:
            raise StoryboardMaterialResolutionError(role.value, "contradiction")
        chosen = marker_pin or scan_pin
        if chosen is not None:
            pins[role] = chosen[1]
    return pins, pools, party_size


def pose_slug(ref: StoryboardMaterialRef) -> str:
    """namespace_path の最後の区切り（例: storyboard/pose/embrace → embrace）。"""

    return str(ref.namespace_path).rstrip("/").rsplit("/", 1)[-1]


def scene_story_id(story_id: str, ordinal: int) -> str:
    """場面ごとの抽選key。長すぎるときはdigestで短縮する。"""

    value = f"{story_id}:scene:{int(ordinal)}"
    if len(value) <= _STORY_ID_LIMIT:
        return value
    digest = hashlib.sha256(str(story_id).encode("utf-8")).hexdigest()[:32]
    return f"sbs_{digest}:scene:{int(ordinal)}"


def _text(value: Any, field: str, limit: int, *, required: bool = False) -> str:
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise StoryboardSceneSelectionError(f"scene {field} is required")
    if len(text) > limit:
        raise StoryboardSceneSelectionError(f"scene {field} is too long")
    return text


def _ref_payload(ref: StoryboardMaterialRef) -> dict[str, Any]:
    return {"component_id": ref.component_id, "component_revision_id": ref.component_revision_id, "label": ref.label}


_DEFAULT_ALIASES: dict[StoryboardMaterialRole, tuple[str, ...]] = {
    StoryboardMaterialRole.BACKGROUND: ("background", "location"),
    StoryboardMaterialRole.CHARACTER: ("character",),
    StoryboardMaterialRole.OUTFIT: ("outfit",),
    StoryboardMaterialRole.EXPRESSION: ("expression", "emotion"),
}


def _default_ref(
    role: StoryboardMaterialRole,
    defaults: Mapping[str, Any] | None,
    normalized: Mapping[StoryboardMaterialRole, Sequence[tuple[Any, StoryboardMaterialRef]]],
) -> StoryboardMaterialRef | None:
    """開始時の選択（identityのみ）を候補の revision へ解決する。候補に無ければ失敗する。"""

    if not isinstance(defaults, Mapping):
        return None
    raw = next((defaults.get(name) for name in _DEFAULT_ALIASES[role] if isinstance(defaults.get(name), Mapping)), None)
    if raw is None:
        return None
    revision_id = str(raw.get("component_revision_id") or "")
    component_id = str(raw.get("candidate_id") or raw.get("component_id") or "")
    rows = tuple(normalized.get(role, ()))
    if revision_id:
        for _model, ref in rows:
            if ref.component_revision_id == revision_id:
                return ref
    elif component_id:
        latest = [ref for _model, ref in _latest_by_component(rows) if ref.component_id == component_id]
        if latest:
            return latest[0]
    else:
        return None
    raise StoryboardMaterialResolutionError(role.value, "unresolved", "start-time material selection is not a known candidate")


# --- Stage Bの衣装状態・Poseの補正（server側で決定論的に行う） ---
_OUTFIT_LEVEL_WORDS = ("着衣", "はだけ", "脱衣")
_PARTIAL_OUTFIT_MARKERS = ("はだけ", "乱れ", "脱ぎかけ", "半裸", "下着", "ずれ", "disheveled", "unbutton", "partially")
_DIRECTION_LEVEL_MARKERS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("着衣", "着たまま", "服を着")),
    (1, ("はだけ", "乱れ", "脱ぎかけ", "半裸")),
    (2, ("脱衣", "全裸", "裸", "ヌード", "nude", "naked")),
)
_ORDER_WORDS = ("前半", "中盤", "後半", "終盤", "序盤", "最初", "最後", "途中", "次第に", "やがて", "その後", "続いて")


def outfit_level(outfit_state: str | None) -> int:
    """衣装状態の段階: 0=着衣 / 1=はだけ / 2=脱衣。判定はprompt側の脱衣判定と同じ基準を使う。"""

    from .storyboard_scenario_runtime import outfit_state_is_undressed

    text = str(outfit_state or "").strip().casefold()
    if outfit_state_is_undressed(text):
        return 2
    if any(marker in text for marker in _PARTIAL_OUTFIT_MARKERS):
        return 1
    return 0


def direction_outfit_levels(direction: str) -> tuple[int, ...]:
    """指示文が求める衣装段階（昇順）。「半裸」は脱衣ではなく、はだけとして数える。"""

    text = str(direction or "").casefold()
    levels: set[int] = set()
    for level, markers in _DIRECTION_LEVEL_MARKERS:
        probe = text.replace("半裸", "") if level == 2 else text
        if any(marker in probe for marker in markers):
            levels.add(level)
    return tuple(sorted(levels))


def _honor_beat_outfit_state(stage_b_state: str, beat_state: str) -> tuple[str, str]:
    """Stage Aのbeatの衣装状態を正とする。段階が食い違えばbeatの値で置き換える。"""

    if not beat_state:
        return stage_b_state, "stage_b"
    if not stage_b_state or outfit_level(stage_b_state) != outfit_level(beat_state):
        return beat_state, "beat"
    return stage_b_state, "stage_b"


def _repair_outfit_progression(drafts: list[dict[str, Any]], direction: str, beat_states: Mapping[int, str]) -> None:
    """指示文が衣装の段階変化（例: 着衣→はだけ→脱衣）を求めるのに、単調に進まない・
    途中の段階が抜けるときは、場面を段階ごとの連続ブロックへ決定論的に割り当てる。"""

    required = direction_outfit_levels(direction)
    if len(required) < 2 or not drafts:
        return
    levels = [outfit_level(draft["outfit_state"]) for draft in drafts]
    monotonic = all(left <= right for left, right in pairwise(levels))
    if monotonic and set(required) <= set(levels):
        return
    count = len(drafts)
    for index, draft in enumerate(drafts):
        target = required[min(len(required) - 1, index * len(required) // count)]
        if outfit_level(draft["outfit_state"]) == target:
            continue
        beat_state = beat_states.get(int(draft["beat_ref"]), "")
        draft["outfit_state"] = beat_state if beat_state and outfit_level(beat_state) == target else _OUTFIT_LEVEL_WORDS[target]
        draft["outfit_state_source"] = "progression_fallback"


def _repair_pose_assignment(
    drafts: list[dict[str, Any]],
    required: Sequence[StoryboardMaterialRef],
    direction: str,
    pose_size: Any,
) -> None:
    """指示文で明示したPoseが偏り・欠落・順序違いなく使われるよう、場面を補正する。

    - 明示Poseが1件: 1場面以上で使う。
    - 明示Poseがk件(k>=2): 各Poseを max(1, N//k - 1) 場面以上で使う。指示文に順序語
      （前半・終盤など）があれば、指示文に書いた順に並ぶ（戻らない）こと。
    満たさないときは、指示文の順で連続ブロックに割り当てる（決定論的fallback）。
    """

    if not required or not drafts:
        return
    count = len(drafts)
    kinds = len(required)
    if kinds > count:
        raise StoryboardSceneSelectionError("explicit pose from the direction is not used by any scene")
    order = [ref.component_id for ref in required]
    ids = [draft["pose"].component_id for draft in drafts]
    minimum = 1 if kinds == 1 else max(1, count // kinds - 1)
    balanced = all(ids.count(component_id) >= minimum for component_id in order)
    ordered = True
    if kinds >= 2 and any(word in str(direction or "") for word in _ORDER_WORDS):
        positions = [order.index(component_id) for component_id in ids if component_id in order]
        ordered = all(left <= right for left, right in pairwise(positions))
    if balanced and ordered:
        return
    for index, draft in enumerate(drafts):
        target = required[index * kinds // count]
        if pose_size(target) != draft["party_size"]:
            raise StoryboardMaterialResolutionError(StoryboardMaterialRole.POSE.value, "party_size", "direction pose party_size does not match the scene")
        if draft["pose"].component_id != target.component_id:
            draft["pose"] = target
            draft["pose_source"] = "direction_fallback"


def select_scene_materials(
    scenes: Sequence[Mapping[str, Any]],
    *,
    candidates_by_role: Candidates,
    direction: str,
    story_id: str,
    seed: int,
    scene_count: int,
    beat_ordinals: Sequence[int],
    cast_ids: Sequence[str],
    defaults: Mapping[str, Any] | None = None,
    beat_outfit_states: Mapping[int, str] | None = None,
) -> tuple[list[dict[str, Any]], list[StoryboardMaterialSelection]]:
    """Stage B出力を検証し、場面ごとの scene_selection 行と素材選択を返す。

    defaults は開始時の素材選択（planner DTO: location/character/outfit/emotion）。
    指定があれば共通素材（人物・背景）と衣装・表情の既定にその revision を使う。
    beat_outfit_states は Stage A の beat ordinal → 衣装状態。Stage B の衣装状態より優先し、
    指示文の段階変化と明示Poseの使用は server 側で補正する（決定論的）。
    """

    if not isinstance(scenes, Sequence) or isinstance(scenes, (str, bytes)) or len(scenes) != int(scene_count):
        raise StoryboardSceneSelectionError("scene selection count does not match the request")
    normalized = _normalize_candidates(candidates_by_role)
    known_beats = {int(value) for value in beat_ordinals}
    known_cast = {str(value) for value in cast_ids}
    pins, pools, _party = resolve_direction_material_pool(direction, normalized)

    def latest(role: StoryboardMaterialRole) -> tuple[tuple[Any, StoryboardMaterialRef], ...]:
        return _latest_by_component(normalized.get(role, ()))

    def model_for(role: StoryboardMaterialRole, ref: StoryboardMaterialRef) -> Any:
        for model, candidate in normalized.get(role, ()):
            if candidate.component_revision_id == ref.component_revision_id:
                return model
        raise StoryboardMaterialResolutionError(role.value, "unresolved")

    def draw(role: StoryboardMaterialRole, key: str, *, pool: Sequence[StoryboardMaterialRef] | None = None, party_size: int | None = None) -> StoryboardMaterialRef:
        rows = latest(role)
        if pool:
            ids = {ref.component_id for ref in pool}
            rows = tuple(pair for pair in rows if pair[1].component_id in ids)
        return choose_storyboard_material(rows, role_id=role.value, story_id=key, seed=seed, party_size=party_size)

    fallback_roles: list[str] = []

    def named(role: StoryboardMaterialRole, value: Any) -> StoryboardMaterialRef | None:
        label = "" if value is None else str(value).strip()
        if label.casefold() in _DRAW_WORDS:
            return None
        try:
            return _resolve_marker_component(role, label, normalized.get(role, ()))[1]
        except StoryboardMaterialResolutionError as exc:
            # LLMのlabelは候補へのヒントに過ぎない。候補外・曖昧なら抽選/既定へ戻し、
            # どのroleを戻したかだけを記録する（labelの本文は残さない）。
            if exc.reason not in {"unresolved", "ambiguous"}:
                raise
            fallback_roles.append(role.value)
            return None

    fixed = {role: _default_ref(role, defaults, normalized) for role in _DEFAULT_ALIASES}
    # 開始時に固定した版を、指示文の名前解決（最新版）より優先する。同じ素材の
    # 旧版を指すときだけ置き換え、別素材の指示は従来どおり方向文の解決を残す。
    for role, ref in fixed.items():
        if ref is not None and role in pins and pins[role].component_id == ref.component_id:
            pins[role] = ref
    shared: dict[StoryboardMaterialRole, StoryboardMaterialRef] = {}
    for role in (StoryboardMaterialRole.CHARACTER, StoryboardMaterialRole.BACKGROUND):
        shared[role] = pins.get(role) or fixed.get(role) or draw(role, story_id)

    pose_pool = pools.get(StoryboardMaterialRole.POSE)
    beat_states = {int(key): str(value or "").strip()[:80] for key, value in (beat_outfit_states or {}).items()}
    drafts: list[dict[str, Any]] = []
    previous_beat = 0
    previous_outfit: StoryboardMaterialRef | None = None
    for index, scene in enumerate(scenes):
        if not isinstance(scene, Mapping):
            raise StoryboardSceneSelectionError("scene selection entry is not an object")
        ordinal = scene.get("ordinal")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal != index + 1:
            raise StoryboardSceneSelectionError("scene ordinal must be consecutive from 1")
        beat_ref = scene.get("beat_ref")
        if isinstance(beat_ref, bool) or not isinstance(beat_ref, int) or beat_ref not in known_beats or beat_ref <= previous_beat:
            raise StoryboardSceneSelectionError("scene beat_ref must be a known beat in strictly ascending order")
        previous_beat = beat_ref
        party_size = scene.get("party_size")
        if isinstance(party_size, bool) or not isinstance(party_size, int) or not 1 <= party_size <= 8:
            raise StoryboardSceneSelectionError("scene party_size is invalid")
        cast_refs = scene.get("cast_refs")
        cast_set = {str(value) for value in cast_refs} if isinstance(cast_refs, (list, tuple)) else set()
        if not isinstance(cast_refs, (list, tuple)) or len(cast_refs) != party_size or len(cast_set) != len(cast_refs) or not cast_set <= known_cast:
            raise StoryboardSceneSelectionError("scene cast_refs must list party_size known cast members")
        key = scene_story_id(story_id, ordinal)
        fallback_roles.clear()

        pose = named(StoryboardMaterialRole.POSE, scene.get("pose"))
        pose_source = "explicit"
        if pose is None:
            pose_source = "draw"
            pose = pins.get(StoryboardMaterialRole.POSE) or draw(StoryboardMaterialRole.POSE, key, pool=pose_pool, party_size=party_size)
        if _pose_size(model_for(StoryboardMaterialRole.POSE, pose)) != party_size:
            raise StoryboardMaterialResolutionError(StoryboardMaterialRole.POSE.value, "party_size", "scene pose party_size does not match the scene")

        outfit = pins.get(StoryboardMaterialRole.OUTFIT) or named(StoryboardMaterialRole.OUTFIT, scene.get("outfit"))
        if outfit is None:
            outfit = previous_outfit or fixed.get(StoryboardMaterialRole.OUTFIT) or draw(
                StoryboardMaterialRole.OUTFIT, story_id, pool=pools.get(StoryboardMaterialRole.OUTFIT)
            )
        previous_outfit = outfit
        beat_state = beat_states.get(beat_ref, "")
        stage_b_state = _text(scene.get("outfit_state"), "outfit_state", 80, required=not beat_state)
        outfit_state, outfit_state_source = _honor_beat_outfit_state(stage_b_state, beat_state)
        expression = (
            pins.get(StoryboardMaterialRole.EXPRESSION)
            or named(StoryboardMaterialRole.EXPRESSION, scene.get("expression"))
            or fixed.get(StoryboardMaterialRole.EXPRESSION)
            or draw(StoryboardMaterialRole.EXPRESSION, key)
        )
        background = pins.get(StoryboardMaterialRole.BACKGROUND) or named(StoryboardMaterialRole.BACKGROUND, scene.get("background")) or shared[StoryboardMaterialRole.BACKGROUND]
        drafts.append({
            "ordinal": ordinal,
            "beat_ref": beat_ref,
            "party_size": party_size,
            "cast_refs": [str(value) for value in cast_refs],
            "key": key,
            "pose": pose,
            "pose_source": pose_source,
            "fallback_roles": list(fallback_roles),
            "outfit": outfit,
            "outfit_state": outfit_state,
            "outfit_state_source": outfit_state_source,
            "expression": expression,
            "background": background,
        })
    required = list(pose_pool or ())
    if StoryboardMaterialRole.POSE in pins:
        required.append(pins[StoryboardMaterialRole.POSE])
    _repair_pose_assignment(drafts, required, direction, lambda ref: _pose_size(model_for(StoryboardMaterialRole.POSE, ref)))
    _repair_outfit_progression(drafts, direction, beat_states)

    rows_out: list[dict[str, Any]] = []
    selections: list[StoryboardMaterialSelection] = []
    for draft in drafts:
        pose, outfit, expression, background = draft["pose"], draft["outfit"], draft["expression"], draft["background"]
        key = draft["key"]
        materials = {
            StoryboardMaterialRole.BACKGROUND: background,
            StoryboardMaterialRole.CHARACTER: shared[StoryboardMaterialRole.CHARACTER],
            StoryboardMaterialRole.OUTFIT: outfit,
            StoryboardMaterialRole.EXPRESSION: expression,
            StoryboardMaterialRole.POSE: pose,
        }
        selections.append(StoryboardMaterialSelection(story_id=key, selection_seed=int(seed), materials=materials))
        rows_out.append({
            "ordinal": draft["ordinal"],
            "beat_ref": draft["beat_ref"],
            "pose": pose.label,
            "pose_source": draft["pose_source"],
            "fallback_roles": list(draft["fallback_roles"]),
            # 英語テンプレには日本語labelが現れないため、id/slugで照合できるようにする。
            # pose_template_applied はStage Cでテンプレを実際に使った時だけTrueにする。
            "pose_component_id": pose.component_id,
            "pose_slug": pose_slug(pose),
            "pose_template_applied": False,
            "outfit_state": {"component": outfit.label, "state": draft["outfit_state"], "source": draft["outfit_state_source"]},
            "party_size": draft["party_size"],
            "cast_refs": list(draft["cast_refs"]),
            "expression": expression.label,
            "background": background.label,
            "story_id": key,
            "selection": {role.value: _ref_payload(ref) for role, ref in materials.items()},
        })
    return rows_out, selections


async def draw_scene_material_selections(
    store: Any,
    scope: Any,
    *,
    scenes: Sequence[Mapping[str, Any]],
    direction: str,
    story_id: str,
    seed: int,
    scene_count: int,
    beat_ordinals: Sequence[int],
    cast_ids: Sequence[str],
    beat_outfit_states: Mapping[int, str] | None = None,
) -> tuple[list[dict[str, Any]], list[StoryboardMaterialSelection]]:
    """既存Variation storeから候補を1回だけ読み、場面ごとに解決する。"""

    candidates = await _candidates_by_role(store, scope)
    return select_scene_materials(
        scenes,
        candidates_by_role=candidates,
        direction=direction,
        story_id=story_id,
        seed=seed,
        scene_count=scene_count,
        beat_ordinals=beat_ordinals,
        cast_ids=cast_ids,
        beat_outfit_states=beat_outfit_states,
    )


__all__ = [
    "MULTI_VALUE_ROLES",
    "SCENE_SELECTION_CONTRACT_VERSION",
    "StoryboardSceneSelectionError",
    "direction_outfit_levels",
    "draw_scene_material_selections",
    "outfit_level",
    "pose_slug",
    "resolve_direction_material_pool",
    "scene_story_id",
    "select_scene_materials",
]
