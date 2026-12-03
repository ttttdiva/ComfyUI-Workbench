"""保存済み drawing_plan.v1/v2 のページを既存画像生成境界へ描画する純粋変換。

既存 Sequence / Run には触らない。計画の検証は
``generation_studio.drawing_plan.validate_drawing_plan`` に任せ、ここでは
保存済み計画の指定ページを ``StoryScene`` と ``ImageGenerationSemantics``
へ変換するだけにする。

- 人物IDと登場IDは別に保持し、同じ人物が別コマに現れる場合も各登場を
  残す。コマ順・構図・動作・表情・衣装・小道具・参照と話者・素材ID/revision
  の対応は対応表に残す。
- 未解決の素材を解決済みと扱わない。話者不明・複数話者統合・能力不足は
  黙って省略・別方式へ変更せず、要確認／未対応として返す。
- NAI 固有の ``Text:`` やピンはこのアダプタ内の表現・初期値として使い、
  共通計画の強制条件にしない。``novel_manga_v5.build_api_body`` の低水準
  表現（人物キャプションへ ``Text: {台詞}`` を付ける）を参照している。
  台詞を画像内へ描く正式経路はこの Text: 表現だけであり、汎用アダプタ
  には semantic request / worker の台詞描画経路がない。そのため汎用
  アダプタで台詞がある対象は、黙って落とさず未対応として返す。
- 計画本文を勝手に翻訳・短縮しない。長さ上限を超える場合は切り詰めず
  未対応として返す。
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from generation_studio.drawing_plan_layout import (
    DRAWING_PLAN_SCHEMA_V2,
    validate_drawing_plan_layout,
)
from generation_studio.image_semantics import (
    ImageCharacterPosition,
    ImageCharacterPrompt,
    ImageCharacterRegion,
    ImageGenerationSemantics,
    ImageStructuredCapabilities,
    validate_image_semantics_for_capabilities,
)
from generation_studio.scenario import (
    MAX_DESCRIPTION_CHARS,
    MAX_DIALOGUE_CHARS,
    MAX_PROMPT_CHARS,
    MAX_SCENES,
    StoryScene,
)

# Sequence.add_item と同じ無言 sentinel。台詞そのものではなく、台詞が
# 存在しないことを示す既存の表示用マーカーである。
NO_DIALOGUE = "(no dialogue)"

_ADAPTERS = ("novelai", "generic")


class DrawingPlanRenderError(ValueError):
    """描画対象のページ・コマが見つからない等、構造上の失敗。"""

    def __init__(self, message: str, *, code: str = "drawing_plan_render_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RenderedDrawingPlanPage:
    """1ページ（または page_direct の1対象）の描画結果。"""

    page_id: str
    target_id: str
    target_kind: str  # "page" | "panel"
    scene: StoryScene
    semantics: ImageGenerationSemantics
    # (panel_id, appearance_id) -> 人物プロンプト対応。
    correspondences: tuple[dict[str, Any], ...] = ()
    needs_confirmation: tuple[dict[str, str], ...] = ()
    unsupported: tuple[dict[str, str], ...] = ()
    silent: bool = False
    dialogue_texts: tuple[str, ...] = ()


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _join(parts: Any) -> str:
    return ", ".join(part for part in (str(item).strip() for item in parts) if part)


def _slot_center(index: int, count: int) -> ImageCharacterPosition:
    """default_character_center と同じ式を任意の人数へ一般化する。"""

    return ImageCharacterPosition(x=(float(index) + 0.5) / float(count), y=0.5)


def _slot_region(index: int, count: int) -> ImageCharacterRegion:
    """default_character_region と同じ式を任意の人数へ一般化する。"""

    return ImageCharacterRegion(x=float(index) / float(count), y=0.0, width=1.0 / float(count), height=1.0)


def _placement_to_scene(value: str) -> str:
    if "上" in value:
        return "top"
    if "下" in value:
        return "bottom"
    if "中央" in value or "真ん中" in value:
        return "center"
    return "bottom"


def _find_page(plan: Mapping[str, Any], page_id: str) -> Mapping[str, Any]:
    pages = plan.get("pages")
    if not isinstance(pages, list):
        raise DrawingPlanRenderError("作画計画に pages がありません", code="page_not_found")
    for page in pages:
        if isinstance(page, Mapping) and page.get("id") == page_id:
            return page
    raise DrawingPlanRenderError(f"ページが見つかりません: {page_id}", code="page_not_found")


def _find_panel(page: Mapping[str, Any], panel_id: str) -> Mapping[str, Any]:
    panels = page.get("panels")
    if not isinstance(panels, list):
        raise DrawingPlanRenderError("ページに panels がありません", code="panel_not_found")
    for panel in panels:
        if isinstance(panel, Mapping) and panel.get("id") == panel_id:
            return panel
    raise DrawingPlanRenderError(f"コマが見つかりません: {panel_id}", code="panel_not_found")


def _sorted_panels(page: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    panels = page.get("panels")
    if not isinstance(panels, list):
        return []
    ordered = [panel for panel in panels if isinstance(panel, Mapping)]
    ordered.sort(key=lambda panel: panel.get("reading_order") if isinstance(panel.get("reading_order"), int) else 0)
    return ordered


@dataclass
class _RenderState:
    needs_confirmation: list[dict[str, str]] = field(default_factory=list)
    unsupported: list[dict[str, str]] = field(default_factory=list)
    _seen_confirmations: set[tuple[str, str]] = field(default_factory=set)

    def confirm(self, code: str, message: str) -> None:
        key = (code, message)
        if key in self._seen_confirmations:
            return
        self._seen_confirmations.add(key)
        self.needs_confirmation.append({"code": code, "message": message})

    def reject(self, code: str, message: str) -> None:
        self.unsupported.append({"code": code, "message": message})



def _check_layout_metadata(
    plan: Mapping[str, Any],
    panels: list[Mapping[str, Any]],
    *,
    target_kind: str,
    state: _RenderState,
) -> bool:
    """座標を解釈する前に検証し、未接続の編集指定を黙って捨てない。"""

    issues = validate_drawing_plan_layout(plan)
    for issue in issues:
        state.reject(issue["code"], f'{issue["path"]}: {issue["message"]}')
    if issues or plan.get("schema") != DRAWING_PLAN_SCHEMA_V2:
        return not issues
    for panel in panels:
        panel_id = _text(panel.get("id"))
        if "visual" in panel:
            state.reject(
                "panel_visual_rendering_unsupported",
                f"コマ {panel_id} の採用画像参照を生成入力へ解決する経路は未接続です",
            )
        if target_kind == "page" and "frame" in panel:
            state.confirm(
                "panel_layout_advisory",
                "ページ一括生成ではコマ枠を文章と人物位置で指定します。"
                "厳密な枠線と余白の再現にはコマ別生成とページ合成が必要です",
            )
        for dialogue in panel.get("dialogues") or []:
            if not isinstance(dialogue, Mapping) or "lettering" not in dialogue:
                continue
            lettering = _mapping(dialogue["lettering"])
            if lettering.get("mode") == "overlay":
                state.reject(
                    "lettering_overlay_unsupported",
                    "編集可能な台詞の合成処理は未接続です。画像内生成へ自動変更しません",
                )
            elif set(lettering) - {"mode"}:
                state.reject(
                    "lettering_style_unsupported",
                    "台詞の位置・書字方向・吹き出し・フォントを指定する生成経路は未接続です",
                )
    return True


def _explicit_position(
    appearance: Mapping[str, Any],
    panel: Mapping[str, Any],
    *,
    target_kind: str,
    capabilities: ImageStructuredCapabilities | None,
    state: _RenderState,
) -> ImageCharacterPosition | None:
    """検証済みのコマ内座標だけを、生成対象の座標系へ写す。"""

    if "position" not in appearance:
        return None
    local = _mapping(appearance["position"])
    x, y = float(local["x"]), float(local["y"])
    if target_kind == "page":
        if "frame" not in panel:
            state.reject(
                "panel_frame_required",
                f"コマ {panel.get('id', '')} の人物位置をページへ写すにはコマ枠が必要です",
            )
            return None
        frame = _mapping(panel["frame"])
        x = float(frame["x"]) + float(frame["width"]) * x
        y = float(frame["y"]) + float(frame["height"]) * y
    if capabilities is not None and not capabilities.character_positioning:
        state.reject(
            "character_positioning_unsupported",
            "選択した生成方式は明示した人物位置に対応していません",
        )
    # validator が認める最大 1e-9 の加算誤差だけを端で丸める。
    return ImageCharacterPosition(x=min(1.0, x), y=min(1.0, y))


def _check_materials(
    plan: Mapping[str, Any],
    character_ids: list[str],
    characters: Mapping[str, Mapping[str, Any]],
    material_resolver: Callable[[str, Any], bool | None] | None,
    state: _RenderState,
) -> None:
    for character_id in character_ids:
        character = characters.get(character_id) or {}
        refs = character.get("material_refs")
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if not isinstance(ref, Mapping):
                continue
            material_id = ref.get("id")
            revision = ref.get("revision")
            if not isinstance(material_id, str) or not material_id:
                continue
            if material_resolver is None:
                state.confirm(
                    "material_unconfirmed",
                    f"素材 {material_id} (revision {revision}) の実在・scope は未接続のため未確認です",
                )
                continue
            resolved = material_resolver(material_id, revision)
            if resolved is True:
                continue
            if resolved is False:
                state.reject(
                    "material_not_found",
                    f"素材が見つかりません: {material_id} (revision {revision})",
                )
                continue
            state.confirm(
                "material_unconfirmed",
                f"素材 {material_id} (revision {revision}) の実在・scope は未確認です",
            )


def _dialogue_speakers(
    dialogue: Mapping[str, Any],
    utterances: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], str | None]:
    """発話対応から既知の話者一覧と、台詞側の既知の話者を返す。"""

    distinct: list[str] = []
    spans = dialogue.get("utterance_spans")
    if isinstance(spans, list):
        for span in spans:
            if not isinstance(span, Mapping):
                continue
            utterance = utterances.get(str(span.get("utterance_id") or ""))
            if utterance is None:
                continue
            speaker = utterance.get("speaker_character_id")
            if isinstance(speaker, str) and speaker and speaker not in distinct:
                distinct.append(speaker)
    speaker = dialogue.get("speaker_character_id")
    known_speaker = speaker if isinstance(speaker, str) and speaker else None
    return distinct, known_speaker


def _render_target(
    plan: Mapping[str, Any],
    page: Mapping[str, Any],
    panels: list[Mapping[str, Any]],
    *,
    target_id: str,
    target_kind: str,
    scene_ordinal: int,
    adapter: str,
    capabilities: ImageStructuredCapabilities | Mapping[str, Any] | None,
    material_resolver: Callable[[str, Any], bool | None] | None,
) -> RenderedDrawingPlanPage:
    state = _RenderState()
    layout_valid = _check_layout_metadata(
        plan, panels, target_kind=target_kind, state=state
    )
    is_v2 = plan.get("schema") == DRAWING_PLAN_SCHEMA_V2
    characters: dict[str, Mapping[str, Any]] = {}
    for character in plan.get("characters") or []:
        if isinstance(character, Mapping) and isinstance(character.get("id"), str):
            characters[str(character["id"])] = character
    utterances: dict[str, Mapping[str, Any]] = {}
    for utterance in plan.get("utterances") or []:
        if isinstance(utterance, Mapping) and isinstance(utterance.get("id"), str):
            utterances[str(utterance["id"])] = utterance

    if scene_ordinal < 1 or scene_ordinal > MAX_SCENES:
        state.reject(
            "scene_ordinal_out_of_range",
            f"対象の順序 {scene_ordinal} は StoryScene の上限 {MAX_SCENES} を超えています",
        )

    # 参照対応：同じ人物の別コマ登場も各登場を残す。
    slots: list[dict[str, Any]] = []
    for panel in panels:
        appearances = panel.get("appearances")
        if not isinstance(appearances, list):
            continue
        for appearance in appearances:
            if not isinstance(appearance, Mapping):
                continue
            character_id = appearance.get("character_id")
            if not isinstance(character_id, str) or character_id not in characters:
                # 検証済み計画では起きないはずだが、描画側でも黙って落とさない。
                state.reject(
                    "unknown_character",
                    f"存在しない人物の登場です: {character_id!r}",
                )
                continue
            slots.append({"panel": panel, "appearance": appearance, "character_id": character_id})

    _check_materials(
        plan,
        [slot["character_id"] for slot in slots],
        characters,
        material_resolver,
        state,
    )

    # 台詞の話者対応を先に決める。話者不明・複数話者は Text: へ付けない。
    panel_dialogues: dict[str, list[Mapping[str, Any]]] = {}
    dialogue_texts: list[str] = []
    text_by_character: dict[tuple[str, str], list[str]] = {}
    for panel in panels:
        panel_id = str(panel.get("id") or "")
        dialogues = panel.get("dialogues")
        entries: list[Mapping[str, Any]] = []
        if isinstance(dialogues, list):
            entries = [item for item in dialogues if isinstance(item, Mapping)]
        panel_dialogues[panel_id] = entries
        for dialogue in entries:
            text = _text(dialogue.get("text"))
            if text:
                dialogue_texts.append(text)
            distinct, known_speaker = _dialogue_speakers(dialogue, utterances)
            dialogue_id = str(dialogue.get("id") or panel_id)
            if known_speaker is None:
                state.confirm(
                    "dialogue_speaker_unknown",
                    f"台詞 {dialogue_id} の話者が不明のため、人物へ対応付けしません",
                )
                continue
            if len(distinct) > 1:
                state.confirm(
                    "dialogue_multiple_speakers",
                    f"台詞 {dialogue_id} は複数の話者の発話を統合しています: {', '.join(distinct)}",
                )
                continue
            if distinct and distinct != [known_speaker]:
                state.confirm(
                    "dialogue_speaker_mismatch",
                    f"台詞 {dialogue_id} の話者は {known_speaker} ですが、対応する発話の話者は {distinct[0]} です",
                )
                continue
            if adapter == "novelai" and _mapping(dialogue.get("lettering")).get("mode") != "overlay":
                # novel_manga_v5.build_api_body と同じ低水準表現。話者が
                # 確定した台詞だけを、その人物のキャプションへ Text: として付ける。
                text_by_character.setdefault((panel_id, known_speaker), []).append(text)

    if adapter != "novelai" and dialogue_texts:
        # 台詞を画像内へ描く正式経路は NovelAI の Text: 表現だけであり、
        # semantic request / worker に汎用の台詞描画経路はない。黙って
        # 落とさず未対応として返す（台詞自体は計画と Run の記録に残る）。
        state.reject(
            "dialogue_rendering_unsupported",
            "台詞を画像内へ描く経路が選択した生成方式にはないため未対応です",
        )

    caps = None
    if capabilities is not None:
        caps = (
            capabilities
            if isinstance(capabilities, ImageStructuredCapabilities)
            else ImageStructuredCapabilities.model_validate(capabilities)
        )

    character_prompts: list[ImageCharacterPrompt] = []
    correspondences: list[dict[str, Any]] = []
    for index, slot in enumerate(slots):
        panel = slot["panel"]
        appearance = slot["appearance"]
        character_id = slot["character_id"]
        character = characters[character_id]
        parts = [
            _text(character.get("appearance")),
            _text(appearance.get("action")),
            _text(appearance.get("expression")),
            _text(appearance.get("clothing")),
            _text(appearance.get("props")),
            _text(appearance.get("placement")),
        ]
        prompt = _join(parts)
        if not prompt:
            prompt = _text(character.get("name")) or character_id
        attached = text_by_character.get((str(panel.get("id") or ""), character_id), [])
        for dialogue_text in attached:
            # build_api_body と同じく、台詞本文は勝手に翻訳・短縮しない。
            prompt = f"{prompt}\nText: {dialogue_text}"
        position = None
        region = None
        if is_v2 and layout_valid:
            position = _explicit_position(
                appearance, panel, target_kind=target_kind, capabilities=caps, state=state
            )
        elif not is_v2 and layout_valid and caps is not None and slots:
            if caps.character_positioning:
                position = _slot_center(index, len(slots))
            elif caps.character_region_fallback:
                region = _slot_region(index, len(slots))
        character_prompts.append(
            ImageCharacterPrompt(
                label=character_id,
                prompt=prompt,
                negative_prompt="",
                position=position,
                region=region,
            )
        )
        correspondences.append(
            {
                "character_prompt_index": index,
                "character_id": character_id,
                "panel_id": str(panel.get("id") or ""),
                "appearance_id": str(appearance.get("id") or ""),
                "position": (
                    {"x": position.x, "y": position.y} if position is not None else None
                ),
                "region": (
                    {"x": region.x, "y": region.y, "width": region.width, "height": region.height}
                    if region is not None
                    else None
                ),
                "material_refs": copy.deepcopy(character.get("material_refs") or []),
                "dialogue_texts": list(attached),
            }
        )
        if is_v2:
            correspondences[-1].update(
                {
                    "frame": copy.deepcopy(panel.get("frame")),
                    "local_position": copy.deepcopy(appearance.get("position")),
                    "position_space": target_kind,
                }
            )

    semantics = ImageGenerationSemantics(
        characters=tuple(character_prompts),
        preserve_character_order=True,
    )
    if caps is not None:
        try:
            validate_image_semantics_for_capabilities(semantics, caps)
        except ValueError as exc:
            state.reject("capability_unsupported", str(exc))

    visual_parts = [_text(page.get("layout"))]
    for panel in panels:
        visual_parts.extend(
            [_text(panel.get("purpose")), _text(panel.get("instant")), _text(panel.get("composition"))]
        )
    visual_prompt = _join(visual_parts)
    if visual_prompt and is_v2 and layout_valid and target_kind == "page":
        frame_descriptions = []
        for panel in panels:
            if "frame" not in panel:
                continue
            frame = _mapping(panel["frame"])
            frame_descriptions.append(
                f"panel {panel.get('reading_order', '')} normalized frame "
                f"x={frame['x']}, y={frame['y']}, "
                f"width={frame['width']}, height={frame['height']}"
            )
        visual_prompt = _join([visual_prompt, *frame_descriptions])
    if not visual_prompt:
        state.reject(
            "empty_page" if target_kind == "page" else "empty_panel",
            "描く内容が空のため、生成用の場面を作れません",
        )
    elif len(visual_prompt) > MAX_PROMPT_CHARS:
        state.reject(
            "visual_prompt_too_long",
            f"場面の説明が {MAX_PROMPT_CHARS} 文字を超えています",
        )

    dialogue_joined = " / ".join(dialogue_texts)
    if dialogue_joined and len(dialogue_joined) > MAX_DIALOGUE_CHARS:
        state.reject(
            "dialogue_too_long",
            f"台詞の合計が {MAX_DIALOGUE_CHARS} 文字を超えています",
        )

    title = _text(plan.get("title")) or _text(plan.get("plan_id")) or target_id
    title = f"{title} / p{scene_ordinal}"[:100]
    description = (
        f"{_text(plan.get('title')) or _text(plan.get('plan_id')) or ''} "
        f"p{scene_ordinal} ({_text(page.get('layout'))})"
    ).strip()[:MAX_DESCRIPTION_CHARS]
    first_placement = ""
    for panel in panels:
        for dialogue in panel_dialogues.get(str(panel.get("id") or ""), []):
            first_placement = _text(dialogue.get("placement"))
            break
        if first_placement:
            break
    try:
        scene = StoryScene(
            ordinal=max(1, min(MAX_SCENES, scene_ordinal)),
            title=title or target_id,
            description=description or title or target_id,
            visual_prompt=visual_prompt or title or target_id,
            negative_prompt="",
            speaker="",
            dialogue=dialogue_joined or NO_DIALOGUE,
            placement=_placement_to_scene(first_placement),
        )
    except ValueError as exc:
        state.reject("scene_invalid", str(exc))
        raise DrawingPlanRenderError(f"場面を作れません: {exc}", code="scene_invalid") from exc

    return RenderedDrawingPlanPage(
        page_id=str(page.get("id") or ""),
        target_id=target_id,
        target_kind=target_kind,
        scene=scene,
        semantics=semantics,
        correspondences=tuple(correspondences),
        needs_confirmation=tuple(state.needs_confirmation),
        unsupported=tuple(state.unsupported),
        silent=not dialogue_texts,
        dialogue_texts=tuple(dialogue_texts),
    )


def render_drawing_plan_page(
    plan: Mapping[str, Any],
    page_id: str,
    *,
    adapter: str = "novelai",
    capabilities: ImageStructuredCapabilities | Mapping[str, Any] | None = None,
    material_resolver: Callable[[str, Any], bool | None] | None = None,
) -> RenderedDrawingPlanPage:
    """page_direct：1ページを1画像として描画する。"""

    if adapter not in _ADAPTERS:
        raise DrawingPlanRenderError(f"未知のアダプタです: {adapter}", code="unknown_adapter")
    page = _find_page(plan, page_id)
    panels = _sorted_panels(page)
    ordinal = page.get("ordinal")
    scene_ordinal = ordinal if isinstance(ordinal, int) and ordinal >= 1 else 1
    return _render_target(
        plan,
        page,
        panels,
        target_id=str(page.get("id") or page_id),
        target_kind="page",
        scene_ordinal=scene_ordinal,
        adapter=adapter,
        capabilities=capabilities,
        material_resolver=material_resolver,
    )


def render_drawing_plan_panel(
    plan: Mapping[str, Any],
    page_id: str,
    panel_id: str,
    *,
    adapter: str = "novelai",
    capabilities: ImageStructuredCapabilities | Mapping[str, Any] | None = None,
    material_resolver: Callable[[str, Any], bool | None] | None = None,
) -> RenderedDrawingPlanPage:
    """individual_panels：1コマを1画像として描画する。"""

    if adapter not in _ADAPTERS:
        raise DrawingPlanRenderError(f"未知のアダプタです: {adapter}", code="unknown_adapter")
    page = _find_page(plan, page_id)
    panel = _find_panel(page, panel_id)
    reading_order = panel.get("reading_order")
    scene_ordinal = reading_order if isinstance(reading_order, int) and reading_order >= 1 else 1
    return _render_target(
        plan,
        page,
        [panel],
        target_id=str(panel.get("id") or panel_id),
        target_kind="panel",
        scene_ordinal=scene_ordinal,
        adapter=adapter,
        capabilities=capabilities,
        material_resolver=material_resolver,
    )


__all__ = [
    "NO_DIALOGUE",
    "DrawingPlanRenderError",
    "RenderedDrawingPlanPage",
    "render_drawing_plan_page",
    "render_drawing_plan_panel",
]
