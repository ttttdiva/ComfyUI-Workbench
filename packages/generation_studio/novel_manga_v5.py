"""Novel text to manga script and NovelAI V5 page prompts.

This path sits beside the existing one-page manifest compiler
(``manga.py``) and the panel compositor. It does not replace them.

Stages, matching the public novel-to-manga note:

1. Novel text stays novel text. No panel coordinates.
2. A Japanese manga script: 2–4 panels per story page, or one panel when
   the page is an illustration. Layout names stay Japanese.
3. NovelAI V5 prompt markdown: English tags, an English geometry sentence,
   one Character card per person per panel, and a placement-pin table.
   Japanese dialogue lives only inside the card quotation marks.
4. ``scripts/nai_generate.py`` sends that markdown to the official image
   API. It does not drive the NovelAI website.

Subjects are fictional adults only. Minor subjects and real people are
rejected before a script or prompt is written.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

CANVAS_WIDTH = 832
CANVAS_HEIGHT = 1216
MODEL_ID = "nai-diffusion-5-full"
STEPS = 23
GUIDANCE = 5
SAMPLER = "k_euler_ancestral"
SAMPLER_LABEL = "Euler Ancestral"
UC_PRESET = 4
QUALITY_TOGGLE = False
PARAMS_VERSION = 4
NOISE_SCHEDULE = "karras"
API_URL = "https://image.novelai.net/ai/generate-image"
TOKEN_ENV = "NOVELAI_PERSISTENT_API_TOKEN"
MAX_CANDIDATES = 3
MIN_PIN_GAP = 15
MAX_PAGES = 120
ADULT_SKILL = "packages/generation_studio/prompts/skills/adult-novel-manga-v5/SKILL.md"
AUDIENCE = "fictional-adults-only"

DEFAULT_NEGATIVE = (
    "lowres, bad anatomy, extra fingers, extra limbs, watermark, signature, "
    "underage, child, loli, shota, real person, photorealistic"
)

TOKEN_HELP = (
    "NovelAI Persistent API token がありません。実トークンはコミットしないでください。\n"
    "templates/nai-api.env.example を nai-api.env かリポジトリ直下の .env にコピーし、\n"
    f"{TOKEN_ENV} に pst- で始まるトークンを入れてください。\n"
    "--dry-run はトークン不要です。"
)

_MINOR_RE = re.compile(
    r"未成年|児童|幼児|幼女|幼男|ロリ|ロリータ|ショタ|小学生|中学生|高校生|"
    r"\bloli\b|\bshota\b|\bunderage\b|\bchild\b|\bminor\b",
    re.IGNORECASE,
)
_AGE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*(?:歳|才|years?\s*old)", re.IGNORECASE)
_KANJI_AGE_RE = re.compile(r"([〇零一二三四五六七八九十]{1,3})(?:歳|才)")
_KANJI_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_REAL_PERSON_RE = re.compile(r"実写|実在の人物を|実在人物を|本人の写真")
_DIALOGUE_RE = re.compile(r"(?P<speaker>[^\s「」]{1,16})?「(?P<line>[^」]{1,400})」")
_COORD_IN_TAGS_RE = re.compile(r"(?:x\s*=|y\s*=|\b\d{2,4}\s*px\b)", re.IGNORECASE)


class NovelMangaV5Error(ValueError):
    """The novel cannot be turned into a fictional-adult manga prompt."""


@dataclass(frozen=True)
class Layout:
    name: str
    reading_order: str
    slots: tuple[str, ...]
    regions: tuple[str, ...]
    pins: tuple[tuple[int, int], ...]
    geometry: str

    def __post_init__(self) -> None:
        if not (len(self.slots) == len(self.regions) == len(self.pins)):
            raise NovelMangaV5Error(f"layout {self.name} is inconsistent")
        if self.name != "挿絵" and not 2 <= len(self.slots) <= 4:
            raise NovelMangaV5Error(f"layout {self.name} must have 2-4 panels")


def _layout(
    name: str,
    reading_order: str,
    slots: tuple[str, ...],
    regions: tuple[str, ...],
    pins: tuple[tuple[int, int], ...],
    geometry: str,
) -> Layout:
    return Layout(name, reading_order, slots, regions, pins, geometry)


# Pin centers are percents of the 832×1216 canvas, origin top-left.
# 上横長＋右下大＋左下インセット and 2×2（下段大小） are not pinned in the
# source note; those two centers are derived from the described reading order
# and kept inside each panel. Every other layout uses the published centers.
LAYOUTS: dict[str, Layout] = {
    item.name: item
    for item in (
        _layout(
            "縦2（上大）",
            "上から下",
            ("上の大", "下の小"),
            ("top large panel", "bottom small panel"),
            ((50, 32), (50, 82)),
            "2koma, two rows, the top row occupies about two thirds of the page height, "
            "the bottom row is one smaller panel",
        ),
        _layout(
            "縦2（下大）",
            "上から下",
            ("上の小", "下の大"),
            ("top small panel", "bottom large panel"),
            ((50, 18), (50, 68)),
            "2koma, two rows, the top row is one smaller panel, "
            "the bottom row occupies about two thirds of the page height",
        ),
        _layout(
            "上横長＋右下大＋左下インセット",
            "上→右下→左下",
            ("上の横長", "右下の大", "左下のインセット"),
            ("top wide panel", "lower-right large panel", "lower-left inset panel"),
            ((50, 22), (72, 74), (24, 80)),
            "3koma, a wide horizontal panel across the top, then a large panel at the "
            "lower right and a small inset panel at the lower left",
        ),
        _layout(
            "上大＋下2",
            "上→右下→左下",
            ("上の大", "右下", "左下"),
            ("top large panel", "lower-right panel", "lower-left panel"),
            ((50, 28), (75, 78), (25, 78)),
            "3koma, one large panel across the top occupying about half the page, "
            "then two smaller panels side by side on the bottom row, right panel then left panel",
        ),
        _layout(
            "縦3（中大）",
            "上から下",
            ("上", "中の大", "下"),
            ("top short panel", "middle large panel", "bottom short panel"),
            ((50, 12), (50, 48), (50, 88)),
            "3koma, three rows, the middle row is the largest panel, "
            "the top and bottom rows are shorter panels, not equal heights",
        ),
        _layout(
            "2×2（下段大小）",
            "右上→左上→右下→左下",
            ("右上", "左上", "右下の大", "左下の小"),
            (
                "upper-right panel",
                "upper-left panel",
                "lower-right larger panel",
                "lower-left smaller panel",
            ),
            ((75, 22), (25, 22), (70, 72), (28, 78)),
            "4koma, two columns and two rows, the bottom row has unequal panels "
            "with the lower-right panel larger than the lower-left panel",
        ),
        _layout(
            "左2＋右縦長＋下横長",
            "左上→左中→右縦長→下",
            ("左上", "左中", "右の縦長", "下の横長"),
            (
                "upper-left panel",
                "middle-left panel",
                "tall right panel",
                "bottom wide panel",
            ),
            ((22, 22), (22, 48), (72, 35), (50, 85)),
            "4koma, two stacked panels on the left, one tall vertical panel on the right "
            "spanning those two, and one wide horizontal panel across the bottom",
        ),
        _layout(
            "2×2",
            "右上→左上→右下→左下",
            ("右上", "左上", "右下", "左下"),
            (
                "upper-right panel",
                "upper-left panel",
                "lower-right panel",
                "lower-left panel",
            ),
            ((75, 25), (25, 25), (75, 75), (25, 75)),
            "4koma, two columns and two rows of similar panels, read right-to-left then downward",
        ),
        _layout(
            "縦4",
            "上から下",
            ("上", "上中", "下中", "下"),
            (
                "top row panel",
                "upper-middle row panel",
                "lower-middle row panel",
                "bottom row panel",
            ),
            ((50, 12), (50, 37), (50, 62), (50, 88)),
            "4koma, four stacked rows of unequal rhythm from top to bottom, "
            "a vertical fall or chase, not four equal strips",
        ),
        _layout(
            "挿絵",
            "単一",
            ("一枚絵",),
            ("single illustration",),
            ((50, 50),),
            "single illustration, one moment, no comic panel borders, one scene only",
        ),
    )
}

_BUCKETS: dict[int, tuple[str, ...]] = {
    1: ("挿絵",),
    2: ("縦2（上大）", "縦2（下大）"),
    3: ("上大＋下2", "縦3（中大）", "上横長＋右下大＋左下インセット"),
    4: ("2×2", "2×2（下段大小）", "左2＋右縦長＋下横長", "縦4"),
}

_CLOTHING = (
    ("ブラウス", "blouse"),
    ("シャツ", "collared shirt"),
    ("コート", "coat"),
    ("ドレス", "dress"),
    ("スーツ", "suit"),
    ("スカート", "skirt"),
    ("着物", "kimono"),
    ("下着", "underwear"),
    ("裸", "nude"),
    ("浴衣", "yukata"),
)


@dataclass(frozen=True)
class Unit:
    start_line: int
    end_line: int
    narration: str
    speaker: str | None
    dialogue: str | None


@dataclass(frozen=True)
class PanelPlan:
    slot: str
    region: str
    pin: tuple[int, int]
    unit: Unit
    names: tuple[str, ...]


@dataclass(frozen=True)
class CharacterCard:
    pin: int
    name: str
    panel: int
    clothing_jp: str
    tags: str
    dialogue: str | None
    center: tuple[float, float]
    percent: tuple[int, int]


@dataclass(frozen=True)
class PagePlan:
    number: int
    layout: str
    source: str
    intent: str
    reading_order: str
    geometry: str
    panels: tuple[PanelPlan, ...]
    cards: tuple[CharacterCard, ...]


def assert_fictional_adults(text: str) -> None:
    """Reject minor subjects and real-person requests. Fictional adults stay."""

    if _MINOR_RE.search(text):
        raise NovelMangaV5Error(
            "この本文は架空の成人だけを対象にできます。未成年を描く経路はありません。"
        )
    for match in _AGE_RE.finditer(text):
        if int(match.group(1)) < 18:
            raise NovelMangaV5Error(
                "この本文は架空の成人だけを対象にできます。18歳未満の年齢は扱えません。"
            )
    for match in _KANJI_AGE_RE.finditer(text):
        age = _kanji_to_int(match.group(1))
        if age is not None and age < 18:
            raise NovelMangaV5Error(
                "この本文は架空の成人だけを対象にできます。18歳未満の年齢は扱えません。"
            )
    if _REAL_PERSON_RE.search(text):
        raise NovelMangaV5Error(
            "実在人物と実写は扱えません。対象は架空の成人だけです。"
        )


def _kanji_to_int(token: str) -> int | None:
    if token == "十":
        return 10
    if "十" in token:
        left, right = token.split("十", 1)
        if left and left not in _KANJI_DIGITS:
            return None
        if right and right not in _KANJI_DIGITS:
            return None
        tens = _KANJI_DIGITS[left] if left else 1
        ones = _KANJI_DIGITS[right] if right else 0
        return tens * 10 + ones
    if token in _KANJI_DIGITS:
        return _KANJI_DIGITS[token]
    return None


def _clothing_pair(name: str, text: str, previous: tuple[str, str] | None) -> tuple[str, str]:
    """Pick clothing from the clause that names this person, not the whole line."""

    fragments = [part for part in re.split(r"[。、]", text) if name and name in part]
    for fragment in fragments:
        for jp, en in _CLOTHING:
            if jp in fragment:
                return jp, en
    if previous is not None:
        return previous
    return "前の場面から継続", "casual clothes"


def _gender_tag(name: str) -> str:
    if any(token in name for token in ("女", "彼女")):
        return "1girl"
    if any(token in name for token in ("男", "彼")):
        return "1boy"
    return "1person"


def _face_visible(text: str) -> bool:
    return not any(token in text for token in ("後ろ姿", "顔を見せず", "顔を背け"))


def _clamp(value: int, low: int = 8, high: int = 92) -> int:
    return max(low, min(high, value))


def _spread(primary: tuple[int, int], count: int) -> list[tuple[int, int]]:
    x, y = primary
    if count <= 1:
        return [(x, y)]
    if count == 2:
        points = [(_clamp(x + 12), y), (_clamp(x - 12), y)]
    else:
        points = [
            (_clamp(x + 16), y),
            (_clamp(x - 16), y),
            (x, _clamp(y + 16)),
        ][:count]
    return _separate(points)


def _separate(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    mutable = [list(point) for point in points]
    for index, point in enumerate(mutable):
        for earlier in mutable[:index]:
            if max(abs(point[0] - earlier[0]), abs(point[1] - earlier[1])) >= MIN_PIN_GAP:
                continue
            point[0] = _clamp(earlier[0] + MIN_PIN_GAP)
            if abs(point[0] - earlier[0]) < MIN_PIN_GAP:
                point[0] = _clamp(earlier[0] - MIN_PIN_GAP)
            if max(abs(point[0] - earlier[0]), abs(point[1] - earlier[1])) < MIN_PIN_GAP:
                point[1] = _clamp(earlier[1] + MIN_PIN_GAP)
    return [tuple(point) for point in mutable]


def chebyshev(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(abs(left[0] - right[0]), abs(left[1] - right[1]))


def _collect_names(units: list[Unit]) -> list[str]:
    names: list[str] = []
    for unit in units:
        if unit.speaker and unit.speaker not in names:
            names.append(unit.speaker)
    return names


def _names_in(text: str, cast: list[str]) -> list[str]:
    return [name for name in cast if name and name in text]


def _parse_units(text: str) -> list[Unit]:
    units: list[Unit] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        dialogues = list(_DIALOGUE_RE.finditer(line))
        narration = _DIALOGUE_RE.sub("", line).strip(" 　、。")
        if narration:
            units.append(Unit(number, number, narration, None, None))
        for match in dialogues:
            speaker = match.group("speaker")
            units.append(Unit(number, number, "", speaker, match.group("line")))
        if not narration and not dialogues:
            units.append(Unit(number, number, line, None, None))
    if not units:
        raise NovelMangaV5Error("小説本文が空です。")
    return units


def paginate(units: list[Unit]) -> list[list[Unit]]:
    """Pack beats into pages of 2–4 panels. A single beat is an illustration."""

    if len(units) <= 1:
        return [units]
    pages: list[list[Unit]] = []
    index = 0
    target_cycle = (3, 2, 4)
    cycle_index = 0
    while index < len(units):
        remaining = len(units) - index
        if remaining <= 4:
            if remaining == 1 and pages and len(pages[-1]) > 2:
                pages.append([pages[-1].pop(), units[index]])
            elif remaining == 1 and pages:
                pages[-1].extend(units[index:])
            else:
                pages.append(units[index:])
            break
        size = target_cycle[cycle_index % len(target_cycle)]
        if remaining - size == 1:
            size = 2 if remaining >= 3 else remaining
        if remaining - size == 1:
            size = remaining - 2
        size = max(2, min(4, size))
        pages.append(units[index : index + size])
        index += size
        cycle_index += 1
    for page in pages:
        if len(page) == 1 and pages != [page]:
            raise NovelMangaV5Error("1コマの物語ページは挿絵だけです。")
        if len(page) > 4:
            raise NovelMangaV5Error("5コマ以上はページを分けてください。")
    if len(pages) > MAX_PAGES:
        raise NovelMangaV5Error(f"ページ数が{MAX_PAGES}を超えます。本文を分割してください。")
    return pages


def _choose_layout(panel_count: int, previous: str | None) -> str:
    bucket = _BUCKETS[panel_count]
    for name in bucket:
        if name != previous:
            return name
    return bucket[0]


def _sides(cast: list[str]) -> dict[str, str]:
    sides: dict[str, str] = {}
    if cast:
        sides[cast[0]] = "右"
    if len(cast) > 1:
        sides[cast[1]] = "左"
    for name in cast[2:]:
        sides[name] = "中央"
    return sides


def _order_names(names: list[str], sides: dict[str, str]) -> list[str]:
    rank = {"右": 0, "中央": 1, "左": 2}
    return sorted(names, key=lambda name: (rank.get(sides.get(name, "中央"), 1), name))


def build_pages(text: str, *, title: str = "無題") -> list[PagePlan]:
    """Turn novel text into page plans. Coordinates exist only after this step."""

    del title  # The script title is rendered by the caller. Plans stay stable.
    assert_fictional_adults(text)
    units = _parse_units(text)
    cast = _collect_names(units)
    sides = _sides(cast)
    grouped = paginate(units)
    pages: list[PagePlan] = []
    previous_layout: str | None = None
    clothing: dict[str, tuple[str, str]] = {}
    for number, group in enumerate(grouped, start=1):
        layout_name = _choose_layout(len(group), previous_layout)
        previous_layout = layout_name
        layout = LAYOUTS[layout_name]
        panels: list[PanelPlan] = []
        cards: list[CharacterCard] = []
        pin_number = 1
        for panel_index, unit in enumerate(group):
            context = " ".join(
                part for part in (unit.narration, unit.dialogue or "", unit.speaker or "") if part
            )
            mentioned = _names_in(context, cast)
            if unit.speaker and unit.speaker not in mentioned:
                mentioned.insert(0, unit.speaker)
            if not mentioned and unit.speaker:
                mentioned = [unit.speaker]
            ordered = _order_names(mentioned, sides)
            points = _spread(layout.pins[panel_index], len(ordered)) if ordered else []
            _assert_panel_gap(points)
            panels.append(
                PanelPlan(
                    slot=layout.slots[panel_index],
                    region=layout.regions[panel_index],
                    pin=layout.pins[panel_index],
                    unit=unit,
                    names=tuple(ordered),
                )
            )
            for name, point in zip(ordered, points, strict=True):
                source_text = context
                clothing_jp_name, clothing_en_name = _clothing_pair(name, source_text, clothing.get(name))
                clothing[name] = (clothing_jp_name, clothing_en_name)
                visible = _face_visible(source_text)
                framing = "face focus" if unit.dialogue and len(unit.dialogue) <= 18 else "upper body"
                tags = ", ".join(
                    part
                    for part in (
                        _gender_tag(name),
                        "adult",
                        "fictional character",
                        clothing_en_name,
                        framing,
                        "face visible" if visible else "facing away",
                        layout.regions[panel_index],
                    )
                    if part
                )
                if _COORD_IN_TAGS_RE.search(tags):
                    raise NovelMangaV5Error("タグに座標を入れません。")
                cards.append(
                    CharacterCard(
                        pin=pin_number,
                        name=name,
                        panel=panel_index + 1,
                        clothing_jp=clothing_jp_name,
                        tags=tags,
                        dialogue=unit.dialogue if unit.speaker == name else None,
                        center=(round(point[0] / 100, 2), round(point[1] / 100, 2)),
                        percent=point,
                    )
                )
                pin_number += 1
        start = min(unit.start_line for unit in group)
        end = max(unit.end_line for unit in group)
        narration_bits = [unit.narration for unit in group if unit.narration]
        intent = " / ".join(narration_bits)[:80] if narration_bits else "発話の切り返し"
        pages.append(
            PagePlan(
                number=number,
                layout=layout.name,
                source=f"L{start}–L{end}",
                intent=intent,
                reading_order=layout.reading_order,
                geometry=layout.geometry,
                panels=tuple(panels),
                cards=tuple(cards),
            )
        )
    _assert_cards(pages)
    return pages


def _assert_panel_gap(points: list[tuple[int, int]]) -> None:
    for index, point in enumerate(points):
        for earlier in points[:index]:
            if chebyshev(point, earlier) < MIN_PIN_GAP:
                raise NovelMangaV5Error("同じコマの配置ピンは15以上離してください。")


def _assert_cards(pages: list[PagePlan]) -> None:
    for page in pages:
        by_panel: dict[int, list[CharacterCard]] = {}
        for card in page.cards:
            by_panel.setdefault(card.panel, []).append(card)
        for grouped in by_panel.values():
            _assert_panel_gap([card.percent for card in grouped])
        for panel_number, panel in enumerate(page.panels, start=1):
            expected = set(panel.names)
            actual = {card.name for card in page.cards if card.panel == panel_number}
            if actual != expected:
                raise NovelMangaV5Error("使わないCharacterカードは削除します。")


def _panel_sentence(panel: PanelPlan, sides: dict[str, str] | None = None) -> str:
    del sides
    if not panel.names:
        action = panel.unit.narration or "人物のいない場面"
        return f"人物なし。動作: {action}"
    bits = []
    if len(panel.names) == 1:
        bits.append(f"{panel.names[0]}は画面中央")
    else:
        # Right-then-left matches card order from _order_names.
        placed = []
        for name in panel.names:
            side = "右" if panel.names[0] == name else "左" if name == panel.names[-1] else "中央"
            placed.append(f"{name}は画面{side}")
        bits.append("、".join(placed))
    action = panel.unit.narration or ("発話している" if panel.unit.dialogue else "静止している")
    bits.append(f"動作: {action}")
    return "。".join(bits)


def render_script(pages: list[PagePlan], *, title: str = "無題") -> str:
    lines = [
        f"# 漫画脚本 {title}",
        "",
        "成人向け技能: fictional-adults-only。対象は架空の成人だけ。未成年と実在人物は扱わない。",
        f"技能: {ADULT_SKILL}",
        "",
        "この脚本に座標はない。地の文はセリフにしない。",
        "",
    ]
    cast: list[str] = []
    for page in pages:
        for panel in page.panels:
            if panel.unit.speaker and panel.unit.speaker not in cast:
                cast.append(panel.unit.speaker)
    for page in pages:
        lines.append(f"## ページ {page.number}")
        lines.append("")
        lines.append(f"**原作:** {page.source}")
        lines.append(f"**ページ意図:** {page.intent}")
        lines.append(f"**ページ:** {page.layout} ／ 読み順 {page.reading_order}")
        lines.append("**配置:**")
        for index, panel in enumerate(page.panels, start=1):
            lines.append(f"- 第{index}コマ（{panel.slot}）: {_panel_sentence(panel)}")
        lines.append("**出現:**")
        for index, panel in enumerate(page.panels, start=1):
            if panel.names:
                shown = "、".join(
                    f"{name}（{'顔' if panel.unit.dialogue and len(panel.unit.dialogue) <= 18 else '腰上'}）"
                    for name in panel.names
                )
            else:
                shown = "なし"
            lines.append(f"- 第{index}コマ（{panel.slot}）: {shown}")
        lines.append("**服装:**")
        seen: set[str] = set()
        for panel in page.panels:
            for name in panel.names:
                if name in seen:
                    continue
                seen.add(name)
                clothing = next(card.clothing_jp for card in page.cards if card.name == name)
                lines.append(f"- {name}: {clothing}")
        if not seen:
            lines.append("- なし")
        lines.append("**話者の顔:**")
        for index, panel in enumerate(page.panels, start=1):
            visible = "見える" if _face_visible(panel.unit.narration + (panel.unit.dialogue or "")) else "見えない"
            speaker = panel.unit.speaker or "なし"
            lines.append(f"- 第{index}コマ: 話者 {speaker} / 顔は{visible}")
        lines.append("**発話:**")
        wrote_speech = False
        for panel in page.panels:
            if not panel.unit.dialogue or not panel.unit.speaker:
                continue
            listener = next((name for name in panel.names if name != panel.unit.speaker), None)
            if listener is None:
                listener = next((name for name in cast if name != panel.unit.speaker), "相手")
            lines.append(
                f"- {panel.unit.speaker} → {listener} ／ その場の意図を伝える"
            )
            lines.append(f"{panel.unit.speaker}「{panel.unit.dialogue}」")
            wrote_speech = True
        if not wrote_speech:
            lines.append("- なし（地の文はセリフにしない）")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_prompt(pages: list[PagePlan], *, title: str = "無題") -> str:
    lines = [
        f"# NovelAI V5 manga prompt {title}",
        "",
        f"- canvas: {CANVAS_WIDTH}x{CANVAS_HEIGHT}",
        "- origin: top-left",
        f"- model: {MODEL_ID}",
        f"- steps: {STEPS}",
        f"- guidance: {GUIDANCE}",
        f"- sampler: {SAMPLER_LABEL}",
        "- quality_toggle: false",
        f"- uc_preset: {UC_PRESET}",
        f"- audience: {AUDIENCE}",
        f"- adult_skill: {ADULT_SKILL}",
        f"- negative: {DEFAULT_NEGATIVE}",
        "",
    ]
    for page in pages:
        lines.extend(
            [
                f"## Page {page.number}",
                "",
                f"- layout: {page.layout}",
                f"- source: {page.source}",
                f"- intent: {page.intent}",
                f"- reading_order: {page.reading_order}",
                f"- geometry: {page.geometry}",
                "",
                "### Base",
                "",
                "manga page, comic panel layout, speech bubble, japanese text, fictional adult characters only",
                page.geometry,
                "",
                "## 配置",
                "",
                "| pin | character | panel | x | y |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        if page.cards:
            for card in page.cards:
                lines.append(
                    f"| {card.pin} | {card.name} | {card.panel} | {card.percent[0]} | {card.percent[1]} |"
                )
        else:
            lines.append("|  |  |  |  |  |")
        lines.append("")
        for card in page.cards:
            lines.extend(
                [
                    f"### Character {card.pin}",
                    "",
                    f"- name: {card.name}",
                    f"- panel: {card.panel}",
                    f"- tags: {card.tags}",
                ]
            )
            if card.dialogue:
                lines.append(f"「{card.dialogue}」")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def novel_to_markdown(text: str, *, title: str = "無題") -> dict[str, Any]:
    pages = build_pages(text, title=title)
    return {
        "title": title,
        "audience": AUDIENCE,
        "adult_skill": ADULT_SKILL,
        "page_count": len(pages),
        "layouts": [page.layout for page in pages],
        "script_markdown": render_script(pages, title=title),
        "prompt_markdown": render_prompt(pages, title=title),
    }


@dataclass(frozen=True)
class ParsedCard:
    pin: int
    name: str
    panel: int
    tags: str
    dialogue: str | None


@dataclass(frozen=True)
class ParsedPage:
    number: int
    layout: str
    geometry: str
    base: str
    negative: str
    position_source: str
    cards: tuple[ParsedCard, ...]
    centers: dict[int, tuple[float, float]]


_PAGE_RE = re.compile(r"(?m)^## Page (\d+)\s*$")
_QUOTE_RE = re.compile(r"^「([^」]*)」\s*$")


def _field(block: str, name: str) -> str:
    match = re.search(rf"(?m)^- {re.escape(name)}:\s*(.+?)\s*$", block)
    if not match:
        raise NovelMangaV5Error(f"プロンプトに {name} がありません。")
    return match.group(1).strip()


def _header_field(text: str, name: str, default: str = "") -> str:
    match = re.search(rf"(?m)^- {re.escape(name)}:\s*(.+?)\s*$", text.split("## Page", 1)[0])
    return match.group(1).strip() if match else default


def parse_prompt_markdown(markdown: str) -> list[ParsedPage]:
    if "## Page " not in markdown:
        raise NovelMangaV5Error("V5プロンプトにページがありません。")
    negative = _header_field(markdown, "negative", DEFAULT_NEGATIVE)
    matches = list(_PAGE_RE.finditer(markdown))
    pages: list[ParsedPage] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = markdown[match.end() : end]
        layout = _field(body, "layout")
        geometry = _field(body, "geometry")
        if geometry.strip().lower() in {"2koma", "3koma", "4koma"}:
            raise NovelMangaV5Error("コマ数タグだけでは不十分です。枠の形を英文で書いてください。")
        base_match = re.search(r"(?ms)^### Base\s*\n(.*?)(?:\n## |\n### |\Z)", body)
        base = base_match.group(1).strip() if base_match else geometry
        if _COORD_IN_TAGS_RE.search(base):
            raise NovelMangaV5Error("Baseタグに座標を入れません。")
        rows = []
        for line in body.splitlines():
            if not line.startswith("|"):
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) != 5 or not cells[0].isdigit():
                continue
            rows.append(cells)
        cards: list[ParsedCard] = []
        card_splits = list(re.finditer(r"(?m)^### Character (\d+)\s*$", body))
        for card_index, card_match in enumerate(card_splits):
            card_end = card_splits[card_index + 1].start() if card_index + 1 < len(card_splits) else len(body)
            card_body = body[card_match.end() : card_end]
            name = _field(card_body, "name")
            panel = int(_field(card_body, "panel"))
            tags = _field(card_body, "tags")
            if _COORD_IN_TAGS_RE.search(tags):
                raise NovelMangaV5Error("Characterタグに座標を入れません。")
            quotes = [
                _QUOTE_RE.match(line.strip()).group(1)
                for line in card_body.splitlines()
                if _QUOTE_RE.match(line.strip())
            ]
            cards.append(
                ParsedCard(
                    pin=int(card_match.group(1)),
                    name=name,
                    panel=panel,
                    tags=tags,
                    dialogue="\n".join(quotes) if quotes else None,
                )
            )
        centers: dict[int, tuple[float, float]] = {}
        by_panel: dict[int, list[tuple[int, int]]] = {}
        for pin_text, _name, panel_text, x_text, y_text in rows:
            pin = int(pin_text)
            percent = (int(x_text), int(y_text))
            if not 0 <= percent[0] <= 100 or not 0 <= percent[1] <= 100:
                raise NovelMangaV5Error("配置ピンは0〜100の百分率です。")
            centers[pin] = (round(percent[0] / 100, 2), round(percent[1] / 100, 2))
            by_panel.setdefault(int(panel_text), []).append(percent)
        for grouped in by_panel.values():
            _assert_panel_gap(grouped)
        if rows:
            position_source = "table"
        elif re.search(r"\b(left|right|top|bottom|center)\b", base, re.IGNORECASE):
            position_source = "prose"
        else:
            position_source = "default"
        if position_source != "table":
            centers = {}
        pages.append(
            ParsedPage(
                number=int(match.group(1)),
                layout=layout,
                geometry=geometry,
                base=base,
                negative=negative,
                position_source=position_source,
                cards=tuple(cards),
                centers=centers,
            )
        )
    return pages


def build_api_body(page: ParsedPage, *, seed: int) -> dict[str, Any]:
    """Build the official generate-image body. Dialogue is split into Text:."""

    char_captions: list[dict[str, Any]] = []
    negative_captions: list[dict[str, Any]] = []
    use_coords = page.position_source == "table" and bool(page.centers)
    for card in page.cards:
        caption = card.tags
        if card.dialogue:
            caption = f"{card.tags}\nText: {card.dialogue}"
        entry: dict[str, Any] = {"char_caption": caption}
        negative: dict[str, Any] = {"char_caption": ""}
        if use_coords:
            center = page.centers.get(card.pin)
            if center is None:
                raise NovelMangaV5Error(f"pin {card.pin} の配置がありません。")
            entry["centers"] = [{"x": center[0], "y": center[1]}]
            negative["centers"] = [{"x": center[0], "y": center[1]}]
        char_captions.append(entry)
        negative_captions.append(negative)
    parameters: dict[str, Any] = {
        "params_version": PARAMS_VERSION,
        "width": CANVAS_WIDTH,
        "height": CANVAS_HEIGHT,
        "scale": GUIDANCE,
        "sampler": SAMPLER,
        "steps": STEPS,
        "seed": seed,
        "n_samples": 1,
        "ucPreset": UC_PRESET,
        "qualityToggle": QUALITY_TOGGLE,
        "noise_schedule": NOISE_SCHEDULE,
        "negative_prompt": page.negative,
        "prompt": page.base,
        "v4_prompt": {
            "caption": {"base_caption": page.base, "char_captions": char_captions},
            "use_coords": use_coords,
            "use_order": True,
        },
        "v4_negative_prompt": {
            "caption": {"base_caption": page.negative, "char_captions": negative_captions},
            "use_coords": use_coords,
            "use_order": True,
        },
    }
    return {
        "action": "generate",
        "input": page.base,
        "model": MODEL_ID,
        "parameters": parameters,
    }


def load_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ")
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def resolve_token(env_file: Path | None = None, *, environ: dict[str, str] | None = None) -> str | None:
    """Read the persistent token. Never print the return value."""

    source = os.environ if environ is None else environ
    current = source.get(TOKEN_ENV, "").strip()
    if current:
        return current
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    candidates.extend([Path("nai-api.env"), Path(".env")])
    for path in candidates:
        loaded = load_env_file(path)
        token = loaded.get(TOKEN_ENV, "").strip()
        if token:
            return token
    return None


Poster = Callable[[dict[str, Any], str], bytes]


def post_novelai(body: dict[str, Any], token: str, *, timeout: float = 180.0) -> bytes:
    """POST one image to the official API. This does not open the website."""

    payload = json.dumps(body).encode("utf-8")
    req = urlrequest.Request(
        API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/zip, image/png, application/json",
        },
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            data = response.read()
    except urlerror.HTTPError as exc:
        # Do not include the request body or the token in the error.
        raise NovelMangaV5Error(f"NovelAI API が HTTP {exc.code} を返しました。") from None
    except urlerror.URLError as exc:
        raise NovelMangaV5Error("NovelAI API に接続できませんでした。") from exc
    return extract_image_bytes(data, content_type)


def extract_image_bytes(data: bytes, content_type: str = "") -> bytes:
    if data.startswith(b"\x89PNG"):
        return data
    if "zip" in content_type or data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            pngs = [name for name in names if name.lower().endswith(".png")]
            chosen = pngs[0] if pngs else (names[0] if names else None)
            if chosen is None:
                raise NovelMangaV5Error("NovelAI の応答に画像がありません。")
            return archive.read(chosen)
    if data[:1] == b"{":
        payload = json.loads(data.decode("utf-8"))
        images = payload.get("images") or payload.get("image")
        if isinstance(images, str):
            import base64

            return base64.b64decode(images)
        if isinstance(images, list) and images:
            import base64

            return base64.b64decode(images[0])
    raise NovelMangaV5Error("NovelAI の応答から画像を取り出せません。")


def output_directory(prompt_path: Path, out_root: Path | None = None) -> Path:
    root = out_root or Path("work") / "generated"
    return root / prompt_path.stem


def plan_output_paths(directory: Path, page: int, count: int, *, skip_existing: bool) -> list[dict[str, Any]]:
    if count < 1 or count > MAX_CANDIDATES:
        raise NovelMangaV5Error("--count は 1 から 3 です。")
    slots: list[dict[str, Any]] = []
    if count == 1:
        path = directory / f"page-{page:02d}.png"
        slots.append(
            {
                "path": path,
                "kind": "page",
                "take": None,
                "skip": bool(skip_existing and path.is_file()),
            }
        )
        return slots
    for take in range(1, count + 1):
        path = directory / f"page-{page:02d}.candidate-{take}.png"
        slots.append(
            {
                "path": path,
                "kind": "candidate",
                "take": take,
                "skip": bool(skip_existing and path.is_file()),
            }
        )
    return slots


def generate_from_markdown(
    markdown: str,
    prompt_path: Path,
    *,
    dry_run: bool = False,
    skip_existing: bool = False,
    page: int | None = None,
    count: int = 1,
    out_root: Path | None = None,
    token: str | None = None,
    poster: Poster | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    pages = parse_prompt_markdown(markdown)
    if page is not None:
        pages = [item for item in pages if item.number == page]
        if not pages:
            raise NovelMangaV5Error(f"ページ {page} がプロンプトにありません。")
    directory = output_directory(prompt_path, out_root)
    if not dry_run:
        directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    for item in pages:
        slots = plan_output_paths(directory, item.number, count, skip_existing=skip_existing)
        for slot in slots:
            page_seed = seed if seed is not None and count == 1 else rng.randrange(1, 2_000_000_000)
            body = build_api_body(item, seed=page_seed)
            record: dict[str, Any] = {
                "page": item.number,
                "layout": item.layout,
                "position_source": item.position_source,
                "path": slot["path"].as_posix(),
                "kind": slot["kind"],
                "take": slot["take"],
                "skip": slot["skip"],
                "model": MODEL_ID,
                "width": CANVAS_WIDTH,
                "height": CANVAS_HEIGHT,
                "steps": STEPS,
                "guidance": GUIDANCE,
                "sampler": SAMPLER,
                "quality_toggle": QUALITY_TOGGLE,
                "uc_preset": UC_PRESET,
                "seed": page_seed,
                "use_coords": body["parameters"]["v4_prompt"]["use_coords"],
                "centers": [
                    caption.get("centers", [None])[0]
                    for caption in body["parameters"]["v4_prompt"]["caption"]["char_captions"]
                ],
            }
            if slot["skip"] or dry_run:
                record["action"] = "skip" if slot["skip"] else "dry-run"
                results.append(record)
                continue
            if not token:
                raise NovelMangaV5Error(TOKEN_HELP)
            send = poster or post_novelai
            image = send(body, token)
            slot["path"].write_bytes(image)
            record["action"] = "wrote"
            record["bytes"] = len(image)
            results.append(record)
    return {
        "dry_run": dry_run,
        "token_required": not dry_run,
        "token_documented_in": "templates/nai-api.env.example",
        "output_dir": directory.as_posix(),
        "pages": results,
    }


def adopt_candidate(
    *,
    stem: str,
    page: int,
    take: int,
    out_root: Path | None = None,
) -> Path:
    if take < 1 or take > MAX_CANDIDATES:
        raise NovelMangaV5Error("--take は 1 から 3 です。")
    if page < 1:
        raise NovelMangaV5Error("--page は 1 以上です。")
    root = out_root or Path("work") / "generated"
    directory = root / stem
    candidate = directory / f"page-{page:02d}.candidate-{take}.png"
    if not candidate.is_file():
        raise NovelMangaV5Error(f"候補がありません: {candidate.as_posix()}")
    current = directory / f"page-{page:02d}.png"
    current.write_bytes(candidate.read_bytes())
    (directory / f"page-{page:02d}.adopted.txt").write_text(f"take={take}\n", encoding="utf-8")
    return current


def _public_report(report: dict[str, Any]) -> dict[str, Any]:
    """Drop anything that could carry a credential before printing."""

    encoded = json.dumps(report, ensure_ascii=False)
    if TOKEN_ENV in encoded or "pst-" in encoded or "Bearer " in encoded:
        raise NovelMangaV5Error("生成レポートに秘密情報が含まれています。")
    return report


def main_generate(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NovelAI V5 漫画ページを公式APIで生成する。サイトは操作しない。")
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--page", type=int)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--env", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    markdown = args.prompt.read_text(encoding="utf-8")
    token = None if args.dry_run else resolve_token(args.env)
    if not args.dry_run and not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    try:
        report = generate_from_markdown(
            markdown,
            args.prompt,
            dry_run=args.dry_run,
            skip_existing=args.skip_existing,
            page=args.page,
            count=args.count,
            out_root=args.out_root,
            token=token,
            seed=args.seed,
        )
    except NovelMangaV5Error as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(_public_report(report), ensure_ascii=False, indent=2))
    return 0


def main_adopt(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="候補画像を page-NN.png として採用する。")
    parser.add_argument("--stem", required=True)
    parser.add_argument("--page", required=True, type=int)
    parser.add_argument("--take", required=True, type=int)
    parser.add_argument("--out-root", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        path = adopt_candidate(stem=args.stem, page=args.page, take=args.take, out_root=args.out_root)
    except NovelMangaV5Error as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(path.as_posix())
    return 0


def main_convert(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="小説テキストを漫画脚本と NovelAI V5 プロンプトにする。")
    parser.add_argument("novel", type=Path)
    parser.add_argument("--title", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("work") / "drafts")
    args = parser.parse_args(argv)
    text = args.novel.read_text(encoding="utf-8")
    title = args.title or args.novel.stem
    try:
        bundle = novel_to_markdown(text, title=title)
    except NovelMangaV5Error as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    script_path = args.out_dir / f"{args.novel.stem}.script.md"
    prompt_path = args.out_dir / f"{args.novel.stem}.nai-v5.md"
    script_path.write_text(bundle["script_markdown"], encoding="utf-8")
    prompt_path.write_text(bundle["prompt_markdown"], encoding="utf-8")
    print(script_path.as_posix())
    print(prompt_path.as_posix())
    return 0
