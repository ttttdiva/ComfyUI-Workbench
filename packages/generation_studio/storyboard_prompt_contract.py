"""Storyboard計画プロンプトの共有契約（Stage A/B/C・修復で共通）。

- few-shot skip は llm.py がこの句の有無で判定する。Stage C(計画)・修復のプロンプトに含める。
- Stage A(シナリオ)/B(場面選定)は STORYBOARD_STAGE_REQUEST_MARKER で始め、計画用の句は含めない。
  llm.py はマーカーで few-shot を外し、計画JSON(scenes必須)の契約ではなく stage JSON の契約を付ける。
- PromptRequest.request は16,000文字上限だが、ここではUTF-8 byteで判定する。
- 指示行（1行目）に改行を入れない。復旧処理は最初の改行で指示とJSONを分ける。
"""

from __future__ import annotations

import re

DRAWING_PLAN_REQUEST_PHRASE = "Create a drawing plan as a JSON object"
STORYBOARD_PLAN_REQUEST_PHRASE = "Create a whole Storyboard plan as a JSON object"
STORYBOARD_STAGE_REQUEST_MARKER = "Storyboard stage JSON request"
STORYBOARD_PROMPT_MAX_BYTES = 16_000
JAPANESE_OUTPUT_INSTRUCTION = (
    "指示文が日本語なので、story_text・title・description・dialogue などの本文は必ず自然な日本語で書く"
    "（英語で書かない）。指示文の場所・登場人物に従う。"
)
_JAPANESE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]")


def storyboard_prompt_too_large(text: str) -> bool:
    """UTF-8 byte数が上限を超えるか。"""

    return len(str(text).encode("utf-8")) > STORYBOARD_PROMPT_MAX_BYTES


def direction_is_japanese(direction: str | None) -> bool:
    return bool(_JAPANESE_RE.search(str(direction or "")))


def output_language_instruction(direction: str | None) -> str:
    return JAPANESE_OUTPUT_INSTRUCTION if direction_is_japanese(direction) else ""


__all__ = [
    "DRAWING_PLAN_REQUEST_PHRASE",
    "JAPANESE_OUTPUT_INSTRUCTION",
    "STORYBOARD_PLAN_REQUEST_PHRASE",
    "STORYBOARD_PROMPT_MAX_BYTES",
    "STORYBOARD_STAGE_REQUEST_MARKER",
    "direction_is_japanese",
    "output_language_instruction",
    "storyboard_prompt_too_large",
]
