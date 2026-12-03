"""Lavender用captionの決定的な入力変換。外部Comfy nodeは実行しない。

入出力仕様の参照: aa0525/comfyui-zako-pe (MIT), nodes.py,
f761a66372ebb1a100947e7e77a0a7e2a08fd5d6。
このモジュールは文字列契約を独立実装し、node、HTTP、LLMを取り込まない。
"""

from __future__ import annotations

import json

LAVENDER_CAPTION_FORMAT = "lavender-caption/1"


def _is_weighted_group(body: str) -> bool:
    """作者の重み構文: 空でない名前、colon、符号付き十進数。"""
    label, separator, amount = body.rpartition(":")
    if not separator or not label or "\n" in label:
        return False
    amount = amount.strip()
    if amount.startswith(("+", "-")):
        amount = amount[1:]
    return bool(
        amount
        and amount[-1].isdecimal()
        and amount.count(".") <= 1
        and all(character.isdecimal() or character == "." for character in amount)
    )


def _literal_parentheses(text: str) -> str:
    """既存escapeを保ち、最内側から無重み括弧だけliteralへ変える。"""
    while True:
        openings: list[list[int | bool]] = []
        literal_positions: set[int] = set()
        index = 0
        while index < len(text):
            # 既存の \( と \) は括弧構造に参加しない。
            if text[index] == "\\" and index + 1 < len(text) and text[index + 1] in "()":
                index += 2
                continue
            if text[index] == "(":
                if openings:
                    openings[-1][1] = True
                openings.append([index, False])
            elif text[index] == ")" and openings:
                start, has_inner = openings.pop()
                if not has_inner and not _is_weighted_group(text[int(start) + 1:index]):
                    literal_positions.update((int(start), index))
            index += 1
        if not literal_positions:
            return text
        text = "".join(("\\" if index in literal_positions else "") + character for index, character in enumerate(text))


def format_lavender_caption(prompt: str) -> str:
    """生promptからCLIPTextEncodeへ渡す文字列を生成する（厳密JSONではない）。"""
    if not isinstance(prompt, str) or "\x00" in prompt or len(prompt) > 16_000:
        raise ValueError("Lavender prompt is invalid")
    document: dict[str, int | str] = {"year": 2025, "preference_level": "best"}
    description = prompt.strip()
    if description:
        document["image_description"] = description
    serialized = json.dumps(document, ensure_ascii=False, indent=2)
    # 元captionはJSON serialization後にescapeを一段戻すprompt文字列。
    # 呼び出し元はこの結果をJSONとして再解釈せず、text inputへそのまま渡す。
    return _literal_parentheses(serialized.replace("\\\\", "\\"))
