"""局所編集の不変参照と明示マスクを、提案・生成の境界で検証する。"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_LOCAL = re.compile(r"(?:目|眼|口|顔|表情|髪|背景|この部分|選択範囲|指定範囲|領域)(?:.{0,12})(?:だけ|のみ)|(?:この部分|選択範囲|指定範囲)(?:.{0,12})(?:修正|変更)|\bonly\b.{0,35}\b(?:eyes?|mouth|face|expression|hair|background|selected|masked|area|region)\b|\b(?:selected|masked)\s+(?:area|region)\b|\bkeep\b.{0,45}\b(?:unchanged|the same)\b", re.I)

def requests_masked_edit(instruction: str = "") -> bool:
    return bool(_LOCAL.search(instruction) or re.search(r"(?:目|眼|口|顔|髪|背景|手|足|服).{0,40}(?:他(?:を|は)|残り).{0,20}(?:保持|そのまま|変えない)", instruction))

def masked_edit_issue(settings: Mapping[str, Any], references: Sequence[Any], instruction: str = "", *, submitted_semantics: Mapping[str, Any] | None = None) -> str | None:
    context = settings.get("preview_conversation_context")
    if not isinstance(context, Mapping) or context.get("kind") != "image":
        return None
    if context.get("edit_scope") != "masked" and not requests_masked_edit(instruction):
        return None
    semantics = settings.get("image_semantics") or {}
    inpaint = semantics.get("inpaint") if isinstance(semantics, Mapping) else None
    target = context.get("target_reference") or {}
    if not isinstance(target, Mapping):
        return "局所編集の選択参照が不正です。現在の画像を選択し直してください。"
    if not isinstance(inpaint, Mapping) or inpaint.get("assetId") != target.get("reference_id") or inpaint.get("addOriginalImage") is not True:
        return "局所編集には現在の画像のマスクが必要です。Inpaint対応モデルで編集範囲を指定してください。"
    def pinned(identity: str, role: str | None = None) -> bool:
        for ref in references:
            ref = ref if isinstance(ref, Mapping) else ref.model_dump()
            if ref.get("source_type") == "asset" and ref.get("reference_id") == identity and re.fullmatch(r"[a-fA-F0-9]{64}", str(ref.get("checksum", ""))) and (role is None or ref.get("role") == role):
                return True
        return False
    source, mask = inpaint.get("assetId"), inpaint.get("maskAssetId")
    if source == mask or not pinned(source) or not pinned(mask, "mask"):
        return "画像とマスクの不変参照が不足しています。現在の画像でマスクを保存し直してください。"
    if submitted_semantics is not None and submitted_semantics.get("inpaint") != inpaint:
        return "生成のマスク指定が保存revisionと異なります。現在の設定を保存し直してください。"
    return None
