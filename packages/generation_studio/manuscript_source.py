"""86の選択済み原稿を全文・版付きで保持する契約 (manuscript_source.v1)。

既存Storyboardの2000文字抜粋 (planner_input) とは別経路で、原文そのものを
Unicodeコードポイント単位の範囲で選択・分割できるようにする。LLMへ送る
選択範囲と原文全体を別に扱うための部品である。
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA = "manuscript_source.v1"


class ManuscriptError(ValueError):
    """原稿契約の検証失敗。呼び出し元へ本文を含めず返す。"""


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _passage_index(document: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if not isinstance(document, Mapping) or not isinstance(document.get("passages"), list):
        raise ManuscriptError("原稿文書の形式が不正です")
    if document.get("schema") != SCHEMA:
        raise ManuscriptError("原稿文書のschemaが不正です")
    passages: dict[str, Mapping[str, Any]] = {}
    for passage in document["passages"]:
        if (
            not isinstance(passage, Mapping)
            or not isinstance(passage.get("episode_id"), str)
            or passage.get("episode_id") == ""
            or "text" not in passage
            or not isinstance(passage.get("text"), str)
            or "text_sha256" not in passage
            or not isinstance(passage.get("text_sha256"), str)
        ):
            raise ManuscriptError("原稿文書の章形式が不正です")
        episode_id = passage["episode_id"]
        if episode_id in passages:
            raise ManuscriptError("episode_idが重複しています")
        if _text_sha256(passage["text"]) != passage["text_sha256"]:
            raise ManuscriptError("本文とtext_sha256が一致しません")
        passages[episode_id] = passage
    return passages


def _union_length(intervals: Sequence[tuple[int, int]]) -> int:
    total = 0
    current_start: int | None = None
    current_end = 0
    for start, end in sorted(intervals):
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    if current_start is not None:
        total += current_end - current_start
    return total


def build_manuscript_source(
    snapshot: Mapping[str, Any], work_id: str, snapshot_sha256: str
) -> dict[str, Any]:
    """previewが取得したsnapshotから manuscript_source.v1 を構築する。

    本文は body そのものを改変せず保持する。summary/plot への置換や
    strip はしない。body が無い・空の場合は空本文と body_available=false
    として明示する。本文の同一性は UTF-8 の SHA-256 で検査する。
    """
    if not isinstance(snapshot, Mapping):
        raise ManuscriptError("原稿 snapshot の形式が不正です")
    episodes = snapshot.get("episodes")
    if episodes is None:
        episodes = []
    if not isinstance(episodes, list):
        raise ManuscriptError("原稿 snapshot の章一覧が不正です")
    passages = []
    seen_ids: set[str] = set()
    for episode in episodes:
        if not isinstance(episode, Mapping):
            raise ManuscriptError("原稿 snapshot の章形式が不正です")
        episode_id = episode.get("id")
        if not isinstance(episode_id, str) or episode_id == "":
            raise ManuscriptError("章のidが不正です")
        if episode_id in seen_ids:
            raise ManuscriptError("章のidが重複しています")
        seen_ids.add(episode_id)
        body = episode.get("body")
        available = isinstance(body, str) and body != ""
        text = body if available else ""
        passages.append(
            {
                "episode_id": episode_id,
                "title": episode.get("title") or "",
                "current_rev_no": episode.get("current_rev_no"),
                "body_etag": episode.get("body_etag"),
                "text": text,
                "text_sha256": _text_sha256(text),
                "body_available": available,
            }
        )
    return {
        "schema": SCHEMA,
        "work_id": work_id,
        "snapshot_sha256": snapshot_sha256,
        "passages": passages,
    }


def select_manuscript_ranges(
    document: Mapping[str, Any], ranges: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """文書から必要な範囲だけを選び、抜粋と章ごとの集計を返す。

    range は episode_id / start / end / text_sha256。start/end は
    Unicodeコードポイント単位・0始まり・end排他。範囲外、整数でない
    offset、未知の episode、異なる SHA は検証エラーにする。保存された
    SHA は本文そのものから計算し直して照合する。重なる範囲は
    消さず、重複量を episode_stats の overlap_chars で明示する。選択した
    順序は保持する。
    """
    passages = _passage_index(document)
    if isinstance(ranges, (str, bytes)) or not isinstance(ranges, Sequence):
        raise ManuscriptError("範囲一覧の形式が不正です")
    selections: list[dict[str, Any]] = []
    totals: dict[str, int] = {episode_id: 0 for episode_id in passages}
    covered: dict[str, list[tuple[int, int]]] = {episode_id: [] for episode_id in passages}
    for range_value in ranges:
        if not isinstance(range_value, Mapping):
            raise ManuscriptError("範囲の形式が不正です")
        episode_id = range_value.get("episode_id")
        if not isinstance(episode_id, str) or episode_id not in passages:
            raise ManuscriptError("未知の episode です")
        passage = passages[episode_id]
        expected_sha = range_value.get("text_sha256")
        if not isinstance(expected_sha, str) or expected_sha != passage.get("text_sha256"):
            raise ManuscriptError("本文の版が一致しません")
        start = range_value.get("start")
        end = range_value.get("end")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
        ):
            raise ManuscriptError("範囲の offset は整数で指定してください")
        text = passage.get("text") or ""
        if start < 0 or end < start or end > len(text):
            raise ManuscriptError("範囲が本文の範囲外です")
        selections.append(
            {
                "episode_id": episode_id,
                "start": start,
                "end": end,
                "text_sha256": expected_sha,
                "text": text[start:end],
            }
        )
        totals[episode_id] += end - start
        covered[episode_id].append((start, end))
    episode_stats = []
    for episode_id, passage in passages.items():
        text = passage.get("text") or ""
        union = _union_length(covered[episode_id])
        episode_stats.append(
            {
                "episode_id": episode_id,
                "selected_chars": union,
                "unprocessed_chars": len(text) - union,
                "overlap_chars": totals[episode_id] - union,
            }
        )
    return {
        "schema": SCHEMA,
        "work_id": document.get("work_id"),
        "snapshot_sha256": document.get("snapshot_sha256"),
        "selections": selections,
        "episode_stats": episode_stats,
    }


def chunk_manuscript(document: Mapping[str, Any], max_chars: int) -> dict[str, Any]:
    """各 passage を max_chars 以下の連続範囲へ分割する。

    可能なら直前の改行までを一片にする。長い1行は文字位置で分ける。
    返す range は select_manuscript_ranges と同じ契約で、各 episode で
    再結合した本文が元と完全一致し、隙間・重複が 0 になる。空本文は
    空の chunk 一覧とする。
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ManuscriptError("max_chars は 1 以上の整数で指定してください")
    passages = _passage_index(document)
    ranges: list[dict[str, Any]] = []
    for episode_id, passage in passages.items():
        text = passage.get("text") or ""
        position = 0
        while position < len(text):
            if len(text) - position <= max_chars:
                end = len(text)
            else:
                window = text[position : position + max_chars]
                newline = window.rfind("\n")
                if newline > 0:
                    end = position + newline + 1
                elif newline == 0:
                    end = position + 1
                else:
                    end = position + max_chars
            ranges.append(
                {
                    "episode_id": episode_id,
                    "start": position,
                    "end": end,
                    "text_sha256": passage.get("text_sha256"),
                }
            )
            position = end
    return select_manuscript_ranges(document, ranges)
