"""73の共通作画計画 (drawing_plan.v1) と既存 Sequence の保存・版管理。

原稿からの漫画／挿絵の作画計画を、既存 Sequence の ``provenance.drawing_plan``
へ保存する。前工程の ``manuscript_source.v1`` を入力版として使い、原文範囲は
Unicodeコードポイント単位・SHA付きの範囲契約で照合する。

- 計画本文の内容SHAはサーバーが計算し、計画 revision や時刻を含めない。
- 保存は Sequence revision の CAS を使い、古い revision は 409 になる。
- 同一内容の再保存は新しい版を増やさず同じ結果を返す。
- 計画の編集で既存 items / Run / OutputVersion / 採用画像や他の
  provenance を消さない（SequenceService.update の差分合流に任せる）。
- 計画本文と原稿本文は既存 CAS (CasStorage) へ分離保存し、provenance の
  envelope には参照 (storage_key / checksum / byte_size) と SHA だけを置く。
  原稿全文と全過去版を保持したまま provenance 上限へ当たらないようにする
  ためで、取得時は参照を解決して全文を返す。旧 inline 形式も読める。
- 計画がまだ無い段階の入力原稿は ``save_source_snapshot`` /
  ``get_source_snapshot`` で、版・SHA付きの公開契約として保存・解決できる。
- 原稿の ``snapshot_sha256`` は最初に保存した本文へ固定される。同じ SHA を
  異なる本文へ再束縛する保存は競合として拒否し、同 SHA・同内容の再送は
  既存版を再利用する。取得時は byte_size / checksum に加え、計画は plan SHA
  の再計算、原稿は snapshot handle と本文の再検証で整合を確認する。
- 保存は副作用の前に sequence service の write 境界と CAS 構成を確認する。
  viewer の直接 service 呼出しは CAS へ書かずに拒否され、共有 CAS と保存
  CAS の root 不一致や、本番相当の耐久 DB を使う配置での未設定 root も
  保存前に拒否される。
- 保存は CAS put の前に publication marker を作り、Sequence commit まで
  payload を GC から保護する。保存が失敗した場合は marker を解放し、未
  commit の payload は後続の orphan 回収に任せる。保存が成功した場合は
  commit 確定後に古い orphan journal 行を消し（`forget_orphan`）、commit
  前に取得された stale な参照 snapshot による誤削除も防ぐ。forget に
  失敗した場合は保存は成功のまま marker を残し、最後の保護とする。
  marker は通常は成功・失敗のいずれでも解放し、backup の quiescence
  判定を止めない。
- 計画・原稿 payload は GC 参照集合へ接続される。worker の
  reconcile_storage は Sequence provenance から payload checksum を集め、
  現行版・全過去版・snapshot pin を orphan 回収から保護する。GC の停止や
  保持期限の延長、Asset 行への登録はしない。
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from generation_studio.drawing_plan_layout import (
    DRAWING_PLAN_SCHEMAS,
    DRAWING_PLAN_SCHEMA_V2,
    validate_drawing_plan_layout,
)
from generation_studio.manuscript_source import ManuscriptError, select_manuscript_ranges
from generation_studio.sequence import (
    SequenceConflict,
    SequenceError,
    SequenceNotFound,
)

SCHEMA = "drawing_plan.v1"
_PROVENANCE_KEY = "drawing_plan"
_SOURCE_PROVENANCE_KEY = "drawing_plan_source"
_SOURCE_SCHEMA = "drawing_plan_source.v1"
_PAYLOAD_MIME = "application/json"
_CONTENT_EXCLUDED_KEYS = frozenset({"revision", "sha256", "updated_at", "saved_at"})
_MODES = ("manga", "illustration")
_RENDER_METHODS = ("page_direct", "individual_panels")
_DIALOGUE_POLICIES = ("faithful", "preserve_all")
_UTTERANCE_KINDS = ("spoken", "inner", "quotation", "unknown")
_ADAPTATION_ACTIONS = ("preserve", "shorten", "merge", "omit", "addition")
_INVENTORY_STATUSES = ("partial", "confirmed")


class DrawingPlanError(ValueError):
    """作画計画の枠組み検証失敗。呼び出し元へ本文を含めず返す。"""

    def __init__(
        self,
        message: str,
        *,
        errors: list[dict[str, str]] | None = None,
        needs_confirmation: list[dict[str, str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.errors = list(errors or [])
        self.needs_confirmation = list(needs_confirmation or [])


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def drawing_plan_sha256(plan: Mapping[str, Any]) -> str:
    """計画本文の内容SHA。計画 revision や時刻は含めない。"""
    content = {
        key: value for key, value in dict(plan).items() if key not in _CONTENT_EXCLUDED_KEYS
    }
    encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalize_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(plan))
    # schema は上書きしない。誤った schema は検証で落とす。
    normalized.setdefault("schema", SCHEMA)
    normalized.setdefault("utterance_inventory_status", "partial")
    normalized.setdefault("unconfirmed_utterances", [])
    return normalized


class _Validator:
    """計画の構造・参照・原文範囲・台詞保持を検証する。"""

    def __init__(
        self,
        plan: Mapping[str, Any],
        *,
        material_resolver: Callable[[str, Any], bool | None] | None = None,
    ) -> None:
        self.plan = plan
        self.material_resolver = material_resolver
        self.errors: list[dict[str, str]] = []
        self.needs_confirmation: list[dict[str, str]] = []
        self._seen_confirmations: set[tuple[str, str]] = set()
        self.ids: dict[str, str] = {}
        self.character_ids: set[str] = set()
        # utterance_id -> {"ranges": [...], "text": 連結原文 | None,
        #   "speaker_character_id": 既知の話者 | None, "kind": 既知の種別 | None}
        self.utterances: dict[str, dict[str, Any]] = {}
        self.element_ids: set[str] = set()
        self.passages: dict[str, Mapping[str, Any]] = {}
        self.source_snapshot_sha256: str | None = None
        self.inventory_status = "partial"
        self.unconfirmed: list[dict[str, str]] = []

    def error(self, code: str, message: str, path: str) -> None:
        self.errors.append({"code": code, "message": message, "path": path})

    def confirm(self, code: str, message: str) -> None:
        key = (code, message)
        if key in self._seen_confirmations:
            return
        self._seen_confirmations.add(key)
        self.needs_confirmation.append({"code": code, "message": message})

    def register_id(self, value: Any, path: str) -> bool:
        if not isinstance(value, str) or not value:
            self.error("invalid_id", "ID は空でない文字列で指定してください", path)
            return False
        if value in self.ids:
            self.error(
                "duplicate_id",
                f"ID が重複しています: {value}（{self.ids[value]} と {path}）",
                path,
            )
            return False
        self.ids[value] = path
        self.element_ids.add(value)
        return True

    def _check_ranges(self, ranges: Any, path: str) -> None:
        if not isinstance(ranges, list):
            self.error("invalid_type", "source_ranges は一覧で指定してください", path)
            return
        for index, range_value in enumerate(ranges):
            range_path = f"{path}[{index}]"
            if not isinstance(range_value, Mapping):
                self.error(
                    "invalid_type",
                    "範囲は episode_id/start/end/text_sha256 のオブジェクトで指定してください",
                    range_path,
                )
                continue
            episode_id = range_value.get("episode_id")
            if not isinstance(episode_id, str):
                self.error("invalid_type", "範囲の episode_id は文字列で指定してください", range_path)
                continue
            if episode_id not in self.passages:
                self.error("unknown_episode", f"未知の episode です: {episode_id!r}", range_path)
                continue
            passage = self.passages[episode_id]
            expected = range_value.get("text_sha256")
            if not isinstance(expected, str) or expected != passage.get("text_sha256"):
                self.error("manuscript_sha_mismatch", "本文の版が一致しません", range_path)
                continue
            start = range_value.get("start")
            end = range_value.get("end")
            if not _is_int(start) or not _is_int(end):
                self.error("invalid_offset", "範囲の offset は整数で指定してください", range_path)
                continue
            text = passage.get("text") or ""
            if start < 0 or end < start or end > len(text):
                self.error("range_out_of_bounds", "範囲が本文の範囲外です", range_path)

    def _check_source_document(self) -> None:
        document = self.plan.get("source_document")
        if not isinstance(document, Mapping):
            self.error("missing_field", "source_document が必要です", "source_document")
            return
        if document.get("schema") != "manuscript_source.v1":
            self.error(
                "invalid_schema",
                "source_document は manuscript_source.v1 である必要があります",
                "source_document.schema",
            )
            return
        snapshot_sha = document.get("snapshot_sha256")
        if isinstance(snapshot_sha, str) and snapshot_sha:
            self.source_snapshot_sha256 = snapshot_sha
        else:
            self.error(
                "missing_field",
                "source_document.snapshot_sha256 が必要です",
                "source_document.snapshot_sha256",
            )
        passages = document.get("passages")
        if not isinstance(passages, list):
            self.error("invalid_type", "source_document.passages は一覧で指定してください", "source_document.passages")
            return
        for index, passage in enumerate(passages):
            passage_path = f"source_document.passages[{index}]"
            if not isinstance(passage, Mapping):
                self.error("invalid_type", "章はオブジェクトで指定してください", passage_path)
                continue
            episode_id = passage.get("episode_id")
            text = passage.get("text")
            text_sha = passage.get("text_sha256")
            if not isinstance(episode_id, str) or not episode_id:
                self.error("invalid_id", "episode_id は空でない文字列で指定してください", passage_path)
                continue
            if not isinstance(text, str) or not isinstance(text_sha, str):
                self.error("invalid_type", "章の text / text_sha256 は文字列で指定してください", passage_path)
                continue
            if text_sha != _text_sha256(text):
                self.error("manuscript_sha_mismatch", "章の text_sha256 が本文と一致しません", passage_path)
                continue
            if episode_id in self.passages:
                # manuscript_source._passage_index と同じ検査。dict への
                # 上書きで重複を隠さず、必ず機械エラーにする。
                self.error("duplicate_id", f"episode_id が重複しています: {episode_id}", passage_path)
                continue
            self.passages[episode_id] = passage

    def _check_enum(self, value: Any, allowed: tuple[str, ...], path: str, label: str) -> None:
        if value not in allowed:
            self.error(
                "invalid_enum",
                f"{label} は {', '.join(allowed)} のいずれかで指定してください",
                path,
            )

    def _check_string(self, value: Any, path: str, label: str, *, allow_empty: bool = True) -> None:
        if not isinstance(value, str) or (not allow_empty and not value):
            self.error(
                "invalid_type",
                f"{label} は{'空でない' if not allow_empty else ''}文字列で指定してください",
                path,
            )

    def _check_characters(self) -> None:
        characters = self.plan.get("characters", [])
        if not isinstance(characters, list):
            self.error("invalid_type", "characters は一覧で指定してください", "characters")
            return
        for index, character in enumerate(characters):
            char_path = f"characters[{index}]"
            if not isinstance(character, Mapping):
                self.error("invalid_type", "人物はオブジェクトで指定してください", char_path)
                continue
            if self.register_id(character.get("id"), f"{char_path}.id"):
                self.character_ids.add(str(character["id"]))
            self._check_string(character.get("name"), f"{char_path}.name", "人物名")
            self._check_string(character.get("appearance"), f"{char_path}.appearance", "人物の外見")
            material_refs = character.get("material_refs", [])
            if not isinstance(material_refs, list):
                self.error("invalid_type", "material_refs は一覧で指定してください", f"{char_path}.material_refs")
                continue
            for ref_index, ref in enumerate(material_refs):
                ref_path = f"{char_path}.material_refs[{ref_index}]"
                if not isinstance(ref, Mapping):
                    self.error("invalid_material_ref", "素材参照はオブジェクトで指定してください", ref_path)
                    continue
                material_id = ref.get("id")
                revision = ref.get("revision")
                if not isinstance(material_id, str) or not material_id:
                    self.error("invalid_material_ref", "素材参照の id が必要です", ref_path)
                    continue
                if not _is_int(revision) and not (isinstance(revision, str) and revision):
                    self.error("invalid_material_ref", "素材参照の revision が必要です", ref_path)
                    continue
                self._check_material(material_id, revision)

    def _check_material(self, material_id: str, revision: Any) -> None:
        if self.material_resolver is None:
            self.confirm(
                "material_unconfirmed",
                f"素材 {material_id} (revision {revision}) の実在・scope は未接続のため未確認です",
            )
            return
        resolved = self.material_resolver(material_id, revision)
        if resolved is True:
            return
        if resolved is False:
            self.error(
                "material_not_found",
                f"素材が見つかりません: {material_id} (revision {revision})",
                "characters",
            )
            return
        self.confirm(
            "material_unconfirmed",
            f"素材 {material_id} (revision {revision}) の実在・scope は未確認です",
        )

    def _utterance_text(self, ranges: Any) -> str | None:
        """発話の source_ranges を連結した原文。検証済みの範囲のみ使う。"""
        if not isinstance(ranges, list):
            return None
        document = self.plan.get("source_document")
        try:
            selected = select_manuscript_ranges(document, ranges)
        except ManuscriptError:
            return None
        return "".join(item.get("text") or "" for item in selected.get("selections") or [])

    def _check_utterances(self) -> None:
        utterances = self.plan.get("utterances", [])
        if not isinstance(utterances, list):
            self.error("invalid_type", "utterances は一覧で指定してください", "utterances")
            return
        for index, utterance in enumerate(utterances):
            utt_path = f"utterances[{index}]"
            if not isinstance(utterance, Mapping):
                self.error("invalid_type", "発話はオブジェクトで指定してください", utt_path)
                continue
            utterance_id = utterance.get("id")
            registered = self.register_id(utterance_id, f"{utt_path}.id")
            kind = utterance.get("kind")
            self._check_enum(kind, _UTTERANCE_KINDS, f"{utt_path}.kind", "発話の種別")
            speaker = utterance.get("speaker_character_id")
            if speaker is not None:
                if not isinstance(speaker, str):
                    self.error("invalid_type", "話者は文字列で指定してください", f"{utt_path}.speaker_character_id")
                elif speaker not in self.character_ids:
                    self.error("unknown_character", f"存在しない人物を話者に指定しています: {speaker!r}", f"{utt_path}.speaker_character_id")
            ranges = utterance.get("source_ranges", [])
            errors_before_ranges = len(self.errors)
            self._check_ranges(ranges, f"{utt_path}.source_ranges")
            text: str | None = None
            if registered and isinstance(utterance_id, str) and utterance_id:
                text = self._utterance_text(ranges)
                if (
                    text is None
                    and isinstance(ranges, list)
                    and ranges
                    and len(self.errors) == errors_before_ranges
                ):
                    # _utterance_text が ManuscriptError を None に隠しても、
                    # 原稿全体の検査が欠落しないよう選択失敗は機械エラーにする。
                    self.error(
                        "manuscript_selection_failed",
                        "発話の原文範囲を選択できませんでした",
                        f"{utt_path}.source_ranges",
                    )
                # 話者・種別は既知のものだけ保持する。未知の話者を
                # dialogue 側の指定で自動確定しないための土台。
                self.utterances[utterance_id] = {
                    "ranges": ranges,
                    "text": text,
                    "speaker_character_id": (
                        speaker
                        if isinstance(speaker, str) and speaker in self.character_ids
                        else None
                    ),
                    # 原文で話者が null だったかどうかは別に保持する。
                    # dialogue 側の既知話者への割当を「推定の提案」として
                    # 要確認へ出すために使う。
                    "speaker_was_unknown": speaker is None,
                    "kind": kind if kind in _UTTERANCE_KINDS else None,
                }

    def _check_pages(self) -> None:
        pages = self.plan.get("pages", [])
        if not isinstance(pages, list):
            self.error("invalid_type", "pages は一覧で指定してください", "pages")
            return
        ordinals: set[int] = set()
        for index, page in enumerate(pages):
            page_path = f"pages[{index}]"
            if not isinstance(page, Mapping):
                self.error("invalid_type", "ページはオブジェクトで指定してください", page_path)
                continue
            self.register_id(page.get("id"), f"{page_path}.id")
            ordinal = page.get("ordinal")
            if not _is_int(ordinal) or ordinal < 1:
                self.error("invalid_type", "ページの ordinal は 1 以上の整数で指定してください", f"{page_path}.ordinal")
            elif ordinal in ordinals:
                self.error("duplicate_id", f"ページの ordinal が重複しています: {ordinal}", f"{page_path}.ordinal")
            else:
                ordinals.add(ordinal)
            self._check_string(page.get("reading_direction"), f"{page_path}.reading_direction", "読み方向")
            self._check_string(page.get("layout"), f"{page_path}.layout", "レイアウト")
            panels = page.get("panels", [])
            if not isinstance(panels, list):
                self.error("invalid_type", "panels は一覧で指定してください", f"{page_path}.panels")
                continue
            reading_orders: set[int] = set()
            for panel_index, panel in enumerate(panels):
                panel_path = f"{page_path}.panels[{panel_index}]"
                if not isinstance(panel, Mapping):
                    self.error("invalid_type", "コマはオブジェクトで指定してください", panel_path)
                    continue
                self.register_id(panel.get("id"), f"{panel_path}.id")
                reading_order = panel.get("reading_order")
                if not _is_int(reading_order) or reading_order < 1:
                    self.error("invalid_type", "コマの reading_order は 1 以上の整数で指定してください", f"{panel_path}.reading_order")
                elif reading_order in reading_orders:
                    self.error(
                        "duplicate_reading_order",
                        f"同一ページ内でコマの読み順が重複しています: {reading_order}",
                        f"{panel_path}.reading_order",
                    )
                else:
                    reading_orders.add(reading_order)
                self._check_string(panel.get("purpose"), f"{panel_path}.purpose", "コマの目的")
                self._check_string(panel.get("instant"), f"{panel_path}.instant", "描く一瞬")
                self._check_string(panel.get("composition"), f"{panel_path}.composition", "構図")
                self._check_ranges(panel.get("source_ranges", []), f"{panel_path}.source_ranges")
                appearances = panel.get("appearances", [])
                if not isinstance(appearances, list):
                    self.error("invalid_type", "appearances は一覧で指定してください", f"{panel_path}.appearances")
                else:
                    for app_index, appearance in enumerate(appearances):
                        self._check_appearance(appearance, f"{panel_path}.appearances[{app_index}]")
                dialogues = panel.get("dialogues", [])
                if not isinstance(dialogues, list):
                    self.error("invalid_type", "dialogues は一覧で指定してください", f"{panel_path}.dialogues")
                else:
                    for dlg_index, dialogue in enumerate(dialogues):
                        self._check_dialogue(dialogue, f"{panel_path}.dialogues[{dlg_index}]")

    def _check_appearance(self, appearance: Any, path: str) -> None:
        if not isinstance(appearance, Mapping):
            self.error("invalid_type", "登場はオブジェクトで指定してください", path)
            return
        self.register_id(appearance.get("id"), f"{path}.id")
        character_id = appearance.get("character_id")
        if not isinstance(character_id, str) or character_id not in self.character_ids:
            self.error("unknown_character", f"存在しない人物の登場です: {character_id!r}", f"{path}.character_id")
        for field, label in (
            ("action", "動作"),
            ("expression", "表情"),
            ("clothing", "衣装"),
            ("props", "小道具"),
            ("placement", "配置"),
        ):
            self._check_string(appearance.get(field), f"{path}.{field}", label)
        self._check_ranges(appearance.get("source_ranges", []), f"{path}.source_ranges")

    def _check_dialogue(self, dialogue: Any, path: str) -> None:
        if not isinstance(dialogue, Mapping):
            self.error("invalid_type", "台詞はオブジェクトで指定してください", path)
            return
        self.register_id(dialogue.get("id"), f"{path}.id")
        self._check_string(dialogue.get("text"), f"{path}.text", "台詞文")
        # utterances と同じ spoken / inner / quotation / unknown 契約で検査する。
        self._check_enum(dialogue.get("kind"), _UTTERANCE_KINDS, f"{path}.kind", "台詞の種別")
        speaker = dialogue.get("speaker_character_id")
        if speaker is not None:
            if not isinstance(speaker, str):
                self.error("invalid_type", "話者は文字列で指定してください", f"{path}.speaker_character_id")
            elif speaker not in self.character_ids:
                self.error("unknown_character", f"存在しない人物を話者に指定しています: {speaker!r}", f"{path}.speaker_character_id")
        spans = dialogue.get("utterance_spans", [])
        if not isinstance(spans, list):
            self.error("invalid_type", "utterance_spans は一覧で指定してください", f"{path}.utterance_spans")
            return
        referenced: list[tuple[str, dict[str, Any]]] = []
        for span_index, span in enumerate(spans):
            span_path = f"{path}.utterance_spans[{span_index}]"
            if not isinstance(span, Mapping):
                self.error("invalid_type", "発話対応はオブジェクトで指定してください", span_path)
                continue
            utterance_id = span.get("utterance_id")
            if not isinstance(utterance_id, str) or utterance_id not in self.utterances:
                self.error("unknown_utterance", f"存在しない発話への対応です: {utterance_id!r}", span_path)
                continue
            referenced.append((utterance_id, self.utterances[utterance_id]))
            start = span.get("start")
            end = span.get("end")
            if not _is_int(start) or not _is_int(end):
                self.error("invalid_offset", "発話対応の offset は整数で指定してください", span_path)
                continue
            text = self.utterances[utterance_id].get("text")
            if text is not None and (start < 0 or end < start or end > len(text)):
                self.error("dialogue_span_out_of_bounds", "発話対応の範囲が発話の範囲外です", span_path)
        # 原文対応にある既知の話者・種別と異なる変更は、根拠付き要確認にする。
        # 話者不明の元データを dialogue 側の指定で自動確定しない。
        dialogue_id = dialogue.get("id")
        label = dialogue_id if isinstance(dialogue_id, str) and dialogue_id else path
        dialogue_kind = dialogue.get("kind")
        known_kind = dialogue_kind if dialogue_kind in _UTTERANCE_KINDS else None
        known_speaker = speaker if isinstance(speaker, str) and speaker in self.character_ids else None
        distinct_speakers: list[str] = []
        for utterance_id, info in referenced:
            utterance_speaker = info.get("speaker_character_id")
            utterance_kind = info.get("kind")
            if isinstance(utterance_speaker, str) and utterance_speaker not in distinct_speakers:
                distinct_speakers.append(utterance_speaker)
            if utterance_speaker is not None:
                if known_speaker is not None and known_speaker != utterance_speaker:
                    self.confirm(
                        "dialogue_speaker_mismatch",
                        f"発話 {utterance_id} の話者は {utterance_speaker} ですが、台詞 {label} の話者は {known_speaker} です",
                    )
                elif known_speaker is None and speaker is None:
                    self.confirm(
                        "dialogue_speaker_dropped",
                        f"発話 {utterance_id} の話者 {utterance_speaker} が台詞 {label} で未指定になっています",
                    )
            elif info.get("speaker_was_unknown") and known_speaker is not None:
                # 原文で話者不明の発話を台詞側で既知の人物へ決めた場合は、
                # 確定扱いにせず「話者推定の提案」として要確認に返す。
                # 原文の null 自体は書き換えない。
                self.confirm(
                    "dialogue_speaker_unconfirmed",
                    f"発話 {utterance_id} の話者は原文では不明ですが、台詞 {label} では {known_speaker} と推定されています",
                )
            if utterance_kind is not None and known_kind is not None and known_kind != utterance_kind:
                self.confirm(
                    "dialogue_kind_mismatch",
                    f"発話 {utterance_id} の種別は {utterance_kind} ですが、台詞 {label} の種別は {known_kind} です",
                )
        if len(distinct_speakers) > 1:
            # 複数話者の発話を1台詞へ統合する場合は矛盾を隠さず示す。
            # 強制的な同一話者への書換えはしない。
            self.confirm(
                "dialogue_multiple_speakers",
                f"台詞 {label} は複数の話者の発話を統合しています: {', '.join(distinct_speakers)}",
            )
        self._check_string(dialogue.get("placement"), f"{path}.placement", "台詞の配置")

    def _check_adaptation_decisions(self) -> None:
        decisions = self.plan.get("adaptation_decisions", [])
        if not isinstance(decisions, list):
            self.error("invalid_type", "adaptation_decisions は一覧で指定してください", "adaptation_decisions")
            return
        for index, decision in enumerate(decisions):
            dec_path = f"adaptation_decisions[{index}]"
            if not isinstance(decision, Mapping):
                self.error("invalid_type", "翻案判断はオブジェクトで指定してください", dec_path)
                continue
            self.register_id(decision.get("id"), f"{dec_path}.id")
            action = decision.get("action")
            self._check_enum(action, _ADAPTATION_ACTIONS, f"{dec_path}.action", "翻案の操作")
            if action in ("shorten", "merge", "omit", "addition"):
                reason = decision.get("reason")
                if not isinstance(reason, str) or not reason:
                    self.error("missing_reason", f"{action} には理由が必要です", f"{dec_path}.reason")
            else:
                self._check_string(decision.get("reason", ""), f"{dec_path}.reason", "翻案の理由")
            self._check_ranges(decision.get("source_ranges", []), f"{dec_path}.source_ranges")
            utterance_ids = decision.get("utterance_ids", [])
            if not isinstance(utterance_ids, list):
                self.error("invalid_type", "utterance_ids は一覧で指定してください", f"{dec_path}.utterance_ids")
            else:
                for utterance_id in utterance_ids:
                    if not isinstance(utterance_id, str):
                        self.error("invalid_type", "utterance_ids は文字列の発話IDで指定してください", f"{dec_path}.utterance_ids")
                    elif utterance_id not in self.utterances:
                        self.error("unknown_utterance", f"存在しない発話への判断です: {utterance_id!r}", f"{dec_path}.utterance_ids")
            target_ids = decision.get("target_ids", [])
            if not isinstance(target_ids, list):
                self.error("invalid_type", "target_ids は一覧で指定してください", f"{dec_path}.target_ids")
            else:
                for target_id in target_ids:
                    if not isinstance(target_id, str):
                        self.error("invalid_type", "target_ids は文字列のIDで指定してください", f"{dec_path}.target_ids")
                    elif target_id not in self.element_ids:
                        self.error("unknown_target", f"存在しない対象への判断です: {target_id!r}", f"{dec_path}.target_ids")

    def _check_inventory(self) -> None:
        status = self.plan.get("utterance_inventory_status", "partial")
        if status not in _INVENTORY_STATUSES:
            self.error(
                "invalid_enum",
                "utterance_inventory_status は partial / confirmed のいずれかで指定してください",
                "utterance_inventory_status",
            )
            status = "partial"
        self.inventory_status = str(status)
        unconfirmed = self.plan.get("unconfirmed_utterances", [])
        if not isinstance(unconfirmed, list):
            self.error("invalid_type", "unconfirmed_utterances は一覧で指定してください", "unconfirmed_utterances")
            unconfirmed = []
        for index, entry in enumerate(unconfirmed):
            entry_path = f"unconfirmed_utterances[{index}]"
            if not isinstance(entry, Mapping):
                self.error("invalid_type", "未確定発話はオブジェクトで指定してください", entry_path)
                continue
            utterance_id = entry.get("utterance_id")
            if not isinstance(utterance_id, str) or utterance_id not in self.utterances:
                self.error("unknown_utterance", f"存在しない発話を未確定に指定しています: {utterance_id!r}", entry_path)
                continue
            reason = entry.get("reason")
            self._check_string(reason, f"{entry_path}.reason", "未確定の理由")
            self.unconfirmed.append(
                {"utterance_id": utterance_id, "reason": reason if isinstance(reason, str) else ""}
            )
        if self.inventory_status == "partial":
            # 登録済み発話の枠組み照合と、発話一覧全体の確認未完了は分けて返す。
            self.confirm(
                "utterance_inventory_unconfirmed",
                "発話一覧全体の確認が未完了です。登録済み発話の枠組み照合のみ行いました",
            )
        for entry in self.unconfirmed:
            self.confirm(
                "unconfirmed_utterance",
                f"発話 {entry['utterance_id']} の抽出は未確定です: {entry['reason']}",
            )

    def _check_preserve_all(self) -> None:
        if self.plan.get("dialogue_policy") != "preserve_all":
            return
        unconfirmed_ids = {entry["utterance_id"] for entry in self.unconfirmed}
        spans_by_utterance: dict[str, list[tuple[int, int]]] = {}
        pages = self.plan.get("pages")
        if not isinstance(pages, list):
            # 型不正は _check_pages が invalid_type にしている。ここでは
            # 再走査時の TypeError を避けて安全に打ち切る。
            return
        for page in pages:
            if not isinstance(page, Mapping):
                continue
            panels = page.get("panels")
            if not isinstance(panels, list):
                continue
            for panel in panels:
                if not isinstance(panel, Mapping):
                    continue
                dialogues = panel.get("dialogues")
                if not isinstance(dialogues, list):
                    continue
                for dialogue in dialogues:
                    if not isinstance(dialogue, Mapping):
                        continue
                    spans = dialogue.get("utterance_spans")
                    if not isinstance(spans, list):
                        continue
                    expected_parts: list[str] = []
                    spans_ok = True
                    for span in spans:
                        if not isinstance(span, Mapping):
                            spans_ok = False
                            continue
                        utterance_id = span.get("utterance_id")
                        info = self.utterances.get(utterance_id) if isinstance(utterance_id, str) else None
                        if info is None:
                            spans_ok = False
                            continue
                        text = info.get("text")
                        start = span.get("start")
                        end = span.get("end")
                        if (
                            text is None
                            or not _is_int(start)
                            or not _is_int(end)
                            or start < 0
                            or end < start
                            or end > len(text)
                        ):
                            spans_ok = False
                            continue
                        expected_parts.append(text[start:end])
                        spans_by_utterance.setdefault(str(utterance_id), []).append((start, end))
                    if spans_ok and dialogue.get("text") != "".join(expected_parts):
                        self.error(
                            "dialogue_text_mismatch",
                            "台詞文が発話対応の原文連結と一致しません",
                            f"dialogues.{dialogue.get('id')}",
                        )
        for utterance_id, info in self.utterances.items():
            if utterance_id in unconfirmed_ids:
                continue
            text = info.get("text")
            if text is None:
                continue
            spans = spans_by_utterance.get(utterance_id, [])
            if not spans:
                self.error(
                    "dialogue_coverage_missing",
                    f"発話 {utterance_id} がどの dialogue にも対応していません",
                    f"utterances.{utterance_id}",
                )
                continue
            cursor = 0
            for start, end in sorted(spans):
                if start < cursor:
                    self.error(
                        "dialogue_coverage_overlap",
                        f"発話 {utterance_id} の対応範囲が重複しています",
                        f"utterances.{utterance_id}",
                    )
                    break
                if start > cursor:
                    self.error(
                        "dialogue_coverage_gap",
                        f"発話 {utterance_id} の対応範囲に欠落があります",
                        f"utterances.{utterance_id}",
                    )
                    break
                cursor = end
            else:
                if cursor != len(text):
                    self.error(
                        "dialogue_coverage_gap",
                        f"発話 {utterance_id} の対応範囲に欠落があります",
                        f"utterances.{utterance_id}",
                    )

    def _dialogue_span_facts(
        self,
    ) -> tuple[dict[str, list[tuple[int, int]]], set[str], set[str]]:
        """全 dialogue の発話対応を集める。

        戻り値は (発話ID -> 有効な対応範囲の一覧, 台詞文が原文連結と異なる
        dialogue に対応する発話IDの集合, 複数発話を統合した dialogue に
        対応する発話IDの集合)。型不正な構造は既存の検査がエラーにするため、
        ここでは安全に読み飛ばす。
        """
        spans_by_utterance: dict[str, list[tuple[int, int]]] = {}
        altered: set[str] = set()
        merged: set[str] = set()
        pages = self.plan.get("pages")
        if not isinstance(pages, list):
            return spans_by_utterance, altered, merged
        for page in pages:
            if not isinstance(page, Mapping):
                continue
            panels = page.get("panels")
            if not isinstance(panels, list):
                continue
            for panel in panels:
                if not isinstance(panel, Mapping):
                    continue
                dialogues = panel.get("dialogues")
                if not isinstance(dialogues, list):
                    continue
                for dialogue in dialogues:
                    if not isinstance(dialogue, Mapping):
                        continue
                    spans = dialogue.get("utterance_spans")
                    if not isinstance(spans, list):
                        continue
                    expected_parts: list[str] = []
                    referenced_ids: list[str] = []
                    spans_ok = True
                    for span in spans:
                        if not isinstance(span, Mapping):
                            spans_ok = False
                            continue
                        utterance_id = span.get("utterance_id")
                        info = (
                            self.utterances.get(utterance_id)
                            if isinstance(utterance_id, str)
                            else None
                        )
                        if info is None:
                            spans_ok = False
                            continue
                        text = info.get("text")
                        start = span.get("start")
                        end = span.get("end")
                        if (
                            text is None
                            or not _is_int(start)
                            or not _is_int(end)
                            or start < 0
                            or end < start
                            or end > len(text)
                        ):
                            spans_ok = False
                            continue
                        expected_parts.append(text[start:end])
                        referenced_ids.append(str(utterance_id))
                        spans_by_utterance.setdefault(str(utterance_id), []).append(
                            (start, end)
                        )
                    if len(set(referenced_ids)) > 1:
                        merged.update(referenced_ids)
                    dialogue_text = dialogue.get("text")
                    if (
                        spans_ok
                        and isinstance(dialogue_text, str)
                        and dialogue_text != "".join(expected_parts)
                    ):
                        altered.update(referenced_ids)
        return spans_by_utterance, altered, merged

    def _check_faithful(self) -> None:
        """faithful では台詞の変更に対応する理由付き判断があるかを追跡する。

        preserve_all のような機械エラーにはせず、対応する理由付き
        adaptation_decisions (omit / shorten / merge) が無い変更を、発話ID
        付きの要確認として返す。正当な理由付きの省略・短縮・統合は許容する。
        """
        if self.plan.get("dialogue_policy") != "faithful":
            return
        unconfirmed_ids = {entry["utterance_id"] for entry in self.unconfirmed}
        spans_by_utterance, altered, merged = self._dialogue_span_facts()
        explained: dict[str, set[str]] = {"omit": set(), "shorten": set(), "merge": set()}
        decisions = self.plan.get("adaptation_decisions")
        if isinstance(decisions, list):
            for decision in decisions:
                if not isinstance(decision, Mapping):
                    continue
                action = decision.get("action")
                if action not in explained:
                    continue
                utterance_ids = decision.get("utterance_ids")
                if isinstance(utterance_ids, list):
                    explained[str(action)].update(
                        item for item in utterance_ids if isinstance(item, str)
                    )
        for utterance_id, info in self.utterances.items():
            if utterance_id in unconfirmed_ids:
                continue
            text = info.get("text")
            if text is None:
                continue
            spans = sorted(spans_by_utterance.get(utterance_id, []))
            if not spans:
                if utterance_id not in explained["omit"]:
                    self.confirm(
                        "faithful_utterance_omitted",
                        f"発話 {utterance_id} が台詞に対応しておらず、省略の理由付き判断もありません",
                    )
                continue
            missing: list[tuple[int, int]] = []
            cursor = 0
            for start, end in spans:
                if start > cursor:
                    missing.append((cursor, start))
                cursor = max(cursor, end)
            if cursor < len(text):
                missing.append((cursor, len(text)))
            if (
                missing
                and utterance_id not in explained["omit"]
                and utterance_id not in explained["shorten"]
            ):
                ranges_text = ", ".join(f"{start}-{end}" for start, end in missing)
                self.confirm(
                    "faithful_utterance_unprocessed",
                    f"発話 {utterance_id} の範囲 {ranges_text} が台詞に対応しておらず、短縮・省略の理由付き判断もありません",
                )
            if utterance_id in altered and utterance_id not in explained["shorten"]:
                self.confirm(
                    "faithful_dialogue_text_altered",
                    f"発話 {utterance_id} に対応する台詞文が原文と異なりますが、短縮の理由付き判断がありません",
                )
            if utterance_id in merged and utterance_id not in explained["merge"]:
                self.confirm(
                    "faithful_merge_unexplained",
                    f"発話 {utterance_id} は他の発話と1つの台詞へ統合されていますが、統合の理由付き判断がありません",
                )

    def run(self) -> dict[str, Any]:
        plan = self.plan
        if plan.get("schema") not in DRAWING_PLAN_SCHEMAS:
            self.error("invalid_schema", "schema は drawing_plan.v1 または drawing_plan.v2 である必要があります", "schema")
        self.errors.extend(validate_drawing_plan_layout(plan))
        self._check_string(plan.get("plan_id"), "plan_id", "計画ID", allow_empty=False)
        revision = plan.get("revision")
        if revision is not None and (not _is_int(revision) or revision < 1):
            self.error("invalid_type", "計画の revision は 1 以上の整数で指定してください", "revision")
        self._check_string(plan.get("title"), "title", "計画名")
        self._check_enum(plan.get("mode"), _MODES, "mode", "作画モード")
        self._check_enum(plan.get("render_method"), _RENDER_METHODS, "render_method", "描画方式")
        self._check_enum(plan.get("dialogue_policy"), _DIALOGUE_POLICIES, "dialogue_policy", "台詞方針")
        self._check_source_document()
        self._check_ranges(plan.get("source_ranges", []), "source_ranges")
        self._check_characters()
        self._check_utterances()
        self._check_pages()
        self._check_adaptation_decisions()
        self._check_inventory()
        self._check_preserve_all()
        self._check_faithful()
        return {
            "valid": not self.errors,
            "errors": self.errors,
            "needs_confirmation": self.needs_confirmation,
            "utterance_inventory_status": self.inventory_status,
            "unconfirmed_utterances": self.unconfirmed,
            "plan_sha256": drawing_plan_sha256(plan),
            "source_snapshot_sha256": self.source_snapshot_sha256,
        }


def validate_drawing_plan(
    plan: Any,
    *,
    material_resolver: Callable[[str, Any], bool | None] | None = None,
) -> dict[str, Any]:
    """作画計画を検証し、枠組みエラーと要確認事項を返す。保存はしない。

    ``material_resolver`` は素材の実在・scope 照合を行う任意の呼び出し。
    ``(material_id, revision) -> True（存在）/ False（不在）/ None（不明）``。
    未接続の場合は素材参照を「未確認」として要確認事項に返す。
    """
    if not isinstance(plan, Mapping):
        return {
            "valid": False,
            "errors": [{"code": "invalid_plan", "message": "作画計画はオブジェクトで指定してください", "path": ""}],
            "needs_confirmation": [],
            "utterance_inventory_status": "partial",
            "unconfirmed_utterances": [],
            "plan_sha256": None,
            "source_snapshot_sha256": None,
        }
    normalized = _normalize_plan(plan)
    result = _Validator(normalized, material_resolver=material_resolver).run()
    invalid_layout = any(
        error["code"].startswith(("invalid_layout_", "unknown_layout_", "invalid_visual_"))
        or error["code"] == "v2_metadata_requires_v2"
        for error in result["errors"]
    )
    # 拒否した編集情報は正規化済み計画として返さない。NaN/Infinity を含む
    # 入力でも validate API が JSON 応答を作れる。v1 の従来の SHA は維持する。
    result["normalized_plan"] = None if invalid_layout else normalized
    if invalid_layout:
        result["plan_sha256"] = None
    return result


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _public_version(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "revision": entry.get("revision"),
        "sha256": entry.get("sha256"),
        "sequence_revision": entry.get("sequence_revision"),
        "updated_at": entry.get("updated_at"),
    }


def _parse_envelope(envelope: Any) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """保存済み envelope から現計画と過去版を取り出す。壊れていれば SequenceError。"""
    if envelope is None:
        return None, []
    if not isinstance(envelope, Mapping):
        raise SequenceError("保存済みの作画計画の形式が不正です")
    current = envelope.get("current")
    versions = envelope.get("versions", [])
    if current is not None and not isinstance(current, Mapping):
        raise SequenceError("保存済みの作画計画の形式が不正です")
    if not isinstance(versions, list) or any(not isinstance(item, Mapping) for item in versions):
        raise SequenceError("保存済みの作画計画の形式が不正です")
    return (
        dict(current) if isinstance(current, Mapping) else None,
        [dict(item) for item in versions],
    )


def _canonical_payload_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


@dataclass(frozen=True)
class DrawingPlanCasConfig:
    """作画計画 payload 保存の CAS 構成契約。

    root: 保存先の CAS root。明示注入された store の root が分からない
        場合は None。
    configured: root が GENERATION_STUDIO_CAS_ROOT の明示設定か、明示注入
        された payload store によるものか。黙った temp fallback のとき False。
    shared_root: GENERATION_STUDIO_CAS_ROOT が設定されていればその値。
        未設定なら None。
    mismatched: shared_root が設定されているのに root がそれと異なるとき True。
    production_database: GENERATION_STUDIO_DATABASE_URL が設定されているとき
        True。本番相当の耐久 DB を使う配置では temp fallback や共有 root との
        不一致を耐久保存として扱わない。
    """

    root: Path | None
    configured: bool
    shared_root: Path | None
    mismatched: bool
    production_database: bool


_CAS_TEMP_ROOT_NAME = "generation-studio-cas"


def resolve_drawing_plan_cas_config(
    payload_store: DrawingPlanPayloadStore | None = None,
) -> DrawingPlanCasConfig:
    """payload 保存の CAS 構成を環境と注入 store から解決する。副作用なし。"""
    shared = os.environ.get("GENERATION_STUDIO_CAS_ROOT", "").strip()
    shared_root = Path(shared) if shared else None
    production_database = bool(
        os.environ.get("GENERATION_STUDIO_DATABASE_URL", "").strip()
    )
    if payload_store is not None:
        root = payload_store.cas_root
        if root is None:
            return DrawingPlanCasConfig(
                root=None,
                configured=True,
                shared_root=shared_root,
                mismatched=False,
                production_database=production_database,
            )
        return DrawingPlanCasConfig(
            root=root,
            configured=True,
            shared_root=shared_root,
            mismatched=shared_root is not None
            and os.path.normcase(str(root)) != os.path.normcase(str(shared_root)),
            production_database=production_database,
        )
    if shared_root is not None:
        return DrawingPlanCasConfig(
            root=shared_root,
            configured=True,
            shared_root=shared_root,
            mismatched=False,
            production_database=production_database,
        )
    return DrawingPlanCasConfig(
        root=Path(tempfile.gettempdir()) / _CAS_TEMP_ROOT_NAME,
        configured=False,
        shared_root=None,
        mismatched=False,
        production_database=production_database,
    )


class DrawingPlanPayloadStore:
    """計画・原稿の本文 payload を既存 CAS (CasStorage) へ保存する。

    Sequence provenance には本文を置かず、ここで返す参照
    (storage_key / checksum / byte_size) だけを置く。原稿全文と全過去版を
    保持したまま provenance の上限へ当たらないようにするための分離で、
    本文の実体は content-addressed に耐久保存される。
    """

    def __init__(self, cas_storage: Any) -> None:
        self._cas = cas_storage

    @property
    def cas_root(self) -> Path | None:
        """内包する CAS の root。fake 等で分からなければ None。"""
        root = getattr(self._cas, "root", None)
        return Path(root) if root is not None else None

    def put(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        stored = self._cas.ingest(
            _canonical_payload_bytes(payload), mime_type=_PAYLOAD_MIME
        )
        return {
            "storage_key": stored.storage_key,
            "checksum": stored.checksum,
            "byte_size": stored.byte_size,
        }

    @contextmanager
    def publishing(self, payload: Mapping[str, Any]) -> Iterator[str]:
        """CAS 公開前から Sequence commit まで payload を GC から保護する。

        payload の checksum に対する既存 publication marker (CasStorage
        の durable lease) を CAS put の前に作成し、Sequence の update が
        成功・失敗のいずれかで確定した後に解放する。保存途中で worker の
        古い参照 snapshot による GC が走っても、未 commit の参照を orphan
        として削除されない。保存が成功した場合は commit 確定後にその
        checksum の古い orphan journal 行を消し（`forget_orphan`）、commit
        前に取得された stale な参照 snapshot で GC が再開しても、成功済み
        の参照を誤削除しない。forget に失敗した場合は保存自体は成功のまま
        返すが marker は解放せず、最後の保護として残す。marker は次回の
        fresh な参照集合での GC が除去する。marker を持たない CAS (fake
        等) では保護なしで進む。marker 作成に失敗した場合は保存自体を
        止める。
        """

        checksum, _byte_size = _payload_checksum(payload)
        marker = None
        create = getattr(self._cas, "create_publication_marker", None)
        if callable(create):
            marker = create(checksum)
        committed = False
        keep_marker = False
        try:
            yield checksum
            committed = True
        finally:
            if committed:
                forget = getattr(self._cas, "forget_orphan", None)
                if callable(forget):
                    try:
                        forget(checksum)
                    except Exception:  # noqa: BLE001 - keep the marker as fallback protection
                        # forget に失敗しても保存自体は成功のまま返す。ただし
                        # marker は解放せず、stale snapshot による誤削除から
                        # 守る。marker は次回の fresh な参照集合での GC が
                        # 除去する（backup の quiescence 判定に残るのはこの
                        # 例外系のみ）。
                        keep_marker = True
            if not keep_marker:
                release = getattr(self._cas, "release_publication_marker", None)
                if callable(release):
                    release(marker)

    def get(self, ref: Any) -> dict[str, Any]:
        if not isinstance(ref, Mapping):
            raise SequenceError("保存済み作画計画の参照が不正です")
        storage_key = ref.get("storage_key")
        checksum = ref.get("checksum")
        byte_size = ref.get("byte_size")
        if (
            not isinstance(storage_key, str)
            or not isinstance(checksum, str)
            or not _is_int(byte_size)
        ):
            raise SequenceError("保存済み作画計画の参照が不正です")
        try:
            with self._cas.open(storage_key) as handle:
                raw = handle.read()
        except Exception as exc:
            raise SequenceError("保存済み作画計画の本文を読み出せません") from exc
        if len(raw) != byte_size:
            raise SequenceError("保存済み作画計画の byte_size が一致しません")
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise SequenceError("保存済み作画計画の checksum が一致しません")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SequenceError("保存済み作画計画の形式が不正です") from exc
        if not isinstance(payload, dict):
            raise SequenceError("保存済み作画計画の形式が不正です")
        return payload


def _default_payload_store() -> DrawingPlanPayloadStore:
    """アプリの CAS と同じ root 解決規則で既定の payload 保存先を作る。

    GENERATION_STUDIO_CAS_ROOT が未設定で、かつ本番相当の耐久 DB
    (GENERATION_STUDIO_DATABASE_URL) を使う配置では、黙った temp fallback
    を耐久保存として扱わず fail closed にする。開発・試験用の fake/dev
    fixture (耐久 DB を使わない) では従来どおり temp fallback を使う。
    """
    from generation_studio.storage import CasStorage

    config = resolve_drawing_plan_cas_config()
    if config.production_database and not config.configured:
        raise SequenceError(
            "GENERATION_STUDIO_CAS_ROOT is not configured; "
            "refusing durable drawing-plan save to a temporary CAS root"
        )
    root = config.root
    if root is None:  # 既定の解決では起きない。念のための fail closed。
        raise SequenceError(
            "drawing-plan payload CAS root could not be resolved; refusing save"
        )
    return DrawingPlanPayloadStore(CasStorage(root))


def _payload_checksum(payload: Mapping[str, Any]) -> tuple[str, int]:
    """payload の canonical bytes に対する checksum と byte_size。

    ``DrawingPlanPayloadStore.put`` が返す checksum / byte_size と同じ値で、
    CAS へ書く前に束縛済み SHA との整合を判定するために使う。
    """
    raw = _canonical_payload_bytes(payload)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _resolve_plan_entry(
    entry: Mapping[str, Any], store: DrawingPlanPayloadStore
) -> dict[str, Any]:
    """版エントリから計画本文を取り出す。旧 inline 形式もそのまま読む。

    取り出した本文は、版エントリの plan SHA (sha256) を再計算して照合する。
    payload 参照の checksum は raw bytes の同一性しか保証しないため、参照を
    別の正常な payload へ差し替える改変はこの再計算で検出する。
    """
    plan = entry.get("plan")
    if isinstance(plan, Mapping):
        resolved = copy.deepcopy(dict(plan))
    else:
        payload_ref = entry.get("payload")
        if payload_ref is None:
            raise SequenceError("保存済みの作画計画の形式が不正です")
        resolved = store.get(payload_ref)
    expected_sha = entry.get("sha256")
    if (
        isinstance(expected_sha, str)
        and expected_sha
        and drawing_plan_sha256(resolved) != expected_sha
    ):
        raise SequenceError("保存済み作画計画の plan SHA が一致しません")
    return resolved


def _validate_source_document(document: Any) -> list[dict[str, str]]:
    """原稿 snapshot 単体の枠組み検証。_Validator の原稿検査と同じ契約。"""
    errors: list[dict[str, str]] = []

    def error(code: str, message: str, path: str) -> None:
        errors.append({"code": code, "message": message, "path": path})

    if not isinstance(document, Mapping):
        error("missing_field", "source_document が必要です", "source_document")
        return errors
    if document.get("schema") != "manuscript_source.v1":
        error(
            "invalid_schema",
            "source_document は manuscript_source.v1 である必要があります",
            "source_document.schema",
        )
        return errors
    snapshot_sha = document.get("snapshot_sha256")
    if not isinstance(snapshot_sha, str) or not snapshot_sha:
        error(
            "missing_field",
            "source_document.snapshot_sha256 が必要です",
            "source_document.snapshot_sha256",
        )
    passages = document.get("passages")
    if not isinstance(passages, list):
        error(
            "invalid_type",
            "source_document.passages は一覧で指定してください",
            "source_document.passages",
        )
        return errors
    seen: set[str] = set()
    for index, passage in enumerate(passages):
        passage_path = f"source_document.passages[{index}]"
        if not isinstance(passage, Mapping):
            error("invalid_type", "章はオブジェクトで指定してください", passage_path)
            continue
        episode_id = passage.get("episode_id")
        text = passage.get("text")
        text_sha = passage.get("text_sha256")
        if not isinstance(episode_id, str) or not episode_id:
            error("invalid_id", "episode_id は空でない文字列で指定してください", passage_path)
            continue
        if not isinstance(text, str) or not isinstance(text_sha, str):
            error(
                "invalid_type",
                "章の text / text_sha256 は文字列で指定してください",
                passage_path,
            )
            continue
        if text_sha != _text_sha256(text):
            error("manuscript_sha_mismatch", "章の text_sha256 が本文と一致しません", passage_path)
            continue
        if episode_id in seen:
            error("duplicate_id", f"episode_id が重複しています: {episode_id}", passage_path)
            continue
        seen.add(episode_id)
    return errors


def _snapshot_sha_conflict() -> SequenceConflict:
    conflict = SequenceConflict(
        "source snapshot sha is already bound to a different document"
    )
    conflict.code = "source_snapshot_sha_conflict"
    return conflict


def _bound_snapshot_checksums(
    provenance: Mapping[str, Any], snapshot_sha: str
) -> set[str]:
    """``snapshot_sha`` に既に束縛されている payload checksum の集合。

    原稿 snapshot の版一覧 (現行版と過去版) と、計画 envelope の原稿参照の
    両方を見る。snapshot_sha256 は 86 側の元 snapshot の識別でもあるため、
    どちらの保存経路でも同じ SHA を別本文へ再束縛させない。
    """
    checksums: set[str] = set()
    current, versions = _parse_envelope(provenance.get(_SOURCE_PROVENANCE_KEY))
    for entry in [current, *versions]:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("snapshot_sha256") != snapshot_sha:
            continue
        checksum = (entry.get("payload") or {}).get("checksum")
        if isinstance(checksum, str):
            checksums.add(checksum)
    plan_envelope = provenance.get(_PROVENANCE_KEY)
    if isinstance(plan_envelope, Mapping):
        document_ref = plan_envelope.get("source_document")
        if (
            isinstance(document_ref, Mapping)
            and document_ref.get("snapshot_sha256") == snapshot_sha
            and isinstance(document_ref.get("checksum"), str)
        ):
            checksums.add(document_ref["checksum"])
    return checksums


class DrawingPlanService:
    """既存 SequenceService を包み、作画計画の検証・保存・版管理を行う。

    計画本文と原稿本文は payload store (既存 CAS) へ分離保存し、Sequence
    provenance の envelope には参照と SHA だけを置く。公開契約
    (get_drawing_plan / save_drawing_plan の引数と返却形式) は従来どおりで、
    取得時は参照を解決して全文を返す。旧 inline 形式の envelope も読める。
    """

    def __init__(
        self,
        sequence_service: Any,
        *,
        payload_store: DrawingPlanPayloadStore | None = None,
    ) -> None:
        self.sequence_service = sequence_service
        self._payload_store = payload_store

    @property
    def payload_store(self) -> DrawingPlanPayloadStore:
        if self._payload_store is None:
            self._payload_store = _default_payload_store()
        return self._payload_store

    @property
    def cas_config(self) -> DrawingPlanCasConfig:
        """この service が使う payload 保存の CAS 構成契約を返す。副作用なし。"""
        return resolve_drawing_plan_cas_config(self._payload_store)

    async def _require_write(self) -> None:
        """保存の副作用の前に sequence service の正式 write 境界を確認する。

        公開の ``require_write`` があればそれを、無ければ Postgres adapter の
        ``_require_write`` を使う。write 境界を持たない service
        (in-memory / fake) では何もしない。拒否は CAS への書込より前に
        ScopeViolation で行い、CAS 副作用は発生しない。
        """
        service = self.sequence_service
        check = getattr(service, "require_write", None)
        if check is None:
            check = getattr(service, "_require_write", None)
        if check is None:
            return
        try:
            result = check()
        except TypeError:
            result = check(None)
        await _maybe(result)

    def _require_durable_cas(self) -> None:
        """CAS へ書く前に保存構成を確認する。副作用なし。"""
        config = self.cas_config
        if config.mismatched:
            raise SequenceError(
                "drawing-plan payload CAS root does not match "
                "GENERATION_STUDIO_CAS_ROOT; "
                "refusing save to a non-shared CAS root"
            )
        if config.production_database and not config.configured:
            raise SequenceError(
                "GENERATION_STUDIO_CAS_ROOT is not configured; "
                "refusing durable drawing-plan save to a temporary CAS root"
            )

    async def get_drawing_plan(self, sequence_id: str) -> dict[str, Any] | None:
        """保存済みの作画計画と版・SHAを返す。未保存なら None。"""
        sequence = await _maybe(self.sequence_service.get(sequence_id))
        if sequence is None:
            raise SequenceNotFound(f"sequence not found: {sequence_id}")
        provenance = sequence.provenance if hasattr(sequence, "provenance") else sequence.get("provenance", {})
        envelope = (provenance or {}).get(_PROVENANCE_KEY)
        if envelope is None:
            return None
        current, versions = _parse_envelope(envelope)
        if current is None:
            return None
        plan = _resolve_plan_entry(current, self.payload_store)
        # envelope 側の原稿参照と、計画本文に含まれる原稿が同じ束縛であること
        # を確認する。旧 inline 形式 (参照に checksum が無い) は対象外。
        document_ref = envelope.get("source_document")
        plan_document = plan.get("source_document")
        if (
            isinstance(document_ref, Mapping)
            and isinstance(document_ref.get("checksum"), str)
            and isinstance(plan_document, Mapping)
            and document_ref.get("snapshot_sha256")
            == plan_document.get("snapshot_sha256")
        ):
            document_checksum, _document_size = _payload_checksum(plan_document)
            if document_checksum != document_ref["checksum"]:
                raise SequenceError("保存済み作画計画の原稿参照が一致しません")
        return {
            "sequence_id": sequence.id if hasattr(sequence, "id") else sequence.get("id"),
            "sequence_revision": sequence.revision if hasattr(sequence, "revision") else sequence.get("revision"),
            "plan_revision": current.get("revision"),
            "plan_sha256": current.get("sha256"),
            "source_snapshot_sha256": envelope.get("source_snapshot_sha256"),
            "plan": copy.deepcopy(plan),
            "versions": [_public_version(item) for item in versions],
            "utterance_inventory_status": plan.get("utterance_inventory_status", "partial"),
            "unconfirmed_utterances": copy.deepcopy(plan.get("unconfirmed_utterances", [])),
        }

    async def validate(self, plan: Any, **kwargs: Any) -> dict[str, Any]:
        return validate_drawing_plan(plan, **kwargs)

    async def save_drawing_plan(
        self,
        sequence_id: str,
        plan: Any,
        *,
        sequence_revision: int | None,
        material_resolver: Callable[[str, Any], bool | None] | None = None,
    ) -> dict[str, Any]:
        """計画を検証して保存する。同一内容なら新しい版を増やさず同じ結果を返す。"""
        await self._require_write()
        self._require_durable_cas()
        result = validate_drawing_plan(plan, material_resolver=material_resolver)
        if not result["valid"]:
            raise DrawingPlanError(
                "作画計画の検証に失敗しました",
                errors=result["errors"],
                needs_confirmation=result["needs_confirmation"],
            )
        normalized = result["normalized_plan"]
        plan_sha = result["plan_sha256"]
        source_snapshot = result["source_snapshot_sha256"]
        sequence = await _maybe(self.sequence_service.get(sequence_id))
        if sequence is None:
            raise SequenceNotFound(f"sequence not found: {sequence_id}")
        current_revision = sequence.revision if hasattr(sequence, "revision") else sequence.get("revision")
        if sequence_revision is None or sequence_revision != current_revision:
            conflict = SequenceConflict("sequence changed; reload before saving")
            conflict.code = "sequence_revision_conflict"
            raise conflict
        provenance = sequence.provenance if hasattr(sequence, "provenance") else sequence.get("provenance", {})
        envelope = (provenance or {}).get(_PROVENANCE_KEY)
        current, versions = _parse_envelope(envelope)
        if current is not None and normalized["schema"] == SCHEMA:
            stored = _resolve_plan_entry(current, self.payload_store)
            if stored.get("schema") == DRAWING_PLAN_SCHEMA_V2:
                # 旧クライアントが編集情報を落として v1 を再送しても、
                # 現在版・履歴・CAS を変更する前に拒否する。
                raise DrawingPlanError(
                    "v2 の編集情報を保持して保存し直してください",
                    errors=[{
                        "code": "schema_downgrade_forbidden",
                        "message": "保存済みの drawing_plan.v2 を通常保存で v1 へ戻すことはできません",
                        "path": "schema",
                    }],
                )
        if source_snapshot is not None:
            # 計画側の原稿も、束縛済みの snapshot_sha256 と矛盾させない。
            plan_document = normalized.get("source_document")
            if isinstance(plan_document, Mapping):
                document_checksum, _document_size = _payload_checksum(plan_document)
                bound = _bound_snapshot_checksums(
                    provenance if isinstance(provenance, Mapping) else {},
                    source_snapshot,
                )
                if bound and document_checksum not in bound:
                    raise _snapshot_sha_conflict()
        if (
            current is not None
            and current.get("sha256") == plan_sha
            and envelope.get("source_snapshot_sha256") == source_snapshot
        ):
            stored = _resolve_plan_entry(current, self.payload_store)
            return {
                "sequence_id": sequence.id if hasattr(sequence, "id") else sequence.get("id"),
                "sequence_revision": current_revision,
                "plan_revision": current.get("revision"),
                "plan_sha256": plan_sha,
                "source_snapshot_sha256": source_snapshot,
                "unchanged": True,
                "plan": copy.deepcopy(stored),
                "versions": [_public_version(item) for item in versions],
                "needs_confirmation": result["needs_confirmation"],
                "utterance_inventory_status": result["utterance_inventory_status"],
                "unconfirmed_utterances": result["unconfirmed_utterances"],
            }
        new_revision = (current.get("revision") or 0) + 1 if current is not None else 1
        stored_plan = copy.deepcopy(normalized)
        stored_plan["revision"] = new_revision
        stored_plan["sha256"] = plan_sha
        updated_at = _now_iso()
        # 本文は CAS へ分離し、envelope には参照だけを置く。
        # CAS 公開前から Sequence commit まで、両 payload を publication
        # marker で GC から保護する。put の前に marker を作り、update の
        # 成功・失敗が確定してから解放する。
        with (
            self.payload_store.publishing(stored_plan),
            self.payload_store.publishing(normalized.get("source_document") or {}),
        ):
            plan_ref = self.payload_store.put(stored_plan)
            document_ref = {
                **self.payload_store.put(normalized.get("source_document") or {}),
                "snapshot_sha256": source_snapshot,
            }
            new_current = {
                "revision": new_revision,
                "sha256": plan_sha,
                "sequence_revision": current_revision + 1,
                "updated_at": updated_at,
                "payload": plan_ref,
            }
            new_versions = [*versions, current] if current is not None else []
            new_envelope = {
                "schema": normalized["schema"],
                "source_document": document_ref,
                "source_snapshot_sha256": source_snapshot,
                "current": new_current,
                "versions": new_versions,
            }
            updated = await _maybe(
                self.sequence_service.update(
                    sequence_id,
                    {"provenance": {_PROVENANCE_KEY: new_envelope}, "revision": sequence_revision},
                )
            )
        updated_revision = updated.revision if hasattr(updated, "revision") else updated.get("revision")
        return {
            "sequence_id": sequence_id,
            "sequence_revision": updated_revision,
            "plan_revision": new_revision,
            "plan_sha256": plan_sha,
            "source_snapshot_sha256": source_snapshot,
            "unchanged": False,
            "plan": copy.deepcopy(stored_plan),
            "versions": [_public_version(item) for item in new_versions],
            "needs_confirmation": result["needs_confirmation"],
            "utterance_inventory_status": result["utterance_inventory_status"],
            "unconfirmed_utterances": result["unconfirmed_utterances"],
        }

    async def save_source_snapshot(
        self,
        sequence_id: str,
        source_document: Any,
        *,
        sequence_revision: int | None,
    ) -> dict[str, Any]:
        """計画がまだ無い段階でも、入力原稿 snapshot を durable に保存する。

        本文は payload store (既存 CAS) へ分離保存し、Sequence provenance
        には参照と版・SHA だけを置く。保存は Sequence revision の CAS を
        使い、同じ内容の再保存は版を増やさず同じ結果を返す。返却する
        handle (snapshot_id / snapshot_revision / snapshot_sha256) で、
        後続の工程が再起動後も同じ版を解決できる。snapshot_sha256 は最初に
        保存した本文へ固定され、同じ SHA を異なる本文で再保存しようとすると
        競合 (source_snapshot_sha_conflict) になる。
        """
        await self._require_write()
        self._require_durable_cas()
        errors = _validate_source_document(source_document)
        if errors:
            raise DrawingPlanError(
                "原稿 snapshot の検証に失敗しました",
                errors=errors,
                needs_confirmation=[],
            )
        sequence = await _maybe(self.sequence_service.get(sequence_id))
        if sequence is None:
            raise SequenceNotFound(f"sequence not found: {sequence_id}")
        current_revision = sequence.revision if hasattr(sequence, "revision") else sequence.get("revision")
        if sequence_revision is None or sequence_revision != current_revision:
            conflict = SequenceConflict("sequence changed; reload before saving")
            conflict.code = "sequence_revision_conflict"
            raise conflict
        provenance = sequence.provenance if hasattr(sequence, "provenance") else sequence.get("provenance", {})
        current, versions = _parse_envelope((provenance or {}).get(_SOURCE_PROVENANCE_KEY))
        snapshot_sha = source_document.get("snapshot_sha256")
        payload_checksum, _payload_size = _payload_checksum(source_document)
        # snapshot_sha256 は最初に保存した本文へ固定する。同じ SHA を異なる
        # 本文へ再束縛する保存は、CAS へ書く前に競合として拒否する。
        bound = _bound_snapshot_checksums(
            provenance if isinstance(provenance, Mapping) else {},
            snapshot_sha,
        )
        if bound and payload_checksum not in bound:
            raise _snapshot_sha_conflict()
        # 同 SHA・同内容の再送は既存版を再利用し、版も CAS 書込も増やさない。
        for entry in [current, *versions]:
            if (
                isinstance(entry, Mapping)
                and entry.get("snapshot_sha256") == snapshot_sha
                and (entry.get("payload") or {}).get("checksum") == payload_checksum
            ):
                return self._source_snapshot_result(
                    sequence_id,
                    entry,
                    sequence_revision=current_revision,
                    unchanged=True,
                )
        # CAS 公開前から Sequence commit まで payload を publication marker
        # で GC から保護する。put の前に marker を作り、update の成功・
        # 失敗が確定してから解放する。
        with self.payload_store.publishing(source_document):
            payload_ref = self.payload_store.put(source_document)
            new_revision = (current.get("revision") or 0) + 1 if current is not None else 1
            new_current = {
                "snapshot_id": f"dpsnap_{new_revision}",
                "revision": new_revision,
                "snapshot_sha256": source_document.get("snapshot_sha256"),
                "payload": payload_ref,
                "sequence_revision": current_revision + 1,
                "updated_at": _now_iso(),
            }
            new_versions = [*versions, current] if current is not None else []
            new_envelope = {
                "schema": _SOURCE_SCHEMA,
                "current": new_current,
                "versions": new_versions,
            }
            updated = await _maybe(
                self.sequence_service.update(
                    sequence_id,
                    {
                        "provenance": {_SOURCE_PROVENANCE_KEY: new_envelope},
                        "revision": sequence_revision,
                    },
                )
            )
        updated_revision = updated.revision if hasattr(updated, "revision") else updated.get("revision")
        return self._source_snapshot_result(
            sequence_id,
            new_current,
            sequence_revision=updated_revision,
            unchanged=False,
        )

    async def get_source_snapshot(
        self,
        sequence_id: str,
        *,
        snapshot_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        """保存済みの原稿 snapshot を版・SHA付きで返す。未保存なら None。

        ``snapshot_sha256`` を指定した場合は、その版の snapshot を返す
        (過去版も保持している)。現在の計画の有無とは独立に解決できる。
        """
        sequence = await _maybe(self.sequence_service.get(sequence_id))
        if sequence is None:
            raise SequenceNotFound(f"sequence not found: {sequence_id}")
        provenance = sequence.provenance if hasattr(sequence, "provenance") else sequence.get("provenance", {})
        current, versions = _parse_envelope((provenance or {}).get(_SOURCE_PROVENANCE_KEY))
        if current is None:
            return None
        entry = current
        if snapshot_sha256 is not None and current.get("snapshot_sha256") != snapshot_sha256:
            entry = next(
                (
                    item
                    for item in versions
                    if item.get("snapshot_sha256") == snapshot_sha256
                ),
                None,
            )
            if entry is None:
                return None
        sequence_revision = sequence.revision if hasattr(sequence, "revision") else sequence.get("revision")
        result = self._source_snapshot_result(
            sequence_id,
            entry,
            sequence_revision=sequence_revision,
            unchanged=False,
        )
        document = self.payload_store.get(entry.get("payload"))
        # 解決した本文が、指定された snapshot handle の本文そのものであること
        # を明示検証する。参照先 payload の差し替えはここで検出する。
        if document.get("snapshot_sha256") != entry.get("snapshot_sha256"):
            raise SequenceError("保存済み原稿 snapshot の SHA が一致しません")
        if _validate_source_document(document):
            raise SequenceError("保存済み原稿 snapshot の本文が検証を通過しません")
        result["source_document"] = document
        return result

    @staticmethod
    def _source_snapshot_result(
        sequence_id: str,
        entry: Mapping[str, Any],
        *,
        sequence_revision: Any,
        unchanged: bool,
    ) -> dict[str, Any]:
        payload = entry.get("payload") or {}
        return {
            "sequence_id": sequence_id,
            "sequence_revision": sequence_revision,
            "snapshot_id": entry.get("snapshot_id"),
            "snapshot_revision": entry.get("revision"),
            "snapshot_sha256": entry.get("snapshot_sha256"),
            "payload_checksum": payload.get("checksum"),
            "payload_byte_size": payload.get("byte_size"),
            "unchanged": unchanged,
            "updated_at": entry.get("updated_at"),
        }
