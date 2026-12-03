"""短い原稿から drawing_plan.v1 を生成するLLM接続（PromptStore経由）。

73の既存 ``storyboard_planner.PromptStoreStoryboardProvider`` と同じ構成を
再利用する。scoped ``PromptRequest`` → ``create_job`` → durable job →
保存済み ``PromptDraft`` / ``Revision`` を辿り、既存Assistantの
positive文字列に包まれた drawing_plan.v1 のJSONを読み取る。native tool
calling やJSON専用Providerは必須にしない。

- 入力は Sequence ID / revision、既存 ``manuscript_source.v1`` または73単独で
  入力した本文から作った ``manuscript_source.v1``、対象 ``source_ranges``、
  選択した人物のID・説明・素材ID / revision、mode、render_method、
  dialogue_policy、利用者の演出指示、選択した文章Provider / model、
  安定した操作キー。73単独入力に API / DB は必須にしない。
- 画像Providerの選択と文章Providerは別に保持する。画像生成へは送らない。
- 原稿全文は保存側が保持し、LLMへは ``select_manuscript_ranges`` の正確な
  対象本文と必要資料だけを渡す。2000文字抜粋やsummaryへの勝手な置換、
  黙っての切り捨てはしない。文脈予算超過は範囲 / chunk単位への分割案と
  具体的な未処理範囲を返して止める。
- 日本語の改行・コードポイント offset とSHAはサーバーが保持し、モデルが
  返す ``source_document`` を正本へ上書きしない。計画 revision / SHA は
  サーバーが採用時に付ける。
- 返信は既存 ``validate_drawing_plan`` で枠組みエラーと要確認事項を分離
  する。話者不明は null のままにし、引用・内心・発話一部を扱い、モデルの
  自己申告だけで全発話確認済みとはしない。
- 修復は最大1回。失敗した返信と理由は編集・再実行可能に残し、元の保存
  計画・採用画像は保護する。計画候補の正式計画への採用は明示の別操作
  であり、このモジュールは Sequence へ保存しない。
- 再送時は同じ PromptJob / 計画候補を再利用し、モデル変更・本文版変更・
  操作キーと内容の不一致を検出する。送信結果不明や処理中のjobへ無条件
  再送しない。外部送信承認、timeout、費用上限は既存PromptStoreの契約を
  そのまま守る。
- 初回入力の原稿は PromptJob 作成前に DrawingPlanService.save_source_snapshot
  で durable に保存し、新しい sequence_revision で継続する。保存に失敗
  すれば PromptJob は作らない。pending / restart / recovery_job_id は
  job に pin された snapshot SHA の版を読み、latest へ置換しない。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .drawing_plan import SCHEMA as DRAWING_PLAN_SCHEMA
from .drawing_plan import DrawingPlanError, validate_drawing_plan
from .manuscript_source import (
    SCHEMA as MANUSCRIPT_SCHEMA,
)
from .manuscript_source import (
    ManuscriptError,
    chunk_manuscript,
    select_manuscript_ranges,
)
from .scenario import extract_json_object
from .sequence import SequenceConflict, SequenceError, SequenceNotFound
from .storyboard_planner import _repair_stray_closers
from .storyboard_prompt_contract import (
    DRAWING_PLAN_REQUEST_PHRASE,
    STORYBOARD_PROMPT_MAX_BYTES,
    output_language_instruction,
    storyboard_prompt_too_large,
)

DRAWING_PLAN_PLANNER_CONTRACT_VERSION = "drawing-plan-planner.v1"
DRAWING_PLAN_PLAN_REPAIR_SUFFIX = "-plan-repair"
MAX_DIRECTION_LENGTH = 2_000
MAX_TITLE_LENGTH = 200
MAX_CHARACTERS = 32
MAX_SOURCE_RANGES = 64
MAX_ID_LENGTH = 200
_MAX_REPAIR_ERRORS = 20
_PROMPT_SAFETY_MARGIN_BYTES = 512

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_PLAN_REPAIR_MARKER_RE = re.compile(
    r"drawing_plan_id=(?P<drawing_plan_id>[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}) "
    r"sequence_revision=(?P<sequence_revision>\d+) "
    r"source_snapshot_sha256=(?P<source_snapshot_sha256>[0-9a-f]{64})"
)

# drawing_plan.v1 の最上位キー。モデルが足した未知フィールドだけを外す。
_KNOWN_PLAN_KEYS = frozenset(
    {
        "schema",
        "plan_id",
        "revision",
        "sha256",
        "title",
        "mode",
        "render_method",
        "dialogue_policy",
        "source_document",
        "source_ranges",
        "characters",
        "utterances",
        "pages",
        "adaptation_decisions",
        "utterance_inventory_status",
        "unconfirmed_utterances",
    }
)
_SERVER_PLAN_KEYS = frozenset({"revision", "sha256", "updated_at", "saved_at"})


class DrawingPlanPlannerError(SequenceError):
    """計画生成の想定内の失敗。呼び出し元へ本文を含めず返す。"""


class DrawingPlanPlanningPending(DrawingPlanPlannerError):
    """durable PromptStore job がまだ処理中である。

    ``sequence_revision`` / ``source_snapshot_sha256`` は、job 作成前に
    確定した保存 handle（保存で進んだ revision と snapshot SHA）で、
    呼び出し元が pending 応答へ載せて UI の復旧へ使える。未確定の場合は
    None のままで、job_id だけが handle になる。
    """

    def __init__(
        self,
        job_id: str,
        *,
        sequence_revision: int | None = None,
        source_snapshot_sha256: str | None = None,
    ) -> None:
        super().__init__("Drawing plan planning is pending")
        self.job_id = job_id
        self.sequence_revision = sequence_revision
        self.source_snapshot_sha256 = source_snapshot_sha256


class DrawingPlanPlannerValidationError(DrawingPlanPlannerError):
    """Assistant の出力が計画境界を越えられない。"""

    def __init__(self, message: str, *, issues: Sequence[Mapping[str, Any]] = ()) -> None:
        super().__init__(message)
        self.issues = tuple(dict(issue) for issue in issues)
        self.code = "invalid_drawing_plan_proposal"


class DrawingPlanPlannerUnavailable(DrawingPlanPlannerError):
    """PromptStore / Assistant が利用できない。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = "drawing_plan_planner_unavailable"
        self.retryable = True


class DrawingPlanPlannerScopeError(DrawingPlanPlannerError):
    """対象本文が文脈予算に収まらない。具体的な未処理範囲を返す。"""

    def __init__(
        self,
        message: str,
        *,
        unprocessed_ranges: Sequence[Mapping[str, Any]] = (),
        suggested_chunks: Sequence[Mapping[str, Any]] = (),
        selection_chars: int = 0,
        budget_bytes: int = STORYBOARD_PROMPT_MAX_BYTES,
    ) -> None:
        super().__init__(message)
        self.code = "drawing_plan_scope_too_large"
        self.unprocessed_ranges = [dict(item) for item in unprocessed_ranges]
        self.suggested_chunks = [dict(item) for item in suggested_chunks]
        self.selection_chars = int(selection_chars)
        self.budget_bytes = int(budget_bytes)


class DrawingPlanPlannerNotFound(DrawingPlanPlannerError):
    """保存済みの計画・原稿が見つからない。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = "drawing_plan_not_found"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _text(value: Any, label: str, limit: int, *, required: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    normalized = value.strip()
    if required and not normalized:
        raise ValueError(f"{label} is required")
    if len(normalized) > limit:
        raise ValueError(f"{label} is too long")
    return normalized


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    return {}


def _object_value(value: Any, *names: str, default: Any = None) -> Any:
    """型付き PromptStore レコードまたは fake の mapping から読む。"""

    source = _mapping(value)
    for name in names:
        if name in source:
            return source[name]
        try:
            found = getattr(value, name)
        except AttributeError:
            continue
        if found is not None:
            return found
    return default


class DrawingPlanPlannerMaterialRef(BaseModel):
    """人物に結び付ける素材の ID / revision（server が固定した pin）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    revision: int | str = Field()

    @field_validator("revision")
    @classmethod
    def valid_revision(cls, value: int | str) -> int | str:
        if isinstance(value, bool):
            raise ValueError("material revision must be an integer or a non-empty string")
        if isinstance(value, int):
            if value < 1:
                raise ValueError("material revision must be at least 1")
            return value
        if isinstance(value, str) and value.strip():
            return value.strip()
        raise ValueError("material revision must be an integer or a non-empty string")

    @model_validator(mode="before")
    @classmethod
    def accept_aliases(cls, values: Any) -> Any:
        if isinstance(values, Mapping):
            values = dict(values)
            if "materialId" in values and "id" not in values:
                values["id"] = values["materialId"]
            values.pop("materialId", None)
        return values


class DrawingPlanPlannerCharacter(BaseModel):
    """選択した人物の ID・説明・素材 pin。prompt 本文は含めない。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    name: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    appearance: str = Field(default="", max_length=2_000)
    material_refs: tuple[DrawingPlanPlannerMaterialRef, ...] = Field(default=(), max_length=16)

    @model_validator(mode="before")
    @classmethod
    def accept_aliases(cls, values: Any) -> Any:
        if isinstance(values, Mapping):
            values = dict(values)
            if "materialRefs" in values and "material_refs" not in values:
                values["material_refs"] = values["materialRefs"]
            values.pop("materialRefs", None)
        return values


class DrawingPlanSourceRange(BaseModel):
    """対象の原文範囲。offset は Unicodeコードポイント単位。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text_sha256: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def ordered_range(self) -> DrawingPlanSourceRange:
        if self.end < self.start:
            raise ValueError("source range end must not be before start")
        return self

    @model_validator(mode="before")
    @classmethod
    def accept_aliases(cls, values: Any) -> Any:
        if isinstance(values, Mapping):
            values = dict(values)
            if "episodeId" in values and "episode_id" not in values:
                values["episode_id"] = values["episodeId"]
            if "textSha256" in values and "text_sha256" not in values:
                values["text_sha256"] = values["textSha256"]
            values.pop("episodeId", None)
            values.pop("textSha256", None)
        return values


class DrawingPlanPlannerRequest(BaseModel):
    """作画計画の LLM 生成依頼。原稿全文は source_document が保持する。"""

    model_config = ConfigDict(extra="forbid")

    sequence_id: str = Field(min_length=1, max_length=MAX_ID_LENGTH)
    sequence_revision: int | None = Field(default=None, ge=1)
    source_document: dict[str, Any] = Field()
    source_ranges: tuple[DrawingPlanSourceRange, ...] = Field(
        min_length=1, max_length=MAX_SOURCE_RANGES
    )
    characters: tuple[DrawingPlanPlannerCharacter, ...] = Field(
        default=(), max_length=MAX_CHARACTERS
    )
    mode: Literal["manga", "illustration"] = "manga"
    render_method: Literal["page_direct", "individual_panels"] = "page_direct"
    dialogue_policy: Literal["faithful", "preserve_all"] = "faithful"
    direction: str = Field(default="", max_length=MAX_DIRECTION_LENGTH)
    provider_id: str | None = Field(default=None, max_length=64)
    model_id: str | None = Field(default=None, max_length=128)
    operation_idempotency_key: str | None = Field(default=None, max_length=200)
    external_egress_approved: bool = False
    max_cost_micros: int | None = Field(default=None, ge=1, le=1_000_000_000)
    reasoning_effort: str | None = Field(default=None, min_length=3, max_length=8)
    plan_id: str | None = Field(default=None, max_length=MAX_ID_LENGTH)
    title: str | None = Field(default=None, max_length=MAX_TITLE_LENGTH)

    @model_validator(mode="before")
    @classmethod
    def accept_aliases(cls, values: Any) -> Any:
        if isinstance(values, Mapping):
            values = dict(values)
            aliases = {
                "sequenceId": "sequence_id",
                "sequenceRevision": "sequence_revision",
                "sourceDocument": "source_document",
                "sourceRanges": "source_ranges",
                "renderMethod": "render_method",
                "dialoguePolicy": "dialogue_policy",
                "providerId": "provider_id",
                "modelId": "model_id",
                "operationIdempotencyKey": "operation_idempotency_key",
                "externalEgressApproved": "external_egress_approved",
                "maxCostMicros": "max_cost_micros",
                "reasoningEffort": "reasoning_effort",
                "planId": "plan_id",
            }
            for source, target in aliases.items():
                if source in values and target not in values:
                    values[target] = values[source]
                values.pop(source, None)
        return values

    @field_validator("reasoning_effort")
    @classmethod
    def valid_reasoning_effort(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-z]+", value):
            raise ValueError("reasoning_effort must be a bounded server-owned value")
        return value

    @field_validator("sequence_id")
    @classmethod
    def valid_sequence_id(cls, value: str) -> str:
        return _text(value, "request.sequence_id", MAX_ID_LENGTH, required=True)

    @field_validator("direction")
    @classmethod
    def bounded_direction(cls, value: str) -> str:
        return _text(value, "request.direction", MAX_DIRECTION_LENGTH)

    @field_validator("provider_id", "model_id")
    @classmethod
    def bounded_selection_text(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        limit = 64 if info.field_name == "provider_id" else 128
        normalized = _text(value, f"request.{info.field_name}", limit)
        return normalized if info.field_name == "provider_id" else normalized or None

    @model_validator(mode="after")
    def provider_model_pair(self) -> DrawingPlanPlannerRequest:
        if bool(self.provider_id) != bool(self.model_id):
            raise ValueError("request.provider_id and request.model_id must be supplied together")
        return self

    @model_validator(mode="after")
    def unique_character_ids(self) -> DrawingPlanPlannerRequest:
        ids = [character.id for character in self.characters]
        if len(set(ids)) != len(ids):
            raise ValueError("request.characters must have unique ids")
        return self


def _parse_drawing_plan_json(raw_text: str) -> dict[str, Any]:
    """LLMの文字列から drawing_plan.v1 のJSONを読む（think除去・fence対応）。"""

    text = str(raw_text or "")
    text = _THINK_BLOCK_RE.sub("", text)
    open_match = _THINK_OPEN_RE.search(text)
    if open_match is not None:
        brace = text.find("{", open_match.start())
        near_start = not text[: open_match.start()].strip()
        if brace >= 0 and near_start:
            text = text[brace:]
    try:
        return extract_json_object(text)
    except ValueError as exc:
        start, end = text.find("{"), text.rfind("}")
        repaired = _repair_stray_closers(text[start : end + 1]) if 0 <= start < end else None
        if repaired is not None:
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
        raise DrawingPlanPlannerValidationError(
            "Assistant returned malformed drawing plan JSON"
        ) from exc


def _planning_request_id(digest_payload: Mapping[str, Any]) -> str:
    return (
        "drawing-plan-"
        + hashlib.sha256(_canonical_json(digest_payload).encode("utf-8")).hexdigest()[:48]
    )


def _plan_id_for(planning_request_id: str) -> str:
    return "dp_" + hashlib.sha256(str(planning_request_id).encode("utf-8")).hexdigest()[:32]


def _plan_repair_marker(plan_id: str, sequence_revision: int, source_snapshot_sha256: str) -> str:
    return (
        f"drawing_plan_id={plan_id} "
        f"sequence_revision={sequence_revision} "
        f"source_snapshot_sha256={source_snapshot_sha256}"
    )


def _parse_plan_repair_marker(text: str) -> tuple[str, int, str] | None:
    # 指示文などに同形の文字列が混ざっても、末尾に置いた本物のmarkerを採る。
    matches = list(_PLAN_REPAIR_MARKER_RE.finditer(str(text or "")))
    if not matches:
        return None
    match = matches[-1]
    return (
        match.group("drawing_plan_id"),
        int(match.group("sequence_revision")),
        match.group("source_snapshot_sha256"),
    )


def _ranges_digest(ranges: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(
        _canonical_json([dict(item) for item in ranges]).encode("utf-8")
    ).hexdigest()


def _characters_digest(characters: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(
        _canonical_json([dict(item) for item in characters]).encode("utf-8")
    ).hexdigest()


def _drop_unknown_top_level_fields(result: dict[str, Any]) -> dict[str, Any]:
    """LLMが計画の最上位に足した未知フィールドだけを外す。"""

    extras = sorted(set(result) - _KNOWN_PLAN_KEYS)
    if not extras:
        return result
    names = sorted(
        name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,40}", name) else "[redacted]"
        for name in extras
    )
    logging.getLogger(__name__).warning(
        "drawing plan planner dropped unknown top-level plan fields: count=%s names=%s",
        len(names),
        ",".join(names),
    )
    return {key: value for key, value in result.items() if key not in extras}


def _prompt_too_large(text: str) -> bool:
    return storyboard_prompt_too_large(text) or len(str(text)) > 16_000


def _plan_shape() -> dict[str, Any]:
    """モデルへ渡す drawing_plan.v1 の形（値ではなく型・必須キーだけ）。"""

    range_shape = {"episode_id": "string", "start": 0, "end": 0, "text_sha256": "string"}
    return {
        "schema": "drawing_plan.v1",
        "plan_id": "string",
        "title": "string",
        "mode": "manga | illustration",
        "render_method": "page_direct | individual_panels",
        "dialogue_policy": "faithful | preserve_all",
        "source_ranges": [range_shape],
        "characters": [
            {
                "id": "string",
                "name": "string",
                "appearance": "string",
                "material_refs": [{"id": "string", "revision": "integer | string"}],
            }
        ],
        "utterances": [
            {
                "id": "string",
                "source_ranges": [range_shape],
                "kind": "spoken | inner | quotation | unknown",
                "speaker_character_id": "string | null",
            }
        ],
        "pages": [
            {
                "id": "string",
                "ordinal": 1,
                "reading_direction": "rtl",
                "layout": "string",
                "panels": [
                    {
                        "id": "string",
                        "reading_order": 1,
                        "purpose": "string",
                        "instant": "string",
                        "composition": "string",
                        "source_ranges": [range_shape],
                        "appearances": [
                            {
                                "id": "string",
                                "character_id": "string",
                                "action": "string",
                                "expression": "string",
                                "clothing": "string",
                                "props": "string",
                                "placement": "string",
                                "source_ranges": [range_shape],
                            }
                        ],
                        "dialogues": [
                            {
                                "id": "string",
                                "text": "string",
                                "kind": "spoken | inner | quotation | unknown",
                                "speaker_character_id": "string | null",
                                "utterance_spans": [
                                    {"utterance_id": "string", "start": 0, "end": 0}
                                ],
                                "placement": "string",
                            }
                        ],
                    }
                ],
            }
        ],
        "adaptation_decisions": [
            {
                "id": "string",
                "action": "preserve | shorten | merge | omit | addition",
                "source_ranges": [range_shape],
                "utterance_ids": ["string"],
                "target_ids": ["string"],
                "reason": "string",
            }
        ],
        "utterance_inventory_status": "partial | confirmed",
        "unconfirmed_utterances": [{"utterance_id": "string", "reason": "string"}],
    }


async def load_pinned_source_document(
    drawing_plan_service: Any, sequence_id: str
) -> dict[str, Any]:
    """保存済み計画の source_document を公開契約だけで読む。直接保存はしない。"""

    get_plan = getattr(drawing_plan_service, "get_drawing_plan", None)
    if not callable(get_plan):
        raise DrawingPlanPlannerUnavailable("Drawing plan persistence is not configured")
    saved = get_plan(sequence_id)
    saved = await saved if inspect.isawaitable(saved) else saved
    if saved is None:
        raise DrawingPlanPlannerNotFound(
            "Drawing plan source is not saved for this sequence; supply source_document"
        )
    plan = _mapping(saved.get("plan")) if isinstance(saved, Mapping) else {}
    document = plan.get("source_document")
    if not isinstance(document, Mapping) or not document:
        raise DrawingPlanPlannerNotFound("Saved drawing plan has no source document")
    return dict(document)


def drawing_plan_job_sequence_id(job: Any) -> str | None:
    """job に pin された作画計画の sequence_id を返す。対象外は None。

    保存された PromptRequest の purpose が image_prompt で、本文 2 行目
    以降の先頭 JSON の contract_version が drawing-plan-planner.v1 の
    ものだけを作画計画 job と認める。repair job は末尾に marker が付く
    が、raw_decode が後置データを無視するため同じ経路で読める。任意の
    PromptJob（他 purpose・他 contract・解析不能）は None を返す。
    """

    stored_request = _object_value(job, "request")
    if stored_request is None:
        return None
    purpose = _object_value(stored_request, "purpose")
    if purpose is not None and purpose != "image_prompt":
        return None
    stored_text = str(_object_value(stored_request, "request") or "")
    if not stored_text.startswith(DRAWING_PLAN_REQUEST_PHRASE):
        return None
    try:
        payload_text = stored_text.split("\n", 1)[1]
        payload, _end = json.JSONDecoder().raw_decode(payload_text)
    except (TypeError, ValueError, IndexError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    if payload.get("contract_version") != DRAWING_PLAN_PLANNER_CONTRACT_VERSION:
        return None
    sequence_id = payload.get("sequence_id")
    return sequence_id if isinstance(sequence_id, str) and sequence_id else None


def _align_existing_unconfirmed_spans(plan: dict[str, Any], document: Mapping[str, Any]) -> None:
    """Align only a unique literal match already marked unconfirmed."""
    utterances = plan.get("utterances")
    unconfirmed = plan.get("unconfirmed_utterances")
    pages = plan.get("pages")
    if not isinstance(utterances, list) or not isinstance(unconfirmed, list) or not isinstance(pages, list):
        return
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get("panels"), list):
            continue
        for panel in page["panels"]:
            if not isinstance(panel, dict) or not isinstance(panel.get("dialogues"), list):
                continue
            for dialogue in panel["dialogues"]:
                if not isinstance(dialogue, dict):
                    continue
                text, spans, dialogue_id = dialogue.get("text"), dialogue.get("utterance_spans"), dialogue.get("id")
                if not isinstance(text, str) or not text or not isinstance(dialogue_id, str) or not dialogue_id:
                    continue
                if not isinstance(spans, list) or len(spans) != 1 or not isinstance(spans[0], dict):
                    continue
                span = spans[0]
                uid, start, end = span.get("utterance_id"), span.get("start"), span.get("end")
                if not isinstance(uid, str) or not uid or type(start) is not int or type(end) is not int:
                    continue
                found = [u for u in utterances if isinstance(u, dict) and u.get("id") == uid]
                entries = [u for u in unconfirmed if isinstance(u, dict) and u.get("utterance_id") == uid]
                if len(found) != 1 or len(entries) != 1 or not isinstance(entries[0].get("reason"), str):
                    continue
                ranges = found[0].get("source_ranges")
                if not isinstance(ranges, list) or len(ranges) != 1:
                    continue
                try:
                    selection = select_manuscript_ranges(document, ranges).get("selections") or []
                except (ManuscriptError, TypeError, ValueError, KeyError):
                    continue
                if len(selection) != 1 or not isinstance(selection[0].get("text"), str):
                    continue
                source = selection[0]["text"]
                if not 0 <= start < end <= len(source) or source[start:end] == text:
                    continue
                pos = source.find(text)
                if pos < 0 or source.find(text, pos + 1) != -1:
                    continue
                note = f" [span alignment {dialogue_id}: {start}..{end} -> {pos}..{pos + len(text)}; exact match]"
                reason = entries[0]["reason"]
                if len(reason) + len(note) > 16000:
                    continue
                span["start"], span["end"] = pos, pos + len(text)
                entries[0]["reason"] = reason + note


class PromptStoreDrawingPlanProvider:
    """既存の server-owned PromptStore を作画計画の生成へ橋渡しする。

    planner は provider endpoint へ直接話さない。PromptStore が catalog
    解決・版付き資産・provider policy・durable job の fencing・型付き
    Assistant revision を担い、この adapter は完成した構造化出力を
    drawing_plan.v1 へ投影するだけである。画像生成へは送らない。
    drawing_plan_service を渡すと、初回入力の原稿 snapshot を PromptJob
    作成前に保存し、新しい sequence_revision で継続する。
    """

    def __init__(
        self,
        prompt_store: Any,
        *,
        scope: Any = None,
        wait_seconds: float = 330.0,
        poll_seconds: float = 0.25,
        legacy_fake_fallback: bool | None = None,
        recovery_job_id: str | None = None,
        drawing_plan_service: Any | None = None,
        on_job_created: Callable[[str], Any] | None = None,
        overall_deadline: datetime | None = None,
    ) -> None:
        self.prompt_store = prompt_store
        self.drawing_plan_service = drawing_plan_service
        self.scope = scope
        self.recovery_job_id = recovery_job_id
        self.on_job_created = on_job_created
        self.overall_deadline = overall_deadline
        if wait_seconds <= 0 or wait_seconds > 900 or poll_seconds <= 0 or poll_seconds > 5:
            raise ValueError("PromptStore drawing plan wait settings are outside the safe range")
        self.wait_seconds = float(wait_seconds)
        self.poll_seconds = float(poll_seconds)
        if legacy_fake_fallback is None:
            legacy_fake_fallback = bool(
                getattr(prompt_store, "is_fake", False)
                or getattr(prompt_store, "legacy_drawing_plan_fake_fallback", False)
            )
            if not legacy_fake_fallback:
                try:
                    from .llm import InMemoryPromptStore
                except ImportError:  # pragma: no cover - source-tree invocation
                    InMemoryPromptStore = None  # type: ignore[assignment]
                # 正確な型で判定する。PostgreSQL adapter が in-memory 実装を
                # 継承していても本番の永続境界であり、fake provider の
                # fallback を暗黙に引き継がせない。
                legacy_fake_fallback = (
                    InMemoryPromptStore is not None and type(prompt_store) is InMemoryPromptStore
                )
        self.legacy_fake_fallback = bool(legacy_fake_fallback)

    @staticmethod
    def _prompt_store_unavailable(
        message: str, exc: Exception | None = None
    ) -> DrawingPlanPlannerError:
        error = DrawingPlanPlannerUnavailable(message)
        error.code = "drawing_plan_planner_unavailable"
        error.retryable = True
        if exc is not None:
            error.__cause__ = exc
        return error

    @staticmethod
    def _pinned_snapshot_from_job(job: Any) -> tuple[str | None, int | None]:
        """保存済み job に pin された snapshot SHA と sequence_revision を読む。"""

        stored_request = _object_value(job, "request")
        stored_key = str(_object_value(stored_request, "idempotency_key") or "")
        stored_text = str(_object_value(stored_request, "request") or "")
        if stored_key.endswith(DRAWING_PLAN_PLAN_REPAIR_SUFFIX):
            marker = _parse_plan_repair_marker(stored_text)
            if marker is None:
                return None, None
            _marker_plan_id, marker_revision, marker_digest = marker
            return marker_digest, marker_revision
        try:
            stored_payload = json.loads(stored_text.split("\n", 1)[1])
        except (TypeError, ValueError, KeyError, IndexError, json.JSONDecodeError):
            return None, None
        snapshot_sha = stored_payload.get("source_snapshot_sha256")
        revision = stored_payload.get("sequence_revision")
        return (
            str(snapshot_sha) if isinstance(snapshot_sha, str) and snapshot_sha else None,
            int(revision) if isinstance(revision, int) else None,
        )

    async def load_recovery_source_document(self, sequence_id: str) -> dict[str, Any]:
        """復旧対象 job に pin された snapshot SHA の原稿を保存側から読む。

        最新版への置換はしない。pin が無い job・未保存の snapshot は
        復旧できないため、再送せず失敗として返す。
        """
        if self.recovery_job_id is None:
            raise DrawingPlanPlannerValidationError(
                "Drawing plan planning recovery job is not specified"
            )
        if self.drawing_plan_service is None:
            raise self._prompt_store_unavailable(
                "Drawing plan source snapshot persistence is not configured"
            )
        getter = getattr(self.prompt_store, "get_job", None)
        if not callable(getter):
            raise self._prompt_store_unavailable(
                "PromptStore drawing plan job status is unavailable"
            )
        try:
            job = getter(self.scope, self.recovery_job_id)
            job = await job if inspect.isawaitable(job) else job
        except DrawingPlanPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable(
                "PromptStore drawing plan job is unavailable", exc
            ) from exc
        if job is None:
            raise DrawingPlanPlannerNotFound("Drawing plan recovery job is not found")
        pinned_sha, _pinned_revision = self._pinned_snapshot_from_job(job)
        if not pinned_sha:
            raise DrawingPlanPlannerValidationError(
                "Drawing plan planning recovery job does not match"
            )
        get_snapshot = getattr(self.drawing_plan_service, "get_source_snapshot", None)
        if not callable(get_snapshot):
            raise self._prompt_store_unavailable(
                "Drawing plan source snapshot persistence is not configured"
            )
        try:
            saved = get_snapshot(sequence_id, snapshot_sha256=pinned_sha)
            saved = await saved if inspect.isawaitable(saved) else saved
        except DrawingPlanPlannerError:
            raise
        except SequenceNotFound as exc:
            raise DrawingPlanPlannerNotFound(str(exc)) from exc
        except Exception as exc:
            raise self._prompt_store_unavailable(
                "Drawing plan source snapshot is unavailable", exc
            ) from exc
        if saved is None:
            raise DrawingPlanPlannerNotFound(
                "Drawing plan source snapshot is not saved for this recovery job"
            )
        document = saved.get("source_document") if isinstance(saved, Mapping) else None
        if not isinstance(document, Mapping) or not document:
            raise DrawingPlanPlannerNotFound(
                "Drawing plan source snapshot is not saved for this recovery job"
            )
        return dict(document)

    async def _save_source_snapshot(
        self, request: DrawingPlanPlannerRequest
    ) -> dict[str, Any] | None:
        """初回入力の原稿を PromptJob 作成前に保存する。保存失敗時は job を作らない。"""

        service = self.drawing_plan_service
        if service is None:
            return None
        if request.sequence_revision is None:
            raise DrawingPlanPlannerValidationError(
                "Drawing plan sequence_revision is required to save the source snapshot"
            )
        save = getattr(service, "save_source_snapshot", None)
        if not callable(save):
            raise self._prompt_store_unavailable(
                "Drawing plan source snapshot persistence is not configured"
            )
        try:
            saved = save(
                request.sequence_id,
                request.source_document,
                sequence_revision=request.sequence_revision,
            )
            saved = await saved if inspect.isawaitable(saved) else saved
        except DrawingPlanError as exc:
            raise DrawingPlanPlannerValidationError(str(exc), issues=exc.errors) from exc
        except SequenceNotFound as exc:
            raise DrawingPlanPlannerNotFound(str(exc)) from exc
        except SequenceConflict:
            raise
        except DrawingPlanPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable(
                "Drawing plan source snapshot could not be saved", exc
            ) from exc
        if not isinstance(saved, Mapping):
            raise self._prompt_store_unavailable(
                "Drawing plan source snapshot could not be saved"
            )
        return dict(saved)

    @staticmethod
    def _provider_rows(store: Any) -> list[Any]:
        registry = getattr(store, "providers", None)
        capabilities = getattr(registry, "capabilities", None)
        if not callable(capabilities):
            return []
        try:
            return list(capabilities())
        except Exception:
            return []

    @staticmethod
    def _aliases(row: Any) -> tuple[set[str], set[str]]:
        return (
            {
                str(value)
                for value in (
                    _object_value(row, "provider_id"),
                    _object_value(row, "public_provider_id"),
                )
                if value
            },
            {
                str(value)
                for value in (
                    _object_value(row, "model_id"),
                    _object_value(row, "public_model_id"),
                )
                if value
            },
        )

    def _select_provider(self, request: DrawingPlanPlannerRequest) -> tuple[str, str]:
        rows = [
            row
            for row in self._provider_rows(self.prompt_store)
            if _object_value(row, "enabled", default=True) is True
            and (
                self.legacy_fake_fallback
                or str(_object_value(row, "provider_kind", default="") or "") != "fake"
            )
            and (
                self.legacy_fake_fallback
                or str(_object_value(row, "provider_id", default="") or "") != "fake"
            )
        ]
        requested_provider = (
            request.provider_id
            if request.provider_id is not None
            else os.environ.get("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER", "")
        ).strip()
        requested_model = (
            request.model_id
            if request.model_id is not None
            else os.environ.get("GENERATION_STUDIO_ASSISTANT_LLM_MODEL", "")
        ).strip()
        if (request.provider_id is not None or request.model_id is not None) and (
            not requested_provider or not requested_model
        ):
            raise DrawingPlanPlannerError(
                "Drawing plan Assistant provider and model must be selected together"
            )
        if bool(requested_provider) != bool(requested_model):
            raise DrawingPlanPlannerError(
                "Drawing plan Assistant provider and model must be selected together"
            )

        if requested_provider and requested_model:
            for row in rows:
                providers, models = self._aliases(row)
                if requested_provider in providers and requested_model in models:
                    provider_id = str(_object_value(row, "provider_id", default="") or "").strip()
                    model_id = str(_object_value(row, "model_id", default="") or "").strip()
                    if provider_id and model_id:
                        return provider_id, model_id
            raise DrawingPlanPlannerError(
                "Drawing plan Assistant provider/model is not in the server-owned catalog"
            )

        # 呼び出し・環境の選択が無いときは server-owned catalog の順序を使う。
        # ローカル行を優先し、どれも利用できないときは最初の設定行を残して
        # PromptStore の readiness gate に権威ある unavailable を返させる。
        local = [
            row
            for row in rows
            if _object_value(row, "local_only", default=False) is True
            and _object_value(row, "status", default="available")
            in {"available", "ready", "configured", "unavailable"}
        ]
        selected = (
            next(iter(local), None)
            or next(
                (row for row in rows if _object_value(row, "default", default=False) is True), None
            )
            or next(iter(rows), None)
        )
        if selected is None:
            raise DrawingPlanPlannerError(
                "Drawing plan Assistant provider/model catalog is unavailable"
            )
        provider_id = str(_object_value(selected, "provider_id", default="") or "").strip()
        model_id = str(_object_value(selected, "model_id", default="") or "").strip()
        if not provider_id or not model_id:
            raise DrawingPlanPlannerError(
                "Drawing plan Assistant provider/model catalog is unavailable"
            )
        return provider_id, model_id

    def _prompt_payload(
        self,
        request: DrawingPlanPlannerRequest,
        *,
        plan_id: str,
        selections: Sequence[Mapping[str, Any]],
        provider_id: str,
        model_id: str,
    ) -> dict[str, Any]:
        document = request.source_document
        passages = document.get("passages") if isinstance(document, Mapping) else None
        episodes = [
            {"episode_id": passage.get("episode_id"), "text_sha256": passage.get("text_sha256")}
            for passage in (passages or [])
            if isinstance(passage, Mapping)
        ]
        return {
            "contract_version": DRAWING_PLAN_PLANNER_CONTRACT_VERSION,
            "sequence_id": request.sequence_id,
            "sequence_revision": request.sequence_revision,
            "plan_id": plan_id,
            "mode": request.mode,
            "render_method": request.render_method,
            "dialogue_policy": request.dialogue_policy,
            "direction": request.direction,
            "title": request.title,
            "source_snapshot_sha256": document.get("snapshot_sha256"),
            "source_episodes": episodes,
            "selections": [dict(item) for item in selections],
            "characters": [character.model_dump(mode="json") for character in request.characters],
            "plan_shape": _plan_shape(),
            "provider_id": provider_id,
            "model_id": model_id,
        }

    @staticmethod
    def _prompt_text(
        request: DrawingPlanPlannerRequest,
        payload: Mapping[str, Any],
    ) -> str:
        rules = (
            " Put the complete serialized drawing_plan.v1 JSON object in the Prompt Assistant "
            "output's positive string; do not replace it with an image prompt. The outer response "
            "must still use the Prompt Assistant's required positive/negative/notes/suggestions format. "
            "Inside positive, use schema 'drawing_plan.v1' and exactly the plan_id, mode, render_method, "
            "and dialogue_policy from the JSON below. source_ranges must be exactly the requested ranges "
            "(same episode_id, start, end, and text_sha256). Do NOT include source_document, revision, "
            "sha256, or updated_at; the server pins the saved manuscript and assigns the plan revision. "
            "Use only the given character ids; material_refs must use only the given id/revision pairs. "
            "Never invent a character, material, or episode id. "
            "utterances use kind spoken/inner/quotation/unknown; keep speaker_character_id null when the "
            "speaker is unknown. utterance_spans are codepoint offsets into the utterance's concatenated "
            "source text. When dialogue_policy is preserve_all, every dialogue text must equal the "
            "concatenated utterance spans it references. "
            "shorten/merge/omit/addition in adaptation_decisions always need a reason; addition is a "
            "proposal, not canon. Keep utterance_inventory_status partial and list unconfirmed utterances "
            "with reasons; never claim confirmed from this response alone. "
            "Do not summarize or truncate the selected text; use only the exact selections below."
        )
        return (
            f"{DRAWING_PLAN_REQUEST_PHRASE}. {rules.strip()}"
            + output_language_instruction(request.direction)
            + "\n"
            + _canonical_json(payload)
        )

    def _check_prompt_size(
        self,
        text: str,
        *,
        request: DrawingPlanPlannerRequest,
        document: Mapping[str, Any],
        selections: Sequence[Mapping[str, Any]],
    ) -> None:
        if not _prompt_too_large(text):
            return
        raise self._scope_error(request, document, selections)

    def _scope_error(
        self,
        request: DrawingPlanPlannerRequest,
        document: Mapping[str, Any],
        selections: Sequence[Mapping[str, Any]],
    ) -> DrawingPlanPlannerScopeError:
        """予算超過の範囲を具体的に返す。黙って切り捨てない。"""

        overhead = len(
            self._prompt_text(
                request,
                self._prompt_payload(
                    request,
                    plan_id=request.plan_id or "dp_probe",
                    selections=(),
                    provider_id="probe",
                    model_id="probe",
                ),
            ).encode("utf-8")
        )
        available = STORYBOARD_PROMPT_MAX_BYTES - overhead - _PROMPT_SAFETY_MARGIN_BYTES
        selection_chars = sum(len(str(item.get("text") or "")) for item in selections)
        unprocessed: list[dict[str, Any]] = []
        if available <= 0:
            unprocessed = [dict(item) for item in selections]
            chunks: list[dict[str, Any]] = []
        else:
            used = 0
            for item in selections:
                cost = len(_canonical_json(dict(item)).encode("utf-8"))
                if used + cost > available and used > 0:
                    unprocessed.append(
                        {
                            key: item[key]
                            for key in ("episode_id", "start", "end", "text_sha256")
                            if key in item
                        }
                    )
                    continue
                if used + cost > available:
                    unprocessed.append(
                        {
                            key: item[key]
                            for key in ("episode_id", "start", "end", "text_sha256")
                            if key in item
                        }
                    )
                    continue
                used += cost
            chunks = self._fitting_chunks(request, document, available)
        return DrawingPlanPlannerScopeError(
            "Drawing plan target text does not fit the Assistant context budget",
            unprocessed_ranges=unprocessed,
            suggested_chunks=chunks,
            selection_chars=selection_chars,
            budget_bytes=STORYBOARD_PROMPT_MAX_BYTES,
        )

    def _fitting_chunks(
        self,
        request: DrawingPlanPlannerRequest,
        document: Mapping[str, Any],
        available_bytes: int,
    ) -> list[dict[str, Any]]:
        """1 chunkずつ収まる最大の chunk 幅を探し、その範囲一覧を返す。"""

        max_chars = max(1, available_bytes)
        for _ in range(10):
            try:
                chunked = chunk_manuscript(document, max_chars)
            except ManuscriptError:
                return []
            ranges = [
                {key: item[key] for key in ("episode_id", "start", "end", "text_sha256")}
                for item in chunked.get("selections") or []
            ]
            # 依頼範囲と重なる chunk だけを提案する（文書全体の chunk ではない）。
            wanted = [(item.episode_id, item.start, item.end) for item in request.source_ranges]
            ranges = [
                item
                for item in ranges
                if any(
                    item["episode_id"] == episode_id and item["start"] < end and start < item["end"]
                    for episode_id, start, end in wanted
                )
            ]
            fits = True
            for item in chunked.get("selections") or []:
                probe = self._prompt_text(
                    request,
                    self._prompt_payload(
                        request,
                        plan_id=request.plan_id or "dp_probe",
                        selections=(item,),
                        provider_id="probe",
                        model_id="probe",
                    ),
                )
                if _prompt_too_large(probe):
                    fits = False
                    break
            if fits:
                return ranges
            max_chars //= 2
            if max_chars < 1:
                return []
        return []

    def _plan_repair_prompt(
        self,
        request: DrawingPlanPlannerRequest,
        *,
        plan_id: str,
        selections: Sequence[Mapping[str, Any]],
        provider_id: str,
        model_id: str,
        frozen_sequence_revision: int | None,
        errors: Sequence[Mapping[str, Any]],
    ) -> str:
        document = request.source_document
        snapshot_sha = str(document.get("snapshot_sha256") or "")
        marker = _plan_repair_marker(
            plan_id,
            frozen_sequence_revision if frozen_sequence_revision is not None else 0,
            snapshot_sha,
        )
        payload = self._prompt_payload(
            request,
            plan_id=plan_id,
            selections=selections,
            provider_id=provider_id,
            model_id=model_id,
        )
        bounded_errors = [
            {
                "code": str(item.get("code") or "invalid_drawing_plan"),
                "path": str(item.get("path") or ""),
                "message": str(item.get("message") or "")[:200],
            }
            for item in list(errors)[:_MAX_REPAIR_ERRORS]
        ]
        payload = {**payload, "previous_errors": bounded_errors}
        text = (
            f"{DRAWING_PLAN_REQUEST_PHRASE}. "
            "前回の drawing_plan.v1 は壊れたJSONか、枠組みエラーのある計画だった。"
            "positive の中の drawing_plan.v1 JSON を、上の previous_errors の指摘に沿って直す。"
            "括弧の対応を確認し、source_ranges・人物・素材の pin を変えず、source_document は含めない。"
            "notes や suggestions に計画を逃がさない。空の pages は不可。"
            f" plan_id={plan_id}."
            f"{output_language_instruction(request.direction)}\n"
            + _canonical_json(payload)
            + f"\n{marker}"
        )
        return text

    async def _notify_job_created(self, job: Any) -> None:
        if self.on_job_created is None:
            return
        saved = self.on_job_created(str(_object_value(job, "job_id")))
        if inspect.isawaitable(saved):
            await saved

    async def _enforce_planning_deadline(self, job: Any, *, recovering: bool) -> None:
        if self.overall_deadline is None or datetime.now(UTC) < self.overall_deadline:
            return
        completed_at = _object_value(job, "updated_at")
        if not (
            recovering
            and _object_value(job, "status") == "succeeded"
            and not _object_value(job, "cancel_requested", default=False)
            and isinstance(completed_at, datetime)
            and completed_at.tzinfo is not None
            and completed_at <= self.overall_deadline
        ):
            if _object_value(job, "status") in {"queued", "running", "recovering"}:
                cancel = getattr(self.prompt_store, "cancel_job", None)
                if callable(cancel):
                    result = cancel(self.scope, _object_value(job, "job_id"))
                    if inspect.isawaitable(result):
                        await result
            raise DrawingPlanPlannerError("Drawing plan planning deadline exceeded")

    async def _create_prompt_job(self, llm_request: Any) -> Any:
        create_job = getattr(self.prompt_store, "create_job", None)
        if not callable(create_job):
            raise self._prompt_store_unavailable("PromptStore is unavailable")
        try:
            job = create_job(self.scope, llm_request)
            return await job if inspect.isawaitable(job) else job
        except DrawingPlanPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable(
                "PromptStore drawing plan job could not be queued", exc
            ) from exc

    async def _wait(
        self,
        job: Any,
        *,
        sequence_revision: int | None = None,
        source_snapshot_sha256: str | None = None,
    ) -> Any:
        getter = getattr(self.prompt_store, "get_job", None)
        if not callable(getter) or self.scope is None:
            raise self._prompt_store_unavailable(
                "PromptStore drawing plan scope/queue is unavailable"
            )
        current = job
        deadline = asyncio.get_running_loop().time() + self.wait_seconds
        while _object_value(current, "status") in {"queued", "running", "recovering"}:
            if self.overall_deadline is not None and datetime.now(UTC) >= self.overall_deadline:
                cancel = getattr(self.prompt_store, "cancel_job", None)
                if callable(cancel):
                    result = cancel(self.scope, _object_value(current, "job_id"))
                    if inspect.isawaitable(result):
                        await result
                raise DrawingPlanPlannerError("Drawing plan planning deadline exceeded")
            if self.on_job_created is not None and self.overall_deadline is not None:
                raise DrawingPlanPlanningPending(
                    str(_object_value(current, "job_id")),
                    sequence_revision=sequence_revision,
                    source_snapshot_sha256=source_snapshot_sha256,
                )
            if asyncio.get_running_loop().time() >= deadline:
                raise DrawingPlanPlanningPending(
                    str(_object_value(current, "job_id")),
                    sequence_revision=sequence_revision,
                    source_snapshot_sha256=source_snapshot_sha256,
                )
            await asyncio.sleep(self.poll_seconds)
            try:
                result = getter(self.scope, _object_value(current, "job_id"))
                current = await result if inspect.isawaitable(result) else result
            except DrawingPlanPlannerError:
                raise
            except Exception as exc:
                raise self._prompt_store_unavailable(
                    "PromptStore drawing plan job status is unavailable", exc
                ) from exc
        if _object_value(current, "status") != "succeeded":
            raise DrawingPlanPlannerError(
                "Drawing plan Assistant provider did not produce a typed plan"
            )
        return current

    async def _complete_prompt_job(
        self,
        job: Any,
        *,
        force_wait: bool = False,
        sequence_revision: int | None = None,
        source_snapshot_sha256: str | None = None,
    ) -> Any:
        if (
            force_wait
            or self.recovery_job_id is not None
            or getattr(self.prompt_store, "session_factory", None) is not None
        ):
            return await self._wait(
                job,
                sequence_revision=sequence_revision,
                source_snapshot_sha256=source_snapshot_sha256,
            )
        process = getattr(self.prompt_store, "process_job", None)
        if not callable(process):
            raise self._prompt_store_unavailable("PromptStore cannot process Assistant planning")
        try:
            completed = process(
                self.scope, _object_value(job, "job_id"), worker_id="wrk_drawing_plan_planner"
            )
            return await completed if inspect.isawaitable(completed) else completed
        except DrawingPlanPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable(
                "PromptStore drawing plan job could not be processed", exc
            ) from exc

    async def _load_completed_revision(self, completed: Any) -> tuple[Any, Any, Any]:
        get_draft = getattr(self.prompt_store, "get_draft", None)
        completed_draft_id = _object_value(completed, "draft_id", "prompt_draft_id")
        if not callable(get_draft) or not completed_draft_id:
            if not callable(get_draft):
                raise self._prompt_store_unavailable("PromptStore draft reader is unavailable")
            raise DrawingPlanPlannerError("Assistant typed revision is unavailable")
        try:
            draft = get_draft(self.scope, completed_draft_id)
            draft = await draft if inspect.isawaitable(draft) else draft
        except DrawingPlanPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable(
                "PromptStore drawing plan draft is unavailable", exc
            ) from exc
        revisions = _object_value(draft, "revisions", default=()) or ()
        current_revision_id = _object_value(draft, "current_revision_id", "prompt_revision_id")
        revision = next(
            (
                item
                for item in revisions
                if _object_value(item, "revision_id", "prompt_revision_id") == current_revision_id
            ),
            None,
        )
        if revision is None:
            raise DrawingPlanPlannerError("Assistant typed revision is unavailable")
        return draft, revision, _object_value(revision, "output")

    @staticmethod
    def _plan_mapping_from_output(output: Any) -> dict[str, Any]:
        structured = _object_value(output, "structured_content", "structuredContent")
        positive = _object_value(output, "positive")
        if isinstance(structured, str):
            structured = _parse_drawing_plan_json(structured)
        elif isinstance(structured, Mapping) and "schema" not in structured:
            nested_positive = structured.get("positive")
            if isinstance(nested_positive, str):
                positive = nested_positive
            structured = None
        if structured is None and isinstance(positive, str):
            structured = _parse_drawing_plan_json(positive)
        if isinstance(structured, BaseModel):
            structured = structured.model_dump(mode="json")
        return dict(structured) if isinstance(structured, Mapping) else {}

    def _digest_payload(
        self,
        request: DrawingPlanPlannerRequest,
        *,
        provider_id: str,
        model_id: str,
    ) -> dict[str, Any]:
        document = request.source_document
        payload: dict[str, Any] = {
            "contract_version": DRAWING_PLAN_PLANNER_CONTRACT_VERSION,
            "sequence_id": request.sequence_id,
            "sequence_revision": request.sequence_revision,
            "direction": request.direction,
            "title": request.title,
            "source_snapshot_sha256": document.get("snapshot_sha256"),
            "source_ranges_digest": _ranges_digest(
                [item.model_dump(mode="json") for item in request.source_ranges]
            ),
            "characters_digest": _characters_digest(
                [item.model_dump(mode="json") for item in request.characters]
            ),
            "mode": request.mode,
            "render_method": request.render_method,
            "dialogue_policy": request.dialogue_policy,
            "provider_id": provider_id,
            "model_id": model_id,
        }
        if request.operation_idempotency_key is not None:
            payload["operation_idempotency_key"] = request.operation_idempotency_key
        if request.external_egress_approved:
            payload["external_egress_approved"] = True
        if request.max_cost_micros is not None:
            payload["max_cost_micros"] = request.max_cost_micros
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        return payload

    def _verify_recovery_job(
        self,
        request: DrawingPlanPlannerRequest,
        *,
        job: Any,
        digest_payload: Mapping[str, Any],
        planning_request_id: str,
        plan_id: str,
    ) -> tuple[str, int | None]:
        """保存済みjobが今回の依頼と同一内容か検証する。不一致は再送しない。"""

        document = request.source_document
        snapshot_sha = str(document.get("snapshot_sha256") or "")
        stored_request = _object_value(job, "request")
        stored_key = str(_object_value(stored_request, "idempotency_key") or "")
        stored_text = str(_object_value(stored_request, "request") or "")

        def mismatch() -> DrawingPlanPlannerValidationError:
            return DrawingPlanPlannerValidationError(
                "Drawing plan planning recovery job does not match"
            )

        try:
            if _object_value(stored_request, "reasoning_effort") != request.reasoning_effort:
                raise ValueError("recovery job does not match")
            if _object_value(stored_request, "max_cost_micros") != request.max_cost_micros:
                raise ValueError("recovery job does not match")
            if stored_key.endswith(DRAWING_PLAN_PLAN_REPAIR_SUFFIX):
                marker = _parse_plan_repair_marker(stored_text)
                if marker is None:
                    raise ValueError("recovery job does not match")
                marker_plan_id, marker_revision, marker_digest = marker
                expected_id = _planning_request_id(
                    {**digest_payload, "sequence_revision": marker_revision}
                )
                if (
                    stored_key != expected_id + DRAWING_PLAN_PLAN_REPAIR_SUFFIX
                    or marker_plan_id != plan_id
                    or marker_digest != snapshot_sha
                ):
                    raise ValueError("recovery job does not match")
                return expected_id, marker_revision
            stored_payload = json.loads(stored_text.split("\n", 1)[1])
            recovered_revision = stored_payload.get("sequence_revision")
            expected_id = _planning_request_id(
                {**digest_payload, "sequence_revision": recovered_revision}
            )
            stored_ranges = [
                {key: item[key] for key in ("episode_id", "start", "end", "text_sha256")}
                for item in stored_payload.get("selections") or []
            ]
            stored_characters = stored_payload.get("characters") or []
            if (
                stored_key != expected_id
                or stored_payload.get("sequence_id") != request.sequence_id
                or stored_payload.get("source_snapshot_sha256") != snapshot_sha
                or _ranges_digest(stored_ranges)
                != _ranges_digest([item.model_dump(mode="json") for item in request.source_ranges])
                or _characters_digest(stored_characters)
                != _characters_digest([item.model_dump(mode="json") for item in request.characters])
                or stored_payload.get("mode") != request.mode
                or stored_payload.get("render_method") != request.render_method
                or stored_payload.get("dialogue_policy") != request.dialogue_policy
                or stored_payload.get("direction") != request.direction
                or stored_payload.get("title") != request.title
                or stored_payload.get("provider_id") != digest_payload.get("provider_id")
                or stored_payload.get("model_id") != digest_payload.get("model_id")
            ):
                raise ValueError("recovery job does not match")
            return expected_id, recovered_revision
        except (TypeError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
            raise mismatch() from exc

    def _normalize_plan(
        self,
        request: DrawingPlanPlannerRequest,
        result: Mapping[str, Any],
        *,
        plan_id: str,
        document: Mapping[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]], list[str]]:
        """モデル出力を server-owned pin で正規化し、問題を issues へ集める。"""

        issues: list[dict[str, str]] = []
        extra_confirmations: list[dict[str, str]] = []
        cleaned = _drop_unknown_top_level_fields(_copy(dict(result)))
        if cleaned.get("schema") not in (None, DRAWING_PLAN_SCHEMA):
            issues.append(
                {
                    "code": "invalid_schema",
                    "message": "schema は drawing_plan.v1 である必要があります",
                    "path": "schema",
                }
            )
        cleaned["schema"] = DRAWING_PLAN_SCHEMA
        # plan_id / revision / SHA / 時刻は server-owned。モデルの値は使わない。
        cleaned["plan_id"] = plan_id
        for key in _SERVER_PLAN_KEYS:
            cleaned.pop(key, None)
        if cleaned.get("title") is not None and not isinstance(cleaned.get("title"), str):
            cleaned.pop("title", None)
        if not cleaned.get("title"):
            cleaned["title"] = request.title or "作画計画"
        for field, expected in (
            ("mode", request.mode),
            ("render_method", request.render_method),
            ("dialogue_policy", request.dialogue_policy),
        ):
            if field in cleaned and cleaned[field] != expected:
                issues.append(
                    {
                        "code": "plan_option_mismatch",
                        "message": f"{field} が依頼と一致しません",
                        "path": field,
                    }
                )
            cleaned[field] = expected
        # source_document は保存済みの正本を注入し、モデル返信では上書きしない。
        cleaned["source_document"] = _copy(document)
        requested_ranges = {
            (
                item.episode_id,
                item.start,
                item.end,
                item.text_sha256,
            )
            for item in request.source_ranges
        }
        returned_ranges = set()
        for item in cleaned.get("source_ranges") or []:
            if isinstance(item, Mapping):
                returned_ranges.add(
                    (
                        item.get("episode_id"),
                        item.get("start"),
                        item.get("end"),
                        item.get("text_sha256"),
                    )
                )
        if returned_ranges != requested_ranges:
            issues.append(
                {
                    "code": "source_ranges_mismatch",
                    "message": "計画の source_ranges が依頼した対象範囲と一致しません",
                    "path": "source_ranges",
                }
            )
        cleaned["source_ranges"] = [item.model_dump(mode="json") for item in request.source_ranges]
        requested_characters = {character.id: character for character in request.characters}
        requested_materials = {
            (character.id, ref.id, ref.revision)
            for character in request.characters
            for ref in character.material_refs
        }
        plan_characters = cleaned.get("characters") or []
        seen_character_ids: set[str] = set()
        if isinstance(plan_characters, list):
            for character in plan_characters:
                if not isinstance(character, Mapping):
                    continue
                character_id = character.get("id")
                if not isinstance(character_id, str) or character_id not in requested_characters:
                    issues.append(
                        {
                            "code": "unknown_character",
                            "message": "依頼していない人物が計画に含まれています",
                            "path": "characters",
                        }
                    )
                    continue
                seen_character_ids.add(character_id)
                for ref in character.get("material_refs") or []:
                    if not isinstance(ref, Mapping):
                        continue
                    if (
                        character_id,
                        ref.get("id"),
                        ref.get("revision"),
                    ) not in requested_materials:
                        issues.append(
                            {
                                "code": "unknown_material_ref",
                                "message": "依頼していない素材参照が計画に含まれています",
                                "path": "characters",
                            }
                        )
        unused_characters = sorted(set(requested_characters) - seen_character_ids)
        # 発話一覧はモデルの自己申告だけでは確認済みにしない。
        cleaned["utterance_inventory_status"] = "partial"
        known_utterances: dict[str, Mapping[str, Any]] = {}
        for utterance in cleaned.get("utterances") or []:
            if isinstance(utterance, Mapping) and isinstance(utterance.get("id"), str):
                known_utterances[str(utterance["id"])] = utterance
        unconfirmed = cleaned.get("unconfirmed_utterances") or []
        kept_unconfirmed: list[dict[str, Any]] = []
        if isinstance(unconfirmed, list):
            for entry in unconfirmed:
                if isinstance(entry, Mapping) and entry.get("utterance_id") in known_utterances:
                    kept_unconfirmed.append(dict(entry))
        cleaned["unconfirmed_utterances"] = kept_unconfirmed
        _align_existing_unconfirmed_spans(cleaned, document)
        # 話者不明の発話へ台詞側で話者を付けた場合は、推定として要確認にする。
        pages = cleaned.get("pages") or []
        if isinstance(pages, list):
            for page in pages:
                if not isinstance(page, Mapping):
                    continue
                for panel in page.get("panels") or []:
                    if not isinstance(panel, Mapping):
                        continue
                    for dialogue in panel.get("dialogues") or []:
                        if not isinstance(dialogue, Mapping):
                            continue
                        dialogue_speaker = dialogue.get("speaker_character_id")
                        if not isinstance(dialogue_speaker, str):
                            continue
                        dialogue_id = (
                            dialogue.get("id")
                            if isinstance(dialogue.get("id"), str)
                            else "dialogue"
                        )
                        for span in dialogue.get("utterance_spans") or []:
                            if not isinstance(span, Mapping):
                                continue
                            utterance = known_utterances.get(str(span.get("utterance_id") or ""))
                            if (
                                utterance is not None
                                and utterance.get("speaker_character_id") is None
                            ):
                                extra_confirmations.append(
                                    {
                                        "code": "dialogue_speaker_unconfirmed",
                                        "message": (
                                            f"発話 {span.get('utterance_id')} の話者は不明のため、"
                                            f"台詞 {dialogue_id} の話者指定は未確認です"
                                        ),
                                    }
                                )
        return cleaned, issues, extra_confirmations, unused_characters

    async def plan_drawing_plan(self, request: DrawingPlanPlannerRequest) -> dict[str, Any]:
        """作画計画の候補を1件生成する。Sequence へは保存しない。"""

        if self.scope is None:
            raise self._prompt_store_unavailable("Drawing plan Assistant scope is unavailable")
        try:
            from .llm import PromptRequest
        except ImportError as exc:  # pragma: no cover
            raise DrawingPlanPlannerError("Assistant LLM abstraction is unavailable") from exc
        provider_id, model_id = self._select_provider(request)
        document = request.source_document
        if not isinstance(document, Mapping) or document.get("schema") != MANUSCRIPT_SCHEMA:
            raise DrawingPlanPlannerValidationError(
                "Drawing plan source document is not manuscript_source.v1"
            )
        if self.recovery_job_id is not None and self.drawing_plan_service is not None:
            # 復旧は job に pin された snapshot SHA の版を読む。呼び出し元が
            # 最新版を渡してきても置換せず、不一致は再送せず拒否する。
            pinned_document = await self.load_recovery_source_document(request.sequence_id)
            supplied_sha = document.get("snapshot_sha256")
            if supplied_sha is not None and supplied_sha != pinned_document.get("snapshot_sha256"):
                raise DrawingPlanPlannerValidationError(
                    "Drawing plan planning recovery job does not match"
                )
            document = pinned_document
            request = request.model_copy(update={"source_document": pinned_document})
        elif self.drawing_plan_service is not None:
            # 初回全文は PromptJob 作成前に保存し、新 sequence_revision で継続する。
            snapshot_handle = await self._save_source_snapshot(request)
            if snapshot_handle is not None:
                request = request.model_copy(
                    update={"sequence_revision": snapshot_handle["sequence_revision"]}
                )
        snapshot_sha = document.get("snapshot_sha256")
        if not isinstance(snapshot_sha, str) or not snapshot_sha:
            raise DrawingPlanPlannerValidationError(
                "Drawing plan source document snapshot is missing"
            )
        requested_ranges = [item.model_dump(mode="json") for item in request.source_ranges]
        try:
            selected = select_manuscript_ranges(document, requested_ranges)
        except ManuscriptError as exc:
            raise DrawingPlanPlannerValidationError(str(exc)) from exc
        selections = selected.get("selections") or []
        if not selections or not any(str(item.get("text") or "") for item in selections):
            raise DrawingPlanPlannerValidationError("Drawing plan target text is empty")
        digest_payload = self._digest_payload(request, provider_id=provider_id, model_id=model_id)
        planning_request_id = _planning_request_id(digest_payload)
        plan_id = request.plan_id or _plan_id_for(planning_request_id)

        first_payload = self._prompt_payload(
            request,
            plan_id=plan_id,
            selections=selections,
            provider_id=provider_id,
            model_id=model_id,
        )
        first_text = self._prompt_text(request, first_payload)
        self._check_prompt_size(
            first_text, request=request, document=document, selections=selections
        )
        llm_request = PromptRequest(
            media="image",
            purpose="image_prompt",
            request=first_text,
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=request.external_egress_approved,
            max_cost_micros=request.max_cost_micros,
            reasoning_effort=request.reasoning_effort,
            timeout_ms=300_000 if provider_id == "grok_build_cli" else 120_000,
            idempotency_key=planning_request_id,
        )
        recovered_sequence_revision: int | None = None
        if self.recovery_job_id is not None:
            getter = getattr(self.prompt_store, "get_job", None)
            if not callable(getter):
                raise self._prompt_store_unavailable(
                    "PromptStore drawing plan job status is unavailable"
                )
            try:
                job = getter(self.scope, self.recovery_job_id)
                job = await job if inspect.isawaitable(job) else job
            except DrawingPlanPlannerError:
                raise
            except Exception as exc:
                raise self._prompt_store_unavailable(
                    "PromptStore drawing plan job is unavailable", exc
                ) from exc
            planning_request_id, recovered_sequence_revision = self._verify_recovery_job(
                request,
                job=job,
                digest_payload=digest_payload,
                planning_request_id=planning_request_id,
                plan_id=plan_id,
            )
        else:
            job = await self._create_prompt_job(llm_request)
        await self._enforce_planning_deadline(job, recovering=self.recovery_job_id is not None)
        await self._notify_job_created(job)
        completed = await self._complete_prompt_job(
            job,
            sequence_revision=request.sequence_revision,
            source_snapshot_sha256=snapshot_sha,
        )
        draft, revision, output = await self._load_completed_revision(completed)

        repair_attempted = False
        repair_key = planning_request_id + DRAWING_PLAN_PLAN_REPAIR_SUFFIX
        mapping: dict[str, Any] = {}
        issues: list[dict[str, str]] = []
        try:
            mapping = self._plan_mapping_from_output(output)
            if not mapping:
                raise DrawingPlanPlannerValidationError("Assistant returned an empty drawing plan")
        except DrawingPlanPlannerValidationError:
            issues = [
                {
                    "code": "malformed_json",
                    "message": "Assistant returned malformed drawing plan JSON",
                    "path": "",
                }
            ]
        normalized: dict[str, Any] = {}
        extra_confirmations: list[dict[str, str]] = []
        unused_characters: list[str] = []
        validation: dict[str, Any] | None = None
        if not issues and mapping:
            normalized, issues, extra_confirmations, unused_characters = self._normalize_plan(
                request, mapping, plan_id=plan_id, document=document
            )
        if not issues and mapping:
            validation = validate_drawing_plan(normalized)
            if not validation["valid"]:
                issues = [
                    {
                        "code": str(item.get("code") or "invalid_drawing_plan"),
                        "message": str(item.get("message") or ""),
                        "path": str(item.get("path") or ""),
                    }
                    for item in validation["errors"]
                ]
        if issues:
            current_key = str(
                _object_value(_object_value(job, "request"), "idempotency_key")
                or _object_value(_object_value(completed, "request"), "idempotency_key")
                or planning_request_id
            )
            if current_key == repair_key:
                raise DrawingPlanPlannerValidationError(
                    "Drawing plan repair did not produce a valid plan", issues=issues
                )
            repair_attempted = True
            frozen_revision = (
                recovered_sequence_revision
                if recovered_sequence_revision is not None
                else request.sequence_revision
            )
            repair_text = self._plan_repair_prompt(
                request,
                plan_id=plan_id,
                selections=selections,
                provider_id=provider_id,
                model_id=model_id,
                frozen_sequence_revision=frozen_revision,
                errors=issues,
            )
            self._check_prompt_size(
                repair_text, request=request, document=document, selections=selections
            )
            repair_request = PromptRequest(
                media="image",
                purpose="image_prompt",
                request=repair_text,
                provider_id=provider_id,
                model_id=model_id,
                external_egress_approved=request.external_egress_approved,
                max_cost_micros=request.max_cost_micros,
                reasoning_effort=request.reasoning_effort,
                timeout_ms=300_000 if provider_id == "grok_build_cli" else 120_000,
                idempotency_key=repair_key,
            )
            job = await self._create_prompt_job(repair_request)
            await self._enforce_planning_deadline(job, recovering=False)
            await self._notify_job_created(job)
            repair_wait = self.on_job_created is not None and self.overall_deadline is not None
            completed = await self._complete_prompt_job(
                job,
                force_wait=repair_wait,
                sequence_revision=request.sequence_revision,
                source_snapshot_sha256=snapshot_sha,
            )
            draft, revision, output = await self._load_completed_revision(completed)
            try:
                mapping = self._plan_mapping_from_output(output)
            except DrawingPlanPlannerValidationError as exc:
                raise DrawingPlanPlannerValidationError(
                    "Drawing plan repair did not produce a valid plan", issues=issues
                ) from exc
            if not mapping:
                raise DrawingPlanPlannerValidationError(
                    "Drawing plan repair did not produce a valid plan", issues=issues
                )
            normalized, repair_issues, extra_confirmations, unused_characters = (
                self._normalize_plan(request, mapping, plan_id=plan_id, document=document)
            )
            if repair_issues:
                raise DrawingPlanPlannerValidationError(
                    "Drawing plan repair did not produce a valid plan", issues=repair_issues
                )
            validation = validate_drawing_plan(normalized)
            if not validation["valid"]:
                raise DrawingPlanPlannerValidationError(
                    "Drawing plan repair did not produce a valid plan",
                    issues=[
                        {
                            "code": str(item.get("code") or "invalid_drawing_plan"),
                            "message": str(item.get("message") or ""),
                            "path": str(item.get("path") or ""),
                        }
                        for item in validation["errors"]
                    ],
                )
        if validation is None:
            validation = validate_drawing_plan(normalized)
            if not validation["valid"]:
                raise DrawingPlanPlannerValidationError(
                    "Assistant drawing plan is invalid",
                    issues=[
                        {
                            "code": str(item.get("code") or "invalid_drawing_plan"),
                            "message": str(item.get("message") or ""),
                            "path": str(item.get("path") or ""),
                        }
                        for item in validation["errors"]
                    ],
                )
        # Provider が echo した選択は受け付けない。durable な Revision が正本。
        stored_plan = validation.get("normalized_plan") or normalized
        revision_checksum = (
            _object_value(
                revision, "canonical_checksum", "prompt_revision_checksum", "output_checksum"
            )
            or _object_value(completed, "request_digest", "input_checksum")
            or _object_value(draft, "input_checksum")
        )
        if not revision_checksum:
            output_payload = (
                output.model_dump(mode="json") if isinstance(output, BaseModel) else output
            )
            revision_checksum = hashlib.sha256(
                _canonical_json(output_payload).encode("utf-8")
            ).hexdigest()
        needs_confirmation = list(validation.get("needs_confirmation") or [])
        seen_confirmations = {
            (item.get("code"), item.get("message")) for item in needs_confirmation
        }
        for item in extra_confirmations:
            key = (item.get("code"), item.get("message"))
            if key not in seen_confirmations:
                seen_confirmations.add(key)
                needs_confirmation.append(item)
        return {
            "plan": stored_plan,
            "plan_id": plan_id,
            "sequence_id": request.sequence_id,
            "sequence_revision": request.sequence_revision,
            "plan_sha256": validation.get("plan_sha256"),
            "source_snapshot_sha256": validation.get("source_snapshot_sha256"),
            "validation": {
                "valid": True,
                "errors": [],
                "needs_confirmation": needs_confirmation,
                "utterance_inventory_status": validation.get("utterance_inventory_status"),
                "unconfirmed_utterances": validation.get("unconfirmed_utterances"),
            },
            "source": {
                "provider_id": provider_id,
                "model_id": model_id,
                "prompt_generation_job_id": _object_value(
                    completed, "job_id", "prompt_generation_job_id", "prompt_job_id"
                ),
                "prompt_draft_id": _object_value(draft, "draft_id")
                or _object_value(revision, "draft_id"),
                "prompt_revision_id": _object_value(revision, "revision_id", "prompt_revision_id"),
                "prompt_input_checksum": (
                    _object_value(completed, "request_digest", "input_checksum")
                    or _object_value(draft, "input_checksum")
                    or _object_value(revision, "input_checksum")
                ),
                "prompt_revision_checksum": revision_checksum,
                "prompt_revision_number": _object_value(revision, "revision"),
                "operation_idempotency_key": request.operation_idempotency_key,
                "assistant_artifact_id": _object_value(draft, "draft_id")
                or _object_value(revision, "draft_id"),
                "assistant_revision_id": _object_value(
                    revision, "revision_id", "prompt_revision_id"
                ),
                "assistant_revision_checksum": revision_checksum,
            },
            "repair_attempted": repair_attempted,
            "unused_characters": unused_characters,
            "unprocessed_ranges": [],
        }


__all__ = [
    "DRAWING_PLAN_PLANNER_CONTRACT_VERSION",
    "DRAWING_PLAN_PLAN_REPAIR_SUFFIX",
    "DRAWING_PLAN_REQUEST_PHRASE",
    "DrawingPlanPlannerCharacter",
    "DrawingPlanPlannerError",
    "DrawingPlanPlannerMaterialRef",
    "DrawingPlanPlannerNotFound",
    "DrawingPlanPlannerRequest",
    "DrawingPlanPlannerScopeError",
    "DrawingPlanPlannerUnavailable",
    "DrawingPlanPlannerValidationError",
    "DrawingPlanPlanningPending",
    "DrawingPlanSourceRange",
    "PromptStoreDrawingPlanProvider",
    "drawing_plan_job_sequence_id",
    "load_pinned_source_document",
]
