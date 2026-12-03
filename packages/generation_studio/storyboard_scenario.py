"""Stage A: シナリオ（beats・cast）のschema・検証・保存payload。

ローカルLLMが書いたシナリオを、server境界でfail-closedに検証する。
保存するのはbounded JSONとdigestだけで、テンプレ本文は含めない。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SCENARIO_CONTRACT_VERSION = "storyboard_scenario.v1"
SCENARIO_STAGES: tuple[str, ...] = ("scenario_planning", "scene_selecting")
SCENARIO_MAX_BEATS = 24
SCENARIO_MAX_CAST = 8

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class StoryboardScenarioValidationError(ValueError):
    """シナリオ出力が不正で、Stage Bへ進めない。

    reason/field/check/counts は last_error と修正依頼文に使う安全な要約（LLM本文は含めない）。
    """

    def __init__(
        self,
        message: str = "scenario output is invalid",
        *,
        reason: str = "invalid",
        field: str | None = None,
        check: str | None = None,
        counts: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.field = field
        self.check = check
        self.counts = dict(counts or {})


def _bounded(value: Any, limit: int, *, required: bool = False) -> str:
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise ValueError("required text is empty")
    if len(text) > limit:
        raise ValueError("text is too long")
    return text


class StoryboardScenarioCast(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=120)
    role: str = Field(default="", max_length=120)
    component_id: str | None = Field(default=None, max_length=200)
    adult: bool = True

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"id": value, "label": value}
        if isinstance(value, Mapping):
            data = dict(value)
            for source in ("name", "character"):
                if source in data and "label" not in data:
                    data["label"] = data[source]
            if "id" not in data and "label" in data:
                data["id"] = data["label"]
            return data
        return value

    @field_validator("id", "label", "role", mode="before")
    @classmethod
    def text(cls, value: Any, info: Any) -> str:
        limits = {"id": 40, "label": 120, "role": 120}
        return _bounded(value, limits[info.field_name], required=info.field_name != "role")

    @field_validator("adult")
    @classmethod
    def adults_only(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("cast members must be adults")
        return value


class StoryboardScenarioBeat(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    ordinal: int = Field(ge=1, le=SCENARIO_MAX_BEATS)
    summary: str = Field(min_length=1, max_length=400)
    location: str = Field(default="", max_length=160)
    cast_refs: tuple[str, ...] = Field(default=(), max_length=SCENARIO_MAX_CAST)
    pose_candidates: tuple[str, ...] = Field(default=(), max_length=8)
    outfit_state: str = Field(default="", max_length=80)
    emotion: str = Field(default="", max_length=160)

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            data = dict(value)
            for source in ("description", "text", "beat"):
                if source in data and "summary" not in data:
                    data["summary"] = data[source]
            for source, target in (("mood", "emotion"), ("cast", "cast_refs"), ("castRefs", "cast_refs"), ("outfitState", "outfit_state"), ("poseCandidates", "pose_candidates")):
                if source in data and target not in data:
                    data[target] = data[source]
            return data

    @field_validator("cast_refs", "pose_candidates", mode="before")
    @classmethod
    def string_lists(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            # pydanticはValueErrorだけを検証エラーへ変換する。
            raise ValueError("expected a list of strings")  # noqa: TRY004
        return tuple(_bounded(entry, 120, required=True) for entry in value)

    @field_validator("summary", "location", "outfit_state", "emotion", mode="before")
    @classmethod
    def text(cls, value: Any, info: Any) -> str:
        limits = {"summary": 400, "location": 160, "outfit_state": 80, "emotion": 160}
        return _bounded(value, limits[info.field_name], required=info.field_name == "summary")


class StoryboardScenario(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    title: str = Field(default="", max_length=120)
    synopsis: str = Field(default="", max_length=600)
    cast: tuple[StoryboardScenarioCast, ...] = Field(min_length=1, max_length=SCENARIO_MAX_CAST)
    beats: tuple[StoryboardScenarioBeat, ...] = Field(min_length=1, max_length=SCENARIO_MAX_BEATS)

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            data = dict(value)
            for source in ("logline", "summary", "story"):
                if source in data and "synopsis" not in data and isinstance(data[source], str):
                    data["synopsis"] = data[source]
            return data
        return value

    @field_validator("title", "synopsis", mode="before")
    @classmethod
    def text(cls, value: Any, info: Any) -> str:
        return _bounded(value, 120 if info.field_name == "title" else 600)

    @model_validator(mode="after")
    def ordered_beats(self) -> StoryboardScenario:
        ordinals = [beat.ordinal for beat in self.beats]
        if ordinals != sorted(set(ordinals)):
            raise ValueError("beat ordinals must be unique and ascending")
        ids = [member.id for member in self.cast]
        if len(ids) != len(set(ids)):
            raise ValueError("cast ids must be unique")
        known = set(ids)
        if any(not set(beat.cast_refs) <= known for beat in self.beats):
            raise ValueError("beat cast_refs must reference cast ids")
        return self


def _parse(raw: Any) -> Any:
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="strict")
    if isinstance(raw, str):
        text = raw.strip()
        fenced = _FENCE_RE.match(text)
        if fenced:
            text = fenced.group(1)
        if text.startswith("{"):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
        # 前置き文や <think> 付きの出力は既存plannerと同じ抽出規則で JSON object を取り出す。
        from .storyboard_planner import (
            StoryboardPlannerValidationError,
            _parse_storyboard_proposal_json,
        )

        try:
            return _parse_storyboard_proposal_json(text)
        except StoryboardPlannerValidationError as exc:
            raise StoryboardScenarioValidationError("scenario output is not a JSON object", reason="not_json") from exc
    return raw


_TEXT_LIMITS = {
    "summary": 400, "description": 400, "text": 400, "beat": 400, "location": 160,
    "outfit_state": 80, "outfitState": 80, "emotion": 160, "mood": 160,
}
_WRAPPER_KEYS = ("scenario", "storyboard", "story", "result", "data")
_CAST_REF_KEYS = ("cast_refs", "castRefs", "cast")
_PAD_LIMIT = 2


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _cast_identity(member: Any) -> tuple[str, str]:
    if isinstance(member, str):
        return member.strip(), member.strip()
    if isinstance(member, Mapping):
        label = str(member.get("label") or member.get("name") or member.get("character") or "").strip()
        return str(member.get("id") or label).strip(), label
    return "", ""


def _ref_list(value: Any) -> list[Any] | None:
    if isinstance(value, str):
        return [value]
    return list(value) if isinstance(value, (list, tuple)) else None


def _trim(container: dict[str, Any], key: str, limit: int, notes: list[str]) -> None:
    value = container.get(key)
    if isinstance(value, str) and len(value.strip()) > limit:
        container[key] = value.strip()[:limit]
        notes.append("truncated_text")


def _normalize_beats(beats: list[Any], notes: list[str]) -> list[dict[str, Any]]:
    rows = [dict(beat) for beat in beats if isinstance(beat, Mapping)]
    if len(rows) > SCENARIO_MAX_BEATS:
        rows = rows[:SCENARIO_MAX_BEATS]
        notes.append("truncated_beats")
    ordinals = [_as_int(beat.get("ordinal")) for beat in rows]
    valid = all(value is not None and 1 <= value <= SCENARIO_MAX_BEATS for value in ordinals)
    if not valid or ordinals != sorted(set(ordinals)):
        ordinals = list(range(1, len(rows) + 1))
        notes.append("renumbered_beats")
    elif any(beat.get("ordinal") != value for beat, value in zip(rows, ordinals)):
        notes.append("numeric_strings")
    for beat, value in zip(rows, ordinals):
        beat["ordinal"] = value
        for key, limit in _TEXT_LIMITS.items():
            _trim(beat, key, limit, notes)
        if isinstance(beat.get("pose_candidates"), list) and len(beat["pose_candidates"]) > 8:
            beat["pose_candidates"] = beat["pose_candidates"][:8]
    return rows


def _map_cast_refs(beats: list[dict[str, Any]], cast: list[Any], notes: list[str]) -> None:
    ids: dict[str, str] = {}
    for member in cast:
        member_id, label = _cast_identity(member)
        if member_id:
            ids[member_id] = member_id
            ids.setdefault(label, member_id)
    if not ids:
        return
    for beat in beats:
        for key in _CAST_REF_KEYS:
            refs = _ref_list(beat.get(key))
            if refs is None:
                continue
            mapped: list[str] = []
            for ref in refs:
                # labelはidへ寄せ、未知の参照は残して検証で落とす（黙って捨てない）。
                member_id = ids.get(str(ref).strip(), ref)
                if member_id not in mapped:
                    mapped.append(member_id)
            if mapped != refs:
                notes.append("mapped_cast_refs")
            beat[key] = mapped


def _pad_beats(beats: list[dict[str, Any]], scene_count: int, notes: list[str]) -> None:
    if not beats or not 0 < scene_count - len(beats) <= _PAD_LIMIT:
        return
    last = beats[-1]
    summary = str(last.get("summary") or last.get("description") or last.get("text") or "").strip()
    while len(beats) < scene_count:
        extra = dict(last)
        extra["ordinal"] = int(beats[-1]["ordinal"]) + 1
        if summary:
            extra["summary"] = summary[:395] + "（続き）"
        beats.append(extra)
    notes.append("padded_beats")


def _normalize(data: Mapping[str, Any], scene_count: int, notes: list[str]) -> dict[str, Any]:
    """回復できるずれ（数字の文字列・欠けたordinal・長すぎる文・cast欠落・beats数の小さな不足）を直す。"""

    data = dict(data)
    for key in _WRAPPER_KEYS:
        inner = data.get(key)
        if "beats" not in data and isinstance(inner, Mapping) and "beats" in inner:
            data = dict(inner)
            notes.append("unwrapped")
            break
    if "beats" not in data and isinstance(data.get("scenes"), list):
        data["beats"] = data.pop("scenes")
        notes.append("scenes_as_beats")
    if "cast" not in data and isinstance(data.get("characters"), list):
        data["cast"] = data.pop("characters")
        notes.append("characters_as_cast")
    _trim(data, "title", 120, notes)
    _trim(data, "synopsis", 600, notes)
    beats = _normalize_beats(data["beats"], notes) if isinstance(data.get("beats"), list) else None
    cast = data.get("cast")
    if isinstance(cast, list):
        cast = [dict(member) if isinstance(member, Mapping) else member for member in cast]
        for member in cast:
            if isinstance(member, dict):
                for key in ("label", "name", "role"):
                    _trim(member, key, 120, notes)
    # cast は必須（成人の明示を推測で補わない）。空なら修正依頼へ回す。
    if isinstance(cast, list):
        data["cast"] = cast
        if beats is not None:
            _map_cast_refs(beats, cast, notes)
    if beats is not None:
        _pad_beats(beats, scene_count, notes)
        data["beats"] = beats
    return data


def _field_path(loc: Any) -> str:
    text = ".".join(str(part) for part in (loc or ()))
    return re.sub(r"[^a-z0-9_.]", "_", text.casefold())[:64] or "scenario"


def validate_storyboard_scenario(
    raw: Any, *, scene_count: int, notes: list[str] | None = None
) -> StoryboardScenario:
    """Stage A出力を検証する。回復できるずれは直し（notesへ記録）、cast/beats 空・散文はfail-closed。"""

    if isinstance(scene_count, bool) or not isinstance(scene_count, int) or not 1 <= scene_count <= SCENARIO_MAX_BEATS:
        raise StoryboardScenarioValidationError("scene_count is invalid", reason="scene_count")
    applied: list[str] = [] if notes is None else notes
    data = _parse(raw)
    if isinstance(data, Mapping) and isinstance(data.get("scenario"), Mapping) and len(data) == 1:
        data = data["scenario"]
    if not isinstance(data, Mapping):
        raise StoryboardScenarioValidationError("scenario output is not a JSON object", reason="not_json")
    data = _normalize(data, scene_count, applied)
    applied[:] = list(dict.fromkeys(applied))
    cast_count = len(data["cast"]) if isinstance(data.get("cast"), list) else 0
    beat_count = len(data["beats"]) if isinstance(data.get("beats"), list) else 0
    counts = {"cast": cast_count, "beats": beat_count, "required": scene_count}
    if cast_count == 0 and beat_count == 0:
        raise StoryboardScenarioValidationError(
            "scenario has no cast and no beats", reason="empty_scenario", counts=counts
        )
    try:
        scenario = StoryboardScenario.model_validate(data)
    except ValidationError as exc:
        first = (exc.errors() or [{}])[0]
        raise StoryboardScenarioValidationError(
            "scenario output is invalid",
            reason="invalid_field",
            field=_field_path(first.get("loc")),
            check=re.sub(r"[^a-z0-9_]", "_", str(first.get("type") or "invalid").casefold())[:32],
            counts=counts,
        ) from exc
    if len(scenario.beats) < scene_count:
        raise StoryboardScenarioValidationError(
            "scenario has fewer beats than requested scenes", reason="too_few_beats", counts=counts
        )
    return scenario


def scenario_violation_text(exc: BaseException, *, scene_count: int) -> str:
    """修正依頼文用の短い日本語（安全な reason/field/counts だけから作る。LLM本文は入れない）。"""

    reason = str(getattr(exc, "reason", "") or "")
    counts = getattr(exc, "counts", None) or {}
    field = str(getattr(exc, "field", "") or "")
    check = str(getattr(exc, "check", "") or "")
    role = str(getattr(exc, "role_id", "") or "")
    if reason == "empty_scenario":
        return f"cast と beats が空だった。cast に成人の登場人物を1人以上、beats を{scene_count}個以上必ず書く"
    if reason == "too_few_beats":
        return f"beats が{int(counts.get('beats') or 0)}個しかなかった。beats を{scene_count}個以上にする"
    if reason == "invalid_field":
        return f"{field or 'scenario'} が条件（{check or 'invalid'}）を満たしていなかった"
    if reason == "not_json":
        return "JSONオブジェクトではなかった。前置きや説明を書かずJSONだけを出力する"
    if reason in {"unresolved", "ambiguous"} and role:
        return f"{role} の label が materials の候補と一致しなかった。materials の label をそのまま使うか draw にする"
    if reason == "party_size" and role:
        return f"{role} の人数が場面の party_size と一致しなかった。party_size に合う pose を選ぶ"
    message = re.sub(r"[^A-Za-z0-9 _.,:()-]", "", str(exc))[:160]
    return f"出力が条件を満たしていなかった（{message or type(exc).__name__}）"


def scenario_digest(scenario: StoryboardScenario) -> str:
    canonical = json.dumps(scenario.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scenario_state_fields(scenario: StoryboardScenario) -> dict[str, Any]:
    """automation state 最上位へ保存する ``scenario`` / ``scenario_digest``。"""

    return {
        "scenario": {"contract_version": SCENARIO_CONTRACT_VERSION, **scenario.model_dump(mode="json")},
        "scenario_digest": scenario_digest(scenario),
    }


__all__ = [
    "SCENARIO_CONTRACT_VERSION",
    "SCENARIO_MAX_BEATS",
    "SCENARIO_STAGES",
    "StoryboardScenario",
    "StoryboardScenarioBeat",
    "StoryboardScenarioCast",
    "StoryboardScenarioValidationError",
    "scenario_digest",
    "scenario_state_fields",
    "scenario_violation_text",
    "validate_storyboard_scenario",
]
