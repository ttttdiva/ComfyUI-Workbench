"""Storyboard用の5項目素材抽選。

Storyboardの企画・画像生成・保存は既存のSequence/Run経路が所有する。
このモジュールは、既存Variation Prompt Componentのactiveな最新版revisionを
story単位で一度だけ選び、後段へ渡せる小さなimmutable envelopeへ整形する。
新しい素材DBやprompt評価・workflow実行はここでは行わない。
"""

from __future__ import annotations

import inspect
import re
import secrets
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import ScopeContext, opaque_id
from .variation_program import (
    ROLE_POSE,
    GenericComponentMetadata,
    PoseComponentMetadata,
    PromptComponentRevision,
    _deterministic_rank,
    _metadata_for_role,
)


class StoryboardMaterialRole(StrEnum):
    """Storyboardで共通材料として抽選する既存Variation role。"""

    BACKGROUND = "background"
    CHARACTER = "character"
    OUTFIT = "outfit"
    EXPRESSION = "expression"
    POSE = "pose"


STORYBOARD_MATERIAL_ROLES: tuple[str, ...] = tuple(item.value for item in StoryboardMaterialRole)
LEGACY_STORYBOARD_MATERIAL_ROLES: frozenset[StoryboardMaterialRole] = frozenset(
    (
        StoryboardMaterialRole.BACKGROUND,
        StoryboardMaterialRole.CHARACTER,
        StoryboardMaterialRole.OUTFIT,
        StoryboardMaterialRole.EXPRESSION,
    )
)
STORYBOARD_MATERIAL_CONTRACT_VERSION = "storyboard-materials.v1"


class MaterialSourcePresetReference(BaseModel):
    """素材の抽選元として参照する既存Preset / Program / Schema / Bundleの不変参照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: str | None = Field(default=None, max_length=176)
    preset_revision_id: str | None = Field(default=None, max_length=176)
    program_id: str | None = Field(default=None, max_length=176)
    program_revision_id: str | None = Field(default=None, max_length=176)
    schema_id: str | None = Field(default=None, max_length=176)
    schema_revision_id: str | None = Field(default=None, max_length=176)
    bundle_id: str | None = Field(default=None, max_length=176)

    @model_validator(mode="after")
    def validate_reference_present(self) -> "MaterialSourcePresetReference":
        if not any(
            (
                self.preset_id,
                self.preset_revision_id,
                self.program_id,
                self.program_revision_id,
                self.schema_id,
                self.schema_revision_id,
                self.bundle_id,
            )
        ):
            raise ValueError("at least one preset, program, schema, or bundle identifier must be provided")
        return self


class StoryboardMaterialRef(BaseModel):
    """抽選結果として固定するComponent identity/revision provenance。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role_id: StoryboardMaterialRole
    component_id: str = Field(min_length=1, max_length=176)
    component_revision_id: str = Field(min_length=1, max_length=176)
    revision: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=160)
    namespace_path: str = Field(min_length=1, max_length=512)
    checksum: str = ""


class StoryboardMaterialSelection(BaseModel):
    """1 storyに対する素材選択結果。

    `selection_seed`は再開時のprovenance用のサーバー発行値であり、HTTP入力
    から指定させない。新規drawの`materials`は5 roleを含む。保存済みの旧4 role
    （poseキーなし）はresume/replayで受理する。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: Literal["storyboard-materials.v1"] = STORYBOARD_MATERIAL_CONTRACT_VERSION
    story_id: str = Field(min_length=1, max_length=176)
    selection_seed: int = Field(ge=0, lt=1 << 63)
    materials: dict[StoryboardMaterialRole, StoryboardMaterialRef]

    @field_validator("materials")
    @classmethod
    def all_storyboard_roles(
        cls, value: Mapping[StoryboardMaterialRole | str, StoryboardMaterialRef]
    ) -> dict[StoryboardMaterialRole, StoryboardMaterialRef]:
        normalized: dict[StoryboardMaterialRole, StoryboardMaterialRef] = {}
        for raw_role, ref in value.items():
            role = raw_role if isinstance(raw_role, StoryboardMaterialRole) else StoryboardMaterialRole(str(raw_role))
            if ref.role_id != role:
                raise ValueError("material role does not match its map key")
            normalized[role] = ref
        present = set(normalized)
        if present != set(StoryboardMaterialRole) and present != LEGACY_STORYBOARD_MATERIAL_ROLES:
            raise ValueError("storyboard material selection must contain the four required roles")
        return normalized


def pose_party_size_and_template(revision: Any) -> tuple[int, str]:
    """pinされたpose revisionからparty_sizeと評価前templateを解決する。"""

    data = (
        revision.model_dump(mode="python")
        if isinstance(revision, BaseModel)
        else dict(revision)
        if isinstance(revision, Mapping)
        else {}
    )
    if not data and revision is not None:
        data = {
            "metadata": getattr(revision, "metadata", None),
            "template_source": getattr(revision, "template_source", "") or "",
            "positive_segments": getattr(revision, "positive_segments", ()) or (),
        }
    metadata = data.get("metadata")
    try:
        if isinstance(metadata, PoseComponentMetadata):
            pose_meta = metadata
        elif isinstance(metadata, Mapping):
            kind = str(metadata.get("kind") or "generic")
            if kind == "pose":
                pose_meta = PoseComponentMetadata.model_validate(metadata)
            else:
                generic = GenericComponentMetadata.model_validate(
                    {key: value for key, value in metadata.items() if key in GenericComponentMetadata.model_fields}
                )
                typed = _metadata_for_role(ROLE_POSE, generic)
                pose_meta = typed if isinstance(typed, PoseComponentMetadata) else PoseComponentMetadata(party_size=1)
        else:
            typed = _metadata_for_role(ROLE_POSE, metadata if metadata is not None else GenericComponentMetadata())
            pose_meta = typed if isinstance(typed, PoseComponentMetadata) else PoseComponentMetadata(party_size=1)
        party_size = int(pose_meta.party_size)
    except (TypeError, ValueError):
        party_size = 1
    template = str(data.get("template_source") or "").strip()
    if not template:
        parts: list[str] = []
        for segment in data.get("positive_segments") or ():
            source = (
                segment.get("template_source")
                if isinstance(segment, Mapping)
                else getattr(segment, "template_source", "")
            )
            if source:
                parts.append(str(source))
        template = " ".join(parts).strip()
    return party_size, template


async def resolve_pose_revision_for_selection(store: Any, scope: Any, selection: Any) -> Any | None:
    """planner/compile直前に、pinされたpose revisionを既存storeから再解決する。"""

    source = (
        selection.model_dump(mode="json")
        if isinstance(selection, BaseModel)
        else dict(selection)
        if isinstance(selection, Mapping)
        else {}
    )
    materials = source.get("materials") if isinstance(source, Mapping) else None
    pose: Any = None
    if isinstance(materials, Mapping):
        pose = materials.get("pose") or materials.get(StoryboardMaterialRole.POSE)
    elif isinstance(source, Mapping):
        pose = source.get("pose")
    if pose is None:
        return None
    pose_map = pose if isinstance(pose, Mapping) else _value(pose)
    revision_id = str(pose_map.get("component_revision_id") or "")
    if not revision_id or store is None:
        return None
    getter = getattr(store, "get_component_revision", None)
    if not callable(getter):
        return None
    try:
        try:
            raw = getter(scope, revision_id)
        except TypeError:
            raw = getter(revision_id, scope=scope)
        return await raw if inspect.isawaitable(raw) else raw
    except Exception:
        return None


def planner_material_selection_payload(
    selection: StoryboardMaterialSelection | Mapping[str, Any],
    *,
    pose_revision: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """既存StoryboardPlannerのcanonical roleへ縮約する。

    Variation Componentのroleは ``background``/``expression``、planner DTOの
    roleは ``location``/``emotion``をcanonical名として持つ。character本文や
    namespace/checksumは企画Agentへ渡さない。poseだけはidentityに加え、
    pinされたrevisionから解決した ``party_size`` と評価前templateを載せる。
    旧4 role selectionにposeキーが無い場合はposeを省略する。
    """

    source = selection.model_dump(mode="json") if isinstance(selection, BaseModel) else dict(selection)
    materials = source.get("materials") if isinstance(source, Mapping) else None
    if not isinstance(materials, Mapping):
        raise TypeError("storyboard material selection materials are missing")
    aliases = {
        "background": "location",
        "character": "character",
        "outfit": "outfit",
        "expression": "emotion",
        "pose": "pose",
    }
    result: dict[str, dict[str, Any]] = {}
    for source_role, target_role in aliases.items():
        raw = materials.get(source_role)
        if not isinstance(raw, Mapping):
            if source_role == "pose":
                continue
            raise TypeError(f"storyboard material role is missing: {source_role}")
        entry = {
            "candidate_id": raw.get("component_id") or raw.get("candidate_id"),
            "component_revision_id": raw.get("component_revision_id"),
            "label": raw.get("label"),
            "revision": raw.get("revision"),
        }
        if target_role == "pose":
            if pose_revision is not None:
                party_size, template = pose_party_size_and_template(pose_revision)
            else:
                party_size, template = 1, ""
            entry["party_size"] = party_size
            entry["template"] = template
        result[target_role] = entry
    return result


class StoryboardMaterialUnavailable(LookupError):
    """既存Component poolに必要roleのactive revisionがない。"""

    def __init__(self, role_id: str, message: str | None = None) -> None:
        self.role_id = role_id
        super().__init__(message or f"no active Variation Component is available for role {role_id}")


class StoryboardMaterialResolutionError(LookupError):
    """planner_direction の素材指定が解決できない。"""

    def __init__(
        self,
        role_id: str,
        reason: Literal["unresolved", "ambiguous", "contradiction", "party_size"],
        message: str | None = None,
    ) -> None:
        self.role_id = role_id
        self.reason = reason
        super().__init__(message or f"storyboard material {role_id} is {reason}")


class StoryboardMaterialStoreUnavailable(RuntimeError):
    """既存Variation storeが未構成、またはlist APIを公開していない。"""


_DIRECTION_MARKER_ALIASES: dict[StoryboardMaterialRole, tuple[str, ...]] = {
    StoryboardMaterialRole.CHARACTER: ("キャラクター", "キャラ", "人物", "character"),
    StoryboardMaterialRole.POSE: ("ポーズ", "体位", "pose"),
    StoryboardMaterialRole.BACKGROUND: ("背景", "場所", "background", "location"),
    StoryboardMaterialRole.OUTFIT: ("衣装", "服装", "outfit"),
    StoryboardMaterialRole.EXPRESSION: ("表情", "感情", "expression", "emotion"),
}
_PARTY_COUNT_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (1, re.compile(r"(?<![0-9])1人|一人|ソロ|(?<![A-Za-z])solo(?![A-Za-z])", re.IGNORECASE)),
    (2, re.compile(r"(?<![0-9])2人|二人|カップル|(?<![A-Za-z])couple(?![A-Za-z])", re.IGNORECASE)),
    (3, re.compile(r"(?<![0-9])3人|三人", re.IGNORECASE)),
)
_DIRECTION_VALUE_SPLIT = re.compile(r"[、,。\n]")


def _normalize_match_text(value: str) -> str:
    return " ".join(str(value or "").casefold().split())


def _namespace_slug_keys(namespace_path: str) -> tuple[str, ...]:
    segment = str(namespace_path or "").rstrip("/").rsplit("/", 1)[-1]
    if not segment:
        return ()
    keys: list[str] = []
    spaced = _normalize_match_text(segment.replace("-", " "))
    original = _normalize_match_text(segment)
    if spaced:
        keys.append(spaced)
    if original and original not in keys:
        keys.append(original)
    return tuple(keys)


def _component_match_keys(ref: StoryboardMaterialRef) -> tuple[str, ...]:
    keys: list[str] = []
    label = _normalize_match_text(ref.label)
    if label:
        keys.append(label)
    for slug in _namespace_slug_keys(ref.namespace_path):
        if slug not in keys:
            keys.append(slug)
    return tuple(keys)


def _latest_by_component(
    candidates: Sequence[tuple[PromptComponentRevision, StoryboardMaterialRef]],
) -> tuple[tuple[PromptComponentRevision, StoryboardMaterialRef], ...]:
    latest: dict[str, tuple[PromptComponentRevision, StoryboardMaterialRef]] = {}
    for model, ref in candidates:
        current = latest.get(ref.component_id)
        if current is None or (ref.revision, ref.component_revision_id) > (
            current[1].revision,
            current[1].component_revision_id,
        ):
            latest[ref.component_id] = (model, ref)
    return tuple(latest.values())


def _containment_score(needle: str, key: str) -> int | None:
    if not needle or not key:
        return None
    if needle == key:
        return len(needle)
    if needle in key:
        return len(needle)
    if key in needle:
        return len(key)
    return None


def parse_planner_direction_party_size(direction: str) -> int | None:
    """指示文から人数を取る。複数の異なる人数は ambiguous。"""

    found: set[int] = set()
    for size, pattern in _PARTY_COUNT_PATTERNS:
        if pattern.search(direction or ""):
            found.add(size)
    if not found:
        return None
    if len(found) > 1:
        raise StoryboardMaterialResolutionError(
            StoryboardMaterialRole.POSE.value,
            "ambiguous",
            "planner direction specifies more than one party size",
        )
    return next(iter(found))


def _marker_term_map() -> tuple[re.Pattern[str], dict[str, StoryboardMaterialRole]]:
    term_to_role: dict[str, StoryboardMaterialRole] = {}
    terms: list[str] = []
    for role, aliases in _DIRECTION_MARKER_ALIASES.items():
        for alias in aliases:
            terms.append(alias)
            term_to_role[alias.casefold()] = role
    terms.sort(key=len, reverse=True)
    pattern = re.compile(
        r"(?P<marker>" + "|".join(re.escape(term) for term in terms) + r")[ \t　]*[:：]",
        re.IGNORECASE,
    )
    return pattern, term_to_role


def parse_planner_direction_markers(direction: str) -> dict[StoryboardMaterialRole, list[str]]:
    """明示マーカーの値を role ごとに集める。値は区切り文字の前まで最大80文字。"""

    pattern, term_to_role = _marker_term_map()
    collected: dict[StoryboardMaterialRole, list[str]] = {}
    text = direction or ""
    for match in pattern.finditer(text):
        role = term_to_role[match.group("marker").casefold()]
        rest = text[match.end() :]
        raw = rest[:80]
        split = _DIRECTION_VALUE_SPLIT.split(raw, maxsplit=1)[0]
        value = split.strip()
        collected.setdefault(role, []).append(value)
    return collected


def _resolve_marker_component(
    role: StoryboardMaterialRole,
    value: str,
    candidates: Sequence[tuple[PromptComponentRevision, StoryboardMaterialRef]],
) -> tuple[PromptComponentRevision, StoryboardMaterialRef]:
    needle = _normalize_match_text(value)
    if not needle:
        raise StoryboardMaterialResolutionError(role.value, "unresolved")
    latest = _latest_by_component(candidates)
    exact: list[tuple[PromptComponentRevision, StoryboardMaterialRef]] = []
    for model, ref in latest:
        keys = _component_match_keys(ref)
        if needle in keys:
            exact.append((model, ref))
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise StoryboardMaterialResolutionError(role.value, "ambiguous")
    scored: dict[str, tuple[int, PromptComponentRevision, StoryboardMaterialRef]] = {}
    for model, ref in latest:
        best: int | None = None
        for key in _component_match_keys(ref):
            score = _containment_score(needle, key)
            if score is None:
                continue
            if best is None or score > best:
                best = score
        if best is None:
            continue
        previous = scored.get(ref.component_id)
        if previous is None or best > previous[0]:
            scored[ref.component_id] = (best, model, ref)
    if not scored:
        raise StoryboardMaterialResolutionError(role.value, "unresolved")
    max_score = max(item[0] for item in scored.values())
    winners = [item for item in scored.values() if item[0] == max_score]
    if len(winners) != 1:
        raise StoryboardMaterialResolutionError(role.value, "ambiguous")
    return winners[0][1], winners[0][2]


def _scan_unmarked_component(
    role: StoryboardMaterialRole,
    direction: str,
    candidates: Sequence[tuple[PromptComponentRevision, StoryboardMaterialRef]],
) -> tuple[PromptComponentRevision, StoryboardMaterialRef] | None:
    haystack = _normalize_match_text(direction)
    if not haystack:
        return None
    hits: list[tuple[str, PromptComponentRevision, StoryboardMaterialRef]] = []
    seen: set[tuple[str, str]] = set()
    for model, ref in _latest_by_component(candidates):
        for key in _component_match_keys(ref):
            if len(key) < 2 or key not in haystack:
                continue
            identity = (ref.component_id, key)
            if identity in seen:
                continue
            seen.add(identity)
            hits.append((key, model, ref))
    if not hits:
        return None
    retained: list[tuple[str, PromptComponentRevision, StoryboardMaterialRef]] = []
    for key, model, ref in hits:
        contained = any(key != other and key in other for other, _model, _ref in hits)
        if contained:
            continue
        retained.append((key, model, ref))
    unique: dict[str, tuple[PromptComponentRevision, StoryboardMaterialRef]] = {}
    for _key, model, ref in retained:
        unique[ref.component_id] = (model, ref)
    if len(unique) == 1:
        return next(iter(unique.values()))
    if len(unique) > 1:
        raise StoryboardMaterialResolutionError(role.value, "ambiguous")
    return None


def resolve_direction_material_pins(
    direction: str,
    candidates_by_role: Mapping[
        StoryboardMaterialRole | str, Sequence[tuple[PromptComponentRevision, StoryboardMaterialRef]]
    ],
) -> tuple[dict[StoryboardMaterialRole, StoryboardMaterialRef], int | None]:
    """planner_direction から明示素材だけを Component へ固定する。"""

    text = str(direction or "")
    if not text.strip():
        return {}, None
    normalized: dict[StoryboardMaterialRole, tuple[tuple[PromptComponentRevision, StoryboardMaterialRef], ...]] = {}
    for raw_role, rows in candidates_by_role.items():
        role = raw_role if isinstance(raw_role, StoryboardMaterialRole) else StoryboardMaterialRole(str(raw_role))
        normalized[role] = tuple(rows)
    party_size = parse_planner_direction_party_size(text)
    markers = parse_planner_direction_markers(text)
    pins: dict[StoryboardMaterialRole, StoryboardMaterialRef] = {}
    pin_models: dict[StoryboardMaterialRole, PromptComponentRevision] = {}
    for role in StoryboardMaterialRole:
        rows = normalized.get(role, ())
        marker_pin: tuple[PromptComponentRevision, StoryboardMaterialRef] | None = None
        if role in markers:
            resolved_markers: list[tuple[PromptComponentRevision, StoryboardMaterialRef]] = []
            for value in markers[role]:
                resolved_markers.append(_resolve_marker_component(role, value, rows))
            unique_ids = {pair[1].component_id for pair in resolved_markers}
            if len(unique_ids) > 1:
                raise StoryboardMaterialResolutionError(role.value, "contradiction")
            marker_pin = resolved_markers[0]
        scan_pin = _scan_unmarked_component(role, text, rows)
        if marker_pin is not None and scan_pin is not None and marker_pin[1].component_id != scan_pin[1].component_id:
            raise StoryboardMaterialResolutionError(role.value, "contradiction")
        chosen = marker_pin or scan_pin
        if chosen is None:
            continue
        pin_models[role] = chosen[0]
        pins[role] = chosen[1]
    if StoryboardMaterialRole.POSE in pins and party_size is not None:
        actual, _template = pose_party_size_and_template(pin_models[StoryboardMaterialRole.POSE])
        if actual != party_size:
            raise StoryboardMaterialResolutionError(
                StoryboardMaterialRole.POSE.value,
                "party_size",
                "pinned pose party_size does not match the requested count",
            )
    return pins, party_size


async def _candidates_by_role(
    store: Any, scope: ScopeContext
) -> dict[StoryboardMaterialRole, tuple[tuple[PromptComponentRevision, StoryboardMaterialRef], ...]]:
    result: dict[StoryboardMaterialRole, tuple[tuple[PromptComponentRevision, StoryboardMaterialRef], ...]] = {}
    for role_id in STORYBOARD_MATERIAL_ROLES:
        rows = await _list_components(store, scope, role_id)
        result[StoryboardMaterialRole(role_id)] = _candidate_refs(rows, role_id=role_id, scope=scope)
    return result


def choose_storyboard_material(
    candidates: Sequence[tuple[PromptComponentRevision, StoryboardMaterialRef]],
    *,
    role_id: str,
    story_id: str,
    seed: int,
    party_size: int | None = None,
) -> StoryboardMaterialRef:
    """未固定 role を既存 path で決定論的に1件選ぶ。"""

    pool = tuple(candidates)
    if role_id == StoryboardMaterialRole.POSE.value and party_size is not None:
        pool = tuple(pair for pair in pool if pose_party_size_and_template(pair[0])[0] == party_size)
        if not pool:
            raise StoryboardMaterialResolutionError(role_id, "party_size")
    if not pool:
        raise StoryboardMaterialUnavailable(role_id)
    ranked = sorted(
        pool,
        key=lambda pair: _deterministic_rank(
            pair[0], seed=seed, path=f"storyboard-material:{story_id}:{role_id}"
        ),
    )
    return ranked[0][1]


async def resolve_storyboard_direction_pins(
    store: Any,
    scope: ScopeContext,
    direction: str,
) -> tuple[dict[StoryboardMaterialRole, StoryboardMaterialRef], int | None]:
    """active selectable Component だけを照合して指示文のピンを返す。

    Pose/衣装を複数書いた指示は場面ごと（Stage B）に解決するため、ここでは
    1件に定まったものだけをピンとして返す（複数は矛盾扱いにしない）。
    """

    from .storyboard_scene_selection import resolve_direction_material_pool

    pins, _pools, party_size = resolve_direction_material_pool(direction, await _candidates_by_role(store, scope))
    return pins, party_size


def _value(value: Any) -> Any:
    """Pydantic/domain projectionを安全なmappingへ写像する。"""

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    return {
        key: getattr(value, key)
        for key in (
            "component_id",
            "component_revision_id",
            "id",
            "revision",
            "label",
            "namespace_path",
            "role_id",
            "component_kind",
            "status",
            "checksum",
            "latest_revision_id",
            "latest_revision",
            "revisions",
            "workspace_id",
            "project_id",
        )
        if hasattr(value, key)
    }


def _field(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _scope_value(scope: ScopeContext | Any, key: str) -> str:
    value = _field(scope, key, "")
    return str(value or "")


def _revision_from_row(row: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return (stable component, latest revision) for store aggregate shapes."""

    stable = _value(row)
    latest = stable.get("latest_revision")
    revisions = stable.get("revisions")
    if isinstance(latest, BaseModel):
        latest = latest.model_dump(mode="json")
    elif isinstance(latest, Mapping):
        latest = dict(latest)
    else:
        latest = None
    if latest is None and isinstance(revisions, Sequence) and not isinstance(revisions, (str, bytes, bytearray)):
        candidates = [dict(_value(item)) for item in revisions if isinstance(_value(item), Mapping)]
        if candidates:
            wanted = stable.get("latest_revision_id")
            latest = next(
                (item for item in candidates if item.get("component_revision_id", item.get("id")) == wanted),
                max(candidates, key=lambda item: (int(item.get("revision", 0) or 0), str(item.get("component_revision_id", item.get("id", ""))))),
            )
    if latest is None and stable.get("component_revision_id", stable.get("id")):
        # Lightweight contract-test stores may return one revision row directly.
        latest = dict(stable)
    if not isinstance(latest, Mapping):
        return None
    return stable, dict(latest)


def _revision_model(stable: Mapping[str, Any], revision: Mapping[str, Any]) -> PromptComponentRevision:
    """Project a store row through the existing immutable Variation model."""

    merged = dict(stable)
    merged.update(dict(revision))
    if "component_revision_id" not in merged and merged.get("id"):
        merged["component_revision_id"] = merged["id"]
    if "component_id" not in merged and stable.get("component_id"):
        merged["component_id"] = stable["component_id"]
    if "role_id" not in merged and stable.get("role_id"):
        merged["role_id"] = stable["role_id"]
    fields = set(PromptComponentRevision.model_fields)
    return PromptComponentRevision.model_validate({key: value for key, value in merged.items() if key in fields})


async def _list_components(store: Any, scope: ScopeContext, role_id: str) -> Sequence[Any]:
    if store is None or store.__class__.__name__ == "StoreUnavailable":
        raise StoryboardMaterialStoreUnavailable("Variation Prompt Component store is unavailable")
    method = next(
        (getattr(store, name, None) for name in ("list_components", "list_prompt_components") if callable(getattr(store, name, None))),
        None,
    )
    if method is None:
        raise StoryboardMaterialStoreUnavailable("Variation Prompt Component list API is unavailable")
    kwargs = {
        "component_kind": "selectable",
        "role_id": role_id,
        "status": "active",
        "namespace_prefix": None,
        "include_revisions": True,
    }
    try:
        result = method(scope, **kwargs)
    except TypeError:
        # Rolling test adapters may expose only the older list signature.  The
        # scope is still supplied, and role/status/kind are filtered below.
        result = method(scope, include_revisions=True)
    return await result if inspect.isawaitable(result) else result


def _scope_matches(stable: Mapping[str, Any], scope: ScopeContext) -> bool:
    workspace_id = stable.get("workspace_id")
    project_id = stable.get("project_id")
    # Durable adapters already scope list_components.  If a lightweight
    # adapter includes ownership fields, enforce them again at this boundary.
    return (
        workspace_id in (None, "", _scope_value(scope, "workspace_id"))
        and project_id in (None, "", _scope_value(scope, "project_id"))
    )


def _candidate_refs(rows: Sequence[Any], *, role_id: str, scope: ScopeContext) -> tuple[tuple[PromptComponentRevision, StoryboardMaterialRef], ...]:
    candidates: list[tuple[PromptComponentRevision, StoryboardMaterialRef]] = []
    for raw in rows or ():
        projected = _revision_from_row(raw)
        if projected is None:
            continue
        stable, revision = projected
        if not _scope_matches(stable, scope):
            continue
        stable_role = str(stable.get("role_id") or revision.get("role_id") or "").casefold()
        if stable_role != role_id:
            continue
        if str(stable.get("component_kind") or revision.get("component_kind") or "selectable").casefold() != "selectable":
            continue
        if str(stable.get("status") or revision.get("status") or "active").casefold() != "active":
            continue
        try:
            model = _revision_model(stable, revision)
        except (TypeError, ValueError):
            # Existing Variation API treats malformed component snapshots as a
            # contract error.  A malformed row cannot be a safe random choice.
            continue
        component_id = str(model.component_id or stable.get("component_id") or "")
        revision_id = str(model.component_revision_id or revision.get("id") or "")
        label = str(model.label or revision.get("label") or "").strip()
        namespace = str(model.namespace_path or stable.get("namespace_path") or "").strip()
        if not component_id or not revision_id or not label or not namespace:
            continue
        candidates.append(
            (
                model,
                StoryboardMaterialRef(
                    role_id=StoryboardMaterialRole(role_id),
                    component_id=component_id,
                    component_revision_id=revision_id,
                    revision=int(model.revision),
                    label=label,
                    namespace_path=namespace,
                    checksum=str(model.checksum or ""),
                ),
            )
        )
    # A stable id can appear twice when a rolling adapter emits both an
    # aggregate and a direct latest revision.  Keep one immutable revision.
    unique: dict[str, tuple[PromptComponentRevision, StoryboardMaterialRef]] = {}
    for model, ref in candidates:
        unique.setdefault(ref.component_revision_id, (model, ref))
    return tuple(unique.values())


async def draw_storyboard_materials(
    store: Any,
    scope: ScopeContext,
    *,
    story_id: str | None = None,
    selection_seed: int | None = None,
    source_preset: Any = None,
    planner_direction: str | None = None,
) -> StoryboardMaterialSelection:
    """既存Component poolから5 roleを一度ずつ抽選する。

    ``store``は既存variation_program_storeだけを受け取る。結果の永続化は
    呼び出し側の既存Sequence provenance/storeが所有し、ここでは行わない。
    ``selection_seed``はテストまたは再開処理が内部で固定する場合だけ利用し、
    HTTP wireからは受け取らない。
    ``planner_direction``があるときは明示素材をピンし、未指定 role だけ抽選する。
    """

    if source_preset is not None:
        from .storyboard_material_source_preset import draw_with_source_preset

        return await draw_with_source_preset(
            store,
            scope,
            source_preset=source_preset,
            story_id=story_id,
            selection_seed=selection_seed,
            planner_direction=planner_direction,
        )
    effective_story_id = str(story_id or opaque_id("sbm"))
    seed = secrets.randbits(63) if selection_seed is None else int(selection_seed)
    if seed < 0 or seed >= 1 << 63:
        raise ValueError("selection_seed is outside the server-owned range")
    candidates_by_role = await _candidates_by_role(store, scope)
    # Pose/衣装の複数指定は409にせず、指定poolから代表を1件だけ抽選する。
    # 場面ごとの割当てはStage B（storyboard_scene_selection）が決める。
    from .storyboard_scene_selection import resolve_direction_material_pool

    pins, pools, party_size = resolve_direction_material_pool(planner_direction or "", candidates_by_role)
    selected: dict[StoryboardMaterialRole, StoryboardMaterialRef] = {}
    for role_id in STORYBOARD_MATERIAL_ROLES:
        role = StoryboardMaterialRole(role_id)
        if role in pins:
            selected[role] = pins[role]
            continue
        rows = tuple(candidates_by_role.get(role, ()))
        if role in pools:
            pool_ids = {ref.component_id for ref in pools[role]}
            rows = tuple(pair for pair in rows if pair[1].component_id in pool_ids)
        selected[role] = choose_storyboard_material(
            rows,
            role_id=role_id,
            story_id=effective_story_id,
            seed=seed,
            party_size=party_size if role is StoryboardMaterialRole.POSE else None,
        )
    return StoryboardMaterialSelection(story_id=effective_story_id, selection_seed=seed, materials=selected)


__all__ = [
    "MaterialSourcePresetReference",
    "LEGACY_STORYBOARD_MATERIAL_ROLES",
    "STORYBOARD_MATERIAL_CONTRACT_VERSION",
    "STORYBOARD_MATERIAL_ROLES",
    "StoryboardMaterialRef",
    "StoryboardMaterialResolutionError",
    "StoryboardMaterialRole",
    "StoryboardMaterialSelection",
    "StoryboardMaterialStoreUnavailable",
    "StoryboardMaterialUnavailable",
    "choose_storyboard_material",
    "draw_storyboard_materials",
    "planner_material_selection_payload",
    "pose_party_size_and_template",
    "resolve_direction_material_pins",
    "resolve_pose_revision_for_selection",
    "resolve_storyboard_direction_pins",
]
