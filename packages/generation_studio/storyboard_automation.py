"""既存Sequence/Run境界を使うStoryboard単発automation。

このモジュールは新しい生成engine、queue、Artifact storeを持たない。
企画結果とscene単位の進行だけを既存Sequenceの``provenance``へ保存し、
既存SequenceServiceの生成・Run照合・CAS出力を再利用する。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets
import sys
import traceback
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_core import ErrorType, PydanticCustomError

from .sequence import (
    SequenceConflict,
    SequenceError,
    SequenceItem,
    SequenceRun,
    SequenceSnapshot,
    _fresh_branch_item_payload,
)
from .security import reject_secret_or_path
from .storyboard_planner import (
    StoryboardMaterialSelection,
    StoryboardPlannerProposal,
    STORYBOARD_PROPOSAL_ROOT_ERROR_CODES,
    StoryboardPlannerRequest,
    StoryboardPlanningPending,
    PromptStoreStoryboardProvider,
    validate_storyboard_planner_proposal,
    apply_storyboard_proposal_to_service_async,
    storyboard_proposal_checksum,
)

AUTOMATION_PROVENANCE_KEY = "storyboard_automation"
AUTOMATION_SCHEMA_VERSION = "storyboard_automation.v1"
_SEQUENCE_ID_RE = re.compile(r"^seq_[A-Za-z0-9_-]{1,160}$")
_OPERATION_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
_MAX_STATE_BYTES = 180_000
_MAX_SCENES = 128
_MAX_RETRIES = 4
_CLAIM_LEASE_SECONDS = 900
# waiting_dependency のclaimは、企画ジョブの完了直後にworkerが何度もresumeする。
# lease満了まで待たず、更新が止まったclaimだけを回収する。
_WAITING_DEPENDENCY_RECLAIM_SECONDS = 90
_MATERIAL_ROLES = ("location", "character", "outfit", "emotion")


class StoryboardAutomationError(SequenceError):
    """automationの入力・進行エラー。"""


class StoryboardAutomationInvalidSavedRequest(StoryboardAutomationError):
    """保存済み設定の安全な検証結果。"""

    def __init__(self, exc: ValidationError):
        super().__init__("stored automation request is invalid")
        self.validation_errors = _safe_validation_errors(exc)


class StoryboardAutomationNotFound(StoryboardAutomationError):
    """対象Sequenceまたはautomation状態がない。"""


class StoryboardAutomationConflict(StoryboardAutomationError):
    """同じSequenceで別automationを上書きしようとした。"""


class StoryboardAutomationUnavailable(StoryboardAutomationError):
    """既存provider/worker hookが接続されていない。"""


class StoryboardAutomationReviewer(Protocol):
    """既存LLM providerを画像入力付きで呼ぶ注入境界。"""

    def __call__(self, **kwargs: Any) -> Any: ...


class StoryboardAutomationPostprocessor(Protocol):
    """既存PostProcess/media helperを呼ぶ注入境界。"""

    def __call__(self, **kwargs: Any) -> Any: ...


class StoryboardAutomationMaterialSelector(Protocol):
    """既存Variation storeから定期実行ごとの素材抽選を返す注入境界。

    戻り値は ``material_selection`` (planner DTO),
    ``material_selection_seed``、``material_selection_provenance`` を含むmapping。
    selector自身がscope-bound storeを閉じ込め、automationは別storeを作らない。
    """

    def __call__(
        self,
        *,
        sequence_id: str,
        story_id: str,
        operation_idempotency_key: str,
        context: Mapping[str, Any],
    ) -> Any: ...


class StoryboardAutomationPromptCompiler(Protocol):
    """既存shortcode/Model-aware compilerをSequenceへ投影する境界。

    戻り値は ``{"items": [{"item_id", "visual_prompt", "negative_prompt",
    "trace"}]}`` のmapping。compilerは辞書/モデル/LoRAの解決を所有し、
    automationはその結果を既存Sequence itemへ一度保存するだけである。
    """

    def __call__(
        self,
        *,
        sequence: SequenceSnapshot,
        state: Mapping[str, Any],
        request: StoryboardAutomationRequest,
        context: Mapping[str, Any],
    ) -> Any: ...


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _safe_text(value: Any, limit: int = 2_000) -> str:
    return str(value or "").strip()[:limit]


_AUTOMATION_METADATA_FIELDS = (
    "generation_settings", "variables", "planner_context", "proposal",
    "material_selection", "material_selection_provenance", "postprocess_stages",
)
_AUTOMATION_METADATA_ERROR_CODES = frozenset(
    f"automation_metadata_{field}_invalid" for field in _AUTOMATION_METADATA_FIELDS
)


def _safe_validation_errors(exc: BaseException) -> list[dict[str, Any]]:
    """Extract safe structured validation diagnostics without raw messages, inputs, or context."""

    candidates: list[BaseException] = [exc]
    if exc.__cause__ is not None:
        candidates.append(exc.__cause__)
    if getattr(exc, "__context__", None) is not None:
        candidates.append(exc.__context__)

    raw_items: list[Any] = []
    # ラッパーのissuesは添字を文字列化するため、元の検証例外を優先する。
    candidates.sort(key=lambda candidate: not isinstance(candidate, ValidationError))
    for candidate in candidates:
        errors_method = getattr(candidate, "errors", None)
        if callable(errors_method):
            try:
                extracted = (
                    errors_method(include_input=False, include_context=False, include_url=False)
                    if isinstance(candidate, ValidationError) else errors_method()
                )
                if isinstance(extracted, (list, tuple)) and extracted:
                    raw_items = list(extracted)
                    break
            except Exception:
                pass
        issues = getattr(candidate, "issues", None)
        if isinstance(issues, (list, tuple)) and issues:
            raw_items = list(issues)
            break

    schemas = [model.model_json_schema() for model in (
        StoryboardPlannerProposal, StoryboardPlannerRequest, StoryboardAutomationRequest
    )]

    def expand(nodes: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        expanded = []
        pending = list(nodes)
        seen: set[tuple[int, int]] = set()
        while pending:
            node, root = pending.pop()
            identity = (id(node), id(root))
            if identity in seen:
                continue
            seen.add(identity)
            expanded.append((node, root))
            ref = node.get("$ref", "")
            if ref.startswith("#/$defs/"):
                target = root.get("$defs", {}).get(ref.removeprefix("#/$defs/"))
                if isinstance(target, dict):
                    pending.append((target, root))
            for variant in node.get("anyOf", []) + node.get("oneOf", []) + node.get("allOf", []):
                if isinstance(variant, dict):
                    pending.append((variant, root))
        return expanded

    diagnostics: list[dict[str, Any]] = []
    for raw in raw_items[:32]:
        if not isinstance(raw, Mapping):
            continue
        raw_loc = raw.get("loc")
        clean_loc: list[str | int] = []
        nodes = [(schema, schema) for schema in schemas]
        if isinstance(raw_loc, (list, tuple)):
            for part in raw_loc[:16]:
                next_nodes = []
                for node, root in expand(nodes):
                    if isinstance(part, str) and part in node.get("properties", {}):
                        next_nodes.append((node["properties"][part], root))
                    elif type(part) is int and 0 <= part <= 1_000_000 and node.get("type") == "array":
                        item = node.get("items")
                        if isinstance(item, dict):
                            next_nodes.append((item, root))
                clean_loc.append(part if next_nodes else "[redacted]")
                nodes = next_nodes
        raw_type = raw.get("type")
        clean_type = raw_type if isinstance(raw_type, str) and (raw_type in get_args(ErrorType) or raw_type in STORYBOARD_PROPOSAL_ROOT_ERROR_CODES or raw_type in _AUTOMATION_METADATA_ERROR_CODES) else "validation_error"
        diagnostics.append({"loc": clean_loc, "type": clean_type})

    return diagnostics



# ソース所有の名前だけを保存する。入力由来のschema titleは保存しない。
_VALIDATION_SCHEMA_NAMES = frozenset({
    "StoryboardAutomationRequest", "StoryboardPromptComponentRef", "StoryboardCharacterCandidate",
    "StoryboardCharacterProposal", "StoryboardCharacterResolution", "StoryboardReusableCharacterContext",
    "StoryboardMaterialSelectionValue", "StoryboardMaterialSelection", "StoryboardClothingReinforcement",
    "StoryboardSceneDelta", "StoryboardPlannerSource", "StoryboardPlannerProposal", "StoryboardPlannerRequest",
    "SequencePromptBinding", "SequenceOutput", "SequenceRun", "SequenceItem", "SequenceSnapshot", "SequenceTemplate",
    "PromptRequest", "PromptGenerationJob",
})
_VALIDATION_SOURCE_MODULES = (
    "generation_studio.storyboard_automation", "generation_studio.storyboard_planner",
    "generation_studio.sequence", "generation_studio.storyboard_automation_coordinator",
    "generation_studio.storyboard_automation_runtime", "generation_studio.storyboard_automation_compiler",
    "generation_studio.llm",
)


def _safe_validation_origin(exc: BaseException) -> dict[str, Any]:
    """検証例外のschema名と、ロード済みソースのコード位置だけを返す。"""
    origin: dict[str, Any] = {"schema_title": "unknown", "code_positions": []}
    try:
        candidates = (exc, exc.__cause__, exc.__context__)
        validation = next((item for item in candidates if isinstance(item, ValidationError)), None)
        if validation is None:
            return origin
        title = validation.title
        if type(title) is str and title in _VALIDATION_SCHEMA_NAMES:
            origin["schema_title"] = title

        # module/classの実際の関数codeとの同一性を確認し、偽装された
        # filenameや動的な関数名を出力しない。source行やlocalsは読まない。
        approved = {}
        for module_name in _VALIDATION_SOURCE_MODULES:
            module = sys.modules.get(module_name)
            if module is None:
                continue
            filename = getattr(module, "__file__", None)
            if not filename:
                continue
            namespace = f"packages/generation_studio/{module_name.rsplit('.', 1)[-1]}.py"
            for value in tuple(vars(module).values()):
                members = tuple(vars(value).values()) if isinstance(value, type) and value.__module__ == module_name else (value,)
                for member in members:
                    if isinstance(member, (classmethod, staticmethod)):
                        member = member.__func__
                    code = member.__code__ if inspect.isfunction(member) else None
                    if code is not None and code.co_filename == filename:
                        approved[code] = (namespace, code.co_name)
        positions = []
        for candidate in (exc, validation) if exc is not validation else (validation,):
            tb = candidate.__traceback__
            for _ in range(128):
                if tb is None:
                    break
                code = tb.tb_frame.f_code
                if code in approved and 0 < tb.tb_lineno <= 1_000_000:
                    filename, function = approved[code]
                    positions.append({"file": filename, "function": function, "line": tb.tb_lineno})
                tb = tb.tb_next
        origin["code_positions"] = positions[-16:]
    except Exception:
        pass
    return origin


_SCENARIO_STAGE_ATTEMPTS = 2
_SAFE_REASON_PATTERNS = {
    "role_id": ("role", r"[a-z0-9_]{1,32}"),
    "reason": ("reason", r"[a-z0-9_]{1,32}"),
    "field": ("field", r"[a-z0-9_.]{1,64}"),
    "check": ("check", r"[a-z0-9_]{1,32}"),
}


def _safe_validation_reason(exc: BaseException | None) -> dict[str, Any]:
    """例外の安全な要約（role/reason/field/check と整数counts）。本文・labelは含めない。"""

    result: dict[str, Any] = {}
    for attr, (key, pattern) in _SAFE_REASON_PATTERNS.items():
        value = getattr(exc, attr, None)
        if isinstance(value, str) and re.fullmatch(pattern, value):
            result[key] = value
    counts = getattr(exc, "counts", None)
    if isinstance(counts, Mapping):
        safe = {
            str(name): int(value)
            for name, value in counts.items()
            if re.fullmatch(r"[a-z_]{1,16}", str(name)) and isinstance(value, int) and not isinstance(value, bool)
        }
        if safe:
            result["counts"] = dict(list(safe.items())[:8])
    if exc is not None and "reason" not in result:
        result["reason"] = re.sub(r"[^a-z0-9_]", "_", type(exc).__name__.lower())[:32]
    return result


def _safe_error(
    exc: BaseException,
    *,
    default_code: str = "automation_stage_failed",
) -> dict[str, Any]:
    """provider例外の本文を永続化せず、型だけをboundedに記録する。"""

    name = re.sub(r"[^a-z0-9_.-]", "_", type(exc).__name__.lower())[:96] or "error"
    code = str(getattr(exc, "code", "") or default_code)
    if not re.fullmatch(r"[a-z0-9_.-]{1,96}", code):
        code = default_code
    result: dict[str, Any] = {"code": code, "exception_type": name}
    if _http_status(exc) is not None:
        result["status_code"] = _http_status(exc)
    if exc.__cause__ is not None:
        result["cause_type"] = re.sub(r"[^a-z0-9_.-]", "_", type(exc.__cause__).__name__.lower())[:96]
        # 素材解決・シナリオ検証の失敗は role/reason/field/check/counts だけを残す（本文やpromptは残さない）。
        result.update({f"cause_{key}": value for key, value in _safe_validation_reason(exc.__cause__).items()})
    validation_errors = _safe_validation_errors(exc)
    if validation_errors:
        result["validation_errors"] = validation_errors
        result["validation_issues"] = validation_errors
        result["validation_origin"] = _safe_validation_origin(exc)
    return result


_LOGGER = logging.getLogger(__name__)
_SAFE_PATH_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _render_state_path(path: tuple[Any, ...]) -> str:
    """state内の位置をキー名と添字だけで表す（値・不明なキーは出さない）。"""

    out = ""
    for part in path:
        if type(part) is int:
            out += f"[{part}]"
        else:
            text = str(part)
            out += ("." if out else "") + (text if _SAFE_PATH_SEGMENT.match(text) else "[redacted]")
    return out[:300]


def _unsafe_state_paths(value: Any, *, limit: int = 16) -> list[tuple[Any, ...]]:
    """Sequence保存（Canvas payload検証）で拒否されるキー/値の位置を返す。"""

    from .canvas import _safe_tree

    found: list[tuple[Any, ...]] = []

    def bad(node: Any) -> bool:
        try:
            _safe_tree(node, "state")
        except ValueError:
            return True
        return False

    def walk(path: tuple[Any, ...], node: Any) -> None:
        if len(found) >= limit or not bad(node):
            return
        if isinstance(node, Mapping):
            for key, child in node.items():
                if len(found) >= limit:
                    return
                if bad({key: None}):
                    found.append((*path, key))
                elif bad(child):
                    walk((*path, key), child)
        elif isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                if len(found) >= limit:
                    return
                if bad(child):
                    walk((*path, index), child)
        else:
            found.append(path)

    walk((), value)
    return found


def _prune_unsafe_state(state: Any, *, where: str) -> Any:
    """保存で拒否される箇所だけを外したコピーを返す（位置はキー名だけでログに残す）。"""

    paths = _unsafe_state_paths(state)
    if not paths:
        return state
    pruned = _copy(state)
    for path in paths:
        if not path:
            return pruned
        parent = pruned
        try:
            for part in path[:-1]:
                parent = parent[part]
            if isinstance(parent, dict):
                parent.pop(path[-1], None)
            elif isinstance(parent, list):
                parent[path[-1]] = None
        except (KeyError, IndexError, TypeError):
            continue
    _LOGGER.warning(
        "storyboard automation pruned unsafe state fields: where=%s paths=%s",
        where,
        ",".join(_render_state_path(path) for path in paths),
    )
    return pruned


_MAX_MODEL_RESOLUTION_RETRIES = 3


def _http_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    return status if type(status) is int and 100 <= status <= 599 else None


def _is_transient_model_resolution(exc: BaseException) -> bool:
    """Comfy /object_info の一時的な失敗で live catalog から選択modelが消えた時の失敗か。"""

    status = _http_status(exc)
    if status == 503:
        return True
    return status == 422 and isinstance(exc.__cause__, (KeyError, ValueError, TypeError))


def _safe_traceback_frames(exc: BaseException, *, limit: int = 14) -> list[str]:
    """例外の発生位置を file:line:関数 だけで返す（ローカル変数・本文・ソース行は出さない）。"""

    frames: list[str] = []
    for frame, lineno in traceback.walk_tb(exc.__traceback__):
        name = os.path.basename(frame.f_code.co_filename)
        frames.append(f"{name}:{lineno}:{frame.f_code.co_name}"[:160])
    return frames[-limit:]


def _planning_deadline_seconds() -> float:
    """空文字のpoll秒は未設定と同じ扱いにし、float()の裸ValueErrorを出さない。"""

    raw = os.environ.get("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", "1800")
    text = "" if raw is None else str(raw).strip()
    if not text:
        text = "1800"
    try:
        seconds = float(text)
    except (TypeError, ValueError) as exc:
        raise StoryboardAutomationError("Invalid automation deadline") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise StoryboardAutomationError("Invalid automation deadline")
    return seconds


def _json_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _bounded_json(value: Any, *, depth: int = 0) -> Any:
    """provenanceへ保存する値をJSON/サイズ面でboundedにする。"""

    if depth > 16:
        return "[depth-limit]"
    if isinstance(value, BaseModel):
        return _bounded_json(value.model_dump(mode="json"), depth=depth + 1)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:100_000]
    if isinstance(value, Mapping):
        return {
            str(key)[:160]: _bounded_json(child, depth=depth + 1)
            for key, child in list(value.items())[:256]
        }
    if isinstance(value, (list, tuple)):
        return [_bounded_json(child, depth=depth + 1) for child in list(value)[:256]]
    return _safe_text(value)


# stateへ残すcompile traceの1場面あたりの上限。全文traceはcompiler出力（Sequence item側）にあり、
# stateには再compile照合に要る項目と素材の識別子だけを残す（6場面で180KB上限を超えないため）。
_STATE_TRACE_BUDGET = 6_000
_STATE_TRACE_DROP_ORDER = ("shortcode", "appearance_continuity", "scene_formatter", "generation_settings")
_STATE_TRACE_REENTRY_KEYS = (
    "item_id",
    "contract_version",
    "trace_checksum",
    "compiled_prompt",
    "compiled_negative_prompt",
    "source",
    "model",
    "outfit_minimized",
)
_STATE_MATERIAL_IDENTITY_KEYS = (
    "role",
    "role_id",
    "namespace_path",
    "component_kind",
    "status",
    "component_id",
    "component_revision_id",
    "revision_id",
    "revision",
    "slug",
    "namespace",
    "label",
)


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))


def _state_trace(trace: Any) -> Any:
    """stateへ保存するtraceを予算内へ縮める。小さいtraceはそのまま残す。"""

    bounded = _bounded_json(trace)
    if not isinstance(bounded, dict) or _json_bytes(bounded) <= _STATE_TRACE_BUDGET:
        return bounded
    compact = dict(bounded)
    materials = compact.get("materials")
    if isinstance(materials, list):
        compact["materials"] = [
            {key: entry[key] for key in _STATE_MATERIAL_IDENTITY_KEYS if key in entry}
            for entry in materials
            if isinstance(entry, Mapping)
        ]
    for key in _STATE_TRACE_DROP_ORDER:
        if _json_bytes(compact) <= _STATE_TRACE_BUDGET:
            break
        compact.pop(key, None)
    if _json_bytes(compact) > _STATE_TRACE_BUDGET:
        # 残りは再compile照合の項目・素材識別子・短い値だけにする。
        compact = {
            key: value
            for key, value in compact.items()
            if key in _STATE_TRACE_REENTRY_KEYS
            or key == "materials"
            or (isinstance(value, (str, int, float, bool)) and _json_bytes(value) <= 200)
        }
    compact["state_compacted"] = True
    return compact


def _state_prompt_row(raw: Any) -> Any:
    """compiler出力1場面をstate保存用にする（prompt本文はそのまま、traceだけ縮める）。"""

    if not isinstance(raw, Mapping):
        return _bounded_json(raw)
    row = {str(key)[:160]: _bounded_json(value) for key, value in raw.items() if key != "trace"}
    if "trace" in raw:
        row["trace"] = _state_trace(raw.get("trace"))
    return row


def _slim_failed_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """失敗保存が大きすぎる時に、終端stateから再利用しない大きな中間結果を外す。"""

    slim = dict(state)
    compilation = slim.get("prompt_compilation")
    if isinstance(compilation, Mapping):
        kept = {key: compilation[key] for key in ("status", "job_ids", "compiler") if key in compilation}
        slim["prompt_compilation"] = {**kept, "state_dropped": True}
    planning = slim.get("planning")
    if isinstance(planning, Mapping) and _json_bytes(_bounded_json(slim)) > _MAX_STATE_BYTES:
        slim["planning"] = {
            key: planning[key]
            for key in ("status", "proposal_id", "proposal_checksum", "job_id")
            if key in planning
        }
    if isinstance(slim.get("last_error"), Mapping):
        slim["last_error"] = {**slim["last_error"], "state_slimmed": True}
    return slim


def _state_size_guard(state: Mapping[str, Any]) -> dict[str, Any]:
    value = _bounded_json(state)
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError) as exc:
        raise StoryboardAutomationError("automation metadata is not JSON serializable") from exc
    if len(encoded.encode("utf-8")) > _MAX_STATE_BYTES:
        raise StoryboardAutomationError("automation metadata is too large")
    return value


class StoryboardAutomationRequest(BaseModel):
    """単発automationのサーバー検証済み設定。"""

    model_config = ConfigDict(extra="forbid")

    sequence_id: str = Field(pattern=r"^seq_[A-Za-z0-9_-]{1,160}$")
    operation_idempotency_key: str = Field(
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )
    revision: int | None = Field(default=None, ge=1)
    seed: int | None = None
    image_model_selection_id: str | None = Field(default=None, max_length=200)
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    input_asset_ids: tuple[str, ...] = Field(default=(), max_length=3)
    variables: dict[str, Any] = Field(default_factory=dict)
    # Variation Programが抽選した素材を固定して企画へ渡す。抽選seedや
    # 重みは既存Programが管理し、automation側では受け取った値だけを保存する。
    material_selection: StoryboardMaterialSelection | None = None
    material_selection_seed: int | None = Field(default=None, ge=0, lt=1 << 63)
    material_selection_provenance: dict[str, Any] | None = None

    # Plannerは既存StoryboardPlanner/PromptStore境界を通り、独自LLM呼出しはしない。
    planner_direction: str | None = Field(default=None, max_length=2_000)
    planner_scene_count: int | None = Field(default=None, ge=1, le=_MAX_SCENES)
    planner_context: dict[str, Any] = Field(default_factory=dict)
    planner_provider_id: str | None = Field(default=None, max_length=64)
    planner_model_id: str | None = Field(default=None, max_length=128)
    planner_external_egress_approved: bool = False
    proposal: dict[str, Any] | None = None

    # 画像評価LLMは既存providerの注入hookを使う。無効なら評価stageをskipする。
    review_enabled: bool = False
    review_provider_id: str | None = Field(default=None, max_length=64)
    review_model_id: str | None = Field(default=None, max_length=128)
    review_criteria: str | None = Field(default=None, max_length=4_000)
    max_retries: int = Field(default=0, ge=0, le=_MAX_RETRIES)

    # 既存PostProcess/media helperの注入hook。未接続なら成功と扱わない。
    postprocess_enabled: bool = True
    # 指定時だけ既存 image_tool Run を作成する。Noneは旧hook互換用で、HTTP
    # routeは明示されたstagesをruntime adapterへ渡す。
    postprocess_stages: tuple[dict[str, Any], ...] | None = Field(default=None, max_length=2)
    postprocess_retry_failed: bool = False

    # 定期設定はdurable metadataだけを保存し、今回のrequestでは起動しない。
    schedule_enabled: bool = False
    schedule_interval_seconds: int | None = Field(default=None, ge=60, le=31_536_000)

    @model_validator(mode="before")
    @classmethod
    def material_aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source in ("materials", "variation_values", "variation_inputs", "four_values"):
            if source in data and "material_selection" not in data:
                data["material_selection"] = data[source]
            data.pop(source, None)
        if "material_selection" not in data:
            role_aliases = {
                "location": "location",
                "place": "location",
                "background": "location",
                "character": "character",
                "characters": "character",
                "outfit": "outfit",
                "emotion": "emotion",
                "expression": "emotion",
                "pose": "pose",
            }
            selected = {
                canonical: data[source]
                for source, canonical in role_aliases.items()
                if source in data
            }
            if all(role in selected for role in _MATERIAL_ROLES):
                data["material_selection"] = selected
                for source in role_aliases:
                    data.pop(source, None)
        return data

    @field_validator("sequence_id")
    @classmethod
    def sequence_id_safe(cls, value: str) -> str:
        value = str(value).strip()
        if not _SEQUENCE_ID_RE.fullmatch(value):
            raise ValueError("sequence_id is invalid")
        return value

    @field_validator("input_asset_ids")
    @classmethod
    def assets_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not _ASSET_ID_RE.fullmatch(value) for value in values):
            raise ValueError("input_asset_ids must contain opaque asset IDs")
        return values

    @model_validator(mode="after")
    def schedule_shape(self) -> StoryboardAutomationRequest:
        if self.schedule_enabled and self.schedule_interval_seconds is None:
            raise ValueError("schedule_interval_seconds is required when schedule_enabled is true")
        if (self.review_provider_id is None) != (self.review_model_id is None):
            raise ValueError("review provider and model must be supplied together")
        if (self.planner_provider_id is None) != (self.planner_model_id is None):
            raise ValueError("planner provider and model must be supplied together")
        if (self.review_enabled or self.review_criteria is not None) and self.review_criteria is not None:
            criteria = self.review_criteria.strip()
            if not criteria:
                raise ValueError("review_criteria must not be blank")
            object.__setattr__(self, "review_criteria", criteria)
        if self.postprocess_stages is not None:
            for index, stage in enumerate(self.postprocess_stages):
                if not isinstance(stage, Mapping):
                    raise ValueError(f"postprocess_stages[{index}] must be an object")
                allowed = {"operation", "parameters", "mask_asset_id"}
                if set(stage) - allowed:
                    raise ValueError("postprocess stage contains unsupported fields")
                operation = str(stage.get("operation") or "")
                if operation not in {"upscale", "mosaic"}:
                    raise ValueError("postprocess operation is invalid")
                if stage.get("parameters") is not None and not isinstance(
                    stage.get("parameters"), Mapping
                ):
                    raise ValueError("postprocess parameters must be an object")
                if operation == "mosaic" and stage.get("mask_asset_id") is not None:
                    mask_id = str(stage.get("mask_asset_id") or "")
                    if not _ASSET_ID_RE.fullmatch(mask_id):
                        raise ValueError("postprocess mask_asset_id is invalid")
        for field in _AUTOMATION_METADATA_FIELDS:
            value = getattr(self, field)
            if value is None:
                continue
            if field == "material_selection":
                value = value.model_dump(mode="json")
            try:
                reject_secret_or_path(value, f"automation.{field}")
            except ValueError as exc:
                raise PydanticCustomError(
                    f"automation_metadata_{field}_invalid",
                    "automation metadata contains a secret or path",
                ) from exc
        return self

    def semantic_payload(self) -> dict[str, Any]:
        """hook自身や時刻を含まない冪等性比較用設定。"""

        return self.model_dump(mode="json", exclude={"revision"})


def _automation_id(sequence_id: str, operation_key: str) -> str:
    return "sba_" + hashlib.sha256(f"{sequence_id}:{operation_key}".encode()).hexdigest()[:40]


def _retry_key(base: str, item_id: str, attempt: int) -> str:
    digest = hashlib.sha256(f"{base}:{item_id}:{attempt}".encode()).hexdigest()[:40]
    return f"storyboard-auto-retry-{digest}"


def _plan_key(base: str) -> str:
    candidate = f"{base}-plan"
    if len(candidate) <= 256:
        return candidate
    return "storyboard-auto-plan-" + hashlib.sha256(candidate.encode()).hexdigest()[:48]


def _hook_key(automation_id: str, stage: str, run_id: str) -> str:
    digest = hashlib.sha256(f"{automation_id}:{stage}:{run_id}".encode()).hexdigest()[:48]
    return f"storyboard-auto-{stage}-{digest}"


def _claim_id() -> str:
    return "claim_" + secrets.token_urlsafe(18)


def _schedule_time(value: Any) -> datetime | None:
    """保存済みschedule時刻を解釈し、naiveな期限はUTCとして扱う。"""

    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _scheduled_operation_key(base: str, run_number: int) -> str:
    """定期実行1回分のboundedな冪等キーを作る。"""

    candidate = f"{base}-schedule-{run_number}"
    if len(candidate) <= 256 and _OPERATION_KEY_RE.fullmatch(candidate):
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:48]
    return f"storyboard-schedule-{digest}"


def _claim_active(state: Mapping[str, Any]) -> bool:
    raw = state.get("claim_expires_at")
    if not isinstance(raw, str) or not raw:
        return False
    try:
        deadline = datetime.fromisoformat(raw)
    except ValueError:
        return False
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    return deadline > datetime.now(UTC)


def _claim_blocks_resume(state: Mapping[str, Any]) -> bool:
    """進行中のclaimを、lease内の別resumeが横取りしない。"""

    if state.get("claim_released") is True:
        # 解放済みのclaimは誰も保持していない。_persist は解放時に lease を
        # None へ正規化するが、旧Postgres serializer経由で復元した state は
        # 解放フラグと古い lease を両方持つことがある。その lease で resume を
        # 止めてはならない（receipt の checksum 照合が別途正当性を縛る）。
        return False
    if not _claim_active(state):
        return False
    stage = str(state.get("stage") or "")
    if stage in {
        "planning",
        "scenario_planning",
        "scene_selecting",
        "generating",
        "reviewing",
        "postprocessing",
        "scheduled_dispatching",
    }:
        return True
    if stage != "waiting_dependency":
        return False
    updated = _schedule_time(state.get("updated_at"))
    if updated is None:
        return True
    return datetime.now(UTC) - updated < timedelta(seconds=_WAITING_DEPENDENCY_RECLAIM_SECONDS)


def _callable_kwargs(method: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return dict(kwargs)
    allowed = set(inspect.signature(method).parameters)
    return {key: value for key, value in kwargs.items() if key in allowed}


async def _invoke_hook(hook: Any, kwargs: Mapping[str, Any]) -> Any:
    if not callable(hook):
        raise StoryboardAutomationUnavailable("automation hook is not configured")
    filtered = _callable_kwargs(hook, kwargs)
    try:
        value = hook(**filtered)
    except TypeError:
        # focused fakes may expose the simple positional seam.
        value = hook(
            kwargs.get("item"), kwargs.get("run"), kwargs.get("outputs"), kwargs.get("context")
        )
    return await _maybe(value)


def _run_output_ids(run: SequenceRun | None) -> list[str]:
    return [str(output.output_version_id) for output in (run.outputs if run is not None else ())]


def _run_prompt(run: SequenceRun | None) -> tuple[str, str, int | None, int | None]:
    request = getattr(run, "request", None)
    if request is None:
        return "", "", None, None
    requested_seed = getattr(request, "seed", None)
    actual_seed = requested_seed
    for output in getattr(run, "outputs", ()):
        metadata = getattr(output, "metadata", None)
        if not isinstance(metadata, Mapping):
            continue
        candidate = metadata.get("actual_seed", metadata.get("actualSeed", metadata.get("seed")))
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            actual_seed = candidate
            break
    return (
        _safe_text(getattr(request, "prompt", ""), 100_000),
        _safe_text(getattr(request, "negative_prompt", ""), 100_000),
        requested_seed,
        actual_seed,
    )


def _run_generation_trace(run: SequenceRun | None) -> dict[str, Any]:
    """Run入力とcanonical receiptを混同せずboundedに投影する。

    SequenceRun.requestはenrich前の入力である場合がある。実送信prompt/settings
    はRunStore側のreceipt projectionが提供した値だけをcanonicalとして記録し、
    receiptが無い間は ``unavailable`` を返して推測しない。
    """

    request = getattr(run, "request", None)
    if request is None:
        return {}
    values: dict[str, Any] = {}
    for target, names in (
        ("selection", ("selection",)),
        ("generation_settings", ("generation_settings", "settings")),
        ("prompt_component_bindings", ("prompt_component_bindings",)),
        ("image_semantics", ("image_semantics",)),
    ):
        for name in names:
            candidate = getattr(request, name, None)
            if candidate is not None:
                values[target] = _bounded_json(candidate)
                break
    values["prompt_origin"] = "sequence_run_request"
    canonical_prompt = getattr(run, "canonical_prompt", None)
    canonical_negative = getattr(run, "canonical_negative_prompt", None)
    canonical_settings = getattr(run, "canonical_generation_settings", None)
    canonical_selection = getattr(run, "canonical_image_selection", None)
    if isinstance(canonical_prompt, str):
        values["canonical_prompt"] = _safe_text(canonical_prompt, 100_000)
    else:
        values["canonical_prompt"] = None
    if isinstance(canonical_negative, str):
        values["canonical_negative_prompt"] = _safe_text(canonical_negative, 100_000)
    else:
        values["canonical_negative_prompt"] = None
    if canonical_settings is not None:
        values["canonical_generation_settings"] = _bounded_json(canonical_settings)
    else:
        values["canonical_generation_settings"] = None
    if canonical_selection is not None:
        values["canonical_image_selection"] = _bounded_json(canonical_selection)
    else:
        values["canonical_image_selection"] = None
    values["canonical_request_status"] = (
        "available"
        if any(value is not None for value in (
            canonical_prompt,
            canonical_negative,
            canonical_settings,
            canonical_selection,
        ))
        else "unavailable"
    )
    canonical: Any = None
    for owner in (run, request):
        if owner is None:
            continue
        for name in (
            "canonical_request",
            "canonical_request_json",
            "canonical_image_request",
            "canonical_image_request_json",
            "execution_request",
            "execution_request_json",
            "run_receipt",
        ):
            candidate = owner.get(name) if isinstance(owner, Mapping) else getattr(owner, name, None)
            if isinstance(candidate, Mapping):
                canonical = candidate
                break
        if canonical is not None:
            break
    values["canonical_run_request"] = _bounded_json(canonical) if canonical is not None else None
    if canonical is not None:
        values["canonical_request_status"] = "available"
    return values


def _config_payload(request: StoryboardAutomationRequest) -> dict[str, Any]:
    return _bounded_json(
        {
            "seed": request.seed,
            "image_model_selection_id": request.image_model_selection_id,
            "generation_settings": request.generation_settings,
            "input_asset_ids": list(request.input_asset_ids),
            "variables": request.variables,
            "material_selection": (
                request.material_selection.model_dump(mode="json")
                if request.material_selection is not None
                else None
            ),
            "material_selection_seed": request.material_selection_seed,
            "material_selection_provenance": request.material_selection_provenance,
            "planner_direction": request.planner_direction,
            "planner_scene_count": request.planner_scene_count,
            "planner_context": request.planner_context,
            "planner_provider_id": request.planner_provider_id,
            "planner_model_id": request.planner_model_id,
            "planner_external_egress_approved": request.planner_external_egress_approved,
            "proposal": request.proposal,
            "review_enabled": request.review_enabled,
            "review_provider_id": request.review_provider_id,
            "review_model_id": request.review_model_id,
            "review_criteria": request.review_criteria,
            "max_retries": request.max_retries,
            "postprocess_enabled": request.postprocess_enabled,
            "postprocess_stages": request.postprocess_stages,
            "postprocess_retry_failed": request.postprocess_retry_failed,
            "schedule_enabled": request.schedule_enabled,
            "schedule_interval_seconds": request.schedule_interval_seconds,
        }
    )


class StoryboardAutomationService:
    """Sequenceのdurable metadataへ単発pipelineの進行を投影する。"""

    def __init__(
        self,
        sequence_service: Any,
        *,
        planner: Any = None,
        reviewer: StoryboardAutomationReviewer | Callable[..., Any] | None = None,
        postprocessor: StoryboardAutomationPostprocessor | Callable[..., Any] | None = None,
        material_selector: StoryboardAutomationMaterialSelector | Callable[..., Any] | None = None,
        prompt_compiler: StoryboardAutomationPromptCompiler | Callable[..., Any] | None = None,
        clock: Callable[[], str] = _now,
        child_service_factory: Callable[..., Any] | None = None,
        scenario_writer: Any = None,
    ) -> None:
        self.sequence_service = sequence_service
        self.planner = planner
        self.reviewer = reviewer
        self.postprocessor = postprocessor
        # Worker coordinatorが既存Variation storeの抽選を注入する seam。
        # 未注入時に新しいDB/storeやrandom fallbackは作らない。
        self.material_selector = material_selector
        self.prompt_compiler = prompt_compiler
        self.clock = clock
        self.child_service_factory = child_service_factory
        # シナリオ先行（Stage A/B）のLLM seam。未注入なら従来の1回planner経路。
        self.scenario_writer = scenario_writer
        # 同一API process内のstart/resume競合を直列化する。Postgres側では
        # Sequence revision CASも併用され、別processのstale writerを拒否する。
        self._persist_locks: dict[str, asyncio.Lock] = {}

    async def _get_sequence(self, sequence_id: str) -> SequenceSnapshot | None:
        getter = getattr(self.sequence_service, "get", None) or getattr(
            self.sequence_service, "get_sequence", None
        )
        if not callable(getter):
            raise StoryboardAutomationUnavailable("Sequence persistence is not configured")
        return await _maybe(getter(sequence_id))

    async def _persist(
        self,
        sequence_id: str,
        state: Mapping[str, Any],
        *,
        expected_claim: str | None = None,
        allow_replace: bool = False,
    ) -> SequenceSnapshot:
        lock = self._persist_locks.setdefault(sequence_id, asyncio.Lock())
        async with lock:
            current = await self._get_sequence(sequence_id)
            if current is None:
                raise StoryboardAutomationNotFound("Sequence not found")
            provenance = dict(current.provenance or {})
            stored = provenance.get(AUTOMATION_PROVENANCE_KEY)
            expected_revision = state.get("state_revision")
            claim_value = state.get("claim_id") if expected_claim is None else expected_claim
            expected_claim = str(claim_value or "")
            if isinstance(stored, Mapping):
                stored_revision = stored.get("state_revision")
                stored_claim = str(stored.get("claim_id") or "")
                if expected_revision is None:
                    stored_stage = str(stored.get("stage") or "")
                    replaceable = stored_stage in {"completed", "failed", "scheduled"}
                    same_automation = str(stored.get("automation_id") or "") == str(
                        state.get("automation_id") or ""
                    )
                    if (
                        not allow_replace
                        or not replaceable
                        or (
                            same_automation
                            and stored_stage not in {"scheduled", "completed", "failed"}
                        )
                    ):
                        # 初回claimは進行中stateを上書きせず、競合を呼出し元へ返す。
                        raise SequenceConflict("automation state claim is stale")
                if stored_revision != expected_revision or stored_claim != expected_claim:
                    if expected_revision is not None:
                        raise SequenceConflict("automation state claim is stale")
            elif expected_revision is not None:
                raise SequenceConflict("automation state was replaced")
            next_revision = current.revision + 1
            # updater が成功するまで呼出し元の state は変えない。CAS 競合時に
            # 未保存の state_revision / lease が残ると、後続の claim 解放が
            # 必ず stale 扱いになる。
            pending = dict(state)
            pending["state_revision"] = next_revision
            pending["claim_expires_at"] = (
                None
                if pending.get("claim_released")
                else (datetime.now(UTC) + timedelta(seconds=_CLAIM_LEASE_SECONDS)).isoformat()
            )
            # Sequence保存はCanvas payload検証でpath/secret形の値を拒否し、失敗保存まで落ちる
            # （run 5）。拒否される箇所だけ外して保存し、位置はキー名だけでログに残す。
            pending = _prune_unsafe_state(pending, where="persist")
            provenance[AUTOMATION_PROVENANCE_KEY] = _state_size_guard(pending)
            updater = getattr(self.sequence_service, "update", None)
            if not callable(updater):
                raise StoryboardAutomationUnavailable("Sequence update is not configured")
            result = await _maybe(
                updater(sequence_id, {"revision": current.revision, "provenance": provenance})
            )
            state["state_revision"] = pending["state_revision"]
            state["claim_expires_at"] = pending["claim_expires_at"]
            return result

    async def get(self, sequence_id: str) -> dict[str, Any] | None:
        sequence = await self._get_sequence(sequence_id)
        if sequence is None:
            raise StoryboardAutomationNotFound("Sequence not found")
        state = (sequence.provenance or {}).get(AUTOMATION_PROVENANCE_KEY)
        return _copy(state) if isinstance(state, Mapping) else None

    async def _claim_resume(self, state: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        """再開時に旧workerをfenceしてから副作用hookを実行する。"""

        try:
            current = await self.get(str(state.get("sequence_id") or ""))
        except Exception:
            return _copy(state), False
        if current is not None and _claim_blocks_resume(current):
            # 別processが外部provider/CAS hook中、または完了済み企画の適用中なら、
            # lease満了前に横取りして二重送信しない。waiting_dependencyは
            # 更新が止まったclaimだけを期限前に回収できる。
            return _copy(current), False
        claimed = _copy(state)
        previous_claim = str(claimed.get("claim_id") or "")
        claimed["claim_id"] = _claim_id()
        claimed["claim_released"] = False
        claimed["claim_generation"] = int(claimed.get("claim_generation") or 0) + 1
        claimed["updated_at"] = self.clock()
        try:
            await self._persist(
                str(claimed.get("sequence_id") or ""),
                claimed,
                expected_claim=previous_claim,
            )
        except SequenceConflict:
            try:
                winner = await self.get(str(claimed.get("sequence_id") or ""))
            except Exception:
                winner = None
            return (_copy(winner) if winner is not None else _copy(state)), False
        except Exception:
            return _copy(state), False
        return claimed, True

    async def _release_claim(self, sequence_id: str, state: dict[str, Any]) -> None:
        """queue待ちの所有権を解放し、完了後の明示resumeを許可する。"""

        previous_claim = str(state.get("claim_id") or "")
        state["claim_id"] = ""
        state["claim_released"] = True
        state["claim_expires_at"] = None
        state["updated_at"] = self.clock()
        await self._persist(sequence_id, state, expected_claim=previous_claim)

    async def _release_owned_claim(self, sequence_id: str, state: dict[str, Any]) -> None:
        """このresumeが残したclaimだけを解放する。勝者のclaimは上書きしない。"""

        owned_claim = str(state.get("claim_id") or "")
        if state.get("claim_released") is True or not owned_claim:
            return
        # 競合後の local state には未保存の変更が混ざる。保存済み state を
        # 読み直し、claim がまだ自分のものなら claim 欄だけを解放する。
        try:
            stored = await self.get(sequence_id)
        except Exception:
            return
        if (
            stored is None
            or stored.get("claim_released") is True
            or str(stored.get("claim_id") or "") != owned_claim
        ):
            return
        released = _copy(stored)
        try:
            await self._release_claim(sequence_id, released)
        except SequenceConflict:
            return
        state["claim_id"] = released["claim_id"]
        state["claim_released"] = released["claim_released"]
        state["claim_expires_at"] = released["claim_expires_at"]
        state["state_revision"] = released.get("state_revision")

    @staticmethod
    def _state_request(state: Mapping[str, Any]) -> StoryboardAutomationRequest:
        config = dict(state.get("config") or {})
        return StoryboardAutomationRequest(
            sequence_id=str(state.get("sequence_id") or ""),
            operation_idempotency_key=str(state.get("operation_idempotency_key") or ""),
            **config,
        )

    async def start(
        self, request: StoryboardAutomationRequest | Mapping[str, Any]
    ) -> dict[str, Any]:
        request = (
            request
            if isinstance(request, StoryboardAutomationRequest)
            else StoryboardAutomationRequest.model_validate(request)
        )
        sequence = await self._get_sequence(request.sequence_id)
        if sequence is None:
            raise StoryboardAutomationNotFound("Sequence not found")
        if request.revision is not None and int(request.revision) != sequence.revision:
            raise StoryboardAutomationConflict("sequence changed; reload before automation start")
        if request.proposal is None and request.planner_direction:
            from .storyboard_planner import STORYBOARD_PLANNER_MAX_SCENES

            requested_scenes = int(request.planner_scene_count or len(sequence.items) or 1)
            if requested_scenes > STORYBOARD_PLANNER_MAX_SCENES:
                raise StoryboardAutomationError(
                    f"planner_scene_count must be at most {STORYBOARD_PLANNER_MAX_SCENES} "
                    f"for planned storyboards (got {requested_scenes})"
                )
        automation_id = _automation_id(request.sequence_id, request.operation_idempotency_key)
        digest = _json_digest(request.semantic_payload())
        existing = (sequence.provenance or {}).get(AUTOMATION_PROVENANCE_KEY)
        state: dict[str, Any] | None = None
        if isinstance(existing, Mapping):
            same_key = (
                str(existing.get("operation_idempotency_key") or "")
                == request.operation_idempotency_key
            )
            if same_key and str(existing.get("request_digest") or "") != digest:
                if str(existing.get("stage") or "") == "scheduled":
                    # schedule-only metadata may be completed by a later start
                    # using the same operation key and full pipeline settings.
                    state = self._initial_state(request, automation_id, digest)
                    scheduled = existing.get("schedule")
                    if isinstance(scheduled, Mapping):
                        state["schedule"] = _copy(scheduled)
                        state["config"]["schedule_enabled"] = bool(scheduled.get("enabled"))
                        state["config"]["schedule_interval_seconds"] = scheduled.get(
                            "interval_seconds"
                        )
                else:
                    raise StoryboardAutomationConflict(
                        "automation key was reused with different content"
                    )
            elif not same_key and str(existing.get("stage") or "") not in {
                "completed",
                "failed",
                "scheduled",
            }:
                raise StoryboardAutomationConflict(
                    "another automation is already in progress for this Sequence"
                )
            if same_key and str(existing.get("stage") or "") == "completed":
                return _copy(existing)
            if same_key and state is None:
                # startは冪等replay。進行中/失敗中の副作用を二重実行せず、
                # 明示resumeがdurable claimを取り直す。
                return _copy(existing)
            if not same_key:
                state = self._initial_state(request, automation_id, digest)
        else:
            state = self._initial_state(request, automation_id, digest)
        assert state is not None
        state["updated_at"] = self.clock()
        try:
            await self._persist(request.sequence_id, state, allow_replace=True)
        except SequenceConflict:
            winner = await self.get(request.sequence_id)
            if winner is not None and str(winner.get("automation_id")) == automation_id:
                if winner.get("request_digest") != digest:
                    raise StoryboardAutomationConflict("automation key was reused with different content")
                return _copy(winner)
            raise
        return await self._drive(state, request=request)

    async def resume(
        self, sequence_id: str, operation_idempotency_key: str | None = None
    ) -> dict[str, Any]:
        state = await self.get(sequence_id)
        if state is None:
            raise StoryboardAutomationNotFound("automation state not found")
        if (
            operation_idempotency_key is not None
            and str(state.get("operation_idempotency_key")) != operation_idempotency_key
        ):
            raise StoryboardAutomationConflict("automation key does not match the stored state")
        stage = str(state.get("stage") or "")
        pending_initial = (
            stage == "scheduled"
            and state.get("generation_started") is False
            and isinstance(state.get("planning"), Mapping)
            and state["planning"].get("status") == "applied"
            and isinstance(state.get("prompt_compilation"), Mapping)
            and state["prompt_compilation"].get("status") == "completed"
        )
        if stage == "completed" or (stage == "scheduled" and not pending_initial):
            # schedule-only PUTは設定保存だけであり、completed replayも
            # resumeが不要なrevision/hook副作用を起こしてはならない。
            return _copy(state)
        if stage == "waiting_dependency" and state.get("dependency") == "material_selector":
            # 素材待ちの親を旧素材で通常生成せず、同じ定期dispatchから再開する。
            claimed = await self.claim_schedule_due(sequence_id)
            return await self.start_scheduled(claimed) if claimed is not None else _copy(state)
        try:
            request = self._state_request(state)
        except ValidationError as exc:
            raise StoryboardAutomationInvalidSavedRequest(exc) from exc
        state, owns_claim = await self._claim_resume(state)
        if not owns_claim:
            return _copy(state)
        return await self._drive(state, request=request)

    async def configure_schedule(
        self,
        sequence_id: str,
        *,
        operation_idempotency_key: str,
        enabled: bool,
        interval_seconds: int | None,
        recipe_updates: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not _OPERATION_KEY_RE.fullmatch(operation_idempotency_key):
            raise StoryboardAutomationError("operation_idempotency_key is invalid")
        if enabled and (interval_seconds is None or not 60 <= int(interval_seconds) <= 31_536_000):
            raise StoryboardAutomationError("schedule interval is invalid")
        recipe = dict(recipe_updates or {})
        allowed_recipe = {"planner_provider_id", "planner_model_id", "planner_external_egress_approved", "planner_scene_count", "image_model_selection_id"}
        if set(recipe) - allowed_recipe:
            raise StoryboardAutomationError("schedule recipe contains unsupported fields")
        if ("planner_provider_id" in recipe) != ("planner_model_id" in recipe):
            raise StoryboardAutomationError("schedule planner provider and model must be supplied together")
        state = await self.get(sequence_id)
        if state is None:
            state = {
                "schema_version": AUTOMATION_SCHEMA_VERSION,
                "automation_id": _automation_id(sequence_id, operation_idempotency_key),
                "sequence_id": sequence_id,
                "operation_idempotency_key": operation_idempotency_key,
                "request_digest": "scheduled-only",
                "stage": "scheduled",
                "config": {
                    "seed": None,
                    "image_model_selection_id": None,
                    "generation_settings": {},
                    "input_asset_ids": [],
                    "variables": {},
                    "material_selection": None,
                    "material_selection_seed": None,
                    "material_selection_provenance": None,
                    "planner_direction": None,
                    "planner_scene_count": None,
                    "planner_context": {},
                    "planner_provider_id": None,
                    "planner_model_id": None,
                    "proposal": None,
                    "review_enabled": False,
                    "review_provider_id": None,
                    "review_model_id": None,
                    "review_criteria": None,
                    "max_retries": 0,
                    "postprocess_enabled": False,
                    "postprocess_stages": None,
                    "postprocess_retry_failed": False,
                    "schedule_enabled": enabled,
                    "schedule_interval_seconds": interval_seconds,
                },
                "planning": {"status": "not_started"},
                "generation_started": False,
                "scenes": [],
                "created_at": self.clock(),
            }
        elif str(state.get("operation_idempotency_key")) != operation_idempotency_key:
            if str(state.get("stage") or "") not in {"completed", "failed", "scheduled"}:
                raise StoryboardAutomationConflict("another automation owns this Sequence")
            # 定期設定の保存は既存の企画・生成レシピや実行履歴を置き換えない。
        state.setdefault("claim_id", _claim_id())
        state.setdefault("claim_generation", 0)
        previous_schedule = state.get("schedule") if isinstance(state.get("schedule"), Mapping) else {}
        schedule_payload = {"enabled": bool(enabled), "interval_seconds": interval_seconds}
        if recipe:
            schedule_payload["recipe_updates"] = recipe
        if previous_schedule.get("configuration_key") == operation_idempotency_key:
            if previous_schedule.get("configuration_payload") != schedule_payload:
                raise StoryboardAutomationConflict("schedule key was reused with different content")
            return _copy(state)
        previous_next_due = _schedule_time(previous_schedule.get("next_due_at"))
        next_due = (
            previous_next_due
            if enabled and previous_next_due is not None and previous_next_due > datetime.now(UTC)
            else datetime.now(UTC) + timedelta(seconds=int(interval_seconds))
            if enabled and interval_seconds is not None
            else None
        )
        state["schedule"] = {
            "enabled": bool(enabled),
            "interval_seconds": int(interval_seconds) if interval_seconds is not None else None,
            "configuration_key": operation_idempotency_key,
            "configuration_payload": schedule_payload,
            "status": "configured_unstarted",
            "started": bool(previous_schedule.get("started", False)),
            "dispatch": "existing_worker_due_event",
            "run_number": int(previous_schedule.get("run_number") or 0),
            "next_due_at": next_due.isoformat() if next_due is not None else None,
            "last_due_at": previous_schedule.get("last_due_at"),
            **{
                key: previous_schedule[key]
                for key in ("child_sequence_id", "child_operation_idempotency_key")
                if key in previous_schedule
            },
        }
        state["config"] = {
            **dict(state.get("config") or {}),
            **recipe,
            "schedule_enabled": bool(enabled),
            "schedule_interval_seconds": int(interval_seconds)
            if interval_seconds is not None
            else None,
        }
        try:
            StoryboardAutomationRequest.model_validate({
                "sequence_id": sequence_id,
                "operation_idempotency_key": str(state.get("operation_idempotency_key") or operation_idempotency_key),
                **state["config"],
            })
        except (TypeError, ValueError) as exc:
            raise StoryboardAutomationError("schedule recipe is invalid") from exc
        if str(state.get("stage") or "") == "scheduled":
            # schedule-only metadata does not own an external hook/Run yet;
            # release its temporary claim so due dispatch can claim atomically.
            state["claim_id"] = ""
            state["claim_released"] = True
        state["updated_at"] = self.clock()
        await self._persist(sequence_id, state, allow_replace=True)
        return _copy(state)

    async def claim_schedule_due(
        self,
        sequence_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """既存Sequence revision CASで一度だけschedule dueをclaimする。"""

        state = await self.get(sequence_id)
        if state is None:
            raise StoryboardAutomationNotFound("automation state not found")
        schedule = state.get("schedule") if isinstance(state.get("schedule"), Mapping) else {}
        if schedule.get("enabled") is not True:
            return None
        child_id = schedule.get("child_sequence_id")
        if child_id and str(state.get("stage") or "") != "scheduled_dispatching":
            child = await self.get(str(child_id))
            if child is None or str(child.get("stage") or "") not in {"completed", "failed"}:
                return None
        current_stage = str(state.get("stage") or "")
        waiting_for_materials = (
            current_stage == "waiting_dependency"
            and state.get("dependency") == "material_selector"
            and schedule.get("status") == "dispatching"
        )
        if waiting_for_materials and _claim_blocks_resume(state):
            return None
        if current_stage == "failed" and not schedule.get("started"):
            # 初回seriesが失敗中のまま次回を作らない。通常resumeで
            # 初回が完了すれば、保存済みdueをworkerが改めて処理する。
            return None
        if current_stage in {
            "planning",
            "generating",
            "reviewing",
            "postprocessing",
            "waiting_dependency",
        } and not waiting_for_materials:
            return None
        if current_stage == "scheduled_dispatching" and _claim_active(state):
            # Dispatcher crash recovery is allowed only after the durable
            # claim lease expires; an active claim is fenced to avoid a second
            # recurring Run while the original process is still dispatching.
            return None
        current_time = now.astimezone(UTC) if isinstance(now, datetime) else datetime.now(UTC)
        due_at = _schedule_time(schedule.get("next_due_at"))
        if due_at is None:
            interval = schedule.get("interval_seconds")
            if isinstance(interval, bool) or not isinstance(interval, int) or interval < 60:
                return None
            due_at = _schedule_time(state.get("updated_at")) or current_time
            due_at = due_at + timedelta(seconds=interval)
        if due_at > current_time:
            return None
        try:
            current_run_number = int(schedule.get("run_number") or 0)
        except (TypeError, ValueError):
            return None
        recovering_dispatch = waiting_for_materials or (current_stage == "scheduled_dispatching" and not _claim_active(state))
        stored_operation_key = str(schedule.get("next_operation_idempotency_key") or "")
        if recovering_dispatch and current_run_number > 0 and _OPERATION_KEY_RE.fullmatch(
            stored_operation_key
        ):
            # 期限切れdispatcherの再claimは、既に外部Runへ渡した可能性がある
            # operation keyとrun_numberを再利用する。同じkeyを維持しないと
            # seed/idempotencyが変わり、crash後に別Runを生成してしまう。
            run_number = current_run_number
            operation_key = stored_operation_key
        else:
            run_number = current_run_number + 1
            operation_key = _scheduled_operation_key(
                f"{sequence_id}-{state.get('operation_idempotency_key') or 'storyboard'}", run_number
            )
        previous_claim = str(state.get("claim_id") or "")
        claimed = _copy(state)
        claimed["stage"] = "scheduled_dispatching"
        claimed["claim_id"] = _claim_id()
        claimed["claim_released"] = False
        claimed["claim_generation"] = int(state.get("claim_generation") or 0) + 1
        claimed["updated_at"] = self.clock()
        claimed["schedule"] = {
            **dict(schedule),
            **({"child_stage": str(child.get("stage") or "")} if child_id and current_stage != "scheduled_dispatching" else {}),
            "status": "dispatching",
            "run_number": run_number,
            "last_due_at": current_time.isoformat(),
            "next_operation_idempotency_key": operation_key,
            "dispatch_claim_id": claimed["claim_id"],
        }
        try:
            await self._persist(
                sequence_id,
                claimed,
                expected_claim=previous_claim,
            )
        except SequenceConflict:
            return None
        return _copy(claimed)

    async def _refresh_material_selection(
        self, state: Mapping[str, Any], *, operation_idempotency_key: str
    ) -> dict[str, Any] | None:
        """定期実行1回分の素材抽選を既存Variation storeへ委譲する。"""

        config = dict(state.get("config") or {}) if isinstance(state.get("config"), Mapping) else {}
        provenance = dict(state.get("material_selection_provenance") or config.get("material_selection_provenance") or {})
        source_preset_ref = provenance.get("source_preset_reference")
        # 今回のscheduleは全4項目randomでfresh drawするため、古いmanual character参照を定期実行設定へ足さない
        selector = self.material_selector
        if selector is None:
            raise StoryboardAutomationUnavailable("Storyboard material selector is not configured")
        planner_direction = config.get("planner_direction")
        result = await _invoke_hook(
            selector,
            {
                "sequence_id": str(state.get("sequence_id") or ""),
                "story_id": str(state.get("sequence_id") or ""),
                "source_preset": source_preset_ref,
                "planner_direction": planner_direction,
                "operation_idempotency_key": operation_idempotency_key,
                "context": {
                    "automation_id": str(state.get("automation_id") or ""),
                    "source_preset": source_preset_ref,
                    "planner_direction": planner_direction,
                    "operation_idempotency_key": operation_idempotency_key,
                },
            },
        )
        if not isinstance(result, Mapping):
            raise StoryboardAutomationUnavailable("Storyboard material selector returned no selection")
        selected = result.get("material_selection")
        if selected is None:
            raise StoryboardAutomationUnavailable("Storyboard material selector returned no selection")
        res_provenance = dict(result.get("material_selection_provenance") or {})
        if source_preset_ref and "source_preset_reference" not in res_provenance:
            res_provenance["source_preset_reference"] = source_preset_ref
        return {
            "material_selection": _bounded_json(selected),
            "material_selection_seed": result.get("material_selection_seed"),
            "material_selection_provenance": res_provenance,
        }

    async def start_scheduled(self, claimed: Mapping[str, Any]) -> dict[str, Any]:
        """親のclaimを保ち、各回を既存Sequence作成と通常pipelineへ接続する。"""
        sequence_id = str(claimed.get("sequence_id") or "")
        schedule = dict(claimed.get("schedule") or {})
        operation_key = str(schedule.get("next_operation_idempotency_key") or "")
        claim_id = str(claimed.get("claim_id") or "")
        if not sequence_id or not _OPERATION_KEY_RE.fullmatch(operation_key) or not claim_id:
            raise StoryboardAutomationConflict("scheduled automation claim is invalid")
        current = await self.get(sequence_id)
        if current is None or current.get("claim_id") != claim_id or current.get("stage") != "scheduled_dispatching":
            return _copy(current or dict(claimed))
        parent = _copy(current)
        schedule = dict(parent.get("schedule") or {})
        selected = schedule.get("pending_selection")
        if selected is None:
            try:
                selected = await self._refresh_material_selection(parent, operation_idempotency_key=operation_key)
                if selected is None:
                    raise StoryboardAutomationUnavailable("Storyboard material selector is not configured")
            except Exception as exc:
                parent["stage"] = "waiting_dependency"
                parent["dependency"] = "material_selector"
                parent["last_error"] = _safe_error(exc)
                parent["updated_at"] = self.clock()
                await self._persist(sequence_id, parent, expected_claim=claim_id)
                return _copy(parent)
            parent.pop("dependency", None)
            parent.pop("last_error", None)
            schedule["pending_selection"] = selected
            parent["schedule"] = schedule
            await self._persist(sequence_id, parent, expected_claim=claim_id)

        source = await self._get_sequence(sequence_id)
        if source is None:
            raise StoryboardAutomationNotFound("Sequence not found")
        items = []
        for index, item in enumerate(source.items):
            entry = _fresh_branch_item_payload(item)
            entry["item_id"] = "sqi_" + hashlib.sha256(f"{operation_key}:{index}".encode()).hexdigest()[:24]
            entry["overrides"].pop("storyboard_planner_scene.v1", None)
            items.append(entry)
        payload = {
            "title": f"{source.title[:95]} ({schedule.get('run_number', 0)})",
            "summary": "", "image_model_selection_id": source.image_model_selection_id,
            "common_presets": source.common_presets, "common_overrides": source.common_overrides,
            "variables": source.variables, "variable_bindings": source.variable_bindings,
            "bindings": source.bindings, "items": items,
            "provenance": {"storyboard_schedule_parent": {"sequence_id": sequence_id, "operation_idempotency_key": operation_key}},
        }
        creator = getattr(self.sequence_service, "create", None)
        if not callable(creator):
            raise StoryboardAutomationUnavailable("Sequence creation is not configured")
        child = await _maybe(creator(payload, operation_idempotency_key=operation_key))
        child_id = child.id
        schedule["child_sequence_id"] = child_id
        schedule["child_operation_idempotency_key"] = operation_key
        parent["schedule"] = schedule
        await self._persist(sequence_id, parent, expected_claim=claim_id)
        config = dict(parent.get("config") or {})
        config.update(selected)
        config.update({"schedule_enabled": False, "schedule_interval_seconds": None, "proposal": None})
        context = dict(config.get("planner_context") or {})
        for key in ("character_name", "characterName", "base_positive", "basePositive", "identity_component_refs", "identityComponentRefs", "character_id", "characterId", "character_alias", "characterAlias", "aliases", "characterAliases"):
            context.pop(key, None)
        config["planner_context"] = context
        child_service = self.child_service_factory(child_id, {"config": config}) if self.child_service_factory else self
        child_state = await child_service.get(child_id)
        if child_state is None:
            child_state = await child_service.start(StoryboardAutomationRequest(
                sequence_id=child_id, operation_idempotency_key=operation_key, **config
            ))
        elif str(child_state.get("operation_idempotency_key") or "") != operation_key:
            raise StoryboardAutomationConflict("scheduled child belongs to another operation")
        elif str(child_state.get("stage") or "") not in {"completed", "failed"}:
            child_state = await child_service.resume(child_id, operation_key)
        schedule.pop("pending_selection", None)
        schedule.update({
            "status": "configured_unstarted", "started": True,
            "child_stage": str(child_state.get("stage") or ""),
            "next_due_at": (datetime.now(UTC) + timedelta(seconds=int(schedule["interval_seconds"]))).isoformat(),
        })
        parent["schedule"] = schedule
        parent["stage"] = "scheduled"
        parent["claim_id"] = ""
        parent["claim_released"] = True
        parent["updated_at"] = self.clock()
        await self._persist(sequence_id, parent, expected_claim=claim_id)
        return _copy(parent)

    @staticmethod
    def _initial_state(
        request: StoryboardAutomationRequest, automation_id: str, digest: str
    ) -> dict[str, Any]:
        next_due = (
            datetime.now(UTC) + timedelta(seconds=int(request.schedule_interval_seconds))
            if request.schedule_enabled and request.schedule_interval_seconds is not None
            else None
        )
        return {
            "schema_version": AUTOMATION_SCHEMA_VERSION,
            "automation_id": automation_id,
            "sequence_id": request.sequence_id,
            "operation_idempotency_key": request.operation_idempotency_key,
            "request_digest": digest,
            "claim_id": _claim_id(),
            "claim_generation": 0,
            "state_revision": None,
            "stage": "planning",
            "config": _config_payload(request),
            "materials": {
                "selection": (
                    request.material_selection.model_dump(mode="json")
                    if request.material_selection is not None
                    else None
                ),
                "selection_seed": request.material_selection_seed,
                "provenance": request.material_selection_provenance,
            },
            "planning": {"status": "pending"},
            "generation_started": False,
            "scenes": [],
            "schedule": {
                "enabled": bool(request.schedule_enabled),
                "interval_seconds": request.schedule_interval_seconds,
                "status": "configured_unstarted" if request.schedule_enabled else "disabled",
                "started": False,
                "dispatch": "existing_worker_due_event",
                "run_number": 0,
                "next_due_at": next_due.isoformat() if next_due is not None else None,
                "last_due_at": None,
            },
            "created_at": _now(),
            "updated_at": _now(),
        }

    # --- シナリオ先行（Stage A: シナリオ → Stage B: 場面選定 → Stage C: 既存planner） ---
    def _scenario_mode(self, state: Mapping[str, Any], request: StoryboardAutomationRequest) -> bool:
        if state.get("scenario_mode") is True:
            return True
        planning = state.get("planning") if isinstance(state.get("planning"), Mapping) else {}
        # 旧経路で企画jobを凍結済みのrunは途中で切り替えない。
        return bool(
            self.scenario_writer is not None
            and request.planner_direction
            and request.proposal is None
            and planning.get("status") == "pending"
            and not planning.get("request")
        )

    async def _wait_scenario_dependency(
        self, state: dict[str, Any], request: StoryboardAutomationRequest, dependency: str
    ) -> bool:
        state["stage"] = "waiting_dependency"
        state["dependency"] = dependency
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        await self._release_claim(request.sequence_id, state)
        return False

    async def _scenario_stages(
        self,
        state: dict[str, Any],
        request: StoryboardAutomationRequest,
        sequence: SequenceSnapshot,
    ) -> bool:
        """Stage A/B を進める。Falseなら依存待ちで保存済み（呼出し元はそのまま返す）。"""

        from .storyboard_materials import StoryboardMaterialResolutionError
        from .storyboard_scenario import (
            StoryboardScenario,
            StoryboardScenarioValidationError,
            scenario_state_fields,
            scenario_violation_text,
            validate_storyboard_scenario,
        )
        from .storyboard_scenario_prompts import (
            StoryboardScenarioPromptError,
            material_identity_options,
            scenario_prompt,
            scene_selection_prompt,
        )
        from .storyboard_scenario_runtime import parse_scene_selection_output, scenario_stage_key
        from .storyboard_scene_selection import (
            StoryboardSceneSelectionError,
            select_scene_materials,
        )

        state["scenario_mode"] = True
        has_scenario = isinstance(state.get("scenario"), Mapping)
        if has_scenario and isinstance(state.get("scene_selection"), list) and isinstance(state.get("scene_materials"), list):
            return True
        writer = self.scenario_writer
        if writer is None:
            return await self._wait_scenario_dependency(state, request, "storyboard_scenario_writer")
        scene_count = int(request.planner_scene_count or len(sequence.items) or 1)
        direction = str(request.planner_direction or "")
        stage = "scene_selecting" if has_scenario else "scenario_planning"
        stored_job = state.get("scenario_job") if isinstance(state.get("scenario_job"), Mapping) else {}

        def stored_attempt(current: str) -> int:
            if stored_job.get("stage") != current:
                return 1
            value = stored_job.get("attempt")
            return value if isinstance(value, int) and 1 <= value <= _SCENARIO_STAGE_ATTEMPTS else 1

        def stored_job_id(current: str, attempt: int = 1) -> str | None:
            # 保存済みjobはそのstage・attemptのものだけを再利用する（resume時に作り直さない）。
            if stored_job.get("stage") != current or stored_attempt(current) != attempt:
                return None
            value = stored_job.get("job_id")
            return str(value) if value else None

        pending_attempt: dict[str, Any] = {}
        retryable = (
            StoryboardScenarioValidationError,
            StoryboardSceneSelectionError,
            StoryboardMaterialResolutionError,
            ValidationError,
        )

        async def run_stage(current: str, build_prompt: Callable[[str], str], accept: Callable[[Any], Any]) -> Any:
            """1回だけ修正依頼で再試行する（違反の要約は安全なreasonだけから作る）。"""

            attempt = stored_attempt(current)
            violation = _safe_text(stored_job.get("violation"), 300) if attempt > 1 else ""
            while True:
                prompt = build_prompt(violation)
                pending_attempt.clear()
                pending_attempt.update({"attempt": attempt, "violation": violation})
                raw = await _maybe(writer.complete(
                    stage=current, prompt=prompt,
                    idempotency_key=scenario_stage_key(request.operation_idempotency_key, current, prompt, attempt=attempt),
                    request=request, sequence_id=request.sequence_id, scene_count=scene_count,
                    job_id=stored_job_id(current, attempt), operation_idempotency_key=request.operation_idempotency_key,
                ))
                try:
                    return accept(raw)
                except retryable as exc:
                    repairs = state.setdefault("scenario_repairs", [])
                    repairs.append({"stage": current, "attempt": attempt, **_safe_validation_reason(exc)})
                    if attempt >= _SCENARIO_STAGE_ATTEMPTS:
                        raise
                    attempt += 1
                    violation = scenario_violation_text(exc, scene_count=scene_count)

        try:
            # 候補は1 run で1回だけ読む（Stage A の一覧と Stage B の解決で共有）。
            candidates = await _maybe(writer.material_candidates())
            options = material_identity_options(candidates)
            if not has_scenario:
                state["stage"] = "scenario_planning"
                state["updated_at"] = self.clock()
                await self._persist(request.sequence_id, state)
                notes: list[str] = []

                def scenario_request(repair: str) -> str:
                    return scenario_prompt(
                        direction=direction,
                        scene_count=scene_count,
                        materials=options,
                        context=dict(request.planner_context or {}),
                        repair=repair,
                    )

                def accept_scenario(raw: Any) -> Any:
                    notes.clear()
                    return validate_storyboard_scenario(raw, scene_count=scene_count, notes=notes)

                state.update(scenario_state_fields(await run_stage(stage, scenario_request, accept_scenario)))
                if notes:
                    state["scenario_normalizations"] = list(notes)[:16]
                state.pop("scenario_job", None)
                state["updated_at"] = self.clock()
                await self._persist(request.sequence_id, state)
            stage = "scene_selecting"
            scenario = StoryboardScenario.model_validate(
                {key: value for key, value in state["scenario"].items() if key != "contract_version"}
            )
            state["stage"] = "scene_selecting"
            state["updated_at"] = self.clock()
            await self._persist(request.sequence_id, state)
            materials = state.get("materials") if isinstance(state.get("materials"), Mapping) else {}
            seed = request.material_selection_seed
            if seed is None:
                seed = materials.get("selection_seed")

            def selection_request(repair: str) -> str:
                return scene_selection_prompt(
                    direction=direction, scenario=scenario, scene_count=scene_count, materials=options, repair=repair
                )

            def accept_selection(raw: Any) -> Any:
                return select_scene_materials(
                    parse_scene_selection_output(raw),
                    candidates_by_role=candidates,
                    direction=direction,
                    story_id=request.sequence_id,
                    seed=int(seed or 0),
                    scene_count=scene_count,
                    beat_ordinals=[beat.ordinal for beat in scenario.beats],
                    cast_ids=[cast.id for cast in scenario.cast],
                    # Stage A の beat の衣装状態（着衣→はだけ→脱衣 など）を Stage B より優先する。
                    beat_outfit_states={beat.ordinal: beat.outfit_state for beat in scenario.beats if beat.outfit_state},
                    # 開始時の素材選択（手動指定・代表抽選）を共通素材の既定にし、Stage C と人物を揃える。
                    defaults=(
                        request.material_selection.model_dump(mode="json")
                        if request.material_selection is not None
                        else None
                    ),
                )

            rows, selections = await run_stage(stage, selection_request, accept_selection)
        except StoryboardPlanningPending as exc:
            state["scenario_job"] = {"stage": stage, "job_id": _safe_text(exc.job_id, 200)}
            if int(pending_attempt.get("attempt") or 1) > 1:
                state["scenario_job"]["attempt"] = int(pending_attempt["attempt"])
                state["scenario_job"]["violation"] = _safe_text(pending_attempt.get("violation"), 300)
            return await self._wait_scenario_dependency(state, request, "storyboard_scenario")
        except (
            StoryboardScenarioValidationError,
            StoryboardSceneSelectionError,
            StoryboardMaterialResolutionError,
            StoryboardScenarioPromptError,
            ValidationError,
        ) as exc:
            error = StoryboardAutomationError(f"storyboard {stage} output is invalid")
            raise error from exc
        state["scene_selection"] = rows
        state["scene_materials"] = [selection.model_dump(mode="json") for selection in selections]
        state.pop("scenario_job", None)
        state.pop("dependency", None)
        state["stage"] = "planning"
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        return True

    @staticmethod
    def _stage_c_request(state: Mapping[str, Any], request: StoryboardAutomationRequest) -> StoryboardAutomationRequest:
        """Stage C: 確定した場面割当てを既存plannerの指示文へ追記したrequest（stateから決定的）。"""

        from .storyboard_scenario import StoryboardScenario
        from .storyboard_scenario_runtime import stage_c_direction

        scenario = StoryboardScenario.model_validate(
            {key: value for key, value in state["scenario"].items() if key != "contract_version"}
        )
        direction = stage_c_direction(request.planner_direction or "", state["scene_selection"], scenario)
        update: dict[str, Any] = {"planner_direction": direction}
        if request.material_selection is not None and request.material_selection.pose is not None:
            # 場面ごとのポーズは場面割当てが持つ。代表poseの template/party_size は渡さない。
            update["material_selection"] = request.material_selection.model_copy(update={"pose": None})
        return request.model_copy(update=update)

    async def _compile_per_scene(
        self,
        state: dict[str, Any],
        request: StoryboardAutomationRequest,
        sequence: SequenceSnapshot,
        compiler: Any,
    ) -> dict[str, Any]:
        """場面ごとの素材で既存compilerを1場面ずつ呼ぶ（compiler本体は変更しない）。"""

        from .storyboard_automation_compiler import _resolve_story_context
        from .storyboard_automation_runtime import StoryboardScenePromptPending
        from .storyboard_materials import planner_material_selection_payload
        from .storyboard_scenario_runtime import minimize_undressed_outfit, scene_story_context

        scene_materials = list(state.get("scene_materials") or ())
        rows = state.get("scene_selection") if isinstance(state.get("scene_selection"), list) else []
        items = sorted(sequence.items, key=lambda entry: entry.ordinal)
        compiled_items: list[Any] = []
        pending: list[str] = []
        prior = state.get("prompt_compilation") if isinstance(state.get("prompt_compilation"), Mapping) else {}
        # 前回すでに formatter が完了した場面は保存済みの結果を使い、再compileしない
        # （保留中 job_id を完了済み場面へ渡すと runtime が不一致で失敗するため）。
        done = prior.get("scene_items") if prior.get("status") == "pending" else None
        done = dict(done) if isinstance(done, Mapping) else {}
        # 割当ては保存順ではなく ordinal で引く（rows と scene_materials は同じ並び）。
        position = {
            int(row["ordinal"]): offset
            for offset, row in enumerate(rows)
            if isinstance(row, Mapping) and isinstance(row.get("ordinal"), int)
        }
        for item in items:
            if isinstance(done.get(item.item_id), Mapping):
                compiled_items.append(done[item.item_id])
                continue
            index = position.get(int(item.ordinal))
            if index is None:
                raise StoryboardAutomationError(f"scene assignment is missing for ordinal {item.ordinal}")
            raw_selection = scene_materials[index] if index < len(scene_materials) else None
            selection = request.material_selection
            if isinstance(raw_selection, Mapping) and isinstance(raw_selection.get("materials"), Mapping):
                # stateには素材identityのみ保持し、pose templateはcompile直前に解決する。
                resolver = getattr(self.scenario_writer, "pose_revision", None)
                pose_revision = await _maybe(resolver(raw_selection)) if callable(resolver) else None
                selection = StoryboardMaterialSelection.model_validate(
                    planner_material_selection_payload(raw_selection, pose_revision=pose_revision)
                )
            elif isinstance(raw_selection, Mapping):
                selection = StoryboardMaterialSelection.model_validate(raw_selection)
            row = rows[index] if index < len(rows) and isinstance(rows[index], Mapping) else {}
            outfit = row.get("outfit_state") if isinstance(row.get("outfit_state"), Mapping) else {}
            story_context = scene_story_context(_resolve_story_context(sequence, item, {}), outfit.get("state"))
            scene_item = item
            if selection is not None and getattr(selection, "pose", None) is not None:
                # 場面ごとに割り当てたPoseをcompilerに使わせる（compilerはplanner envelopeのdeltaだけを見る）。
                overrides = dict(item.overrides or {})
                envelope = overrides.get("storyboard_planner_scene.v1")
                envelope = dict(envelope) if isinstance(envelope, Mapping) else {}
                delta = envelope.get("delta")
                envelope["delta"] = {**(dict(delta) if isinstance(delta, Mapping) else {}), "uses_drawn_pose": True}
                overrides["storyboard_planner_scene.v1"] = envelope
                scene_item = item.model_copy(update={"overrides": overrides})
            # items=[item] は再検証しない model_copy で、元の ordinal（seed・組合せ）を保つ。
            single = sequence.model_copy(update={"items": [scene_item]})
            scene_request = request.model_copy(update={"material_selection": selection})
            try:
                compiled = await _invoke_hook(
                    compiler,
                    {
                        "sequence": single,
                        "state": _copy(state),
                        "request": scene_request,
                        "context": {
                            "automation_id": state.get("automation_id"),
                            "material_selection": selection,
                            "image_model_selection_id": request.image_model_selection_id
                            or sequence.image_model_selection_id,
                            "story_context": story_context,
                        },
                    },
                )
            except StoryboardScenePromptPending as exc:
                pending.extend(exc.job_ids)
                continue
            for raw in (compiled or {}).get("items") or ():
                if isinstance(raw, Mapping) and str(raw.get("item_id") or "") == item.item_id:
                    # 脱衣場面は衣装素材のタグをpositiveから外す（compiler本体は変更しない）。
                    raw, minimized = minimize_undressed_outfit(raw, outfit.get("state"))
                    compiled_items.append(raw)
                    if index < len(rows) and isinstance(rows[index], dict):
                        rows[index]["outfit_minimized"] = minimized
                        trace = raw.get("trace") if isinstance(raw.get("trace"), Mapping) else {}
                        rows[index]["pose_template_applied"] = any(
                            isinstance(entry, Mapping) and entry.get("role") == "pose"
                            for entry in trace.get("materials") or ()
                        )
        if pending:
            exc = StoryboardScenePromptPending(list(dict.fromkeys([*(prior.get("job_ids") or ()), *pending])))
            exc.scene_items = {
                str(raw.get("item_id")): dict(raw) for raw in compiled_items if isinstance(raw, Mapping)
            }
            raise exc
        return {"items": compiled_items}

    async def _plan(
        self,
        state: dict[str, Any],
        request: StoryboardAutomationRequest,
        sequence: SequenceSnapshot,
    ) -> SequenceSnapshot:
        planning = state.get("planning") if isinstance(state.get("planning"), Mapping) else {}
        proposal: Any = (
            planning.get("proposal")
            if planning.get("status") == "proposal_ready"
            else request.proposal
        )
        if proposal is None and request.planner_direction:
            planner = self.planner
            if planner is None:
                raise StoryboardAutomationUnavailable("Storyboard planner is not configured")
            method = getattr(planner, "plan_async", None) or getattr(planner, "plan", None)
            if not callable(method):
                raise StoryboardAutomationUnavailable("Storyboard planner is not configured")
            kwargs = {
                "direction": request.planner_direction,
                "scene_count": request.planner_scene_count or len(sequence.items),
                "context": request.planner_context or None,
                "image_model_selection_id": request.image_model_selection_id
                or sequence.image_model_selection_id,
                "provider_id": request.planner_provider_id,
                "model_id": request.planner_model_id,
                "external_egress_approved": request.planner_external_egress_approved,
                "material_selection": request.material_selection,
                "operation_idempotency_key": _plan_key(request.operation_idempotency_key),
            }
            provider = getattr(planner, "provider", None)
            if isinstance(provider, PromptStoreStoryboardProvider):
                frozen = planning.get("request")
                if frozen is None:
                    typed_request = planner.request_for_sequence(sequence, **kwargs)
                    provider_id, model_id = provider._select_provider(typed_request)
                    typed_request = typed_request.model_copy(update={"provider_id": provider_id, "model_id": model_id})
                    planning = dict(planning)
                    planning["request"] = typed_request.model_dump(mode="json")
                    seconds = _planning_deadline_seconds()
                    planning["deadline"] = (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()
                    state["planning"] = planning
                    sequence = await self._persist(request.sequence_id, state)
                    persisted = (sequence.provenance or {}).get(AUTOMATION_PROVENANCE_KEY, {})
                    if (persisted.get("planning") or {}).get("request") != planning["request"]:
                        raise StoryboardAutomationError("Storyboard planning request could not be preserved")
                else:
                    # Older Canvas writes could remove only the frozen provider ID.
                    # Recover it solely from the scoped immutable job request;
                    # plan_scenes still verifies the original operation digest.
                    if isinstance(frozen, Mapping) and not frozen.get("provider_id") and frozen.get("model_id") and planning.get("job_id"):
                        job = await _maybe(provider.prompt_store.get_job(provider.scope, planning["job_id"]))
                        original = getattr(job, "request", None)
                        original_provider = getattr(original, "provider_id", None)
                        original_model = getattr(original, "model_id", None)
                        if (not original_provider or original_model != frozen.get("model_id")
                            or getattr(job, "provider_id", None) != original_provider
                            or getattr(job, "model_id", None) != original_model):
                            raise StoryboardAutomationError("Storyboard planning recovery identity mismatch")
                        frozen = {**frozen, "provider_id": original_provider}
                    typed_request = StoryboardPlannerRequest.model_validate(frozen)
                deadline = datetime.fromisoformat(str(planning["deadline"]))
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=UTC)

                async def save_job(job_id: str) -> None:
                    if planning.get("job_id") != job_id:
                        planning["job_id"] = job_id
                        state["planning"] = planning
                        await self._persist(request.sequence_id, state)

                scoped_provider = copy.copy(provider)
                scoped_provider.recovery_job_id = planning.get("job_id") or provider.recovery_job_id
                scoped_provider.on_job_created = save_job
                scoped_provider.overall_deadline = deadline
                if datetime.now(UTC) >= deadline and not scoped_provider.recovery_job_id:
                    raise StoryboardAutomationError("Storyboard planning deadline exceeded")
                result = await scoped_provider.plan_scenes(typed_request)
                # Only persist restored metadata after the scoped job's
                # operation digest and cached result have both been checked.
                if planning.get("request") != typed_request.model_dump(mode="json"):
                    planning = dict(planning)
                    planning["request"] = typed_request.model_dump(mode="json")
                    state["planning"] = planning
                proposal = validate_storyboard_planner_proposal(
                    result, storyboard_id=typed_request.storyboard_id,
                    scene_count=typed_request.scene_count, base_revision=typed_request.base_revision,
                    material_selection=typed_request.material_selection,
                )
                proposal = planner._attach_provider_source(proposal, typed_request)
                sequence = await self._get_sequence(request.sequence_id)
            else:
                proposal = await _maybe(method(sequence, **_callable_kwargs(method, kwargs)))
        if proposal is None:
            state["planning"] = {"status": "preapplied"}
            state["updated_at"] = self.clock()
            await self._persist(request.sequence_id, state)
            return sequence
        typed = (
            proposal
            if isinstance(proposal, StoryboardPlannerProposal)
            else StoryboardPlannerProposal.model_validate(proposal)
        )
        apply_key = _plan_key(request.operation_idempotency_key)
        proposal_checksum = storyboard_proposal_checksum(typed)
        planner_state = (
            sequence.provenance.get("storyboard_planner") if sequence.provenance else None
        )
        # Older Canvas serialization removed provider_id from this one nested
        # source. Restore it only when the frozen request and both durable
        # checksums prove the exact original proposal and Apply operation.
        if (
            planning.get("status") == "proposal_ready"
            and typed.storyboard_id == sequence.id
            and typed.source is not None
            and typed.source.provider_id is None
            and isinstance(planning.get("request"), Mapping)
            and isinstance(planner_state, Mapping)
        ):
            try:
                frozen_request = StoryboardPlannerRequest.model_validate(planning["request"])
            except ValidationError:
                frozen_request = None
            if frozen_request is not None and frozen_request.storyboard_id == sequence.id and frozen_request.provider_id:
                candidate = typed.model_copy(update={"source": typed.source.model_copy(update={"provider_id": frozen_request.provider_id})})
                candidate_checksum = storyboard_proposal_checksum(candidate)
                if candidate_checksum == planning.get("proposal_checksum") and any(
                    isinstance(entry, Mapping)
                    and entry.get("operation_idempotency_key") == apply_key
                    and entry.get("proposal_checksum") == candidate_checksum
                    for entry in planner_state.get("applied_operations", ())
                ):
                    typed = candidate
                    proposal_checksum = candidate_checksum
        applied_receipt = None
        if isinstance(planner_state, Mapping):
            applied_receipt = next(
                (
                    entry
                    for entry in planner_state.get("applied_operations", ())
                    if isinstance(entry, Mapping)
                    and str(entry.get("operation_idempotency_key") or "") == apply_key
                    and str(entry.get("proposal_checksum") or "") == proposal_checksum
                ),
                None,
            )
        if applied_receipt is None and planning.get("status") == "proposal_ready":
            source_revision = planning.get("source_sequence_revision")
            if source_revision is not None and sequence.revision != int(source_revision) + 1:
                raise SequenceConflict(
                    "sequence changed while the storyboard proposal awaited Apply"
                )
        if applied_receipt is None:
            # Sequence metadataのpre-apply保存自体がrevisionを進めるため、
            # 保存後のrevisionをproposalへ予測的にpinする。
            typed = typed.model_copy(update={"base_revision": sequence.revision + 1})
            proposal_checksum = storyboard_proposal_checksum(typed)
        state["planning"] = {
            **{key: planning[key] for key in ("request", "deadline", "job_id") if key in planning},
            "status": "proposal_ready",
            "proposal_id": _safe_text(getattr(typed, "proposal_id", ""), 200),
            "proposal_checksum": proposal_checksum,
            "proposal": _bounded_json(typed),
            "source_sequence_revision": sequence.revision,
        }
        state["updated_at"] = self.clock()
        saved = await self._persist(request.sequence_id, state)
        if typed.base_revision != saved.revision and applied_receipt is None:
            raise SequenceConflict("sequence changed while saving the storyboard proposal")
        applied = await apply_storyboard_proposal_to_service_async(
            self.sequence_service,
            request.sequence_id,
            typed,
            revision=saved.revision,
            operation_idempotency_key=apply_key,
            preserve_unplanned_items=True,
            allow_destructive_removal=False,
            force=False,
            canonical_proposal=typed,
        )
        state["planning"] = {
            **{key: planning[key] for key in ("request", "deadline", "job_id") if key in planning},
            "status": "applied",
            "proposal_id": _safe_text(getattr(typed, "proposal_id", ""), 200),
            "proposal_checksum": proposal_checksum,
            "proposal": _bounded_json(typed),
        }
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        return applied

    @staticmethod
    def _sync_scenes(state: dict[str, Any], sequence: SequenceSnapshot) -> None:
        previous = {
            str(row.get("item_id")): row
            for row in state.get("scenes", ())
            if isinstance(row, Mapping) and row.get("item_id")
        }
        scenes: list[dict[str, Any]] = []
        for item in sequence.items:
            row = _copy(
                previous.get(item.item_id)
                or {
                    "item_id": item.item_id,
                    "ordinal": item.ordinal,
                    "title": item.title,
                    "attempts": [],
                }
            )
            row["ordinal"] = item.ordinal
            row["title"] = _safe_text(item.title, 120)
            row["narrative"] = _safe_text(item.description, 4_000)
            row["scene_intent"] = _safe_text(item.description, 4_000)
            latest = item.latest_run
            if latest is not None:
                attempts = list(row.get("attempts") or [])
                run_id = str(latest.run_id)
                attempt = next(
                    (entry for entry in attempts if str(entry.get("run_id")) == run_id), None
                )
                prompt, negative, requested_seed, actual_seed = _run_prompt(latest)
                if attempt is None:
                    attempt = {
                        "attempt": len(attempts) + 1,
                        "run_id": run_id,
                        "idempotency_key": _safe_text(
                            getattr(latest.request, "idempotency_key", ""), 256
                        ),
                        "seed": actual_seed,
                        "requested_seed": requested_seed,
                        "actual_seed": actual_seed,
                        "prompt": prompt,
                        "negative_prompt": negative,
                        "sequence_prompt": prompt,
                        "sequence_negative_prompt": negative,
                        **_run_generation_trace(latest),
                        "status": str(latest.status),
                        "output_version_ids": _run_output_ids(latest),
                        "review": None,
                        "postprocess": None,
                    }
                    attempts.append(attempt)
                else:
                    attempt.update(
                        {
                            "status": str(latest.status),
                            "output_version_ids": _run_output_ids(latest),
                            "seed": actual_seed,
                            "requested_seed": requested_seed,
                            "actual_seed": actual_seed,
                            "prompt": prompt,
                            "negative_prompt": negative,
                            "sequence_prompt": prompt,
                            "sequence_negative_prompt": negative,
                            **_run_generation_trace(latest),
                        }
                    )
                row["attempts"] = attempts[-(_MAX_RETRIES + 2) :]
                row["run_id"] = run_id
                row["status"] = str(latest.status)
            else:
                row.setdefault("status", "pending")
            scenes.append(row)
        state["scenes"] = scenes

    async def _refresh(self, sequence_id: str) -> SequenceSnapshot:
        refresher = getattr(self.sequence_service, "refresh_runs_async", None)
        if callable(refresher):
            await _maybe(refresher(sequence_id))
        sequence = await self._get_sequence(sequence_id)
        if sequence is None:
            raise StoryboardAutomationNotFound("Sequence not found")
        return sequence

    async def _compile_prompts(
        self,
        state: dict[str, Any],
        request: StoryboardAutomationRequest,
        sequence: SequenceSnapshot,
    ) -> SequenceSnapshot:
        """既存prompt compilerの結果だけをSequence itemへ保存する。"""

        compiler = self.prompt_compiler
        prior = state.get("prompt_compilation")
        materials = state.get("materials") if isinstance(state.get("materials"), Mapping) else {}
        requires_compiler = bool(
            request.material_selection is not None
            or isinstance(materials, Mapping) and materials.get("selection")
        )
        if isinstance(prior, Mapping) and prior.get("status") == "completed":
            return sequence
        if not requires_compiler and getattr(compiler, "requires_storyboard_materials", False):
            return sequence
        if compiler is None:
            if not requires_compiler:
                return sequence
            state["stage"] = "waiting_dependency"
            state["dependency"] = "prompt_compiler"
            state["updated_at"] = self.clock()
            await self._persist(request.sequence_id, state)
            await self._release_claim(request.sequence_id, state)
            return None
        state["stage"] = "planning"
        state["dependency"] = "prompt_compiler"
        state["updated_at"] = self.clock()
        sequence = await self._persist(request.sequence_id, state)
        if isinstance(prior, Mapping) and prior.get("status") == "ready":
            compiled = {"items": prior.get("projection", [])}
        else:
            try:
                if isinstance(state.get("scene_materials"), list) and state.get("scene_materials"):
                    compiled = await self._compile_per_scene(state, request, sequence, compiler)
                else:
                    compiled = await _invoke_hook(
                        compiler,
                        {
                            "sequence": sequence,
                            "state": _copy(state),
                            "request": request,
                            "context": {
                                "automation_id": state.get("automation_id"),
                                "material_selection": request.material_selection,
                                "image_model_selection_id": request.image_model_selection_id
                                or sequence.image_model_selection_id,
                            },
                        },
                    )
            except Exception as exc:
                from .storyboard_automation_runtime import StoryboardScenePromptPending
                if isinstance(exc, StoryboardScenePromptPending):
                    state["stage"] = "waiting_dependency"
                    state["dependency"] = "prompt_compiler"
                    state["prompt_compilation"] = {"status": "pending", "job_ids": list(exc.job_ids)}
                    scene_items = getattr(exc, "scene_items", None)
                    if isinstance(scene_items, Mapping) and scene_items:
                        state["prompt_compilation"]["scene_items"] = {
                            str(key): _state_prompt_row(value) for key, value in scene_items.items()
                        }
                    state["updated_at"] = self.clock()
                    await self._persist(request.sequence_id, state)
                    await self._release_claim(request.sequence_id, state)
                    return None
                retries = int((state.get("prompt_compilation") or {}).get("model_resolution_retries") or 0)
                if _is_transient_model_resolution(exc) and retries < _MAX_MODEL_RESOLUTION_RETRIES:
                    # run 5: Comfy /object_info が遅く live catalog が一時的に空になり、
                    # 選択modelの解決が 422/503 で落ちた。compile 待ちに戻し、回数上限つきで再試行する。
                    compilation = dict(state.get("prompt_compilation") or {})
                    compilation["model_resolution_retries"] = retries + 1
                    compilation["last_resolution_status"] = _http_status(exc)
                    state["prompt_compilation"] = compilation
                    state["stage"] = "waiting_dependency"
                    state["dependency"] = "prompt_compiler"
                    state["updated_at"] = self.clock()
                    _LOGGER.warning(
                        "storyboard automation model resolution unavailable; will retry: status=%s retry=%s",
                        _http_status(exc),
                        retries + 1,
                    )
                    await self._persist(request.sequence_id, state)
                    await self._release_claim(request.sequence_id, state)
                    return None
                if "unavailable" in type(exc).__name__.casefold():
                    state["stage"] = "waiting_dependency"
                    state["dependency"] = "prompt_compiler"
                    state["updated_at"] = self.clock()
                    await self._persist(request.sequence_id, state)
                    await self._release_claim(request.sequence_id, state)
                    return None
                raise
        if not isinstance(compiled, Mapping):
            raise StoryboardAutomationUnavailable("Storyboard prompt compiler returned no projection")
        raw_items = compiled.get("items")
        if not isinstance(raw_items, (list, tuple)):
            raise StoryboardAutomationUnavailable("Storyboard prompt compiler returned no items")
        updates: list[dict[str, Any]] = []
        receipts: list[dict[str, Any]] = []
        known_ids = {item.item_id for item in sequence.items}
        for raw in raw_items:
            if not isinstance(raw, Mapping):
                continue
            item_id = str(raw.get("item_id") or "")
            if item_id not in known_ids:
                raise StoryboardAutomationError("prompt compiler returned an unknown scene")
            update = {"item_id": item_id}
            for field in ("visual_prompt", "negative_prompt"):
                if field in raw:
                    value = raw[field]
                    if not isinstance(value, str):
                        raise StoryboardAutomationError("prompt compiler returned invalid prompt text")
                    update[field] = value[:100_000]
            if len(update) == 1:
                continue
            updates.append(update)
            receipts.append(
                {
                    "item_id": item_id,
                    "trace": _state_trace(raw.get("trace")),
                    "prompt_source": "existing_prompt_compiler",
                }
            )
        # scene更新前に確定投影を保存し、中断後も同じ結果を再利用する。
        if not (isinstance(prior, Mapping) and prior.get("status") == "ready"):
            state["prompt_compilation"] = {
                "status": "ready",
                "projection": [_state_prompt_row(raw) for raw in raw_items],
            }
            state["updated_at"] = self.clock()
            sequence = await self._persist(request.sequence_id, state)
        if updates:
            updater = getattr(self.sequence_service, "update", None)
            if not callable(updater):
                raise StoryboardAutomationUnavailable("Sequence prompt projection is not configured")
            sequence = await _maybe(
                updater(
                    request.sequence_id,
                    {
                        "revision": sequence.revision,
                        "items": updates,
                        "_storyboard_update_origin": "automation",
                    },
                )
            )
        state["prompt_compilation"] = {
            "status": "completed",
            "items": receipts,
            "compiler": "existing_prompt_compiler",
        }
        state.pop("dependency", None)
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        return sequence

    async def _generate_all(
        self, state: dict[str, Any], request: StoryboardAutomationRequest
    ) -> None:
        method = getattr(self.sequence_service, "generate_all", None)
        if not callable(method):
            raise StoryboardAutomationUnavailable("Sequence generation is not configured")
        state["stage"] = "generating"
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        kwargs = {
            "image_model_selection_id": request.image_model_selection_id,
            "generation_settings": request.generation_settings,
            "input_asset_ids": request.input_asset_ids,
            "seed": request.seed,
            "variables": request.variables,
            "operation_idempotency_key": request.operation_idempotency_key,
            "revision": None,
        }
        await _maybe(method(request.sequence_id, **_callable_kwargs(method, kwargs)))
        # 呼出しが成功した後だけ確定する。途中クラッシュ/部分投入なら
        # resumeが同じ冪等キーでgenerate_allを再照合できる。
        state["generation_started"] = True
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)

    async def _retry_generation(
        self,
        state: dict[str, Any],
        request: StoryboardAutomationRequest,
        item: SequenceItem,
        attempt_number: int,
    ) -> None:
        method = getattr(self.sequence_service, "generate_item", None)
        if not callable(method):
            raise StoryboardAutomationUnavailable("Sequence item generation is not configured")
        seed = (
            request.seed + item.ordinal - 1 + attempt_number if request.seed is not None else None
        )
        kwargs = {
            "image_model_selection_id": request.image_model_selection_id,
            "generation_settings": request.generation_settings,
            "input_asset_ids": request.input_asset_ids,
            "seed": seed,
            "variables": request.variables,
            "operation_idempotency_key": _retry_key(
                request.operation_idempotency_key, item.item_id, attempt_number
            ),
            "revision": None,
        }
        state["stage"] = "generating"
        state["updated_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        await _maybe(method(request.sequence_id, item.item_id, **_callable_kwargs(method, kwargs)))

    async def _review_and_process(
        self,
        state: dict[str, Any],
        request: StoryboardAutomationRequest,
        sequence: SequenceSnapshot,
    ) -> str:
        by_id = {item.item_id: item for item in sequence.items}
        for row in state.get("scenes", ()):
            item = by_id.get(str(row.get("item_id")))
            if item is None or item.latest_run is None:
                continue
            attempts = list(row.get("attempts") or [])
            attempt = attempts[-1] if attempts else None
            if attempt is None:
                continue
            latest = item.latest_run
            if request.review_enabled:
                review = attempt.get("review")
                if not isinstance(review, Mapping) or review.get("accepted") is None:
                    if self.reviewer is None:
                        row["status"] = "waiting_dependency"
                        state["stage"] = "waiting_dependency"
                        state["dependency"] = "image_review_hook"
                        state["updated_at"] = self.clock()
                        await self._persist(request.sequence_id, state)
                        # 依存待ちで返す前にclaimを解放し、次のresumeがclaimできるようにする。
                        await self._release_claim(request.sequence_id, state)
                        return "waiting_dependency"
                    state["stage"] = "reviewing"
                    await self._persist(request.sequence_id, state)
                    review_key = _hook_key(state["automation_id"], "review", latest.run_id)
                    try:
                        reviewed = await _invoke_hook(
                            self.reviewer,
                            {
                                "item": item,
                                "run": latest,
                                "outputs": tuple(latest.outputs),
                                "output_version_ids": tuple(_run_output_ids(latest)),
                                "provider_id": request.review_provider_id,
                                "model_id": request.review_model_id,
                                "idempotency_key": review_key,
                                "context": {
                                    "automation_id": state["automation_id"],
                                    "scene_id": item.item_id,
                                    "idempotency_key": review_key,
                                },
                            },
                        )
                    except Exception as exc:
                        attempt["review"] = {"status": "failed", **_safe_error(exc)}
                        row["status"] = "review_failed"
                        state["stage"] = "failed"
                        state["last_error"] = _safe_error(exc)
                        await self._persist(request.sequence_id, state)
                        return "failed"
                    if not isinstance(reviewed, Mapping) or not isinstance(
                        reviewed.get("accepted"), bool
                    ):
                        attempt["review"] = {"status": "invalid"}
                        row["status"] = "review_failed"
                        state["stage"] = "failed"
                        state["last_error"] = {"code": "invalid_review_result"}
                        await self._persist(request.sequence_id, state)
                        return "failed"
                    review = {
                        "status": "completed",
                        "accepted": bool(reviewed["accepted"]),
                        "score": reviewed.get("score")
                        if isinstance(reviewed.get("score"), (int, float))
                        else None,
                        "reason": _safe_text(reviewed.get("reason"), 1_000),
                        "provider_id": request.review_provider_id,
                        "model_id": request.review_model_id,
                        "input_output_version_ids": _run_output_ids(latest),
                    }
                    attempt["review"] = review
                if not bool(review.get("accepted")):
                    current_attempt = int(attempt.get("attempt") or 1)
                    if current_attempt <= request.max_retries:
                        await self._retry_generation(state, request, item, current_attempt)
                        # fake/同期queueはこの場で完了できる。実workerがまだ
                        # queuedなら一旦返し、次のresumeで同じsceneだけ再開する。
                        refreshed = await self._refresh(request.sequence_id)
                        self._sync_scenes(state, refreshed)
                        item = next(
                            (
                                candidate
                                for candidate in refreshed.items
                                if candidate.item_id == item.item_id
                            ),
                            item,
                        )
                        latest = item.latest_run
                        row = next(
                            (
                                candidate
                                for candidate in state["scenes"]
                                if candidate["item_id"] == item.item_id
                            ),
                            row,
                        )
                        attempts = list(row.get("attempts") or [])
                        attempt = attempts[-1] if attempts else attempt
                        if (
                            latest is None
                            or str(latest.status) not in {"succeeded", "completed"}
                            or not latest.outputs
                        ):
                            await self._release_claim(request.sequence_id, state)
                            return "generating"
                        # The new output is immediately reviewable in this same
                        # invocation when a synchronous/fake queue completed it.
                        review_key = _hook_key(state["automation_id"], "review", latest.run_id)
                        try:
                            reviewed = await _invoke_hook(
                                self.reviewer,
                                {
                                    "item": item,
                                    "run": latest,
                                    "outputs": tuple(latest.outputs),
                                    "output_version_ids": tuple(_run_output_ids(latest)),
                                    "provider_id": request.review_provider_id,
                                    "model_id": request.review_model_id,
                                    "idempotency_key": review_key,
                                    "context": {
                                        "automation_id": state["automation_id"],
                                        "scene_id": item.item_id,
                                        "idempotency_key": review_key,
                                    },
                                },
                            )
                        except Exception as exc:
                            attempt["review"] = {"status": "failed", **_safe_error(exc)}
                            row["status"] = "review_failed"
                            state["stage"] = "failed"
                            state["last_error"] = _safe_error(exc)
                            await self._persist(request.sequence_id, state)
                            return "failed"
                        if not isinstance(reviewed, Mapping) or not isinstance(
                            reviewed.get("accepted"), bool
                        ):
                            attempt["review"] = {"status": "invalid"}
                            row["status"] = "review_failed"
                            state["stage"] = "failed"
                            state["last_error"] = {"code": "invalid_review_result"}
                            await self._persist(request.sequence_id, state)
                            return "failed"
                        review = {
                            "status": "completed",
                            "accepted": bool(reviewed["accepted"]),
                            "score": reviewed.get("score")
                            if isinstance(reviewed.get("score"), (int, float))
                            else None,
                            "reason": _safe_text(reviewed.get("reason"), 1_000),
                            "provider_id": request.review_provider_id,
                            "model_id": request.review_model_id,
                            "input_output_version_ids": _run_output_ids(latest),
                        }
                        attempt["review"] = review
                    if not bool(review.get("accepted")):
                        row["status"] = "review_rejected"
                        state["stage"] = "failed"
                        state["last_error"] = {"code": "review_retry_limit"}
                        await self._persist(request.sequence_id, state)
                        return "failed"
            else:
                attempt["review"] = {
                    "status": "disabled",
                    "accepted": True,
                    "input_output_version_ids": _run_output_ids(latest),
                }

            postprocess = attempt.get("postprocess")
            if request.postprocess_enabled:
                if not isinstance(postprocess, Mapping) or postprocess.get("status") != "completed":
                    if self.postprocessor is None:
                        row["status"] = "waiting_dependency"
                        state["stage"] = "waiting_dependency"
                        state["dependency"] = "image_postprocess_hook"
                        state["updated_at"] = self.clock()
                        await self._persist(request.sequence_id, state)
                        # 依存待ちで返す前にclaimを解放し、次のresumeがclaimできるようにする。
                        await self._release_claim(request.sequence_id, state)
                        return "waiting_dependency"
                    state["stage"] = "postprocessing"
                    await self._persist(request.sequence_id, state)
                    postprocess_key = _hook_key(
                        state["automation_id"], "postprocess", latest.run_id
                    )
                    try:
                        processed = await _invoke_hook(
                            self.postprocessor,
                            {
                                "item": item,
                                "run": latest,
                                "outputs": tuple(latest.outputs),
                                "output_version_ids": tuple(_run_output_ids(latest)),
                                "idempotency_key": postprocess_key,
                                "context": {
                                    "automation_id": state["automation_id"],
                                    "scene_id": item.item_id,
                                    "idempotency_key": postprocess_key,
                                },
                            },
                        )
                    except Exception as exc:
                        attempt["postprocess"] = {
                            "status": "failed",
                            **_safe_error(exc),
                            "input_output_version_ids": _run_output_ids(latest),
                        }
                        row["status"] = "postprocess_failed"
                        state["stage"] = "failed"
                        state["last_error"] = _safe_error(exc)
                        await self._persist(request.sequence_id, state)
                        return "failed"
                    # 既存 media helper は queued/running の image_tool Run を
                    # ``pending`` として返す。hookが戻ったことだけでは加工完了と
                    # 見なさず、lineage/最終OutputVersionを保持したまま再開する。
                    processed_map = processed if isinstance(processed, Mapping) else {}
                    raw_status = str(processed_map.get("status") or "").strip().lower()
                    receipt = _bounded_json(processed_map)
                    attempt["postprocess"] = {
                        "status": raw_status or "invalid",
                        "receipt": receipt,
                        "input_output_version_ids": _run_output_ids(latest),
                    }
                    if raw_status in {"pending", "queued", "running", "in_progress"}:
                        row["status"] = "postprocess_pending"
                        state["stage"] = "waiting_dependency"
                        state["dependency"] = "image_postprocess_run"
                        state["updated_at"] = self.clock()
                        await self._persist(request.sequence_id, state)
                        await self._release_claim(request.sequence_id, state)
                        return "waiting_dependency"
                    if raw_status in {"failed", "error", "cancelled", "quarantined"}:
                        row["status"] = "postprocess_failed"
                        state["stage"] = "failed"
                        state["last_error"] = {"code": "postprocess_failed"}
                        state["updated_at"] = self.clock()
                        await self._persist(request.sequence_id, state)
                        return "failed"
                    if raw_status not in {"succeeded", "completed", "local_done", "done"}:
                        row["status"] = "postprocess_failed"
                        state["stage"] = "failed"
                        state["last_error"] = {"code": "invalid_postprocess_result"}
                        state["updated_at"] = self.clock()
                        await self._persist(request.sequence_id, state)
                        return "failed"
                    attempt["postprocess"]["status"] = "completed"
            else:
                attempt["postprocess"] = {
                    "status": "disabled",
                    "input_output_version_ids": _run_output_ids(latest),
                }
            row["status"] = "completed"
            await self._persist(request.sequence_id, state)
        state["stage"] = "completed"
        state["completed_at"] = self.clock()
        await self._persist(request.sequence_id, state)
        # 完了済みstateは外部hookを保持せず、次回のschedule dueまたは明示
        # resumeが同じSequenceをatomicにclaimできるよう所有権を解放する。
        await self._release_claim(request.sequence_id, state)
        return "completed"

    async def _drive(
        self, state: dict[str, Any], *, request: StoryboardAutomationRequest
    ) -> dict[str, Any]:
        if state.get("stage") == "completed":
            return _copy(state)
        try:
            sequence = await self._get_sequence(request.sequence_id)
            if sequence is None:
                raise StoryboardAutomationNotFound("Sequence not found")
            if self._scenario_mode(state, request):
                if not await self._scenario_stages(state, request, sequence):
                    return _copy(state)
                request = self._stage_c_request(state, request)
                # Stage A/B の state 保存で Sequence revision が進むため、planner Apply 前に取り直す。
                refreshed = await self._get_sequence(request.sequence_id)
                if refreshed is None:
                    raise StoryboardAutomationNotFound("Sequence not found")
                sequence = refreshed
            if state.get("planning", {}).get("status") in {"pending", "proposal_ready"}:
                sequence = await self._plan(state, request, sequence)
            compiled_sequence = await self._compile_prompts(state, request, sequence)
            if compiled_sequence is None:
                return _copy(state)
            sequence = compiled_sequence
            if not state.get("generation_started"):
                await self._generate_all(state, request)
            sequence = await self._refresh(request.sequence_id)
            self._sync_scenes(state, sequence)
            state["updated_at"] = self.clock()
            await self._persist(request.sequence_id, state)
            # 未完Runは既存queue/workerの後でresumeする。失敗Runだけbounded retryする。
            for item in sequence.items:
                latest = item.latest_run
                if (
                    latest is None
                    or str(latest.status) not in {"succeeded", "completed"}
                    or not latest.outputs
                ):
                    if latest is not None and str(latest.status) in {
                        "failed",
                        "error",
                        "cancelled",
                        "quarantined",
                    }:
                        row = next(
                            (
                                candidate
                                for candidate in state["scenes"]
                                if candidate["item_id"] == item.item_id
                            ),
                            {},
                        )
                        attempts = int((row.get("attempts") or [{}])[-1].get("attempt") or 1)
                        if attempts <= request.max_retries:
                            await self._retry_generation(state, request, item, attempts)
                        else:
                            row["status"] = "generation_failed"
                            state["stage"] = "failed"
                            state["last_error"] = {"code": "generation_retry_limit"}
                            state["updated_at"] = self.clock()
                            await self._persist(request.sequence_id, state)
                            return _copy(state)
                    state["stage"] = "generating"
                    state["updated_at"] = self.clock()
                    await self._persist(request.sequence_id, state)
                    await self._release_claim(request.sequence_id, state)
                    return _copy(state)
            sequence = await self._refresh(request.sequence_id)
            self._sync_scenes(state, sequence)
            await self._review_and_process(state, request, sequence)
        except StoryboardPlanningPending:
            state["stage"] = "waiting_dependency"
            state["dependency"] = "storyboard_planning"
            state["updated_at"] = self.clock()
            await self._persist(request.sequence_id, state)
            await self._release_claim(request.sequence_id, state)
        except StoryboardAutomationError as exc:
            error = _safe_error(exc, default_code="automation_error")
            error["frames"] = _safe_traceback_frames(exc)
            await self._persist_failed(request.sequence_id, state, error)
        except SequenceConflict as exc:
            # 別process/別resumeが先にSequence revisionを進めた場合、
            # stale stateで上書きしない。このresumeが取ったclaimが残っていれば
            # 解放し、lease一杯の空claimで次の適用を止めない。
            del exc
            await self._release_owned_claim(request.sequence_id, state)
            current_state = await self.get(request.sequence_id)
            return _copy(current_state) if current_state is not None else _copy(state)
        except Exception as exc:
            error = _safe_error(exc)
            error["frames"] = _safe_traceback_frames(exc)
            await self._persist_failed(request.sequence_id, state, error)
        return _copy(state)

    async def _persist_failed(
        self, sequence_id: str, state: dict[str, Any], error: dict[str, Any]
    ) -> None:
        """失敗を安全なlast_errorで保存し、claimを解放する（保存失敗で無限再claimにしない）。"""

        previous_released = state.get("claim_released")
        state["stage"] = "failed"
        state["last_error"] = error
        state["updated_at"] = self.clock()
        state["claim_released"] = True
        try:
            await self._persist(sequence_id, state)
            return
        except SequenceConflict:
            # 別resumeが先に進めた。自分のclaimが残っていればそれだけ解放する。
            state["claim_released"] = previous_released
            await self._release_owned_claim(sequence_id, state)
            return
        except Exception:
            # 大きすぎる/直列化・検証できない中間結果があると失敗保存まで落ちるので、
            # 型を問わず中間結果を外して1回だけ保存し直す（run 5 は ValidationError で落ちた）。
            slim = _slim_failed_state(state)
        try:
            await self._persist(sequence_id, slim)
        except Exception:
            # 縮めても保存できない時も、保存済みstateのclaim欄だけは解放して再claimの空回りを止める。
            try:
                current = await self._get_sequence(sequence_id)
                if current is not None:
                    paths = _unsafe_state_paths(current.model_dump(mode="json"))
                    _LOGGER.warning(
                        "storyboard automation failed state could not be saved: sequence_paths=%s",
                        ",".join(_render_state_path(path) for path in paths) or "-",
                    )
            except Exception:  # noqa: BLE001 - 診断ログの失敗で本来の例外を隠さない
                pass
            state["claim_released"] = previous_released
            await self._release_owned_claim(sequence_id, state)
            raise
        state.clear()
        state.update(slim)


__all__ = [
    "AUTOMATION_PROVENANCE_KEY",
    "AUTOMATION_SCHEMA_VERSION",
    "StoryboardAutomationConflict",
    "StoryboardAutomationError",
    "StoryboardAutomationNotFound",
    "StoryboardAutomationPostprocessor",
    "StoryboardAutomationMaterialSelector",
    "StoryboardAutomationPromptCompiler",
    "StoryboardAutomationRequest",
    "StoryboardAutomationReviewer",
    "StoryboardAutomationService",
    "StoryboardAutomationUnavailable",
    "StoryboardMaterialSelection",
]
