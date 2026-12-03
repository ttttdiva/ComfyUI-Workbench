"""シナリオ先行（Stage A→B→C）の実行部品。

- PromptStoreScenarioWriter: 既存 PromptStoreStoryboardProvider の job 作成・完了待ち・
  revision 読込みを使い、Stage A/B の指示文を1件のPromptStore jobとして実行する。
- stage_c_direction: Stage B の確定結果（場面ごとのポーズ・衣装状態）を Stage C
  （既存 planner）の指示文へ短く追記する。
- scene_story_context: 場面ごとの衣装状態で invariant_outfit を上書きした文脈。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from .storyboard_scenario import StoryboardScenario, StoryboardScenarioValidationError

STAGE_C_DIRECTION_LIMIT = 2_000
_STAGE_KEYS = {"scenario_planning": "scenario", "scene_selecting": "scenes"}


def scenario_stage_key_prefix(operation_idempotency_key: str, stage: str) -> str:
    """stageごとの冪等キー接頭辞（保存済みjobがこのstageのものかの照合に使う）。"""

    suffix = _STAGE_KEYS[stage]
    candidate = f"{operation_idempotency_key}-{suffix}-"
    if len(candidate) + 16 <= 200:
        return candidate
    digest = hashlib.sha256(str(operation_idempotency_key).encode("utf-8")).hexdigest()[:32]
    return f"storyboard-{suffix}-{digest}-"


def scenario_stage_key(operation_idempotency_key: str, stage: str, prompt: str, *, attempt: int = 1) -> str:
    """stage と指示文digestを含む PromptStore idempotency key（同じ指示文なら同じkey）。

    修正依頼（attempt>=2）は ``a{attempt}`` を含む別keyにする（接頭辞と末尾16文字の長さは同じ）。
    """

    digest = hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
    prefix = scenario_stage_key_prefix(operation_idempotency_key, stage)
    if int(attempt) <= 1:
        return prefix + digest[:16]
    marker = f"a{int(attempt)}"
    return prefix + marker + digest[: 16 - len(marker)]


def output_text(output: Any) -> str:
    """PromptStore revision output から本文JSON文字列を取り出す。"""

    def field(name: str) -> Any:
        if isinstance(output, Mapping):
            return output.get(name)
        return getattr(output, name, None)

    structured = field("structured_content")
    if isinstance(structured, str) and structured.strip():
        return structured
    if isinstance(structured, Mapping):
        positive = structured.get("positive")
        if isinstance(positive, str) and positive.strip():
            return positive
        if structured:
            return json.dumps(dict(structured), ensure_ascii=False)
    positive = field("positive")
    if isinstance(positive, str):
        return positive
    if isinstance(output, str):
        return output
    raise StoryboardScenarioValidationError("scenario output has no text")


_SCENE_INT_KEYS = ("ordinal", "beat_ref", "party_size")


def _scene_int(value: Any) -> Any:
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def parse_scene_selection_output(raw: Any) -> list[dict[str, Any]]:
    """Stage B 出力（{"scenes":[...]} か配列）を場面行の list にする。

    code fence・前置き文・数字の文字列・欠けた ordinal・文字列1件の cast_refs は直す。
    """

    from .storyboard_scenario import _FENCE_RE

    value = raw
    if isinstance(raw, (bytes, bytearray)):
        value = raw.decode("utf-8")
    if isinstance(value, str):
        text = value.strip()
        fenced = _FENCE_RE.match(text)
        if fenced:
            text = fenced.group(1)
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            from .storyboard_planner import (
                StoryboardPlannerValidationError,
                _parse_storyboard_proposal_json,
            )

            try:
                value = _parse_storyboard_proposal_json(text)
            except StoryboardPlannerValidationError as exc:
                raise StoryboardScenarioValidationError("scene selection is not JSON", reason="not_json") from exc
    if isinstance(value, Mapping):
        value = value.get("scenes")
    if not isinstance(value, list) or not all(isinstance(row, Mapping) for row in value):
        raise StoryboardScenarioValidationError("scene selection must be a list of scenes", reason="not_scene_list")
    rows = []
    for index, source in enumerate(value):
        row = dict(source)
        for key in _SCENE_INT_KEYS:
            if key in row:
                row[key] = _scene_int(row[key])
        if row.get("ordinal") is None:
            row["ordinal"] = index + 1
        if isinstance(row.get("cast_refs"), str):
            row["cast_refs"] = [row["cast_refs"]]
        rows.append(row)
    return rows


def stage_c_direction(direction: str, rows: Sequence[Mapping[str, Any]], scenario: StoryboardScenario) -> str:
    """元の指示文 + 場面割当て。2000文字以内に収める（要約を先に削る）。

    `体位：` などのmarker書式は使わない（素材の再解決を起こさないため）。
    """

    beats = {beat.ordinal: beat for beat in scenario.beats}
    base = str(direction or "").strip()

    def build(summary_limit: int) -> str:
        parts = []
        for row in rows:
            beat = beats.get(int(row.get("beat_ref") or 0))
            summary = (beat.summary if beat is not None else "")[:summary_limit]
            state = row.get("outfit_state") if isinstance(row.get("outfit_state"), Mapping) else {}
            parts.append(
                f"{int(row['ordinal'])}) {summary} / pose={row.get('pose') or ''}"
                f" / 衣装状態={state.get('state') or ''} / {int(row.get('party_size') or 1)}人"
            )
        return f"{base} 場面割当て（確定）: " + " ; ".join(parts)

    for limit in (160, 100, 60, 30, 0):
        text = build(limit)
        if len(text) <= STAGE_C_DIRECTION_LIMIT:
            return text
    return build(0)[:STAGE_C_DIRECTION_LIMIT]


_UNDRESSED_MARKERS = ("脱衣", "全裸", "裸", "ヌード", "何も着ていない", "nude", "naked", "undressed")
_PARTIAL_MARKERS = ("半裸", "脱ぎかけ")


def outfit_state_is_undressed(outfit_state: str | None) -> bool:
    """衣装状態が脱衣（全裸）か。はだけ・脱ぎかけ・半裸・下着は衣装を残す。"""

    text = str(outfit_state or "").strip().casefold()
    if not text or any(marker in text for marker in _PARTIAL_MARKERS):
        return False
    return any(marker in text for marker in _UNDRESSED_MARKERS)


def _tokens(text: Any) -> set[str]:
    return {token.strip().casefold() for token in str(text or "").split(",") if token.strip()}


def minimize_undressed_outfit(raw: Mapping[str, Any], outfit_state: str | None) -> tuple[dict[str, Any], bool]:
    """脱衣場面では衣装素材のタグだけを compile 済み positive から外す（compiler本体は変更しない）。

    他の素材・continuity と重なるタグは残す。戻り値は (item, 外したか)。
    """

    item = dict(raw)
    if not outfit_state_is_undressed(outfit_state):
        return item, False
    trace = raw.get("trace") if isinstance(raw.get("trace"), Mapping) else {}
    outfit_tokens: set[str] = set()
    kept_tokens: set[str] = set()
    for entry in trace.get("materials") or ():
        if not isinstance(entry, Mapping):
            continue
        texts = [seg.get("rendered_text") for seg in entry.get("positive_segments") or () if isinstance(seg, Mapping)]
        target = outfit_tokens if entry.get("role") == "outfit" else kept_tokens
        for text in texts:
            target |= _tokens(text)
    continuity = trace.get("appearance_continuity") if isinstance(trace.get("appearance_continuity"), Mapping) else {}
    kept_tokens |= _tokens(continuity.get("outfit")) | _tokens(continuity.get("character"))
    remove = outfit_tokens - kept_tokens
    visual = item.get("visual_prompt")
    if not remove or not isinstance(visual, str):
        return item, False
    parts = visual.split(",")
    kept = [part for part in parts if part.strip().casefold() not in remove]
    removed = len(parts) - len(kept)
    if not removed:
        return item, False
    item["visual_prompt"] = ",".join(kept).strip().strip(",").strip()
    if isinstance(raw.get("trace"), Mapping):
        from .storyboard_automation_compiler import _digest

        new_trace = {key: value for key, value in raw["trace"].items() if key != "trace_checksum"}
        new_trace["compiled_prompt"] = item["visual_prompt"]
        new_trace["outfit_minimized"] = {"state": str(outfit_state or "").strip(), "removed_token_count": removed}
        if "trace_checksum" in raw["trace"]:
            new_trace["trace_checksum"] = _digest(new_trace)
        item["trace"] = new_trace
    return item, True


def scene_story_context(base: Mapping[str, Any], outfit_state: str | None) -> dict[str, Any]:
    """場面の衣装状態を invariant_outfit に反映した文脈（他キーはそのまま）。脱衣は衣装の見た目を外す。"""

    context = dict(base or {})
    state = str(outfit_state or "").strip()
    if not state:
        return context
    outfit = str(
        context.get("invariant_outfit")
        or context.get("outfit_appearance")
        or context.get("clothing")
        or context.get("outfit")
        or ""
    ).strip()
    if outfit_state_is_undressed(state):
        # 脱衣場面では衣装の見た目を continuity に入れない（最小限の状態だけ）。
        context["invariant_outfit"] = f"nude, outfit state: {state}"
        return context
    context["invariant_outfit"] = f"{outfit}, outfit state: {state}" if outfit else f"outfit state: {state}"
    return context


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


class PromptStoreScenarioWriter:
    """既存 planner provider の PromptStore 経路で Stage A/B を1 jobずつ実行する。"""

    def __init__(
        self,
        provider: Any,
        *,
        candidates_loader: Callable[[], Awaitable[Mapping[Any, Any]]],
        pose_revision_loader: Callable[[Any], Awaitable[Any]] | None = None,
    ) -> None:
        self.provider = provider
        self.candidates_loader = candidates_loader
        self.pose_revision_loader = pose_revision_loader

    async def pose_revision(self, selection: Any) -> Any:
        """compile直前に場面のpose revisionを解決する（template本文はstateへ保存しない）。"""

        if self.pose_revision_loader is None:
            return None
        return await self.pose_revision_loader(selection)

    @staticmethod
    async def _stored_job(provider: Any, job_id: str) -> Any:
        import inspect

        getter = getattr(getattr(provider, "prompt_store", None), "get_job", None)
        if not callable(getter):
            raise StoryboardScenarioValidationError("stored scenario job cannot be read")
        job = getter(getattr(provider, "scope", None), job_id)
        return await job if inspect.isawaitable(job) else job

    async def material_candidates(self) -> Mapping[Any, Any]:
        return await self.candidates_loader()

    async def complete(
        self,
        *,
        stage: str,
        prompt: str,
        idempotency_key: str,
        request: Any,
        sequence_id: str,
        scene_count: int,
        job_id: str | None = None,
        operation_idempotency_key: str | None = None,
    ) -> str:
        from .llm import PromptRequest
        from .storyboard_planner import StoryboardPlannerRequest

        typed = StoryboardPlannerRequest(
            storyboard_id=sequence_id,
            base_revision=1,
            direction=str(getattr(request, "planner_direction", "") or "")[:2_000],
            scene_count=int(scene_count),
            provider_id=getattr(request, "planner_provider_id", None),
            model_id=getattr(request, "planner_model_id", None),
            external_egress_approved=bool(getattr(request, "planner_external_egress_approved", False)),
        )
        provider_id, model_id = self.provider._select_provider(typed)
        scoped = copy.copy(self.provider)
        scoped.on_job_created = None
        scoped.overall_deadline = None
        # 企画jobの復旧IDは Stage A/B には使わない（冪等キーで同じjobへ戻る）。
        scoped.recovery_job_id = None
        if job_id:
            # resume: 保存済みjobを待つ（指示文を作り直して同じkeyで再作成しない）。
            job = await self._stored_job(scoped, job_id)
            stored_request = _field(job, "request")
            stored_key = str(_field(stored_request, "idempotency_key") or "")
            prefix = (
                scenario_stage_key_prefix(operation_idempotency_key, stage)
                if operation_idempotency_key
                else idempotency_key[:-16]
            )
            if not prefix or not stored_key.startswith(prefix):
                raise StoryboardScenarioValidationError("stored scenario job does not match this stage")
            completed = job if _field(job, "status") == "succeeded" else await scoped._complete_prompt_job(job)
        else:
            llm_request = PromptRequest(
                media="image",
                purpose="image_prompt",
                request=prompt,
                provider_id=provider_id,
                model_id=model_id,
                external_egress_approved=typed.external_egress_approved,
                max_cost_micros=None,
                timeout_ms=300_000 if provider_id == "grok_build_cli" else 120_000,
                idempotency_key=idempotency_key,
            )
            job = await scoped._create_prompt_job(llm_request)
            # 既存plannerの本経路と同じ待ち方（session_factoryありならpoll、なければinline処理）。
            completed = await scoped._complete_prompt_job(job)
        _draft, _revision, output = await scoped._load_completed_revision(completed)
        del stage
        return output_text(output)


SCENARIO_FIRST_ENV = "GENERATION_STUDIO_STORYBOARD_SCENARIO_FIRST"
_SCENARIO_FIRST_OFF = frozenset({"0", "false", "off", "no"})


def scenario_first_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """シナリオ先行経路の設定フラグ（既定 true）。false/0/off/no で旧単一planner経路に戻す。"""

    raw = (os.environ if environ is None else environ).get(SCENARIO_FIRST_ENV, "")
    return str(raw).strip().lower() not in _SCENARIO_FIRST_OFF


def scenario_writer_factory_or_none(factory: Any) -> Any:
    """worker用: フラグ無効時は factory 自体を渡さず、writer待ちrunの空resumeも起こさない。"""

    return factory if scenario_first_enabled() else None


def build_scenario_writer(
    planner: Any, store: Any, scope: Any, *, enabled: bool | None = None
) -> PromptStoreScenarioWriter | None:
    """route/worker共通: 既存plannerのPromptStore経路とVariation storeからwriterを作る。

    scenario_first フラグが無効なら None（route/worker とも旧単一planner経路）。
    """

    if not (scenario_first_enabled() if enabled is None else enabled):
        return None

    from .storyboard_materials import _candidates_by_role, resolve_pose_revision_for_selection
    from .storyboard_planner import PromptStoreStoryboardProvider

    provider = getattr(planner, "provider", None)
    if (
        not isinstance(provider, PromptStoreStoryboardProvider)
        or store is None
        or type(store).__name__ == "StoreUnavailable"
        or not callable(getattr(store, "list_components", None))
        or scope is None
    ):
        return None

    async def load_candidates() -> Mapping[Any, Any]:
        return await _candidates_by_role(store, scope)

    async def load_pose_revision(selection: Any) -> Any:
        return await resolve_pose_revision_for_selection(store, scope, selection)

    return PromptStoreScenarioWriter(
        provider, candidates_loader=load_candidates, pose_revision_loader=load_pose_revision
    )


__all__ = [
    "SCENARIO_FIRST_ENV",
    "STAGE_C_DIRECTION_LIMIT",
    "PromptStoreScenarioWriter",
    "build_scenario_writer",
    "output_text",
    "parse_scene_selection_output",
    "scenario_first_enabled",
    "scenario_stage_key",
    "scenario_stage_key_prefix",
    "scenario_writer_factory_or_none",
    "scene_story_context",
    "stage_c_direction",
]
