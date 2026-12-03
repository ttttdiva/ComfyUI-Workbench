"""Workerから既存Storyboard automationへ接続するscoped coordinator。"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import traceback
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .domain import ScopeContext, ScopeViolation
from .storyboard_automation import (
    AUTOMATION_PROVENANCE_KEY,
    StoryboardAutomationNotFound,
    StoryboardAutomationService,
)
from .storyboard_automation_runtime import StoryboardImageReviewer, StoryboardPostprocessor
from .storyboard_planner import PromptStoreStoryboardProvider, StoryboardPlanner

_SEQUENCE_ID_RE = re.compile(r"^seq_[A-Za-z0-9_-]{1,160}$")
_LOGGER = logging.getLogger(__name__)
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_SAFE_LOC_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _safe_token(value: Any) -> str | None:
    text = getattr(value, "value", value)
    return text if isinstance(text, str) and _SAFE_TOKEN_RE.match(text) else None


def _exception_frames(exc: BaseException | None, limit: int = 14) -> str | None:
    if exc is None or exc.__traceback__ is None:
        return None
    frames = [
        f"{Path(frame.f_code.co_filename).name}:{lineno}:{frame.f_code.co_name}"
        for frame, lineno in traceback.walk_tb(exc.__traceback__)
    ]
    return ">".join(frames[-limit:]) or None


def _validation_summary(exc: BaseException | None) -> str | None:
    """pydantic検証失敗の loc と type だけを返す（入力値・メッセージ・contextは出さない）。"""

    errors = getattr(exc, "errors", None)
    if exc is None or not callable(errors) or type(exc).__name__ != "ValidationError":
        return None
    try:
        items = errors(include_input=False, include_context=False, include_url=False)
    except Exception:  # noqa: BLE001 - 診断は失敗しても本処理を止めない
        return None
    parts = []
    for item in list(items)[:8]:
        loc = ".".join(
            str(p) if (type(p) is int or (isinstance(p, str) and _SAFE_LOC_RE.match(p))) else "[redacted]"
            for p in tuple(item.get("loc") or ())[:12]
        )
        kind = item.get("type")
        parts.append(f"{loc}:{kind if isinstance(kind, str) and _SAFE_TOKEN_RE.match(kind) else 'validation_error'}")
    return ",".join(parts) or None


def log_swallowed_exception(where: str, sequence_id: str, exc: BaseException) -> None:
    """握りつぶす例外を安全な項目だけでログに残す（例外メッセージ・prompt本文は出さない）。"""

    sequence = sequence_id if isinstance(sequence_id, str) and _SEQUENCE_ID_RE.match(sequence_id) else "[invalid]"
    cause = exc.__cause__ or exc.__context__
    fields = {
        "where": where,
        "sequence_id": sequence,
        "exception_type": type(exc).__name__,
        "cause_type": type(cause).__name__ if cause is not None else None,
        "reason": _safe_token(getattr(exc, "reason", None)) or _safe_token(getattr(cause, "reason", None)),
        "code": _safe_token(getattr(exc, "code", None)),
        "validation": _validation_summary(exc) or _validation_summary(cause),
        "frames": _exception_frames(exc),
        "cause_frames": _exception_frames(cause),
    }
    _LOGGER.warning(
        "storyboard automation %s swallowed an exception: %s",
        where,
        " ".join(f"{key}={value}" for key, value in fields.items() if value is not None),
    )


# resumeが長く終わらない時に、どこで待っているかを安全な項目（file:line:関数）だけで残す間隔。
_RESUME_WATCH_SECONDS = 120.0


def task_await_frames(task: asyncio.Future[Any]) -> str:
    """taskのcoroutineのawait連鎖を file:line:関数 だけで返す（ローカル変数・引数は出さない）。"""

    frames: list[str] = []
    current: Any = task.get_coro() if isinstance(task, asyncio.Task) else None
    awaiting: Any = None
    for _ in range(60):
        if current is None:
            break
        frame = getattr(current, "cr_frame", None) or getattr(current, "gi_frame", None)
        if frame is not None:
            frames.append(f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}:{frame.f_code.co_name}")
        nxt = getattr(current, "cr_await", None)
        if nxt is None:
            nxt = getattr(current, "gi_yieldfrom", None)
        if nxt is None or not (hasattr(nxt, "cr_frame") or hasattr(nxt, "gi_frame")):
            awaiting = nxt
            break
        current = nxt
    tail = f" awaiting={type(awaiting).__name__}" if awaiting is not None else ""
    return " > ".join(frames) + tail


async def watch_long_running(where: str, sequence_id: str, awaitable: Any) -> Any:
    """awaitableを子taskで待ち、一定間隔ごとに待ち位置を安全にログへ残す。"""

    sequence = sequence_id if isinstance(sequence_id, str) and _SEQUENCE_ID_RE.match(sequence_id) else "[invalid]"
    task = asyncio.ensure_future(awaitable)
    started = asyncio.get_running_loop().time()
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_RESUME_WATCH_SECONDS)
            if done:
                return task.result()
            elapsed = int(asyncio.get_running_loop().time() - started)
            _LOGGER.warning(
                "storyboard automation %s still running: sequence_id=%s elapsed_s=%s frames=%s",
                where,
                sequence,
                elapsed,
                task_await_frames(task),
            )
    except asyncio.CancelledError:
        task.cancel()
        raise


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _configured(value: Any) -> bool:
    return value is not None and type(value).__name__ != "StoreUnavailable"


def _claim_is_active(state: Mapping[str, Any]) -> bool:
    raw = state.get("claim_expires_at")
    if not isinstance(raw, str) or not raw:
        return False
    try:
        deadline = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return False
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    return deadline > datetime.now(UTC)


class StoryboardAutomationCoordinator:
    """同じworker scopeでcompletion resumeとschedule dueをdispatchする。"""

    def __init__(
        self,
        *,
        scope: ScopeContext,
        sequence_service: Any,
        prompt_store: Any = None,
        run_store: Any = None,
        storage: Any = None,
        moss_caption_service: Any = None,
        planner: Any = None,
        material_selector: Any = None,
        prompt_compiler: Any = None,
        reviewer_factory: Any = None,
        postprocessor_factory: Any = None,
        max_due_sequences: int = 16,
        scope_resolver: Any = None,
        service_factory: Any = None,
        material_selector_factory: Any = None,
        prompt_compiler_factory: Any = None,
        sequence_service_factory: Any = None,
        scenario_writer_factory: Any = None,
    ) -> None:
        if not isinstance(scope, ScopeContext) or not scope.project_id:
            raise ValueError("Storyboard automation worker scope is invalid")
        if not callable(getattr(sequence_service, "get", None)):
            raise ValueError("Storyboard automation Sequence service is unavailable")
        if isinstance(max_due_sequences, bool) or not isinstance(max_due_sequences, int) or not 1 <= max_due_sequences <= 128:
            raise ValueError("Storyboard automation due limit is invalid")
        self.scope = scope
        self.sequence_service = sequence_service
        self.prompt_store = prompt_store
        self.run_store = run_store
        self.storage = storage
        self.moss_caption_service = moss_caption_service
        self.material_selector = material_selector
        self.prompt_compiler = prompt_compiler
        self.reviewer_factory = reviewer_factory
        self.postprocessor_factory = postprocessor_factory
        self.max_due_sequences = max_due_sequences
        self.planner = planner or self._build_planner()
        self.scope_resolver = scope_resolver
        self.service_factory = service_factory
        self.material_selector_factory = material_selector_factory
        self.prompt_compiler_factory = prompt_compiler_factory
        self.sequence_service_factory = sequence_service_factory
        # シナリオ先行 Stage A/B の LLM seam（(scope, planner) -> writer）。未注入なら依存待ちのまま。
        self.scenario_writer_factory = scenario_writer_factory
        self._due_cursor = 0
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._resume_inflight: set[str] = set()

    async def resolve_scope(self, sequence_id: str) -> ScopeContext:
        """Sequenceの不変creator/membershipから実依頼者Scopeを解決する。"""
        if callable(self.scope_resolver):
            resolved = self.scope_resolver(sequence_id)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            if not isinstance(resolved, ScopeContext):
                raise ScopeViolation("Storyboard scope resolver returned an invalid scope")
            return resolved
        return self.scope

    def _build_planner(self, target_scope: ScopeContext | None = None) -> Any:
        eff_scope = target_scope or self.scope
        if not _configured(self.prompt_store):
            return None
        if not all(callable(getattr(self.prompt_store, name, None)) for name in ("create_job", "get_draft")):
            return None
        return StoryboardPlanner(
            provider=PromptStoreStoryboardProvider(self.prompt_store, scope=eff_scope)
        )

    def _build_reviewer(self, sequence_id: str, state: Mapping[str, Any], target_scope: ScopeContext | None = None) -> Any:
        del sequence_id
        eff_scope = target_scope or self.scope
        config = state.get("config") if isinstance(state.get("config"), Mapping) else {}
        if config.get("review_enabled") is not True:
            return None
        if callable(self.reviewer_factory):
            return self.reviewer_factory(eff_scope, state)
        criteria = config.get("review_criteria")
        providers = getattr(self.prompt_store, "providers", None)
        caption_providers = getattr(self.moss_caption_service, "providers", None)
        if (
            not isinstance(criteria, str)
            or not criteria.strip()
            or not _configured(self.run_store)
            or not _configured(self.storage)
            or not isinstance(caption_providers, Mapping)
            or not callable(getattr(providers, "resolve", None))
        ):
            return None
        caption_provider = next(
            (
                value
                for value in caption_providers.values()
                if callable(getattr(value, "caption", None))
            ),
            None,
        )
        if caption_provider is None:
            return None
        return StoryboardImageReviewer(
            scope=eff_scope,
            store=self.run_store,
            storage=self.storage,
            caption_provider=caption_provider,
            providers=providers,
            criteria=criteria,
        )

    def _build_postprocessor(self, sequence_id: str, state: Mapping[str, Any], target_scope: ScopeContext | None = None) -> Any:
        eff_scope = target_scope or self.scope
        config = state.get("config") if isinstance(state.get("config"), Mapping) else {}
        if config.get("postprocess_enabled") is not True:
            return None
        stages = config.get("postprocess_stages")
        if callable(self.postprocessor_factory):
            return self.postprocessor_factory(eff_scope, sequence_id, state)
        if stages is None or not _configured(self.run_store) or not _configured(self.storage):
            return None
        return StoryboardPostprocessor(
            scope=eff_scope,
            store=self.run_store,
            storage=self.storage,
            sequence_id=sequence_id,
            stages=stages,
            retry_failed=config.get("postprocess_retry_failed") is True,
        )

    def _build_sequence_service(self, target_scope: ScopeContext | None = None) -> Any:
        eff_scope = target_scope or self.scope
        if callable(self.sequence_service_factory):
            return self.sequence_service_factory(eff_scope)
        if hasattr(self.sequence_service, "for_scope"):
            return self.sequence_service.for_scope(eff_scope)
        return self.sequence_service

    def _build_material_selector(self, target_scope: ScopeContext | None = None) -> Any:
        eff_scope = target_scope or self.scope
        if callable(self.material_selector_factory):
            return self.material_selector_factory(eff_scope)
        return self.material_selector

    def _build_prompt_compiler(self, target_scope: ScopeContext | None = None) -> Any:
        eff_scope = target_scope or self.scope
        if callable(self.prompt_compiler_factory):
            return self.prompt_compiler_factory(eff_scope)
        return self.prompt_compiler

    def _service(
        self,
        sequence_id: str,
        state: Mapping[str, Any],
        scope: ScopeContext | None = None,
    ) -> StoryboardAutomationService:
        target_scope = scope or self.scope
        if callable(self.service_factory):
            return self.service_factory(sequence_id, target_scope, state)

        scoped_sequence_service = self._build_sequence_service(target_scope)
        scoped_planner = (
            self._build_planner(target_scope)
            if target_scope is not self.scope
            else self.planner
        )
        reviewer = self._build_reviewer(sequence_id, state, target_scope=target_scope)
        postprocessor = self._build_postprocessor(sequence_id, state, target_scope=target_scope)

        def child_factory(child_id: str, child_state: Mapping[str, Any]) -> StoryboardAutomationService:
            return self._service(child_id, child_state, scope=target_scope)

        scoped_material_selector = self._build_material_selector(target_scope)
        scoped_prompt_compiler = self._build_prompt_compiler(target_scope)

        return StoryboardAutomationService(
            scoped_sequence_service,
            planner=scoped_planner or self.planner,
            reviewer=reviewer,
            postprocessor=postprocessor,
            material_selector=scoped_material_selector,
            prompt_compiler=scoped_prompt_compiler,
            child_service_factory=child_factory,
            scenario_writer=(
                self.scenario_writer_factory(target_scope, scoped_planner or self.planner)
                if callable(self.scenario_writer_factory)
                else None
            ),
        )

    async def _sequences(self) -> list[Any]:
        lister = getattr(self.sequence_service, "list_sequences", None)
        if not callable(lister):
            return []
        try:
            result = lister(include_archived=False)
        except TypeError:
            result = lister()
        result = await _maybe(result)
        return list(result or ()) if isinstance(result, (list, tuple)) else []

    def _rotated_sequences(self, sequences: list[Any]) -> list[Any]:
        """固定limitで後半Sequenceがstarveしないよう既存一覧を回転する。"""

        if not sequences:
            self._due_cursor = 0
            return []
        start = self._due_cursor % len(sequences)
        count = min(self.max_due_sequences, len(sequences))
        selected = [sequences[(start + index) % len(sequences)] for index in range(count)]
        self._due_cursor = (start + count) % len(sequences)
        return selected

    async def _postprocess_run_terminal(self, run_id: str, scope: ScopeContext) -> bool:
        getter = getattr(self.run_store, "get_run", None)
        if not callable(getter):
            return False
        try:
            result = getter(scope, run_id)
            result = await _maybe(result)
        except Exception:
            return False
        status = _field(result, "status")
        status = getattr(status, "value", status)
        return status in {"succeeded", "completed", "failed", "error", "cancelled", "quarantined"}

    async def _generation_runs_terminal(self, state: Mapping[str, Any]) -> bool:
        sequence_id = state.get("sequence_id")
        if not isinstance(sequence_id, str):
            return False
        getter = getattr(self.sequence_service, "get", None)
        if not callable(getter):
            return False
        try:
            sequence = await _maybe(getter(sequence_id))
            refresher = getattr(self.sequence_service, "refresh_runs_async", None)
            if callable(refresher):
                sequence = await _maybe(refresher(sequence_id))
        except Exception:
            return False
        items = _field(sequence, "items", ())
        if not isinstance(items, (list, tuple)) or not items:
            return False
        for item in items:
            latest = _field(item, "latest_run")
            if latest is None:
                runs = _field(item, "runs", ())
                latest = runs[-1] if isinstance(runs, (list, tuple)) and runs else None
            status = getattr(_field(latest, "status"), "value", _field(latest, "status"))
            if status in {"queued", "running", "recovering", None}:
                return False
        return True

    async def _needs_reconcile(self, state: Mapping[str, Any]) -> bool:
        stage = str(state.get("stage") or "")
        if stage == "generating":
            if state.get("generation_started") is not True:
                # generate_allはscene単位でdurable commitするため、途中で
                # processが落ちた場合は同じidempotency keyで未投入sceneを補う。
                return not _claim_is_active(state)
            return await self._generation_runs_terminal(state)
        if stage in {"planning", "scenario_planning", "scene_selecting", "reviewing", "postprocessing"}:
            return not _claim_is_active(state)
        if stage == "waiting_dependency" and state.get("dependency") == "storyboard_planning":
            planning = state.get("planning") or {}
            if not isinstance(planning, Mapping):
                return False
            try:
                deadline = datetime.fromisoformat(str(planning["deadline"]))
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=UTC)
                if datetime.now(UTC) >= deadline:
                    return True
            except (KeyError, ValueError, TypeError):
                return False
            job_id = planning.get("job_id")
            getter = getattr(self.prompt_store, "get_job", None)
            if not job_id or not callable(getter):
                return False
            try:
                sequence_id = state.get("sequence_id")
                if not isinstance(sequence_id, str):
                    return False
                target_scope = await self.resolve_scope(sequence_id)
                job = await _maybe(getter(target_scope, job_id))
            except Exception:
                return False
            return _field(job, "status") in {"succeeded", "failed", "cancelled"}
        if stage == "waiting_dependency" and state.get("dependency") == "storyboard_scenario_writer":
            # writer 未接続で止まった run は、writer が接続された worker で resume する。
            return callable(self.scenario_writer_factory) and not _claim_is_active(state)
        if stage == "waiting_dependency" and state.get("dependency") == "storyboard_scenario":
            # Stage A/B の PromptStore job が終われば resume する。
            scenario_job = state.get("scenario_job") or {}
            job_id = scenario_job.get("job_id") if isinstance(scenario_job, Mapping) else None
            getter = getattr(self.prompt_store, "get_job", None)
            sequence_id = state.get("sequence_id")
            if not job_id or not callable(getter) or not isinstance(sequence_id, str):
                return False
            try:
                target_scope = await self.resolve_scope(sequence_id)
                job = await _maybe(getter(target_scope, job_id))
            except Exception:  # noqa: BLE001 - 照会失敗は「まだresumeしない」に倒す
                return False
            return _field(job, "status") in {"succeeded", "failed", "cancelled"}
        if stage == "waiting_dependency" and state.get("dependency") == "prompt_compiler":
            compilation = state.get("prompt_compilation") or {}
            job_ids = compilation.get("job_ids", ()) if isinstance(compilation, Mapping) else ()
            getter = getattr(self.prompt_store, "get_job", None)
            if not job_ids or not callable(getter):
                return False
            try:
                sequence_id = state.get("sequence_id")
                if not isinstance(sequence_id, str):
                    return False
                target_scope = await self.resolve_scope(sequence_id)
                jobs = [await _maybe(getter(target_scope, job_id)) for job_id in job_ids]
            except Exception:
                return False
            return all(_field(job, "status") in {"succeeded", "failed", "cancelled"} for job in jobs)
        if stage == "waiting_dependency" and state.get("dependency") == "image_postprocess_hook":
            sequence_id = state.get("sequence_id")
            if not isinstance(sequence_id, str):
                return False
            target_scope = await self.resolve_scope(sequence_id)
            return self._build_postprocessor(sequence_id, state, target_scope) is not None
        if stage != "waiting_dependency" or state.get("dependency") != "image_postprocess_run":
            return False
        sequence_id = state.get("sequence_id")
        if not isinstance(sequence_id, str):
            return False
        target_scope = await self.resolve_scope(sequence_id)
        scenes = state.get("scenes") if isinstance(state.get("scenes"), (list, tuple)) else ()
        for scene in scenes:
            if not isinstance(scene, Mapping):
                continue
            attempts = scene.get("attempts") if isinstance(scene.get("attempts"), (list, tuple)) else ()
            for attempt in attempts:
                if not isinstance(attempt, Mapping):
                    continue
                postprocess = attempt.get("postprocess")
                receipt = postprocess.get("receipt") if isinstance(postprocess, Mapping) else None
                stages = receipt.get("stages") if isinstance(receipt, Mapping) else None
                for stage_receipt in stages if isinstance(stages, (list, tuple)) else ():
                    run_id = stage_receipt.get("run_id") if isinstance(stage_receipt, Mapping) else None
                    # 旧深度制限でreceiptが欠落した場合、保存済み原画から
                    # 冪等なpostprocess経路を再照合してreceiptを復元する。
                    if run_id == "[depth-limit]":
                        return True
                    if isinstance(run_id, str) and await self._postprocess_run_terminal(run_id, target_scope):
                        return True
        return False

    def _track_background(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _run_scheduled(self, sequence_id: str, claimed: Mapping[str, Any]) -> None:
        try:
            target_scope = await self.resolve_scope(sequence_id)
            service = self._service(sequence_id, claimed, scope=target_scope)
            await watch_long_running("scheduled_start", sequence_id, service.start_scheduled(claimed))
        except asyncio.CancelledError:
            _LOGGER.warning("storyboard automation scheduled start cancelled: sequence_id=%s", sequence_id if _SEQUENCE_ID_RE.match(str(sequence_id)) else "[invalid]")
            raise
        except Exception as exc:
            log_swallowed_exception("scheduled_start", sequence_id, exc)
            return

    def _schedule_resume(self, sequence_id: str) -> bool:
        """同じSequenceのresumeを、前のtaskが終わるまで重ねない。"""

        if sequence_id in self._resume_inflight:
            return False
        self._resume_inflight.add(sequence_id)

        async def guarded() -> None:
            try:
                await self._run_resume(sequence_id)
            finally:
                self._resume_inflight.discard(sequence_id)

        self._track_background(asyncio.create_task(guarded()))
        return True

    async def _run_resume(self, sequence_id: str) -> None:
        try:
            target_scope = await self.resolve_scope(sequence_id)
            reader = self._service(sequence_id, {}, scope=target_scope)
            state = await reader.get(sequence_id)
            if not isinstance(state, Mapping):
                return
            service = self._service(sequence_id, state, scope=target_scope)
            await watch_long_running("resume", sequence_id, service.resume(sequence_id))
        except asyncio.CancelledError:
            # 取消しでresumeが途中終了すると失敗が保存されないため、痕跡だけ残す。
            _LOGGER.warning("storyboard automation resume cancelled: sequence_id=%s", sequence_id if _SEQUENCE_ID_RE.match(str(sequence_id)) else "[invalid]")
            raise
        except Exception as exc:
            log_swallowed_exception("resume", sequence_id, exc)
            return

    @staticmethod
    def _state_references_run(state: Mapping[str, Any], run_id: str) -> bool:
        for scene in state.get("scenes", ()) if isinstance(state.get("scenes"), (list, tuple)) else ():
            if not isinstance(scene, Mapping):
                continue
            for attempt in scene.get("attempts", ()) if isinstance(scene.get("attempts"), (list, tuple)) else ():
                if not isinstance(attempt, Mapping):
                    continue
                if str(attempt.get("run_id") or "") == run_id:
                    return True
                postprocess = attempt.get("postprocess")
                receipt = postprocess.get("receipt") if isinstance(postprocess, Mapping) else None
                stages = receipt.get("stages") if isinstance(receipt, Mapping) else None
                if isinstance(stages, (list, tuple)) and any(
                    isinstance(stage, Mapping) and str(stage.get("run_id") or "") == run_id
                    for stage in stages
                ):
                    return True
        return False

    async def on_run_completed(
        self,
        *,
        scope: ScopeContext | None = None,
        run: Any = None,
        completed: Any = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        """完了Runに対応するSequence automationだけをdurable resumeする。"""

        if scope is not None and (
            scope.workspace_id != self.scope.workspace_id
            or scope.project_id != self.scope.project_id
        ):
            return []
        completed_run = completed or run
        run_id = _field(completed_run, "run_id")
        if not isinstance(run_id, str) or not run_id:
            return []
        request = _field(completed_run, "request_json", {})
        request = request if isinstance(request, Mapping) else {}
        candidates: list[str] = []
        scenario_id = request.get("scenario_id")
        if isinstance(scenario_id, str) and _SEQUENCE_ID_RE.fullmatch(scenario_id):
            candidates.append(scenario_id)
        sequences = await self._sequences()
        if not candidates:
            candidates.extend(
                str(_field(sequence, "id"))
                for sequence in sequences
                if isinstance(_field(sequence, "id"), str)
                and _SEQUENCE_ID_RE.fullmatch(str(_field(sequence, "id")))
                and self._state_references_run(
                    (_field(sequence, "provenance", {}) or {}).get("storyboard_automation", {})
                    if isinstance(_field(sequence, "provenance", {}), Mapping)
                    else {},
                    run_id,
                )
            )
        results: list[dict[str, Any]] = []
        for sequence_id in dict.fromkeys(candidates):
            service = self._service(sequence_id, {})
            state = await service.get(sequence_id)
            if not isinstance(state, Mapping):
                continue
            if not scenario_id and not self._state_references_run(state, run_id):
                continue
            target_scope = await self.resolve_scope(sequence_id)
            service = self._service(sequence_id, state, scope=target_scope)
            try:
                resumed = await service.resume(sequence_id)
            except StoryboardAutomationNotFound:
                continue
            results.append(
                {
                    "sequence_id": sequence_id,
                    "stage": str(resumed.get("stage") or "") if isinstance(resumed, Mapping) else "",
                }
            )
        return results

    async def dispatch_due(
        self,
        *,
        scope: ScopeContext | None = None,
        now: datetime | None = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        """既存worker tickからdueをCAS claimし、通常startへ渡す。"""

        if scope is not None and (
            scope.workspace_id != self.scope.workspace_id
            or scope.project_id != self.scope.project_id
        ):
            return []
        results: list[dict[str, Any]] = []
        sequences = await self._sequences()
        for sequence in self._rotated_sequences(sequences):
            sequence_id = _field(sequence, "id")
            if not isinstance(sequence_id, str) or not _SEQUENCE_ID_RE.fullmatch(sequence_id):
                continue
            try:
                provenance = _field(sequence, "provenance", {})
                state = provenance.get(AUTOMATION_PROVENANCE_KEY) if isinstance(provenance, Mapping) else None
                if not isinstance(state, Mapping):
                    continue
                if await self._needs_reconcile(state):
                    if self._schedule_resume(sequence_id):
                        results.append(
                            {
                                "sequence_id": sequence_id,
                                "stage": "reconcile_dispatching",
                                "reason": "completion_reconcile",
                            }
                        )
                    continue
                schedule = state.get("schedule")
                if not isinstance(schedule, Mapping) or schedule.get("enabled") is not True:
                    continue
                service = self._service(sequence_id, {})
                claimed = await service.claim_schedule_due(sequence_id, now=now)
                if claimed is None:
                    continue
                task = asyncio.create_task(self._run_scheduled(sequence_id, claimed))
                self._track_background(task)
                results.append({"sequence_id": sequence_id, "stage": "scheduled_dispatching"})
            except Exception:
                # 1 Sequenceの依存障害で他Sequenceと既存queueを止めない。
                continue
        return results


__all__ = ["StoryboardAutomationCoordinator"]
