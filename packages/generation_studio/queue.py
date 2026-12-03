"""Durable-run semantics shared by API and worker.

``InMemoryRunQueue`` is a deterministic fake used for unit/fake evidence.  It
mirrors the PostgreSQL transaction contract (idempotency uniqueness, lease
fencing, and legal transitions) and is not a production persistence fallback.
The production repository uses the same domain methods around SQL row locks.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import math
import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from .anima_reference import AnimaReferenceError, reject_retired_inpaint_request
from .domain import (
    COMFY_POLL_LIMIT_REASONS,
    IMAGE_RUN_PURPOSES,
    PROVIDER_GENERATION_STATES,
    AssetMediaMismatch,
    AssetMetadata,
    ExecutionManifest,
    FencingError,
    IdempotencyConflict,
    InvalidTransition,
    MembershipRole,
    OutputVersion,
    RunSnapshot,
    RunStatus,
    ScopeContext,
    ScopeViolation,
    body_digest,
    event_cursor,
    lease_deadline,
    lease_expired,
    normalize_creation_artifact_pin,
    opaque_id,
    parse_event_cursor,
    runtime_artifact_document,
    utc_now,
    validate_previs_video_manifest,
    validate_previs_video_request,
)
from .provider_lifecycle import (
    assert_previs_result_resumable,
    is_bfl_image_run,
    uses_provider_lifecycle,
    validated_provider_receipt,
)
from .security import reject_secret_or_path


_TURBO_OUTPUT_FIELDS = frozenset({"output_asset_ids", "output_version_ids", "related_asset_ids"})


def _reject_turbo_output_fields(request: Mapping[str, Any]) -> None:
    if request.get("generation_method") == "h3_turbo" and _TURBO_OUTPUT_FIELDS.intersection(request):
        raise ValueError("H3 Turbo output fields are server-owned")


def _turbo_output_projection(run: Any, versions: Any) -> dict[str, list[str]]:
    """Reconstruct succeeded output fields from immutable scoped output versions."""
    run_id = getattr(run, "run_id", None) or getattr(run, "id", None)
    rows = list(versions)
    def version_id(row):
        return getattr(row, "output_version_id", None) or getattr(row, "id", None)
    def valid(row):
        return (row.run_id == run_id and row.manifest_id == run.manifest_id
                and row.workspace_id == run.workspace_id and row.project_id == run.project_id
                and row.immutable is True)
    primary = [row for row in rows if version_id(row) == run.output_version_id and valid(row)]
    if len(primary) != 1 or not run.manifest_id or not run.output_version_id:
        raise ValueError("H3 Turbo durable output is unavailable")
    main = primary[0]
    provenance = main.provenance_json
    if not isinstance(provenance, Mapping):
        raise ValueError("H3 Turbo output provenance is invalid")
    related = provenance.get("related_assets", [])
    if not isinstance(related, list):
        raise ValueError("H3 Turbo related outputs are invalid")
    assets, ids, related_ids = [main.asset_id], [version_id(main)], []
    for item in related:
        if not isinstance(item, Mapping) or not isinstance(item.get("asset_id"), str):
            raise ValueError("H3 Turbo related output is invalid")
        related_ids.append(item["asset_id"])
        if item.get("role") != "video_preview" or item.get("checksum") == main.checksum:
            continue
        matches = [row for row in rows if valid(row) and row.asset_id == item["asset_id"]
                   and row.checksum == item.get("checksum")]
        if len(matches) != 1:
            raise ValueError("H3 Turbo preview output is unavailable")
        assets.append(matches[0].asset_id)
        ids.append(version_id(matches[0]))
    result = {"output_asset_ids": assets, "output_version_ids": ids}
    if related:
        result["related_asset_ids"] = related_ids
    return result


def _validate_turbo_execution_receipt(run: Any, receipt: Any, *, output_versions: Any = ()) -> dict[str, Any]:
    """Accept only a bounded, non-secret execution receipt bound to this Run."""
    if not isinstance(receipt, dict) or set(receipt) != {"runtime_receipt", "compiled_graph_hash"}:
        raise ValueError("invalid H3 Turbo execution receipt")
    runtime = receipt["runtime_receipt"]
    if not isinstance(runtime, dict) or set(runtime) != {"request_digest", "source_graph_hash", "evidence"}:
        raise ValueError("invalid H3 Turbo runtime receipt")
    for value in (receipt["compiled_graph_hash"], runtime["request_digest"], runtime["source_graph_hash"]):
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("invalid H3 Turbo receipt digest")
    request = run.request_json
    if not isinstance(request, Mapping) or request.get("generation_method") != "h3_turbo":
        raise ValueError("H3 Turbo receipt does not match immutable request")
    present = _TURBO_OUTPUT_FIELDS.intersection(request)
    if run.status == RunStatus.SUCCEEDED:
        expected_output = _turbo_output_projection(run, output_versions)
        if present != set(expected_output) or any(request[key] != value for key, value in expected_output.items()):
            raise ValueError("H3 Turbo output fields do not match durable output")
    elif present:
        raise ValueError("H3 Turbo output fields are not yet valid")
    original_request = {key: value for key, value in request.items() if key not in _TURBO_OUTPUT_FIELDS}
    if (runtime["request_digest"] != run.request_digest
            or runtime["request_digest"] != body_digest(original_request)
            or runtime["source_graph_hash"] != original_request.get("compiled_graph_hash")):
        raise ValueError("H3 Turbo receipt does not match immutable request")
    evidence = runtime["evidence"]
    expected = {"runtime_receipt_sha256", "runtime_issuer", "runtime_issued_at", "runtime_expires_at", "dependency_hashes", "registry"}
    if not isinstance(evidence, dict) or set(evidence) not in (expected, {"receipt_id"}):
        raise ValueError("invalid H3 Turbo verifier evidence")
    # Evidence is server-generated; limit all leaves to identifiers, digests,
    # timestamps and booleans, never prompt text or arbitrary nested objects.
    def check(value: Any, depth: int = 0) -> None:
        if depth > 3:
            raise ValueError("invalid H3 Turbo evidence nesting")
        if isinstance(value, dict):
            if len(value) > 32 or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,80}", k) for k in value):
                raise ValueError("invalid H3 Turbo evidence keys")
            for child in value.values():
                check(child, depth + 1)
        elif isinstance(value, list):
            if len(value) > 8:
                raise ValueError("invalid H3 Turbo evidence list")
            for child in value:
                check(child, depth + 1)
        elif isinstance(value, str):
            if not re.fullmatch(r"[A-Za-z0-9_.:+-]{1,256}", value):
                raise ValueError("invalid H3 Turbo evidence value")
        elif type(value) not in (bool, int):
            raise ValueError("invalid H3 Turbo evidence value")
    check(evidence)
    reject_secret_or_path(receipt, "h3_turbo_receipt")
    return deepcopy(receipt)

# Canvas Agent PromptJobs are API-owned asynchronous work. Remote provider
# calls keep the 105-second budget. A local Canvas tool loop has a separate,
# bounded window for Qwen turns, managed image-tool inference, and the Qwen
# reload after a tool; the first Qwen cold start is added by the worker.
CANVAS_PROMPT_DEADLINE_SECONDS = 105.0
CANVAS_PROMPT_LOCAL_RUNTIME_STARTUP_SECONDS = 120.0
CANVAS_PROMPT_LOCAL_RUNTIME_STARTUP_MAX_SECONDS = 600.0
CANVAS_PROMPT_LOCAL_TOOL_LOOP_SECONDS = 480.0
SHARED_LOCAL_INITIAL_ACQUIRE_TIMEOUT_SECONDS = 600.0

_REMOTE_VIDEO_RECONCILE_STATES = frozenset(
    {"submitting", "queued", "submitted", "processing", "succeeded", "failed", "cancelled"}
)
_REMOTE_VIDEO_TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
# Native cloud image calls are paid on every submission.  A generic retry has
# no request body through which the caller can provide fresh consent, so both
# the API route and this queue seam reject retries for the exact server-owned
# provider/model pairs.
_NATIVE_CLOUD_IMAGE_PAIRS = frozenset(
    {
        ("openai", "gpt-image-2"),
        ("google", "gemini-3.1-flash-image"),
        ("bfl", "flux-3-image"),
    }
)
_BROWSER_IMAGE_PAIRS = frozenset(
    {
        ("chatgpt_browser", "chatgpt-web-images"),
        ("gemini_browser", "nano-banana-web"),
    }
)
try:
    # The browser provider owns the safe error vocabulary.  Reuse it here so
    # generic direct retries recognize the same uncertainty codes as worker
    # failure events without accepting arbitrary journal/exception text.
    from .browser_image_provider import _SAFE_FAILURE_CODES as _BROWSER_SAFE_FAILURE_CODES
except ModuleNotFoundError:  # pragma: no cover - legacy wheel without browser lane
    _BROWSER_SAFE_FAILURE_CODES = frozenset()
_BROWSER_RECONCILIATION_REASONS = frozenset(
    {*_BROWSER_SAFE_FAILURE_CODES, "remote_generation_uncertain"}
)

_RUN_BOUND_OUTPUT_PROVENANCE_KEYS = frozenset(
    {
        "generation_result",
        "image_postprocess",
        "video_postprocess",
        "actual_seed",
        "seed_provenance",
        "seed_evidence",
        "requested_seed",
        "requested_version",
        "provider_generation_id",
        "provider_task_id",
        "provider_receipt_digest",
        "image_semantics_digest",
        "grounding",
        "resolution",
    }
)
_RUN_BOUND_OUTPUT_PROVENANCE_PREFIXES = ("image_postprocess_", "video_postprocess_", "requested_")


def _asset_provenance_for_output_version(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep generic Asset facts while excluding Run-bound legacy facts."""

    return {
        str(key): child
        for key, child in value.items()
        if isinstance(key, str)
        and key not in _RUN_BOUND_OUTPUT_PROVENANCE_KEYS
        and not key.startswith(_RUN_BOUND_OUTPUT_PROVENANCE_PREFIXES)
    }


def _browser_retry_requires_reconciliation(run: Any, request_json: Mapping[str, Any]) -> bool:
    """Block same-Run generic retry after a browser submission may exist."""

    executor_kind = request_json.get("executor_kind") or getattr(run, "executor_kind", None)
    if executor_kind != "remote_image":
        return False
    pair = (
        str(request_json.get("provider_id") or getattr(run, "provider_id", None) or ""),
        str(request_json.get("model_id") or getattr(run, "model_id", None) or ""),
    )
    if pair not in _BROWSER_IMAGE_PAIRS:
        return False
    disposition = _browser_retry_disposition(run, request_json)
    reason = getattr(run, "quarantine_reason", None)
    state = getattr(run, "provider_generation_state", None)
    if reason == "journal_invalid":
        # A durable invalid-journal marker is stronger than any stale cache
        # projection and requires reconciliation before the Run can reopen.
        return True
    if disposition == "replayable":
        # The worker will still recompute the full provider request digest
        # before adopting the cached bytes.  A validated cache is the only
        # disposition allowed to override a generic uncertainty quarantine.
        return False
    if disposition == "uncertain":
        return True
    if disposition == "safe_pre_submit":
        # A missing/pre-submit journal cannot erase durable Run evidence that
        # this row was quarantined for an external submission uncertainty.
        status_value = getattr(getattr(run, "status", None), "value", getattr(run, "status", None))
        return status_value == "quarantined" and (
            bool(isinstance(reason, str) and reason in _BROWSER_RECONCILIATION_REASONS)
            or state in {"submitting", "submitted", "processing", "submit_uncertain"}
        )
    if isinstance(reason, str) and reason in _BROWSER_RECONCILIATION_REASONS:
        return True
    return state in {"submitting", "submitted", "processing", "submit_uncertain"}


def _browser_retry_disposition(run: Any, request_json: Mapping[str, Any]) -> str | None:
    """Read a server-owned browser journal disposition when available.

    The helper intentionally receives only the durable Run identity and exact
    provider/model pair. It owns the trusted journal root and performs output
    integrity checks; the worker repeats the full request digest check before
    returning cached bytes. ``None`` means an older deployment has no helper,
    so the conservative Run reason/state fallback remains in effect.
    """

    pair = (
        str(request_json.get("provider_id") or getattr(run, "provider_id", None) or ""),
        str(request_json.get("model_id") or getattr(run, "model_id", None) or ""),
    )
    if pair not in _BROWSER_IMAGE_PAIRS:
        return None
    helper = None
    for module_name in ("generation_studio.browser_image_provider",):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        helper = getattr(module, "read_browser_generation_retry_status", None)
        if callable(helper):
            break
    if not callable(helper):
        return None
    run_id = getattr(run, "run_id", None) or getattr(run, "id", None)
    if not isinstance(run_id, str):
        return "uncertain"
    try:
        value = helper(run_id, pair[0], pair[1])
        if inspect.isawaitable(value):
            return "uncertain"
    except Exception:
        return "uncertain"
    if value is None:
        return "safe_pre_submit"
    disposition = value.get("disposition") if isinstance(value, Mapping) else getattr(value, "disposition", None)
    if isinstance(disposition, str):
        normalized = disposition.strip().lower()
        if normalized in {"safe_pre_submit", "replayable", "uncertain"}:
            return normalized
    replayable = value.get("replayable") if isinstance(value, Mapping) else getattr(value, "replayable", None)
    if replayable is True:
        return "replayable"
    uncertain = value.get("uncertain") if isinstance(value, Mapping) else getattr(value, "uncertain", None)
    if uncertain is True:
        return "uncertain"
    return "uncertain"


def _consume_detached_task(task: asyncio.Task[Any]) -> None:
    """Drain a best-effort background task without exposing provider output."""

    try:
        if not task.cancelled():
            task.result()
    except BaseException:  # noqa: BLE001, S110 - detached teardown must never leak provider details
        # The durable lifecycle row is authoritative.  Teardown/getter
        # exceptions must not be surfaced with prompt/provider details after a
        # timeout commit.
        pass


async def _await_bounded(awaitable: Any, *, timeout: float = 1.0) -> Any:
    """Await one best-effort operation without hanging on cancellation-resistant code."""

    task = asyncio.ensure_future(awaitable)
    try:
        # Shield prevents wait_for from cancelling an operation that may
        # ignore cancellation.  The caller can then detach it safely after
        # the bounded timeout while the durable state remains terminal.
        return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
    except TimeoutError:
        if not task.done():
            task.cancel()
        task.add_done_callback(_consume_detached_task)
        return None
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
        task.add_done_callback(_consume_detached_task)
        raise


def is_canvas_prompt_job(job: Any) -> bool:
    """Return whether ``job`` is the provider-backed Canvas PromptJob family."""

    request = getattr(job, "request", None)
    return bool(
        getattr(request, "media", None) == "canvas"
        and getattr(job, "purpose", None) == "canvas_plan"
    )


def canvas_prompt_deadline(
    job: Any,
    *,
    timeout_seconds: float = CANVAS_PROMPT_DEADLINE_SECONDS,
    local_runtime_startup_seconds: float = CANVAS_PROMPT_LOCAL_RUNTIME_STARTUP_SECONDS,
) -> datetime:
    """Compute an immutable deadline from the durable creation time.

    PromptGenerationJob does not need a second mutable deadline column: its
    ``created_at`` is already persisted and is part of the durable receipt.
    Local OpenAI-compatible jobs get the configured bounded initial runtime
    startup window in addition to their local tool-loop budget. Remote jobs
    retain the provider request budget. Invalid/missing timestamps fail
    closed to an already-expired deadline; callers consequently terminalize
    the job instead of granting unbounded time.
    """

    try:
        numeric_timeout = float(timeout_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Canvas PromptJob deadline must be within the server-owned budget") from exc
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(numeric_timeout)
        or numeric_timeout <= 0
        or numeric_timeout > CANVAS_PROMPT_DEADLINE_SECONDS
    ):
        raise ValueError("Canvas PromptJob deadline must be within the server-owned budget")
    try:
        local_startup = float(local_runtime_startup_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Canvas local runtime startup window is invalid") from exc
    if (
        isinstance(local_runtime_startup_seconds, bool)
        or not isinstance(local_runtime_startup_seconds, (int, float))
        or not math.isfinite(local_startup)
        or local_startup < 0
        or local_startup > CANVAS_PROMPT_LOCAL_RUNTIME_STARTUP_MAX_SECONDS
    ):
        raise ValueError("Canvas local runtime startup window is invalid")
    request = getattr(job, "request", None)
    if getattr(request, "provider_id", None) == "local_openai":
        numeric_timeout = max(numeric_timeout, CANVAS_PROMPT_LOCAL_TOOL_LOOP_SECONDS)
        model_id = getattr(request, "model_id", "")
        numeric_timeout += (
            SHARED_LOCAL_INITIAL_ACQUIRE_TIMEOUT_SECONDS
            if isinstance(model_id, str) and model_id.startswith("shared:") and len(model_id) > len("shared:")
            else local_startup
        )
    created_at = getattr(job, "created_at", None)
    if not isinstance(created_at, datetime):
        return datetime.now(timezone.utc) - timedelta(seconds=1)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return created_at + timedelta(seconds=numeric_timeout)


def _copy_prompt_job(job: Any) -> Any:
    copier = getattr(job, "model_copy", None)
    return copier(deep=True) if callable(copier) else job


# These are the only failure reasons that the worker may assign through the
# shared Canvas terminal CAS.  Keeping the set closed prevents a provider or
# browser-controlled string from becoming a durable lifecycle code.
_CANVAS_PROMPT_FAILURE_CODES = frozenset(
    {
        "provider_timeout",
        "worker_interrupted",
        "worker_lease_expired",
        "generation_failed",
    }
)


async def terminalize_canvas_prompt_timeout(
    store: Any,
    scope: Any,
    job: Any,
    *,
    failure_code: str = "provider_timeout",
    worker_id: str | None = None,
    fencing_token: int | None = None,
) -> Any:
    """Fence and terminalize a Canvas PromptJob with a server-owned failure.

    The state transition is deliberately implemented outside ``llm.py`` so a
    worker can commit a timeout/interruption before it asks a slow
    provider/runtime to tear down.  Both the in-memory fake and PostgreSQL
    store use the same compare-and-swap predicate: scope, current lease owner
    and fencing token.  The fencing token is incremented on success, making
    any late provider completion stale even when it runs in another process.

    ``failure_code`` is deliberately narrow and server-owned.  The helper is
    named for the original timeout path, but the same durable CAS is needed
    when the worker is interrupted, a lease expires after the only Canvas
    attempt, or an otherwise-unhandled provider exception must be terminalized.

    A race that already committed cancellation/failure/success simply returns
    the current terminal snapshot.  It never overwrites a newer owner or
    resurrects a terminal row.
    """

    if failure_code not in _CANVAS_PROMPT_FAILURE_CODES:
        raise ValueError("failure_code is not a bounded server-owned value")
    if not is_canvas_prompt_job(job):
        raise ValueError("timeout terminalization requires a Canvas PromptJob")
    job_id = getattr(job, "job_id", None)
    workspace_id = getattr(scope, "workspace_id", None)
    project_id = getattr(scope, "project_id", None)
    if not isinstance(job_id, str) or not workspace_id or not project_id:
        raise ValueError("Canvas PromptJob timeout scope is invalid")
    expected_owner = worker_id if worker_id is not None else getattr(job, "lease_owner", None)
    expected_token = int(
        fencing_token if fencing_token is not None else getattr(job, "fencing_token", 0) or 0
    )
    now = datetime.now(timezone.utc)
    terminal_statuses = {"succeeded", "failed", "cancelled"}

    # The explicit fake queue is intentionally kept process-local.  Acquire
    # its lock so an in-flight provider result and this timeout CAS cannot
    # interleave.  Other fake stores with a ``jobs`` map get the same guarded
    # semantics without importing SQLAlchemy.
    jobs = getattr(store, "jobs", None)
    lock = getattr(store, "_lock", None)
    if isinstance(jobs, dict) and lock is not None and not hasattr(store, "session_factory"):
        async with lock:
            latest = jobs.get(job_id)
            if latest is None:
                raise KeyError("prompt generation job not found")
            if (
                getattr(latest, "workspace_id", None) != workspace_id
                or getattr(latest, "project_id", None) != project_id
            ):
                raise ValueError("Canvas PromptJob is outside the current scope")
            if getattr(latest, "status", None) in terminal_statuses:
                return _copy_prompt_job(latest)
            latest_owner = getattr(latest, "lease_owner", None)
            latest_token = int(getattr(latest, "fencing_token", 0) or 0)
            # Queued rows have no lease yet and may be expired while waiting;
            # running/recovering rows must match the exact worker fence.
            if latest_owner != expected_owner or latest_token != expected_token:
                return _copy_prompt_job(latest)
            if getattr(latest, "status", None) not in {"queued", "running", "recovering"}:
                return _copy_prompt_job(latest)
            updated = latest.model_copy(
                update={
                    "status": "failed",
                    "error_code": failure_code,
                    "cancel_requested": True,
                    "cancellation_requested_at": getattr(latest, "cancellation_requested_at", None) or now,
                    "lease_owner": None,
                    "claimed_by": None,
                    "lease_expires_at": None,
                    "recovering": False,
                    # Incrementing the fence is what rejects a late provider
                    # result in a different process, not merely the status.
                    "fencing_token": latest_token + 1,
                    "updated_at": now,
                }
            )
            jobs[job_id] = updated
            emitter = getattr(store, "_emit", None)
            if callable(emitter):
                emitter(scope, "prompt_generation.failed", {"job_id": job_id, "error_code": failure_code})
            return _copy_prompt_job(updated)

    # Production PostgreSQL path.  Keep imports lazy: the queue/run fake is
    # also used by source-tree tests without requiring SQLAlchemy at import
    # time.  The row update itself is the durable commit boundary.
    session_factory = getattr(store, "session_factory", None)
    if callable(session_factory):
        from sqlalchemy import update

        try:
            from .models import PromptGenerationJobRecord
        except ImportError:
            from generation_studio.models import PromptGenerationJobRecord

        async with session_factory() as session:
            stmt = (
                update(PromptGenerationJobRecord)
                .where(
                    PromptGenerationJobRecord.id == job_id,
                    PromptGenerationJobRecord.workspace_id == workspace_id,
                    PromptGenerationJobRecord.project_id == project_id,
                    PromptGenerationJobRecord.media == "canvas",
                    PromptGenerationJobRecord.purpose == "canvas_plan",
                    PromptGenerationJobRecord.status.in_(["queued", "running", "recovering"]),
                    PromptGenerationJobRecord.fencing_token == expected_token,
                )
            )
            if expected_owner is None:
                stmt = stmt.where(PromptGenerationJobRecord.lease_owner.is_(None))
            else:
                stmt = stmt.where(PromptGenerationJobRecord.lease_owner == expected_owner)
            result = await session.execute(
                stmt.values(
                    status="failed",
                    error_code=failure_code,
                    cancel_requested=True,
                    cancellation_requested_at=now,
                    lease_owner=None,
                    claimed_by=None,
                    lease_expires_at=None,
                    recovering=False,
                    fencing_token=PromptGenerationJobRecord.fencing_token + 1,
                    updated_at=now,
                )
            )
            await session.commit()
            changed = int(getattr(result, "rowcount", 0) or 0) == 1
        getter = getattr(store, "get_job", None)
        # Build a local terminal projection first.  If the post-CAS read is
        # slow/unavailable, this projection prevents an in-process late
        # provider task from observing the stale ``running`` snapshot while
        # the committed PostgreSQL fence already rejects its write.
        fallback = _copy_prompt_job(
            job.model_copy(
                update={
                    "status": "failed",
                    "error_code": failure_code,
                    "cancel_requested": True,
                    "cancellation_requested_at": getattr(job, "cancellation_requested_at", None) or now,
                    "lease_owner": None,
                    "claimed_by": None,
                    "lease_expires_at": None,
                    "recovering": False,
                    "fencing_token": expected_token + 1,
                    "updated_at": now,
                }
            )
        )
        current = _copy_prompt_job(job)
        hydrated = False
        if callable(getter):
            try:
                loaded = await _await_bounded(getter(scope, job_id), timeout=1.0)
                if loaded is not None:
                    current = loaded
                    hydrated = True
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001, S110 - durable CAS already committed
                # The row CAS has already committed.  Keep the local
                # projection above and let the worker's best-effort cleanup
                # proceed without exposing database/provider details.
                pass
        if changed and (
            not hydrated
            or int(getattr(current, "fencing_token", 0) or 0) <= expected_token
        ):
            current = fallback
        if changed:
            # Keep the process-local projection in sync before a cancelled
            # provider task resumes; the next terminal write then fails its
            # incremented fencing check instead of restoring ``succeeded``.
            if isinstance(jobs, dict):
                jobs[job_id] = _copy_prompt_job(current)
            emitter = getattr(store, "_emit", None)
            if callable(emitter):
                emitter(scope, "prompt_generation.failed", {"job_id": job_id, "error_code": failure_code})
            # ``_write`` also persists the lifecycle event to the PostgreSQL
            # event table.  The row CAS above is already committed, so an
            # event-write outage is best effort and must not turn a successful
            # timeout transition into a worker exception.
            writer = getattr(store, "_write", None)
            if callable(writer):
                try:
                    persisted = writer(scope, job=current)
                    if hasattr(persisted, "__await__"):
                        await _await_bounded(persisted, timeout=1.0)
                except Exception:  # noqa: BLE001, S110 - timeout row is already committed
                    pass
        return _copy_prompt_job(current)

    raise TypeError("prompt store does not expose a durable timeout boundary")


@dataclass(frozen=True)
class RunCreateResult:
    run: RunSnapshot
    created: bool


@dataclass(frozen=True)
class Lease:
    run_id: str
    worker_id: str
    fencing_token: int
    expires_at: datetime


class InMemoryRunQueue:
    """Concurrency-safe fake of the PostgreSQL queue for Foundation evidence."""

    def __init__(self, lease_seconds: int = 30, *, workflow_registry: Any | None = None):
        self.lease_seconds = lease_seconds
        self.workflow_registry = workflow_registry
        self._runs: dict[str, RunSnapshot] = {}
        self._idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self._events: list[dict[str, Any]] = []
        self._outbox: list[dict[str, Any]] = []
        self._event_sequence = 0
        # Explicit fake persistence for the worker's durable ingest ordering.
        # These maps model the PostgreSQL Asset/Manifest/OutputVersion rows;
        # they are never used as a production fallback.
        self._assets: dict[tuple[str, str, str], AssetMetadata] = {}
        self._manifests: dict[str, ExecutionManifest] = {}
        self._output_versions: dict[str, OutputVersion] = {}
        self._hidden_outputs: set[str] = set()
        self._lock = asyncio.Lock()

    @staticmethod
    def _check_scope(scope: ScopeContext, run: RunSnapshot, *, write: bool = False) -> None:
        if scope.workspace_id != run.workspace_id or (scope.project_id is not None and scope.project_id != run.project_id):
            raise ScopeViolation("run is outside principal workspace/project scope")
        if run.principal_id != scope.principal_id and scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            raise ScopeViolation("run is outside principal scope")
        if write and not scope.can_write() and scope.role != MembershipRole.WORKER:
            raise ScopeViolation("write permission is required")

    def _record(self, run: RunSnapshot, event_type: str, **payload: Any) -> None:
        self._event_sequence += 1
        sequence = self._event_sequence
        cursor = event_cursor(sequence)
        event = {
            "event_id": cursor,
            "sequence": sequence,
            "cursor": cursor,
            "run_id": run.run_id,
            "workspace_id": run.workspace_id,
            "project_id": run.project_id,
            "event_type": event_type,
            "status": run.status.value,
            "payload": payload,
            "created_at": utc_now(),
        }
        self._events.append(event)
        self._outbox.append({**event, "published_at": None, "attempts": 0})

    @staticmethod
    def _backfill_asset_dimensions(
        existing: AssetMetadata,
        incoming: AssetMetadata,
    ) -> AssetMetadata:
        """Fill only nullable dimensions on an existing checksum row."""

        updates: dict[str, int] = {}
        if existing.width is None and incoming.width is not None:
            updates["width"] = incoming.width
        if existing.height is None and incoming.height is not None:
            updates["height"] = incoming.height
        return existing.model_copy(update=updates) if updates else existing

    async def create_run(
        self,
        scope: ScopeContext,
        request: Mapping[str, Any],
        *,
        idempotency_key: str,
        enqueue: bool = True,
    ) -> RunCreateResult:
        if not scope.can_write():
            raise ScopeViolation("run creation requires write permission")
        normalized_request = deepcopy(dict(request)) if request.get("purpose") == "video_previs" else dict(request)
        normalized_pin = normalize_creation_artifact_pin(
            normalized_request.get("creation_artifact_pin"),
            prompt_pin=normalized_request.get("prompt_pin"),
            default_media=str(normalized_request.get("output_kind")) if normalized_request.get("output_kind") in {"image", "video"} else None,
        )
        if normalized_pin is not None:
            normalized_request["creation_artifact_pin"] = normalized_pin
        elif "creation_artifact_pin" in normalized_request:
            normalized_request.pop("creation_artifact_pin", None)
        if any(
            key in normalized_request
            for key in (
                "provider_generation_id",
                "provider_generation_state",
                "provider_execution_receipt",
                "provider_next_reconcile_at",
                "next_reconcile_at",
            )
        ):
            raise ValueError("provider generation lifecycle fields are server-owned")
        _reject_turbo_output_fields(normalized_request)
        request = normalized_request
        if request.get("purpose") == "video_previs" or "previs_video" in request:
            validate_previs_video_request(request)
        digest = body_digest(request)
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        async with self._lock:
            existing = self._idempotency.get(key)
            if existing:
                old_digest, run_id = existing
                if old_digest != digest:
                    raise IdempotencyConflict("idempotency key was reused with a different request")
                return RunCreateResult(self._runs[run_id].model_copy(deep=True), False)
            reject_retired_inpaint_request(request)
            if scope.project_id is None:
                raise ScopeViolation("project scope is required to create a run")
            raw_purpose = request.get("purpose")
            purpose = (
                raw_purpose
                if raw_purpose
                in {
                    *IMAGE_RUN_PURPOSES,
                    "image_tool",
                    "video_prompt",
                    "video_previs",
                    "image_transform",
                    "h3_production",
                    "h3_refmod",
                    "h3_base",
                    "h3_reference",
                }
                else None
            )
            output_kind = request.get("output_kind") if request.get("output_kind") in {"image", "video", "audio"} else None
            if purpose in {"h3_base", "h3_reference"}:
                output_kind = output_kind or "video"
            raw_executor_kind = request.get("executor_kind")
            if (
                purpose == "body_repair"
                and raw_executor_kind != "comfy"
            ):
                raise ValueError(
                    "body_repair requires explicit comfy executor"
                )
            if (
                purpose == "image_transform"
                and raw_executor_kind != "local_media"
            ):
                raise ValueError(
                    "image_transform requires explicit local_media executor"
                )
            executor_kind = (
                raw_executor_kind
                if raw_executor_kind in {"comfy", "remote_image", "remote_video", "local_media", "local_image_tool"}
                else "comfy"
            )
            provider_id = request.get("provider_id") if isinstance(request.get("provider_id"), str) else None
            model_id = request.get("model_id") if isinstance(request.get("model_id"), str) else None
            input_asset_ids = tuple(value for value in (request.get("input_asset_ids") or ()) if isinstance(value, str))
            run = RunSnapshot(
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                idempotency_key=idempotency_key,
                request_digest=digest,
                request_json=dict(request),
                purpose=purpose,
                output_kind=output_kind,
                executor_kind=executor_kind,
                provider_id=provider_id,
                model_id=model_id,
                input_asset_ids=input_asset_ids,
                aspect_ratio=request.get("aspect_ratio") if isinstance(request.get("aspect_ratio"), str) else None,
                h3_application_id=request.get("h3_application_id"),
                h3_revision_id=request.get("h3_revision_id"),
                h3_plan_id=request.get("h3_plan_id"),
                video_plan_id=request.get("video_plan_id"),
                video_application_id=request.get("video_application_id"),
                video_job_id=request.get("video_job_id"),
            )
            self._runs[run.run_id] = run
            self._idempotency[key] = (digest, run.run_id)
            self._record(run, "run.created")
            if enqueue:
                run.transition(RunStatus.QUEUED)
                self._record(run, "run.queued")
            return RunCreateResult(run.model_copy(deep=True), True)

    async def get_run_by_idempotency(self, scope: ScopeContext, idempotency_key: str) -> RunSnapshot | None:
        """Return one authorized scoped Run for restart reconciliation.

        Idempotency uniqueness is principal-scoped, so a privileged project
        owner cannot use a global key scan to choose an arbitrary tenant's
        row.  Prefer the current principal and otherwise accept exactly one
        authorized candidate; ambiguous keys remain indistinguishable from a
        missing receipt.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        async with self._lock:
            candidates: list[RunSnapshot] = []
            for (principal_id, workspace_id, project_id, key), existing in self._idempotency.items():
                if workspace_id != scope.workspace_id or project_id != scope.project_id or key != idempotency_key:
                    continue
                run = self._runs.get(existing[1])
                if run is None or run.principal_id != principal_id:
                    continue
                try:
                    self._check_scope(scope, run)
                except ScopeViolation:
                    continue
                candidates.append(run)
            if not candidates:
                return None
            if len(candidates) > 1:
                # The key is not globally unique in the Foundation schema.
                # Returning an arbitrary row would turn this read path into an
                # existence oracle for another principal's receipt.
                return None
            return candidates[0].model_copy(deep=True)

    async def resolve_asset_metadata(self, scope: ScopeContext, asset_id: str) -> AssetMetadata:
        """Resolve one ready asset for trusted worker CAS reads."""

        async with self._lock:
            for (workspace_id, project_id, _checksum), metadata in self._assets.items():
                if metadata.asset_id != asset_id:
                    continue
                if workspace_id != scope.workspace_id or project_id != scope.project_id:
                    raise ScopeViolation("asset is outside current scope")
                if metadata.state.value != "ready" or not metadata.mime_type.lower().startswith("image/"):
                    raise AssetMediaMismatch("image generation inputs must be ready image assets")
                return metadata.model_copy(deep=True)
        raise ScopeViolation("asset not found")

    async def resolve_output_version_source(
        self,
        scope: ScopeContext,
        output_version_id: str,
    ) -> dict[str, Any]:
        """Resolve a ready image OutputVersion for Body Repair."""

        if scope.project_id is None:
            raise ScopeViolation(
                "project scope is required"
            )

        async with self._lock:
            version = self._output_versions.get(
                output_version_id
            )
            if version is None:
                raise ScopeViolation(
                    "source output version not found"
                )
            if (
                version.workspace_id != scope.workspace_id
                or version.project_id != scope.project_id
            ):
                raise ScopeViolation(
                    "source output version is outside current scope"
                )

            asset = next(
                (
                    metadata
                    for metadata in self._assets.values()
                    if metadata.asset_id == version.asset_id
                ),
                None,
            )
            if asset is None:
                raise ScopeViolation(
                    "source output asset not found"
                )
            if (
                asset.workspace_id != scope.workspace_id
                or asset.project_id != scope.project_id
            ):
                raise ScopeViolation(
                    "source output asset is outside current scope"
                )
            if (
                asset.state.value != "ready"
                or not asset.mime_type.lower().startswith("image/")
                or (
                    asset.width is not None
                    and (
                        isinstance(asset.width, bool)
                        or not isinstance(asset.width, int)
                        or asset.width <= 0
                    )
                )
                or (
                    asset.height is not None
                    and (
                        isinstance(asset.height, bool)
                        or not isinstance(asset.height, int)
                        or asset.height <= 0
                    )
                )
            ):
                raise ValueError(
                    "Body Repair source must be a ready image output"
                )

            return {
                "output_version_id": version.output_version_id,
                "output_id": version.output_id,
                "asset_id": asset.asset_id,
                "checksum": asset.checksum,
                "width": asset.width,
                "height": asset.height,
            }

    async def set_output_versions_hidden(self, scope: ScopeContext, output_version_ids: list[str], hidden: bool) -> list[str]:
        """Fake mirror of the PostgreSQL ``outputs.deleted_at`` soft marker."""

        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("project write scope is required")
        async with self._lock:
            versions = [self._output_versions.get(str(value)) for value in set(output_version_ids)]
            if any(version is None or version.workspace_id != scope.workspace_id or version.project_id != scope.project_id for version in versions):
                raise ScopeViolation("output version not found")
            output_ids = {version.output_id for version in versions if version is not None}
            if hidden:
                self._hidden_outputs.update(output_ids)
            else:
                self._hidden_outputs.difference_update(output_ids)
            return sorted(version.output_version_id for version in self._output_versions.values() if version.output_id in output_ids)

    async def list_hidden_output_versions(self, scope: ScopeContext) -> list[str]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        async with self._lock:
            return sorted(
                version.output_version_id
                for version in self._output_versions.values()
                if version.output_id in self._hidden_outputs and version.workspace_id == scope.workspace_id and version.project_id == scope.project_id
            )

    async def resolve_output_version_reference(
        self,
        scope: ScopeContext,
        output_version_id: str,
        *,
        expected_checksum: str | None = None,
        expected_media: str | None = None,
    ) -> dict[str, Any]:
        """Validate a ready scoped OutputVersion for reference actions."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        async with self._lock:
            version = self._output_versions.get(output_version_id)
            if version is None:
                raise ScopeViolation("source output version not found")
            if version.workspace_id != scope.workspace_id or version.project_id != scope.project_id:
                raise ScopeViolation("source output version is outside current scope")
            if expected_checksum is not None and str(version.checksum) != expected_checksum:
                raise ValueError("source output version checksum mismatch")
            asset = next((value for value in self._assets.values() if value.asset_id == version.asset_id), None)
            if asset is None or asset.workspace_id != scope.workspace_id or asset.project_id != scope.project_id:
                raise ScopeViolation("source output asset is outside current scope")
            if asset.state.value != "ready" or str(version.checksum) != str(asset.checksum):
                raise ValueError("source output asset is not ready")
            mime_type = str(asset.mime_type or "").lower()
            media = "image" if mime_type.startswith("image/") else "video" if mime_type.startswith("video/") else "audio" if mime_type.startswith("audio/") else None
            if media is None or (expected_media is not None and media != expected_media):
                raise ValueError("source output media is unsupported")
            return {
                "output_version_id": version.output_version_id,
                "output_id": version.output_id,
                "asset_id": asset.asset_id,
                "checksum": asset.checksum,
                "media": media,
                "run_id": version.run_id,
                "asset_route": f"/api/v1/assets/{asset.asset_id}/content",
                "mime_type": asset.mime_type,
                "width": asset.width,
                "height": asset.height,
                "duration_ms": asset.duration_ms,
                "created_at": version.created_at,
            }

    async def resolve_output_version_actual_seed(
        self,
        scope: ScopeContext,
        output_version_id: str,
        *,
        expected_run_id: str,
        expected_asset_id: str,
        expected_checksum: str,
    ) -> int | None:
        """既存immutable OutputVersionとRun/Asset/checksumを照合してseedを返す。"""
        source = await self.resolve_output_version_reference(
            scope,
            output_version_id,
            expected_checksum=expected_checksum,
            expected_media="image",
        )
        if source["run_id"] != expected_run_id or source["asset_id"] != expected_asset_id:
            raise ScopeViolation("generation result is outside the expected Run/output binding")
        from .image_provider import provider_reported_output_seed

        async with self._lock:
            version = self._output_versions[output_version_id]
            return provider_reported_output_seed(version.provenance_json)

    async def resolve_output_version_generation_result(
        self, scope: ScopeContext, output_version_id: str, *, expected_run_id: str,
        expected_asset_id: str, expected_checksum: str,
    ) -> dict[str, Any]:
        """Postgresと同じimmutable出力の根拠を返す。"""
        source = await self.resolve_output_version_reference(
            scope, output_version_id, expected_checksum=expected_checksum, expected_media="image",
        )
        if source["run_id"] != expected_run_id or source["asset_id"] != expected_asset_id:
            raise ScopeViolation("generation result is outside the expected Run/output binding")
        async with self._lock:
            version = self._output_versions[output_version_id]
            manifest = self._manifests.get(expected_run_id)
            return {
                "generation_result": version.provenance_json.get("generation_result", {}),
                "executor_kind": manifest.executor_kind if manifest is not None and manifest.manifest_id == version.manifest_id else None,
            }

    async def resolve_output_version_provenance(
        self,
        scope: ScopeContext,
        output_version_id: str,
        *,
        expected_run_id: str,
        expected_manifest_id: str,
        expected_asset_id: str,
        expected_checksum: str,
    ) -> dict[str, Any]:
        """Read Run-bound OutputVersion provenance after the full fake binding check."""

        source = await self.resolve_output_version_reference(
            scope,
            output_version_id,
            expected_checksum=expected_checksum,
            expected_media="image",
        )
        if source["run_id"] != expected_run_id or source["asset_id"] != expected_asset_id:
            raise ScopeViolation("output provenance is outside the expected Run/output binding")
        async with self._lock:
            version = self._output_versions.get(output_version_id)
            manifest = self._manifests.get(expected_run_id)
            if (
                version is None
                or version.workspace_id != scope.workspace_id
                or version.project_id != scope.project_id
                or version.run_id != expected_run_id
                or version.manifest_id != expected_manifest_id
                or version.asset_id != expected_asset_id
                or version.checksum != expected_checksum
                or not version.immutable
                or manifest is None
                or manifest.manifest_id != expected_manifest_id
                or manifest.run_id != expected_run_id
                or manifest.scope.workspace_id != scope.workspace_id
                or manifest.scope.project_id != scope.project_id
                or getattr(manifest, "immutable", True) is not True
            ):
                raise ScopeViolation("output provenance binding is unavailable")
            return {
                "output_version_id": version.output_version_id,
                "output_id": version.output_id,
                "run_id": version.run_id,
                "manifest_id": version.manifest_id,
                "asset_id": version.asset_id,
                "checksum": version.checksum,
                "provenance": dict(version.provenance_json or {}),
            }

    async def resolve_output_version_parent(
        self,
        scope: ScopeContext,
        output_version_id: str,
    ) -> dict[str, Any] | None:
        """Resolve parent lineage from the source Run snapshot in the fake store."""

        async with self._lock:
            version = self._output_versions.get(output_version_id)
            if version is None:
                raise ScopeViolation("source output version not found")
            if version.workspace_id != scope.workspace_id or version.project_id != scope.project_id:
                raise ScopeViolation("source output version is outside current scope")
            producer = next(
                (run for run in self._runs.values() if run.output_version_id == output_version_id),
                None,
            )
            if producer is None:
                return None
            request = producer.request_json if isinstance(producer.request_json, Mapping) else {}
            tool = request.get("image_tool") if isinstance(request.get("image_tool"), Mapping) else None
            parent_id = tool.get("source_output_version_id") if tool else None
            if not isinstance(parent_id, str):
                return None
            parent = self._output_versions.get(parent_id)
            if parent is None:
                return None
            asset = next((item for item in self._assets.values() if item.asset_id == parent.asset_id), None)
            if asset is None:
                return None
            return {
                "output_version_id": parent.output_version_id,
                "output_id": parent.output_id,
                "asset_id": asset.asset_id,
                "checksum": asset.checksum,
                "mime_type": asset.mime_type,
                "media": "image",
                "run_id": parent.run_id,
            }

    async def resolve_output_version_parents(self, scope: ScopeContext, output_version_ids: list[str]) -> dict[str, str]:
        result: dict[str, str] = {}
        for output_id in list(dict.fromkeys(output_version_ids))[:200]:
            try:
                parent = await self.resolve_output_version_parent(scope, output_id)
            except ScopeViolation:
                continue
            if parent is not None:
                result[output_id] = parent["output_version_id"]
        return result

    async def resolve_h3_media_metadata(
        self,
        scope: ScopeContext,
        *,
        source_type: str,
        source_id: str,
        expected_checksum: str | None = None,
    ) -> AssetMetadata:
        """Resolve one scoped ready image/video/audio Asset for H3 execution."""

        if source_type not in {"asset", "output_version"}:
            raise ValueError("H3 media source type is invalid")

        def _accept_mime(mime: str) -> bool:
            lowered = str(mime or "").lower()
            return lowered.startswith(("image/", "video/", "audio/"))

        async with self._lock:
            resolved_asset_id = source_id
            if source_type == "output_version":
                row = self._output_versions.get(source_id)
                if row is None:
                    raise ScopeViolation("H3 output version not found")
                if row.workspace_id != scope.workspace_id or row.project_id != scope.project_id:
                    raise ScopeViolation("H3 output version is outside current scope")
                if expected_checksum and str(row.checksum) != expected_checksum:
                    raise ValueError("H3 output version checksum mismatch")
                resolved_asset_id = str(row.asset_id)
            for metadata in self._assets.values():
                if metadata.asset_id != resolved_asset_id:
                    continue
                if metadata.workspace_id != scope.workspace_id or metadata.project_id != scope.project_id:
                    raise ScopeViolation("asset is outside current scope")
                if metadata.state.value != "ready" or not _accept_mime(metadata.mime_type):
                    raise ValueError("H3 media inputs must be ready image/video/audio assets")
                if source_type == "asset" and expected_checksum and str(metadata.checksum) != expected_checksum:
                    raise ValueError("H3 asset checksum mismatch")
                return metadata.model_copy(deep=True)
        raise ScopeViolation("H3 media asset not found")

    async def create_asset(self, scope: ScopeContext, metadata: Mapping[str, Any]) -> str:
        """Persist fake Asset metadata for upload/input contract tests."""

        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("project write scope required")
        asset = AssetMetadata.model_validate(metadata)
        if (asset.workspace_id, asset.project_id) != (scope.workspace_id, scope.project_id):
            raise ScopeViolation("asset metadata is outside current scope")
        key = (scope.workspace_id, scope.project_id, asset.checksum)
        async with self._lock:
            existing = self._assets.get(key)
            if existing is not None:
                updated = self._backfill_asset_dimensions(existing, asset)
                if updated is not existing:
                    self._assets[key] = updated
                return existing.asset_id
            self._assets[key] = asset
            return asset.asset_id

    async def rename_asset(self, scope: ScopeContext, asset_id: str, label: str) -> AssetMetadata | None:
        """Rename a scoped fake asset without changing its CAS identity."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to rename an asset")
        if not scope.can_write():
            raise ScopeViolation("asset rename requires write permission")
        from .core import normalize_asset_label

        normalized = normalize_asset_label(label)
        async with self._lock:
            for key, metadata in self._assets.items():
                if metadata.asset_id != asset_id:
                    continue
                if (key[0], key[1]) != (scope.workspace_id, scope.project_id):
                    return None
                updated = metadata.model_copy(update={"label": normalized, "metadata": {**metadata.metadata, "label": normalized}})
                self._assets[key] = updated
                return updated
            return None

    async def update_asset_label(self, scope: ScopeContext, asset_id: str, label: str) -> AssetMetadata | None:
        return await self.rename_asset(scope, asset_id, label)

    async def get_run(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run)
            return run.model_copy(deep=True)

    async def quarantine(self, scope: ScopeContext, run_id: str, reason: str) -> RunSnapshot:
        """Record a compensating terminal quarantine with an audit event."""

        if scope.role != MembershipRole.WORKER:
            raise ScopeViolation("trusted queue worker scope is required")
        if not isinstance(reason, str) or not reason or len(reason) > 256:
            raise ValueError("quarantine reason is invalid")
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if run.status == RunStatus.QUARANTINED:
                return run.model_copy(deep=True)
            run.quarantine_reason = reason
            run.transition(RunStatus.QUARANTINED)
            run.lease_expires_at = None
            self._record(run, "run.quarantined", reason=reason)
            return run.model_copy(deep=True)

    async def reconcile_quarantine(self, scope: ScopeContext, run_id: str, reason: str) -> RunSnapshot:
        """Reconcile a media contract failure through a trusted worker.

        Read paths may project the shared Run status, but they must never
        create a quarantine event.  Only the worker that validated the media
        receipt may perform this audited compensating transition.
        """

        if scope.role != MembershipRole.WORKER:
            raise ScopeViolation("trusted queue worker scope is required")
        if not isinstance(reason, str) or not reason or len(reason) > 256:
            raise ValueError("quarantine reason is invalid")
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run)
            if run.status == RunStatus.QUARANTINED:
                return run.model_copy(deep=True)
            run.quarantine_reason = reason
            run.transition(RunStatus.QUARANTINED)
            run.lease_expires_at = None
            self._record(run, "run.quarantined", reason=reason, reconciled=True)
            return run.model_copy(deep=True)

    async def list_runs(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[RunSnapshot], str | None]:
        offset = 0
        if cursor:
            if not cursor.startswith("cur_") or not cursor[4:].isdigit():
                raise ValueError("invalid run cursor")
            offset = int(cursor[4:])
        async with self._lock:
            rows = [
                run
                for run in self._runs.values()
                if run.workspace_id == scope.workspace_id
                and run.project_id == scope.project_id
                and (
                    scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}
                    or run.principal_id == scope.principal_id
                )
            ]
            rows.sort(key=lambda run: (run.created_at, run.run_id))
            page = rows[offset:offset + limit]
            next_cursor = f"cur_{offset + limit}" if offset + limit < len(rows) else None
            return [run.model_copy(deep=True) for run in page], next_cursor

    async def list_runs_for_image_tool_batch(self, scope: ScopeContext, batch_id: str) -> list[RunSnapshot]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if not isinstance(batch_id, str) or not batch_id.startswith("itb_"):
            raise ValueError("image tool batch id is invalid")
        async with self._lock:
            rows = [
                run for run in self._runs.values()
                if run.workspace_id == scope.workspace_id
                and run.project_id == scope.project_id
                and (scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or run.principal_id == scope.principal_id)
                and isinstance(run.request_json, Mapping)
                and run.request_json.get("image_tool_batch_id") == batch_id
            ]
            rows.sort(key=lambda run: (int((run.request_json or {}).get("image_tool_batch_index", 0)), run.created_at, run.run_id))
            return [run.model_copy(deep=True) for run in rows]

    @staticmethod
    def _run_matches_creation_artifact(run: RunSnapshot, artifact_id: str) -> bool:
        request = run.request_json if isinstance(run.request_json, Mapping) else {}
        pin = request.get("creation_artifact_pin")
        if isinstance(pin, Mapping) and pin.get("artifact_id") == artifact_id:
            return True
        legacy_pin = request.get("prompt_pin")
        if isinstance(legacy_pin, Mapping) and legacy_pin.get("artifact_id") == artifact_id:
            return True
        return request.get("assistant_artifact_id") == artifact_id

    async def list_runs_for_creation_artifact(self, scope: ScopeContext, artifact_id: str, *, limit: int = 200) -> list[RunSnapshot]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if not isinstance(artifact_id, str) or not artifact_id:
            raise ValueError("creation artifact id is required")
        page_size = max(1, min(int(limit), 500))
        async with self._lock:
            rows = [
                run for run in self._runs.values()
                if run.workspace_id == scope.workspace_id
                and run.project_id == scope.project_id
                and (scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or run.principal_id == scope.principal_id)
                and self._run_matches_creation_artifact(run, artifact_id)
            ]
            rows.sort(key=lambda run: (run.created_at, run.run_id), reverse=True)
            return [run.model_copy(deep=True) for run in rows[:page_size]]

    async def list_runs_for_sequence(self, scope: ScopeContext, scenario_id: str, scene_ids: Iterable[str]) -> list[RunSnapshot]:
        """Return every Run whose stored request names this Sequence/item.

        Mirrors the PostgreSQL repository boundary so Run discovery uses
        the same scenario/item contract on every store implementation.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError("scenario id is required")
        scene_filter = {str(scene_id) for scene_id in scene_ids or () if str(scene_id)}
        if not scene_filter:
            return []
        async with self._lock:
            rows = [
                run
                for run in self._runs.values()
                if run.workspace_id == scope.workspace_id
                and run.project_id == scope.project_id
                and (
                    scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}
                    or run.principal_id == scope.principal_id
                )
                and isinstance(run.request_json, Mapping)
                and run.request_json.get("scenario_id") == scenario_id
                and run.request_json.get("scene_id") in scene_filter
            ]
            rows.sort(key=lambda run: (run.created_at, run.run_id))
            return [run.model_copy(deep=True) for run in rows]

    async def latest_run_for_creation_artifact(self, scope: ScopeContext, artifact_id: str) -> RunSnapshot | None:
        rows = await self.list_runs_for_creation_artifact(scope, artifact_id, limit=1)
        return rows[0] if rows else None

    async def count_runs_for_creation_artifact(self, scope: ScopeContext, artifact_id: str, *, successful_only: bool = False) -> int:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        async with self._lock:
            return sum(
                1 for run in self._runs.values()
                if run.workspace_id == scope.workspace_id
                and run.project_id == scope.project_id
                and (scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or run.principal_id == scope.principal_id)
                and self._run_matches_creation_artifact(run, artifact_id)
                and (not successful_only or (run.status == RunStatus.SUCCEEDED and run.output_version_id is not None))
            )

    async def latest_successful_output_for_creation_artifact(self, scope: ScopeContext, artifact_id: str) -> dict[str, Any] | None:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        async with self._lock:
            rows = [
                run for run in self._runs.values()
                if run.workspace_id == scope.workspace_id
                and run.project_id == scope.project_id
                and (scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or run.principal_id == scope.principal_id)
                and self._run_matches_creation_artifact(run, artifact_id)
                and run.status == RunStatus.SUCCEEDED
                and run.output_version_id
            ]
            rows.sort(key=lambda run: (run.updated_at, run.created_at, run.run_id), reverse=True)
            for run in rows:
                version = self._output_versions.get(str(run.output_version_id))
                if version is None:
                    continue
                asset = next((value for value in self._assets.values() if value.asset_id == version.asset_id), None)
                if asset is None or asset.workspace_id != scope.workspace_id or asset.project_id != scope.project_id or asset.state.value != "ready":
                    continue
                mime_type = str(asset.mime_type or "").lower()
                media = "image" if mime_type.startswith("image/") else "video" if mime_type.startswith("video/") else "audio" if mime_type.startswith("audio/") else None
                if media is None or str(version.checksum) != str(asset.checksum):
                    continue
                return {
                    "run_id": run.run_id,
                    "output_version_id": version.output_version_id,
                    "asset_id": asset.asset_id,
                    "media": media,
                    "status": run.status.value,
                    "asset_route": f"/api/v1/assets/{asset.asset_id}/content",
                    "mime_type": asset.mime_type,
                    "width": asset.width,
                    "height": asset.height,
                    "duration_ms": asset.duration_ms,
                    "checksum": version.checksum,
                    "created_at": run.created_at,
                    "updated_at": run.updated_at,
                }
            return None

    async def cancel(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if run.cancel_requested or run.status in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.QUARANTINED}:
                # 受付済み取消と終端Runは状態・eventを変えずに返す。
                return run.model_copy(deep=True)
            run.cancel_requested = True
            if run.status in {RunStatus.DRAFT, RunStatus.QUEUED, RunStatus.CLAIMED}:
                run.transition(RunStatus.CANCELLED)
            else:
                run.updated_at = utc_now()
            self._record(
                run,
                "run.cancelled" if run.status == RunStatus.CANCELLED else "run.cancel_requested",
                cancel_requested=True,
            )
            return run.model_copy(deep=True)

    async def retry(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if run.status not in {RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.QUARANTINED}:
                raise InvalidTransition(f"cannot retry {run.status}")
            request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
            if request_json.get("generation_method") == "h3_turbo":
                # A terminal Turbo run may already have reached Comfy even if
                # its prompt ID was never persisted. A new Run is required;
                # clearing the ID here would otherwise permit a second POST.
                raise InvalidTransition("H3 Turbo retry requires a new explicit run")
            try:
                reject_retired_inpaint_request(request_json)
            except AnimaReferenceError as exc:
                raise InvalidTransition(exc.message) from exc
            if _browser_retry_requires_reconciliation(run, request_json):
                raise InvalidTransition(
                    "browser generation outcome requires reconciliation or a new explicit submit"
                )
            if (
                request_json.get("executor_kind") == "remote_video"
                and (
                    run.provider_generation_id is not None
                    or run.provider_generation_state in {"submitting", "submit_uncertain"}
                )
            ):
                raise InvalidTransition(
                    "remote_video retry with an existing provider task requires a new run"
                )
            if (
                request_json.get("executor_kind") == "remote_image"
                and request_json.get("provider_id") == "novelai"
                and (
                    request_json.get("size_preset_id") == "custom"
                    or request_json.get("accept_metered_generation") is True
                    or request_json.get("metered") is True
                )
            ):
                # The generic retry route has no fresh billing-confirmation
                # body.  Require a new semantic submit for Anlas-risking
                # NovelAI work rather than silently reusing old consent.
                raise InvalidTransition("metered NovelAI image retry requires an explicit new submit")
            if (
                request_json.get("executor_kind") == "remote_image"
                and (
                    str(request_json.get("provider_id") or ""),
                    str(request_json.get("model_id") or ""),
                ) in _NATIVE_CLOUD_IMAGE_PAIRS
            ):
                # Native cloud generation is always metered.  This generic
                # retry endpoint has no fresh acknowledgement field, so a
                # new explicit image submit is required even if the original
                # Run recorded consent.
                raise InvalidTransition(
                    "metered native cloud image retry requires an explicit new submit"
                )
            preserve_author_prompt = False
            workflow_id = request_json.get("workflow_version_id")
            if (run.status == RunStatus.FAILED and run.purpose in {"h3_base", "h3_reference"}
                and run.prompt_id and isinstance(workflow_id, str) and self.workflow_registry is not None):
                version = await self.workflow_registry.get(workflow_id, scope=scope)
                from .h3_dasiwa_cmmh333 import author_retry_definition
                preserve_author_prompt = author_retry_definition(version.get("definition"), version.get("compiled_graph"))
            preserve_timed_out_prompt = (
                run.status == RunStatus.FAILED and run.quarantine_reason in COMFY_POLL_LIMIT_REASONS
            )
            run.cancel_requested = False
            run.quarantine_reason = None
            from .ph3_image_profiles import preserves_ph3_prompt_on_retry
            if not (preserve_timed_out_prompt or preserve_author_prompt or preserves_ph3_prompt_on_retry(request_json)):
                run.prompt_id = None
            run.progress = 0.0
            run.transition(RunStatus.QUEUED)
            self._record(run, "run.retried")
            return run.model_copy(deep=True)

    async def is_comfy_output_recovery(self, scope: ScopeContext, run_id: str, prompt_id: str) -> bool:
        """不変 request を変更せず、保存済み回収操作の監査記録を照会する。"""
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if not prompt_id or run.prompt_id != prompt_id:
                return False
            return any(event["run_id"] == run_id and event["event_type"] == "run.comfy_output_resumed"
                       and event["payload"].get("prompt_id") == prompt_id for event in self._events)

    async def get_comfy_output_recovery_sha256(self, scope: ScopeContext, run_id: str, prompt_id: str) -> str | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if not prompt_id or run.prompt_id != prompt_id:
                raise InvalidTransition("Comfy prompt identity mismatch")
            events = [event for event in self._events if event["run_id"] == run_id and event["event_type"] == "run.comfy_output_resumed"]
            if not events:
                return None
            values = {event["payload"].get("expected_sha256") for event in events}
            if (len(values) != 1 or not all(event["payload"].get("prompt_id") == prompt_id for event in events)):
                raise InvalidTransition("inconsistent Comfy output recovery identity")
            value = next(iter(values))
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise InvalidTransition("invalid Comfy output recovery checksum")
            return value

    async def resume_comfy_output(self, scope: ScopeContext, run_id: str, prompt_id: str, idempotency_key: str, expected_sha256: str) -> RunSnapshot:
        """既存の H3 Comfy prompt の履歴照会と出力回収だけを再開する。"""
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if not prompt_id or not idempotency_key or run.prompt_id != prompt_id:
                raise InvalidTransition("Comfy prompt identity mismatch")
            if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
                raise InvalidTransition("invalid Comfy output recovery checksum")
            events = [event for event in self._events if event["run_id"] == run_id and event["event_type"] == "run.comfy_output_resumed"]
            if any(event["payload"].get("prompt_id") != prompt_id or event["payload"].get("expected_sha256") != expected_sha256 for event in events):
                raise InvalidTransition("recovery identity mismatch")
            if any(event["payload"].get("idempotency_key") == idempotency_key for event in events):
                return run.model_copy(deep=True)
            failures = [event for event in self._events if event["run_id"] == run_id and event["event_type"] == "run.failed"]
            recoverable_status = (run.status == RunStatus.QUARANTINED or
                (run.status == RunStatus.FAILED and failures and failures[-1]["payload"].get("reason") == "ComfyAdapterError"))
            if (not recoverable_status or run.purpose != "h3_production"
                    or run.executor_kind != "comfy" or run.output_version_id is not None
                    or run.cancel_requested):
                raise InvalidTransition("run is not eligible for Comfy output recovery")
            if any(version.run_id == run_id for version in self._output_versions.values()):
                raise InvalidTransition("run already has an output version")
            previous_reason = failures[-1]["payload"].get("reason") if run.status == RunStatus.FAILED else run.quarantine_reason
            run.fencing_token += 1
            run.lease_owner = None
            run.lease_expires_at = None
            run.status = RunStatus.QUEUED
            run.output_pending = False
            run.quarantine_reason = None
            run.updated_at = utc_now()
            self._record(run, "run.comfy_output_resumed", prompt_id=prompt_id,
                         idempotency_key=idempotency_key, expected_sha256=expected_sha256, reason=previous_reason)
            return run.model_copy(deep=True)

    async def resume_provider_result(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        """保存済み task の出力回収だけを再開し、通常 queue へは戻さない。"""
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            assert_previs_result_resumable(run)
            previous_reason = run.quarantine_reason
            # 旧 worker を即時失効させ、既存 reconcile lease のみで回収する。
            run.fencing_token += 1
            run.lease_owner = None
            run.lease_expires_at = None
            run.status = RunStatus.OUTPUT_PENDING
            run.output_pending = True
            run.quarantine_reason = None
            run.provider_next_reconcile_at = utc_now()
            run.updated_at = utc_now()
            self._record(run, "run.provider_result_resumed", reason=previous_reason,
                         provider_generation_id=run.provider_generation_id)
            return run.model_copy(deep=True)

    async def claim_next(self, scope: ScopeContext, worker_id: str) -> Lease | None:
        if scope.role not in {MembershipRole.WORKER, MembershipRole.OWNER, MembershipRole.ADMIN}:
            raise ScopeViolation("worker scope is required to claim a run")
        async with self._lock:
            candidates = sorted(
                (run for run in self._runs.values() if run.status == RunStatus.QUEUED),
                key=lambda item: item.created_at,
            )
            for run in candidates:
                try:
                    self._check_scope(scope, run, write=True)
                except ScopeViolation:
                    continue
                run.transition(RunStatus.CLAIMED)
                run.attempt += 1
                run.fencing_token += 1
                run.lease_owner = worker_id
                run.lease_expires_at = lease_deadline(self.lease_seconds)
                self._record(run, "run.claimed", worker_id=worker_id, fencing_token=run.fencing_token)
                return Lease(run.run_id, worker_id, run.fencing_token, run.lease_expires_at)
            return None

    async def heartbeat(self, scope: ScopeContext, lease: Lease) -> Lease:
        async with self._lock:
            run = self._fenced_run(scope, lease)
            # PostgreSQLと同じく、取得・CPU後処理・CAS確定中も既存のleaseを更新する。
            # fence/期限の検証は維持し、成功・失敗・取消後には更新しない。
            if run.status not in {RunStatus.CLAIMED, RunStatus.RUNNING, RunStatus.OUTPUT_PENDING}:
                raise InvalidTransition("cannot heartbeat a terminal run")
            if lease_expired(run):
                raise FencingError("lease has expired")
            run.lease_expires_at = lease_deadline(self.lease_seconds)
            self._record(run, "run.heartbeat", worker_id=lease.worker_id)
            return Lease(run.run_id, lease.worker_id, lease.fencing_token, run.lease_expires_at)

    async def start(self, scope: ScopeContext, lease: Lease) -> RunSnapshot:
        async with self._lock:
            run = self._fenced_run(scope, lease)
            if lease_expired(run):
                raise FencingError("lease has expired")
            run.transition(RunStatus.RUNNING)
            self._record(run, "run.running", worker_id=lease.worker_id)
            return run.model_copy(deep=True)

    async def set_prompt_id(self, scope: ScopeContext, lease: Lease, prompt_id: str) -> RunSnapshot:
        if not prompt_id or any(char in prompt_id for char in "\r\n"):
            raise ValueError("invalid Comfy prompt_id")
        async with self._lock:
            run = self._fenced_run(scope, lease)
            run.prompt_id = prompt_id
            self._record(run, "run.prompt_submitted", prompt_id=prompt_id)
            return run.model_copy(deep=True)

    async def record_h3_turbo_execution_receipt(self, scope: ScopeContext, lease: Lease, receipt: dict[str, Any]) -> None:
        async with self._lock:
            run = self._fenced_run(scope, lease)
            if run.status != RunStatus.RUNNING or run.prompt_id or run.cancel_requested:
                raise InvalidTransition("H3 Turbo receipt requires active pre-submit lease")
            payload = _validate_turbo_execution_receipt(run, receipt)
            events = [e for e in self._events if e["run_id"] == run.run_id and e["event_type"] == "run.h3_turbo_execution_receipt"]
            if events:
                if len(events) != 1 or events[0]["payload"] != payload:
                    raise InvalidTransition("H3 Turbo execution receipt is immutable")
                return
            self._record(run, "run.h3_turbo_execution_receipt", **payload)

    async def get_h3_turbo_execution_receipt(self, scope: ScopeContext, run_id: str) -> dict[str, Any] | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run)
            events = [e for e in self._events if e["run_id"] == run_id and e["event_type"] == "run.h3_turbo_execution_receipt"]
            if len(events) > 1:
                raise InvalidTransition("multiple H3 Turbo execution receipts")
            versions = (value for value in self._output_versions.values() if value.run_id == run.run_id)
            return _validate_turbo_execution_receipt(run, events[0]["payload"], output_versions=versions) if events else None

    @staticmethod
    def _assert_remote_video(run: RunSnapshot) -> None:
        if not uses_provider_lifecycle(run):
            raise InvalidTransition("provider lifecycle requires a supported async provider run")

    @staticmethod
    def _validate_provider_state(value: str) -> str:
        if not isinstance(value, str) or value not in PROVIDER_GENERATION_STATES:
            raise ValueError("provider generation state is invalid")
        return value

    @staticmethod
    def _validate_provider_task_id(value: str) -> str:
        if (
            not isinstance(value, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", value) is None
            or ".." in value
        ):
            raise ValueError("provider generation id is invalid")
        return value

    @staticmethod
    def _provider_state_can_advance(current: str | None, target: str) -> bool:
        """Return whether a provider observation is a legal monotonic step.

        Provider wire states are normalized before they reach the queue
        (``running`` becomes ``processing``).  The persisted lifecycle keeps
        ``submitted`` distinct from ``queued`` because the first query after
        POST commonly reports ``queued``.  A plain numeric ordering would
        accidentally permit skips such as ``submitting -> queued`` and
        terminal-to-terminal rewrites, so keep the transition matrix explicit
        and in lock-step with :class:`PostgresRunRepository`.
        """
        if target not in PROVIDER_GENERATION_STATES:
            return False
        if current is not None and current not in PROVIDER_GENERATION_STATES:
            return False
        if current is None:
            # A legacy row can be bound directly at any non-uncertain state;
            # submit uncertainty is entered only by mark_provider_submitting.
            return target in {
                "submitting",
                "submitted",
                "queued",
                "processing",
                "succeeded",
                "failed",
                "cancelled",
            }
        if current == target:
            return True
        if current == "submit_uncertain":
            return False
        if current in _REMOTE_VIDEO_TERMINAL_STATES:
            return False
        allowed = {
            "submitting": {"submitted"},
            "submitted": {
                "queued",
                "processing",
                "succeeded",
                "failed",
                "cancelled",
            },
            "queued": {"processing", "succeeded", "failed", "cancelled"},
            "processing": {"succeeded", "failed", "cancelled"},
        }
        return target in allowed.get(current, set())

    async def mark_provider_submitting(
        self,
        scope: ScopeContext,
        lease: Lease,
        *,
        next_reconcile_at: datetime | None = None,
        state: str | None = None,
    ) -> RunSnapshot:
        """Commit the pre-submit state before calling a remote provider."""

        async with self._lock:
            run = self._fenced_run(scope, lease)
            self._assert_remote_video(run)
            target_state = self._validate_provider_state(
                state if state is not None else "submitting"
            )
            if (
                target_state == "submit_uncertain"
                and run.status == RunStatus.QUARANTINED
                and run.provider_generation_id is None
            ):
                run.provider_generation_state = "submit_uncertain"
                run.provider_next_reconcile_at = None
                run.quarantine_reason = run.quarantine_reason or "remote_generation_uncertain"
                return run.model_copy(deep=True)
            if run.status != RunStatus.RUNNING:
                raise InvalidTransition(f"cannot submit provider from {run.status}")
            if target_state not in {"submitting", "submit_uncertain"}:
                raise ValueError("mark_provider_submitting accepts submitting or submit_uncertain")
            if run.provider_generation_id is not None:
                if target_state == "submit_uncertain":
                    raise InvalidTransition("a bound provider task cannot become submit_uncertain")
                return run.model_copy(deep=True)
            if run.provider_generation_state not in {None, "submitting"}:
                raise InvalidTransition(
                    f"cannot mark provider submitting from {run.provider_generation_state}"
                )
            changed = run.provider_generation_state != target_state
            run.provider_generation_state = target_state
            if target_state == "submit_uncertain":
                run.provider_next_reconcile_at = None
            elif next_reconcile_at is not None:
                run.provider_next_reconcile_at = next_reconcile_at
            elif changed or run.provider_next_reconcile_at is None:
                run.provider_next_reconcile_at = utc_now()
            if target_state == "submit_uncertain":
                run.quarantine_reason = "remote_generation_uncertain"
                run.transition(RunStatus.QUARANTINED)
                self._record(run, "run.provider_submit_uncertain", state=target_state)
            elif changed:
                self._record(run, "run.provider_submitting", state=target_state)
            return run.model_copy(deep=True)

    async def mark_provider_submit_uncertain(
        self,
        scope: ScopeContext,
        lease: Lease,
    ) -> RunSnapshot:
        """Quarantine a remote-video POST whose task id was never observed."""

        return await self.mark_provider_submitting(scope, lease, state="submit_uncertain")

    async def bind_provider_generation(
        self,
        scope: ScopeContext,
        lease: Lease,
        provider_generation_id: str,
        *,
        provider_generation_state: str = "submitted",
        next_reconcile_at: datetime | None = None,
        state: str | None = None,
        provider_execution_receipt: Mapping[str, Any] | None = None,
    ) -> RunSnapshot:
        """Bind one provider task id exactly once under the lease fence."""

        task_id = self._validate_provider_task_id(provider_generation_id)
        target_state = self._validate_provider_state(
            state if state is not None else provider_generation_state
        )
        if target_state in {"submitting", "submit_uncertain"}:
            raise ValueError("a bound provider task must have a submitted/terminal state")
        async with self._lock:
            run = self._fenced_run(scope, lease)
            self._assert_remote_video(run)
            if run.provider_generation_id is not None and run.provider_generation_id != task_id:
                raise IdempotencyConflict("provider task is already bound to this Run")
            if run.provider_generation_state == "submit_uncertain":
                raise InvalidTransition("cannot bind a task after submit uncertainty")
            if not self._provider_state_can_advance(run.provider_generation_state, target_state):
                raise InvalidTransition(
                    f"provider state {run.provider_generation_state} -> {target_state} is not allowed"
                )
            changed = run.provider_generation_id != task_id or run.provider_generation_state != target_state
            receipt = validated_provider_receipt(run, task_id, provider_execution_receipt)
            existing_receipt = getattr(run, "provider_execution_receipt", None)
            if existing_receipt is not None and existing_receipt != receipt:
                raise IdempotencyConflict("provider receipt is already bound to this Run")
            run.provider_execution_receipt = receipt
            run.provider_generation_id = task_id
            run.provider_generation_state = target_state
            if target_state in _REMOTE_VIDEO_TERMINAL_STATES:
                run.provider_next_reconcile_at = None
            elif next_reconcile_at is not None:
                run.provider_next_reconcile_at = next_reconcile_at
            elif changed or run.provider_next_reconcile_at is None:
                run.provider_next_reconcile_at = utc_now()
            if changed:
                self._record(
                    run,
                    "run.provider_bound",
                    provider_generation_id=task_id,
                    provider_generation_state=target_state,
                )
            return run.model_copy(deep=True)

    async def record_provider_observation(
        self,
        scope: ScopeContext,
        lease: Lease,
        provider_generation_state: str,
        *,
        provider_generation_id: str | None = None,
        next_reconcile_at: datetime | None = None,
        state: str | None = None,
    ) -> RunSnapshot:
        """Persist one provider observation with idempotent state advancement."""

        target_state = self._validate_provider_state(
            state if state is not None else provider_generation_state
        )
        async with self._lock:
            run = self._fenced_run(scope, lease)
            self._assert_remote_video(run)
            task_id = run.provider_generation_id
            if task_id is None:
                raise InvalidTransition("cannot observe provider state before task binding")
            if provider_generation_id is not None and provider_generation_id != task_id:
                raise IdempotencyConflict("provider observation task does not match bound task")
            if not self._provider_state_can_advance(run.provider_generation_state, target_state):
                raise InvalidTransition(
                    f"provider state {run.provider_generation_state} -> {target_state} is not allowed"
                )
            changed = run.provider_generation_state != target_state
            run.provider_generation_state = target_state
            if target_state in _REMOTE_VIDEO_TERMINAL_STATES:
                run.provider_next_reconcile_at = None
            elif next_reconcile_at is not None:
                run.provider_next_reconcile_at = next_reconcile_at
            elif changed or run.provider_next_reconcile_at is None:
                run.provider_next_reconcile_at = utc_now()
            if changed:
                self._record(
                    run,
                    "run.provider_observed",
                    provider_generation_id=task_id,
                    provider_generation_state=target_state,
                )
            return run.model_copy(deep=True)

    async def defer_provider_reconcile(
        self,
        scope: ScopeContext,
        lease: Lease,
        next_reconcile_at: datetime,
        *,
        provider_generation_id: str | None = None,
    ) -> RunSnapshot:
        """Schedule a bounded query retry without changing task identity."""

        if not isinstance(next_reconcile_at, datetime):
            raise ValueError("next_reconcile_at must be a datetime")
        async with self._lock:
            run = self._fenced_run(scope, lease)
            self._assert_remote_video(run)
            if run.provider_generation_id is None:
                raise InvalidTransition("cannot defer reconcile before task binding")
            if provider_generation_id is not None and provider_generation_id != run.provider_generation_id:
                raise IdempotencyConflict("reconcile task does not match bound task")
            effective_deadline = (
                None
                if run.provider_generation_state in _REMOTE_VIDEO_TERMINAL_STATES and not is_bfl_image_run(run)
                else next_reconcile_at
            )
            deadline_changed = run.provider_next_reconcile_at != effective_deadline
            run.provider_next_reconcile_at = effective_deadline
            if deadline_changed:
                self._record(
                    run,
                    "run.provider_reconcile_deferred",
                    provider_generation_id=run.provider_generation_id,
                )
            return run.model_copy(deep=True)

    async def claim_provider_reconcile_next(
        self,
        scope: ScopeContext,
        worker_id: str,
        *,
        now: datetime | None = None,
    ) -> Lease | None:
        """Claim one due provider task while preserving query-only semantics."""

        if scope.role not in {MembershipRole.WORKER, MembershipRole.OWNER, MembershipRole.ADMIN}:
            raise ScopeViolation("worker scope required")
        now = now or utc_now()
        async with self._lock:
            candidates = sorted(
                (
                    run
                    for run in self._runs.values()
                    if run.status in {RunStatus.RUNNING, RunStatus.OUTPUT_PENDING}
                    and uses_provider_lifecycle(run)
                    and run.provider_generation_id is not None
                    and (
                        run.provider_generation_state in _REMOTE_VIDEO_RECONCILE_STATES
                        or run.provider_generation_state is None
                    )
                    and (
                        run.provider_next_reconcile_at is None
                        or run.provider_next_reconcile_at <= now
                    )
                ),
                key=lambda item: (item.provider_next_reconcile_at or now, item.created_at),
            )
            for run in candidates:
                try:
                    self._check_scope(scope, run, write=True)
                except ScopeViolation:
                    continue
                if run.lease_owner is not None and run.lease_expires_at is not None and run.lease_expires_at > now:
                    if run.lease_owner == worker_id:
                        return Lease(run.run_id, worker_id, run.fencing_token, run.lease_expires_at)
                    continue
                run.fencing_token += 1
                run.lease_owner = worker_id
                run.lease_expires_at = now + timedelta(seconds=self.lease_seconds)
                if run.provider_generation_state is None:
                    # Rows written by a pre-0033 worker may already contain a
                    # provider task id but no state.  Binding evidence still
                    # makes this query-only; normalize the missing state at
                    # claim time instead of allowing a second POST.
                    run.provider_generation_state = "submitted"
                self._record(
                    run,
                    "run.provider_reconcile_claimed",
                    worker_id=worker_id,
                    fencing_token=run.fencing_token,
                )
                return Lease(run.run_id, worker_id, run.fencing_token, run.lease_expires_at)
            return None

    async def set_progress(self, scope: ScopeContext, lease: Lease, progress: float) -> RunSnapshot:
        if isinstance(progress, bool) or not isinstance(progress, (int, float)):
            raise TypeError("run progress must be numeric")
        value = float(progress)
        if not 0.0 <= value <= 1.0:
            raise ValueError("run progress must be between zero and one")
        async with self._lock:
            run = self._fenced_run(scope, lease)
            if run.status not in {RunStatus.CLAIMED, RunStatus.RUNNING, RunStatus.OUTPUT_PENDING}:
                raise InvalidTransition(f"cannot update progress from {run.status}")
            if value <= run.progress:
                return run.model_copy(deep=True)
            run.progress = value
            run.updated_at = utc_now()
            self._record(run, "run.progress", progress=value)
            return run.model_copy(deep=True)

    async def mark_output_pending(self, scope: ScopeContext, lease: Lease) -> RunSnapshot:
        async with self._lock:
            run = self._fenced_run(scope, lease)
            run.transition(RunStatus.OUTPUT_PENDING)
            run.progress = max(run.progress, 0.95)
            self._record(run, "run.output_pending")
            return run.model_copy(deep=True)

    async def ingest_output(
        self,
        scope: ScopeContext,
        lease: Lease,
        manifest: ExecutionManifest,
        asset_metadata: dict[str, Any],
    ) -> RunSnapshot:
        """Atomically fake CAS metadata -> manifest -> output version -> run.

        The lock makes duplicate/retry calls deterministic.  A caller may
        inject a failure before this method returns; no partial fake rows are
        exposed because all mutations happen under the same critical section.
        """

        if manifest.run_id != lease.run_id or manifest.scope.workspace_id != scope.workspace_id or manifest.scope.project_id != scope.project_id:
            raise ScopeViolation("execution manifest is outside current scope")
        raw_primary_metadata = dict(asset_metadata)
        raw_related_assets = raw_primary_metadata.pop("related_assets", ())
        raw_output_provenance = raw_primary_metadata.pop("output_provenance", {})
        if not isinstance(raw_related_assets, (list, tuple)) or len(raw_related_assets) > 8:
            raise ValueError("related asset metadata is invalid")
        if not isinstance(raw_output_provenance, Mapping):
            raise ValueError("output provenance is invalid")
        related_metadata: list[tuple[str, AssetMetadata]] = []
        for raw_related in raw_related_assets:
            if not isinstance(raw_related, Mapping):
                raise ValueError("related asset metadata is invalid")
            payload = dict(raw_related)
            role = payload.pop("role", None)
            payload.pop("ordinal", None)
            if not isinstance(role, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", role):
                raise ValueError("related asset role is invalid")
            related = AssetMetadata.model_validate(payload)
            if related.workspace_id != scope.workspace_id or related.project_id != scope.project_id:
                raise ScopeViolation("related asset metadata is outside current scope")
            related_metadata.append((role, related))
        metadata = AssetMetadata.model_validate(raw_primary_metadata)
        if metadata.workspace_id != scope.workspace_id or metadata.project_id != scope.project_id:
            raise ScopeViolation("asset metadata is outside current scope")
        canonical_manifest = manifest.model_dump(mode="json")
        async with self._lock:
            run = self._fenced_run(scope, lease)
            validate_previs_video_manifest(run, manifest)
            existing_manifest = self._manifests.get(run.run_id)
            if run.purpose == "h3_refmod":
                raise InvalidTransition("RefMod Runはmedia成果物として取り込めません。")
            if existing_manifest is not None and existing_manifest.model_dump(mode="json") != canonical_manifest:
                raise IdempotencyConflict("execution manifest is immutable and does not match the canonical request")
            if run.status == RunStatus.SUCCEEDED and run.output_version_id:
                return run.model_copy(deep=True)
            if run.status != RunStatus.OUTPUT_PENDING:
                raise InvalidTransition(f"cannot ingest output from {run.status}")

            previous_progress = run.progress
            previous_output_asset_ids = run.output_asset_ids
            previous_event_sequence = self._event_sequence
            previous_manifest_id = run.manifest_id
            previous_output_version_id = run.output_version_id
            previous_status = run.status
            previous_output_pending = run.output_pending
            previous_lease_expires_at = run.lease_expires_at
            previous_updated_at = run.updated_at
            previous_request_json = dict(run.request_json)
            events_before = len(self._events)
            outbox_before = len(self._outbox)
            new_asset_key: tuple[str, str, str] | None = None
            new_related_keys: list[tuple[str, str, str]] = []
            previous_asset: AssetMetadata | None = None
            new_manifest_key: str | None = None
            new_output_keys: list[str] = []

            try:
                # cancel と成果物公開を同じ lock・rollback 境界で直列化する。
                if run.cancel_requested and (
                    run.executor_kind == "local_image_tool"
                    or run.purpose == "video_previs"
                    or (
                        run.purpose in {"image_generation", "body_repair"}
                        and run.output_kind == "image"
                    )
                ):
                    run.transition(RunStatus.CANCELLED)
                    run.lease_expires_at = None
                    self._record(run, "run.cancelled", worker_id=lease.worker_id)
                    return run.model_copy(deep=True)

                canonical_related: list[dict[str, str]] = []
                for role, related in related_metadata:
                    related_key = (
                        scope.workspace_id,
                        scope.project_id or "",
                        related.checksum,
                    )
                    existing_related = self._assets.get(related_key)
                    if existing_related is None:
                        self._assets[related_key] = related
                        new_related_keys.append(related_key)
                        existing_related = related
                    canonical_related.append(
                        {
                            "role": role,
                            "asset_id": existing_related.asset_id,
                            "checksum": existing_related.checksum,
                            "mime_type": existing_related.mime_type,
                        }
                    )
                # Asset is content-addressed within the workspace/project scope.
                asset_key = (scope.workspace_id, scope.project_id or "", metadata.checksum)
                existing_asset = self._assets.get(asset_key)
                if existing_asset is None:
                    self._assets[asset_key] = metadata
                    new_asset_key = asset_key
                    existing_asset = metadata
                else:
                    previous_asset = existing_asset
                    updated_asset = self._backfill_asset_dimensions(existing_asset, metadata)
                    if updated_asset is not existing_asset:
                        self._assets[asset_key] = updated_asset
                        existing_asset = updated_asset

                # Manifest is immutable and unique per run.  A retry with the
                # same run/checksum reuses the existing row rather than creating a
                # second lineage branch.
                if existing_manifest is None:
                    self._manifests[run.run_id] = manifest
                    new_manifest_key = run.run_id
                    existing_manifest = manifest
                elif existing_manifest.model_dump(mode="json") != canonical_manifest:
                    raise IdempotencyConflict("execution manifest is immutable and does not match the canonical request")
                run.manifest_id = existing_manifest.manifest_id

                existing_output = next(
                    (
                        value
                        for value in self._output_versions.values()
                        if value.run_id == run.run_id
                        and value.manifest_id == existing_manifest.manifest_id
                        and value.checksum == existing_asset.checksum
                    ),
                    None,
                )
                if existing_output is None:
                    version_provenance = {
                        **_asset_provenance_for_output_version(existing_asset.provenance),
                        **dict(raw_output_provenance),
                    }
                    if canonical_related:
                        version_provenance["related_assets"] = canonical_related
                    existing_output = OutputVersion(
                        output_id=opaque_id("out"),
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id or "",
                        asset_id=existing_asset.asset_id,
                        run_id=run.run_id,
                        manifest_id=existing_manifest.manifest_id,
                        version=1,
                        checksum=existing_asset.checksum,
                        provenance_json=version_provenance,
                    )
                    self._output_versions[existing_output.output_version_id] = existing_output
                    new_output_keys.append(existing_output.output_version_id)

                output_assets = [existing_asset.asset_id]
                output_versions = [existing_output.output_version_id]
                for related in canonical_related:
                    if related["role"] != "video_preview" or related["checksum"] == existing_asset.checksum:
                        continue
                    preview_output = next((value for value in self._output_versions.values() if value.run_id == run.run_id and value.manifest_id == existing_manifest.manifest_id and value.checksum == related["checksum"]), None)
                    if preview_output is None:
                        preview_output = OutputVersion(output_id=opaque_id("out"), workspace_id=scope.workspace_id, project_id=scope.project_id or "", asset_id=related["asset_id"], run_id=run.run_id, manifest_id=existing_manifest.manifest_id, version=1, checksum=related["checksum"], provenance_json={"role": "video_preview"})
                        self._output_versions[preview_output.output_version_id] = preview_output
                        new_output_keys.append(preview_output.output_version_id)
                    output_assets.append(related["asset_id"])
                    output_versions.append(preview_output.output_version_id)

                run.output_version_id = existing_output.output_version_id
                run.output_asset_ids = tuple(output_assets)
                run.request_json = {
                    **run.request_json,
                    "output_asset_ids": output_assets,
                    "output_version_ids": output_versions,
                    **(
                        {"related_asset_ids": [item["asset_id"] for item in canonical_related]}
                        if canonical_related
                        else {}
                    ),
                }
                run.transition(RunStatus.SUCCEEDED)
                run.progress = 1.0
                run.lease_expires_at = None
                self._record(run, "run.succeeded", output_version_id=existing_output.output_version_id)
                return run.model_copy(deep=True)
            except Exception:
                # Match PostgreSQL rollback semantics for fake partial-failure
                # tests and retries.
                for new_output_key in new_output_keys:
                    self._output_versions.pop(new_output_key, None)
                if new_manifest_key is not None:
                    self._manifests.pop(new_manifest_key, None)
                if new_asset_key is not None:
                    self._assets.pop(new_asset_key, None)
                elif previous_asset is not None:
                    self._assets[asset_key] = previous_asset
                for related_key in new_related_keys:
                    self._assets.pop(related_key, None)
                run.progress = previous_progress
                run.output_asset_ids = previous_output_asset_ids
                self._event_sequence = previous_event_sequence
                run.manifest_id = previous_manifest_id
                run.output_version_id = previous_output_version_id
                run.status = previous_status
                run.output_pending = previous_output_pending
                run.lease_expires_at = previous_lease_expires_at
                run.updated_at = previous_updated_at
                run.request_json = previous_request_json
                del self._events[events_before:]
                del self._outbox[outbox_before:]
                raise

    async def complete(self, scope: ScopeContext, lease: Lease, output_version_id: str) -> RunSnapshot:
        async with self._lock:
            run = self._fenced_run(scope, lease)
            if run.purpose == "h3_refmod":
                raise InvalidTransition("RefModにはruntime artifact専用完了処理が必要です。")
            run.output_version_id = output_version_id
            run.transition(RunStatus.SUCCEEDED)
            run.progress = 1.0
            run.lease_expires_at = None
            self._record(run, "run.succeeded", output_version_id=output_version_id)
            return run.model_copy(deep=True)

    async def complete_runtime_artifact(
        self, scope: ScopeContext, lease: Lease, *,
        manifest: ExecutionManifest, artifact_receipt: Mapping[str, Any],
    ) -> RunSnapshot:
        """明示fakeでRefMod文書・manifest・Runを同じ確定境界に保存する。"""
        store = getattr(self, "_h3_production_store", None)
        if store is None or not getattr(store, "is_fake", False):
            raise InvalidTransition("RefMod完了には明示fake制作storeが必要です。")
        current = await self.get_run(scope, lease.run_id)
        if current.purpose != "h3_refmod":
            raise InvalidTransition("runtime artifact完了はRefMod Run専用です。")
        author = scope.model_copy(update={"principal_id": current.principal_id, "project_id": current.project_id})
        doc_id = current.request_json["h3_refmod"]["refmod_id"]
        # Serviceと同じdocument→Run順序でlockし、逆順deadlockを避ける。
        async with store.locked(author, doc_id) as tx, self._lock:
            run = self._fenced_run(scope, lease)
            completed_document = runtime_artifact_document(run, manifest, tx.document, tx.operations, artifact_receipt)
            existing = self._manifests.get(run.run_id)
            if existing is not None and existing.model_dump(mode="json") != manifest.model_dump(mode="json"):
                raise IdempotencyConflict("RefMod manifestは確定後に変更できません。")
            if run.status == RunStatus.SUCCEEDED:
                if existing is None or tx.document != completed_document:
                    raise IdempotencyConflict("RefMod成功Runの確定receiptが不足しています。")
                return run.model_copy(deep=True)
            if run.status != RunStatus.OUTPUT_PENDING:
                raise InvalidTransition("RefMod成果物はoutput_pendingから確定してください。")
            original_run = run.model_copy(deep=True)
            original_document = deepcopy(tx.document)
            event_count, outbox_count = len(self._events), len(self._outbox)
            sequence = self._event_sequence
            try:
                self._manifests[run.run_id] = manifest
                tx.document = completed_document
                run.manifest_id = manifest.manifest_id
                run.transition(RunStatus.SUCCEEDED)
                run.progress = 1.0
                run.lease_expires_at = None
                self._record(run, "run.succeeded", runtime_artifact_id=doc_id)
                return run.model_copy(deep=True)
            except Exception:
                self._runs[run.run_id] = original_run
                tx.document = original_document
                if existing is None:
                    self._manifests.pop(run.run_id, None)
                else:
                    self._manifests[run.run_id] = existing
                del self._events[event_count:]
                del self._outbox[outbox_count:]
                self._event_sequence = sequence
                raise

    async def cancel_with_lease(self, scope: ScopeContext, lease: Lease) -> RunSnapshot:
        """Apply a cancellation acknowledged by the worker to active work."""

        async with self._lock:
            run = self._runs.get(lease.run_id)
            if run is None:
                raise ScopeViolation("run not found")
            self._check_scope(scope, run, write=True)
            if run.status in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.QUARANTINED}:
                # Keep terminal cancellation an idempotent no-op even when a
                # worker's lease has expired.  PostgreSQL follows the same
                # rule so a late provider acknowledgement cannot alter the
                # terminal event stream.
                return run.model_copy(deep=True)
            run = self._fenced_run(scope, lease)
            if run.status in {RunStatus.CLAIMED, RunStatus.RUNNING, RunStatus.OUTPUT_PENDING}:
                run.transition(RunStatus.CANCELLED)
            run.cancel_requested = True
            run.lease_expires_at = None
            self._record(run, "run.cancelled", worker_id=lease.worker_id)
            return run.model_copy(deep=True)

    async def fail(self, scope: ScopeContext, lease: Lease, reason: str, *, quarantine: bool = False) -> RunSnapshot:
        async with self._lock:
            run = self._fenced_run(scope, lease)
            run.quarantine_reason = (
                reason if quarantine or run.purpose == "video_previs" or reason in COMFY_POLL_LIMIT_REASONS
                else None
            )
            run.transition(RunStatus.QUARANTINED if quarantine else RunStatus.FAILED)
            run.lease_expires_at = None
            self._record(run, "run.quarantined" if quarantine else "run.failed", reason=reason)
            return run.model_copy(deep=True)

    async def recover_expired(self, now: datetime | None = None) -> list[str]:
        """Requeue leased work after worker death; stale fencing remains invalid."""

        now = now or datetime.now(timezone.utc)
        recovered: list[str] = []
        async with self._lock:
            for run in self._runs.values():
                if run.status not in {RunStatus.CLAIMED, RunStatus.RUNNING, RunStatus.OUTPUT_PENDING} or not lease_expired(run, now):
                    continue
                # ``OUTPUT_PENDING`` can be left behind when a worker dies
                # after the provider terminal observation/transition but
                # before CAS/manifest ingest.  A persisted Comfy prompt ID is
                # an execution fence: the fresh worker can query that same
                # prompt and finish ingest without submitting a second GPU
                # side effect. 外部画像は下段で隔離し、自動再送しない。
                if run.status == RunStatus.OUTPUT_PENDING and run.executor_kind not in {
                    "remote_image", "remote_video",
                }:
                    if run.cancel_requested:
                        run.lease_owner = None
                        run.lease_expires_at = None
                        run.transition(RunStatus.CANCELLED)
                        recovered.append(run.run_id)
                        self._record(run, "run.cancelled")
                        continue
                    if run.executor_kind in {"local_media", "local_image_tool"}:
                        # CPU transform + CAS publication are content-addressed
                        # local side effects and are safe to recompute.
                        run.lease_owner = None
                        run.lease_expires_at = None
                        run.output_pending = False
                        run.prompt_id = None
                        run.status = RunStatus.QUEUED
                        run.updated_at = now
                        recovered.append(run.run_id)
                        self._record(
                            run,
                            "run.lease_recovered",
                            recovery_mode="local_recompute",
                        )
                        continue
                    if run.prompt_id:
                        run.lease_owner = None
                        run.lease_expires_at = None
                        run.output_pending = False
                        # ``OUTPUT_PENDING -> QUEUED`` is a recovery-only
                        # transition (the normal domain transition table
                        # deliberately excludes it).  Assign it directly
                        # under the queue lock after fencing the expired
                        # lease.  Preserve ``prompt_id`` so the next worker
                        # resumes the exact Comfy execution rather than
                        # issuing a duplicate submission.
                        run.status = RunStatus.QUEUED
                        run.updated_at = now
                        recovered.append(run.run_id)
                        self._record(
                            run,
                            "run.lease_recovered",
                            recovery_mode="prompt_reconcile",
                        )
                    else:
                        # 照合可能な実行 ID がない完了待ちは安全に再送できない。
                        run.lease_owner = None
                        run.lease_expires_at = None
                        run.quarantine_reason = "output_recovery_uncertain"
                        run.transition(RunStatus.QUARANTINED)
                        recovered.append(run.run_id)
                        self._record(run, "run.quarantined", reason=run.quarantine_reason)
                    continue
                run.lease_owner = None
                run.lease_expires_at = None
                if (run.status == RunStatus.RUNNING and not run.prompt_id
                        and isinstance(run.request_json, Mapping)
                        and run.request_json.get("generation_method") == "h3_turbo"):
                    # RUNNING includes the ambiguous window around the Comfy
                    # POST. Even cancellation cannot prove it was not sent.
                    run.quarantine_reason = "h3_turbo_submission_uncertain"
                    run.transition(RunStatus.QUARANTINED)
                    recovered.append(run.run_id)
                    self._record(run, "run.quarantined", reason=run.quarantine_reason)
                    continue
                if run.executor_kind in {"remote_image", "remote_video"} and run.status in {
                    RunStatus.RUNNING,
                    RunStatus.OUTPUT_PENDING,
                }:
                    if uses_provider_lifecycle(run) and run.provider_generation_id:
                        # Once a provider task id is durable, lease recovery
                        # is query-only.  The fresh worker claims the due row
                        # through ``claim_provider_reconcile_next`` and must
                        # never issue another generation POST.
                        run.provider_next_reconcile_at = now
                        if run.provider_generation_state is None:
                            run.provider_generation_state = "submitted"
                        run.lease_owner = None
                        recovered.append(run.run_id)
                        self._record(
                            run,
                            "run.provider_reconcile_required",
                            provider_generation_id=run.provider_generation_id,
                        )
                        continue
                    # There is no safe way to recover an output-pending row
                    # without a durable provider task.  Fail closed with the
                    # same explicit uncertainty state used by the submit
                    # crash window rather than leaving an unowned row stuck.
                    if run.status == RunStatus.OUTPUT_PENDING:
                        run.prompt_id = None
                        run.quarantine_reason = "remote_generation_uncertain"
                        run.provider_generation_state = "submit_uncertain"
                        run.provider_next_reconcile_at = None
                        run.transition(RunStatus.QUARANTINED)
                        recovered.append(run.run_id)
                        self._record(
                            run,
                            "run.quarantined",
                            reason=run.quarantine_reason,
                        )
                        continue
                    # A worker may have sent the external request before the
                    # process died.  Requeueing would be an implicit second
                    # POST (and potentially a second Anlas charge), so keep
                    # the run terminal until the user explicitly retries.
                    run.quarantine_reason = "remote_generation_uncertain"
                    if uses_provider_lifecycle(run):
                        run.provider_generation_state = "submit_uncertain"
                        run.provider_next_reconcile_at = None
                    run.cancel_requested = False
                    run.transition(RunStatus.QUARANTINED)
                    recovered.append(run.run_id)
                    self._record(run, "run.quarantined", reason=run.quarantine_reason)
                    continue
                if run.cancel_requested:
                    run.transition(RunStatus.CANCELLED)
                else:
                    run.transition(RunStatus.QUEUED)
                # A durable local Comfy prompt is queryable after a worker
                # restart.  Do not clear it here: ``StudioWorker.run_once``
                # will resume polling/ingest and the adapter will never issue
                # a second POST for this Run.  Runs that crashed before
                # submission have no prompt and retain the normal requeue
                # semantics.
                recovered.append(run.run_id)
                self._record(
                    run,
                    "run.lease_recovered",
                    **({"recovery_mode": "prompt_reconcile"} if run.prompt_id else {}),
                )
        return recovered

    async def events(self, scope: ScopeContext, run_id: str) -> list[dict[str, Any]]:
        run = await self.get_run(scope, run_id)
        async with self._lock:
            return [dict(event) for event in self._events if event["run_id"] == run.run_id]

    async def pending_outbox(self) -> list[dict[str, Any]]:
        async with self._lock:
            return sorted(
                (dict(event) for event in self._outbox if event["published_at"] is None),
                key=lambda event: event["sequence"],
            )

    async def list_events(self, scope: ScopeContext, *, after: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        after_sequence = parse_event_cursor(after)
        async with self._lock:
            rows = [
                dict(event)
                for event in self._events
                if event["workspace_id"] == scope.workspace_id
                and (scope.project_id is None or event["project_id"] == scope.project_id)
                and (after_sequence is None or event["sequence"] > after_sequence)
            ]
            return sorted(rows, key=lambda event: event["sequence"])[:limit]

    async def mark_outbox_published(self, event_id: str) -> None:
        async with self._lock:
            for event in self._outbox:
                if event["event_id"] == event_id:
                    event["published_at"] = utc_now()
                    return

    def _fenced_run(self, scope: ScopeContext, lease: Lease) -> RunSnapshot:
        run = self._runs.get(lease.run_id)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_scope(scope, run, write=True)
        run.assert_fence(lease.worker_id, lease.fencing_token)
        if lease_expired(run):
            raise FencingError("lease has expired")
        return run


DurableRunQueue = InMemoryRunQueue

__all__ = [
    "CANVAS_PROMPT_DEADLINE_SECONDS",
    "CANVAS_PROMPT_LOCAL_RUNTIME_STARTUP_MAX_SECONDS",
    "CANVAS_PROMPT_LOCAL_RUNTIME_STARTUP_SECONDS",
    "CANVAS_PROMPT_LOCAL_TOOL_LOOP_SECONDS",
    "DurableRunQueue",
    "InMemoryRunQueue",
    "Lease",
    "RunCreateResult",
    "canvas_prompt_deadline",
    "is_canvas_prompt_job",
    "terminalize_canvas_prompt_timeout",
]

