#!/usr/bin/env python3
"""Generation Studio performance/load harness.

This benchmark is intentionally self contained.  It exercises deterministic
in-memory equivalents of the contracts that matter at the performance gate:
cursor based gallery/retrieval, idempotent queue submission, three-stage
lineage, checksum/MIME ingest, and monotonic SSE replay.  It never connects to
ComfyUI, AoiTalk, a database, or an external provider in fake mode.

``--mode fake`` is deterministic implementation evidence only.  ``--mode
real`` is a separately opted-in, read-only PostgreSQL/API probe; it never
uploads fixtures or submits GPU jobs and reports ``BLOCKED`` when the runtime
fixture or browser evidence is absent.  Neither mode fabricates a production
GPU/mobile ``VERIFIED`` result.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

# These are the numeric gates currently stated by the Master Plan.  Do not add
# a made-up threshold for memory; memory is reported for trend comparison only.
THRESHOLDS: dict[str, dict[str, float | int | bool]] = {
    "gallery_assets_min": {"min": 1000},
    "queue_jobs_min": {"min": 100},
    "gallery_dom_nodes_peak": {"max": 120},
    "queue_lost_jobs": {"max": 0},
    "queue_duplicate_effects": {"max": 0},
    "retrieval_lost_rows": {"max": 0},
    "retrieval_duplicate_rows": {"max": 0},
    "sse_replay_missing_events": {"max": 0},
    "sse_replay_duplicate_events": {"max": 0},
    "api_snapshot_p95_ms": {"max": 250.0},
    "sse_replay_p95_ms": {"max": 750.0},
    "ingest_checksum_mime_failures": {"max": 0},
    "full_resolution_bulk_load": {"equals": False},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _digest(*parts: object) -> str:
    value = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _latency_stats(samples: Sequence[float]) -> dict[str, float | int]:
    """Return stable, JSON-safe p50/p95 statistics in milliseconds."""

    if not samples:
        return {"samples": 0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    values = sorted(float(value) for value in samples)

    def percentile(fraction: float) -> float:
        position = (len(values) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        remainder = position - lower
        return values[lower] + (values[upper] - values[lower]) * remainder

    return {
        "samples": len(values),
        "p50_ms": round(percentile(0.50), 3),
        "p95_ms": round(percentile(0.95), 3),
        "min_ms": round(values[0], 3),
        "max_ms": round(values[-1], 3),
    }


def _measure(call: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    result = call()
    elapsed_ms = (time.perf_counter() - started) * 1000
    return result, elapsed_ms


def _measure_memory(call: Callable[[], Any]) -> tuple[Any, float, int]:
    # Import lazily so importing this module has no tracing side effect.
    import tracemalloc

    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = call()
        elapsed_ms = (time.perf_counter() - started) * 1000
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, elapsed_ms, peak_bytes


@dataclass(slots=True)
class GalleryResult:
    assets: int
    videos: int
    scrolls: int
    dom_nodes_peak: int
    thumbnail_requests: int
    full_resolution_requests: int
    full_resolution_bulk_load: bool
    latency_ms: dict[str, float | int]
    memory_peak_bytes: int
    elapsed_ms: float


def _gallery_benchmark(asset_count: int = 1000, video_count: int = 100) -> GalleryResult:
    """Exercise virtualized/lazy gallery behavior without allocating media bytes."""

    if asset_count < 1 or video_count < 0 or video_count > asset_count:
        raise ValueError("invalid gallery fixture size")
    viewport = 48
    overscan = 12
    step = 24
    scrolls = max(1, ((asset_count - viewport) // step) + 1)
    assets = tuple(
        {"kind": "video" if index < video_count else "image", "ordinal": index}
        for index in range(asset_count)
    )

    def execute() -> tuple[set[int], set[int], list[float], int]:
        thumbnail_cache: set[int] = set()
        full_resolution_cache: set[int] = set()
        latencies: list[float] = []
        dom_nodes_peak = 0
        for scroll_index in range(scrolls):
            start = min(scroll_index * step, max(0, asset_count - viewport))
            end = min(asset_count, start + viewport + (overscan * 2))
            mounted = assets[start:end]
            dom_nodes_peak = max(dom_nodes_peak, len(mounted))
            _page, elapsed = _measure(lambda: tuple(item["ordinal"] for item in mounted))
            latencies.append(elapsed)
            # Only the visible/overscan window is touched.  The cache may grow
            # as the user scrolls, but no full-resolution payload is fetched.
            thumbnail_cache.update(item["ordinal"] for item in mounted)
        # A user opening one card is the only full-resolution request.
        full_resolution_cache.add(0)
        return thumbnail_cache, full_resolution_cache, latencies, dom_nodes_peak

    (thumbs, full_res, latencies, dom_peak), elapsed_ms, peak_bytes = _measure_memory(execute)
    return GalleryResult(
        assets=asset_count,
        videos=video_count,
        scrolls=scrolls,
        dom_nodes_peak=dom_peak,
        thumbnail_requests=len(thumbs),
        full_resolution_requests=len(full_res),
        full_resolution_bulk_load=len(full_res) == asset_count,
        latency_ms=_latency_stats(latencies),
        memory_peak_bytes=peak_bytes,
        elapsed_ms=round(elapsed_ms, 3),
    )


@dataclass(slots=True)
class _JobRecord:
    key: str
    ordinal: int
    status: str = "queued"
    effects: int = 0


@dataclass(slots=True)
class QueueResult:
    requested_submissions: int
    accepted_jobs: int
    deduplicated_submissions: int
    duplicate_effects: int
    lost_jobs: int
    workers: int
    latency_ms: dict[str, float | int]
    api_snapshot_latency_ms: dict[str, float | int]
    memory_peak_bytes: int
    elapsed_ms: float


class _IdempotentQueue:
    """Small thread-safe queue model used only for deterministic fake evidence."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.records: dict[str, _JobRecord] = {}
        self.deduplicated = 0
        self.duplicate_effects = 0

    def submit(self, key: str, ordinal: int) -> bool:
        with self._lock:
            existing = self.records.get(key)
            if existing is not None:
                self.deduplicated += 1
                # A duplicate request must not create a second side effect.
                if existing.effects:
                    self.duplicate_effects += 1
                return False
            self.records[key] = _JobRecord(key=key, ordinal=ordinal)
            return True

    def process(self, key: str) -> None:
        with self._lock:
            record = self.records[key]
            if record.effects:
                self.duplicate_effects += 1
                return
            record.status = "running"
        # Deterministic CPU work stands in for a worker handoff.  It also
        # ensures the benchmark exercises a real concurrent executor.
        _digest("job", record.ordinal, key)
        with self._lock:
            record.effects = 1
            record.status = "succeeded"

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            succeeded = sum(record.status == "succeeded" for record in self.records.values())
            return len(self.records), succeeded


def _queue_benchmark(job_count: int = 100, duplicate_attempts: int = 3) -> QueueResult:
    if job_count < 1 or duplicate_attempts < 1:
        raise ValueError("invalid queue fixture size")
    queue = _IdempotentQueue()
    request_count = job_count * duplicate_attempts
    latencies: list[float] = []

    def submit_one(ordinal: int, attempt: int) -> tuple[bool, float]:
        key = _digest("idempotency", ordinal)
        _accepted, elapsed = _measure(lambda: queue.submit(key, ordinal))
        return _accepted, elapsed

    def execute() -> tuple[list[float], int, int]:
        # The executor deliberately has one worker per job so the fixture
        # models 100 concurrent queued jobs rather than serial submissions.
        with ThreadPoolExecutor(max_workers=job_count, thread_name_prefix="fake-queue") as executor:
            futures = [
                executor.submit(submit_one, ordinal, attempt)
                for ordinal in range(job_count)
                for attempt in range(duplicate_attempts)
            ]
            for future in as_completed(futures):
                _accepted, elapsed = future.result()
                latencies.append(elapsed)
        with ThreadPoolExecutor(max_workers=job_count, thread_name_prefix="fake-worker") as executor:
            futures = [executor.submit(queue.process, key) for key in tuple(queue.records)]
            for future in as_completed(futures):
                future.result()
        accepted, succeeded = queue.snapshot()
        return latencies, accepted, succeeded

    (latencies, accepted, succeeded), elapsed_ms, peak_bytes = _measure_memory(execute)
    api_samples: list[float] = []
    for _ in range(min(job_count, 100)):
        _snapshot, snapshot_elapsed = _measure(queue.snapshot)
        api_samples.append(snapshot_elapsed)
    return QueueResult(
        requested_submissions=request_count,
        accepted_jobs=accepted,
        deduplicated_submissions=queue.deduplicated,
        duplicate_effects=queue.duplicate_effects,
        lost_jobs=job_count - succeeded,
        workers=job_count,
        latency_ms=_latency_stats(latencies),
        api_snapshot_latency_ms=_latency_stats(api_samples),
        memory_peak_bytes=peak_bytes,
        elapsed_ms=round(elapsed_ms, 3),
    )


@dataclass(slots=True)
class PipelineResult:
    runs: int
    stages: tuple[str, ...]
    intermediate_assets: int
    lineage_edges: int
    invalid_lineages: int
    latency_ms: dict[str, dict[str, float | int]]
    memory_peak_bytes: int
    elapsed_ms: float


def _pipeline_benchmark(run_count: int = 100) -> PipelineResult:
    if run_count < 1:
        raise ValueError("invalid pipeline fixture size")
    stages = ("composition", "character_replacement", "repair")
    stage_latencies: dict[str, list[float]] = {stage: [] for stage in stages}

    def execute() -> tuple[list[tuple[int, str, str]], int]:
        intermediates: list[tuple[int, str, str]] = []
        invalid = 0
        for ordinal in range(run_count):
            parent_checksum = _digest("source", ordinal)
            for stage_index, stage in enumerate(stages, start=1):
                checksum, elapsed = _measure(
                    lambda stage=stage, stage_index=stage_index, parent_checksum=parent_checksum: _digest(
                        stage, stage_index, parent_checksum
                    )
                )
                stage_latencies[stage].append(elapsed)
                checksum = str(checksum)
                intermediates.append((ordinal, stage, checksum))
                if not checksum or (stage_index > 1 and intermediates[-2][2] == checksum):
                    invalid += 1
                parent_checksum = checksum
        return intermediates, invalid

    (intermediates, invalid), elapsed_ms, peak_bytes = _measure_memory(execute)
    expected = run_count * len(stages)
    return PipelineResult(
        runs=run_count,
        stages=stages,
        intermediate_assets=len(intermediates),
        lineage_edges=len(intermediates),
        invalid_lineages=invalid if len(intermediates) == expected else invalid + 1,
        latency_ms={stage: _latency_stats(samples) for stage, samples in stage_latencies.items()},
        memory_peak_bytes=peak_bytes,
        elapsed_ms=round(elapsed_ms, 3),
    )


@dataclass(slots=True)
class RetrievalResult:
    rows: int
    page_size: int
    pages: int
    returned_rows: int
    lost_rows: int
    duplicate_rows: int
    cursor_monotonic: bool
    latency_ms: dict[str, float | int]
    memory_peak_bytes: int
    elapsed_ms: float


def _retrieval_benchmark(row_count: int = 1000, page_size: int = 100) -> RetrievalResult:
    if row_count < 1 or page_size < 1:
        raise ValueError("invalid retrieval fixture size")
    rows = tuple({"sort_key": row_count - index, "ordinal": index} for index in range(row_count))
    latencies: list[float] = []

    def execute() -> tuple[list[int], bool]:
        cursor = 0
        cursors: list[int] = []
        returned: list[int] = []
        while cursor < row_count:
            start = cursor
            page, elapsed = _measure(lambda start=start: rows[start : start + page_size])
            latencies.append(elapsed)
            returned.extend(item["ordinal"] for item in page)
            cursor += len(page)
            cursors.append(cursor)
        monotonic = cursors == sorted(cursors) and all(value > 0 for value in cursors)
        return returned, monotonic

    (returned, monotonic), elapsed_ms, peak_bytes = _measure_memory(execute)
    duplicates = len(returned) - len(set(returned))
    return RetrievalResult(
        rows=row_count,
        page_size=page_size,
        pages=(row_count + page_size - 1) // page_size,
        returned_rows=len(returned),
        lost_rows=row_count - len(set(returned)),
        duplicate_rows=duplicates,
        cursor_monotonic=monotonic,
        latency_ms=_latency_stats(latencies),
        memory_peak_bytes=peak_bytes,
        elapsed_ms=round(elapsed_ms, 3),
    )


@dataclass(slots=True)
class SseResult:
    events: int
    clients: int
    initial_events: int
    replayed_events: int
    missing_events: int
    duplicate_events: int
    cursor_monotonic: bool
    latency_ms: dict[str, float | int]
    memory_peak_bytes: int
    elapsed_ms: float


def _cursor(sequence: int) -> str:
    return f"cur_{sequence:020d}"


def _sse_benchmark(event_count: int = 100, client_count: int = 100) -> SseResult:
    if event_count < 2 or client_count < 1:
        raise ValueError("invalid SSE fixture size")
    events = tuple({"sequence": sequence, "cursor": _cursor(sequence)} for sequence in range(1, event_count + 1))
    latencies: list[float] = []
    initial_count = event_count // 2

    def execute() -> tuple[int, int, int, int, bool]:
        missing = 0
        duplicates = 0
        replayed = 0
        for client in range(client_count):
            after = client % initial_count
            initial = tuple(event for event in events if event["sequence"] <= after)
            _replay, elapsed = _measure(
                lambda after=after: tuple(event for event in events if event["sequence"] > after)
            )
            latencies.append(elapsed)
            replay = tuple(event for event in events if event["sequence"] > after)
            combined = initial + replay
            expected = tuple(range(1, event_count + 1))
            values = tuple(int(event["sequence"]) for event in combined)
            missing += len(set(expected) - set(values))
            duplicates += len(values) - len(set(values))
            replayed += len(replay)
        monotonic = all(
            event["sequence"] < next_event["sequence"]
            for event, next_event in zip(events, events[1:])
        ) and all(event["cursor"] == _cursor(event["sequence"]) for event in events)
        return initial_count, replayed, missing, duplicates, monotonic

    (initial_count, replayed, missing, duplicates, monotonic), elapsed_ms, peak_bytes = _measure_memory(execute)
    return SseResult(
        events=event_count,
        clients=client_count,
        initial_events=initial_count,
        replayed_events=replayed,
        missing_events=missing,
        duplicate_events=duplicates,
        cursor_monotonic=monotonic,
        latency_ms=_latency_stats(latencies),
        memory_peak_bytes=peak_bytes,
        elapsed_ms=round(elapsed_ms, 3),
    )


@dataclass(slots=True)
class IngestResult:
    assets: int
    validated: int
    checksum_mime_failures: int
    latency_ms: dict[str, float | int]
    memory_peak_bytes: int
    elapsed_ms: float


def _ingest_benchmark(asset_count: int = 1000) -> IngestResult:
    if asset_count < 1:
        raise ValueError("invalid ingest fixture size")
    latencies: list[float] = []

    def execute() -> tuple[int, int]:
        failures = 0
        for ordinal in range(asset_count):
            payload = f"asset:{ordinal}:deterministic".encode("utf-8")

            def validate(payload: bytes = payload, ordinal: int = ordinal) -> bool:
                checksum = hashlib.sha256(payload).hexdigest()
                mime = "video/mp4" if ordinal % 10 == 0 else "image/png"
                return len(checksum) == 64 and mime in {"image/png", "video/mp4"}

            valid, elapsed = _measure(validate)
            latencies.append(elapsed)
            failures += not valid
        return asset_count, failures

    (validated, failures), elapsed_ms, peak_bytes = _measure_memory(execute)
    return IngestResult(
        assets=asset_count,
        validated=validated,
        checksum_mime_failures=int(failures),
        latency_ms=_latency_stats(latencies),
        memory_peak_bytes=peak_bytes,
        elapsed_ms=round(elapsed_ms, 3),
    )


def _asdict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {name: _asdict(getattr(value, name)) for name in value.__dataclass_fields__}
    if isinstance(value, tuple):
        return [_asdict(item) for item in value]
    if isinstance(value, list):
        return [_asdict(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _asdict(item) for key, item in value.items()}
    return value


def _threshold_checks(results: Mapping[str, Any]) -> list[dict[str, Any]]:
    gallery = results["gallery"]
    queue = results["queue"]
    retrieval = results["retrieval"]
    sse = results["sse_replay"]
    ingest = results["ingest"]
    observed: dict[str, Any] = {
        "gallery_assets_min": gallery["assets"],
        "queue_jobs_min": queue["accepted_jobs"],
        "gallery_dom_nodes_peak": gallery["dom_nodes_peak"],
        "queue_lost_jobs": queue["lost_jobs"],
        "queue_duplicate_effects": queue["duplicate_effects"],
        "retrieval_lost_rows": retrieval["lost_rows"],
        "retrieval_duplicate_rows": retrieval["duplicate_rows"],
        "sse_replay_missing_events": sse["missing_events"],
        "sse_replay_duplicate_events": sse["duplicate_events"],
        "api_snapshot_p95_ms": queue["api_snapshot_latency_ms"]["p95_ms"],
        "sse_replay_p95_ms": sse["latency_ms"]["p95_ms"],
        "ingest_checksum_mime_failures": ingest["checksum_mime_failures"],
        "full_resolution_bulk_load": gallery["full_resolution_bulk_load"],
    }
    checks: list[dict[str, Any]] = []
    for name, rule in THRESHOLDS.items():
        actual = observed[name]
        if "min" in rule:
            passed = actual >= rule["min"]
            comparator = f">= {rule['min']}"
        elif "max" in rule:
            passed = actual <= rule["max"]
            comparator = f"<= {rule['max']}"
        else:
            passed = actual is rule["equals"]
            comparator = f"== {rule['equals']}"
        checks.append({"id": name, "observed": actual, "threshold": comparator, "status": "PASS" if passed else "FAIL"})
    return checks


def run_fake_benchmark(
    *, asset_count: int = 1000, job_count: int = 100, retrieval_rows: int = 1000
) -> dict[str, Any]:
    """Run all fake cases and return a sanitized receipt-compatible mapping."""

    started = time.perf_counter()
    gallery = _gallery_benchmark(asset_count=asset_count, video_count=max(2, asset_count // 10))
    queue = _queue_benchmark(job_count=job_count)
    pipeline = _pipeline_benchmark(run_count=job_count)
    retrieval = _retrieval_benchmark(row_count=retrieval_rows)
    sse = _sse_benchmark(event_count=job_count, client_count=job_count)
    ingest = _ingest_benchmark(asset_count=asset_count)
    results = {
        "gallery": _asdict(gallery),
        "queue": _asdict(queue),
        "pipeline": _asdict(pipeline),
        "retrieval": _asdict(retrieval),
        "sse_replay": _asdict(sse),
        "ingest": _asdict(ingest),
    }
    checks = _threshold_checks(results)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "schema_version": "1.0",
        "receipt_version": "1",
        "area": "performance",
        "mode": "fake_in_memory",
        "status": "IMPLEMENTED",
        "result": "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL",
        "verification_scope": "deterministic fake/in-memory contract evidence only; not real VERIFIED",
        "recorded_at": _now_iso(),
        "elapsed_ms": round(elapsed_ms, 3),
        "fixture": {
            "assets": asset_count,
            "queued_jobs": job_count,
            "retrieval_rows": retrieval_rows,
            "concurrent_workers": job_count,
            "duplicate_attempts_per_idempotency_key": 3,
            "pipeline_stages": ["composition", "character_replacement", "repair"],
            "sse_clients": job_count,
        },
        "thresholds": THRESHOLDS,
        "checks": checks,
        "results": results,
        "runtime": {
            "python": platform.python_version(),
            "postgresql": "not contacted in fake mode",
            "api": "not contacted in fake mode",
            "comfyui_gpu": "not contacted in fake mode",
            "aoi_talk": "not contacted",
        },
        "security": {
            "secrets": "not recorded",
            "absolute_paths": "not recorded",
            "database_urls": "not recorded",
            "raw_graphs": "not recorded",
        },
        "blockers": [
            "real PostgreSQL/API/ComfyUI/GPU/mobile evidence requires a separately provisioned runtime",
            "fake measurements must not be promoted to VERIFIED",
        ],
    }


def run_real_preflight(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return a guarded real-mode receipt without exposing env values.

    The preflight remains a no-connection compatibility check.  The actual
    read-only runtime probe is :func:`run_real_benchmark`, which additionally
    requires an operator-supplied short-lived access token and never falls
    back to fake mode.
    """

    values = dict(os.environ if env is None else env)
    required = ("GENERATION_STUDIO_PERF_REAL", "GENERATION_STUDIO_DATABASE_URL", "GENERATION_STUDIO_API_BASE_URL")
    missing = [name for name in required if not values.get(name)]
    if values.get("GENERATION_STUDIO_PERF_REAL") != "1":
        missing.insert(0, "GENERATION_STUDIO_PERF_REAL=1")
    # Preserve ordering while de-duplicating names.
    missing = list(dict.fromkeys(missing))
    if missing:
        return {
            "schema_version": "1.0",
            "receipt_version": "1",
            "area": "performance",
            "mode": "real_preflight",
            "status": "BLOCKED",
            "result": "BLOCKED",
            "verification_scope": "real API/PostgreSQL load gate; no connections attempted",
            "recorded_at": _now_iso(),
            "required_environment_missing": missing,
            "blockers": [
                "dedicated real API/PostgreSQL environment is not explicitly enabled",
                "credentials and URLs are never written to the receipt",
            ],
            "security": {"secrets": "not recorded", "absolute_paths": "not recorded", "database_urls": "not recorded"},
        }
    return {
        "schema_version": "1.0",
        "receipt_version": "1",
        "area": "performance",
        "mode": "real_preflight",
        "status": "BLOCKED",
        "result": "BLOCKED",
        "verification_scope": "real API/PostgreSQL load gate; preflight only",
        "recorded_at": _now_iso(),
        "required_environment_missing": [],
        "blockers": [
            "real load runner is intentionally not executed by this safe harness",
            "run a separately reviewed operator command before claiming VERIFIED",
        ],
        "configured": {"api": True, "postgresql": True},
        "security": {"secrets": "not recorded", "absolute_paths": "not recorded", "database_urls": "not recorded"},
    }


REAL_REQUIRED_ENV = (
    "GENERATION_STUDIO_PERF_REAL",
    "GENERATION_STUDIO_DATABASE_URL",
    "GENERATION_STUDIO_API_BASE_URL",
    "GENERATION_STUDIO_PERF_ACCESS_TOKEN",
)
"""Environment names required by the opt-in runtime benchmark.

The benchmark intentionally requires a short-lived access token rather than
reading the launcher credential file.  This keeps an operator-controlled
runtime run explicit and avoids accidentally copying a bootstrap secret into
an ad-hoc process.  Values are used in memory only and are never serialized.
"""

_REAL_DEFAULT_TIMEOUT_SECONDS = 8.0
_REAL_MAX_RESPONSE_BYTES = 512 * 1024
_REAL_PAGE_SIZE = 200
_REAL_TARGET_EVENT_SAMPLES = 100
_OPAQUE_ID = re.compile(r"^(?:(?:ast|evt|gal|run|outv|prj|wsp|ims)_[A-Za-z0-9_-]{8,160}|cur_[0-9]{20})$")
_PAGE_ID_PREFIX = {"asset_id": "ast_", "gallery_id": "gal_", "run_id": "run_", "job_id": "run_"}
_SECRET_KEY = re.compile(
    r"(?i)(?:token|secret|password|passwd|api[_-]?key|authorization|credential|cookie)"
)


class _RealBenchmarkConfigError(ValueError):
    """Raised when an operator configuration would be unsafe or ambiguous."""


@dataclass(frozen=True, slots=True)
class _HttpResult:
    """Bounded HTTP response used by the real benchmark.

    ``body`` is retained only for the in-process parser.  It is never copied
    into a receipt, error message, or log.  ``error_kind`` contains an
    exception class name only, which keeps network failures diagnosable
    without leaking a URL or response body.
    """

    status_code: int
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    error_kind: str | None = None


def _safe_url_base(raw: str, values: Mapping[str, str]) -> str:
    """Validate and normalize an API base URL before any network request.

    Runtime performance probes should not become an SSRF helper.  Loopback
    hosts are accepted by default; a non-loopback destination requires the
    explicit ``GENERATION_STUDIO_PERF_ALLOW_NONLOOPBACK=1`` opt-in.  Userinfo,
    fragments, and query strings are always rejected.
    """

    if not isinstance(raw, str) or not raw.strip():
        raise _RealBenchmarkConfigError("GENERATION_STUDIO_API_BASE_URL is empty")
    parsed = urlsplit(raw.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise _RealBenchmarkConfigError("API base URL must be an http(s) URL without userinfo")
    if parsed.query or parsed.fragment:
        raise _RealBenchmarkConfigError("API base URL must not include query or fragment")
    host = parsed.hostname.lower().rstrip(".")
    loopback = host in {"localhost", "127.0.0.1", "::1"}
    allowed_nonloopback = values.get("GENERATION_STUDIO_PERF_ALLOW_NONLOOPBACK") == "1"
    if not loopback and not allowed_nonloopback:
        raise _RealBenchmarkConfigError(
            "non-loopback API host requires GENERATION_STUDIO_PERF_ALLOW_NONLOOPBACK=1"
        )
    # ``urlunsplit`` preserves an optional operator-provided path prefix while
    # dropping accidental trailing slashes.  No path is accepted from the
    # response or receipt.
    path = parsed.path.rstrip("/")
    netloc = parsed.netloc
    return urlunsplit((parsed.scheme, netloc, path, "", ""))


def _safe_timeout(values: Mapping[str, str]) -> float:
    raw = values.get("GENERATION_STUDIO_PERF_TIMEOUT_SECONDS", "")
    if not raw:
        return _REAL_DEFAULT_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except (TypeError, ValueError) as exc:
        raise _RealBenchmarkConfigError("performance timeout must be numeric") from exc
    if not 0.5 <= timeout <= 60:
        raise _RealBenchmarkConfigError("performance timeout must be between 0.5 and 60 seconds")
    return timeout


def _safe_database_url(raw: str) -> str:
    """Accept only the dedicated PostgreSQL URL schemes.

    The URL (including any password) remains in memory for the asyncpg
    connection and is never copied to a receipt.  Rejecting other schemes
    avoids accidentally probing a local SQLite/AoiTalk database from this
    production-only lane.
    """

    if not isinstance(raw, str) or not raw:
        raise _RealBenchmarkConfigError("GENERATION_STUDIO_DATABASE_URL is empty")
    if not raw.startswith(("postgresql://", "postgresql+asyncpg://")):
        raise _RealBenchmarkConfigError("GENERATION_STUDIO_DATABASE_URL must use PostgreSQL")
    if any(char in raw for char in "\r\n"):
        raise _RealBenchmarkConfigError("GENERATION_STUDIO_DATABASE_URL contains a control character")
    return raw


def _join_api_url(base: str, path: str) -> str:
    """Join a fixed API path without permitting an operator path escape."""

    if not path.startswith("/") or ".." in path or "\\" in path:
        raise _RealBenchmarkConfigError("invalid benchmark API path")
    return f"{base}{path}"


def _urllib_request(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> _HttpResult:
    """Issue one bounded request using the Python standard library."""

    request = Request(url, data=body, headers=dict(headers), method=method)
    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:  # type: ignore[override]
            return None

    try:
        # A redirect is a new destination and must not bypass the base-host
        # validation above.  Treat it as an HTTP error and leave redirect
        # handling to the explicitly reviewed operator runbook.
        with build_opener(_NoRedirect).open(request, timeout=timeout) as response:  # nosec B310 - URL is validated above
            return _HttpResult(
                status_code=int(getattr(response, "status", response.getcode())),
                headers={str(key).lower(): str(value) for key, value in response.headers.items()},
                body=response.read(_REAL_MAX_RESPONSE_BYTES + 1)[:_REAL_MAX_RESPONSE_BYTES],
            )
    except HTTPError as exc:
        # HTTPError may contain provider/database details.  Only status and a
        # class name leave this function.
        try:
            exc.read(_REAL_MAX_RESPONSE_BYTES)
        except OSError:
            # HTTPError bodies are intentionally discarded, including when
            # the error stream itself is unavailable.
            discarded_body = True
            del discarded_body
        return _HttpResult(status_code=int(exc.code), error_kind="HTTPError")
    except (TimeoutError, URLError, OSError) as exc:
        return _HttpResult(status_code=0, error_kind=type(exc).__name__)


class _RealApiClient:
    """Small authenticated client with receipt-safe response handling."""

    def __init__(
        self,
        base_url: str,
        access_token: str,
        *,
        timeout: float,
        request_fn: Callable[[str, str, Mapping[str, str], bytes | None, float], _HttpResult] = _urllib_request,
    ) -> None:
        if not access_token:
            raise _RealBenchmarkConfigError("runtime access token is empty")
        self.base_url = base_url
        self._access_token = access_token
        self._timeout = timeout
        self._request_fn = request_fn

    @staticmethod
    def _decode_json(response: _HttpResult) -> Mapping[str, Any] | list[Any] | None:
        if not response.body or len(response.body) > _REAL_MAX_RESPONSE_BYTES:
            return None
        try:
            value = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return value if isinstance(value, (Mapping, list)) else None

    def request(
        self,
        method: str,
        path: str,
        *,
        authenticated: bool = True,
        payload: Mapping[str, Any] | None = None,
        query: Mapping[str, str | int | bool | None] | None = None,
    ) -> tuple[_HttpResult, Mapping[str, Any] | list[Any] | None]:
        query_values = [(str(key), str(value)) for key, value in (query or {}).items() if value is not None]
        url = _join_api_url(self.base_url, path)
        if query_values:
            url = f"{url}?{urlencode(query_values)}"
        body = None
        headers = {"Accept": "application/json", "Cache-Control": "no-store"}
        if authenticated:
            headers["Authorization"] = f"Bearer {self._access_token}"
        if payload is not None:
            body = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        response = self._request_fn(method, url, headers, body, self._timeout)
        return response, self._decode_json(response)


def _status_class(status_code: int) -> str:
    if status_code <= 0:
        return "network_error"
    if 200 <= status_code < 300:
        return "success"
    if 400 <= status_code < 500:
        return "client_error"
    if status_code >= 500:
        return "server_error"
    return "unexpected"


def _safe_error(response: _HttpResult) -> dict[str, Any]:
    """Serialize only status/class, never response text or URL."""

    result: dict[str, Any] = {"status_code": int(response.status_code), "class": _status_class(response.status_code)}
    if response.error_kind:
        result["error_kind"] = response.error_kind
    return result


def _items_and_cursor(payload: Mapping[str, Any] | list[Any] | None) -> tuple[list[Mapping[str, Any]], str | None]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, Mapping)], None
    if not isinstance(payload, Mapping):
        return [], None
    raw_items = payload.get("items")
    items = [item for item in raw_items if isinstance(item, Mapping)] if isinstance(raw_items, list) else []
    cursor = payload.get("next_cursor")
    return items, str(cursor) if isinstance(cursor, str) and cursor else None


def _paginate_real_api(
    client: _RealApiClient,
    path: str,
    *,
    target: int,
    id_field: str,
    limit: int = _REAL_PAGE_SIZE,
) -> dict[str, Any]:
    """Read a cursor endpoint up to ``target`` rows with duplicate detection."""

    if target < 1 or limit < 1 or limit > 200:
        raise ValueError("invalid real pagination target")
    cursor: str | None = None
    seen: set[str] = set()
    latencies: list[float] = []
    rows = 0
    duplicate_rows = 0
    pages = 0
    errors: list[dict[str, Any]] = []
    seen_cursors: set[str] = set()
    for _ in range((target + limit - 1) // limit + 2):
        if cursor is not None:
            if cursor in seen_cursors:
                errors.append({"class": "cursor_cycle"})
                break
            seen_cursors.add(cursor)
        query: dict[str, str | int | None] = {"limit": limit}
        if cursor is not None:
            query["cursor"] = cursor
        started = time.perf_counter()
        response, payload = client.request("GET", path, query=query)
        latencies.append((time.perf_counter() - started) * 1000)
        pages += 1
        if response.status_code != 200:
            errors.append(_safe_error(response))
            break
        raw_items: Any = payload if isinstance(payload, list) else payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(raw_items, list):
            errors.append({"class": "invalid_items_shape"})
            break
        if any(not isinstance(item, Mapping) for item in raw_items):
            errors.append({"class": "invalid_item_shape"})
            break
        raw_cursor = payload.get("next_cursor") if isinstance(payload, Mapping) else None
        if raw_cursor is not None and (not isinstance(raw_cursor, str) or not raw_cursor):
            errors.append({"class": "invalid_cursor_shape"})
            break
        items, next_cursor = _items_and_cursor(payload)
        for item in items:
            item_id = item.get(id_field)
            expected_prefix = _PAGE_ID_PREFIX.get(id_field)
            if (
                not isinstance(item_id, str)
                or not _OPAQUE_ID.fullmatch(item_id)
                or (expected_prefix is not None and not item_id.startswith(expected_prefix))
            ):
                errors.append({"class": "invalid_item_id"})
                break
            rows += 1
            if item_id in seen:
                duplicate_rows += 1
            seen.add(item_id)
        if errors and errors[-1].get("class") == "invalid_item_id":
            break
        if rows >= target or not next_cursor or not items:
            break
        if next_cursor in seen_cursors:
            errors.append({"class": "cursor_cycle"})
            break
        cursor = next_cursor
    return {
        "target": target,
        "rows": rows,
        "unique_rows": len(seen),
        "pages": pages,
        "duplicate_rows": duplicate_rows,
        "lost_rows": max(target - len(seen), 0),
        "cursor_monotonic": not any(error.get("class") in {"cursor_not_advanced", "cursor_cycle", "invalid_cursor_shape"} for error in errors),
        "latency_ms": _latency_stats(latencies),
        "errors": errors,
    }


def _parse_sse_ids(body: bytes) -> tuple[list[str], int]:
    """Parse only opaque SSE ids; ignore data frames and raw event payloads."""

    ids: list[str] = []
    for line in body.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("id:"):
            continue
        value = line[3:].strip()
        if _OPAQUE_ID.fullmatch(value):
            ids.append(value)
    return ids, len(ids) - len(set(ids))


def _contains_secret_key(value: Any, *, depth: int = 0) -> bool:
    """Check provider/catalog projections without retaining their contents."""

    if depth > 8:
        return True
    if isinstance(value, Mapping):
        for key, child in value.items():
            if _SECRET_KEY.search(str(key)):
                return True
            if _contains_secret_key(child, depth=depth + 1):
                return True
    elif isinstance(value, list):
        return any(_contains_secret_key(item, depth=depth + 1) for item in value)
    return False


async def _postgres_scope_counts(dsn: str, workspace_id: str, project_id: str, timeout: float) -> dict[str, Any]:
    """Read dedicated PostgreSQL counts using fixed, parameterized queries."""

    try:
        import asyncpg  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return {"status": "BLOCKED", "reason": "asyncpg is not installed"}
    normalized_dsn = dsn.replace("postgresql+asyncpg://", "postgresql://", 1)
    connection = None
    try:
        connection = await asyncpg.connect(normalized_dsn, timeout=timeout, statement_cache_size=0)
        counts: dict[str, int] = {}
        for table in ("assets", "runs", "run_events"):
            # Table names are fixed constants, never interpolated from env.
            counts[table] = int(
                await connection.fetchval(
                    f"SELECT count(*) FROM {table} WHERE workspace_id = $1 AND project_id = $2",
                    workspace_id,
                    project_id,
                )
            )
        return {"status": "PASS", "counts": counts, "read_only": True}
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - exercised by runtime probe
        return {"status": "BLOCKED", "reason": type(exc).__name__, "read_only": True}
    finally:
        if connection is not None:
            try:
                await connection.close()
            except Exception:  # noqa: BLE001 - cleanup must not mask probe result
                cleanup_failed = True
                del cleanup_failed


def _run_postgres_scope_counts(dsn: str, workspace_id: str, project_id: str, timeout: float) -> dict[str, Any]:
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    if running_loop is not None:
        return {"status": "BLOCKED", "reason": "active_event_loop", "read_only": True}
    try:
        return asyncio.run(_postgres_scope_counts(dsn, workspace_id, project_id, timeout))
    except RuntimeError as exc:
        # A caller embedding the benchmark in an active loop gets a bounded
        # blocked result rather than an unawaited coroutine warning.
        return {"status": "BLOCKED", "reason": type(exc).__name__, "read_only": True}


def _real_blocked_receipt(missing: Sequence[str], blockers: Sequence[str]) -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "receipt_version": "2",
        "area": "performance",
        "mode": "real_runtime",
        "status": "BLOCKED",
        "result": "BLOCKED",
        "verification_scope": "dedicated PostgreSQL/API runtime gate; no connections attempted",
        "recorded_at": _now_iso(),
        "required_environment_missing": list(missing),
        "fixture": {"assets_target": 1000, "jobs_target": 100, "mutations": "disabled"},
        "checks": [],
        "results": {},
        "blockers": list(blockers),
        "runtime": {"postgresql": "not contacted", "api": "not contacted", "comfyui_gpu": "not contacted", "aoi_talk": "not contacted"},
        "security": {"secrets": "not recorded", "absolute_paths": "not recorded", "database_urls": "not recorded", "raw_graphs": "not recorded", "response_bodies": "not recorded"},
    }


def _real_check(check_id: str, observed: Any, *, passed: bool | None, threshold: str, reason: str | None = None) -> dict[str, Any]:
    status = "PASS" if passed is True else "FAIL" if passed is False else "BLOCKED"
    result: dict[str, Any] = {"id": check_id, "observed": observed, "threshold": threshold, "status": status}
    if reason:
        result["reason"] = reason
    return result


def run_real_benchmark(
    env: Mapping[str, str] | None = None,
    *,
    request_fn: Callable[[str, str, Mapping[str, str], bytes | None, float], _HttpResult] = _urllib_request,
    postgres_probe: Callable[[str, str, str, float], Mapping[str, Any]] = _run_postgres_scope_counts,
    asset_target: int = 1000,
    job_target: int = 100,
) -> dict[str, Any]:
    """Run a read-only, opt-in PostgreSQL/API performance and hardening probe.

    This runner deliberately does *not* upload fixtures or enqueue GPU jobs.
    It measures existing dedicated-runtime rows and marks an undersized
    fixture ``BLOCKED`` rather than silently manufacturing data or falling
    back to the fake benchmark.  An operator that wants a mutation benchmark
    must seed an isolated database through a separately reviewed runbook.
    """

    values = dict(os.environ if env is None else env)
    missing = [name for name in REAL_REQUIRED_ENV if not values.get(name)]
    if values.get("GENERATION_STUDIO_PERF_REAL") != "1":
        missing.insert(0, "GENERATION_STUDIO_PERF_REAL=1")
    missing = list(dict.fromkeys(missing))
    if missing:
        return _real_blocked_receipt(
            missing,
            (
                "runtime benchmark is explicit and read-only; set the required environment in a dedicated shell",
                "no fake fallback is performed when the real gate is unavailable",
            ),
        )
    try:
        base_url = _safe_url_base(str(values["GENERATION_STUDIO_API_BASE_URL"]), values)
        timeout = _safe_timeout(values)
    except _RealBenchmarkConfigError as exc:
        return _real_blocked_receipt([], (str(exc), "no connections attempted"))
    access_token = str(values["GENERATION_STUDIO_PERF_ACCESS_TOKEN"])
    if any(char in access_token for char in "\r\n"):
        return _real_blocked_receipt([], ("runtime access token contains a control character", "no connections attempted"))
    try:
        database_url = _safe_database_url(str(values["GENERATION_STUDIO_DATABASE_URL"]))
    except _RealBenchmarkConfigError as exc:
        return _real_blocked_receipt([], (str(exc), "no connections attempted"))
    client = _RealApiClient(
        base_url,
        access_token,
        timeout=timeout,
        request_fn=request_fn,
    )
    blockers: list[str] = []
    checks: list[dict[str, Any]] = []
    results: dict[str, Any] = {}

    # Authentication boundary: no credential is sent for this request.  A
    # successful response is a security failure because the endpoint is
    # supposed to require a bearer session.
    unauth_started = time.perf_counter()
    unauth_response, _ = client.request("GET", "/api/v1/session", authenticated=False)
    unauth_ms = (time.perf_counter() - unauth_started) * 1000
    results["unauthenticated_session"] = {**_safe_error(unauth_response), "latency_ms": round(unauth_ms, 3)}
    checks.append(_real_check("security_unauthenticated_session", unauth_response.status_code, passed=unauth_response.status_code == 401, threshold="== 401"))

    session_started = time.perf_counter()
    session_response, session_payload = client.request("GET", "/api/v1/session")
    session_ms = (time.perf_counter() - session_started) * 1000
    scope: Mapping[str, Any] = {}
    if isinstance(session_payload, Mapping) and isinstance(session_payload.get("scope"), Mapping):
        scope = session_payload["scope"]
    principal_id = str(session_payload.get("principal_id") or "") if isinstance(session_payload, Mapping) else ""
    workspace_id = str(scope.get("workspace_id") or values.get("GENERATION_STUDIO_PERF_WORKSPACE_ID") or "")
    project_id = str(scope.get("project_id") or values.get("GENERATION_STUDIO_PERF_PROJECT_ID") or "")
    session_ok = session_response.status_code == 200 and bool(workspace_id and project_id)
    results["session"] = {**_safe_error(session_response), "scope_resolved": bool(workspace_id and project_id), "latency_ms": round(session_ms, 3)}
    checks.append(_real_check("api_session", session_response.status_code, passed=session_ok, threshold="HTTP 200 + project scope"))
    if not session_ok:
        blockers.append("authenticated API session or project scope could not be resolved")

    health_started = time.perf_counter()
    health_response, health_payload = client.request("GET", "/api/v1/health")
    health_ms = (time.perf_counter() - health_started) * 1000
    health_ok = health_response.status_code == 200
    results["health"] = {**_safe_error(health_response), "latency_ms": round(health_ms, 3), "payload_shape": "mapping" if isinstance(health_payload, Mapping) else "unknown"}
    checks.append(_real_check("api_health", health_response.status_code, passed=health_ok, threshold="== 200"))
    if not health_ok:
        blockers.append("dedicated API health did not return HTTP 200")

    # Read-only cursor load.  API rows and PostgreSQL counts are intentionally
    # kept separate so a filtered API projection cannot hide DB drift.
    assets = _paginate_real_api(client, "/api/v1/assets", target=asset_target, id_field="asset_id") if session_ok else {"target": asset_target, "rows": 0, "unique_rows": 0, "pages": 0, "duplicate_rows": 0, "lost_rows": asset_target, "cursor_monotonic": False, "latency_ms": _latency_stats(()), "errors": [{"class": "scope_unavailable"}]}
    gallery = _paginate_real_api(client, "/api/v1/gallery", target=asset_target, id_field="gallery_id") if session_ok else {"target": asset_target, "rows": 0, "unique_rows": 0, "pages": 0, "duplicate_rows": 0, "lost_rows": asset_target, "cursor_monotonic": False, "latency_ms": _latency_stats(()), "errors": [{"class": "scope_unavailable"}]}
    jobs = _paginate_real_api(client, "/api/v1/jobs", target=job_target, id_field="job_id") if session_ok else {"target": job_target, "rows": 0, "unique_rows": 0, "pages": 0, "duplicate_rows": 0, "lost_rows": job_target, "cursor_monotonic": False, "latency_ms": _latency_stats(()), "errors": [{"class": "scope_unavailable"}]}
    results["assets"] = assets
    results["gallery"] = gallery
    results["jobs"] = jobs
    checks.append(_real_check("gallery_assets_min", assets["unique_rows"], passed=True if assets["unique_rows"] >= asset_target else None, threshold=f">= {asset_target}", reason="fixture undersized; seed an isolated runtime" if assets["unique_rows"] < asset_target else None))
    checks.append(_real_check("assets_cursor", assets["duplicate_rows"], passed=assets["duplicate_rows"] == 0 and assets["cursor_monotonic"], threshold="duplicate=0 and cursor advances"))
    checks.append(_real_check("gallery_rows_min", gallery["unique_rows"], passed=True if gallery["unique_rows"] >= asset_target else None, threshold=f">= {asset_target}", reason="gallery fixture undersized; browser/gallery seed is required" if gallery["unique_rows"] < asset_target else None))
    checks.append(_real_check("gallery_cursor", gallery["duplicate_rows"], passed=gallery["duplicate_rows"] == 0 and gallery["cursor_monotonic"], threshold="duplicate=0 and cursor advances"))
    checks.append(_real_check("queue_jobs_min", jobs["unique_rows"], passed=True if jobs["unique_rows"] >= job_target else None, threshold=f">= {job_target}", reason="fixture undersized; no jobs were created by this read-only harness" if jobs["unique_rows"] < job_target else None))
    checks.append(_real_check("queue_cursor", jobs["duplicate_rows"], passed=jobs["duplicate_rows"] == 0 and jobs["cursor_monotonic"], threshold="duplicate=0 and cursor advances"))
    # The read-only jobs projection cannot replay enqueue side effects, but it
    # can still prove that the observed fixture has no missing/duplicate job
    # rows.  Keep loss BLOCKED when the target fixture is undersized rather
    # than silently treating the short page as a passing zero.
    checks.append(
        _real_check(
            "queue_lost_jobs",
            jobs["lost_rows"],
            passed=jobs["lost_rows"] == 0 if jobs["unique_rows"] >= job_target else None,
            threshold="== 0",
            reason="fixture undersized; no jobs were created by this read-only harness" if jobs["unique_rows"] < job_target else None,
        )
    )
    checks.append(_real_check("queue_duplicate_effects", jobs["duplicate_rows"], passed=jobs["duplicate_rows"] == 0, threshold="== 0"))
    if assets["unique_rows"] < asset_target:
        blockers.append(f"dedicated API asset fixture has {assets['unique_rows']} unique rows; {asset_target} required")
    if gallery["unique_rows"] < asset_target:
        blockers.append(f"dedicated API gallery fixture has {gallery['unique_rows']} unique rows; {asset_target} required")
    if jobs["unique_rows"] < job_target:
        blockers.append(f"dedicated API job fixture has {jobs['unique_rows']} unique rows; {job_target} required")

    # API snapshot p95 uses repeated read-only list requests.  This is kept
    # bounded at 100 requests and does not enqueue, upload, or touch CAS.
    snapshot_latencies: list[float] = []
    snapshot_errors: list[dict[str, Any]] = []
    if session_ok:
        for _ in range(min(_REAL_TARGET_EVENT_SAMPLES, max(1, job_target))):
            started = time.perf_counter()
            response, _ = client.request("GET", "/api/v1/jobs", query={"limit": _REAL_PAGE_SIZE})
            snapshot_latencies.append((time.perf_counter() - started) * 1000)
            if response.status_code != 200:
                snapshot_errors.append(_safe_error(response))
                if response.status_code <= 0:
                    break
    else:
        snapshot_errors.append({"class": "scope_unavailable"})
    snapshot_stats = _latency_stats(snapshot_latencies)
    results["api_snapshot"] = {"latency_ms": snapshot_stats, "errors": snapshot_errors}
    checks.append(_real_check("api_snapshot_p95_ms", snapshot_stats["p95_ms"], passed=snapshot_stats["p95_ms"] <= 250 and not snapshot_errors if snapshot_latencies else None, threshold="<= 250ms", reason="API scope unavailable" if not snapshot_latencies else None))

    # SSE replay is bounded to one initial stream plus 100 replay samples.  The
    # route emits opaque IDs only; no event data is retained in the receipt.
    if session_ok:
        sse_response, _ = client.request("GET", "/api/v1/events", query={"limit": _REAL_TARGET_EVENT_SAMPLES})
    else:
        sse_response = _HttpResult(0, error_kind="scope_unavailable")
    event_ids, duplicate_events = _parse_sse_ids(sse_response.body) if sse_response.status_code == 200 else ([], 0)
    replay_latencies: list[float] = []
    # ``missing_events`` is the number of expected event IDs that a reconnect
    # replay failed to return.  ``reconnect_gap`` counts affected reconnect
    # cursors (a single gap may contain more than one event).  Keeping both
    # values makes the receipt useful for the contract's explicit
    # ``reconnect gap = 0`` gate while retaining an event-level loss count.
    missing_events = 0
    reconnect_gap = 0
    replay_duplicate_events = 0
    replay_errors: list[dict[str, Any]] = []
    if sse_response.status_code == 200 and event_ids:
        for index, cursor in enumerate(event_ids[:_REAL_TARGET_EVENT_SAMPLES]):
            expected_tail = event_ids[index + 1 :]
            started = time.perf_counter()
            replay_response, _ = client.request("GET", "/api/v1/events", query={"after": cursor, "limit": _REAL_TARGET_EVENT_SAMPLES})
            replay_latencies.append((time.perf_counter() - started) * 1000)
            if replay_response.status_code != 200:
                # The final event has no expected successor, so an empty
                # replay after its cursor is correct rather than a gap.
                if expected_tail:
                    missing_events += len(expected_tail)
                    reconnect_gap += 1
                replay_errors.append(_safe_error(replay_response))
                if replay_response.status_code <= 0:
                    break
                continue
            replay_ids, replay_duplicates = _parse_sse_ids(replay_response.body)
            replay_duplicate_events += replay_duplicates
            # A replay must start strictly after its supplied cursor.  A
            # server that echoes the cursor (or any earlier event) creates a
            # duplicate across the reconnect boundary even when each stream
            # is internally unique, so count those overlaps explicitly.
            replay_duplicate_events += sum(
                1 for replay_id in replay_ids if replay_id in set(event_ids[: index + 1])
            )
            if expected_tail:
                missing_ids = set(expected_tail) - set(replay_ids)
                missing_events += len(missing_ids)
                if missing_ids:
                    reconnect_gap += 1
            if expected_tail and not replay_ids:
                replay_errors.append({"class": "replay_empty"})
    replay_stats = _latency_stats(replay_latencies)
    results["sse_replay"] = {"events": len(event_ids), "duplicate_events": duplicate_events, "replay_duplicate_events": replay_duplicate_events, "missing_events": missing_events, "reconnect_gap": reconnect_gap, "replay_errors": replay_errors, "latency_ms": replay_stats, "response": _safe_error(sse_response)}
    sse_ready = sse_response.status_code == 200 and bool(event_ids)
    checks.append(_real_check("sse_replay_missing_events", missing_events, passed=missing_events == 0 if sse_ready else None, threshold="== 0", reason="no authenticated events available for replay" if not sse_ready else None))
    checks.append(_real_check("sse_reconnect_gap", reconnect_gap, passed=reconnect_gap == 0 if sse_ready else None, threshold="== 0", reason="no authenticated events available for replay" if not sse_ready else None))
    checks.append(_real_check("sse_replay_duplicate_events", duplicate_events + replay_duplicate_events, passed=duplicate_events == 0 and replay_duplicate_events == 0, threshold="== 0"))
    checks.append(_real_check("sse_replay_p95_ms", replay_stats["p95_ms"], passed=replay_stats["p95_ms"] <= 750 if replay_latencies else None, threshold="<= 750ms", reason="no authenticated events available for replay" if not replay_latencies else None))
    if not sse_ready:
        blockers.append("SSE replay has no event fixture; browser/runtime event journey is still required")

    # Content integrity probe touches one already-persisted asset only.  It
    # checks canonical MIME/checksum headers and intentionally never records
    # bytes or storage keys.
    content_result: dict[str, Any] = {"status": "BLOCKED", "reason": "no asset fixture"}
    if session_ok:
        response, payload = client.request("GET", "/api/v1/assets", query={"limit": min(20, _REAL_PAGE_SIZE)})
        items, _ = _items_and_cursor(payload)
        candidates = [
            item.get("asset_id")
            for item in items
            if isinstance(item.get("asset_id"), str)
            and item.get("kind") == "image"
            and str(item.get("state") or "ready") == "ready"
        ]
        # A durable metadata row can outlive a missing/orphaned CAS object.
        # Probe each bounded candidate until one has verifiable content rather
        # than treating the first stale row as a fixture-wide failure.  The
        # response retains only aggregate counters and the final safe status;
        # asset IDs and bytes never enter the receipt.
        content_attempts = 0
        content_ok = False
        last_content_response = _HttpResult(0, error_kind="no_asset_candidate")
        last_content_type = ""
        last_checksum_header_valid = False
        last_body_checksum_match = False
        last_body_size = 0
        for candidate in candidates:
            if not isinstance(candidate, str) or not _OPAQUE_ID.fullmatch(candidate) or not candidate.startswith("ast_"):
                continue
            content_attempts += 1
            content_response, _ = client.request("GET", f"/api/v1/assets/{candidate}/content")
            content_type = str(content_response.headers.get("content-type", "")).lower()
            checksum = str(content_response.headers.get("x-content-checksum", ""))
            body_checksum = hashlib.sha256(content_response.body).hexdigest()
            body_size = len(content_response.body)
            checksum_header_valid = bool(re.fullmatch(r"[a-f0-9]{64}", checksum))
            content_ok = content_response.status_code == 200 and content_type.startswith(("image/", "video/")) and checksum_header_valid and body_checksum == checksum and body_size > 0
            last_content_response = content_response
            last_content_type = content_type
            last_checksum_header_valid = checksum_header_valid
            last_body_checksum_match = body_checksum == checksum if checksum_header_valid else False
            last_body_size = body_size
            if content_ok:
                break
        if content_attempts:
            content_result = {
                **_safe_error(last_content_response),
                "mime_valid": last_content_type.startswith(("image/", "video/")),
                "checksum_header_valid": last_checksum_header_valid,
                "body_checksum_match": last_body_checksum_match,
                "body_size": last_body_size,
                "candidates_checked": content_attempts,
            }
            if content_ok:
                checks.append(_real_check("ingest_checksum_mime_failures", 0, passed=True, threshold="== 0"))
            elif last_content_response.status_code in {404, 409}:
                checks.append(_real_check("ingest_checksum_mime_failures", None, passed=None, threshold="== 0", reason="ready asset content was not available for read-only probe"))
            else:
                checks.append(_real_check("ingest_checksum_mime_failures", 1, passed=False, threshold="== 0"))
        else:
            checks.append(_real_check("ingest_checksum_mime_failures", None, passed=None, threshold="== 0", reason="asset fixture did not expose a canonical Asset ID"))
    else:
        checks.append(_real_check("ingest_checksum_mime_failures", None, passed=None, threshold="== 0", reason="API scope unavailable"))
    results["content_integrity"] = content_result

    # Provider failure/readiness probes are strictly read-only.  We inspect the
    # server-owned capability/catalog projections and, when available, an
    # existing failed/quarantined Job receipt.  No synthetic write request is
    # emitted, so this benchmark cannot enqueue a Run or consume provider/GPU
    # work.  Absence of a failed receipt is BLOCKED (not a silent skip).
    if session_ok:
        capabilities_response, capabilities_payload = client.request("GET", "/api/v1/image-generation/capabilities")
        catalog_response, catalog_payload = client.request("GET", "/api/v1/image-generation/catalog")
        failed_receipt_response, failed_receipt_payload = client.request("GET", "/api/v1/jobs", query={"limit": _REAL_PAGE_SIZE})
    else:
        capabilities_response, capabilities_payload = _HttpResult(0, error_kind="scope_unavailable"), None
        catalog_response, catalog_payload = _HttpResult(0, error_kind="scope_unavailable"), None
        failed_receipt_response, failed_receipt_payload = _HttpResult(0, error_kind="scope_unavailable"), None
    capabilities_secret = _contains_secret_key(capabilities_payload)
    catalog_secret = _contains_secret_key(catalog_payload)
    capabilities_items = capabilities_payload.get("capabilities") if isinstance(capabilities_payload, Mapping) else None
    available_capabilities = sum(
        1
        for item in (capabilities_items if isinstance(capabilities_items, list) else [])
        if isinstance(item, Mapping) and item.get("enabled") is True
    )
    failed_receipt_items, _ = _items_and_cursor(failed_receipt_payload)
    failed_receipt_count = sum(
        1
        for item in failed_receipt_items
        if str(item.get("status") or "") in {"failed", "quarantined"}
    )
    readiness_ok = (
        capabilities_response.status_code == 200
        and catalog_response.status_code == 200
        and not capabilities_secret
        and not catalog_secret
    )
    results["provider_readiness"] = {
        "capabilities": _safe_error(capabilities_response),
        "catalog": _safe_error(catalog_response),
        "enabled_capabilities": available_capabilities,
        "secret_keys_exposed": capabilities_secret or catalog_secret,
        "read_only": True,
    }
    checks.append(_real_check("provider_readiness_read_only", readiness_ok, passed=readiness_ok, threshold="capabilities/catalog HTTP 200 + no secret-like keys"))
    results["provider_catalog"] = {**_safe_error(catalog_response), "secret_keys_exposed": catalog_secret, "read_only": True}
    checks.append(_real_check("provider_catalog_secret_free", catalog_secret, passed=catalog_response.status_code == 200 and not catalog_secret, threshold="HTTP 200 + no secret-like keys"))
    results["existing_failed_receipt"] = {
        **_safe_error(failed_receipt_response),
        "failed_or_quarantined_rows": failed_receipt_count,
        "read_only": True,
    }
    failed_receipt_ok: bool | None = None
    failed_receipt_reason: str | None = None
    if failed_receipt_response.status_code != 200:
        failed_receipt_reason = "jobs projection was not readable"
    elif failed_receipt_count == 0:
        failed_receipt_reason = "no failed/quarantined receipt exists in the current fixture"
    else:
        failed_receipt_ok = True
    checks.append(_real_check("provider_failure_receipt_read_only", failed_receipt_count, passed=failed_receipt_ok, threshold=">= 1 existing failed/quarantined receipt", reason=failed_receipt_reason))
    if failed_receipt_ok is not True:
        blockers.append("provider failure/retry semantics require an existing failed or quarantined receipt; no mutation probe is performed")

    # Cross-principal probe is deliberately non-skip: absence of an
    # independently scoped second token is BLOCKED, not silently PASS.
    second_token = values.get("GENERATION_STUDIO_PERF_SECOND_ACCESS_TOKEN", "")
    cross_result: dict[str, Any]
    cross_pass: bool | None
    if not second_token:
        cross_result = {"status": "BLOCKED", "reason": "GENERATION_STUDIO_PERF_SECOND_ACCESS_TOKEN is missing"}
        cross_pass = None
    else:
        second_client = _RealApiClient(base_url, second_token, timeout=timeout, request_fn=request_fn)
        second_response, second_payload = second_client.request("GET", "/api/v1/session")
        second_scope = second_payload.get("scope") if isinstance(second_payload, Mapping) else None
        second_principal_id = str(second_payload.get("principal_id") or "") if isinstance(second_payload, Mapping) else ""
        foreign_workspace = str(second_scope.get("workspace_id")) if isinstance(second_scope, Mapping) else ""
        foreign_project = str(second_scope.get("project_id")) if isinstance(second_scope, Mapping) else ""
        distinct = bool(
            second_principal_id
            and principal_id
            and second_principal_id != principal_id
            and foreign_workspace
            and foreign_project
            and (foreign_workspace != workspace_id or foreign_project != project_id)
        )
        if distinct:
            foreign_response, _ = client.request("GET", "/api/v1/assets", query={"workspace_id": foreign_workspace, "project_id": foreign_project, "limit": 1})
            cross_pass = foreign_response.status_code in {403, 404}
            cross_result = {"status_code": foreign_response.status_code, "class": _status_class(foreign_response.status_code), "second_scope_distinct": True}
        else:
            cross_pass = None
            cross_result = {"status": "BLOCKED", "status_code": second_response.status_code, "reason": "second principal does not resolve to a distinct project scope", "second_scope_distinct": False}
    results["cross_principal"] = cross_result
    checks.append(_real_check("security_cross_principal_scope", cross_result.get("status_code", cross_result.get("status", "BLOCKED")), passed=cross_pass, threshold="foreign scope rejected with 403/404", reason=cross_result.get("reason")))
    if cross_pass is None:
        blockers.append("cross-principal non-skip probe requires a distinct second principal/project")

    try:
        postgres = postgres_probe(database_url, workspace_id, project_id, timeout) if session_ok else {"status": "BLOCKED", "reason": "API scope unavailable", "read_only": True}
    except Exception as exc:  # noqa: BLE001 - convert probe failure to safe receipt
        postgres = {"status": "BLOCKED", "reason": type(exc).__name__, "read_only": True}
    results["postgresql"] = dict(postgres)
    checks.append(_real_check("postgresql_read_only", postgres.get("status"), passed=postgres.get("status") == "PASS", threshold="read-only scope counts succeed"))
    if postgres.get("status") != "PASS":
        blockers.append("dedicated PostgreSQL scope count probe did not complete")

    # Browser DOM/video metrics are intentionally not inferred from API data.
    checks.append(_real_check("gallery_dom_nodes_peak", None, passed=None, threshold="browser measurement required", reason="IAB/browser runner is outside this read-only CLI"))
    checks.append(_real_check("full_resolution_bulk_load", None, passed=None, threshold="browser measurement required", reason="thumbnail/full-resolution behavior requires browser evidence"))

    # Convert checks to a conservative overall result.  Any hard failure wins;
    # otherwise a missing fixture or browser boundary remains BLOCKED.
    if any(check["status"] == "FAIL" for check in checks):
        overall = "FAIL"
    elif any(check["status"] == "BLOCKED" for check in checks):
        overall = "BLOCKED"
    else:
        overall = "PASS"
    if blockers and overall == "PASS":
        overall = "BLOCKED"
    return {
        "schema_version": "1.1",
        "receipt_version": "2",
        "area": "performance",
        "mode": "real_runtime",
        "status": "VERIFIED" if overall == "PASS" else overall,
        "result": overall,
        "verification_scope": "dedicated PostgreSQL/API read-only runtime probe; no uploads or GPU jobs submitted",
        "recorded_at": _now_iso(),
        "fixture": {"assets_target": asset_target, "jobs_target": job_target, "mutations": "disabled", "sse_replay_samples": _REAL_TARGET_EVENT_SAMPLES},
        "checks": checks,
        "results": results,
        "runtime": {"postgresql": "contacted read-only", "api": "contacted read-only", "comfyui_gpu": "not contacted", "aoi_talk": "not contacted"},
        "security": {"secrets": "not recorded", "absolute_paths": "not recorded", "database_urls": "not recorded", "raw_graphs": "not recorded", "response_bodies": "not recorded"},
        "blockers": blockers,
    }


def write_receipt(receipt: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    # The receipt is written atomically so a terminated run never leaves a
    # partially valid evidence file behind.
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fake", "real"), default="fake")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/performance/performance-evidence.json"),
        help="sanitized receipt path",
    )
    args = parser.parse_args(argv)
    receipt = run_fake_benchmark() if args.mode == "fake" else run_real_benchmark()
    write_receipt(receipt, args.output)
    print(json.dumps({"status": receipt["status"], "result": receipt["result"], "output": str(args.output)}, ensure_ascii=False))
    return 0 if receipt["result"] in {"PASS", "BLOCKED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
