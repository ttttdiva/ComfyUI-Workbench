"""PostgreSQL durable queue repository.

The fake queue is used for deterministic unit evidence, while this repository
contains the production row-lock/transaction boundary.  It intentionally does
not provide a SQLite implementation.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from copy import deepcopy
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, TypeVar

from sqlalchemy import and_, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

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
    RunSnapshot,
    RunStatus,
    ScopeContext,
    ScopeViolation,
    body_digest,
    event_cursor,
    normalize_creation_artifact_pin,
    opaque_id,
    parse_event_cursor,
    runtime_artifact_document,
    validate_previs_video_manifest,
    validate_previs_video_request,
)
from .models import (
    Asset,
    IdempotencyKey,
    OutboxEvent,
    Project,
    ProjectCreateIdempotency,
    ProjectMembership,
    Run,
    RunAttempt,
    RunEvent,
    RunLease,
    WorkflowDefinition,
    WorkflowVersion,
    Workspace,
    WorkspaceMembership,
)
from .models import (
    ExecutionManifest as ExecutionManifestRow,
)
from .models import (
    Output as OutputRow,
)
from .models import (
    OutputVersion as OutputVersionRow,
)
from .provider_lifecycle import (
    assert_previs_result_resumable,
    is_bfl_image_run,
    uses_provider_lifecycle,
    validated_provider_receipt,
)
from .security import reject_secret_or_path
from .queue import _reject_turbo_output_fields, _validate_turbo_execution_receipt

T = TypeVar("T")

_PROJECT_CREATE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")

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

_REMOTE_VIDEO_RECONCILE_STATES = frozenset(
    {"submitting", "queued", "submitted", "processing", "succeeded", "failed", "cancelled"}
)
_REMOTE_VIDEO_TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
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
    # Keep direct PostgreSQL retry semantics aligned with the browser transport
    # and worker.  The provider module is optional during legacy rollout.
    from .browser_image_provider import _SAFE_FAILURE_CODES as _BROWSER_SAFE_FAILURE_CODES
except ModuleNotFoundError:  # pragma: no cover - legacy wheel without browser lane
    _BROWSER_SAFE_FAILURE_CODES = frozenset()
_BROWSER_RECONCILIATION_REASONS = frozenset(
    {*_BROWSER_SAFE_FAILURE_CODES, "remote_generation_uncertain"}
)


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
        # The worker recomputes the full provider request digest before using
        # the cache. A validated cache is the only override for uncertainty.
        return False
    if disposition == "uncertain":
        return True
    if disposition == "safe_pre_submit":
        # A missing/pre-submit journal cannot erase durable Run evidence that
        # this row was quarantined after a possible external submission.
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

    The helper receives only the durable Run identity and exact provider/model
    pair. It owns the trusted journal root and output integrity checks; worker
    execution still repeats full request-digest validation before replay.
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


def _project_create_key(value: str) -> str:
    """Validate the durable project-create idempotency key."""

    if not isinstance(value, str) or _PROJECT_CREATE_KEY_RE.fullmatch(value) is None:
        raise ValueError("project create idempotency key is invalid")
    return value


def _project_create_id(scope: ScopeContext, key: str) -> str:
    """Derive a stable opaque project id for a scoped create request.

    The digest is not the sole idempotency receipt (that is persisted in
    ``ProjectCreateIdempotency``), but gives concurrent response-loss retries
    the same target row before the receipt insert is visible to another
    transaction.
    """

    material = f"project-create\0{scope.principal_id}\0{scope.workspace_id}\0{key}".encode("utf-8")
    return f"prj_{hashlib.sha256(material).hexdigest()[:32]}"


def _utc(value: datetime) -> datetime:
    """Normalize driver-returned timestamps before lease comparisons.

    PostgreSQL returns timezone-aware values for the production columns, while
    the lightweight SQLAlchemy restart double used by contract tests can return
    the same UTC value without ``tzinfo``.  Treat a naive persisted value as UTC
    rather than allowing the comparison itself to bypass fencing.
    """

    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class PostgresRunRepository:
    """Durable Run/lease/idempotency operations for a PostgreSQL session."""

    def __init__(self, session: AsyncSession, lease_seconds: int = 30):
        self.session = session
        self.lease_seconds = lease_seconds

    def _emit(self, run: Run, event_type: str, payload: dict[str, Any] | None = None) -> None:
        payload = payload or {}
        self.session.add(RunEvent(id=opaque_id("evt"), run_id=run.id, workspace_id=run.workspace_id, project_id=run.project_id, event_type=event_type, status=run.status, payload_json=payload))
        self.session.add(OutboxEvent(id=opaque_id("evt"), aggregate_type="run", aggregate_id=run.id, workspace_id=run.workspace_id, project_id=run.project_id, event_type=event_type, payload_json=payload))

    @staticmethod
    def _touch_run(run: Run) -> None:
        """Keep ``updated_at`` materialized for async snapshot projection.

        ``Run.updated_at`` uses a PostgreSQL ``onupdate`` expression.  After
        an UPDATE+flush SQLAlchemy can expire that attribute; projecting the
        ORM object immediately afterward would then try implicit async I/O and
        raise ``MissingGreenlet``.  Writing the UTC timestamp explicitly keeps
        the value available to the same transaction and remains equivalent to
        the server-side audit timestamp.
        """

        run.updated_at = datetime.now(timezone.utc)

    @staticmethod
    def _scope_filter(scope: ScopeContext):
        conditions = [Run.workspace_id == scope.workspace_id]
        if scope.project_id is not None:
            conditions.append(Run.project_id == scope.project_id)
        return conditions

    @staticmethod
    def _check_principal(scope: ScopeContext, run: Run, write: bool = False) -> None:
        if scope.workspace_id != run.workspace_id or (scope.project_id is not None and scope.project_id != run.project_id):
            raise ScopeViolation("run outside scope")
        if run.principal_id != scope.principal_id and scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            raise ScopeViolation("run outside principal scope")
        if write and not scope.can_write() and scope.role != MembershipRole.WORKER:
            raise ScopeViolation("write permission required")

    async def create_run(self, scope: ScopeContext, request: dict[str, Any], idempotency_key: str) -> RunSnapshot:
        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("project write scope required")
        if not isinstance(idempotency_key, str) or not 8 <= len(idempotency_key) <= 256 or not all(char.isalnum() or char in "._:-" for char in idempotency_key):
            raise ValueError("invalid idempotency key")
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
        reject_secret_or_path(normalized_request, "run_request")
        request = normalized_request
        if request.get("purpose") == "video_previs" or "previs_video" in request:
            validate_previs_video_request(request)
        digest = body_digest(request)
        existing = await self.session.scalar(
            select(IdempotencyKey).where(
                IdempotencyKey.principal_id == scope.principal_id,
                IdempotencyKey.workspace_id == scope.workspace_id,
                IdempotencyKey.project_id == scope.project_id,
                IdempotencyKey.key == idempotency_key,
            ).with_for_update()
        )
        if existing:
            if existing.request_digest != digest:
                raise IdempotencyConflict("idempotency key was reused with a different request")
            run = await self.session.get(Run, existing.response_json.get("run_id"))
            if run is None:
                raise IntegrityError("idempotency response points to missing run", {}, None)
            return self._to_snapshot(run)
        reject_retired_inpaint_request(request)
        run_id = opaque_id("run")
        idem_id = opaque_id("idem")
        idem = IdempotencyKey(
            id=idem_id,
            principal_id=scope.principal_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            key=idempotency_key,
            request_digest=digest,
            response_json={"run_id": run_id},
        )
        run = Run(
            id=run_id,
            principal_id=scope.principal_id,
            idempotency_key=idempotency_key,
            request_digest=digest,
            request_json=dict(request),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status=RunStatus.QUEUED.value,
            idempotency_id=idem_id,
        )
        self.session.add_all([idem, run])
        self.session.add(OutboxEvent(id=opaque_id("evt"), aggregate_type="run", aggregate_id=run_id, event_type="run.queued", workspace_id=scope.workspace_id, project_id=scope.project_id, payload_json={"status": "queued"}))
        try:
            await self.session.flush()
        except IntegrityError as exc:
            # A unique-key race is expected under concurrent requests.  Roll
            # back the losing transaction, re-read the canonical row, and
            # return it only when the request digest matches exactly.
            await self.session.rollback()
            winner = await self.session.scalar(
                select(IdempotencyKey).where(
                    IdempotencyKey.principal_id == scope.principal_id,
                    IdempotencyKey.workspace_id == scope.workspace_id,
                    IdempotencyKey.project_id == scope.project_id,
                    IdempotencyKey.key == idempotency_key,
                )
            )
            if winner is not None:
                if winner.request_digest != digest:
                    raise IdempotencyConflict("idempotency key was reused with a different request") from exc
                run = await self.session.get(Run, winner.response_json.get("run_id"))
                if run is not None:
                    return self._to_snapshot(run)
            raise
        return self._to_snapshot(run)

    async def get_run_by_idempotency(self, scope: ScopeContext, idempotency_key: str) -> RunSnapshot | None:
        """Find one authorized scoped Run for restart reconciliation.

        The durable idempotency key is unique per principal/project, while
        the normal ``GET /jobs/{run_id}`` path lets owner/admin/worker scopes
        read other principals' Runs.  Resolve only rows in the current
        workspace/project, apply that same ACL, and reject an ambiguous key
        rather than selecting an arbitrary principal's row.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        rows = (
            await self.session.scalars(
                select(IdempotencyKey).where(
                    IdempotencyKey.workspace_id == scope.workspace_id,
                    IdempotencyKey.project_id == scope.project_id,
                    IdempotencyKey.key == idempotency_key,
                )
            )
        ).all()
        authorized: list[RunSnapshot] = []
        for row in rows:
            run = await self.session.get(Run, row.response_json.get("run_id"))
            if run is None:
                continue
            try:
                self._check_principal(scope, run)
            except ScopeViolation:
                continue
            authorized.append(self._to_snapshot(run))
        if len(authorized) != 1:
            return None
        return authorized[0]

    async def create_asset(self, scope: ScopeContext, metadata: dict[str, Any]) -> str:
        """Persist CAS metadata in the same PostgreSQL scope as the run queue."""

        if scope.project_id is None or (not scope.can_write() and scope.role != MembershipRole.WORKER):
            raise ScopeViolation("project write scope required")
        asset_metadata = AssetMetadata.model_validate(metadata)
        if asset_metadata.workspace_id != scope.workspace_id or asset_metadata.project_id != scope.project_id:
            raise ScopeViolation("asset metadata is outside current scope")
        existing = await self.session.scalar(
            select(Asset).where(
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
                Asset.checksum == asset_metadata.checksum,
            ).with_for_update()
        )
        if existing is not None:
            dimensions_updated = False
            if existing.width is None and asset_metadata.width is not None:
                existing.width = asset_metadata.width
                dimensions_updated = True
            if existing.height is None and asset_metadata.height is not None:
                existing.height = asset_metadata.height
                dimensions_updated = True
            if dimensions_updated:
                await self.session.flush()
            return existing.id
        metadata_json = dict(asset_metadata.metadata)
        if asset_metadata.label is not None:
            # ``metadata_json`` is the existing mutable metadata envelope for
            # Assets.  Keep the human-facing Library name there so renaming
            # never changes the immutable checksum/CAS object.
            metadata_json["label"] = asset_metadata.label
        asset = Asset(
            id=asset_metadata.asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            checksum=asset_metadata.checksum,
            mime_type=asset_metadata.mime_type,
            byte_size=asset_metadata.byte_size,
            width=asset_metadata.width,
            height=asset_metadata.height,
            duration_ms=asset_metadata.duration_ms,
            storage_key=asset_metadata.storage_key,
            state=asset_metadata.state.value,
            source=asset_metadata.source,
            metadata_json=metadata_json,
            provenance_json={key: str(value) for key, value in asset_metadata.provenance.items()},
        )
        try:
            # A savepoint keeps a concurrent checksum race from rolling back
            # the surrounding run/manifest transaction.
            async with self.session.begin_nested():
                self.session.add(asset)
                await self.session.flush()
        except IntegrityError:
            winner = await self.session.scalar(
                select(Asset).where(
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                    Asset.checksum == asset_metadata.checksum,
                ).with_for_update()
            )
            if winner is not None:
                dimensions_updated = False
                if winner.width is None and asset_metadata.width is not None:
                    winner.width = asset_metadata.width
                    dimensions_updated = True
                if winner.height is None and asset_metadata.height is not None:
                    winner.height = asset_metadata.height
                    dimensions_updated = True
                if dimensions_updated:
                    await self.session.flush()
                return winner.id
            raise
        return asset.id

    async def rename_asset(self, scope: ScopeContext, asset_id: str, label: str) -> AssetMetadata | None:
        """Rename one scoped Asset while preserving checksum/CAS identity."""

        if scope.project_id is None or (not scope.can_write() and scope.role != MembershipRole.WORKER):
            raise ScopeViolation("project write scope required")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            return None
        normalized = str(label).strip() if isinstance(label, str) else ""
        if not normalized or len(normalized) > 160 or any(ord(char) < 0x20 for char in normalized) or "\x00" in normalized:
            raise ValueError("asset label must be a non-empty safe string")
        reject_secret_or_path(normalized, "asset.label")
        existing = await self.session.scalar(
            select(Asset).where(
                Asset.id == asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            ).with_for_update()
        )
        if existing is None:
            return None
        metadata = dict(existing.metadata_json or {}) if isinstance(existing.metadata_json, Mapping) else {}
        metadata["label"] = normalized
        existing.metadata_json = metadata
        await self.session.flush()
        return AssetMetadata(
            asset_id=existing.id,
            workspace_id=existing.workspace_id,
            project_id=existing.project_id,
            checksum=existing.checksum,
            mime_type=existing.mime_type,
            byte_size=existing.byte_size,
            width=existing.width,
            height=existing.height,
            duration_ms=existing.duration_ms,
            storage_key=existing.storage_key,
            state=existing.state,
            source=existing.source,
            label=normalized,
            metadata=metadata,
            provenance=existing.provenance_json or {},
        )

    async def list_asset_checksums(self, scope: ScopeContext | None = None) -> set[str]:
        """Return CAS references for maintenance reconciliation only.

        This method is deliberately not exposed as a user-facing asset list:
        the worker invokes it inside its trusted maintenance transaction to
        prevent an orphan reconciler from deleting an object still referenced
        by any durable Asset row.
        """

        stmt = select(Asset.checksum)
        if scope is not None:
            stmt = stmt.where(Asset.workspace_id == scope.workspace_id)
            if scope.project_id is not None:
                stmt = stmt.where(Asset.project_id == scope.project_id)
        rows = await self.session.scalars(stmt)
        return {str(value) for value in rows if isinstance(value, str)}
    async def list_drawing_plan_checksums(self, scope: ScopeContext | None = None) -> set[str]:
        """Return drawing-plan CAS references for maintenance reconciliation only.

        This method is deliberately not exposed as a user-facing list: the
        worker invokes it inside its trusted maintenance transaction to
        prevent an orphan reconciler from deleting a drawing-plan payload
        still referenced by any durable Sequence provenance.  Drawing-plan
        payloads are content-addressed CAS objects whose only durable
        reference is the ``drawing_plan`` / ``drawing_plan_source``
        envelope in Sequence provenance (kept in canvas revisions), so
        they never appear in Asset rows.  Without this set the worker
        would eventually treat a long-unread manuscript as an orphan.

        Only checksums are returned: no payload bytes, storage paths, or
        manuscript text leave the database.  ``scope`` is accepted for
        symmetry with :meth:`list_asset_checksums`; the worker passes
        ``None`` because the CAS root is shared across scopes and a
        per-scope snapshot would prune another scope's manuscripts.
        """

        from .drawing_plan_retention import collect_drawing_plan_checksums

        sql = """
            SELECT jsonb_path_query(
                graph_json,
                '$.nodes[*].payload.generation_sequence.provenance'
            )
            FROM canvas_revisions
            WHERE graph_json IS NOT NULL
        """
        params: dict[str, Any] = {}
        if scope is not None:
            # asyncpg cannot infer the type of a NULL-bound parameter,
            # so build the filter conditionally like list_asset_checksums.
            sql += " AND workspace_id = :workspace_id"
            params = {"workspace_id": scope.workspace_id}
            if scope.project_id is not None:
                sql += " AND project_id = :project_id"
                params["project_id"] = scope.project_id
        rows = await self.session.execute(text(sql), params)
        provenances = [row[0] for row in rows]
        return collect_drawing_plan_checksums(provenances)

    async def resolve_asset_metadata(self, scope: ScopeContext, asset_id: str) -> AssetMetadata:
        """Resolve one immutable, ready image Asset for the trusted worker."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        row = await self.session.scalar(
            select(Asset).where(
                Asset.id == asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            )
        )
        if row is None:
            raise ScopeViolation("asset not found")
        if row.state != "ready" or not str(row.mime_type).lower().startswith("image/"):
            raise AssetMediaMismatch("image generation inputs must be ready image assets")
        return AssetMetadata(
            asset_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            checksum=row.checksum,
            mime_type=row.mime_type,
            byte_size=row.byte_size,
            width=row.width,
            height=row.height,
            duration_ms=row.duration_ms,
            storage_key=row.storage_key,
            state=row.state,
            source=row.source,
            label=(row.metadata_json or {}).get("label") if isinstance(row.metadata_json, Mapping) else None,
            metadata=row.metadata_json or {},
            provenance=row.provenance_json or {},
        )

    async def resolve_output_version_source(
        self,
        scope: ScopeContext,
        output_version_id: str,
    ) -> dict[str, Any]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")

        version = await self.session.scalar(
            select(OutputVersionRow).where(
                OutputVersionRow.id == output_version_id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
            )
        )
        if version is None:
            raise ScopeViolation("source output version not found")

        output = await self.session.scalar(
            select(OutputRow).where(
                OutputRow.id == version.output_id,
                OutputRow.workspace_id == scope.workspace_id,
                OutputRow.project_id == scope.project_id,
            )
        )
        if output is None:
            raise ScopeViolation("source output not found")

        asset = await self.session.scalar(
            select(Asset).where(
                Asset.id == version.asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            )
        )
        if asset is None:
            raise ScopeViolation("source asset not found")

        if (
            asset.state != "ready"
            or not str(asset.mime_type).lower().startswith("image/")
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
            raise ValueError("Body Repair source must be a ready image output")

        return {
            "output_version_id": version.id,
            "output_id": output.id,
            "asset_id": asset.id,
            "checksum": asset.checksum,
            "width": asset.width,
            "height": asset.height,
        }

    async def set_output_versions_hidden(self, scope: ScopeContext, output_version_ids: list[str], hidden: bool) -> list[str]:
        """Hide/restore Outputs in Library and History without deleting bytes.

        Uses the existing ``outputs.deleted_at`` soft marker.  Assets, CAS
        objects, OutputVersions, Runs and lineage stay intact and restorable.
        Returns every OutputVersion id of the affected Outputs.
        """

        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("project write scope is required")
        ids = sorted({str(value) for value in output_version_ids})
        if not ids:
            return []
        versions = list(await self.session.scalars(
            select(OutputVersionRow).where(
                OutputVersionRow.id.in_(ids),
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
            )
        ))
        if len(versions) != len(ids):
            raise ScopeViolation("output version not found")
        output_ids = sorted({version.output_id for version in versions})
        await self.session.execute(
            update(OutputRow)
            .where(OutputRow.id.in_(output_ids), OutputRow.workspace_id == scope.workspace_id, OutputRow.project_id == scope.project_id)
            .values(deleted_at=func.now() if hidden else None)
        )
        affected = await self.session.scalars(
            select(OutputVersionRow.id).where(
                OutputVersionRow.output_id.in_(output_ids),
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
            )
        )
        return sorted(affected)

    async def list_hidden_output_versions(self, scope: ScopeContext) -> list[str]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        rows = await self.session.scalars(
            select(OutputVersionRow.id)
            .join(OutputRow, OutputRow.id == OutputVersionRow.output_id)
            .where(
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
                OutputRow.deleted_at.is_not(None),
            )
            .limit(10_000)
        )
        return sorted(rows)

    async def resolve_output_version_reference(
        self,
        scope: ScopeContext,
        output_version_id: str,
        *,
        expected_checksum: str | None = None,
        expected_media: str | None = None,
    ) -> dict[str, Any]:
        """Validate a ready scoped OutputVersion for reference actions.

        This generic resolver intentionally returns IDs/checksum/media only;
        storage keys and paths never cross the API boundary.  Existing Body
        Repair callers continue using ``resolve_output_version_source`` with
        its stricter image/dimension checks.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        version = await self.session.scalar(
            select(OutputVersionRow).where(
                OutputVersionRow.id == output_version_id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
            )
        )
        if version is None:
            raise ScopeViolation("source output version not found")
        asset = await self.session.scalar(
            select(Asset).where(
                Asset.id == version.asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            )
        )
        if asset is None:
            raise ScopeViolation("source output asset not found")
        if asset.state != "ready":
            raise ValueError("source output asset is not ready")
        if expected_checksum is not None and str(version.checksum) != expected_checksum:
            raise ValueError("source output version checksum mismatch")
        if str(version.checksum) != str(asset.checksum):
            raise ValueError("source output version checksum is invalid")
        mime_type = str(asset.mime_type or "").lower()
        media = "image" if mime_type.startswith("image/") else "video" if mime_type.startswith("video/") else "audio" if mime_type.startswith("audio/") else None
        if media is None or (expected_media is not None and media != expected_media):
            raise ValueError("source output media is unsupported")
        return {
            "output_version_id": version.id,
            "output_id": version.output_id,
            "asset_id": asset.id,
            "checksum": asset.checksum,
            "mime_type": mime_type,
            "media": media,
            "run_id": version.run_id,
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
        binding = await self.resolve_output_version_generation_result(
            scope, output_version_id, expected_run_id=expected_run_id,
            expected_asset_id=expected_asset_id, expected_checksum=expected_checksum,
        )
        from .image_provider import provider_reported_output_seed
        return provider_reported_output_seed(binding)

    async def resolve_output_version_generation_result(
        self, scope: ScopeContext, output_version_id: str, *, expected_run_id: str,
        expected_asset_id: str, expected_checksum: str,
    ) -> dict[str, Any]:
        """Run/Asset/checksumとimmutable manifestを照合した内部用の出力根拠。"""
        source = await self.resolve_output_version_reference(
            scope, output_version_id, expected_checksum=expected_checksum, expected_media="image",
        )
        if source["run_id"] != expected_run_id or source["asset_id"] != expected_asset_id:
            raise ScopeViolation("generation result is outside the expected Run/output binding")
        version = await self.session.scalar(
            select(OutputVersionRow).where(
                OutputVersionRow.id == output_version_id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
                OutputVersionRow.run_id == expected_run_id,
                OutputVersionRow.asset_id == expected_asset_id,
                OutputVersionRow.checksum == expected_checksum,
            )
        )
        if version is None:
            raise ScopeViolation("generation output version not found")
        manifest = await self.session.scalar(select(ExecutionManifestRow).where(
            ExecutionManifestRow.id == version.manifest_id,
            ExecutionManifestRow.run_id == expected_run_id,
            ExecutionManifestRow.workspace_id == scope.workspace_id,
            ExecutionManifestRow.project_id == scope.project_id,
        ))
        return {
            "generation_result": (version.provenance_json or {}).get("generation_result", {}),
            "executor_kind": manifest.executor_kind if manifest is not None and manifest.immutable else None,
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
        """Return structured provenance only after the full output binding matches.

        Asset provenance is content-addressed and can be shared by unrelated
        Runs.  History postprocess facts therefore come from the immutable
        OutputVersion row, with its Output, Manifest, Asset, Run, scope, and
        checksum links checked together.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        version = await self.session.scalar(
            select(OutputVersionRow).where(
                OutputVersionRow.id == output_version_id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
                OutputVersionRow.run_id == expected_run_id,
                OutputVersionRow.manifest_id == expected_manifest_id,
                OutputVersionRow.asset_id == expected_asset_id,
                OutputVersionRow.checksum == expected_checksum,
                OutputVersionRow.immutable.is_(True),
            )
        )
        if version is None:
            raise ScopeViolation("generation output version binding is unavailable")
        output = await self.session.scalar(
            select(OutputRow).where(
                OutputRow.id == version.output_id,
                OutputRow.workspace_id == scope.workspace_id,
                OutputRow.project_id == scope.project_id,
                OutputRow.run_id == expected_run_id,
                OutputRow.manifest_id == expected_manifest_id,
                OutputRow.asset_id == expected_asset_id,
                OutputRow.checksum == expected_checksum,
            )
        )
        if output is None:
            raise ScopeViolation("generation output lineage is unavailable")
        manifest = await self.session.scalar(
            select(ExecutionManifestRow).where(
                ExecutionManifestRow.id == expected_manifest_id,
                ExecutionManifestRow.run_id == expected_run_id,
                ExecutionManifestRow.workspace_id == scope.workspace_id,
                ExecutionManifestRow.project_id == scope.project_id,
                ExecutionManifestRow.immutable.is_(True),
            )
        )
        if manifest is None:
            raise ScopeViolation("generation manifest binding is unavailable")
        asset = await self.session.scalar(
            select(Asset).where(
                Asset.id == expected_asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
                Asset.checksum == expected_checksum,
            )
        )
        if asset is None or asset.state != "ready" or not str(asset.mime_type or "").lower().startswith("image/"):
            raise ValueError("generation output asset binding is invalid")
        return {
            "output_version_id": version.id,
            "output_id": output.id,
            "run_id": expected_run_id,
            "manifest_id": expected_manifest_id,
            "asset_id": expected_asset_id,
            "checksum": expected_checksum,
            "provenance": dict(version.provenance_json or {}),
        }

    async def resolve_output_version_parent(
        self,
        scope: ScopeContext,
        output_version_id: str,
    ) -> dict[str, Any] | None:
        """Resolve the immutable parent output for a derived OutputVersion."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        version = await self.session.scalar(
            select(OutputVersionRow).where(
                OutputVersionRow.id == output_version_id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
            )
        )
        if version is None:
            raise ScopeViolation("source output version not found")
        output = await self.session.scalar(
            select(OutputRow).where(
                OutputRow.id == version.output_id,
                OutputRow.workspace_id == scope.workspace_id,
                OutputRow.project_id == scope.project_id,
            )
        )
        if output is None or output.source_output_id is None:
            return None
        parent_version = await self.session.scalar(
            select(OutputVersionRow)
            .where(
                OutputVersionRow.output_id == output.source_output_id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
            )
            .order_by(OutputVersionRow.version.desc())
            .limit(1)
        )
        if parent_version is None:
            return None
        asset = await self.session.scalar(
            select(Asset).where(
                Asset.id == parent_version.asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            )
        )
        if asset is None or asset.state != "ready" or not str(asset.mime_type).lower().startswith("image/"):
            return None
        return {
            "output_version_id": parent_version.id,
            "output_id": parent_version.output_id,
            "asset_id": asset.id,
            "checksum": asset.checksum,
            "mime_type": str(asset.mime_type).lower(),
            "media": "image",
            "run_id": parent_version.run_id,
        }

    async def resolve_output_version_parents(self, scope: ScopeContext, output_version_ids: list[str]) -> dict[str, str]:
        """既存Output親系譜をscope内で一括投影する。"""
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        ids = list(dict.fromkeys(output_version_ids))[:200]
        if not ids:
            return {}
        rows = (await self.session.execute(
            select(OutputVersionRow.id, OutputRow.source_output_id)
            .join(OutputRow, OutputRow.id == OutputVersionRow.output_id)
            .where(OutputVersionRow.id.in_(ids), OutputVersionRow.workspace_id == scope.workspace_id,
                   OutputVersionRow.project_id == scope.project_id, OutputRow.workspace_id == scope.workspace_id,
                   OutputRow.project_id == scope.project_id, OutputRow.source_output_id.is_not(None))
        )).all()
        parent_ids = list({row[1] for row in rows if row[1]})
        if not parent_ids:
            return {}
        parents = (await self.session.execute(
            select(OutputVersionRow.output_id, OutputVersionRow.id)
            .join(Asset, Asset.id == OutputVersionRow.asset_id)
            .where(OutputVersionRow.output_id.in_(parent_ids), OutputVersionRow.workspace_id == scope.workspace_id,
                   OutputVersionRow.project_id == scope.project_id, Asset.workspace_id == scope.workspace_id,
                   Asset.project_id == scope.project_id, Asset.state == "ready", Asset.mime_type.like("image/%"))
            .order_by(OutputVersionRow.version.desc())
        )).all()
        latest: dict[str, str] = {}
        for output_id, version_id in parents:
            latest.setdefault(str(output_id), str(version_id))
        return {str(child_id): latest[str(parent_id)] for child_id, parent_id in rows if str(parent_id) in latest}

    async def resolve_h3_media_metadata(
        self,
        scope: ScopeContext,
        *,
        source_type: str,
        source_id: str,
        expected_checksum: str | None = None,
    ) -> AssetMetadata:
        """Resolve one scoped ready image/video/audio Asset for H3 execution."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if source_type not in {"asset", "output_version"}:
            raise ValueError("H3 media source type is invalid")

        def _accept_mime(mime: str) -> bool:
            lowered = str(mime or "").lower()
            return lowered.startswith(("image/", "video/", "audio/"))

        asset_id = source_id
        if source_type == "output_version":
            output_row = await self.session.scalar(
                select(OutputVersionRow).where(
                    OutputVersionRow.id == source_id,
                    OutputVersionRow.workspace_id == scope.workspace_id,
                    OutputVersionRow.project_id == scope.project_id,
                )
            )
            if output_row is None:
                raise ScopeViolation("H3 output version not found")
            if expected_checksum and str(output_row.checksum) != expected_checksum:
                raise ValueError("H3 output version checksum mismatch")
            asset_id = output_row.asset_id

        row = await self.session.scalar(
            select(Asset).where(
                Asset.id == asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            )
        )
        if row is None:
            raise ScopeViolation("H3 media asset not found")
        if row.state != "ready" or not _accept_mime(row.mime_type):
            raise ValueError("H3 media inputs must be ready image/video/audio assets")
        if source_type == "asset" and expected_checksum and str(row.checksum) != expected_checksum:
            raise ValueError("H3 asset checksum mismatch")
        return AssetMetadata(
            asset_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            checksum=row.checksum,
            mime_type=row.mime_type,
            byte_size=row.byte_size,
            width=row.width,
            height=row.height,
            duration_ms=row.duration_ms,
            storage_key=row.storage_key,
            state=row.state,
            source=row.source,
            label=(row.metadata_json or {}).get("label") if isinstance(row.metadata_json, Mapping) else None,
            metadata=row.metadata_json or {},
            provenance=row.provenance_json or {},
        )

    async def _ensure_workflow_refs(self, scope: ScopeContext, manifest: ExecutionManifest) -> None:
        """Resolve verified workflow registry rows before inserting a manifest.

        Production execution is never allowed to manufacture a workflow or
        compiled graph row. Registry publication and capability
        verification happen before queueing; this method only resolves those
        rows inside the ingest transaction and rejects missing/cross-scope
        references without leaking provider details.
        """

        if manifest.executor_kind in {"remote_image", "remote_video", "local_media", "local_image_tool"}:
            # Remote providers, local CPU media transforms, and local image tools
            # deliberately have no workflow registry rows. Their typed manifest
            # is authoritative.
            return
        definition = await self.session.scalar(
            select(WorkflowDefinition).where(
                WorkflowDefinition.id == manifest.workflow_definition_id,
                WorkflowDefinition.workspace_id == scope.workspace_id,
                WorkflowDefinition.project_id == scope.project_id,
            ).with_for_update()
        )
        if definition is None:
            other_definition = await self.session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == manifest.workflow_definition_id))
            if other_definition is not None:
                raise ScopeViolation("workflow definition is outside current scope")
            raise ScopeViolation("verified workflow definition is not registered")

        version = await self.session.scalar(
            select(WorkflowVersion).where(
                WorkflowVersion.id == manifest.workflow_version_id,
                WorkflowVersion.workspace_id == scope.workspace_id,
                WorkflowVersion.project_id == scope.project_id,
            ).with_for_update()
        )
        if version is None:
            other_version = await self.session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == manifest.workflow_version_id))
            if other_version is not None:
                raise ScopeViolation("workflow version is outside current scope")
            raise ScopeViolation("verified workflow version is not registered")
        elif version.definition_id != definition.id:
            raise ScopeViolation("workflow version does not belong to manifest definition")

        # An execution is pinned to its immutable version, which can differ
        # from the definition's currently active version.  Initial runtime
        # proofs also execute before their candidate is activated.  Ingest
        # must never promote or reject a version based on that mutable pointer;
        # the Registry execution gate validates the pin before submission.

    async def ingest_output(
        self,
        scope: ScopeContext,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        manifest: ExecutionManifest,
        asset_metadata: dict[str, Any],
    ) -> RunSnapshot:
        """Atomically bind CAS metadata, manifest, output and run completion.

        Physical CAS publication happens before this method.  All durable
        rows below share one PostgreSQL transaction; a failure rolls them back,
        leaving the run in ``output_pending`` for the caller to quarantine and
        retry.  Existing rows are reused by run/checksum so a duplicate ingest
        is idempotent.
        """

        if manifest.run_id != run_id or manifest.scope.workspace_id != scope.workspace_id or manifest.scope.project_id != scope.project_id:
            raise ScopeViolation("execution manifest is outside current scope")
        canonical_manifest = manifest.model_dump(mode="json")
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        validate_previs_video_manifest(run, manifest)
        if (run.request_json or {}).get("purpose") == "h3_refmod":
            raise InvalidTransition("RefMod Runはmedia成果物として取り込めません。")
        existing_manifest = await self.session.scalar(
            select(ExecutionManifestRow).where(
                ExecutionManifestRow.workspace_id == scope.workspace_id,
                ExecutionManifestRow.project_id == scope.project_id,
                ExecutionManifestRow.run_id == run.id,
            ).with_for_update()
        )
        if existing_manifest is not None and existing_manifest.manifest_json != canonical_manifest:
            raise IdempotencyConflict("execution manifest is immutable and does not match the canonical request")
        if run.status == RunStatus.SUCCEEDED.value and run.output_version_id:
            return self._to_snapshot(run)
        if run.status != RunStatus.OUTPUT_PENDING.value:
            raise InvalidTransition(f"cannot ingest output from {run.status}")
        # cancel と公開を同じ Run の FOR UPDATE lock で直列化する。
        # Local image tools/video previs already used this boundary.  Normal
        # image generation and Body Repair must use it as well: a cancel that
        # wins the row lock cannot leave a CAS/OutputVersion behind, while an
        # ingest that acquires the lock first still commits its success.
        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        purpose = request_json.get("purpose") or manifest.purpose
        output_kind = request_json.get("output_kind")
        image_cancel_gate = (
            purpose in {"image_generation", "body_repair"}
            and (output_kind == "image" or manifest.purpose in {"image_generation", "body_repair"})
        )
        if (
            request_json.get("executor_kind") == "local_image_tool"
            or purpose == "video_previs"
            or image_cancel_gate
        ) and run.cancel_requested:
            return await self.cancel_with_lease(scope, run_id, worker_id, fencing_token)

        # 1. CAS metadata/Asset (checksum-deduplicated within the scope).
        # Video workers may include a separately published poster object.  It
        # is persisted in the same transaction below; this transport-only key
        # must never be fed to ``AssetMetadata`` for the primary video row.
        poster_asset_metadata = asset_metadata.pop("poster_asset", None)
        if poster_asset_metadata is not None and not isinstance(poster_asset_metadata, Mapping):
            raise ValueError("poster asset metadata is invalid")
        raw_related_assets = asset_metadata.pop("related_assets", ())
        raw_output_provenance = asset_metadata.pop("output_provenance", {})
        if not isinstance(raw_related_assets, (list, tuple)):
            raise ValueError("related asset metadata is invalid")
        if not isinstance(raw_output_provenance, Mapping):
            raise ValueError("output provenance is invalid")
        reject_secret_or_path(raw_output_provenance, "output_provenance")
        if len(raw_related_assets) > 8:
            raise ValueError("too many related assets")

        canonical_related: list[dict[str, str]] = []
        for raw_related in raw_related_assets:
            if not isinstance(raw_related, Mapping):
                raise ValueError("related asset metadata is invalid")
            related_payload = dict(raw_related)
            role = related_payload.pop("role", None)
            related_payload.pop("ordinal", None)
            if not isinstance(role, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", role):
                raise ValueError("related asset role is invalid")
            related_id = await self.create_asset(scope, related_payload)
            related = await self.session.scalar(
                select(Asset).where(
                    Asset.id == related_id,
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                ).with_for_update()
            )
            if related is None:
                raise ScopeViolation("related asset metadata is outside current scope")
            canonical_related.append(
                {
                    "role": role,
                    "asset_id": related.id,
                    "checksum": related.checksum,
                    "mime_type": related.mime_type,
                }
            )

        asset_id = await self.create_asset(scope, asset_metadata)
        asset = await self.session.scalar(
            select(Asset).where(
                Asset.id == asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            ).with_for_update()
        )
        if asset is None:
            raise ScopeViolation("asset metadata is outside current scope")

        poster_asset_id: str | None = None
        if poster_asset_metadata is not None:
            poster_asset_id = await self.create_asset(scope, dict(poster_asset_metadata))
            poster_asset = await self.session.scalar(
                select(Asset).where(
                    Asset.id == poster_asset_id,
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                ).with_for_update()
            )
            if poster_asset is None:
                raise ScopeViolation("poster asset metadata is outside current scope")
            # ``ingest_video_output`` initially carries the transient CAS
            # poster identity.  Rewrite the primary Asset metadata to the
            # canonical deduplicated row that survives API reloads.
            metadata_json = dict(asset.metadata_json or {})
            metadata_json["poster_asset_id"] = poster_asset.id
            metadata_json["poster_storage_key"] = poster_asset.storage_key
            asset.metadata_json = metadata_json
            await self.session.flush()

        # 2. Immutable execution manifest.  Only Comfy runs resolve workflow
        # registry refs; remote image runs use server-owned provider/model IDs.
        await self._ensure_workflow_refs(scope, manifest)
        manifest_row = existing_manifest
        if manifest_row is None:
            manifest_row = ExecutionManifestRow(
                id=manifest.manifest_id,
                run_id=run.id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                workflow_definition_id=manifest.workflow_definition_id,
                workflow_version_id=manifest.workflow_version_id,
                workflow_hash=manifest.workflow_hash,
                compiled_graph_hash=manifest.compiled_graph_hash,
                compiler_version=manifest.compiler_version,
                executor_kind=manifest.executor_kind,
                provider_id=manifest.provider_id,
                model_id=manifest.model_id,
                prompt_pin_json=(manifest.prompt_pin.model_dump(mode="json") if manifest.prompt_pin is not None else None),
                manifest_json=canonical_manifest,
                immutable=True,
            )
            self.session.add(manifest_row)
            await self.session.flush()
        else:
            if manifest_row.manifest_json != canonical_manifest:
                raise IdempotencyConflict("execution manifest is immutable and does not match the canonical request")
        run.manifest_id = manifest_row.id
        await self.session.flush()

        source_output_id = None
        if manifest.purpose == "body_repair":
            request_json = (
                run.request_json
                if isinstance(run.request_json, Mapping)
                else {}
            )
            from .body_repair import BodyRepairRunLineage

            lineage = BodyRepairRunLineage.model_validate(
                request_json.get("body_repair_lineage")
            )

            if lineage.source_asset_id not in manifest.input_asset_ids:
                raise ValueError(
                    "Body Repair source asset is not pinned in the manifest"
                )
            if lineage.final_mask_asset_id not in manifest.input_asset_ids:
                raise ValueError(
                    "Body Repair final mask is not pinned in the manifest"
                )

            source_version = await self.session.scalar(
                select(OutputVersionRow).where(
                    OutputVersionRow.id
                    == lineage.source_output_version_id,
                    OutputVersionRow.workspace_id
                    == scope.workspace_id,
                    OutputVersionRow.project_id
                    == scope.project_id,
                )
            )
            if source_version is None:
                raise ScopeViolation(
                    "Body Repair source output version is unavailable"
                )
            if source_version.output_id != lineage.source_output_id:
                raise ValueError(
                    "Body Repair source lineage changed"
                )
            if source_version.asset_id != lineage.source_asset_id:
                raise ValueError(
                    "Body Repair source asset lineage changed"
                )
            if source_version.checksum != lineage.source_checksum:
                raise ValueError(
                    "Body Repair source checksum changed"
                )

            source_output_id = source_version.output_id

        if manifest.purpose == "image_tool":
            snapshot = run.request_json.get("image_tool") if isinstance(run.request_json, Mapping) else None
            if not isinstance(snapshot, Mapping):
                raise ValueError("image tool lineage is missing")
            source_version_id = snapshot.get("source_output_version_id")
            if source_version_id is not None:
                source_version = await self.session.scalar(
                    select(OutputVersionRow).where(
                        OutputVersionRow.id == source_version_id,
                        OutputVersionRow.workspace_id == scope.workspace_id,
                        OutputVersionRow.project_id == scope.project_id,
                    )
                )
                if source_version is None:
                    raise ScopeViolation("image tool source output is unavailable")
                if (
                    source_version.asset_id != snapshot.get("source_asset_id")
                    or source_version.checksum != snapshot.get("source_checksum")
                    or source_version.output_id != snapshot.get("source_output_id")
                ):
                    raise ValueError("image tool source lineage changed")
                source_output_id = source_version.output_id

        # 3. Output + immutable OutputVersion, deduplicated by run/manifest/
        # checksum.  OutputVersion carries all three scope foreign keys.
        output_version = await self.session.scalar(
            select(OutputVersionRow).where(
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
                OutputVersionRow.run_id == run.id,
                OutputVersionRow.manifest_id == manifest_row.id,
                OutputVersionRow.checksum == asset.checksum,
            ).with_for_update()
        )
        if output_version is None:
            output_row = await self.session.scalar(
                select(OutputRow).where(
                    OutputRow.workspace_id == scope.workspace_id,
                    OutputRow.project_id == scope.project_id,
                    OutputRow.run_id == run.id,
                    OutputRow.manifest_id == manifest_row.id,
                    OutputRow.checksum == asset.checksum,
                ).with_for_update()
            )
            if output_row is None:
                output_row = OutputRow(
                    id=opaque_id("out"),
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    asset_id=asset.id,
                    run_id=run.id,
                    manifest_id=manifest_row.id,
                    source_output_id=source_output_id,
                    checksum=asset.checksum,
                    winner=False,
                )
                self.session.add(output_row)
                await self.session.flush()
            version_provenance = {
                **_asset_provenance_for_output_version(asset.provenance_json or {}),
                **dict(raw_output_provenance),
            }
            if canonical_related:
                version_provenance["related_assets"] = canonical_related
            output_version = OutputVersionRow(
                id=opaque_id("outv"),
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                schema_version="1.0",
                output_id=output_row.id,
                version=1,
                asset_id=asset.id,
                run_id=run.id,
                manifest_id=manifest_row.id,
                checksum=asset.checksum,
                provenance_json=version_provenance,
                immutable=True,
            )
            self.session.add(output_version)
            await self.session.flush()

        output_assets = [asset.id]
        output_versions = [output_version.id]
        for related in canonical_related:
            if related["role"] != "video_preview" or related["checksum"] == asset.checksum:
                continue
            preview_asset = await self.session.scalar(select(Asset).where(Asset.id == related["asset_id"], Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id))
            preview_version = await self.session.scalar(select(OutputVersionRow).where(OutputVersionRow.workspace_id == scope.workspace_id, OutputVersionRow.project_id == scope.project_id, OutputVersionRow.run_id == run.id, OutputVersionRow.manifest_id == manifest_row.id, OutputVersionRow.checksum == preview_asset.checksum).with_for_update())
            if preview_version is None:
                preview_output = OutputRow(id=opaque_id("out"), workspace_id=scope.workspace_id, project_id=scope.project_id, asset_id=preview_asset.id, run_id=run.id, manifest_id=manifest_row.id, source_output_id=source_output_id, checksum=preview_asset.checksum, winner=False)
                self.session.add(preview_output)
                await self.session.flush()
                preview_version = OutputVersionRow(id=opaque_id("outv"), workspace_id=scope.workspace_id, project_id=scope.project_id, schema_version="1.0", output_id=preview_output.id, version=1, asset_id=preview_asset.id, run_id=run.id, manifest_id=manifest_row.id, checksum=preview_asset.checksum, provenance_json={"role": "video_preview"}, immutable=True)
                self.session.add(preview_version)
                await self.session.flush()
            output_assets.append(preview_asset.id)
            output_versions.append(preview_version.id)

        # 4. Only after every referenced row exists can the Run become
        # succeeded and point at the immutable OutputVersion.
        # Shared Queue/Gallery hydration reads these immutable links from the
        # run request snapshot after a process restart; never derive them from
        # process-local OutputVersion maps.
        run.request_json = {
            **(getattr(run, "request_json", None) or {}),
            "output_asset_ids": output_assets,
            "output_version_ids": output_versions,
            **(
                {"related_asset_ids": [item["asset_id"] for item in canonical_related]}
                if canonical_related
                else {}
            ),
        }
        await self.session.flush()
        return await self.transition(
            scope,
            run.id,
            RunStatus.SUCCEEDED,
            worker_id=worker_id,
            fencing_token=fencing_token,
            output_version_id=output_version.id,
        )

    async def get(self, scope: ScopeContext, run_id: str, *, for_update: bool = False) -> RunSnapshot:
        stmt = select(Run).where(Run.id == run_id, *self._scope_filter(scope))
        if for_update:
            stmt = stmt.with_for_update()
        run = await self.session.scalar(stmt)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run)
        return self._to_snapshot(run)

    async def get_run(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        return await self.get(scope, run_id)

    async def cancel(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if run.cancel_requested or run.status in {RunStatus.SUCCEEDED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value, RunStatus.QUARANTINED.value}:
            # 受付済み取消と終端Runは永続状態・eventを変えずに返す。
            return self._to_snapshot(run)
        run.cancel_requested = True
        if run.status in {RunStatus.DRAFT.value, RunStatus.QUEUED.value, RunStatus.CLAIMED.value}:
            run.status = RunStatus.CANCELLED.value
        self._touch_run(run)
        self._emit(
            run,
            "run.cancelled" if run.status == RunStatus.CANCELLED.value else "run.cancel_requested",
            {"cancel_requested": True},
        )
        await self.session.flush()
        return self._to_snapshot(run)

    async def list_runs(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[RunSnapshot], str | None]:
        offset = 0
        if cursor:
            if not cursor.startswith("cur_") or not cursor[4:].isdigit():
                raise ValueError("invalid run cursor")
            offset = int(cursor[4:])
        filters = self._scope_filter(scope)
        if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            filters.append(Run.principal_id == scope.principal_id)
        rows = (await self.session.scalars(select(Run).where(*filters).order_by(Run.created_at, Run.id).offset(offset).limit(limit + 1))).all()
        has_more = len(rows) > limit
        rows = rows[:limit]
        return [self._to_snapshot(row) for row in rows], f"cur_{offset + limit}" if has_more else None

    async def list_runs_for_image_tool_batch(self, scope: ScopeContext, batch_id: str) -> list[RunSnapshot]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if not isinstance(batch_id, str) or not batch_id.startswith("itb_"):
            raise ValueError("image tool batch id is invalid")
        filters = self._scope_filter(scope)
        if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            filters.append(Run.principal_id == scope.principal_id)
        filters.append(Run.request_json["image_tool_batch_id"].as_string() == batch_id)
        rows = (await self.session.scalars(
            select(Run)
            .where(*filters)
            .order_by(
                Run.request_json["image_tool_batch_index"].as_integer(),
                Run.created_at,
                Run.id,
            )
        )).all()
        return [self._to_snapshot(row) for row in rows]

    @staticmethod
    def _creation_artifact_predicate(artifact_id: str):
        """Build a JSONB predicate for the canonical creation identity.

        ``creation_artifact_pin`` is the current immutable field.  The
        prompt/assistant aliases remain read-compatible for rows written by
        older workers, but all branches are constrained inside the scoped
        Run query (never a project-wide Python scan).
        """

        return or_(
            Run.request_json["creation_artifact_pin"]["artifact_id"].as_string() == artifact_id,
            Run.request_json["prompt_pin"]["artifact_id"].as_string() == artifact_id,
            Run.request_json["assistant_artifact_id"].as_string() == artifact_id,
        )

    def _creation_artifact_filters(self, scope: ScopeContext, artifact_id: str) -> list[Any]:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if not isinstance(artifact_id, str) or not artifact_id:
            raise ValueError("creation artifact id is required")
        filters = self._scope_filter(scope)
        if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            filters.append(Run.principal_id == scope.principal_id)
        filters.append(self._creation_artifact_predicate(artifact_id))
        return filters

    async def list_runs_for_creation_artifact(self, scope: ScopeContext, artifact_id: str, *, limit: int = 200) -> list[RunSnapshot]:
        page_size = max(1, min(int(limit), 500))
        rows = (await self.session.scalars(
            select(Run)
            .where(*self._creation_artifact_filters(scope, artifact_id))
            .order_by(Run.created_at.desc(), Run.id.desc())
            .limit(page_size)
        )).all()
        return [self._to_snapshot(row) for row in rows]

    async def list_runs_for_sequence(self, scope: ScopeContext, scenario_id: str, scene_ids: Iterable[str]) -> list[RunSnapshot]:
        """Return every Run whose stored request names this Sequence/item.

        The scenario/item filter runs inside the scoped query (the same
        JSONB predicate style as ``list_runs_for_creation_artifact``) so
        Run discovery never streams unrelated project Runs.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError("scenario id is required")
        scene_filter = {str(scene_id) for scene_id in scene_ids or () if str(scene_id)}
        if not scene_filter:
            return []
        filters = self._scope_filter(scope)
        if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            filters.append(Run.principal_id == scope.principal_id)
        filters.append(Run.request_json["scenario_id"].as_string() == scenario_id)
        filters.append(Run.request_json["scene_id"].as_string().in_(sorted(scene_filter)))
        rows = (await self.session.scalars(
            select(Run)
            .where(*filters)
            .order_by(Run.created_at, Run.id)
        )).all()
        return [self._to_snapshot(row) for row in rows]

    async def latest_run_for_creation_artifact(self, scope: ScopeContext, artifact_id: str) -> RunSnapshot | None:
        rows = await self.list_runs_for_creation_artifact(scope, artifact_id, limit=1)
        return rows[0] if rows else None

    async def count_runs_for_creation_artifact(self, scope: ScopeContext, artifact_id: str, *, successful_only: bool = False) -> int:
        filters = self._creation_artifact_filters(scope, artifact_id)
        if successful_only:
            filters.extend((Run.status == RunStatus.SUCCEEDED.value, Run.output_version_id.is_not(None)))
        value = await self.session.scalar(select(func.count(Run.id)).where(*filters))
        return int(value or 0)

    async def latest_successful_output_for_creation_artifact(self, scope: ScopeContext, artifact_id: str) -> dict[str, Any] | None:
        """Return the latest ready canonical OutputVersion for an artifact."""

        filters = self._creation_artifact_filters(scope, artifact_id)
        filters.extend((Run.status == RunStatus.SUCCEEDED.value, Run.output_version_id.is_not(None)))
        # Filter invalid/non-ready candidates inside the scoped query instead
        # of selecting one Run and returning None.  This keeps PostgreSQL in
        # parity with the in-memory repository: a newer succeeded Run whose
        # asset was later quarantined must not hide an older usable output.
        row = (
            await self.session.execute(
                select(Run, OutputVersionRow, Asset)
                .join(OutputVersionRow, OutputVersionRow.id == Run.output_version_id)
                .join(Asset, Asset.id == OutputVersionRow.asset_id)
                .where(
                    *filters,
                    OutputVersionRow.run_id == Run.id,
                    OutputVersionRow.workspace_id == scope.workspace_id,
                    OutputVersionRow.project_id == scope.project_id,
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                    Asset.state == "ready",
                    OutputVersionRow.checksum == Asset.checksum,
                    or_(func.lower(Asset.mime_type).like("image/%"), func.lower(Asset.mime_type).like("video/%")),
                )
                .order_by(Run.updated_at.desc(), Run.created_at.desc(), Run.id.desc())
                .limit(1)
            )
        ).first()
        if row is None:
            return None
        return self._creation_artifact_output_payload(*row)

    @staticmethod
    def _creation_artifact_output_payload(run, version, asset) -> dict[str, Any]:
        mime_type = str(asset.mime_type or "").lower()
        media = "image" if mime_type.startswith("image/") else "video"
        return {
            "run_id": run.id,
            "output_version_id": version.id,
            "asset_id": asset.id,
            "media": media,
            "status": run.status,
            "asset_route": f"/api/v1/assets/{asset.id}/content",
            "mime_type": asset.mime_type,
            "width": asset.width,
            "height": asset.height,
            "duration_ms": asset.duration_ms,
            "checksum": version.checksum,
            "created_at": run.created_at,
            "updated_at": run.updated_at,
        }

    async def creation_artifact_run_summaries(self, scope: ScopeContext, artifact_ids: list[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(artifact_ids))
        if not ids:
            return {}
        # Reuse validation and scope/principal constraints from the single-id path.
        filters = self._creation_artifact_filters(scope, ids[0])[:-1]
        if any(not isinstance(artifact_id, str) or not artifact_id for artifact_id in ids):
            raise ValueError("creation artifact id is required")
        paths = (
            Run.request_json["creation_artifact_pin"]["artifact_id"].as_string(),
            Run.request_json["prompt_pin"]["artifact_id"].as_string(),
            Run.request_json["assistant_artifact_id"].as_string(),
        )
        filters.append(or_(*(path.in_(ids) for path in paths)))
        summaries = {artifact_id: {"latest_run": None, "successful_count": 0, "latest_output": None} for artifact_id in ids}
        rows = (await self.session.execute(
            select(Run, *paths).where(*filters).order_by(Run.created_at.desc(), Run.id.desc())
        )).all()
        for run, *matched_paths in rows:
            for artifact_id in set(matched_paths) & summaries.keys():
                summary = summaries[artifact_id]
                if summary["latest_run"] is None:
                    summary["latest_run"] = self._to_snapshot(run)
                if run.status == RunStatus.SUCCEEDED.value and run.output_version_id is not None:
                    summary["successful_count"] += 1
        output_rows = (await self.session.execute(
            select(Run, OutputVersionRow, Asset, *paths)
            .join(OutputVersionRow, OutputVersionRow.id == Run.output_version_id)
            .join(Asset, Asset.id == OutputVersionRow.asset_id)
            .where(
                *filters,
                Run.status == RunStatus.SUCCEEDED.value,
                Run.output_version_id.is_not(None),
                OutputVersionRow.run_id == Run.id,
                OutputVersionRow.workspace_id == scope.workspace_id,
                OutputVersionRow.project_id == scope.project_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
                Asset.state == "ready",
                OutputVersionRow.checksum == Asset.checksum,
                or_(func.lower(Asset.mime_type).like("image/%"), func.lower(Asset.mime_type).like("video/%")),
            )
            .order_by(Run.updated_at.desc(), Run.created_at.desc(), Run.id.desc())
        )).all()
        for run, version, asset, *matched_paths in output_rows:
            for artifact_id in set(matched_paths) & summaries.keys():
                if summaries[artifact_id]["latest_output"] is None:
                    summaries[artifact_id]["latest_output"] = self._creation_artifact_output_payload(run, version, asset)
        return summaries

    async def retry(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if run.status not in {RunStatus.FAILED.value, RunStatus.CANCELLED.value, RunStatus.QUARANTINED.value}:
            raise InvalidTransition(f"cannot retry {run.status}")
        request_json = run.request_json if isinstance(run.request_json, dict) else {}
        if request_json.get("generation_method") == "h3_turbo":
            # Never discard a durable prompt or replay an ambiguous POST.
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
            uses_provider_lifecycle(run)
            and (
                run.provider_generation_id is not None
                or run.provider_generation_state in {"submitting", "submit_uncertain"}
            )
        ):
            # A provider task may already have been accepted (including when
            # the prior worker only reached a terminal observation).  Reusing
            # this Run for a generic retry would permit a second paid POST;
            # callers must create a fresh idempotent Run instead.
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
            # The generic retry route has no fresh billing-confirmation body;
            # require a new semantic submit for Anlas-risking NovelAI work.
            raise InvalidTransition("metered NovelAI image retry requires an explicit new submit")
        if (
            request_json.get("executor_kind") == "remote_image"
            and (
                str(request_json.get("provider_id") or ""),
                str(request_json.get("model_id") or ""),
            ) in _NATIVE_CLOUD_IMAGE_PAIRS
        ):
            # Native cloud generation is always metered.  A generic retry has
            # no fresh acknowledgement body, so require a new explicit submit.
            raise InvalidTransition(
                "metered native cloud image retry requires an explicit new submit"
            )
        preserve_author_prompt = False
        workflow_id = request_json.get("workflow_version_id")
        if (run.status == RunStatus.FAILED.value and request_json.get("purpose") in {"h3_base", "h3_reference"}
            and run.prompt_id and isinstance(workflow_id, str)):
            version = await self.session.scalar(select(WorkflowVersion).where(
                WorkflowVersion.id == workflow_id,
                WorkflowVersion.workspace_id == scope.workspace_id,
                WorkflowVersion.project_id == scope.project_id,
            ))
            if version is not None and version.immutable:
                from .h3_dasiwa_cmmh333 import author_retry_definition
                preserve_author_prompt = author_retry_definition(version.studio_definition_json, version.compiled_graph_json)
        preserve_timed_out_prompt = (
            run.status == RunStatus.FAILED.value and run.quarantine_reason in COMFY_POLL_LIMIT_REASONS
        )
        run.status = RunStatus.QUEUED.value
        run.progress = 0.0
        run.cancel_requested = False
        run.quarantine_reason = None
        from .ph3_image_profiles import preserves_ph3_prompt_on_retry
        if not (preserve_timed_out_prompt or preserve_author_prompt or preserves_ph3_prompt_on_retry(request_json)):
            run.prompt_id = None
        run.provider_generation_id = None
        run.provider_generation_state = None
        run.provider_next_reconcile_at = None
        run.output_pending = False
        self._touch_run(run)
        self._emit(run, "run.retried")
        await self.session.flush()
        return self._to_snapshot(run)

    async def get_h3_official_alias_output_recovery(self, scope, run_id, prompt_id):
        run = await self.session.get(Run, run_id)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        events = (await self.session.scalars(select(RunEvent).where(
            RunEvent.run_id == run.id,
            RunEvent.event_type == "run.h3_official_alias_output_recovery_requested",
        ))).all()
        if not events:
            return None
        if len(events) != 1 or not isinstance(events[0].payload_json, dict):
            raise InvalidTransition("ambiguous alias output recovery")
        data = events[0].payload_json
        if (set(data) != {"prompt_id", "idempotency_key", "expected_sha256"}
                or not prompt_id or run.prompt_id != prompt_id or data.get("prompt_id") != prompt_id
                or not isinstance(data.get("idempotency_key"), str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", data["idempotency_key"])
                or not isinstance(data.get("expected_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", data["expected_sha256"])):
            raise InvalidTransition("invalid alias output recovery identity")
        return dict(data)

    async def resume_h3_official_alias_output(self, scope, run_id, prompt_id, idempotency_key, expected_sha256):
        """予約済み alias proof の既存出力だけを fenced worker に渡す。"""
        if scope.project_id is None or not scope.can_admin():
            raise ScopeViolation("project administrator required")
        # worker の予約・確認と同じ version → capability → Run の順で
        # lock する。初回の scoped 読取値は lock 後に必ず再照合する。
        initial_request = await self.session.scalar(select(Run.request_json).where(
            Run.id == run_id, Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id,
        ))
        version_id = initial_request.get("workflow_version_id") if isinstance(initial_request, dict) else None
        if not isinstance(version_id, str):
            raise InvalidTransition("run is not eligible for alias output recovery")
        from .h3_official_alias_proof import _execution_event, _load, _read, _server_pin
        try:
            pin = await _server_pin(self.session, scope, version_id)
            version, _, rows = await _load(self.session, scope, pin, lock=True)
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidTransition("alias proof reservation mismatch") from exc
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update().execution_options(populate_existing=True))
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        request = run.request_json if isinstance(run.request_json, dict) else {}
        if request.get("workflow_version_id") != version_id:
            raise InvalidTransition("alias workflow version changed")
        technical = request.get("h3_official_alias_technical")
        if (request.get("purpose") != "h3_official_alias_proof"
                or request.get("executor_kind", "comfy") != "comfy"
                or not isinstance(technical, dict) or not isinstance(technical.get("run_key"), str)):
            raise InvalidTransition("run is not eligible for alias output recovery")
        if (not isinstance(prompt_id, str) or not prompt_id or run.prompt_id != prompt_id
                or not isinstance(idempotency_key, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", idempotency_key)
                or not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)):
            raise InvalidTransition("invalid alias output recovery identity")
        prior = await self.get_h3_official_alias_output_recovery(scope, run_id, prompt_id)
        wanted = {"prompt_id": prompt_id, "idempotency_key": idempotency_key, "expected_sha256": expected_sha256}
        if prior is not None:
            if prior != wanted:
                raise InvalidTransition("alias output recovery identity mismatch")
            if run.status != RunStatus.QUARANTINED.value:
                return self._to_snapshot(run)
        if (run.status != RunStatus.QUARANTINED.value or run.output_version_id is not None
                or run.cancel_requested):
            raise InvalidTransition("run is not eligible for alias output recovery")
        try:
            _, receipt = await _read(self.session, scope, version, rows, technical["run_key"], run_id=run.id)
            if receipt.get("state") != "submitted" or receipt.get("run_id") != run.id or receipt.get("prompt_id") != prompt_id:
                raise ValueError("submitted reservation mismatch")
            await _execution_event(self.session, scope, run, receipt)
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidTransition("alias proof reservation mismatch") from exc
        existing_output = await self.session.scalar(select(OutputVersionRow.id).where(OutputVersionRow.run_id == run.id).limit(1))
        if existing_output is not None:
            raise InvalidTransition("run already has an output version")
        lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run.id).with_for_update())
        now = datetime.now(UTC)
        if lease is not None:
            expires = lease.lease_expires_at
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=UTC)
            if expires > now:
                raise InvalidTransition("run has an active lease")
            lease.fencing_token += 1
            lease.lease_expires_at = now
            lease.heartbeat_at = now
        run.status = RunStatus.QUEUED.value
        run.output_pending = False
        run.quarantine_reason = None
        self._touch_run(run)
        if prior is None:
            self._emit(run, "run.h3_official_alias_output_recovery_requested", wanted)
        else:
            self._emit(run, "run.h3_official_alias_output_recovery_retried", {
                "prompt_id": prompt_id, "idempotency_key": idempotency_key,
            })
        await self.session.flush()
        return self._to_snapshot(run)

    async def is_comfy_output_recovery(self, scope: ScopeContext, run_id: str, prompt_id: str) -> bool:
        """変更不可の request ではなく永続監査記録で回収を識別する。"""
        run = await self.session.get(Run, run_id)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if not prompt_id or run.prompt_id != prompt_id:
            return False
        events = (await self.session.scalars(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.comfy_output_resumed"
        ))).all()
        return any(event.payload_json.get("prompt_id") == prompt_id for event in events)

    async def get_comfy_output_recovery_sha256(self, scope: ScopeContext, run_id: str, prompt_id: str) -> str | None:
        run = await self.session.get(Run, run_id)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if not prompt_id or run.prompt_id != prompt_id:
            raise InvalidTransition("Comfy prompt identity mismatch")
        events = (await self.session.scalars(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.comfy_output_resumed"
        ))).all()
        if not events:
            return None
        values = {event.payload_json.get("expected_sha256") for event in events}
        if len(values) != 1 or not all(event.payload_json.get("prompt_id") == prompt_id for event in events):
            raise InvalidTransition("inconsistent Comfy output recovery identity")
        value = next(iter(values))
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise InvalidTransition("invalid Comfy output recovery checksum")
        return value

    async def resume_comfy_output(self, scope: ScopeContext, run_id: str, prompt_id: str, idempotency_key: str, expected_sha256: str) -> RunSnapshot:
        """Run 行ロック下で同一 Comfy prompt の出力回収だけを再開する。"""
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if not prompt_id or not idempotency_key or run.prompt_id != prompt_id:
            raise InvalidTransition("Comfy prompt identity mismatch")
        events = (await self.session.scalars(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.comfy_output_resumed"
        ))).all()
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise InvalidTransition("invalid Comfy output recovery checksum")
        if any(event.payload_json.get("prompt_id") != prompt_id or event.payload_json.get("expected_sha256") != expected_sha256 for event in events):
            raise InvalidTransition("recovery identity mismatch")
        if any(event.payload_json.get("idempotency_key") == idempotency_key for event in events):
            return self._to_snapshot(run)
        request = run.request_json if isinstance(run.request_json, dict) else {}
        recoverable_status = (run.status == RunStatus.QUARANTINED.value or
            (run.status == RunStatus.FAILED.value and run.quarantine_reason == "ComfyAdapterError"))
        if (not recoverable_status or request.get("purpose") != "h3_production"
                or request.get("executor_kind", "comfy") != "comfy" or run.output_version_id is not None
                or run.cancel_requested):
            raise InvalidTransition("run is not eligible for Comfy output recovery")
        existing_output = await self.session.scalar(select(OutputVersionRow.id).where(OutputVersionRow.run_id == run.id).limit(1))
        if existing_output is not None:
            raise InvalidTransition("run already has an output version")
        lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run.id).with_for_update())
        now = datetime.now(UTC)
        if lease is not None:
            lease.fencing_token += 1
            lease.lease_expires_at = now
            lease.heartbeat_at = now
        previous_reason = run.quarantine_reason
        run.status = RunStatus.QUEUED.value
        run.output_pending = False
        run.quarantine_reason = None
        self._touch_run(run)
        self._emit(run, "run.comfy_output_resumed", {
            "prompt_id": prompt_id, "idempotency_key": idempotency_key, "expected_sha256": expected_sha256, "reason": previous_reason,
        })
        await self.session.flush()
        return self._to_snapshot(run)

    async def resume_provider_result(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        """Run row lock 下で既存 task の download/CAS 回収だけを再開する。"""
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        assert_previs_result_resumable(run)
        lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run.id).with_for_update())
        now = datetime.now(UTC)
        if lease is not None:
            # token を残して増分し、同じ worker 名でも旧 lease を再利用できなくする。
            lease.fencing_token += 1
            lease.lease_expires_at = now
            lease.heartbeat_at = now
        previous_reason = run.quarantine_reason
        run.status = RunStatus.OUTPUT_PENDING.value
        run.output_pending = True
        run.quarantine_reason = None
        run.provider_next_reconcile_at = now
        self._touch_run(run)
        self._emit(run, "run.provider_result_resumed", {
            "reason": previous_reason, "provider_generation_id": run.provider_generation_id,
        })
        await self.session.flush()
        return self._to_snapshot(run)

    async def transition(self, scope: ScopeContext, run_id: str, target: RunStatus, *, worker_id: str | None = None, fencing_token: int | None = None, output_version_id: str | None = None, reason: str | None = None) -> RunSnapshot:
        target = RunStatus(target)
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if worker_id is not None or fencing_token is not None:
            if worker_id is None or fencing_token is None:
                raise FencingError("both worker and fencing token are required")
            lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run.id).with_for_update())
            if lease is None or lease.worker_id != worker_id or lease.fencing_token != fencing_token or _utc(lease.lease_expires_at) <= datetime.now(timezone.utc):
                raise FencingError("stale or expired lease")
        allowed = {
            RunStatus.DRAFT.value: {RunStatus.QUEUED.value, RunStatus.CANCELLED.value},
            RunStatus.QUEUED.value: {RunStatus.CLAIMED.value, RunStatus.CANCELLED.value},
            RunStatus.CLAIMED.value: {RunStatus.RUNNING.value, RunStatus.QUEUED.value, RunStatus.CANCELLED.value, RunStatus.FAILED.value},
            RunStatus.RUNNING.value: {RunStatus.OUTPUT_PENDING.value, RunStatus.CANCELLED.value, RunStatus.FAILED.value, RunStatus.QUEUED.value, RunStatus.QUARANTINED.value},
            RunStatus.OUTPUT_PENDING.value: {RunStatus.SUCCEEDED.value, RunStatus.CANCELLED.value, RunStatus.FAILED.value, RunStatus.QUARANTINED.value},
            RunStatus.FAILED.value: {RunStatus.QUEUED.value, RunStatus.CANCELLED.value},
            RunStatus.CANCELLED.value: {RunStatus.QUEUED.value},
            RunStatus.QUARANTINED.value: {RunStatus.QUEUED.value},
            RunStatus.SUCCEEDED.value: {RunStatus.QUARANTINED.value},
        }
        if target.value not in allowed.get(run.status, set()):
            raise InvalidTransition(f"{run.status} -> {target.value} is not allowed")
        run.status = target.value
        run.output_pending = target == RunStatus.OUTPUT_PENDING
        if target == RunStatus.SUCCEEDED:
            run.progress = 1.0
        self._touch_run(run)
        if output_version_id is not None:
            run.output_version_id = output_version_id
        if reason is not None:
            run.quarantine_reason = reason
        self._emit(run, f"run.{target.value}", {"reason": reason} if reason else None)
        await self.session.flush()
        return self._to_snapshot(run)

    async def set_progress(
        self,
        scope: ScopeContext,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        progress: float,
    ) -> RunSnapshot:
        if isinstance(progress, bool) or not isinstance(progress, (int, float)):
            raise TypeError("run progress must be numeric")
        value = float(progress)
        if not 0.0 <= value <= 1.0:
            raise ValueError("run progress must be between zero and one")
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        if run.status not in {RunStatus.CLAIMED.value, RunStatus.RUNNING.value, RunStatus.OUTPUT_PENDING.value}:
            raise InvalidTransition(f"cannot update progress from {run.status}")
        # Provider callbacks are monotonic. Ignore a delayed callback from an
        # earlier denoising step rather than moving the user-visible bar back.
        if value <= float(getattr(run, "progress", 0.0) or 0.0):
            return self._to_snapshot(run)
        run.progress = value
        self._touch_run(run)
        self._emit(run, "run.progress", {"progress": value})
        await self.session.flush()
        return self._to_snapshot(run)

    async def set_prompt_id(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int, prompt_id: str) -> RunSnapshot:
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        run.prompt_id = prompt_id
        self._touch_run(run)
        await self.session.flush()
        return self._to_snapshot(run)

    async def record_h3_turbo_execution_receipt(self, scope, run_id, worker_id, fencing_token, receipt):
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        if run.status != RunStatus.RUNNING.value or run.prompt_id or run.cancel_requested:
            raise InvalidTransition("H3 Turbo receipt requires active pre-submit lease")
        payload = _validate_turbo_execution_receipt(run, receipt)
        events = list((await self.session.scalars(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.h3_turbo_execution_receipt"))).all())
        if events:
            if len(events) != 1 or events[0].payload_json != payload:
                raise InvalidTransition("H3 Turbo execution receipt is immutable")
            return
        self._emit(run, "run.h3_turbo_execution_receipt", payload)
        await self.session.flush()

    async def get_h3_turbo_execution_receipt(self, scope, run_id):
        run = await self.session.get(Run, run_id)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run)
        events = list((await self.session.scalars(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.h3_turbo_execution_receipt"))).all())
        if len(events) > 1:
            raise InvalidTransition("multiple H3 Turbo execution receipts")
        if not events:
            return None
        versions = list((await self.session.scalars(select(OutputVersionRow).where(
            OutputVersionRow.run_id == run.id, OutputVersionRow.workspace_id == run.workspace_id,
            OutputVersionRow.project_id == run.project_id, OutputVersionRow.manifest_id == run.manifest_id))).all())
        return _validate_turbo_execution_receipt(run, events[0].payload_json, output_versions=versions)

    async def record_fl2va_pre_submit(self, scope, run_id, worker_id, fencing_token, evidence):
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        keys = {"workflow_version_id", "render_profile_id", "source_graph_hash", "provider_graph_hash", "model_id", "model_sha256", "inputs", "gpu_observation"}
        if not isinstance(evidence, dict) or set(evidence) != keys:
            raise ValueError("invalid FL2VA evidence schema")
        for key in ("workflow_version_id", "render_profile_id", "model_id"):
            if not isinstance(evidence[key], str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", evidence[key]):
                raise ValueError("invalid FL2VA evidence identifier")
        for key in ("source_graph_hash", "provider_graph_hash", "model_sha256"):
            if not isinstance(evidence[key], str) or not re.fullmatch(r"[a-f0-9]{64}", evidence[key]):
                raise ValueError("invalid FL2VA evidence digest")
        gpu = evidence["gpu_observation"]
        if (not isinstance(gpu, dict) or set(gpu) != {"gpu_device", "gpu_profile"} or gpu["gpu_device"] != "cuda:0"
                or not isinstance(gpu["gpu_profile"], str)
                or not re.fullmatch(r"observed-server-config-[a-f0-9]{64}", gpu["gpu_profile"])):
            raise ValueError("invalid FL2VA observed server configuration")
        inputs = evidence["inputs"]
        purpose = run.request_json.get("purpose")
        mode = run.request_json.get("h3_mode")
        allowed_roles = {("h3_native_fl2va_proof", "FL2VA"): {"first_frame", "last_frame"},
                         ("h3_native_vae_proof", "T2VA"): set(),
                         ("h3_native_vae_proof", "I2VA"): {"first_frame"},
                         ("h3_turbo_proof", "T2VA"): set(),
                         ("h3_turbo_proof", "I2VA"): {"first_frame"}}
        roles = allowed_roles.get((purpose, mode))
        if roles is None or not isinstance(inputs, dict) or set(inputs) != roles:
            raise ValueError("invalid FL2VA evidence roles")
        for role, frame in inputs.items():
            if not isinstance(frame, dict) or set(frame) != {"asset_id", "checksum", "staged_name", "mime_type", "width", "height"}:
                raise ValueError("invalid FL2VA frame evidence")
            name = frame["staged_name"]
            if (not isinstance(frame["asset_id"], str) or not re.fullmatch(r"ast_[A-Za-z0-9_-]{1,128}", frame["asset_id"])
                    or not isinstance(frame["checksum"], str) or not re.fullmatch(r"[a-f0-9]{64}", frame["checksum"])
                    or frame["mime_type"] not in {"image/png", "image/jpeg", "image/webp"}
                    or any(type(frame[k]) is not int or not 0 < frame[k] <= 16384 for k in ("width", "height"))
                    or not isinstance(name, str) or name != f"{role}_{frame['checksum'][:24]}.png"):
                raise ValueError("invalid FL2VA frame evidence value")
        if (run.prompt_id or run.status != "running"
                or run.request_json.get("workflow_version_id") != evidence["workflow_version_id"]):
            raise InvalidTransition("FL2VA prompt already submitted")
        manifest = await self.session.get(ExecutionManifestRow, run.manifest_id) if run.manifest_id else None
        if (manifest is None or not manifest.immutable or manifest.run_id != run.id
                or manifest.workspace_id != scope.workspace_id or manifest.project_id != scope.project_id
                or manifest.workflow_version_id != evidence["workflow_version_id"]
                or manifest.compiled_graph_hash != evidence["source_graph_hash"]):
            raise ValueError("FL2VA evidence does not match immutable manifest")
        bindings = run.request_json.get("asset_bindings")
        if (run.request_json.get("model_id") != evidence["model_id"] or not isinstance(bindings, list)
                or len(bindings) != len(roles) or {item.get("role") for item in bindings if isinstance(item, dict)} != set(inputs)
                or any(item.get("source_type") != "asset"
                    or item.get("source_id") != inputs[item["role"]]["asset_id"]
                    or item.get("source_checksum") != inputs[item["role"]]["checksum"] for item in bindings)):
            raise ValueError("FL2VA evidence does not match run inputs")
        existing = await self.session.scalar(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.h3_fl2va_pre_submit"))
        if existing is not None:
            raise InvalidTransition("FL2VA submit evidence already exists")
        self._emit(run, "run.h3_fl2va_pre_submit", {**evidence, "attempt": run.attempt, "fencing_token": fencing_token})
        await self.session.flush()

    async def set_fl2va_prompt_id(self, scope, run_id, worker_id, fencing_token, prompt_id, graph_hash):
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        event = await self.session.scalar(select(RunEvent).where(
            RunEvent.run_id == run.id, RunEvent.event_type == "run.h3_fl2va_pre_submit"))
        payload = event.payload_json if event is not None else {}
        if (run.prompt_id or run.status != "running" or not isinstance(prompt_id, str)
                or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", prompt_id) or payload.get("attempt") != run.attempt
                or payload.get("fencing_token") != fencing_token or payload.get("provider_graph_hash") != graph_hash):
            raise InvalidTransition("FL2VA submitted prompt does not match fenced evidence")
        run.prompt_id = prompt_id
        self._touch_run(run)
        self._emit(run, "run.h3_fl2va_submitted", {"prompt_id": prompt_id, "provider_graph_hash": graph_hash,
            "attempt": run.attempt, "fencing_token": fencing_token})
        await self.session.flush()
        return self._to_snapshot(run)

    @staticmethod
    def _assert_remote_video(run: Run) -> None:
        if not uses_provider_lifecycle(run):
            raise InvalidTransition("provider lifecycle requires a supported async provider run")

    @staticmethod
    def _validate_provider_state(value: str) -> str:
        if not isinstance(value, str) or value not in PROVIDER_GENERATION_STATES:
            raise ValueError("provider generation state is invalid")
        return value

    @staticmethod
    def _validate_provider_task_id(value: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", value) or ".." in value:
            raise ValueError("provider generation id is invalid")
        return value

    @staticmethod
    def _provider_state_can_advance(current: str | None, target: str) -> bool:
        """Return whether a provider observation is a legal monotonic step.

        Keep this matrix identical to ``InMemoryRunQueue``.  The provider's
        first post-submit query may move ``submitted`` back to ``queued``;
        explicit edges preserve that wire lifecycle while preventing status
        skips and contradictory terminal rewrites.  ``running`` is normalized
        to ``processing`` before persistence and is therefore not a state here.
        """
        if target not in PROVIDER_GENERATION_STATES:
            return False
        if current is not None and current not in PROVIDER_GENERATION_STATES:
            return False
        if current is None:
            # Legacy rows may bind directly at any non-uncertain lifecycle
            # state.  ``submit_uncertain`` is entered only by the pre-POST
            # quarantine operation, never by an observation/bind transition.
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
            # The POST outcome is unknown.  A task cannot be rebound from this
            # state; only a terminal quarantine/retry policy may resolve it.
            return False
        if current in _REMOTE_VIDEO_TERMINAL_STATES:
            # Terminal provider observations are monotonic and mutually
            # exclusive.  A contradictory late response must not turn a
            # failed/cancelled task into a success (or vice versa).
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
        run_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        next_reconcile_at: datetime | None = None,
        state: str | None = None,
    ) -> RunSnapshot:
        """Durably enter the pre-POST crash window for remote video.

        This operation must commit before the worker calls the external
        provider.  If the process dies after this row is committed but before
        a task id is bound, recovery marks the Run ``submit_uncertain`` and
        never issues an implicit second POST.
        """

        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        self._assert_remote_video(run)
        requested_state = self._validate_provider_state(
            state if state is not None else "submitting"
        )
        if (
            requested_state == "submit_uncertain"
            and run.status == RunStatus.QUARANTINED.value
            and run.provider_generation_id is None
        ):
            # A caller may have committed the generic quarantine CAS first;
            # enrich that same terminal row with the explicit uncertainty
            # state without reopening or rebinding the Run.
            run.provider_generation_state = "submit_uncertain"
            run.provider_next_reconcile_at = None
            run.quarantine_reason = run.quarantine_reason or "remote_generation_uncertain"
            self._touch_run(run)
            await self.session.flush()
            return self._to_snapshot(run)
        if run.status != RunStatus.RUNNING.value:
            raise InvalidTransition(f"cannot submit provider from {run.status}")
        target_state = requested_state
        if target_state not in {"submitting", "submit_uncertain"}:
            raise ValueError("mark_provider_submitting accepts submitting or submit_uncertain")
        if run.provider_generation_id is not None:
            # The task was already accepted; this worker is reconcile-only.
            if target_state == "submit_uncertain":
                raise InvalidTransition("a bound provider task cannot become submit_uncertain")
            return self._to_snapshot(run)
        current = getattr(run, "provider_generation_state", None)
        if current not in {None, "submitting"}:
            raise InvalidTransition(f"cannot mark provider submitting from {current}")
        changed = run.provider_generation_state != target_state
        run.provider_generation_state = target_state
        if target_state == "submit_uncertain":
            run.provider_next_reconcile_at = None
        elif next_reconcile_at is not None:
            run.provider_next_reconcile_at = next_reconcile_at
        elif changed or run.provider_next_reconcile_at is None:
            run.provider_next_reconcile_at = datetime.now(timezone.utc)
        self._touch_run(run)
        if target_state == "submit_uncertain":
            if run.provider_generation_id is not None:
                raise InvalidTransition("a bound provider task cannot become submit_uncertain")
            if run.status not in {RunStatus.RUNNING.value, RunStatus.QUARANTINED.value}:
                raise InvalidTransition(f"cannot quarantine provider from {run.status}")
            if run.status == RunStatus.RUNNING.value:
                run.status = RunStatus.QUARANTINED.value
                run.output_pending = False
            run.quarantine_reason = "remote_generation_uncertain"
            self._emit(run, "run.provider_submit_uncertain", {"state": target_state})
        elif changed:
            self._emit(run, "run.provider_submitting", {"state": target_state})
        await self.session.flush()
        return self._to_snapshot(run)

    async def mark_provider_submit_uncertain(
        self,
        scope: ScopeContext,
        run_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> RunSnapshot:
        """Quarantine a remote-video POST whose task id was never observed."""

        return await self.mark_provider_submitting(
            scope,
            run_id,
            worker_id,
            fencing_token,
            state="submit_uncertain",
        )

    async def bind_provider_generation(
        self,
        scope: ScopeContext,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        provider_generation_id: str,
        *,
        provider_generation_state: str = "submitted",
        next_reconcile_at: datetime | None = None,
        state: str | None = None,
        provider_execution_receipt: Mapping[str, Any] | None = None,
    ) -> RunSnapshot:
        """Bind a provider task exactly once under the current lease fence."""

        task_id = self._validate_provider_task_id(provider_generation_id)
        target_state = self._validate_provider_state(
            state if state is not None else provider_generation_state
        )
        if target_state in {"submitting", "submit_uncertain"}:
            raise ValueError("a bound provider task must have a submitted/terminal state")
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        self._assert_remote_video(run)
        existing_id = run.provider_generation_id
        if existing_id is not None and existing_id != task_id:
            raise IdempotencyConflict("provider task is already bound to this Run")
        if run.provider_generation_state == "submit_uncertain":
            raise InvalidTransition("cannot bind a task after submit uncertainty")
        current_state = run.provider_generation_state
        if not self._provider_state_can_advance(current_state, target_state):
            raise InvalidTransition(f"provider state {current_state} -> {target_state} is not allowed")
        changed = existing_id is None or current_state != target_state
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
            run.provider_next_reconcile_at = datetime.now(timezone.utc)
        self._touch_run(run)
        if changed:
            self._emit(
                run,
                "run.provider_bound",
                {
                    "provider_generation_id": task_id,
                    "provider_generation_state": target_state,
                },
            )
        await self.session.flush()
        return self._to_snapshot(run)

    async def record_provider_observation(
        self,
        scope: ScopeContext,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        provider_generation_state: str,
        *,
        provider_generation_id: str | None = None,
        next_reconcile_at: datetime | None = None,
        state: str | None = None,
    ) -> RunSnapshot:
        """Persist one typed provider observation using lease/fence CAS."""

        target_state = self._validate_provider_state(
            state if state is not None else provider_generation_state
        )
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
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
            run.provider_next_reconcile_at = datetime.now(timezone.utc)
        self._touch_run(run)
        if changed:
            self._emit(
                run,
                "run.provider_observed",
                {
                    "provider_generation_id": task_id,
                    "provider_generation_state": target_state,
                },
            )
        await self.session.flush()
        return self._to_snapshot(run)

    async def defer_provider_reconcile(
        self,
        scope: ScopeContext,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        next_reconcile_at: datetime,
        *,
        provider_generation_id: str | None = None,
    ) -> RunSnapshot:
        """Schedule a bounded retry without changing the provider task/state."""

        if not isinstance(next_reconcile_at, datetime):
            raise ValueError("next_reconcile_at must be a datetime")
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        self._assert_remote_video(run)
        if run.provider_generation_id is None:
            raise InvalidTransition("cannot defer reconcile before task binding")
        if provider_generation_id is not None and provider_generation_id != run.provider_generation_id:
            raise IdempotencyConflict("reconcile task does not match bound task")
        previous_deadline = run.provider_next_reconcile_at
        if run.provider_generation_state in _REMOTE_VIDEO_TERMINAL_STATES and not is_bfl_image_run(run):
            # Terminal observations do not need another poll; leave the
            # deadline cleared so a stale scheduler cannot resurrect work.
            run.provider_next_reconcile_at = None
        else:
            run.provider_next_reconcile_at = next_reconcile_at
        self._touch_run(run)
        if previous_deadline != run.provider_next_reconcile_at:
            self._emit(
                run,
                "run.provider_reconcile_deferred",
                {"provider_generation_id": run.provider_generation_id},
            )
        await self.session.flush()
        return self._to_snapshot(run)

    async def claim_provider_reconcile_next(
        self,
        scope: ScopeContext,
        worker_id: str,
        *,
        now: datetime | None = None,
    ) -> tuple[str, str, int, datetime] | None:
        """Claim one due remote-video task without creating a new provider task."""

        if scope.role not in {MembershipRole.WORKER, MembershipRole.OWNER, MembershipRole.ADMIN}:
            raise ScopeViolation("worker scope required")
        now = now or datetime.now(timezone.utc)
        rows = list(
            (
                await self.session.scalars(
                    select(Run)
                    .where(
                        Run.status.in_((RunStatus.RUNNING.value, RunStatus.OUTPUT_PENDING.value)),
                        or_(
                            Run.request_json["executor_kind"].as_string() == "remote_video",
                            and_(
                                Run.request_json["executor_kind"].as_string() == "remote_image",
                                Run.request_json["provider_id"].as_string() == "bfl",
                                Run.request_json["model_id"].as_string() == "flux-3-image",
                            ),
                        ),
                        Run.provider_generation_id.is_not(None),
                        or_(
                            Run.provider_generation_state.in_(_REMOTE_VIDEO_RECONCILE_STATES),
                            Run.provider_generation_state.is_(None),
                        ),
                        or_(
                            Run.provider_next_reconcile_at.is_(None),
                            Run.provider_next_reconcile_at <= now,
                        ),
                        *self._scope_filter(scope),
                    )
                    .order_by(Run.provider_next_reconcile_at.nulls_first(), Run.created_at)
                    .limit(16)
                    .with_for_update(skip_locked=True)
                )
            ).all()
        )
        for run in rows:
            lease = await self.session.scalar(
                select(RunLease).where(RunLease.run_id == run.id).with_for_update()
            )
            if lease is not None and _utc(lease.lease_expires_at) > now:
                if lease.worker_id == worker_id:
                    return run.id, worker_id, lease.fencing_token, lease.lease_expires_at
                continue
            next_fence = (lease.fencing_token + 1) if lease is not None else 1
            expires = now + timedelta(seconds=self.lease_seconds)
            if lease is None:
                self.session.add(
                    RunLease(
                        run_id=run.id,
                        worker_id=worker_id,
                        fencing_token=next_fence,
                        lease_expires_at=expires,
                        workspace_id=run.workspace_id,
                        project_id=run.project_id,
                    )
                )
            else:
                lease.worker_id = worker_id
                lease.fencing_token = next_fence
                lease.lease_expires_at = expires
                lease.heartbeat_at = now
            if run.provider_generation_state is None:
                # Rows written by a pre-0033 worker may already contain a
                # provider task id but no state.  The task id itself is still
                # durable evidence, so normalize to query-only ``submitted``
                # instead of permitting a second POST.
                run.provider_generation_state = "submitted"
            self._touch_run(run)
            self._emit(
                run,
                "run.provider_reconcile_claimed",
                {"worker_id": worker_id, "fencing_token": next_fence},
            )
            await self.session.flush()
            return run.id, worker_id, next_fence, expires
        return None

    async def mark_output_pending(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int) -> RunSnapshot:
        snapshot = await self.transition(scope, run_id, RunStatus.OUTPUT_PENDING, worker_id=worker_id, fencing_token=fencing_token)
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        if float(getattr(run, "progress", 0.0) or 0.0) < 0.95:
            run.progress = 0.95
            self._touch_run(run)
            await self.session.flush()
            snapshot = self._to_snapshot(run)
        return snapshot

    async def complete(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int, output_version_id: str) -> RunSnapshot:
        run = await self._fenced_run(scope, run_id, worker_id, fencing_token)
        if (run.request_json or {}).get("purpose") == "h3_refmod":
            raise InvalidTransition("RefModにはruntime artifact専用完了処理が必要です。")
        return await self.transition(scope, run_id, RunStatus.SUCCEEDED, worker_id=worker_id, fencing_token=fencing_token, output_version_id=output_version_id)

    async def complete_runtime_artifact(
        self, scope: ScopeContext, lease, *,
        manifest: ExecutionManifest, artifact_receipt: Mapping[str, Any],
    ) -> RunSnapshot:
        """RefMod文書・revision・manifest・Run成功を同一transactionで確定する。"""
        from .h3_production import canonical

        current = await self.get(scope, lease.run_id)
        if current.purpose != "h3_refmod":
            raise InvalidTransition("runtime artifact完了はRefMod Run専用です。")
        doc_id = current.request_json["h3_refmod"]["refmod_id"]
        params = dict(id=doc_id, w=current.workspace_id, p=current.project_id, u=current.principal_id)
        document = (await self.session.execute(text("""SELECT document_json FROM h3_production_documents
            WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u FOR UPDATE"""), params)).scalar_one_or_none()
        if document is None:
            raise ScopeViolation("このRunのRefMod文書が見つかりません。")
        run = await self._fenced_run(scope, lease.run_id, lease.worker_id, lease.fencing_token)
        operations = list((await self.session.execute(text("""SELECT operation_json FROM h3_production_operations
            WHERE document_id=:id AND workspace_id=:w AND project_id=:p"""), params)).scalars())
        completed_document = runtime_artifact_document(self._to_snapshot(run), manifest, document, operations, artifact_receipt)
        canonical_manifest = manifest.model_dump(mode="json")
        existing = await self.session.scalar(select(ExecutionManifestRow).where(
            ExecutionManifestRow.run_id == run.id,
            ExecutionManifestRow.workspace_id == scope.workspace_id,
            ExecutionManifestRow.project_id == scope.project_id,
        ).with_for_update())
        if existing is not None and existing.manifest_json != canonical_manifest:
            raise IdempotencyConflict("RefMod manifestは確定後に変更できません。")
        if run.status == RunStatus.SUCCEEDED.value:
            if existing is None or document != completed_document:
                raise IdempotencyConflict("RefMod成功Runの確定receiptが不足しています。")
            return self._to_snapshot(run)
        if run.status != RunStatus.OUTPUT_PENDING.value:
            raise InvalidTransition("RefMod成果物はoutput_pendingから確定してください。")
        await self._ensure_workflow_refs(scope, manifest)
        if existing is None:
            existing = ExecutionManifestRow(
                id=manifest.manifest_id, run_id=run.id,
                workspace_id=scope.workspace_id, project_id=scope.project_id,
                workflow_definition_id=manifest.workflow_definition_id,
                workflow_version_id=manifest.workflow_version_id,
                workflow_hash=manifest.workflow_hash, compiled_graph_hash=manifest.compiled_graph_hash,
                compiler_version=manifest.compiler_version, executor_kind=manifest.executor_kind,
                provider_id=manifest.provider_id, model_id=manifest.model_id,
                prompt_pin_json=manifest.prompt_pin.model_dump(mode="json") if manifest.prompt_pin else None,
                manifest_json=canonical_manifest, immutable=True,
            )
            self.session.add(existing)
            await self.session.flush()
        run.manifest_id = existing.id
        doc_params = dict(params, doc=canonical(completed_document), rev=completed_document["revision"])
        await self.session.execute(text("""UPDATE h3_production_documents
            SET document_json=CAST(:doc AS jsonb),revision=:rev,updated_at=now() WHERE id=:id"""), doc_params)
        await self.session.execute(text("""INSERT INTO h3_production_revisions(document_id,revision,document_json)
            VALUES (:id,:rev,CAST(:doc AS jsonb))"""), doc_params)
        await self.session.flush()
        return await self.transition(scope, run.id, RunStatus.SUCCEEDED,
            worker_id=lease.worker_id, fencing_token=lease.fencing_token)

    async def fail(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int, reason: str, *, quarantine: bool = False) -> RunSnapshot:
        return await self.transition(scope, run_id, RunStatus.QUARANTINED if quarantine else RunStatus.FAILED, worker_id=worker_id, fencing_token=fencing_token, reason=reason)

    async def cancel_with_lease(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int) -> RunSnapshot:
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        if run.status in {RunStatus.SUCCEEDED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value, RunStatus.QUARANTINED.value}:
            return self._to_snapshot(run)
        return await self.transition(scope, run_id, RunStatus.CANCELLED, worker_id=worker_id, fencing_token=fencing_token)

    async def _fenced_run(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int) -> Run:
        run = await self.session.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run_id).with_for_update())
        if lease is None or lease.worker_id != worker_id or lease.fencing_token != fencing_token or _utc(lease.lease_expires_at) <= datetime.now(timezone.utc):
            raise FencingError("stale or expired lease")
        return run

    async def claim_next(self, scope: ScopeContext, worker_id: str):
        if scope.role not in {MembershipRole.WORKER, MembershipRole.OWNER, MembershipRole.ADMIN}:
            raise ScopeViolation("worker scope required")
        stmt = select(Run).where(Run.status == RunStatus.QUEUED.value, *self._scope_filter(scope)).order_by(Run.created_at).limit(1).with_for_update(skip_locked=True)
        run = await self.session.scalar(stmt)
        if run is None:
            return None
        run.status = RunStatus.CLAIMED.value
        run.attempt += 1
        self._touch_run(run)
        run_lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run.id).with_for_update())
        next_fence = (run_lease.fencing_token + 1) if run_lease else 1
        expires = datetime.now(timezone.utc) + timedelta(seconds=self.lease_seconds)
        if run_lease:
            run_lease.worker_id = worker_id
            run_lease.fencing_token = next_fence
            run_lease.lease_expires_at = expires
        else:
            self.session.add(RunLease(run_id=run.id, worker_id=worker_id, fencing_token=next_fence, lease_expires_at=expires, workspace_id=run.workspace_id, project_id=run.project_id))
        self.session.add(RunAttempt(id=opaque_id("att"), run_id=run.id, attempt_number=run.attempt, status="claimed", worker_id=worker_id, fencing_token=next_fence, workspace_id=run.workspace_id, project_id=run.project_id))
        self._emit(run, "run.claimed", {"worker_id": worker_id, "fencing_token": next_fence})
        await self.session.flush()
        return run.id, worker_id, next_fence, expires

    async def heartbeat(self, scope: ScopeContext, run_id: str, worker_id: str, fencing_token: int):
        lease = await self.session.scalar(select(RunLease).where(RunLease.run_id == run_id).with_for_update())
        if lease is None or lease.worker_id != worker_id or lease.fencing_token != fencing_token or _utc(lease.lease_expires_at) <= datetime.now(timezone.utc):
            raise FencingError("stale or expired lease")
        run = await self.session.get(Run, run_id)
        if run is None:
            raise ScopeViolation("run not found")
        self._check_principal(scope, run, write=True)
        lease.heartbeat_at = datetime.now(timezone.utc)
        lease.lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=self.lease_seconds)
        return lease.lease_expires_at

    async def recover_expired(self, scope: ScopeContext | None = None) -> list[str]:
        now = datetime.now(timezone.utc)
        stmt = select(RunLease).where(RunLease.lease_expires_at <= now).with_for_update(skip_locked=True)
        if scope is not None:
            stmt = stmt.where(RunLease.workspace_id == scope.workspace_id)
            if scope.project_id is not None:
                stmt = stmt.where(RunLease.project_id == scope.project_id)
        leases = list((await self.session.scalars(stmt)).all())
        recovered: list[str] = []
        for lease in leases:
            run = await self.session.scalar(select(Run).where(Run.id == lease.run_id).with_for_update())
            if run is None or run.status not in {
                RunStatus.CLAIMED.value,
                RunStatus.RUNNING.value,
                RunStatus.OUTPUT_PENDING.value,
            }:
                continue
            previous_worker_id = lease.worker_id
            request_json = run.request_json if isinstance(run.request_json, dict) else {}
            if (run.status == RunStatus.RUNNING.value and not run.prompt_id
                    and request_json.get("generation_method") == "h3_turbo"):
                # The worker could have died during or just after the POST.
                # Cancellation does not prove that submission did not occur.
                run.status = RunStatus.QUARANTINED.value
                run.quarantine_reason = "h3_turbo_submission_uncertain"
                run.output_pending = False
                lease.worker_id = f"recovered:{opaque_id('rec')}"
                lease.lease_expires_at = now
                self._touch_run(run)
                self._emit(run, "run.quarantined", {
                    "previous_worker_id": previous_worker_id, "reason": run.quarantine_reason,
                })
                recovered.append(run.id)
                continue
            if (
                run.status == RunStatus.OUTPUT_PENDING.value
                and request_json.get("executor_kind") in {"remote_image", "remote_video"}
                and not (
                    uses_provider_lifecycle(run)
                    and run.provider_generation_id
                )
            ):
                # Output-pending rows without a durable provider task cannot
                # be safely replayed; fail closed rather than leaving an
                # unowned row that the scheduler can never claim.
                run.status = RunStatus.QUARANTINED.value
                run.quarantine_reason = "remote_generation_uncertain"
                run.provider_generation_state = "submit_uncertain"
                run.provider_next_reconcile_at = None
                run.output_pending = False
                run.prompt_id = None
                lease.worker_id = f"recovered:{opaque_id('rec')}"
                lease.lease_expires_at = now
                self._touch_run(run)
                self._emit(
                    run,
                    "run.quarantined",
                    {"previous_worker_id": previous_worker_id, "reason": run.quarantine_reason},
                )
                recovered.append(run.id)
                continue
            if run.status == RunStatus.OUTPUT_PENDING.value and not (
                uses_provider_lifecycle(run)
                and run.provider_generation_id
            ):
                if run.cancel_requested:
                    run.status = RunStatus.CANCELLED.value
                    run.output_pending = False
                    self._touch_run(run)
                    lease.worker_id = f"recovered:{opaque_id('rec')}"
                    lease.lease_expires_at = now
                    self._emit(run, "run.cancelled", {"previous_worker_id": previous_worker_id})
                    recovered.append(run.id)
                    continue
                # ローカル変換・画像ツールの CAS 公開は安全に再計算できる。
                if request_json.get("executor_kind") in {"local_media", "local_image_tool"}:
                    run.status = RunStatus.QUEUED.value
                    run.output_pending = False
                    run.prompt_id = None
                    self._touch_run(run)
                    lease.worker_id = f"recovered:{opaque_id('rec')}"
                    lease.lease_expires_at = now
                    self._emit(
                        run,
                        "run.recovered",
                        {
                            "previous_worker_id": previous_worker_id,
                            "recovery_mode": "local_recompute",
                        },
                    )
                    recovered.append(run.id)
                    continue
                # A persisted local Comfy prompt is a durable execution
                # handle. Requeue the row while retaining that prompt so a
                # fresh worker can query/poll and ingest the existing output.
                if run.prompt_id:
                    run.status = RunStatus.QUEUED.value
                    run.output_pending = False
                    self._touch_run(run)
                    lease.worker_id = f"recovered:{opaque_id('rec')}"
                    lease.lease_expires_at = now
                    self._emit(
                        run,
                        "run.recovered",
                        {
                            "previous_worker_id": previous_worker_id,
                            "recovery_mode": "prompt_reconcile",
                        },
                    )
                    recovered.append(run.id)
                else:
                    # 照合先のない完了待ちは隔離し、未所有のまま残さない。
                    run.status = RunStatus.QUARANTINED.value
                    run.quarantine_reason = "output_recovery_uncertain"
                    run.output_pending = False
                    self._touch_run(run)
                    lease.worker_id = f"recovered:{opaque_id('rec')}"
                    lease.lease_expires_at = now
                    self._emit(run, "run.quarantined", {
                        "previous_worker_id": previous_worker_id,
                        "reason": run.quarantine_reason,
                    })
                    recovered.append(run.id)
                continue
            if request_json.get("executor_kind") in {"remote_image", "remote_video"} and run.status in {
                RunStatus.RUNNING.value,
                RunStatus.OUTPUT_PENDING.value,
            }:
                if uses_provider_lifecycle(run) and run.provider_generation_id:
                    # A task id is durable evidence that the external POST
                    # was accepted.  Release the local lease and schedule a
                    # query-only reconciliation; never requeue for another
                    # paid submission.
                    run.provider_next_reconcile_at = now
                    if run.provider_generation_state is None:
                        run.provider_generation_state = "submitted"
                    run.prompt_id = None
                    lease.worker_id = f"recovered:{opaque_id('rec')}"
                    lease.lease_expires_at = now
                    self._touch_run(run)
                    self._emit(
                        run,
                        "run.provider_reconcile_required",
                        {
                            "previous_worker_id": previous_worker_id,
                            "provider_generation_id": run.provider_generation_id,
                        },
                    )
                    recovered.append(run.id)
                    continue
                # The external POST may have been accepted before the worker
                # process died.  Never auto-requeue a remote image RUNNING
                # lease, because a second worker could duplicate the request.
                run.status = RunStatus.QUARANTINED.value
                run.quarantine_reason = "remote_generation_uncertain"
                if uses_provider_lifecycle(run):
                    run.provider_generation_state = "submit_uncertain"
                    run.provider_next_reconcile_at = None
                run.cancel_requested = False
                run.output_pending = False
                run.prompt_id = None
                lease.worker_id = f"recovered:{opaque_id('rec')}"
                lease.lease_expires_at = now
                self._emit(run, "run.quarantined", {"previous_worker_id": previous_worker_id, "reason": run.quarantine_reason})
                recovered.append(run.id)
                continue
            if run.cancel_requested:
                run.status = RunStatus.CANCELLED.value
            else:
                run.status = RunStatus.QUEUED.value
            # Keep a server-persisted Comfy prompt ID across recovery.  The
            # worker uses it as a query-only resume handle; only a run that
            # crashed before submission (no prompt ID) is requeued for a new
            # graph submission.
            run.output_pending = False
            self._touch_run(run)
            lease.worker_id = f"recovered:{opaque_id('rec')}"
            lease.lease_expires_at = now
            self._emit(run, "run.recovered", {"previous_worker_id": previous_worker_id})
            recovered.append(run.id)
        await self.session.flush()
        return recovered

    async def pending_outbox(self, scope: ScopeContext | None = None, limit: int = 100) -> list[dict[str, Any]]:
        stmt = select(OutboxEvent).where(OutboxEvent.published_at.is_(None)).order_by(OutboxEvent.sequence).limit(limit)
        if scope is not None:
            stmt = stmt.where(*[OutboxEvent.workspace_id == scope.workspace_id] + ([OutboxEvent.project_id == scope.project_id] if scope.project_id else []))
        rows = list((await self.session.scalars(stmt)).all())
        return [{"event_id": event_cursor(row.sequence), "sequence": row.sequence, "cursor": event_cursor(row.sequence), "aggregate_type": row.aggregate_type, "aggregate_id": row.aggregate_id, "event_type": row.event_type, "payload": row.payload_json, "created_at": row.created_at} for row in rows]

    async def mark_outbox_published(self, event_id: str) -> None:
        sequence = parse_event_cursor(event_id)
        await self.session.execute(update(OutboxEvent).where(OutboxEvent.sequence == sequence).values(published_at=datetime.now(timezone.utc)))
        await self.session.flush()

    async def list_events(self, scope: ScopeContext, *, after: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        after_sequence = parse_event_cursor(after)
        stmt = select(RunEvent).where(RunEvent.workspace_id == scope.workspace_id, RunEvent.project_id == scope.project_id)
        if after_sequence is not None:
            stmt = stmt.where(RunEvent.sequence > after_sequence)
        stmt = stmt.order_by(RunEvent.sequence).limit(limit)
        rows = list((await self.session.scalars(stmt)).all())
        return [{"event_id": event_cursor(row.sequence), "sequence": row.sequence, "cursor": event_cursor(row.sequence), "run_id": row.run_id, "event_type": row.event_type, "status": row.status, "payload": row.payload_json, "created_at": row.created_at} for row in rows]

    async def list_workspaces(self, scope: ScopeContext) -> list[dict[str, Any]]:
        stmt = select(Workspace).join(WorkspaceMembership, WorkspaceMembership.workspace_id == Workspace.id).where(WorkspaceMembership.principal_id == scope.principal_id, Workspace.id == scope.workspace_id)
        rows = list((await self.session.scalars(stmt)).all())
        return [{"workspace_id": row.id, "label": row.name, "created_at": row.created_at} for row in rows]

    async def create_workspace(self, scope: ScopeContext, label: str) -> dict[str, Any]:
        if not scope.can_admin():
            raise ScopeViolation("workspace creation requires administrator permission")
        workspace = Workspace(id=opaque_id("wsp"), name=label)
        self.session.add(workspace)
        self.session.add(WorkspaceMembership(principal_id=scope.principal_id, workspace_id=workspace.id, role=MembershipRole.OWNER.value))
        await self.session.flush()
        return {"workspace_id": workspace.id, "label": workspace.name, "created_at": workspace.created_at}

    async def list_projects(self, scope: ScopeContext, *, workspace_id: str | None = None) -> list[dict[str, Any]]:
        if workspace_id is not None and workspace_id != scope.workspace_id:
            raise ScopeViolation("workspace is outside current scope")
        # Project discovery is workspace-scoped, not current-project-scoped.
        # The membership join is the server-owned authority for which projects
        # this principal may select; the browser never supplies a workspace or
        # role assertion to widen this query.
        stmt = (
            select(Project)
            .join(
                ProjectMembership,
                (ProjectMembership.workspace_id == Project.workspace_id)
                & (ProjectMembership.project_id == Project.id),
            )
            .where(
                ProjectMembership.principal_id == scope.principal_id,
                ProjectMembership.workspace_id == scope.workspace_id,
                Project.workspace_id == scope.workspace_id,
                Project.archived.is_(False),
            )
            .order_by(Project.created_at, Project.id)
        )
        rows = list((await self.session.scalars(stmt)).all())
        return [{"project_id": row.id, "workspace_id": row.workspace_id, "label": row.name, "created_at": row.created_at} for row in rows]

    async def get_prompt_profile_rules_enabled(self, scope: ScopeContext) -> bool:
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        project = await self.session.scalar(select(Project).where(Project.id == scope.project_id, Project.workspace_id == scope.workspace_id, Project.archived.is_(False)))
        if project is None:
            raise ScopeViolation("project is unavailable")
        return project.prompt_profile_rules_enabled

    async def set_prompt_profile_rules_enabled(self, scope: ScopeContext, enabled: bool) -> bool:
        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("project write permission is required")
        project = await self.session.scalar(select(Project).where(Project.id == scope.project_id, Project.workspace_id == scope.workspace_id, Project.archived.is_(False)).with_for_update())
        if project is None:
            raise ScopeViolation("project is unavailable")
        project.prompt_profile_rules_enabled = enabled
        await self.session.flush()
        return project.prompt_profile_rules_enabled

    async def create_project(
        self,
        scope: ScopeContext,
        workspace_id: str,
        label: str,
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        if workspace_id != scope.workspace_id:
            raise ScopeViolation("workspace is outside current scope")
        # Project creation is a workspace-admin capability.  The current
        # project role can legitimately be ``editor`` while the principal is
        # an OWNER/ADMIN of the workspace, so do not authorize from the
        # potentially narrower project scope role.
        workspace_membership = await self.session.scalar(
            select(WorkspaceMembership).where(
                WorkspaceMembership.principal_id == scope.principal_id,
                WorkspaceMembership.workspace_id == workspace_id,
            ).with_for_update()
        )
        if workspace_membership is None:
            raise ScopeViolation("workspace membership is missing")
        try:
            workspace_role = MembershipRole(workspace_membership.role)
        except (TypeError, ValueError) as exc:
            raise ScopeViolation("workspace membership role is invalid") from exc
        if workspace_role not in {MembershipRole.OWNER, MembershipRole.ADMIN}:
            raise ScopeViolation("project creation requires workspace administrator permission")
        key = _project_create_key(idempotency_key)
        label = label.strip()
        digest = body_digest({"workspace_id": workspace_id, "label": label})
        project_id = _project_create_id(scope, key)

        # A durable receipt is the idempotency authority.  The deterministic
        # project id additionally serializes two first requests that race
        # before either receipt is committed.
        existing_receipt = await self.session.scalar(
            select(ProjectCreateIdempotency)
            .where(
                ProjectCreateIdempotency.principal_id == scope.principal_id,
                ProjectCreateIdempotency.workspace_id == workspace_id,
                ProjectCreateIdempotency.key == key,
            )
            .with_for_update()
        )
        if existing_receipt is not None:
            if existing_receipt.request_digest != digest:
                raise IdempotencyConflict("project create idempotency key was reused with a different request")
            project = await self.session.scalar(
                select(Project).where(
                    Project.id == existing_receipt.project_id,
                    Project.workspace_id == workspace_id,
                )
            )
            if project is None:
                raise ScopeViolation("project create receipt points to an unavailable project")
            return {"project_id": project.id, "workspace_id": project.workspace_id, "label": project.name, "created_at": project.created_at}

        project = Project(id=project_id, workspace_id=workspace_id, name=label)
        receipt = ProjectCreateIdempotency(
            id=opaque_id("pim"),
            principal_id=scope.principal_id,
            workspace_id=workspace_id,
            project_id=project_id,
            key=key,
            request_digest=digest,
        )
        try:
            # The nested transaction keeps the outer request transaction
            # usable when another API worker wins the project/key unique race.
            async with self.session.begin_nested():
                self.session.add(project)
                await self.session.flush()
                self.session.add(
                    ProjectMembership(
                        principal_id=scope.principal_id,
                        workspace_id=workspace_id,
                        project_id=project_id,
                        role=MembershipRole.OWNER.value,
                    )
                )
                self.session.add(receipt)
                await self.session.flush()
        except IntegrityError:
            winner = await self.session.scalar(
                select(ProjectCreateIdempotency)
                .where(
                    ProjectCreateIdempotency.principal_id == scope.principal_id,
                    ProjectCreateIdempotency.workspace_id == workspace_id,
                    ProjectCreateIdempotency.key == key,
                )
                .with_for_update()
            )
            if winner is None:
                raise
            if winner.request_digest != digest:
                raise IdempotencyConflict("project create idempotency key was reused with a different request")
            project = await self.session.scalar(
                select(Project).where(
                    Project.id == winner.project_id,
                    Project.workspace_id == workspace_id,
                )
            )
            if project is None:
                raise ScopeViolation("project create receipt points to an unavailable project")
        return {"project_id": project.id, "workspace_id": project.workspace_id, "label": project.name, "created_at": project.created_at}

    @staticmethod
    def _to_snapshot(run: Run) -> RunSnapshot:
        request = getattr(run, "request_json", None) or {}
        purpose = request.get("purpose") if isinstance(request, dict) else None
        h3_application_id = request.get("h3_application_id") if isinstance(request, dict) else None
        h3_revision_id = request.get("h3_revision_id") if isinstance(request, dict) else None
        h3_plan_id = request.get("h3_plan_id") if isinstance(request, dict) else None
        video_plan_id = request.get("video_plan_id") if isinstance(request, dict) else None
        video_application_id = request.get("video_application_id") if isinstance(request, dict) else None
        video_job_id = request.get("video_job_id") if isinstance(request, dict) else None
        output_kind = request.get("output_kind") if isinstance(request, dict) else None
        output_asset_ids = tuple(request.get("output_asset_ids") or ()) if isinstance(request, dict) else ()
        output_asset_ids = tuple(item for item in output_asset_ids if isinstance(item, str))
        input_asset_ids = tuple(request.get("input_asset_ids") or ()) if isinstance(request, dict) else ()
        input_asset_ids = tuple(item for item in input_asset_ids if isinstance(item, str))
        if purpose in {"h3_base", "h3_reference", "h3_native_fl2va_proof", "h3_native_vae_proof", "h3_turbo_proof"}:
            output_kind = output_kind or "video"
        return RunSnapshot(
            run_id=run.id,
            principal_id=run.principal_id,
            workspace_id=run.workspace_id,
            project_id=run.project_id,
            idempotency_key=run.idempotency_key,
            request_digest=run.request_digest,
            request_json=request if isinstance(request, dict) else {},
            status=RunStatus(run.status),
            progress=float(getattr(run, "progress", 0.0) or 0.0),
            attempt=run.attempt,
            prompt_id=run.prompt_id,
            provider_generation_id=getattr(run, "provider_generation_id", None),
            provider_generation_state=getattr(run, "provider_generation_state", None),
            provider_execution_receipt=getattr(run, "provider_execution_receipt", None),
            provider_next_reconcile_at=getattr(run, "provider_next_reconcile_at", None),
            cancel_requested=run.cancel_requested,
            output_pending=run.output_pending,
            quarantine_reason=run.quarantine_reason,
            manifest_id=run.manifest_id,
            output_version_id=run.output_version_id,
            output_asset_ids=output_asset_ids,
            input_asset_ids=input_asset_ids,
        purpose=(
                purpose
                if purpose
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
                    "h3_native_fl2va_proof",
                    "h3_native_vae_proof",
                    "h3_official_alias_proof",
                    "h3_turbo_proof",
                }
                else None
            ),
            output_kind=output_kind if output_kind in {"image", "video", "audio"} else None,
            executor_kind=(request.get("executor_kind") if isinstance(request, dict) and request.get("executor_kind") in {"comfy", "remote_image", "remote_video", "local_media", "local_image_tool"} else "comfy"),
            provider_id=request.get("provider_id") if isinstance(request, dict) and isinstance(request.get("provider_id"), str) else None,
            model_id=request.get("model_id") if isinstance(request, dict) and isinstance(request.get("model_id"), str) else None,
            aspect_ratio=request.get("aspect_ratio") if isinstance(request, dict) and isinstance(request.get("aspect_ratio"), str) else None,
            h3_application_id=h3_application_id,
            h3_revision_id=h3_revision_id,
            h3_plan_id=h3_plan_id,
            video_plan_id=video_plan_id,
            video_application_id=video_application_id,
            video_job_id=video_job_id,
            created_at=run.created_at,
            updated_at=run.updated_at,
        )


class PostgresRunStore:
    """Request-scoped facade that commits every durable operation."""

    def __init__(self, session_factory, lease_seconds: int = 30):
        self.session_factory = session_factory
        self.lease_seconds = lease_seconds

    async def _invoke(self, callback: Callable[[PostgresRunRepository], Awaitable[T]]) -> T:
        async with self.session_factory() as session:
            try:
                result = await callback(PostgresRunRepository(session, self.lease_seconds))
                await session.commit()
                return result
            except Exception:
                await session.rollback()
                raise

    async def create_run(self, scope, request, *, idempotency_key, enqueue=True):
        # PostgreSQL repository creates queued runs by design.  ``enqueue`` is
        # retained as a contract-compatible parameter for API callers.
        return await self._invoke(lambda repo: repo.create_run(scope, request, idempotency_key))

    async def get_run_by_idempotency(self, scope, idempotency_key):
        return await self._invoke(lambda repo: repo.get_run_by_idempotency(scope, idempotency_key))

    async def create_asset(self, scope, metadata):
        return await self._invoke(lambda repo: repo.create_asset(scope, metadata))

    async def rename_asset(self, scope, asset_id, label):
        return await self._invoke(lambda repo: repo.rename_asset(scope, asset_id, label))

    async def resolve_asset_metadata(self, scope, asset_id):
        return await self._invoke(lambda repo: repo.resolve_asset_metadata(scope, asset_id))

    async def resolve_output_version_generation_result(self, scope, output_version_id, **kwargs):
        return await self._invoke(lambda repo: repo.resolve_output_version_generation_result(scope, output_version_id, **kwargs))

    async def resolve_output_version_provenance(self, scope, output_version_id, **kwargs):
        return await self._invoke(lambda repo: repo.resolve_output_version_provenance(scope, output_version_id, **kwargs))

    async def resolve_output_version_source(self, scope, output_version_id):
        return await self._invoke(
            lambda repo: repo.resolve_output_version_source(
                scope,
                output_version_id,
            )
        )

    async def resolve_output_version_parent(self, scope, output_version_id):
        return await self._invoke(
            lambda repo: repo.resolve_output_version_parent(scope, output_version_id)
        )

    async def resolve_output_version_parents(self, scope, output_version_ids):
        return await self._invoke(lambda repo: repo.resolve_output_version_parents(scope, list(output_version_ids)))

    async def set_output_versions_hidden(self, scope, output_version_ids, hidden):
        return await self._invoke(lambda repo: repo.set_output_versions_hidden(scope, list(output_version_ids), hidden))

    async def list_hidden_output_versions(self, scope):
        return await self._invoke(lambda repo: repo.list_hidden_output_versions(scope))

    async def resolve_output_version_reference(self, scope, output_version_id, *, expected_checksum=None, expected_media=None):
        return await self._invoke(
            lambda repo: repo.resolve_output_version_reference(
                scope,
                output_version_id,
                expected_checksum=expected_checksum,
                expected_media=expected_media,
            )
        )

    async def resolve_output_version_actual_seed(
        self, scope, output_version_id, *, expected_run_id, expected_asset_id, expected_checksum
    ):
        return await self._invoke(
            lambda repo: repo.resolve_output_version_actual_seed(
                scope,
                output_version_id,
                expected_run_id=expected_run_id,
                expected_asset_id=expected_asset_id,
                expected_checksum=expected_checksum,
            )
        )

    async def resolve_h3_media_metadata(self, scope, *, source_type, source_id, expected_checksum=None):
        return await self._invoke(
            lambda repo: repo.resolve_h3_media_metadata(
                scope,
                source_type=source_type,
                source_id=source_id,
                expected_checksum=expected_checksum,
            )
        )

    async def list_asset_checksums(self, scope=None):
        # Internal worker maintenance path; callers cannot request this
        # through the public API and therefore do not receive raw storage
        # paths or asset metadata.
        return await self._invoke(lambda repo: repo.list_asset_checksums(scope))
    async def list_drawing_plan_checksums(self, scope=None):
        # Internal worker maintenance path; callers cannot request this
        # through the public API and therefore do not receive raw storage
        # paths, manuscript text, or asset metadata.
        return await self._invoke(lambda repo: repo.list_drawing_plan_checksums(scope))

    async def ingest_output(self, scope, run_id, worker_id, fencing_token, manifest, asset_metadata):
        return await self._invoke(
            lambda repo: repo.ingest_output(
                scope,
                run_id,
                worker_id,
                fencing_token,
                manifest,
                asset_metadata,
            )
        )

    async def get_run(self, scope, run_id):
        return await self._invoke(lambda repo: repo.get_run(scope, run_id))

    async def list_runs(self, scope, *, limit=100, cursor=None):
        return await self._invoke(lambda repo: repo.list_runs(scope, limit=limit, cursor=cursor))

    async def list_runs_for_image_tool_batch(self, scope, batch_id):
        return await self._invoke(lambda repo: repo.list_runs_for_image_tool_batch(scope, batch_id))

    async def creation_artifact_run_summaries(self, scope, artifact_ids):
        if not artifact_ids:
            return {}
        return await self._invoke(lambda repo: repo.creation_artifact_run_summaries(scope, artifact_ids))

    async def list_runs_for_creation_artifact(self, scope, artifact_id, *, limit=200):
        return await self._invoke(lambda repo: repo.list_runs_for_creation_artifact(scope, artifact_id, limit=limit))

    async def list_runs_for_sequence(self, scope, scenario_id, scene_ids):
        return await self._invoke(lambda repo: repo.list_runs_for_sequence(scope, scenario_id, list(scene_ids)))

    async def latest_run_for_creation_artifact(self, scope, artifact_id):
        return await self._invoke(lambda repo: repo.latest_run_for_creation_artifact(scope, artifact_id))

    async def count_runs_for_creation_artifact(self, scope, artifact_id, *, successful_only=False):
        return await self._invoke(lambda repo: repo.count_runs_for_creation_artifact(scope, artifact_id, successful_only=successful_only))

    async def latest_successful_output_for_creation_artifact(self, scope, artifact_id):
        return await self._invoke(lambda repo: repo.latest_successful_output_for_creation_artifact(scope, artifact_id))

    async def cancel(self, scope, run_id):
        return await self._invoke(lambda repo: repo.cancel(scope, run_id))

    async def is_comfy_output_recovery(self, scope, run_id, prompt_id):
        return await self._invoke(lambda repo: repo.is_comfy_output_recovery(scope, run_id, prompt_id))

    async def get_h3_official_alias_output_recovery(self, scope, run_id, prompt_id):
        return await self._invoke(lambda repo: repo.get_h3_official_alias_output_recovery(scope, run_id, prompt_id))

    async def resume_h3_official_alias_output(self, scope, run_id, prompt_id, idempotency_key, expected_sha256):
        return await self._invoke(lambda repo: repo.resume_h3_official_alias_output(scope, run_id, prompt_id, idempotency_key, expected_sha256))

    async def get_comfy_output_recovery_sha256(self, scope, run_id, prompt_id):
        return await self._invoke(lambda repo: repo.get_comfy_output_recovery_sha256(scope, run_id, prompt_id))

    async def resume_comfy_output(self, scope, run_id, prompt_id, idempotency_key, expected_sha256):
        return await self._invoke(lambda repo: repo.resume_comfy_output(scope, run_id, prompt_id, idempotency_key, expected_sha256))

    async def resume_provider_result(self, scope, run_id):
        return await self._invoke(lambda repo: repo.resume_provider_result(scope, run_id))

    async def retry(self, scope, run_id):
        return await self._invoke(lambda repo: repo.retry(scope, run_id))

    async def claim_next(self, scope, worker_id):
        return await self._invoke(lambda repo: repo.claim_next(scope, worker_id))

    async def heartbeat(self, scope, run_id, worker_id, fencing_token):
        return await self._invoke(lambda repo: repo.heartbeat(scope, run_id, worker_id, fencing_token))

    async def recover_expired(self, scope=None):
        return await self._invoke(lambda repo: repo.recover_expired(scope))

    async def set_progress(self, scope, run_id, worker_id, fencing_token, progress):
        return await self._invoke(
            lambda repo: repo.set_progress(scope, run_id, worker_id, fencing_token, progress)
        )

    async def transition(self, scope, run_id, target, **kwargs):
        return await self._invoke(lambda repo: repo.transition(scope, run_id, target, **kwargs))

    async def set_prompt_id(self, scope, run_id, worker_id, fencing_token, prompt_id):
        return await self._invoke(lambda repo: repo.set_prompt_id(scope, run_id, worker_id, fencing_token, prompt_id))

    async def record_h3_turbo_execution_receipt(self, scope, run_id, worker_id, fencing_token, receipt):
        return await self._invoke(lambda repo: repo.record_h3_turbo_execution_receipt(scope, run_id, worker_id, fencing_token, receipt))

    async def get_h3_turbo_execution_receipt(self, scope, run_id):
        return await self._invoke(lambda repo: repo.get_h3_turbo_execution_receipt(scope, run_id))

    async def record_fl2va_pre_submit(self, scope, run_id, worker_id, fencing_token, evidence):
        return await self._invoke(lambda repo: repo.record_fl2va_pre_submit(scope, run_id, worker_id, fencing_token, evidence))

    async def set_fl2va_prompt_id(self, scope, run_id, worker_id, fencing_token, prompt_id, graph_hash):
        return await self._invoke(lambda repo: repo.set_fl2va_prompt_id(scope, run_id, worker_id, fencing_token, prompt_id, graph_hash))

    async def mark_provider_submitting(self, scope, run_id, worker_id, fencing_token, *, next_reconcile_at=None, state=None):
        return await self._invoke(
            lambda repo: repo.mark_provider_submitting(
                scope,
                run_id,
                worker_id,
                fencing_token,
                next_reconcile_at=next_reconcile_at,
                state=state,
            )
        )

    async def mark_provider_submit_uncertain(self, scope, run_id, worker_id, fencing_token):
        return await self._invoke(
            lambda repo: repo.mark_provider_submit_uncertain(
                scope, run_id, worker_id, fencing_token
            )
        )

    async def bind_provider_generation(
        self,
        scope,
        run_id,
        worker_id,
        fencing_token,
        provider_generation_id,
        *,
        provider_generation_state="submitted",
        next_reconcile_at=None,
        state=None,
        provider_execution_receipt=None,
    ):
        return await self._invoke(
            lambda repo: repo.bind_provider_generation(
                scope,
                run_id,
                worker_id,
                fencing_token,
                provider_generation_id,
                provider_generation_state=provider_generation_state,
                next_reconcile_at=next_reconcile_at,
                state=state,
                provider_execution_receipt=provider_execution_receipt,
            )
        )

    async def record_provider_observation(
        self,
        scope,
        run_id,
        worker_id,
        fencing_token,
        provider_generation_state,
        *,
        provider_generation_id=None,
        next_reconcile_at=None,
        state=None,
    ):
        return await self._invoke(
            lambda repo: repo.record_provider_observation(
                scope,
                run_id,
                worker_id,
                fencing_token,
                provider_generation_state,
                provider_generation_id=provider_generation_id,
                next_reconcile_at=next_reconcile_at,
                state=state,
            )
        )

    async def defer_provider_reconcile(
        self,
        scope,
        run_id,
        worker_id,
        fencing_token,
        next_reconcile_at,
        *,
        provider_generation_id=None,
    ):
        return await self._invoke(
            lambda repo: repo.defer_provider_reconcile(
                scope,
                run_id,
                worker_id,
                fencing_token,
                next_reconcile_at,
                provider_generation_id=provider_generation_id,
            )
        )

    async def claim_provider_reconcile_next(self, scope, worker_id, *, now=None):
        return await self._invoke(
            lambda repo: repo.claim_provider_reconcile_next(scope, worker_id, now=now)
        )

    async def mark_output_pending(self, scope, run_id, worker_id, fencing_token):
        return await self._invoke(lambda repo: repo.mark_output_pending(scope, run_id, worker_id, fencing_token))

    async def complete(self, scope, run_id, worker_id, fencing_token, output_version_id):
        return await self._invoke(lambda repo: repo.complete(scope, run_id, worker_id, fencing_token, output_version_id))

    async def complete_runtime_artifact(self, scope, lease, *, manifest, artifact_receipt):
        return await self._invoke(lambda repo: repo.complete_runtime_artifact(
            scope, lease, manifest=manifest, artifact_receipt=artifact_receipt))

    async def fail(self, scope, run_id, worker_id, fencing_token, reason, *, quarantine=False):
        return await self._invoke(lambda repo: repo.fail(scope, run_id, worker_id, fencing_token, reason, quarantine=quarantine))

    async def cancel_with_lease(self, scope, run_id, worker_id, fencing_token):
        return await self._invoke(lambda repo: repo.cancel_with_lease(scope, run_id, worker_id, fencing_token))

    async def list_events(self, scope, *, after=None, limit=100):
        return await self._invoke(lambda repo: repo.list_events(scope, after=after, limit=limit))

    async def list_workspaces(self, scope):
        return await self._invoke(lambda repo: repo.list_workspaces(scope))

    async def create_workspace(self, scope, label):
        return await self._invoke(lambda repo: repo.create_workspace(scope, label))

    async def list_projects(self, scope, *, workspace_id=None):
        return await self._invoke(lambda repo: repo.list_projects(scope, workspace_id=workspace_id))

    async def get_prompt_profile_rules_enabled(self, scope):
        return await self._invoke(lambda repo: repo.get_prompt_profile_rules_enabled(scope))

    async def set_prompt_profile_rules_enabled(self, scope, enabled):
        return await self._invoke(lambda repo: repo.set_prompt_profile_rules_enabled(scope, enabled))

    async def create_project(self, scope, workspace_id, label, *, idempotency_key):
        return await self._invoke(
            lambda repo: repo.create_project(
                scope,
                workspace_id,
                label,
                idempotency_key=idempotency_key,
            )
        )

    async def pending_outbox(self, scope=None, limit=100):
        return await self._invoke(lambda repo: repo.pending_outbox(scope, limit))

    async def mark_outbox_published(self, event_id):
        return await self._invoke(lambda repo: repo.mark_outbox_published(event_id))


__all__ = ["PostgresRunRepository", "PostgresRunStore"]

