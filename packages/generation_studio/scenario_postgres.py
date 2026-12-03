"""Durable Scenario/Situation facade backed by existing PostgreSQL Canvas rows.

Scenario does not introduce a second queue or a SQLite database.  A scenario
or situation is stored as an immutable, scoped CanvasRevision JSON payload;
scene Runs, manifests, CAS assets, and Gallery rows remain owned by the
existing Run/Worker/Core services.  The facade delegates semantic validation
and selection capture to :mod:`scenario` and adds only async persistence and
restart hydration.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from .domain import ScopeContext, ScopeViolation, opaque_id
from .scenario import (
    InMemoryScenarioStore,
    ScenarioConflict,
    ScenarioService,
    ScenarioSnapshot,
    ScenarioStatus,
    SceneOutput,
    Situation,
    Story,
    normalize_story,
)


PROVISIONAL_INTENT_STALE_SECONDS = 60.0


def _json(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _checksum(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_CANVAS_SERVER_ONLY_KEYS = frozenset(
    {
        "provider_id",
        "provider_model_id",
        "external_model_id",
        "novelai_api_model_id",
        "workflow_binding",
        "workflow_definition_id",
        "workflow_version_id",
        "workflow_hash",
        "compiled_graph_hash",
        "compiler_version",
        # Canvas deliberately rejects graph/file-shaped keys.  Scenario
        # semantic state never needs these values; concrete workflow refs stay
        # on the immutable Run/ExecutionManifest rows.
        "graph",
        "nodes",
        "edges",
        "workflow",
        "path",
        "url",
    }
)


def _canvas_payload(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _canvas_payload(child)
            for key, child in value.items()
            if str(key) not in _CANVAS_SERVER_ONLY_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_canvas_payload(child) for child in value]
    return value


class PostgresScenarioService:
    """Async production adapter for the typed ScenarioService.

    The semantic service remains process-local only as a validation/cache
    layer.  Every aggregate mutation is appended to a scoped immutable Canvas
    revision before the API reports success, and ``get``/list methods hydrate
    from PostgreSQL so API restart does not lose drafts, situations, scene run
    history, or the pinned image selection.
    """

    is_fake = False

    def __init__(self, session_factory: Any, *, selection_resolver: Any = None) -> None:
        if session_factory is None:
            raise ValueError("PostgresScenarioService requires a session factory")
        self.session_factory = session_factory
        self._scope: ScopeContext | None = None
        self._service = ScenarioService(store=InMemoryScenarioStore(), selection_resolver=selection_resolver)
        # One semantic cache per tenant scope.  Sharing a single
        # InMemoryScenarioStore across scoped views would let a hydrated
        # project leak into a later request even though the Canvas rows are
        # correctly filtered in PostgreSQL.
        self._services: dict[tuple[str, str, str, str, int], ScenarioService] = {}
        self._loaded: set[tuple[str, str, str, str, int]] = set()
        # Hydration and restart recovery have different lifecycles.  A scope
        # can be fully hydrated while a fresh provisional queue intent is
        # still inside the normal Scenario -> Run submission window.  Keep a
        # separate pending marker so a later request in the same process can
        # re-evaluate that intent after the stale threshold without reloading
        # the whole aggregate.
        self._recovery_pending: set[tuple[str, str, str, str, int]] = set()

    @property
    def selection_resolver(self) -> Any:
        return self._service.selection_resolver

    @selection_resolver.setter
    def selection_resolver(self, value: Any) -> None:
        self._service.selection_resolver = value

    def for_scope(self, scope: ScopeContext) -> "PostgresScenarioService":
        view = PostgresScenarioService.__new__(PostgresScenarioService)
        view.session_factory = self.session_factory
        view._scope = scope
        # Role is part of the cache key.  An owner/admin view may hydrate
        # project-wide rows; reusing that service after the same principal is
        # downgraded to viewer would otherwise retain rows that the narrower
        # SQL predicate must not expose.
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", scope.role.value, int(scope.policy_version))
        services = getattr(self, "_services", {})
        service = services.get(key)
        if service is None:
            service = ScenarioService(
                store=InMemoryScenarioStore(),
                selection_resolver=self._service.selection_resolver,
            )
            services[key] = service
        view._service = service
        view._services = services
        view._loaded = self._loaded
        view._recovery_pending = self._recovery_pending
        return view

    with_scope = for_scope
    bind_scope = for_scope

    def _require_scope(self, scope: ScopeContext | None = None) -> ScopeContext:
        current = scope or self._scope
        if current is None or current.project_id is None:
            raise ScopeViolation("Scenario requires a project scope")
        return current

    def _require_write(self, scope: ScopeContext | None = None) -> ScopeContext:
        current = self._require_scope(scope)
        if not current.can_write() and current.role.value != "worker":
            raise ScopeViolation("Scenario mutation requires editor access")
        return current

    @staticmethod
    def _marker(graph_json: Any) -> tuple[str, str, dict[str, Any]] | None:
        if not isinstance(graph_json, Mapping):
            return None
        for raw_node in graph_json.get("nodes", ()):
            if not isinstance(raw_node, Mapping):
                continue
            payload = raw_node.get("payload")
            if not isinstance(payload, Mapping):
                continue
            for kind, key in (("generation_scenario", "id"), ("generation_situation", "id")):
                value = payload.get(kind)
                if isinstance(value, Mapping) and isinstance(value.get(key), str):
                    return kind, str(value[key]), dict(value)
        return None

    async def _rows(self, scope: ScopeContext) -> list[tuple[Any, Any]]:
        from sqlalchemy import select
        from .models import Canvas, CanvasRevision

        async with self.session_factory() as session:
            predicates = [Canvas.workspace_id == scope.workspace_id, Canvas.project_id == scope.project_id]
            if scope.role.value not in {"owner", "admin", "worker"}:
                predicates.append(Canvas.principal_id == scope.principal_id)
            canvases = (
                await session.scalars(
                    select(Canvas)
                    .where(*predicates)
                    .order_by(Canvas.updated_at, Canvas.id)
                )
            ).all()
            result: list[tuple[Any, Any]] = []
            for canvas in canvases:
                revision = await session.scalar(
                    select(CanvasRevision)
                    .where(
                        CanvasRevision.canvas_id == canvas.id,
                        CanvasRevision.workspace_id == scope.workspace_id,
                        CanvasRevision.project_id == scope.project_id,
                    )
                    .order_by(CanvasRevision.revision.desc())
                )
                if revision is not None:
                    result.append((canvas, revision))
            return result

    async def _load_scope(self, scope: ScopeContext) -> None:
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", scope.role.value, int(scope.policy_version))
        first_hydration = key not in self._loaded
        refreshed_rows: list[tuple[Any, Any]] | None = None
        if first_hydration:
            for _canvas, revision in await self._rows(scope):
                marker = self._marker(getattr(revision, "graph_json", {}))
                if marker is None:
                    continue
                kind, marker_id, payload = marker
                if kind == "generation_situation":
                    if payload.get("source") == "deleted":
                        continue
                    self._service.store.situations[marker_id] = Situation.model_validate(payload)
                    continue
                try:
                    snapshot = ScenarioSnapshot.model_validate(payload)
                except (TypeError, ValueError):
                    continue
                self._attach_snapshot(snapshot)
            # Mark hydration complete only after all rows were parsed.  If a
            # transient database/validation error escapes, the next request
            # retries the complete load instead of being suppressed by a
            # half-populated cache.
            self._loaded.add(key)
        else:
            # The worker owns Run/OutputVersion state and may finish a scene
            # between two API requests.  Canvas revisions are immutable, so a
            # loaded process must still hydrate the newest revision before it
            # serves a GET; otherwise the in-process semantic cache would keep
            # returning ``queued`` forever after another request reconciled
            # the same Scenario.
            refreshed_rows = await self._rows(scope)
            for _canvas, revision in refreshed_rows:
                marker = self._marker(getattr(revision, "graph_json", {}))
                if marker is None:
                    continue
                kind, marker_id, payload = marker
                if kind == "generation_situation":
                    if payload.get("source") == "deleted":
                        continue
                    self._service.store.situations[marker_id] = Situation.model_validate(payload)
                    continue
                try:
                    snapshot = ScenarioSnapshot.model_validate(payload)
                except (TypeError, ValueError):
                    continue
                self._attach_snapshot(snapshot)
        # A process can die after the canonical Run transaction commits but
        # before the request handler appends its reconciliation revision.  Use
        # the durable idempotency relationship during hydration to repair that
        # gap before exposing the aggregate to the next request.
        # Read-only viewers must still be able to hydrate queued/running
        # aggregates.  They may observe the last immutable revision, but may
        # not append a reconciliation revision; an editor/admin/worker request
        # will perform the repair on its next write-capable hydration.
        if not scope.can_write() and scope.role.value != "worker":
            return
        # A fresh provisional intent is safe to leave queued for the original
        # submitter.  Keep recovery scheduled independently from hydration so
        # the same process will revisit it once the intent is stale.
        if first_hydration:
            self._recovery_pending.add(key)
        # Reconciliation is intentionally attempted on every write-capable
        # refresh, not only while ``_recovery_pending`` is set.  The marker
        # tracks provisional handoff retries, whereas a worker may complete a
        # canonical Run long after that marker was cleared; a later GET must
        # still project the terminal Run/OutputVersion state.
        # Reuse the refresh read for already-hydrated scopes.  The first
        # hydration intentionally keeps the historical two-read recovery
        # sequence (the second read observes a just-committed Run handoff).
        pending = await self._reconcile_scope(scope, rows=refreshed_rows)
        if pending:
            self._recovery_pending.add(key)
        else:
            self._recovery_pending.discard(key)

    @staticmethod
    def _status_value(value: Any) -> str:
        raw = getattr(value, "value", value)
        return str(raw or "")

    async def _reconcile_scope(self, scope: ScopeContext, *, rows: list[tuple[Any, Any]] | None = None) -> bool:
        """Repair queued scene intents and report whether retry is pending.

        ``True`` means at least one provisional intent is still inside the
        normal queue-submission window and must be checked by a later
        write-capable request.  A canonical ID that already matches the
        persisted record can still append a revision when the worker has
        advanced its Run status or committed an OutputVersion.
        """
        pending = False
        for _canvas, revision in (rows if rows is not None else await self._rows(scope)):
            marker = self._marker(getattr(revision, "graph_json", {}))
            if not marker or marker[0] != "generation_scenario":
                continue
            try:
                snapshot = ScenarioSnapshot.model_validate(marker[2])
            except (TypeError, ValueError):
                continue
            if self._status_value(snapshot.status) not in {"queued", "running"} and not any(
                scene.latest_run is not None
                and self._status_value(scene.latest_run.status) in {"queued", "claimed", "running", "output_pending"}
                for scene in snapshot.scenes
            ):
                continue
            records: list[dict[str, Any]] = []
            for scene in snapshot.scenes:
                latest = scene.latest_run
                if latest is None:
                    continue
                canonical = await self._canonical_run_for_key(scope, latest.request.idempotency_key)
                if canonical is not None:
                    # The idempotency row is the only durable bridge from a
                    # Scenario's provisional request to the canonical Run.
                    # Reconcile both the ID and the Run lifecycle/output
                    # projection in one immutable Scenario revision.  The
                    # worker remains the sole owner of Run/OutputVersion
                    # writes; this read path only copies those canonical IDs.
                    projection = await self._canonical_run_projection(scope, canonical)
                    item: dict[str, Any] = {"scene_ordinal": scene.ordinal, "run_id": canonical}
                    if projection is not None:
                        item.update(projection)
                    records.append(item)
                else:
                    created_at = latest.created_at
                    if created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=timezone.utc)
                    age_seconds = (datetime.now(timezone.utc) - created_at).total_seconds()
                    # A missing idempotency row during the short normal
                    # submission window is not proof of a crash: another API
                    # worker may still be between the Scenario intent commit
                    # and Run commit.  Only stale provisional intents are
                    # converted to retryable failure.
                    if age_seconds < PROVISIONAL_INTENT_STALE_SECONDS:
                        pending = True
                        continue
                    records.append({"scene_ordinal": scene.ordinal, "error": "run intent has not committed"})
            if records:
                await self._apply_reconciliation(scope, snapshot, records)
        return pending

    async def _canonical_run_projection(self, scope: ScopeContext, run_id: str) -> dict[str, Any] | None:
        """Read one scoped Run and its immutable OutputVersion projection.

        Scenario never creates a second execution record.  This helper reads
        the canonical Run lifecycle and, when present, the OutputVersion's
        asset binding so a subsequent Scenario GET can expose real lineage.
        The query is deliberately scoped by workspace/project (and principal
        for viewer-like roles) even though the idempotency lookup already
        performed the same authorization check.
        """

        from sqlalchemy import select
        from .models import OutputVersion, Run

        async with self.session_factory() as session:
            predicates = [
                Run.id == run_id,
                Run.workspace_id == scope.workspace_id,
                Run.project_id == scope.project_id,
            ]
            if scope.role.value not in {"owner", "admin", "worker"}:
                predicates.append(Run.principal_id == scope.principal_id)
            run = await session.scalar(select(Run).where(*predicates))
            if run is None:
                return None
            run_status = self._status_value(run.status)
            # A quarantined/failed Run can retain an intermediate output
            # reference from a rolled-back or duplicate-ingest attempt. Only
            # a terminal success may become a Scenario SceneOutput.
            output_version_id = run.output_version_id if run_status in {"succeeded", "completed"} else None
            output_version = None
            if isinstance(output_version_id, str) and output_version_id:
                output_predicates = [
                    OutputVersion.id == output_version_id,
                    OutputVersion.workspace_id == scope.workspace_id,
                    OutputVersion.project_id == scope.project_id,
                ]
                output_version = await session.scalar(select(OutputVersion).where(*output_predicates))
            projection: dict[str, Any] = {
                "run_status": run_status or "queued",
                # Do not claim the output boundary until the immutable
                # OutputVersion row is visible as well as Run.output_version_id.
                "output_version_id": None,
            }
            if output_version is not None:
                projection["output_version_id"] = str(output_version.id)
                projection["asset_id"] = str(output_version.asset_id) if output_version.asset_id else None
                # Keep metadata narrow and lexical-safe.  Full provider
                # provenance remains on OutputVersion; Scenario only needs a
                # stable receipt for UI/retrieval and must not copy paths or
                # secret-bearing provider payloads into Canvas JSON.
                projection["output_metadata"] = {
                    "checksum": str(output_version.checksum),
                    "version": int(output_version.version),
                }
            return projection

    async def _canonical_run_for_key(self, scope: ScopeContext, idempotency_key: str) -> str | None:
        from sqlalchemy import select
        from .models import IdempotencyKey, Run

        async with self.session_factory() as session:
            predicates = [
                IdempotencyKey.workspace_id == scope.workspace_id,
                IdempotencyKey.project_id == scope.project_id,
                IdempotencyKey.key == idempotency_key,
            ]
            if scope.role.value not in {"owner", "admin", "worker"}:
                predicates.append(IdempotencyKey.principal_id == scope.principal_id)
            idem = await session.scalar(select(IdempotencyKey).where(*predicates))
            if idem is None or not isinstance(idem.response_json, Mapping):
                return None
            run_id = idem.response_json.get("run_id")
            if not isinstance(run_id, str):
                return None
            run = await session.scalar(
                select(Run).where(
                    Run.id == run_id,
                    Run.workspace_id == scope.workspace_id,
                    Run.project_id == scope.project_id,
                )
            )
            return run.id if run is not None else None

    def _attach_snapshot(self, snapshot: ScenarioSnapshot) -> None:
        self._service.store.save_scenario(snapshot)
        story = normalize_story(snapshot.story or {}, snapshot.scene_count)
        # ScenarioService intentionally keeps this state private; the durable
        # adapter is the same package and uses the typed state shape for reload
        # hydration rather than rebuilding a second semantic implementation.
        from .scenario import _ScenarioState, ImageSelectionSnapshot

        selection = None
        if snapshot.scenes:
            latest = snapshot.scenes[0].latest_run
            if latest is not None:
                selection = ImageSelectionSnapshot.model_validate(latest.request.selection.model_dump(mode="python"))
        self._service._states[snapshot.id] = _ScenarioState(snapshot=snapshot, baseline_story=story, default_selection=selection)

    async def _find(self, scope: ScopeContext, kind: str, marker_id: str) -> tuple[Any, Any] | None:
        for canvas, revision in await self._rows(scope):
            marker = self._marker(getattr(revision, "graph_json", {}))
            if marker and marker[0] == kind and marker[1] == marker_id:
                return canvas, revision
        return None

    async def _persist(self, scope: ScopeContext, kind: str, marker_id: str, title: str, payload: Mapping[str, Any], existing: tuple[Any, Any] | None = None) -> None:
        from .models import Canvas, CanvasRevision
        from .canvas import CanvasGraph, CanvasNode

        safe_payload = _canvas_payload(copy.deepcopy(dict(payload)))
        node_payload = {kind: safe_payload}
        graph = CanvasGraph(
            nodes=(CanvasNode(kind="storyboard", title=title[:240] or "Scenario", instruction="server-owned generation scenario", payload=node_payload),),
            edges=(),
            groups=(),
        )
        graph_json = graph.model_dump(mode="json")
        async with self.session_factory() as session:
            canvas = existing[0] if existing else None
            if canvas is None:
                canvas = Canvas(
                    id=opaque_id("cvs"),
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    title=title[:240] or "Scenario",
                    brief="Generation Studio Scenario",
                    status="active",
                )
                session.add(canvas)
                await session.flush()
                previous = None
                revision_number = 0
            else:
                # `_find` returns rows from a read-only session.  Rehydrate
                # both ORM objects in the write transaction instead of
                # mutating detached instances that SQLAlchemy would not flush.
                canvas = await session.get(Canvas, existing[0].id)
                if canvas is None:
                    raise ScopeViolation("Scenario aggregate is outside the current scope")
                previous = await session.get(CanvasRevision, existing[1].id)
                revision_number = int(getattr(previous, "revision", 0))
            revision = CanvasRevision(
                id=opaque_id("cvr"),
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                canvas_id=canvas.id,
                revision=revision_number + 1,
                parent_revision_id=getattr(previous, "id", None),
                graph_json=graph_json,
                change_summary_json=[kind],
                checksum=_checksum(graph_json),
                created_by="system",
                immutable=True,
            )
            session.add(revision)
            # Canvas.current_revision_id has a composite FK back to the
            # revision row.  SQLAlchemy has no relationship metadata for this
            # server-owned pair, so explicitly flush the revision first; a
            # single unordered flush can otherwise UPDATE canvases before
            # INSERTing the referenced revision on PostgreSQL.
            await session.flush()
            canvas.title = title[:240] or "Scenario"
            canvas.current_revision_id = revision.id
            canvas.current_revision_checksum = revision.checksum
            canvas.updated_at = datetime.now(timezone.utc)
            await session.commit()

    async def list_situations(self) -> list[dict[str, Any]]:
        scope = self._require_scope()
        await self._load_scope(scope)
        return self._service.store.list_situations()

    async def get_situation(self, situation_id: str) -> dict[str, Any] | None:
        scope = self._require_scope()
        await self._load_scope(scope)
        return self._service.store.get_situation(situation_id)

    async def save_situation(self, payload: Mapping[str, Any], situation_id: str | None = None) -> dict[str, Any]:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.store.save_situation(payload, situation_id)
        await self._persist(scope, "generation_situation", str(result["id"]), str(result.get("title") or "Situation"), result, await self._find(scope, "generation_situation", str(result["id"])))
        return result

    async def delete_situation(self, situation_id: str) -> bool:
        scope = self._require_write()
        await self._load_scope(scope)
        deleted = self._service.store.delete_situation(situation_id)
        if deleted:
            # Canvas revisions are immutable; mark the aggregate archived
            # rather than deleting historical story evidence.
            current = await self._find(scope, "generation_situation", str(situation_id))
            if current:
                payload = dict(self._service.store.get_situation(situation_id) or {"id": situation_id, "title": "Deleted", "summary": "", "source": "deleted", "story": {}})
                payload["source"] = "deleted"
                await self._persist(scope, "generation_situation", str(situation_id), "Deleted Situation", payload, current)
        return deleted

    async def reset_situation(self, situation_id: str) -> dict[str, Any]:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.store.reset_situation(situation_id)
        await self._persist(scope, "generation_situation", str(situation_id), str(result.get("title") or "Situation"), result, await self._find(scope, "generation_situation", str(situation_id)))
        return result

    async def set_situation_pinned(self, situation_id: str, pinned: bool) -> dict[str, Any]:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.store.set_situation_pinned(situation_id, pinned)
        await self._persist(scope, "generation_situation", str(situation_id), str(result.get("title") or "Situation"), result, await self._find(scope, "generation_situation", str(situation_id)))
        return result

    async def create_draft(self, **payload: Any) -> ScenarioSnapshot:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.create_draft(**payload)
        await self._persist(scope, "generation_scenario", result.id, result.title or "Scenario", result.model_dump(mode="json"), await self._find(scope, "generation_scenario", result.id))
        return result

    create = create_draft
    create_story_draft = create_draft
    create_album = create_draft

    async def get(self, scenario_id: str) -> ScenarioSnapshot | None:
        scope = self._require_scope()
        await self._load_scope(scope)
        return self._service.get(scenario_id)

    get_scenario = get

    async def edit_story(self, scenario_id: str, story: Mapping[str, Any] | Story) -> ScenarioSnapshot:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.edit_story(scenario_id, story)
        await self._persist(scope, "generation_scenario", result.id, result.title or "Scenario", result.model_dump(mode="json"), await self._find(scope, "generation_scenario", result.id))
        return result

    save_story_edit = edit_story

    async def generate(self, scenario_id: str, **payload: Any) -> ScenarioSnapshot:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.generate(scenario_id, **payload)
        await self._persist(scope, "generation_scenario", result.id, result.title or "Scenario", result.model_dump(mode="json"), await self._find(scope, "generation_scenario", result.id))
        return result

    start_generation = generate

    async def regenerate_scene(self, scenario_id: str, ordinal: int, **payload: Any) -> ScenarioSnapshot:
        scope = self._require_write()
        await self._load_scope(scope)
        result = self._service.regenerate_scene(scenario_id, ordinal, **payload)
        await self._persist(scope, "generation_scenario", result.id, result.title or "Scenario", result.model_dump(mode="json"), await self._find(scope, "generation_scenario", result.id))
        return result

    regenerate_page = regenerate_scene

    async def reconcile_queued_runs(self, snapshot: ScenarioSnapshot, queued: list[Mapping[str, Any]]) -> ScenarioSnapshot:
        """Replace provisional scene run IDs with canonical Run IDs.

        Scenario drafting intentionally happens before queue submission, but
        the PostgreSQL Run repository owns ID allocation.  This reconciliation
        step is called immediately after each batch submit and appends a new
        immutable Canvas revision, preserving partial success/failure without
        leaving synthetic IDs as lineage references.
        """

        scope = self._require_write()
        await self._load_scope(scope)
        return await self._apply_reconciliation(scope, snapshot, queued)

    async def _apply_reconciliation(
        self,
        scope: ScopeContext,
        snapshot: ScenarioSnapshot,
        queued: list[Mapping[str, Any]],
    ) -> ScenarioSnapshot:
        """Append one server-owned reconciliation revision.

        Restart recovery calls this internal path after hydration.  It
        bypasses ``_load_scope`` so recovery does not recurse into its own
        pending marker; public callers still enter through
        ``reconcile_queued_runs`` and are guarded by ``_require_write``.
        """
        state = self._service._states.get(snapshot.id)
        if state is None:
            raise ScenarioConflict("Scenario is not loaded in the current scope")
        scenes = list(state.snapshot.scenes)
        errors = False
        changed = False
        for item in queued:
            ordinal = int(item.get("scene_ordinal") or 0)
            scene_index = next((index for index, scene in enumerate(scenes) if scene.ordinal == ordinal), None)
            if scene_index is None:
                continue
            scene = scenes[scene_index]
            latest = scene.latest_run
            if latest is None:
                continue
            actual_run_id = item.get("run_id")
            if isinstance(actual_run_id, str) and actual_run_id:
                record = latest
                if actual_run_id != latest.run_id:
                    request = latest.request.model_copy(update={"run_id": actual_run_id})
                    record = record.model_copy(update={"run_id": actual_run_id, "request": request})
                # ``run_status`` is read from the canonical Run row by the
                # reconciliation GET.  The initial POST only has the
                # provisional request, so preserve ``queued`` until the
                # worker has committed a lifecycle transition.
                projected_status = self._scenario_scene_status(
                    item.get("run_status"),
                    has_output=bool(item.get("output_version_id")),
                )
                if projected_status is not None and projected_status != record.status:
                    record = record.model_copy(update={"status": projected_status})
                output_version_id = item.get("output_version_id")
                if isinstance(output_version_id, str) and output_version_id:
                    asset_id = item.get("asset_id") if isinstance(item.get("asset_id"), str) else None
                    metadata = item.get("output_metadata") if isinstance(item.get("output_metadata"), Mapping) else {}
                    outputs = list(record.outputs)
                    output_index = next(
                        (index for index, output in enumerate(outputs) if output.output_version_id == output_version_id),
                        None,
                    )
                    output = SceneOutput(
                        output_version_id=output_version_id,
                        run_id=actual_run_id,
                        asset_id=asset_id,
                        metadata=dict(metadata),
                    )
                    if output_index is None:
                        outputs.append(output)
                    else:
                        existing_output = outputs[output_index]
                        output = existing_output.model_copy(
                            update={
                                "run_id": actual_run_id,
                                "asset_id": asset_id or existing_output.asset_id,
                                "metadata": {**existing_output.metadata, **dict(metadata)},
                            },
                            deep=True,
                        )
                        outputs[output_index] = output
                    if tuple(outputs) != record.outputs:
                        record = record.model_copy(update={"outputs": tuple(outputs)})
                if record != latest:
                    scenes[scene_index] = scene.model_copy(update={"runs": (*scene.runs[:-1], record)}, deep=True)
                    changed = True
            elif item.get("error"):
                errors = True
                # The provisional request was never queued.  Remove it rather
                # than persisting a dangling run reference.
                if scene.runs:
                    scenes[scene_index] = scene.model_copy(update={"runs": scene.runs[:-1]}, deep=True)
                    changed = True
        projected_aggregate = "failed" if errors else self._aggregate_scenario_status(scenes, fallback=self._status_value(snapshot.status))
        if projected_aggregate != self._status_value(state.snapshot.status):
            changed = True
        if not changed:
            return state.snapshot
        status = ScenarioStatus(projected_aggregate)
        updated = state.snapshot.model_copy(update={"scenes": tuple(scenes), "status": status, "updated_at": datetime.now(timezone.utc)}, deep=True)
        state.snapshot = updated
        self._service.store.save_scenario(updated)
        await self._persist(scope, "generation_scenario", updated.id, updated.title or "Scenario", updated.model_dump(mode="json"), await self._find(scope, "generation_scenario", updated.id))
        return updated

    @staticmethod
    def _scenario_scene_status(run_status: Any, *, has_output: bool) -> str | None:
        """Map canonical Run lifecycle values to the Scenario scene contract."""

        status = str(run_status or "").lower()
        if not status:
            return None
        if status in {"succeeded", "completed"}:
            # A succeeded Run without its OutputVersion is an incomplete
            # output boundary from Scenario's perspective; keep the scene
            # visibly active rather than claiming a complete image.
            return "succeeded" if has_output else "running"
        if status in {"failed", "cancelled", "quarantined"}:
            return "failed"
        if status in {"running", "output_pending"}:
            return "running"
        if status in {"queued", "claimed", "draft"}:
            return "queued"
        return None

    @classmethod
    def _aggregate_scenario_status(cls, scenes: list[Any], *, fallback: str) -> str:
        """Derive aggregate status without erasing prior scene run history."""

        latest = [scene.latest_run for scene in scenes if scene.latest_run is not None]
        if not latest:
            return fallback
        statuses = [str(record.status or "queued") for record in latest]
        if any(status == "failed" for status in statuses):
            return "failed"
        if all(
            status in {"succeeded", "completed"} and bool(record.outputs)
            for status, record in zip(statuses, latest, strict=False)
        ):
            return "completed"
        if any(status == "running" for status in statuses):
            return "running"
        if any(status == "queued" for status in statuses):
            return "queued"
        # A terminal success missing its immutable output is intentionally not
        # projected as completed.  It will be revisited by a later GET once
        # the OutputVersion transaction is visible.
        return "running"


__all__ = ["PostgresScenarioService"]
