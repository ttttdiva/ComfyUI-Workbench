from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
import os
from types import SimpleNamespace

import pytest
from generation_studio.canvas import CanvasEdge, CanvasError, CanvasExecutionDispatcher, CanvasGraph, CanvasGroup, CanvasLayout, CanvasNode, CanvasNotFound, CanvasRevision, CanvasRevisionIntegrityError, CanvasSourceBinding, CanvasViewport, canonical_canvas_checksum, reconcile_canvas_bindings

from generation_studio.canvas import CanvasRevisionConflict, InMemoryCanvasStore, PostgresCanvasStore
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext


def _scope(principal: str = "a", role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    token = principal * 12
    return ScopeContext(principal_id=f"prn_{token}", session_id=f"ses_{token}", workspace_id=f"wsp_{token}", project_id=f"prj_{token}", role=role)


class _CanvasRowsResult:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self):
        return self

    def all(self):
        return list(self.rows)


class _DurableCanvasState:
    """Small PostgreSQL-like row/lock seam for cross-store contract tests."""

    def __init__(self):
        from generation_studio import models

        self.models = models
        self.rows = {
            models.Canvas: [],
            models.CanvasRevision: [],
            models.CanvasLayout: [],
            models.CanvasAction: [],
            models.CanvasEvent: [],
        }
        # Header FOR UPDATE is represented by one per-state lock.  The real
        # database locks only the selected Canvas row; this fixture has one
        # Canvas per test and intentionally serialises that same critical path.
        self.header_lock = asyncio.Lock()


class _DurableCanvasSession:
    def __init__(self, state: _DurableCanvasState):
        self.state = state
        self.pending: list[object] = []
        self.header_lock_held = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self._release_header_lock()

    @staticmethod
    def _entity(statement):
        try:
            return statement.column_descriptions[0]["entity"]
        except (AttributeError, IndexError, KeyError, TypeError):
            return None

    async def execute(self, statement, _params=None):
        entity = self._entity(statement)
        # ``_lock_header`` emits SELECT ... FOR UPDATE on the Canvas entity.
        # Acquire the seam lock there so concurrent semantic/system paths have
        # the same ordering as PostgreSQL row locks.
        if entity is self.state.models.Canvas and getattr(statement, "_for_update_arg", None) is not None:
            if not self.header_lock_held:
                await self.state.header_lock.acquire()
                self.header_lock_held = True
        return _CanvasRowsResult(self.state.rows.get(entity, []))

    def add(self, value):
        self.pending.append(value)

    async def flush(self):
        return None

    async def commit(self):
        for value in self.pending:
            for entity in self.state.rows:
                if isinstance(value, entity):
                    self.state.rows[entity].append(value)
                    break
        self.pending.clear()
        self._release_header_lock()

    async def rollback(self):
        self.pending.clear()
        self._release_header_lock()

    def _release_header_lock(self):
        if self.header_lock_held:
            self.state.header_lock.release()
            self.header_lock_held = False


class _DurableCanvasFactory:
    def __init__(self, state: _DurableCanvasState):
        self.state = state

    def __call__(self):
        return _DurableCanvasSession(self.state)


def test_reconcile_linkage_shortlists_before_hydration_and_locks() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        api = PostgresCanvasStore(_DurableCanvasFactory(durable))
        for index in range(12):
            await api.create_canvas(scope, title=f"Unrelated {index}")

        class Worker(PostgresCanvasStore):
            def __init__(self):
                super().__init__(_DurableCanvasFactory(durable))
                self.hydrations = 0
                self.locks = 0
                self.searches = 0

            async def _list_canvas_ids_for_linkage(self, current_scope, canvas_cls, revision_cls, action_cls, *, run_id, job_id):
                self.searches += 1
                assert current_scope == scope
                assert run_id == "run_absent_01"
                return []

            async def _hydrate(self, current_scope):
                self.hydrations += 1
                await super()._hydrate(current_scope)

            async def _lock_header(self, *args, **kwargs):
                self.locks += 1
                return await super()._lock_header(*args, **kwargs)

        worker = Worker()
        assert await reconcile_canvas_bindings(scope, run_id="run_absent_01", store=worker) == []
        assert (worker.searches, worker.hydrations, worker.locks) == (1, 0, 0)

    asyncio.run(scenario())


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL"), reason="専用 PostgreSQL 未設定")
async def test_real_postgres_linkage_shortlist_covers_graph_and_legacy_receipts() -> None:
    import uuid

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from generation_studio import models
    from tests.canvas_contract.test_canvas_multi_reference_postgres import _writable_scope

    suffix = uuid.uuid4().hex
    graph_run_id = f"run_graph_{suffix}"
    terminal_run_id = f"run_terminal_{suffix}"
    legacy_job_id = f"job_legacy_{suffix}"
    legacy_run_id = f"run_legacy_{suffix}"
    absent_run_id = f"run_absent_{suffix}"
    action_id = f"cva_shortlist_{suffix}"
    idempotency_key = f"shortlist-{suffix}"
    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        scope = await _writable_scope(factory)
        assert scope is not None
        store = PostgresCanvasStore(factory)
        canvases = [
            await store.create_canvas(scope, title=f"Synthetic shortlist 0 {suffix}"),
            await store.create_canvas(scope, title=f"Synthetic shortlist 1 {suffix}"),
            await store.create_canvas(scope, title=f"Synthetic shortlist 2 {suffix}"),
            await store.create_canvas(scope, title=f"Synthetic shortlist 3 {suffix}"),
        ]
        async with factory() as session:
            # Linkage is server-owned state, not valid input to create_canvas.
            # Seed new immutable server revisions on these synthetic rows only.
            for index, payload in enumerate((
                {"nested": {"runId": graph_run_id}},
                {"terminal_run_id": terminal_run_id},
            )):
                canvas = canvases[index]
                graph = CanvasGraph(nodes=(CanvasNode(kind="image", title="Synthetic graph", payload=payload),))
                revision_id = f"cvr_shortlist_{index}_{suffix}"
                checksum = canonical_canvas_checksum(canvas.canvas_id, canvas.current_revision_id, graph)
                session.add(models.CanvasRevision(
                    id=revision_id, principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id, project_id=scope.project_id,
                    canvas_id=canvas.canvas_id, revision=2,
                    parent_revision_id=canvas.current_revision_id,
                    graph_json=graph.model_dump(mode="json"),
                    change_summary_json=["Synthetic server linkage fixture"],
                    checksum=checksum, created_by="system", immutable=True,
                ))
                await session.flush()
                header = await session.get(models.Canvas, canvas.canvas_id)
                assert header is not None
                header.current_revision_id = revision_id
                header.current_revision_checksum = checksum
            session.add(models.CanvasAction(
                id=action_id, principal_id=scope.principal_id,
                workspace_id=scope.workspace_id, project_id=scope.project_id,
                canvas_id=canvases[2].canvas_id, actor_type="user", action_type="generate_node",
                request_json={"payload": {"receipt": {"job_id": legacy_job_id}}},
                result_json={"result": {"run_id": legacy_run_id}},
                request_digest="a" * 64, status="succeeded", idempotency_key=idempotency_key,
            ))
            await session.commit()
        async def find(run_id=None, job_id=None):
            return set(await store._list_canvas_ids_for_linkage(scope, models.Canvas, models.CanvasRevision, models.CanvasAction, run_id=run_id, job_id=job_id))
        assert await find(run_id=graph_run_id) == {canvases[0].canvas_id}
        assert await find(run_id=terminal_run_id) == {canvases[1].canvas_id}
        assert await find(job_id=legacy_job_id) == {canvases[2].canvas_id}
        assert await find(run_id=legacy_run_id) == {canvases[2].canvas_id}
        assert await find(run_id=absent_run_id) == set()
    finally:
        await engine.dispose()


@pytest.mark.parametrize("marker", ["generation_sequence", "generation_sequence_template", "generation_scenario", "generation_situation"])
def test_internal_writer_checksum_is_classified_before_public_canvas_revision(marker: str) -> None:
    async def scenario() -> None:
        from generation_studio.scenario_postgres import _checksum as scenario_checksum
        from generation_studio.sequence_postgres import _checksum as sequence_checksum

        scope = _scope()
        durable = _DurableCanvasState()
        store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        public = await store.create_canvas(scope, title="Public")
        internal = await store.create_canvas(scope, title="Internal")
        header = next(row for row in durable.rows[durable.models.Canvas] if row.id == internal.canvas_id)
        row = next(row for row in durable.rows[durable.models.CanvasRevision] if row.id == header.current_revision_id)
        graph = CanvasGraph(nodes=(CanvasNode(kind="storyboard", title="Internal", payload={marker: {"id": "synthetic"}}),)).model_dump(mode="json")
        row.graph_json = graph
        row.checksum = scenario_checksum(graph) if marker in {"generation_scenario", "generation_situation"} else sequence_checksum(graph)
        header.current_revision_checksum = row.checksum
        assert row.checksum != canonical_canvas_checksum(row.canvas_id, row.parent_revision_id, CanvasGraph.model_validate(graph))
        assert [item.canvas_id for item in await store.list_canvases(scope)] == [public.canvas_id]
        with pytest.raises(CanvasNotFound):
            await store.get_canvas(scope, internal.canvas_id)
        header.current_revision_checksum = "1" * 64
        with pytest.raises(CanvasRevisionIntegrityError):
            await store.list_canvases(scope)
        header.current_revision_checksum = row.checksum
        original_principal = row.principal_id
        row.principal_id = "prn_other_synthetic"
        assert [item.canvas_id for item in await store.list_canvases(scope)] == [public.canvas_id]
        reloaded = PostgresCanvasStore(_DurableCanvasFactory(durable))
        await reloaded.load_scope(scope)
        assert all(key[-1] != internal.canvas_id for key in reloaded.canvases)
        row.principal_id = original_principal
        for field, invalid in (("canvas_id", "cvs_other_synthetic"), ("workspace_id", "wsp_other_synthetic"), ("project_id", "prj_other_synthetic")):
            original = getattr(row, field)
            setattr(row, field, invalid)
            with pytest.raises(CanvasRevisionIntegrityError):
                await store.list_canvases(scope)
            setattr(row, field, original)
        row.checksum = "0" * 64
        header.current_revision_checksum = row.checksum
        with pytest.raises(CanvasRevisionIntegrityError):
            await store.list_canvases(scope)
        durable.rows[durable.models.Canvas].remove(header)
        public_header = next(row for row in durable.rows[durable.models.Canvas] if row.id == public.canvas_id)
        public_row = next(row for row in durable.rows[durable.models.CanvasRevision] if row.id == public_header.current_revision_id)
        public_principal = public_row.principal_id
        public_row.principal_id = "prn_other_synthetic"
        with pytest.raises(CanvasRevisionIntegrityError):
            await store.list_canvases(scope)
        public_row.principal_id = public_principal
        public_row.checksum = "0" * 64
        with pytest.raises(CanvasRevisionIntegrityError):
            await store.list_canvases(scope)

    asyncio.run(scenario())


def test_create_mutate_history_idempotency_and_layout_are_durable_in_projection() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="PV", brief="brief", idempotency_key="canvas-create-001")
        replay = await store.create_canvas(scope, title="PV", brief="brief", idempotency_key="canvas-create-001")
        assert replay.canvas_id == canvas.canvas_id
        current = await store.get_current_revision(scope, canvas.canvas_id)
        result = await store.execute_action(scope, canvas.canvas_id, {"action_type": "add_node", "expected_revision_checksum": current.checksum, "idempotency_key": "canvas-add-001", "payload": {"kind": "image", "title": "key"}})
        assert result.revision.revision == 2
        assert (await store.get_revision(scope, canvas.canvas_id, current.revision_id)).revision == 1
        assert len(await store.history(scope, canvas.canvas_id)) == 2
        replay_action = await store.execute_action(scope, canvas.canvas_id, {"action_type": "add_node", "expected_revision_checksum": current.checksum, "idempotency_key": "canvas-add-001", "payload": {"kind": "image", "title": "key"}})
        assert replay_action.revision.revision_id == result.revision.revision_id
        with pytest.raises(IdempotencyConflict):
            await store.execute_action(scope, canvas.canvas_id, {"action_type": "add_node", "expected_revision_checksum": current.checksum, "idempotency_key": "canvas-add-001", "payload": {"kind": "image", "title": "different"}})
        with pytest.raises(CanvasRevisionConflict):
            await store.execute_action(scope, canvas.canvas_id, {"action_type": "add_node", "expected_revision_checksum": current.checksum, "idempotency_key": "canvas-add-002", "payload": {"kind": "text", "title": "stale"}})
        layout = await store.get_layout(scope, canvas.canvas_id)
        saved = await store.save_layout(scope, canvas.canvas_id, {"nodes": {result.revision.graph.nodes[0].node_id: {"x": 20, "y": 30}}, "viewport": {"x": 0, "y": 0, "zoom": 1}}, expected_revision=layout.revision)
        assert saved.revision == layout.revision + 1
        assert (await store.get_current_revision(scope, canvas.canvas_id)).checksum == result.revision.checksum
    asyncio.run(scenario())


def test_canvas_hydration_seam_is_shared_by_memory_and_postgres_fake() -> None:
    async def scenario() -> None:
        scope = _scope()

        class NoLegacyGetterFake(PostgresCanvasStore):
            async def get_canvas(self, *_args, **_kwargs):
                raise AssertionError("Postgres fake hydration must not call get_canvas")

            async def get_current_revision(self, *_args, **_kwargs):
                raise AssertionError("Postgres fake hydration must not call get_current_revision")

            async def get_layout(self, *_args, **_kwargs):
                raise AssertionError("Postgres fake hydration must not call get_layout")

        for store in (InMemoryCanvasStore(), NoLegacyGetterFake(None)):
            canvas = await store.create_canvas(scope, title="Hydration contract")
            document, revision, layout = await store.get_hydration(scope, canvas.canvas_id)
            assert document.current_revision_id == revision.revision_id
            assert document.current_revision_checksum == revision.checksum
            assert layout.canvas_id == canvas.canvas_id
            assert layout.revision == 1

    asyncio.run(scenario())


def test_principal_scope_isolation() -> None:
    async def scenario() -> None:
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(_scope("a"), title="private")
        with pytest.raises(Exception):
            await store.get_canvas(_scope("b", MembershipRole.EDITOR), canvas.canvas_id)
    asyncio.run(scenario())


def test_canvas_duplicate_remaps_graph_preserves_outputs_and_replays_after_source_changes() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        source = await store.create_canvas(scope, title="Source", brief="Keep this brief")
        initial = await store.get_current_revision(scope, source.canvas_id)
        asset = CanvasSourceBinding(source_type="asset", source_id="ast_duplicate_asset_01", source_checksum="a" * 64)
        output = CanvasSourceBinding(source_type="output_version", source_id="outv_duplicate_01", source_checksum="b" * 64, asset_id="ast_duplicate_asset_01")
        group_id = "cvg_duplicate_group_01"
        source_node = CanvasNode(
            node_id="cvn_duplicate_source_01",
            kind="image",
            title="Source image",
            current_output=asset,
            candidates=(output,),
            status="accepted",
            group_id=group_id,
        )
        active_node = CanvasNode(
            node_id="cvn_duplicate_active_01",
            kind="video",
            title="Active video",
            payload={"run_id": "run_duplicate_active_01", "nested": [{"jobId": "vjob_duplicate_active_01", "dispatchReceipt": {"result": "queued"}, "keep": "inner"}], "keep": "prompt"},
            status="running",
            group_id=group_id,
        )
        output_active = CanvasNode(node_id="cvn_duplicate_output_active_01", kind="audio", title="Active with output", current_output=asset, status="running")
        review_active = CanvasNode(node_id="cvn_duplicate_review_active_01", kind="review", title="Active review", payload={"review_gate": True}, candidates=(output,), status="queued")
        ready_active = CanvasNode(node_id="cvn_duplicate_ready_active_01", kind="video", title="Active candidate", candidates=(output,), status="running")
        stale_target = CanvasNode(node_id="cvn_duplicate_stale_target_01", kind="export", title="Stale target", status="ready")
        group = CanvasGroup(group_id=group_id, title="Group", node_ids=(source_node.node_id, active_node.node_id), order_index=2)
        edge = CanvasEdge(
            edge_id="cve2_duplicate_edge_01",
            source_node_id=source_node.node_id,
            target_node_id=active_node.node_id,
            relation="reference",
            bound_source_id=asset.source_id,
            bound_source_checksum=asset.source_checksum,
        )
        stale_edge = CanvasEdge(edge_id="cve2_duplicate_stale_01", source_node_id=source_node.node_id, target_node_id=stale_target.node_id,
                                relation="depends_on", bound_source_id=asset.source_id, bound_source_checksum="c" * 64)
        graph = CanvasGraph(nodes=(source_node, active_node, output_active, review_active, ready_active, stale_target), edges=(edge, stale_edge), groups=(group,))
        source_revision = CanvasRevision(
            revision_id="cvr_duplicate_source_01",
            canvas_id=source.canvas_id,
            principal_id=scope.principal_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            revision=2,
            parent_revision_id=initial.revision_id,
            graph=graph,
            change_summary=("source setup",),
            checksum=canonical_canvas_checksum(source.canvas_id, initial.revision_id, graph),
            created_by="user",
        )
        source_key = store._key(scope, source.canvas_id)
        store.revisions[source_key].append(source_revision)
        store.canvases[source_key] = source.model_copy(update={"current_revision_id": source_revision.revision_id, "current_revision_checksum": source_revision.checksum})
        store.layouts[source_key] = CanvasLayout(
            canvas_id=source.canvas_id,
            revision=2,
            nodes={
                source_node.node_id: {"x": 10, "y": 20, "width": 320, "height": 220},
                active_node.node_id: {"x": 400, "y": 20},
                output_active.node_id: {"x": 10, "y": 260},
                review_active.node_id: {"x": 400, "y": 260},
                ready_active.node_id: {"x": 10, "y": 500},
                stale_target.node_id: {"x": 400, "y": 500},
            },
            viewport=CanvasViewport(x=4, y=-2, zoom=1.25),
        )
        source_history_count = len(await store.history(scope, source.canvas_id))
        source_event_count = len(await store.events(scope, source.canvas_id))
        source_action_count = len(store.actions)

        duplicate = await store.duplicate_canvas(
            scope,
            source.canvas_id,
            expected_revision_id=source_revision.revision_id,
            expected_revision_checksum=source_revision.checksum,
            expected_layout_revision=2,
            title="Duplicated Canvas",
            idempotency_key="canvas-duplicate-01",
        )
        duplicated_revision = await store.get_current_revision(scope, duplicate.canvas_id)
        duplicated_layout = await store.get_layout(scope, duplicate.canvas_id)
        assert duplicate.title == "Duplicated Canvas"
        assert duplicate.brief == source.brief
        assert duplicate.status == "active"
        assert duplicated_revision.revision == 1
        assert duplicated_revision.parent_revision_id is None
        assert duplicated_revision.canvas_id == duplicate.canvas_id
        assert duplicated_layout.revision == 1
        assert duplicated_layout.viewport == store.layouts[source_key].viewport

        duplicated_nodes = {node.title: node for node in duplicated_revision.graph.nodes}
        assert duplicated_nodes["Source image"].node_id != source_node.node_id
        assert duplicated_nodes["Active video"].node_id != active_node.node_id
        assert duplicated_nodes["Source image"].current_output is not None
        assert duplicated_nodes["Source image"].current_output.binding_id != asset.binding_id
        assert duplicated_nodes["Source image"].current_output.source_id == asset.source_id
        assert duplicated_nodes["Source image"].current_output.source_checksum == asset.source_checksum
        assert duplicated_nodes["Source image"].candidates[0].binding_id != output.binding_id
        assert duplicated_nodes["Source image"].candidates[0].source_id == output.source_id
        assert duplicated_nodes["Active video"].status == "draft"
        assert duplicated_nodes["Active video"].payload == {"nested": [{"keep": "inner"}], "keep": "prompt"}
        assert duplicated_nodes["Active with output"].status == "accepted"
        assert duplicated_nodes["Active review"].status == "review"
        assert duplicated_nodes["Active candidate"].status == "ready"
        assert duplicated_nodes["Stale target"].status == "stale"
        assert duplicated_nodes["Stale target"].stale_inputs

        duplicated_edge = duplicated_revision.graph.edges[0]
        assert duplicated_edge.edge_id != edge.edge_id
        assert duplicated_edge.source_node_id == duplicated_nodes["Source image"].node_id
        assert duplicated_edge.target_node_id == duplicated_nodes["Active video"].node_id
        assert duplicated_edge.bound_source_id == asset.source_id
        duplicated_group = duplicated_revision.graph.groups[0]
        assert duplicated_group.group_id != group.group_id
        assert set(duplicated_group.node_ids) == {duplicated_nodes["Source image"].node_id, duplicated_nodes["Active video"].node_id}
        assert duplicated_nodes["Source image"].group_id == duplicated_group.group_id
        assert duplicated_nodes["Active video"].group_id == duplicated_group.group_id
        assert {node_id for node_id in duplicated_layout.nodes} == {node.node_id for node in duplicated_nodes.values()}

        assert len(await store.history(scope, source.canvas_id)) == source_history_count
        assert len(await store.events(scope, source.canvas_id)) == source_event_count
        assert len(store.actions) == source_action_count + 1
        assert len(await store.history(scope, duplicate.canvas_id)) == 1
        assert len(await store.events(scope, duplicate.canvas_id)) == 1

        with pytest.raises(IdempotencyConflict):
            await store.create_canvas(scope, title="Must not create a second winner", idempotency_key="canvas-duplicate-01")

        # A response-loss retry replays the durable winner before checking the
        # now-mutated source pins.
        latest = await store.get_current_revision(scope, source.canvas_id)
        source_action = await store.execute_action(
            scope,
            source.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": latest.checksum,
                "idempotency_key": "duplicate-source-advance-01",
                "payload": {"node": {"kind": "text", "title": "Changed source"}},
            },
        )
        replay = await store.duplicate_canvas(
            scope,
            source.canvas_id,
            expected_revision_id=source_revision.revision_id,
            expected_revision_checksum=source_revision.checksum,
            expected_layout_revision=2,
            title="Duplicated Canvas",
            idempotency_key="canvas-duplicate-01",
        )
        assert replay.canvas_id == duplicate.canvas_id
        assert source_action.revision.revision > source_revision.revision
        with pytest.raises(IdempotencyConflict):
            await store.duplicate_canvas(
                scope,
                source.canvas_id,
                expected_revision_id=source_revision.revision_id,
                expected_revision_checksum=source_revision.checksum,
                expected_layout_revision=2,
                title="Changed title",
                idempotency_key="canvas-duplicate-01",
            )
        with pytest.raises(CanvasRevisionConflict):
            await store.duplicate_canvas(
                scope,
                source.canvas_id,
                expected_revision_id=source_revision.revision_id,
                expected_revision_checksum=source_revision.checksum,
                expected_layout_revision=2,
                title="Fresh duplicate",
                idempotency_key="canvas-duplicate-02",
            )

        other = _scope("b", MembershipRole.EDITOR)
        with pytest.raises(CanvasNotFound):
            await store.duplicate_canvas(
                other,
                source.canvas_id,
                expected_revision_id=source_revision.revision_id,
                expected_revision_checksum=source_revision.checksum,
                expected_layout_revision=2,
                title="Cross scope",
                idempotency_key="canvas-duplicate-03",
            )

    asyncio.run(scenario())


def test_postgres_canvas_duplicate_is_atomic_and_replays_durable_winner() -> None:
    async def scenario() -> None:
        from generation_studio import models

        scope = _scope()
        durable = _DurableCanvasState()
        first = PostgresCanvasStore(_DurableCanvasFactory(durable))
        source = await first.create_canvas(scope, title="Durable source", brief="Source brief")
        source_header = durable.rows[models.Canvas][0]
        source_row = durable.rows[models.CanvasRevision][0]
        asset = CanvasSourceBinding(source_type="asset", source_id="ast_pg_duplicate_01", source_checksum="a" * 64)
        source_node = CanvasNode(
            node_id="cvn_pg_duplicate_source_01",
            kind="image",
            title="Image",
            current_output=asset,
            status="accepted",
        )
        active_node = CanvasNode(
            node_id="cvn_pg_duplicate_active_01",
            kind="audio",
            title="Audio",
            payload={"run_id": "run_pg_duplicate_active_01", "job_id": "vjob_pg_duplicate_active_01", "dispatch_result": {"result": "queued"}},
            status="queued",
        )
        graph = CanvasGraph(nodes=(source_node, active_node), edges=(), groups=())
        source_row.graph_json = graph.model_dump(mode="json")
        source_row.checksum = canonical_canvas_checksum(source.canvas_id, None, graph)
        source_header.current_revision_checksum = source_row.checksum
        layout_row = durable.rows[models.CanvasLayout][0]
        layout_row.layout_revision = 2
        layout_row.layout_json = {
            "canvas_id": source.canvas_id,
            "revision": 2,
            "nodes": {
                source_node.node_id: {"x": 12, "y": 24, "width": 320, "height": 220},
                active_node.node_id: {"x": 400, "y": 24},
            },
            "viewport": {"x": 2, "y": -1, "zoom": 1.2},
        }
        source_revision_id = source_row.id
        source_checksum = source_row.checksum
        source_counts = {entity: len(rows) for entity, rows in durable.rows.items()}

        duplicate = await first.duplicate_canvas(
            scope,
            source.canvas_id,
            expected_revision_id=source_revision_id,
            expected_revision_checksum=source_checksum,
            expected_layout_revision=2,
            title="Durable copy",
            idempotency_key="canvas-pg-duplicate-01",
        )
        assert duplicate.status == "active"
        target_revision = await first.get_current_revision(scope, duplicate.canvas_id)
        target_layout = await first.get_layout(scope, duplicate.canvas_id)
        assert target_revision.revision == 1
        assert target_revision.parent_revision_id is None
        assert target_layout.revision == 1
        assert set(target_layout.nodes) == {node.node_id for node in target_revision.graph.nodes}
        assert len(durable.rows[models.Canvas]) == source_counts[models.Canvas] + 1
        assert len(durable.rows[models.CanvasRevision]) == source_counts[models.CanvasRevision] + 1
        assert len(durable.rows[models.CanvasLayout]) == source_counts[models.CanvasLayout] + 1
        assert len(durable.rows[models.CanvasAction]) == source_counts[models.CanvasAction] + 1
        assert len(durable.rows[models.CanvasEvent]) == source_counts[models.CanvasEvent] + 1

        # The source changes after the first request. A second process must
        # replay the duplicate receipt before attempting the stale source read.
        current = await first.get_current_revision(scope, source.canvas_id)
        await first.execute_action(
            scope,
            source.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "canvas-pg-duplicate-source-advance",
                "payload": {"node": {"kind": "text", "title": "Source changed"}},
            },
        )
        second = PostgresCanvasStore(_DurableCanvasFactory(durable))
        replay = await second.duplicate_canvas(
            scope,
            source.canvas_id,
            expected_revision_id=source_revision_id,
            expected_revision_checksum=source_checksum,
            expected_layout_revision=2,
            title="Durable copy",
            idempotency_key="canvas-pg-duplicate-01",
        )
        assert replay.canvas_id == duplicate.canvas_id
        with pytest.raises(IdempotencyConflict):
            await second.duplicate_canvas(
                scope,
                source.canvas_id,
                expected_revision_id=source_revision_id,
                expected_revision_checksum=source_checksum,
                expected_layout_revision=2,
                title="Changed copy",
                idempotency_key="canvas-pg-duplicate-01",
            )
        with pytest.raises(CanvasRevisionConflict):
            await second.duplicate_canvas(
                scope,
                source.canvas_id,
                expected_revision_id=source_revision_id,
                expected_revision_checksum=source_checksum,
                expected_layout_revision=2,
                title="Stale copy",
                idempotency_key="canvas-pg-duplicate-02",
            )

    asyncio.run(scenario())


def test_postgres_layout_uses_durable_cas_and_identical_retry_is_a_noop() -> None:
    """Layout CAS is independent from semantic revision/action history."""

    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        first = PostgresCanvasStore(_DurableCanvasFactory(durable))
        second = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await first.create_canvas(scope, title="Durable layout")
        # Hydrate the second process before the first process writes.  Its
        # process-local projection is intentionally stale when the retry runs.
        second_layout = await second.get_layout(scope, canvas.canvas_id)
        initial_revision = await first.get_current_revision(scope, canvas.canvas_id)
        added = await first.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": initial_revision.checksum,
                "idempotency_key": "layout-node-add-01",
                "payload": {"node": {"node_id": "cvn_layout_node_01", "kind": "image", "title": "Image"}},
            },
        )
        semantic_id = added.revision.revision_id
        from generation_studio import models

        semantic_counts = {
            model: len(durable.rows[model])
            for model in (models.CanvasRevision, models.CanvasAction, models.CanvasEvent)
        }
        saved = await first.save_layout(
            scope,
            canvas.canvas_id,
            {"nodes": {"cvn_layout_node_01": {"x": 18, "y": 24, "width": 320, "height": 240}}, "viewport": {"x": 4, "y": -2, "zoom": 1.25}},
            expected_layout_revision=second_layout.revision,
        )
        assert saved.revision == second_layout.revision + 1
        assert (await first.get_current_revision(scope, canvas.canvas_id)).revision_id == semantic_id

        db_layout = durable.rows[models.CanvasLayout][0]
        db_layout_revision = db_layout.layout_revision
        db_layout_updated_at = db_layout.updated_at
        db_layout_json = deepcopy(db_layout.layout_json)
        # PG layout persistence is deliberately event-free; only semantic and
        # system observations append CanvasEvent rows.
        assert {model: len(durable.rows[model]) for model in semantic_counts} == semantic_counts
        # A second process retries the exact same body with the durable CAS
        # token.  The stale local projection must not create a third revision,
        # update updated_at, or append an activity event.
        replay = await second.save_layout(
            scope,
            canvas.canvas_id,
            {"nodes": {"cvn_layout_node_01": {"x": 18, "y": 24, "width": 320, "height": 240}}, "viewport": {"x": 4, "y": -2, "zoom": 1.25}},
            expected_layout_revision=saved.revision,
        )
        assert replay.revision == saved.revision
        assert db_layout.layout_revision == db_layout_revision
        assert db_layout.updated_at == db_layout_updated_at
        assert db_layout.layout_json == db_layout_json
        assert {model: len(durable.rows[model]) for model in semantic_counts} == semantic_counts
        assert (await second.get_layout(scope, canvas.canvas_id)).revision == saved.revision
        assert (await second.get_current_revision(scope, canvas.canvas_id)).revision_id == semantic_id
        restarted = PostgresCanvasStore(_DurableCanvasFactory(durable))
        restarted_layout = await restarted.get_layout(scope, canvas.canvas_id)
        assert restarted_layout.nodes["cvn_layout_node_01"].model_dump() == {"x": 18.0, "y": 24.0, "width": 320.0, "height": 240.0}
        assert restarted_layout.viewport == CanvasViewport(x=4, y=-2, zoom=1.25)
        with pytest.raises(CanvasRevisionConflict):
            await second.save_layout(
                scope,
                canvas.canvas_id,
                {"nodes": {"cvn_layout_node_01": {"x": 19, "y": 24, "width": 320, "height": 240}}, "viewport": {"x": 4, "y": -2, "zoom": 1.25}},
                expected_layout_revision=second_layout.revision,
            )
        with pytest.raises(ValueError, match="unknown Canvas node"):
            await first.save_layout(
                scope,
                canvas.canvas_id,
                {"nodes": {"cvn_unknown_node_01": {"x": 1, "y": 1}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
                expected_layout_revision=saved.revision,
            )
        assert db_layout.layout_revision == db_layout_revision
        assert db_layout.updated_at == db_layout_updated_at
        assert db_layout.layout_json == db_layout_json
        assert {model: len(durable.rows[model]) for model in semantic_counts} == semantic_counts

    asyncio.run(scenario())


def test_postgres_rejects_generic_action_authority_bypass_without_rows() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await store.create_canvas(scope, title="Authority")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        for node_id, kind, title in (
            ("cvn_authority_source", "asset", "Source"),
            ("cvn_authority_target", "image", "Target"),
        ):
            revision = (
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {
                        "action_type": "add_node",
                        "expected_revision_checksum": revision.checksum,
                        "idempotency_key": f"authority-add-{node_id}",
                        "payload": {"node": {"node_id": node_id, "kind": kind, "title": title, **({"execution": {"kind": "image"}} if kind == "image" else {})}},
                    },
                )
            ).revision
        from generation_studio import models

        counts = {
            model: len(durable.rows[model])
            for model in (models.CanvasRevision, models.CanvasAction, models.CanvasEvent)
        }
        pointer = next(row for row in durable.rows[models.Canvas] if row.id == canvas.canvas_id).current_revision_id
        bad_requests = (
            ("update_node", {"node_id": "cvn_authority_target", "changes": {"current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}}}),
            ("connect_nodes", {"edge": {"edge_id": "cve2_authority_edge", "source_node_id": "cvn_authority_source", "target_node_id": "cvn_authority_target", "relation": "reference", "bound_source_checksum": "a" * 64}}),
            ("generate_node", {"node_id": "cvn_authority_target", "run_id": "run_foreign_0001"}),
        )
        for index, (action_type, payload) in enumerate(bad_requests):
            with pytest.raises(ValueError):
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {
                        "action_type": action_type,
                        "expected_revision_checksum": revision.checksum,
                        "idempotency_key": f"authority-reject-{index}",
                        "payload": payload,
                    },
                )
        assert next(row for row in durable.rows[models.Canvas] if row.id == canvas.canvas_id).current_revision_id == pointer
        assert {model: len(durable.rows[model]) for model in counts} == counts

        unsafe = _DurableCanvasState()
        unsafe_store = PostgresCanvasStore(_DurableCanvasFactory(unsafe))
        with pytest.raises(ValueError):
            await unsafe_store.create_canvas(
                scope,
                title="Unsafe initial graph",
                graph={"nodes": [{"node_id": "cvn_initial_unsafe", "kind": "image", "title": "A", "status": "accepted"}]},
            )
        assert all(len(rows) == 0 for rows in unsafe.rows.values())

    asyncio.run(scenario())


def test_postgres_get_layout_refreshes_cached_reader_after_external_revisions() -> None:
    """A fresh DB read must beat a stale process-local layout projection."""

    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        writer = PostgresCanvasStore(_DurableCanvasFactory(durable))
        reader = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await writer.create_canvas(scope, title="Fresh layout reader")
        initial = await reader.get_layout(scope, canvas.canvas_id)
        first = await writer.save_layout(
            scope,
            canvas.canvas_id,
            {"nodes": {}, "viewport": {"x": 10, "y": 20, "zoom": 1.1}},
            expected_layout_revision=initial.revision,
        )
        assert first.revision == 2
        assert (await reader.get_layout(scope, canvas.canvas_id)).viewport.x == 10
        second = await writer.save_layout(
            scope,
            canvas.canvas_id,
            {"nodes": {}, "viewport": {"x": 202, "y": 101, "zoom": 1.0}},
            expected_layout_revision=first.revision,
        )
        assert second.revision == 3
        refreshed = await reader.get_layout(scope, canvas.canvas_id)
        assert refreshed.revision == 3
        assert refreshed.viewport.x == 202
        assert refreshed.viewport.y == 101

    asyncio.run(scenario())


def test_postgres_get_layout_missing_row_is_virtual_and_scope_safe() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        durable = _DurableCanvasState()
        store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await store.create_canvas(scope, title="Virtual layout")
        from generation_studio import models

        # Simulate a legacy Canvas header with no materialised layout row.
        durable.rows[models.CanvasLayout].clear()
        assert durable.rows[models.CanvasLayout] == []
        events_before = len(durable.rows[models.CanvasEvent])
        virtual = await store.get_layout(scope, canvas.canvas_id)
        assert virtual.revision == 1
        assert virtual.nodes == {}
        assert virtual.viewport == CanvasViewport()
        assert durable.rows[models.CanvasLayout] == []
        assert len(durable.rows[models.CanvasEvent]) == events_before
        again = await store.get_layout(scope, canvas.canvas_id)
        assert again == virtual
        assert durable.rows[models.CanvasLayout] == []

        with pytest.raises(Exception):
            await store.get_layout(_scope("b", MembershipRole.EDITOR), canvas.canvas_id)
        # Owner/admin/worker visibility remains project-scoped and can read a
        # Canvas owned by another principal without weakening editor ACL.
        privileged_scope = ScopeContext(
            principal_id="prn_bbbbbbbbbbbb",
            session_id="ses_bbbbbbbbbbbb",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            role=MembershipRole.OWNER,
        )
        privileged = await store.get_layout(privileged_scope, canvas.canvas_id)
        assert privileged == virtual

    asyncio.run(scenario())


def test_postgres_get_layout_rejects_cross_canvas_current_revision_pointer() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        first = await store.create_canvas(scope, title="First Canvas")
        second = await store.create_canvas(scope, title="Second Canvas")
        from generation_studio import models

        first_header = next(row for row in durable.rows[models.Canvas] if row.id == first.canvas_id)
        second_header = next(row for row in durable.rows[models.Canvas] if row.id == second.canvas_id)
        first_header.current_revision_id = second_header.current_revision_id
        first_header.current_revision_checksum = second_header.current_revision_checksum

        with pytest.raises(CanvasRevisionIntegrityError, match="belongs to another Canvas"):
            await store.get_layout(scope, first.canvas_id)

    asyncio.run(scenario())


def test_postgres_get_layout_rejects_layout_owned_by_another_principal() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await store.create_canvas(scope, title="Owned layout")
        from generation_studio import models

        layout_row = next(row for row in durable.rows[models.CanvasLayout] if row.canvas_id == canvas.canvas_id)
        layout_row.principal_id = "prn_bbbbbbbbbbbb"

        with pytest.raises(CanvasRevisionIntegrityError, match="layout owner is inconsistent"):
            await store.get_layout(scope, canvas.canvas_id)

    asyncio.run(scenario())


def test_postgres_save_layout_returns_its_committed_revision_when_projection_is_newer() -> None:
    class ProjectionRaceStore(PostgresCanvasStore):
        def _merge_layout_projection(self, key, layout):
            newer = layout.model_copy(update={"revision": layout.revision + 1})
            self.layouts[key] = newer
            return newer

    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        store = ProjectionRaceStore(_DurableCanvasFactory(durable))
        canvas = await store.create_canvas(scope, title="Projection race")
        committed = await store.save_layout(
            scope,
            canvas.canvas_id,
            {"nodes": {}, "viewport": {"x": 5, "y": 0, "zoom": 1}},
            expected_layout_revision=1,
        )
        assert committed.revision == 2
        assert next(iter(store.layouts.values())).revision == 3

    asyncio.run(scenario())


def test_postgres_reconcile_is_locked_latest_candidate_only_and_idempotent() -> None:
    """Completion reconciliation cannot fan out or clobber a concurrent action."""

    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        started = asyncio.Event()
        release = asyncio.Event()

        class CanonicalRunStore:
            async def get_run(self, current_scope, run_id):
                assert current_scope.workspace_id == scope.workspace_id
                assert run_id == "run_reconcile_01"
                started.set()
                await release.wait()
                return SimpleNamespace(
                    run_id=run_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    status="succeeded",
                    output_version_id="outv_reconcile_01",
                    output_asset_ids=("ast_reconcile_01",),
                )

            async def resolve_output_version_reference(self, current_scope, output_version_id, **_kwargs):
                assert output_version_id == "outv_reconcile_01"
                return {
                    "output_version_id": output_version_id,
                    "asset_id": "ast_reconcile_01",
                    "run_id": "run_reconcile_01",
                    "workspace_id": current_scope.workspace_id,
                    "project_id": current_scope.project_id,
                    "checksum": "a" * 64,
                }

        async def dispatch(_scope, node, **_kwargs):
            return {"run_id": "run_reconcile_01" if node.node_id == "cvn_reconcile_node_01" else "run_other_01"}

        first = PostgresCanvasStore(
            _DurableCanvasFactory(durable),
            run_store=CanonicalRunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        second = PostgresCanvasStore(_DurableCanvasFactory(durable), run_store=first.run_store)
        canvas = await first.create_canvas(scope, title="Reconcile")
        current = await first.get_current_revision(scope, canvas.canvas_id)
        added = await first.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "reconcile-node-add-01",
                "payload": {"node": {"node_id": "cvn_reconcile_node_01", "kind": "image", "title": "A", "execution": {"kind": "image"}}},
            },
        )
        generated = await first.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "reconcile-node-run-01",
                "payload": {"node_id": "cvn_reconcile_node_01"},
            },
        )
        second_added = await first.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": generated.revision.checksum,
                "idempotency_key": "reconcile-node-add-02",
                "payload": {"node": {"node_id": "cvn_reconcile_node_02", "kind": "image", "title": "B", "execution": {"kind": "image"}}},
            },
        )
        await first.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": second_added.revision.checksum,
                "idempotency_key": "reconcile-node-run-02",
                "payload": {"node_id": "cvn_reconcile_node_02"},
            },
        )
        # Hydrate a second process before reconciliation to prove it does not
        # rely on a stale process-local graph.
        await second.get_current_revision(scope, canvas.canvas_id)
        reconcile_task = asyncio.create_task(
            reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_reconcile_01", store=second)
        )
        await started.wait()
        # This semantic action waits on the same header lock.  Its old CAS token
        # must be rejected after reconciliation commits; accepting it would
        # clobber the candidate revision.
        action_task = asyncio.create_task(
            first.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "update_node",
                    "expected_revision_checksum": added.revision.checksum,
                    "idempotency_key": "reconcile-concurrent-edit-01",
                    "payload": {"node_id": "cvn_reconcile_node_01", "changes": {"title": "Edited after"}},
                },
            )
        )
        await asyncio.sleep(0)
        assert not action_task.done()
        release.set()
        events = await reconcile_task
        with pytest.raises(CanvasRevisionConflict):
            await action_task
        assert len(events) == 1
        assert events[0].event_type == "canvas.binding.reconciled"
        assert events[0].action_id is None

        rehydrated = PostgresCanvasStore(_DurableCanvasFactory(durable), run_store=first.run_store)
        latest = await rehydrated.get_current_revision(scope, canvas.canvas_id)
        node = latest.graph.nodes[0]
        assert node.title == "A"
        assert node.current_output is None  # candidate was not auto-adopted
        assert len(node.candidates) == 1
        assert node.candidates[0].source_id == "outv_reconcile_01"
        from generation_studio import models

        # create + two add + two generate; reconciliation adds no
        # CanvasAction receipt of its own.
        assert len(durable.rows[models.CanvasAction]) == 5
        revision_count = len(durable.rows[models.CanvasRevision])
        event_count = len(durable.rows[models.CanvasEvent])
        assert len(await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_reconcile_01", store=second)) == 0
        assert len(durable.rows[models.CanvasRevision]) == revision_count
        assert len(durable.rows[models.CanvasEvent]) == event_count

        durable_revision = await rehydrated.get_current_revision(scope, canvas.canvas_id)
        assert durable_revision.revision_id == latest.revision_id
        assert durable_revision.graph.nodes[0].candidates[0].source_id == "outv_reconcile_01"
        assert durable_revision.graph.nodes[1].candidates == ()

    asyncio.run(scenario())


def test_postgres_reconcile_queries_new_headers_after_worker_hydration() -> None:
    """A long-lived worker discovers API-created Canvases on each pass."""

    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()

        class CanonicalRunStore:
            async def get_run(self, current_scope, run_id):
                return SimpleNamespace(
                    run_id=run_id,
                    workspace_id=current_scope.workspace_id,
                    project_id=current_scope.project_id,
                    status="succeeded",
                    output_version_id="outv_new_header_01",
                    output_asset_ids=("ast_new_header_01",),
                )

            async def resolve_output_version_reference(self, current_scope, output_version_id, **_kwargs):
                return {
                    "output_version_id": output_version_id,
                    "asset_id": "ast_new_header_01",
                    "run_id": "run_new_header_01",
                    "workspace_id": current_scope.workspace_id,
                    "project_id": current_scope.project_id,
                    "checksum": "b" * 64,
                }

        run_store = CanonicalRunStore()
        worker = PostgresCanvasStore(_DurableCanvasFactory(durable), run_store=run_store)
        # This marks the worker scope hydrated while no Canvas exists.
        assert await worker.list_canvases(scope) == []
        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": "run_new_header_01"}

        api = PostgresCanvasStore(
            _DurableCanvasFactory(durable),
            run_store=run_store,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        internal = await api.create_canvas(scope, title="Internal aggregate")
        from generation_studio import models

        internal_revision_row = next(
            row for row in durable.rows[models.CanvasRevision] if row.canvas_id == internal.canvas_id
        )
        internal_graph = CanvasGraph.model_validate(
            {"nodes": [{"node_id": "cvn_internal_sequence", "kind": "storyboard", "title": "Internal", "payload": {"generation_sequence": {"id": "seq_internal_0001"}}}]}
        )
        internal_revision_row.graph_json = internal_graph.model_dump(mode="json")
        from generation_studio.sequence_postgres import _checksum as sequence_checksum
        internal_revision_row.checksum = sequence_checksum(internal_revision_row.graph_json)
        internal_header = next(row for row in durable.rows[models.Canvas] if row.id == internal.canvas_id)
        internal_header.current_revision_checksum = internal_revision_row.checksum
        canvas = await api.create_canvas(scope, title="Created after worker hydration")
        current = await api.get_current_revision(scope, canvas.canvas_id)
        added = await api.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "new-header-node-add",
                "payload": {"node": {"node_id": "cvn_new_header_node", "kind": "image", "title": "A", "execution": {"kind": "image"}}},
            },
        )
        await api.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "new-header-node-run",
                "payload": {"node_id": "cvn_new_header_node"},
            },
        )
        events = await reconcile_canvas_bindings(scope, run_id="run_new_header_01", store=worker)
        assert len(events) == 1
        rehydrated = PostgresCanvasStore(_DurableCanvasFactory(durable), run_store=run_store)
        revision = await rehydrated.get_current_revision(scope, canvas.canvas_id)
        assert revision.graph.nodes[0].candidates[0].source_id == "outv_new_header_01"
        assert [item.canvas_id for item in await worker.list_canvases(scope)] == [canvas.canvas_id]
        assert await reconcile_canvas_bindings(scope, run_id="run_new_header_01", store=worker) == []
        with pytest.raises(Exception):
            await reconcile_canvas_bindings(scope, canvas_id=internal.canvas_id, run_id="run_new_header_01", store=worker)

    asyncio.run(scenario())


def test_postgres_semantic_reads_refresh_after_external_system_revision() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()

        class CanonicalRunStore:
            async def get_run(self, current_scope, run_id):
                return SimpleNamespace(
                    run_id=run_id,
                    workspace_id=current_scope.workspace_id,
                    project_id=current_scope.project_id,
                    status="succeeded",
                    output_version_id="outv_fresh_semantic_01",
                    output_asset_ids=("ast_fresh_semantic_01",),
                )

            async def resolve_output_version_reference(self, current_scope, output_version_id, **_kwargs):
                return {
                    "output_version_id": output_version_id,
                    "asset_id": "ast_fresh_semantic_01",
                    "run_id": "run_fresh_semantic_01",
                    "workspace_id": current_scope.workspace_id,
                    "project_id": current_scope.project_id,
                    "checksum": "e" * 64,
                }

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": "run_fresh_semantic_01"}

        run_store = CanonicalRunStore()
        api = PostgresCanvasStore(
            _DurableCanvasFactory(durable),
            run_store=run_store,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        worker = PostgresCanvasStore(_DurableCanvasFactory(durable), run_store=run_store)
        canvas = await api.create_canvas(scope, title="Fresh semantic")
        initial = await api.get_current_revision(scope, canvas.canvas_id)
        added = await api.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": initial.checksum,
                "idempotency_key": "fresh-semantic-add",
                "payload": {"node": {"node_id": "cvn_fresh_semantic", "kind": "image", "title": "A", "execution": {"kind": "image"}}},
            },
        )
        generated = await api.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "fresh-semantic-generate",
                "payload": {"node_id": "cvn_fresh_semantic"},
            },
        )
        # Long-lived API has already read the old pointer before the worker
        # commits a system revision in another store instance.
        assert (await api.get_current_revision(scope, canvas.canvas_id)).revision_id == generated.revision.revision_id
        events = await reconcile_canvas_bindings(
            scope,
            canvas_id=canvas.canvas_id,
            run_id="run_fresh_semantic_01",
            store=worker,
        )
        assert len(events) == 1

        document = await api.get_canvas(scope, canvas.canvas_id)
        current = await api.get_current_revision(scope, canvas.canvas_id)
        hydration_document, hydration_revision, hydration_layout = await api.get_hydration(scope, canvas.canvas_id)
        assert document.current_revision_id == current.revision_id
        assert document.current_revision_checksum == current.checksum
        assert current.graph.nodes[0].current_output is None
        assert current.graph.nodes[0].candidates[0].source_id == "outv_fresh_semantic_01"
        assert hydration_document.current_revision_id == hydration_revision.revision_id
        assert hydration_document.current_revision_checksum == hydration_revision.checksum
        assert hydration_revision.revision_id == current.revision_id
        assert hydration_layout.canvas_id == canvas.canvas_id
        assert (await api.get_revision(scope, canvas.canvas_id, current.revision_id)).revision_id == current.revision_id
        assert (await api.history(scope, canvas.canvas_id))[0].revision_id == current.revision_id
        assert (await api.events(scope, canvas.canvas_id))[-1].event_id == events[0].event_id
        from generation_studio import models

        counts = {
            model: len(durable.rows[model])
            for model in (models.CanvasRevision, models.CanvasAction, models.CanvasEvent)
        }
        for _ in range(3):
            repeat_document, repeat_revision, _repeat_layout = await api.get_hydration(scope, canvas.canvas_id)
            assert repeat_document.current_revision_id == repeat_revision.revision_id
            assert repeat_document.current_revision_checksum == repeat_revision.checksum
        assert {model: len(durable.rows[model]) for model in counts} == counts

        updated = await api.update_canvas(
            scope,
            canvas.canvas_id,
            {"title": "Fresh semantic renamed", "expected_revision_checksum": current.checksum},
        )
        header = next(row for row in durable.rows[models.Canvas] if row.id == canvas.canvas_id)
        assert updated.title == "Fresh semantic renamed"
        assert header.title == "Fresh semantic renamed"
        assert header.current_revision_id == current.revision_id
        assert header.current_revision_checksum == current.checksum
        assert {model: len(durable.rows[model]) for model in counts} == counts

        with pytest.raises(CanvasRevisionConflict):
            await api.update_canvas(
                scope,
                canvas.canvas_id,
                {"title": "Must not win", "expected_revision_checksum": generated.revision.checksum},
            )
        assert header.title == "Fresh semantic renamed"
        assert header.current_revision_id == current.revision_id
        assert {model: len(durable.rows[model]) for model in counts} == counts

        no_cas = await api.update_canvas(scope, canvas.canvas_id, {"brief": "Metadata only"})
        assert no_cas.brief == "Metadata only"
        assert header.current_revision_id == current.revision_id
        assert header.current_revision_checksum == current.checksum
        assert {model: len(durable.rows[model]) for model in counts} == counts

        adopted = await api.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "adopt_output",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "fresh-semantic-adopt-after-metadata",
                "payload": {
                    "node_id": "cvn_fresh_semantic",
                    "candidate_id": current.graph.nodes[0].candidates[0].binding_id,
                },
            },
        )
        assert adopted.revision.parent_revision_id == current.revision_id
        assert adopted.revision.graph.nodes[0].current_output is not None

    asyncio.run(scenario())


def test_postgres_failed_hydration_is_not_sticky_and_retries_cleanly() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        writer = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await writer.create_canvas(scope, title="Hydration retry")

        class FailingReadSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            async def execute(self, _statement, _params=None):
                raise RuntimeError("transient hydration failure")

            async def rollback(self):
                return None

        class FlakyFactory:
            def __init__(self):
                self.fail = True

            def __call__(self):
                if self.fail:
                    self.fail = False
                    return FailingReadSession()
                return _DurableCanvasSession(durable)

        reader = PostgresCanvasStore(FlakyFactory())
        with pytest.raises(RuntimeError, match="transient hydration failure"):
            await reader.load_scope(scope)
        assert (scope.principal_id, scope.workspace_id, scope.project_id) not in reader._hydrated_scopes
        assert reader.canvases == {}
        await reader.load_scope(scope)
        assert (scope.principal_id, scope.workspace_id, scope.project_id) in reader._hydrated_scopes
        assert (await reader.get_canvas(scope, canvas.canvas_id)).canvas_id == canvas.canvas_id

    asyncio.run(scenario())


def test_postgres_broad_reconcile_skips_disappeared_or_newly_archived_targets_but_not_corruption() -> None:
    async def scenario() -> None:
        scope = _scope()
        durable = _DurableCanvasState()
        from generation_studio import models

        class RacingStore(PostgresCanvasStore):
            async def _list_canvas_ids_for_reconcile(self, current_scope, canvas_cls):
                ids = await super()._list_canvas_ids_for_reconcile(current_scope, canvas_cls)
                for row in durable.rows[models.Canvas]:
                    if row.id in ids:
                        row.status = "archived"
                return ["cvs_disappeared_target", *ids]

        setup = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await setup.create_canvas(scope, title="Archive race")
        racing = RacingStore(_DurableCanvasFactory(durable))
        assert await reconcile_canvas_bindings(scope, run_id="run_archive_race", store=racing) == []
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_archive_race", store=racing) == []
        with pytest.raises(Exception):
            await reconcile_canvas_bindings(scope, canvas_id="cvs_disappeared_target", run_id="run_archive_race", store=racing)

        corrupt = await setup.create_canvas(scope, title="Corrupt pointer")
        corrupt_header = next(row for row in durable.rows[models.Canvas] if row.id == corrupt.canvas_id)
        corrupt_header.status = "active"
        corrupt_header.current_revision_id = None
        broad = PostgresCanvasStore(_DurableCanvasFactory(durable))
        with pytest.raises(CanvasError, match="current revision"):
            await reconcile_canvas_bindings(scope, run_id="run_corrupt_pointer", store=broad)
        corrupt_header.status = "archived"

        first = await setup.create_canvas(scope, title="Cross pointer one")
        second = await setup.create_canvas(scope, title="Cross pointer two")
        cross_store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        await cross_store.load_scope(scope)
        first_header = next(row for row in durable.rows[models.Canvas] if row.id == first.canvas_id)
        second_header = next(row for row in durable.rows[models.Canvas] if row.id == second.canvas_id)
        first_header.current_revision_id = second_header.current_revision_id
        first_header.current_revision_checksum = second_header.current_revision_checksum
        with pytest.raises(CanvasRevisionIntegrityError, match="belongs to another Canvas"):
            await reconcile_canvas_bindings(
                scope,
                run_id="run_cross_canvas_pointer",
                store=cross_store,
            )

    asyncio.run(scenario())


def test_reconcile_does_not_target_historical_run_after_regenerate() -> None:
    """Only the latest generation dispatch remains an active linkage."""

    async def scenario() -> None:
        scope = _scope()

        async def resolve(_scope, _node, *, run_id=None, job_id=None):
            target = run_id or job_id
            return {
                "source_type": "output_version",
                "source_id": "outv_historical_0001" if target == "run_old_0001" else "outv_latest_0001",
                "source_checksum": "c" * 64,
                "run_id": target,
            }

        async def dispatch(_scope, _node, *, regenerate=False, **_kwargs):
            return {"run_id": "run_latest_0001" if regenerate else "run_old_0001"}

        store = InMemoryCanvasStore(dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch))
        canvas = await store.create_canvas(scope, title="Regenerate lineage")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "historical-node-add",
                "payload": {"node": {"node_id": "cvn_historical_node", "kind": "image", "title": "A", "execution": {"kind": "image"}}},
            },
        )
        generated_old = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "historical-run-old",
                "payload": {"node_id": "cvn_historical_node"},
            },
        )
        adopted = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "adopt_output",
                "expected_revision_checksum": generated_old.revision.checksum,
                "idempotency_key": "historical-adopt-old",
                "payload": {"node_id": "cvn_historical_node", "binding": {"source_type": "output_version", "source_id": "outv_historical_0001", "source_checksum": "c" * 64, "run_id": "run_old_0001"}},
            },
        )
        regenerated = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "regenerate_node",
                "expected_revision_checksum": adopted.revision.checksum,
                "idempotency_key": "historical-run-latest",
                "payload": {"node_id": "cvn_historical_node"},
            },
        )
        assert regenerated.revision.graph.nodes[0].payload["run_id"] == "run_latest_0001"
        store.source_resolver = resolve
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_old_0001", store=store) == []
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_latest_0001", store=store)
        latest = await store.get_current_revision(scope, canvas.canvas_id)
        node = latest.graph.nodes[0]
        assert node.current_output == adopted.revision.graph.nodes[0].current_output
        assert [item.source_id for item in node.candidates] == ["outv_latest_0001"]

    asyncio.run(scenario())


def test_postgres_run_store_binding_requires_canonical_scope_and_checksum() -> None:
    async def scenario() -> None:
        scope = _scope()

        class RunStore:
            def __init__(self, run):
                self.run = run

            async def get_run(self, _scope, _run_id):
                return self.run

        valid = {
            "run_id": "run_binding_0001",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "request_digest": "a" * 64,
        }
        store = PostgresCanvasStore(None, run_store=RunStore(valid))
        binding = await store._validate_binding(scope, CanvasSourceBinding(source_type="run", source_id="run_binding_0001"))
        assert binding.source_checksum == "a" * 64

        missing_checksum = PostgresCanvasStore(
            None,
            run_store=RunStore({"run_id": "run_binding_0001", "workspace_id": scope.workspace_id, "project_id": scope.project_id}),
        )
        with pytest.raises(CanvasError, match="checksum"):
            await missing_checksum._validate_binding(scope, CanvasSourceBinding(source_type="run", source_id="run_binding_0001"))

        wrong_scope = PostgresCanvasStore(
            None,
            run_store=RunStore({**valid, "workspace_id": "wsp_foreign_0001"}),
        )
        with pytest.raises(CanvasError, match="scope"):
            await wrong_scope._validate_binding(scope, CanvasSourceBinding(source_type="run", source_id="run_binding_0001"))

        with pytest.raises(CanvasRevisionConflict, match="stale"):
            await store._validate_binding(
                scope,
                CanvasSourceBinding(source_type="run", source_id="run_binding_0001", source_checksum="b" * 64),
            )

    asyncio.run(scenario())


def test_job_only_reconcile_uses_source_resolver_instead_of_run_store() -> None:
    async def scenario() -> None:
        scope = _scope()
        run_calls = 0

        class RunStore:
            async def get_run(self, *_args, **_kwargs):
                nonlocal run_calls
                run_calls += 1
                raise AssertionError("job-only reconciliation must not treat a job ID as a Run ID")

        async def resolve(_scope, _node, *, run_id=None, job_id=None):
            assert run_id is None
            assert job_id == "pgj_job_binding_0001"
            return {
                "source_type": "output_version",
                "source_id": "outv_job_binding_0001",
                "source_checksum": "d" * 64,
                "run_id": "run_job_binding_0001",
            }

        class PromptStore:
            async def create_job(self, *_args, **_kwargs):
                return {"job_id": "pgj_job_binding_0001"}

        store = PostgresCanvasStore(
            None,
            run_store=RunStore(),
            source_resolver=resolve,
            dispatcher=CanvasExecutionDispatcher(prompt_store=PromptStore()),
        )
        canvas = await store.create_canvas(scope, title="Job resolver")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "job-resolver-node-add",
                "payload": {"node": {"node_id": "cvn_job_resolver_node", "kind": "text", "title": "A", "execution": {"kind": "prompt"}}},
            },
        )
        await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "job-resolver-node-run",
                "payload": {"node_id": "cvn_job_resolver_node"},
            },
        )
        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, job_id="pgj_job_binding_0001", store=store)
        assert len(events) == 1
        assert run_calls == 0
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        assert revision.graph.nodes[0].candidates[0].source_id == "outv_job_binding_0001"

    asyncio.run(scenario())


def test_postgres_commit_failure_propagates_and_rolls_back_projection() -> None:
    """A configured durable store must not report success after commit failure."""

    class FailingSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _statement):
            # Hydration succeeds with an empty durable scope; the write
            # transaction below is the operation that fails at commit.
            return _CanvasRowsResult([])

        def add(self, _value):
            return None

        async def commit(self):
            raise RuntimeError("database unavailable")

        async def rollback(self):
            return None

    class FailingFactory:
        def __call__(self):
            return FailingSession()

    async def scenario() -> None:
        scope = _scope()
        store = PostgresCanvasStore(FailingFactory())
        with pytest.raises(RuntimeError, match="database unavailable"):
            await store.create_canvas(scope, title="must not be projected")
        assert not store.canvases
        assert not store.revisions

    asyncio.run(scenario())


def test_postgres_create_flushes_header_and_revision_before_advancing_pointer() -> None:
    """The immediate scoped FK requires an explicit three-step create order."""

    from generation_studio import models

    observations: list[tuple[str, bool, bool, bool]] = []

    class Result:
        def scalars(self):
            return self

        def all(self):
            return []

    class Session:
        def __init__(self):
            self.rows: list[object] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _statement):
            return Result()

        async def scalar(self, _statement):
            return None

        async def get(self, _model, _identity):
            return None

        def add(self, value):
            self.rows.append(value)

        def _observe(self, stage: str) -> None:
            header = next((row for row in self.rows if isinstance(row, models.Canvas)), None)
            revision = next((row for row in self.rows if isinstance(row, models.CanvasRevision)), None)
            observations.append((stage, header is not None, revision is not None, bool(getattr(header, "current_revision_id", None))))

        async def flush(self):
            self._observe("flush")

        async def commit(self):
            self._observe("commit")

    class Factory:
        def __call__(self):
            return Session()

    async def scenario() -> None:
        store = PostgresCanvasStore(Factory())
        created = await store.create_canvas(_scope(), title="Ordered create")
        assert created.current_revision_id is not None

    asyncio.run(scenario())

    write_observations = [entry for entry in observations if entry[1]]
    assert write_observations[0] == ("flush", True, False, False)
    assert write_observations[1] == ("flush", True, True, False)
    assert write_observations[-1] == ("commit", True, True, True)


def test_postgres_rejects_graph_only_checksum_after_canonical_cutover() -> None:
    """A pre-envelope checksum must not be projected into the new contract."""

    from generation_studio import models

    scope = _scope()
    canvas_id = "cvs_legacy_canvas_0001"
    revision_id = "cvr_legacy_revision_0001"
    graph = CanvasGraph()
    graph_json = graph.model_dump(mode="json")
    legacy_checksum = hashlib.sha256(
        json.dumps(graph_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    row_canvas = SimpleNamespace(
        id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        title="Legacy canvas",
        brief="",
        status="active",
        current_revision_id=revision_id,
        current_revision_checksum=legacy_checksum,
    )
    row_revision = SimpleNamespace(
        id=revision_id,
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        revision=1,
        parent_revision_id=None,
        graph_json=graph_json,
        change_summary_json=[],
        checksum=legacy_checksum,
        created_by="user",
    )

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return list(self.rows)

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, statement):
            entity = statement.column_descriptions[0]["entity"]
            if entity is models.Canvas:
                return Result([row_canvas])
            if entity is models.CanvasRevision:
                return Result([row_revision])
            return Result([])

    class Factory:
        def __call__(self):
            return Session()

    async def scenario() -> None:
        store = PostgresCanvasStore(Factory())
        with pytest.raises(CanvasRevisionIntegrityError, match="checksum"):
            await store.load_scope(scope)
        assert not store.canvases
        assert not store.revisions

    asyncio.run(scenario())


def test_postgres_rejects_invalid_legacy_checksum_or_graph_instead_of_hiding_it() -> None:
    scope = _scope()
    graph = CanvasGraph()
    base = dict(
        id="cvr_legacy_revision_0002",
        canvas_id="cvs_legacy_canvas_0002",
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        revision=1,
        parent_revision_id=None,
        graph_json=graph.model_dump(mode="json"),
        change_summary_json=[],
        checksum="0" * 64,
        created_by="user",
    )
    with pytest.raises(CanvasRevisionIntegrityError):
        PostgresCanvasStore._revision_from_row(SimpleNamespace(**base))

    invalid_graph = dict(base, id="cvr_legacy_revision_0003", graph_json={"nodes": [{"not_a_canvas_field": True}]})
    with pytest.raises(CanvasRevisionIntegrityError):
        PostgresCanvasStore._revision_from_row(SimpleNamespace(**invalid_graph))


def test_postgres_load_scope_does_not_hide_corrupt_revision_rows() -> None:
    from generation_studio import models

    scope = _scope()
    canvas_id = "cvs_corrupt_canvas_0001"
    revision_id = "cvr_corrupt_revision_0001"
    row_canvas = SimpleNamespace(
        id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        title="Corrupt canvas",
        brief="",
        status="active",
        current_revision_id=revision_id,
        current_revision_checksum="0" * 64,
    )
    row_revision = SimpleNamespace(
        id=revision_id,
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        revision=1,
        parent_revision_id=None,
        graph_json=CanvasGraph().model_dump(mode="json"),
        change_summary_json=[],
        checksum="0" * 64,
        created_by="user",
    )

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return list(self.rows)

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, statement):
            entity = statement.column_descriptions[0]["entity"]
            if entity is models.Canvas:
                return Result([row_canvas])
            if entity is models.CanvasRevision:
                return Result([row_revision])
            return Result([])

    class Factory:
        def __call__(self):
            return Session()

    async def scenario() -> None:
        store = PostgresCanvasStore(Factory())
        with pytest.raises(CanvasRevisionIntegrityError):
            await store.load_scope(scope)
        assert not store.canvases
        assert not store.revisions
        assert _scope_key_not_hydrated(store, scope)

    asyncio.run(scenario())


def _scope_key_not_hydrated(store: PostgresCanvasStore, scope: ScopeContext) -> bool:
    return (scope.principal_id, scope.workspace_id, scope.project_id) not in store._hydrated_scopes


def test_postgres_create_same_idempotency_key_replays_one_durable_winner_across_instances() -> None:
    """Advisory-lock create retries share one header/revision/receipt set."""

    from generation_studio import models

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return list(self.rows)

    class DurableState:
        def __init__(self):
            self.rows: dict[type, list[object]] = {
                models.Canvas: [],
                models.CanvasRevision: [],
                models.CanvasLayout: [],
                models.CanvasAction: [],
                models.CanvasEvent: [],
            }
            self.lock = asyncio.Lock()

    class Session:
        def __init__(self, durable: DurableState):
            self.durable = durable
            self.pending: list[object] = []
            self.lock_held = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            if self.lock_held:
                self.durable.lock.release()
                self.lock_held = False

        async def execute(self, statement, _params=None):
            if "pg_advisory_xact_lock" in str(statement):
                await self.durable.lock.acquire()
                self.lock_held = True
                return Result([])
            entity = getattr(statement, "column_descriptions", [{}])[0].get("entity")
            return Result(self.durable.rows.get(entity, []))

        def add(self, value):
            self.pending.append(value)

        async def flush(self):
            return None

        async def commit(self):
            for value in self.pending:
                for cls in self.durable.rows:
                    if isinstance(value, cls):
                        self.durable.rows[cls].append(value)
                        break
            self.pending.clear()
            if self.lock_held:
                self.durable.lock.release()
                self.lock_held = False

        async def rollback(self):
            self.pending.clear()
            if self.lock_held:
                self.durable.lock.release()
                self.lock_held = False

    class Factory:
        def __init__(self, durable: DurableState):
            self.durable = durable

        def __call__(self):
            return Session(self.durable)

    async def scenario() -> None:
        scope = _scope()
        durable = DurableState()
        first = PostgresCanvasStore(Factory(durable))
        second = PostgresCanvasStore(Factory(durable))
        results = await asyncio.gather(
            first.create_canvas(scope, title="same body", brief="brief", idempotency_key="cross-process-create-01"),
            second.create_canvas(scope, title="same body", brief="brief", idempotency_key="cross-process-create-01"),
        )
        assert results[0].canvas_id == results[1].canvas_id
        assert len(durable.rows[models.Canvas]) == 1
        assert len(durable.rows[models.CanvasRevision]) == 1
        assert len(durable.rows[models.CanvasAction]) == 1
        assert len(durable.rows[models.CanvasEvent]) == 1
        assert results[1].current_revision_id == results[0].current_revision_id
        with pytest.raises(IdempotencyConflict):
            await second.create_canvas(scope, title="different body", brief="brief", idempotency_key="cross-process-create-01")
        assert len(durable.rows[models.Canvas]) == 1
        assert len(durable.rows[models.CanvasRevision]) == 1

        explicit_key = "cross-process-explicit-01"
        await first.create_canvas(scope, title="explicit", canvas_id="cvs_explicit_canvas_0001", idempotency_key=explicit_key)
        with pytest.raises(IdempotencyConflict):
            await second.create_canvas(scope, title="explicit", canvas_id="cvs_explicit_canvas_0002", idempotency_key=explicit_key)
        assert len(durable.rows[models.Canvas]) == 2
        assert len(durable.rows[models.CanvasRevision]) == 2

    asyncio.run(scenario())


def test_postgres_create_replay_rejects_missing_current_pointer_or_inconsistent_checksum() -> None:
    """A durable receipt must not make a corrupt Canvas header look healthy."""

    graph = CanvasGraph()
    canvas_id = "cvs_replay_integrity_0001"
    result_revision_id = "cvr_replay_result_0001"
    digest = "a" * 64
    revision_row = SimpleNamespace(
        id=result_revision_id,
        canvas_id=canvas_id,
        principal_id=_scope().principal_id,
        workspace_id=_scope().workspace_id,
        project_id=_scope().project_id,
        revision=1,
        parent_revision_id=None,
        graph_json=graph.model_dump(mode="json"),
        change_summary_json=[],
        checksum=canonical_canvas_checksum(canvas_id, None, graph),
        created_by="user",
    )
    winner_row = SimpleNamespace(
        id="cva_replay_create_0001",
        canvas_id=canvas_id,
        principal_id=_scope().principal_id,
        workspace_id=_scope().workspace_id,
        project_id=_scope().project_id,
        actor_type="user",
        action_type="add_node",
        request_json={"create": True},
        request_digest=digest,
        base_revision_id=result_revision_id,
        base_revision_checksum=revision_row.checksum,
        result_revision_id=result_revision_id,
        result_json={"created": True},
        status="succeeded",
        idempotency_key="replay-integrity-01",
    )
    scope = _scope()

    async def scenario() -> None:
        async def replay(header):
            store = PostgresCanvasStore(None)

            async def lock_header(*_args):
                return header

            async def read_revisions(*_args):
                return [revision_row]

            async def read_actions(*_args):
                return [winner_row]

            async def read_events(*_args):
                return []

            async def read_event(*_args):
                return None

            async def read_layout(*_args):
                return None

            store._lock_header = lock_header  # type: ignore[method-assign]
            store._read_canvas_revisions = read_revisions  # type: ignore[method-assign]
            store._read_canvas_actions = read_actions  # type: ignore[method-assign]
            store._read_canvas_events = read_events  # type: ignore[method-assign]
            store._read_event_for_action = read_event  # type: ignore[method-assign]
            store._read_canvas_layout = read_layout  # type: ignore[method-assign]
            with pytest.raises(CanvasRevisionIntegrityError):
                await store._load_create_winner(
                    None,
                    scope,
                    winner_row,
                    object(),
                    object(),
                    None,
                    object(),
                    object(),
                    digest=digest,
                    idempotency_key="replay-integrity-01",
                )

        await replay(
            SimpleNamespace(
                id=canvas_id,
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                title="broken pointer",
                brief="",
                status="active",
                current_revision_id="cvr_missing_current_0001",
                current_revision_checksum=None,
            )
        )
        await replay(
            SimpleNamespace(
                id=canvas_id,
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                title="broken checksum",
                brief="",
                status="active",
                current_revision_id=result_revision_id,
                current_revision_checksum="0" * 64,
            )
        )

    asyncio.run(scenario())


def test_canvas_binding_resolver_enriches_canonical_lineage_and_rejects_mismatch() -> None:
    async def scenario() -> None:
        scope = _scope()
        checksum = "b" * 64

        async def resolve(_scope, binding):
            if binding.source_type == "asset":
                return {"asset_id": binding.source_id, "run_id": "run_binding_0001", "checksum": checksum}
            if binding.source_type == "output_version":
                return {
                    "output_version_id": binding.source_id,
                    "asset_id": "ast_binding_0001",
                    "run_id": "run_binding_0002",
                    "checksum": checksum,
                }
            return {"run_id": binding.source_id, "checksum": checksum}

        store = InMemoryCanvasStore(source_resolver=resolve)
        asset = await store._validate_binding(scope, CanvasSourceBinding(source_type="asset", source_id="ast_binding_0001"))
        assert asset.asset_id == "ast_binding_0001"
        assert asset.run_id == "run_binding_0001"
        assert asset.source_checksum == checksum

        output = await store._validate_binding(scope, CanvasSourceBinding(source_type="output_version", source_id="outv_binding_0001"))
        assert output.output_version_id == "outv_binding_0001"
        assert output.asset_id == "ast_binding_0001"
        assert output.run_id == "run_binding_0002"
        assert output.source_checksum == checksum

        run = await store._validate_binding(scope, CanvasSourceBinding(source_type="run", source_id="run_binding_0003"))
        assert run.run_id == "run_binding_0003"
        assert run.source_checksum == checksum

        canvas = await store.create_canvas(scope, title="Binding revision")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(scope, canvas.canvas_id, {
            "action_type": "add_node",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": "binding-lineage-add-01",
            "payload": {"node": {"node_id": "cvn_binding_lineage_01", "kind": "image", "title": "Binding"}},
        })
        bound = await store.execute_action(scope, canvas.canvas_id, {
            "action_type": "bind_existing_output",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": "binding-lineage-bind-01",
            "payload": {"node_id": "cvn_binding_lineage_01", "binding": {"source_type": "asset", "source_id": "ast_binding_0001"}},
        })
        revision_binding = bound.revision.graph.nodes[0].current_output
        assert revision_binding is not None
        assert revision_binding.asset_id == "ast_binding_0001"
        assert revision_binding.run_id == "run_binding_0001"
        assert revision_binding.source_checksum == checksum

        mismatch = CanvasSourceBinding(source_type="output_version", source_id="outv_binding_0001", run_id="run_other_0001")
        with pytest.raises(CanvasError, match="lineage"):
            await store._validate_binding(scope, mismatch)

    asyncio.run(scenario())
