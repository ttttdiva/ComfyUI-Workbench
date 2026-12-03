from __future__ import annotations

import asyncio

from generation_studio.canvas import CanvasGraph, InMemoryCanvasStore, PostgresCanvasStore, canonical_canvas_checksum
from generation_studio.domain import MembershipRole, ScopeContext


class _DurableRowsResult:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self):
        return self

    def all(self):
        return list(self.rows)


class _DurableState:
    def __init__(self):
        from generation_studio import models

        self.models = models
        self.rows = {
            model: []
            for model in (
                models.Canvas,
                models.CanvasRevision,
                models.CanvasLayout,
                models.CanvasAction,
                models.CanvasEvent,
            )
        }


class _DurableSession:
    def __init__(self, state):
        self.state = state
        self.pending = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def execute(self, statement, _params=None):
        try:
            entity = statement.column_descriptions[0]["entity"]
        except (AttributeError, IndexError, KeyError, TypeError):
            entity = None
        return _DurableRowsResult(self.state.rows.get(entity, []))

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

    async def rollback(self):
        self.pending.clear()


class _DurableFactory:
    def __init__(self, state):
        self.state = state

    def __call__(self):
        return _DurableSession(self.state)


def test_adopted_upstream_change_stales_descendants_and_preserves_outputs() -> None:
    async def scenario() -> None:
        scope = ScopeContext(principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", role=MembershipRole.OWNER)
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Stale")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        async def act(kind: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": kind, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision
        await act("add_node", {"node": {"node_id": "cvn_aaaaaaaaaaaa", "kind": "asset", "title": "A"}}, "stale-add-a")
        await act("add_node", {"node": {"node_id": "cvn_bbbbbbbbbbbb", "kind": "storyboard", "title": "H", "execution": {"kind": "h3"}}}, "stale-add-h")
        await act("add_node", {"node": {"node_id": "cvn_cccccccccccc", "kind": "edit", "title": "E", "execution": {"kind": "pipeline"}}}, "stale-add-e")
        await act("connect_nodes", {"edge": {"edge_id": "cve2_aaaaaaaaaaaa", "source_node_id": "cvn_aaaaaaaaaaaa", "target_node_id": "cvn_bbbbbbbbbbbb", "relation": "depends_on"}}, "stale-edge-a")
        await act("connect_nodes", {"edge": {"edge_id": "cve2_bbbbbbbbbbbb", "source_node_id": "cvn_bbbbbbbbbbbb", "target_node_id": "cvn_cccccccccccc", "relation": "edit_input"}}, "stale-edge-h")
        await act("adopt_output", {"node_id": "cvn_aaaaaaaaaaaa", "binding": {"source_type": "asset", "source_id": "ast_aaaaaaaaaaaa", "source_checksum": "0" * 64}}, "stale-bind-a1")
        await act("generate_node", {"node_id": "cvn_bbbbbbbbbbbb"}, "stale-gen-h")
        await act("adopt_output", {"node_id": "cvn_bbbbbbbbbbbb", "binding": {"source_type": "h3_revision", "source_id": "h3r_aaaaaaaaaaaa", "source_checksum": "1" * 64}}, "stale-bind-h")
        await act("generate_node", {"node_id": "cvn_cccccccccccc"}, "stale-gen-e")
        await act("adopt_output", {"node_id": "cvn_cccccccccccc", "binding": {"source_type": "pipeline_run", "source_id": "prun_aaaaaaaaaaaa", "source_checksum": "2" * 64}}, "stale-bind-e")
        old_h, old_e = revision.graph.nodes[1].current_output, revision.graph.nodes[2].current_output
        await act("adopt_output", {"node_id": "cvn_aaaaaaaaaaaa", "binding": {"source_type": "asset", "source_id": "ast_bbbbbbbbbbbb", "source_checksum": "3" * 64}}, "stale-bind-a2")
        assert revision.graph.nodes[1].status == "stale"
        assert revision.graph.nodes[2].status == "stale"
        assert revision.graph.nodes[1].current_output == old_h
        assert revision.graph.nodes[2].current_output == old_e
        await act("generate_node", {"node_id": "cvn_bbbbbbbbbbbb"}, "stale-regen-h")
        assert revision.graph.nodes[1].status != "stale"
        assert revision.graph.nodes[2].status == "stale"
    asyncio.run(scenario())


def test_postgres_transitive_stale_evidence_survives_reload() -> None:
    async def scenario() -> None:
        scope = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        durable = _DurableState()
        store = PostgresCanvasStore(_DurableFactory(durable))
        canvas = await store.create_canvas(scope, title="Durable stale")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {
                        "action_type": action_type,
                        "expected_revision_checksum": revision.checksum,
                        "idempotency_key": key,
                        "payload": payload,
                    },
                )
            ).revision

        await act("add_node", {"node": {"node_id": "cvn_stale_reload_a", "kind": "asset", "title": "A"}}, "stale-reload-add-a")
        await act("add_node", {"node": {"node_id": "cvn_stale_reload_b", "kind": "edit", "title": "B", "execution": {"kind": "pipeline"}}}, "stale-reload-add-b")
        await act("add_node", {"node": {"node_id": "cvn_stale_reload_c", "kind": "export", "title": "C", "execution": {"kind": "pipeline"}}}, "stale-reload-add-c")
        await act("connect_nodes", {"edge": {"edge_id": "cve2_stale_reload_a", "source_node_id": "cvn_stale_reload_a", "target_node_id": "cvn_stale_reload_b", "relation": "depends_on"}}, "stale-reload-edge-a")
        await act("connect_nodes", {"edge": {"edge_id": "cve2_stale_reload_b", "source_node_id": "cvn_stale_reload_b", "target_node_id": "cvn_stale_reload_c", "relation": "edit_input"}}, "stale-reload-edge-b")
        await act("adopt_output", {"node_id": "cvn_stale_reload_a", "binding": {"source_type": "asset", "source_id": "ast_stale_reload_a", "source_checksum": "0" * 64}}, "stale-reload-bind-a1")
        await act("generate_node", {"node_id": "cvn_stale_reload_b"}, "stale-reload-gen-b")
        await act("adopt_output", {"node_id": "cvn_stale_reload_b", "binding": {"source_type": "h3_revision", "source_id": "h3r_stale_reload_a", "source_checksum": "1" * 64}}, "stale-reload-bind-b")
        await act("generate_node", {"node_id": "cvn_stale_reload_c"}, "stale-reload-gen-c")
        await act("adopt_output", {"node_id": "cvn_stale_reload_c", "binding": {"source_type": "pipeline_run", "source_id": "prun_stale_reload_a", "source_checksum": "2" * 64}}, "stale-reload-bind-c")
        old_b = revision.graph.nodes[1].current_output
        old_c = revision.graph.nodes[2].current_output
        await act("adopt_output", {"node_id": "cvn_stale_reload_a", "binding": {"source_type": "asset", "source_id": "ast_stale_reload_b", "source_checksum": "3" * 64}}, "stale-reload-bind-a2")
        assert revision.graph.nodes[1].status == "stale"
        assert revision.graph.nodes[2].status == "stale"

        rehydrated = PostgresCanvasStore(_DurableFactory(durable))
        loaded = await rehydrated.get_current_revision(scope, canvas.canvas_id)
        assert loaded.revision_id == revision.revision_id
        assert loaded.graph.nodes[1].status == "stale"
        assert loaded.graph.nodes[2].status == "stale"
        assert loaded.graph.nodes[1].current_output == old_b
        assert loaded.graph.nodes[2].current_output == old_c
        assert loaded.graph.nodes[1].stale_inputs
        assert loaded.graph.nodes[2].stale_inputs

        # A second durable recomputation is idempotent: no synthetic action or
        # extra revision/event is emitted when stale evidence is unchanged.
        from generation_studio import models

        revision_count = len(durable.rows[models.CanvasRevision])
        event_count = len(durable.rows[models.CanvasEvent])
        recomputed = await rehydrated.recompute_stale(scope, canvas.canvas_id)
        assert recomputed.revision_id == revision.revision_id
        assert len(durable.rows[models.CanvasRevision]) == revision_count
        assert len(durable.rows[models.CanvasEvent]) == event_count

    asyncio.run(scenario())


def test_worker_system_event_rehydrates_into_canvas_owner_projection() -> None:
    async def scenario() -> None:
        owner = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        worker = ScopeContext(
            principal_id="prn_wwwwwwwwwwww",
            session_id="ses_wwwwwwwwwwww",
            workspace_id=owner.workspace_id,
            project_id=owner.project_id,
            role=MembershipRole.WORKER,
        )
        durable = _DurableState()
        owner_store = PostgresCanvasStore(_DurableFactory(durable))
        canvas = await owner_store.create_canvas(
            owner,
            title="Worker stale event",
            graph={"nodes": [{"node_id": "cvn_worker_stale", "kind": "image", "title": "A"}]},
        )
        # Seed a legacy/system-owned stale projection directly in the durable
        # fixture. Public create is intentionally authority-neutral.
        from generation_studio import models

        revision_row = next(row for row in durable.rows[models.CanvasRevision] if row.canvas_id == canvas.canvas_id)
        graph = CanvasGraph.model_validate(
            {"nodes": [{"node_id": "cvn_worker_stale", "kind": "image", "title": "A", "status": "stale"}]}
        )
        revision_row.graph_json = graph.model_dump(mode="json")
        revision_row.checksum = canonical_canvas_checksum(canvas.canvas_id, None, graph)
        header = next(row for row in durable.rows[models.Canvas] if row.id == canvas.canvas_id)
        header.current_revision_checksum = revision_row.checksum
        worker_store = PostgresCanvasStore(_DurableFactory(durable))
        recomputed = await worker_store.recompute_stale(worker, canvas.canvas_id)
        assert recomputed.created_by == "system"
        assert recomputed.revision == 2

        rehydrated = PostgresCanvasStore(_DurableFactory(durable))
        owner_events = await rehydrated.events(owner, canvas.canvas_id)
        event = next(item for item in owner_events if item.event_type == "canvas.stale.recomputed")
        assert event.action_id is None
        assert event.principal_id == owner.principal_id

    asyncio.run(scenario())
