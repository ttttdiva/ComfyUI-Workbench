from __future__ import annotations

import asyncio

import pytest

from generation_studio.canvas import CanvasExecutionDispatcher, InMemoryCanvasStore
from generation_studio.domain import MembershipRole, ScopeContext


def _scope() -> ScopeContext:
    return ScopeContext(principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", role=MembershipRole.OWNER)


def test_typed_actions_cover_graph_and_review_lifecycle() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore(skills={"skd_aaaaaaaaaaaa": object()})
        canvas = await store.create_canvas(scope, title="Actions")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision
        await act("add_node", {"node": {"node_id": "cvn_aaaaaaaaaaaa", "kind": "image", "title": "A"}}, "act-add-001")
        await act("update_node", {"node_id": "cvn_aaaaaaaaaaaa", "changes": {"title": "B"}}, "act-upd-001")
        await act("group_nodes", {"group_id": "cvg_aaaaaaaaaaaa", "title": "Group", "node_ids": ["cvn_aaaaaaaaaaaa"]}, "act-grp-001")
        await act("reorder_group", {"group_id": "cvg_aaaaaaaaaaaa", "order_index": 2}, "act-reo-001")
        await act("submit_review", {"node_id": "cvn_aaaaaaaaaaaa", "decision": "accepted"}, "act-rev-001")
        await act("request_revision", {"node_id": "cvn_aaaaaaaaaaaa", "instruction": "Try another crop"}, "act-req-001")
        await act("ungroup_nodes", {"group_id": "cvg_aaaaaaaaaaaa"}, "act-ungrp-001")
        await act("remove_node", {"node_id": "cvn_aaaaaaaaaaaa"}, "act-rem-001")
        assert revision.graph.nodes == ()
    asyncio.run(scenario())


def test_generate_uses_injected_existing_dispatcher() -> None:
    async def scenario() -> None:
        calls: list[str] = []
        async def generate(scope, **kwargs):
            calls.append("existing")
            return {"job_id": "pgj_aaaaaaaaaaaa", "run_id": "run_aaaaaaaaaaaa"}
        class Existing:
            create_job = generate
        scope = _scope()
        store = InMemoryCanvasStore(dispatcher=CanvasExecutionDispatcher(prompt_store=Existing()))
        canvas = await store.create_canvas(scope, title="Dispatch")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        result = await store.execute_action(scope, canvas.canvas_id, {"action_type": "add_node", "expected_revision_checksum": current.checksum, "idempotency_key": "dispatch-add-001", "payload": {"node": {"node_id": "cvn_aaaaaaaaaaaa", "kind": "text", "title": "T", "execution": {"kind": "prompt"}}}})
        generated = await store.execute_action(scope, canvas.canvas_id, {"action_type": "generate_node", "expected_revision_checksum": result.revision.checksum, "idempotency_key": "dispatch-gen-001", "payload": {"node_id": "cvn_aaaaaaaaaaaa"}})
        assert calls == ["existing"]
        assert generated.revision.graph.nodes[0].payload["run_id"] == "run_aaaaaaaaaaaa"
        assert generated.revision.graph.nodes[0].payload["job_id"] == "pgj_aaaaaaaaaaaa"
    asyncio.run(scenario())


def test_storyboard_source_is_resolved_server_side_and_browser_hints_are_ignored() -> None:
    async def scenario() -> None:
        calls: list[dict] = []

        async def resolve(scope, source):
            assert scope.project_id == "prj_aaaaaaaaaaaa"
            calls.append(dict(source))
            return {
                "kind": "image",
                "title": "Canonical scene title",
                "instruction": "Canonical scene prompt",
                "payload": {
                    "contract": "storyboard-scene.v1",
                    "sequence_id": source["sequence_id"],
                    "revision": source["revision"],
                    "item_id": source["item_id"],
                },
            }

        scope = _scope()
        store = InMemoryCanvasStore(storyboard_source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Storyboard conversion")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        result = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "storyboard-source-001",
                "payload": {
                    "kind": "text",
                    "title": "Forged browser title",
                    "instruction": "Forged browser prompt",
                    "storyboard_source": {
                        "sequence_id": "seq_aaaaaaaaaaaa",
                        "item_id": "sqi_aaaaaaaaaaaa",
                        "revision": 7,
                    },
                },
            },
        )
        node = result.revision.graph.nodes[0]
        assert calls == [{"sequence_id": "seq_aaaaaaaaaaaa", "item_id": "sqi_aaaaaaaaaaaa", "revision": 7}]
        assert node.kind == "image"
        assert node.title == "Canonical scene title"
        assert node.instruction == "Canonical scene prompt"
        assert node.payload == {
            "contract": "storyboard-scene.v1",
            "sequence_id": "seq_aaaaaaaaaaaa",
            "revision": 7,
            "item_id": "sqi_aaaaaaaaaaaa",
        }

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "payload",
    (
        {
            "storyboard_source": {
                "sequence_id": "seq_aaaaaaaaaaaa",
                "item_id": "sqi_aaaaaaaaaaaa",
                "revision": 1,
                "asset_id": "ast_forged_0001",
            }
        },
        {
            "storyboard_source": {
                "sequence_id": "seq_aaaaaaaaaaaa",
                "item_id": "sqi_aaaaaaaaaaaa",
                "revision": 1,
            },
            "payload": {"asset_id": "ast_forged_0001"},
        },
    ),
)
def test_storyboard_source_rejects_forged_lineage_or_generic_payload(payload: dict) -> None:
    async def scenario() -> None:
        async def resolve(_scope, _source):
            return {"kind": "image", "title": "Canonical", "instruction": "Prompt"}

        scope = _scope()
        store = InMemoryCanvasStore(storyboard_source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Storyboard authority")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        with pytest.raises(ValueError):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": current.checksum,
                    "idempotency_key": "storyboard-source-reject",
                    "payload": payload,
                },
            )
        latest = await store.get_current_revision(scope, canvas.canvas_id)
        assert latest.revision_id == current.revision_id
        assert latest.graph.nodes == ()

    asyncio.run(scenario())


def test_non_image_generation_preserves_existing_semantic_dispatch_payload() -> None:
    """Image-only 3E filtering must not narrow existing video adapters."""

    async def scenario() -> None:
        calls: list[dict] = []

        class ExistingVideo:
            async def generate_node(self, scope, **kwargs):
                assert scope.project_id == "prj_aaaaaaaaaaaa"
                calls.append(kwargs)
                return {"run_id": "run_video_aaaaaaaaaaaa"}

        scope = _scope()
        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(video_store=ExistingVideo())
        )
        canvas = await store.create_canvas(scope, title="Video dispatch compatibility")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "video-dispatch-add-001",
                "payload": {
                    "node": {
                        "node_id": "cvn_video_dispatch_001",
                        "kind": "video",
                        "title": "Video",
                        "execution": {"kind": "video"},
                    }
                },
            },
        )
        await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "video-dispatch-generate-001",
                "payload": {
                    "node_id": "cvn_video_dispatch_001",
                    "request": "scene",
                    "duration_seconds": 10.0,
                    "mode": "T2VA",
                    "workflow_controls": {"duration_seconds": 10.0},
                    # This is a non-image adapter's semantic extension and is
                    # not Canvas 3E lineage in this execution path.
                    "reference_assets": ["vendor-control"],
                    "idempotency_key": "caller-value-must-not-win",
                },
            },
        )

        assert len(calls) == 1
        assert calls[0]["request"] == "scene"
        assert calls[0]["duration_seconds"] == 10.0
        assert calls[0]["mode"] == "T2VA"
        assert calls[0]["workflow_controls"] == {"duration_seconds": 10.0}
        assert calls[0]["reference_assets"] == ["vendor-control"]
        assert calls[0]["idempotency_key"] == "video-dispatch-generate-001"

    asyncio.run(scenario())


def test_bind_enriches_an_omitted_checksum_from_the_scoped_resolver() -> None:
    async def scenario() -> None:
        checksum = "a" * 64

        async def resolve(scope, binding):
            assert scope.project_id == "prj_aaaaaaaaaaaa"
            assert binding.source_id == "ast_aaaaaaaaaaaa"
            return {"asset_id": binding.source_id, "checksum": checksum}

        scope = _scope()
        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Binding enrichment")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(scope, canvas.canvas_id, {
            "action_type": "add_node",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": "binding-add-001",
            "payload": {"node": {"node_id": "cvn_aaaaaaaaaaaa", "kind": "image", "title": "A"}},
        })
        bound = await store.execute_action(scope, canvas.canvas_id, {
            "action_type": "bind_existing_output",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": "binding-enrich-001",
            "payload": {"node_id": "cvn_aaaaaaaaaaaa", "binding": {"source_type": "asset", "source_id": "ast_aaaaaaaaaaaa"}},
        })
        assert bound.revision.graph.nodes[0].current_output is not None
        assert bound.revision.graph.nodes[0].current_output.source_checksum == checksum

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "forbidden",
    (
        {"payload": {"run_id": "run_foreign_0001"}},
        {"current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}},
        {"candidates": []},
        {"status": "accepted"},
        {"stale_inputs": []},
        {"group_id": "cvg_foreign_0001"},
        {"order_index": 2},
    ),
)
def test_add_node_rejects_server_owned_fields_without_durable_side_effect(forbidden: dict) -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Authority")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        counts = (len(await store.history(scope, canvas.canvas_id)), len(store.actions), sum(map(len, store.events_by_canvas.values())))
        with pytest.raises(ValueError):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": current.checksum,
                    "idempotency_key": "authority-add-reject",
                    "payload": {"node": {"node_id": "cvn_authority_node", "kind": "image", "title": "A", **forbidden}},
                },
            )
        assert (len(await store.history(scope, canvas.canvas_id)), len(store.actions), sum(map(len, store.events_by_canvas.values()))) == counts
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == current.revision_id

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "changes",
    (
        {"kind": "video"},
        {"payload": {"run_id": "run_foreign_0001"}},
        {"execution": {"kind": "image"}},
        {"current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}},
        {"candidates": []},
        {"status": "accepted"},
        {"stale_inputs": []},
        {"group_id": "cvg_foreign_0001"},
        {"order_index": 2},
    ),
)
def test_update_node_rejects_server_owned_fields_without_durable_side_effect(changes: dict) -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Authority")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "authority-update-add",
                "payload": {"node": {"node_id": "cvn_authority_node", "kind": "image", "title": "A", "instruction": "before"}},
            },
        )
        counts = (len(await store.history(scope, canvas.canvas_id)), len(store.actions), sum(map(len, store.events_by_canvas.values())))
        with pytest.raises(ValueError):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "update_node",
                    "expected_revision_checksum": added.revision.checksum,
                    "idempotency_key": "authority-update-reject",
                    "payload": {"node_id": "cvn_authority_node", "changes": changes},
                },
            )
        assert (len(await store.history(scope, canvas.canvas_id)), len(store.actions), sum(map(len, store.events_by_canvas.values()))) == counts
        latest = await store.get_current_revision(scope, canvas.canvas_id)
        assert latest.revision_id == added.revision.revision_id
        assert latest.graph.nodes[0].instruction == "before"

    asyncio.run(scenario())


def test_edge_provenance_and_dispatch_lineage_are_server_owned() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": "run_server_0001"}

        store = InMemoryCanvasStore(dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch))
        canvas = await store.create_canvas(scope, title="Authority")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload},
                )
            ).revision

        await act("add_node", {"node": {"node_id": "cvn_authority_source", "kind": "asset", "title": "Source"}}, "authority-edge-add1")
        await act("add_node", {"node": {"node_id": "cvn_authority_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}}}, "authority-edge-add2")
        before = revision.revision_id
        with pytest.raises(ValueError):
            await act(
                "connect_nodes",
                {"edge": {"edge_id": "cve2_authority_edge", "source_node_id": "cvn_authority_source", "target_node_id": "cvn_authority_target", "relation": "reference", "bound_source_id": "ast_foreign_0001"}},
                "authority-edge-forged",
            )
        with pytest.raises(ValueError):
            await act("generate_node", {"node_id": "cvn_authority_target", "run_id": "run_foreign_0001"}, "authority-run-forged")
        assert revision.revision_id == before
        await act(
            "connect_nodes",
            {"edge": {"edge_id": "cve2_authority_edge", "source_node_id": "cvn_authority_source", "target_node_id": "cvn_authority_target", "relation": "reference"}},
            "authority-edge-valid",
        )
        await act("generate_node", {"node_id": "cvn_authority_target"}, "authority-run-valid")
        assert revision.graph.nodes[1].payload["run_id"] == "run_server_0001"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "graph",
    (
        {"nodes": [{"node_id": "cvn_initial_node_0001", "kind": "image", "title": "A", "payload": {"run_id": "run_foreign_0001"}}]},
        {"nodes": [{"node_id": "cvn_initial_node_0001", "kind": "image", "title": "A", "current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}}]},
        {"nodes": [{"node_id": "cvn_initial_node_0001", "kind": "image", "title": "A", "candidates": [{"source_type": "asset", "source_id": "ast_foreign_0001"}]}]},
        {"nodes": [{"node_id": "cvn_initial_node_0001", "kind": "image", "title": "A", "status": "accepted"}]},
        {"nodes": [{"node_id": "cvn_initial_node_0001", "kind": "image", "title": "A", "group_id": "cvg_initial_group_0001"}], "groups": [{"group_id": "cvg_initial_group_0001", "title": "G", "node_ids": ["cvn_initial_node_0001"]}]},
        {"nodes": [{"node_id": "cvn_initial_node_0001", "kind": "image", "title": "A"}, {"node_id": "cvn_initial_node_0002", "kind": "image", "title": "B"}], "edges": [{"edge_id": "cve2_initial_edge_0001", "source_node_id": "cvn_initial_node_0001", "target_node_id": "cvn_initial_node_0002", "relation": "reference", "bound_source_id": "ast_foreign_0001"}]},
    ),
)
def test_initial_canvas_graph_rejects_server_owned_state(graph: dict) -> None:
    async def scenario() -> None:
        store = InMemoryCanvasStore()
        with pytest.raises(ValueError):
            await store.create_canvas(_scope(), title="Unsafe initial graph", graph=graph)
        assert store.canvases == {}
        assert store.actions == {}

    asyncio.run(scenario())


def test_initial_canvas_graph_allows_unbound_topology_and_execution_selection() -> None:
    async def scenario() -> None:
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(
            _scope(),
            title="Safe initial graph",
            graph={
                "nodes": [
                    {"node_id": "cvn_initial_node_0001", "kind": "asset", "title": "A"},
                    {"node_id": "cvn_initial_node_0002", "kind": "image", "title": "B", "instruction": "Create", "execution": {"kind": "image"}},
                ],
                "edges": [
                    {"edge_id": "cve2_initial_edge_0001", "source_node_id": "cvn_initial_node_0001", "target_node_id": "cvn_initial_node_0002", "relation": "reference"}
                ],
            },
        )
        revision = await store.get_current_revision(_scope(), canvas.canvas_id)
        assert revision.graph.nodes[1].execution is not None
        assert revision.graph.edges[0].bound_source_id is None

    asyncio.run(scenario())
