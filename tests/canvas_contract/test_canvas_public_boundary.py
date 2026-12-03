from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.canvas import (
    CanvasError,
    CanvasGraph,
    CanvasNode,
    CanvasNotFound,
    CanvasRevision,
    InMemoryCanvasStore,
    canonical_canvas_checksum,
)
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    MembershipRole,
    OutputVersion,
    ScopeContext,
    opaque_id,
)
from generation_studio.queue import InMemoryRunQueue


def _scope(*, project_id: str | None = None) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_canvas_public_boundary",
        session_id=opaque_id("ses"),
        workspace_id="wsp_canvas_public_boundary",
        project_id=project_id or "prj_canvas_public_boundary",
        role=MembershipRole.OWNER,
    )


def _internalize(store: InMemoryCanvasStore, scope: ScopeContext, canvas_id: str, marker: str) -> CanvasRevision:
    key = store._resolve_key(scope, canvas_id)
    current = store.revisions[key][-1]
    graph = CanvasGraph(
        nodes=(
            CanvasNode(
                kind="storyboard",
                title="Server aggregate",
                payload={marker: {"id": "seq_internal_boundary"}},
            ),
        )
    )
    revision = CanvasRevision(
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        revision=current.revision + 1,
        parent_revision_id=current.revision_id,
        graph=graph,
        checksum=canonical_canvas_checksum(canvas_id, current.revision_id, graph),
        created_by="system",
    )
    store.revisions[key].append(revision)
    store.canvases[key] = store.canvases[key].model_copy(
        update={
            "current_revision_id": revision.revision_id,
            "current_revision_checksum": revision.checksum,
            "updated_at": revision.created_at,
        }
    )
    return revision


def test_internal_aggregate_canvas_is_hidden_and_immutable_via_public_store() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        public = await store.create_canvas(scope, title="Public")
        internal = await store.create_canvas(scope, title="Internal envelope")
        revision = _internalize(store, scope, internal.canvas_id, "generation_sequence")

        assert [item.canvas_id for item in await store.list_canvases(scope)] == [public.canvas_id]
        guarded_calls = (
            store.get_canvas(scope, internal.canvas_id),
            store.update_canvas(scope, internal.canvas_id, {"title": "leak"}),
            store.get_revision(scope, internal.canvas_id, revision.revision_id),
            store.history(scope, internal.canvas_id),
            store.get_layout(scope, internal.canvas_id),
            store.save_layout(scope, internal.canvas_id, {"nodes": {}, "viewport": {"x": 0, "y": 0, "zoom": 1}}),
            store.execute_action(
                scope,
                internal.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "internal-action-reject",
                    "payload": {"kind": "text", "title": "No"},
                },
            ),
            store.get_action(scope, internal.canvas_id, opaque_id("cva")),
            store.events(scope, internal.canvas_id),
            store.recompute_stale(scope, internal.canvas_id),
            store.duplicate_canvas(
                scope,
                internal.canvas_id,
                expected_revision_id=revision.revision_id,
                expected_revision_checksum=revision.checksum,
                expected_layout_revision=1,
                title="Must remain hidden",
                idempotency_key="internal-duplicate-reject",
            ),
        )
        for call in guarded_calls:
            with pytest.raises(CanvasNotFound):
                await call

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "marker",
    ("generation_sequence", "generation_sequence_template", "generation_scenario", "generation_situation"),
)
def test_reserved_internal_markers_cannot_be_created_through_canvas_store(marker: str) -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        graph = CanvasGraph(nodes=(CanvasNode(kind="storyboard", title="Reserved", payload={marker: {"id": "internal"}}),))
        with pytest.raises(CanvasError, match="reserved internal"):
            await store.create_canvas(scope, title="Reserved", graph=graph)

        canvas = await store.create_canvas(scope, title="Public")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        with pytest.raises(ValueError, match="server-owned or unknown fields"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": current.checksum,
                    "idempotency_key": f"reserved-{marker}",
                    "payload": {"kind": "storyboard", "title": "Reserved", "payload": {marker: {"id": "internal"}}},
                },
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision == 1

    asyncio.run(scenario())


def test_create_app_canvas_resolver_rejects_cross_project_asset_and_output_bindings() -> None:
    scope = _scope()
    foreign_scope = _scope(project_id="prj_canvas_foreign_boundary")
    queue = InMemoryRunQueue()
    checksum = "a" * 64
    foreign_asset_id = opaque_id("ast")
    foreign_output_version_id = opaque_id("outv")
    queue._assets[(foreign_scope.workspace_id, foreign_scope.project_id or "", checksum)] = AssetMetadata(
        asset_id=foreign_asset_id,
        workspace_id=foreign_scope.workspace_id,
        project_id=foreign_scope.project_id or "",
        checksum=checksum,
        mime_type="image/png",
        byte_size=1,
        storage_key="sha256/aa/foreign",
        state=AssetState.READY,
        source="test",
    )
    queue._output_versions[foreign_output_version_id] = OutputVersion(
        output_version_id=foreign_output_version_id,
        output_id=opaque_id("out"),
        workspace_id=foreign_scope.workspace_id,
        project_id=foreign_scope.project_id or "",
        asset_id=foreign_asset_id,
        run_id=opaque_id("run"),
        manifest_id=opaque_id("man"),
        version=1,
        checksum=checksum,
    )
    app = create_app(scope=scope, queue=queue)
    # The public Asset resolver is Core-owned rather than Queue-owned.  Seed a
    # foreign row to prove that its direct lookup also hides cross-project IDs.
    app.state.studio.core_store._assets[foreign_asset_id] = {
        "asset_id": foreign_asset_id,
        "workspace_id": foreign_scope.workspace_id,
        "project_id": foreign_scope.project_id,
        "checksum": checksum,
        "mime_type": "image/png",
        "state": "ready",
    }

    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Scoped bindings"})
        assert created.status_code == 201
        canvas_id = created.json()["canvas_id"]
        revision_id = created.json()["current_revision_id"]
        added = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": revision_id,
                "expected_revision_checksum": created.json()["current_revision_checksum"],
                "idempotency_key": "scoped-binding-node",
                "payload": {"node": {"node_id": "cvn_scoped_binding_node", "kind": "image", "title": "Image"}},
            },
        )
        assert added.status_code == 201
        checksum_after_add = added.json()["revision"]["checksum"]

        for index, binding in enumerate(
            (
                {"source_type": "asset", "source_id": foreign_asset_id},
                {"source_type": "output_version", "source_id": foreign_output_version_id},
            )
        ):
            response = client.post(
                f"/api/v1/canvases/{canvas_id}/actions",
                json={
                    "action_type": "bind_existing_output",
                    "expected_revision_id": added.json()["revision"]["revision_id"],
                    "expected_revision_checksum": checksum_after_add,
                    "idempotency_key": f"cross-scope-bind-{index}",
                    "payload": {"node_id": "cvn_scoped_binding_node", "binding": binding},
                },
            )
            assert response.status_code == 404
            assert response.json()["error"]["code"] == "not_found"


def test_create_app_canvas_resolver_fails_closed_for_scoped_domain_sources() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(scope=scope, queue=queue)

    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Fail closed sources"})
        assert created.status_code == 201
        canvas_id = created.json()["canvas_id"]
        revision_id = created.json()["current_revision_id"]
        added = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": revision_id,
                "expected_revision_checksum": created.json()["current_revision_checksum"],
                "idempotency_key": "fail-closed-source-node",
                "payload": {"node": {"node_id": "cvn_fail_closed_sources", "kind": "image", "title": "Image"}},
            },
        )
        assert added.status_code == 201
        current_checksum = added.json()["revision"]["checksum"]

        unsupported_sources = (
            ("run", "run_canvas_scope_missing"),
            ("prompt_revision", "prv_canvas_scope_missing"),
            ("h3_revision", "h3r_canvas_scope_missing"),
            ("h3_application", "h3a_canvas_scope_missing"),
            ("video_application", "vapp_canvas_scope_missing"),
            ("pipeline_run", "prun_canvas_scope_missing"),
        )
        for index, (source_type, source_id) in enumerate(unsupported_sources):
            response = client.post(
                f"/api/v1/canvases/{canvas_id}/actions",
                json={
                    "action_type": "bind_existing_output",
                    "expected_revision_id": added.json()["revision"]["revision_id"],
                    "expected_revision_checksum": current_checksum,
                    "idempotency_key": f"fail-closed-source-{index}",
                    "payload": {
                        "node_id": "cvn_fail_closed_sources",
                        "binding": {"source_type": source_type, "source_id": source_id, "source_checksum": "c" * 64},
                    },
                },
            )
            assert response.status_code == 404
            assert response.json()["error"]["code"] == "not_found"

        hydrated = client.get(f"/api/v1/canvases/{canvas_id}")
        assert hydrated.status_code == 200
        assert hydrated.json()["revision"]["checksum"] == current_checksum
        assert hydrated.json()["revision"]["revision"] == 2


def test_create_app_canvas_resolver_preserves_valid_scoped_asset_and_output_bindings() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    checksum = "b" * 64
    asset_id = opaque_id("ast")
    output_version_id = opaque_id("outv")
    queue._assets[(scope.workspace_id, scope.project_id or "", checksum)] = AssetMetadata(
        asset_id=asset_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        checksum=checksum,
        mime_type="image/png",
        byte_size=1,
        storage_key="sha256/bb/scoped",
        state=AssetState.READY,
        source="test",
    )
    queue._output_versions[output_version_id] = OutputVersion(
        output_version_id=output_version_id,
        output_id=opaque_id("out"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        asset_id=asset_id,
        run_id=opaque_id("run"),
        manifest_id=opaque_id("man"),
        version=1,
        checksum=checksum,
    )
    app = create_app(scope=scope, queue=queue)
    app.state.studio.core_store._assets[asset_id] = {
        "asset_id": asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": checksum,
        "mime_type": "image/png",
        "state": "ready",
    }

    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Valid scoped sources"})
        assert created.status_code == 201
        canvas_id = created.json()["canvas_id"]
        revision_id = created.json()["current_revision_id"]
        added = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": revision_id,
                "expected_revision_checksum": created.json()["current_revision_checksum"],
                "idempotency_key": "valid-scoped-source-node",
                "payload": {"node": {"node_id": "cvn_valid_scoped_sources", "kind": "image", "title": "Image"}},
            },
        )
        assert added.status_code == 201
        asset_bound = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "bind_existing_output",
                "expected_revision_id": added.json()["revision"]["revision_id"],
                "expected_revision_checksum": added.json()["revision"]["checksum"],
                "idempotency_key": "valid-scoped-asset-binding",
                "payload": {
                    "node_id": "cvn_valid_scoped_sources",
                    "binding": {"source_type": "asset", "source_id": asset_id, "source_checksum": checksum},
                },
            },
        )
        assert asset_bound.status_code == 201
        output_bound = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "bind_existing_output",
                "expected_revision_id": asset_bound.json()["revision"]["revision_id"],
                "expected_revision_checksum": asset_bound.json()["revision"]["checksum"],
                "idempotency_key": "valid-scoped-output-binding",
                "payload": {
                    "node_id": "cvn_valid_scoped_sources",
                    "binding": {"source_type": "output_version", "source_id": output_version_id, "source_checksum": checksum},
                },
            },
        )
        assert output_bound.status_code == 201
        node = output_bound.json()["revision"]["graph"]["nodes"][0]
        assert node["current_output"]["source_id"] == output_version_id
        assert node["current_output"]["source_checksum"] == checksum


def test_canvas_create_sentinel_distinguishes_omitted_and_explicit_keys() -> None:
    """An omitted key is a fresh intent; an explicit sentinel is durable."""

    with TestClient(create_app(scope=_scope())) as client:
        omitted = {"title": "Same omitted title", "brief": "same brief"}
        first = client.post("/api/v1/canvases", json=omitted)
        second = client.post("/api/v1/canvases", json=omitted)
        assert first.status_code == 201
        assert second.status_code == 201
        assert first.json()["canvas_id"] != second.json()["canvas_id"]

        explicit = {**omitted, "title": "Explicit sentinel", "idempotency_key": "canvas-create"}
        winner = client.post("/api/v1/canvases", json=explicit)
        replay = client.post("/api/v1/canvases", json=explicit)
        assert winner.status_code == 201
        assert replay.status_code == 201
        assert replay.json()["canvas_id"] == winner.json()["canvas_id"]

        conflict = client.post(
            "/api/v1/canvases",
            json={**explicit, "title": "Different explicit content"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "idempotency_conflict"
