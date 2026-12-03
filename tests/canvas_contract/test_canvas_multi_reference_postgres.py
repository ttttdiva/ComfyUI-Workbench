"""Dedicated PostgreSQL contract gate for Canvas Slice 3E references.

The ordinary Canvas contract tests intentionally use the deterministic
in-memory adapter.  This module is the separate PostgreSQL gate: it only runs
when ``GENERATION_STUDIO_TEST_DATABASE_URL`` points at a migrated dedicated
database and never substitutes SQLite or the in-memory store.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from generation_studio import models
from generation_studio.canvas import (
    CanvasExecutionDispatcher,
    CanvasRevisionConflict,
    PostgresCanvasStore,
    _reference_set_checksum,
)
from generation_studio.domain import (
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    opaque_id,
)


async def _writable_scope(factory: async_sessionmaker[Any]) -> ScopeContext | None:
    """Resolve one existing writable bootstrap membership without logging IDs."""

    async with factory() as session:
        row = await session.scalar(
            select(models.ProjectMembership)
            .join(
                models.Project,
                (models.Project.workspace_id == models.ProjectMembership.workspace_id)
                & (models.Project.id == models.ProjectMembership.project_id),
            )
            .where(
                models.Project.archived.is_(False),
                models.ProjectMembership.role.in_(("owner", "admin", "editor")),
            )
            .order_by(models.ProjectMembership.created_at)
        )
    if row is None:
        return None
    role = MembershipRole(str(row.role))
    return ScopeContext(
        principal_id=str(row.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(row.workspace_id),
        project_id=str(row.project_id),
        role=role,
    )


async def _layout_row_snapshot(
    factory: async_sessionmaker[Any], scope: ScopeContext, canvas_id: str
) -> tuple[Any, ...] | None:
    async with factory() as session:
        row = await session.scalar(
            select(models.CanvasLayout).where(
                models.CanvasLayout.canvas_id == canvas_id,
                models.CanvasLayout.workspace_id == scope.workspace_id,
                models.CanvasLayout.project_id == scope.project_id,
            )
        )
    if row is None:
        return None
    return row.layout_revision, copy.deepcopy(dict(row.layout_json)), row.updated_at


async def _canvas_row_counts(
    factory: async_sessionmaker[Any], scope: ScopeContext, canvas_id: str
) -> tuple[int, int, int]:
    counts: list[int] = []
    async with factory() as session:
        for model in (models.CanvasRevision, models.CanvasAction, models.CanvasEvent):
            count = await session.scalar(
                select(func.count())
                .select_from(model)
                .where(
                    model.canvas_id == canvas_id,
                    model.workspace_id == scope.workspace_id,
                    model.project_id == scope.project_id,
                )
            )
            counts.append(int(count or 0))
    return tuple(counts)  # type: ignore[return-value]


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_real_postgres_multi_reference_lineage_cas_restart_and_stale() -> None:
    """Exercise the complete 3E semantic gate against migrated PostgreSQL.

    The source resolver below reads the authoritative ``assets`` rows from
    the same database.  The test creates only disposable ready image assets
    and Canvas rows in the selected bootstrap project; every row is removed
    in ``finally``.  No provider is faked: the dispatcher is only a capture
    seam proving that Canvas derives the exact server-owned asset set before
    dispatch.
    """

    url = os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"]
    engine = create_async_engine(url)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    canvas_ids: list[str] = []
    asset_ids: list[str] = []
    scope: ScopeContext | None = None
    try:
        scope = await _writable_scope(factory)
        if scope is None:
            pytest.skip("dedicated PostgreSQL database has no writable project membership")

        source_a = opaque_id("ast")
        source_b = opaque_id("ast")
        source_c = opaque_id("ast")
        source_a_new = opaque_id("ast")
        source_b_new = opaque_id("ast")
        target_output = opaque_id("ast")
        checksums = {
            source_a: "a" * 64,
            source_b: "b" * 64,
            source_c: "c" * 64,
            source_a_new: "d" * 64,
            source_b_new: "e" * 64,
            target_output: "f" * 64,
        }
        asset_ids.extend(checksums)
        async with factory() as session:
            for asset_id, checksum in checksums.items():
                session.add(
                    models.Asset(
                        id=asset_id,
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id,
                        checksum=checksum,
                        mime_type="image/png",
                        byte_size=1,
                        width=1,
                        height=1,
                        storage_key=asset_id,
                        state="ready",
                        source="upload",
                        metadata_json={},
                        provenance_json={},
                    )
                )
            await session.commit()

        async def resolve(current_scope: ScopeContext, binding: Any) -> dict[str, Any]:
            """Read and prove one scoped, ready image asset from PostgreSQL."""

            async with factory() as session:
                row = await session.scalar(
                    select(models.Asset).where(
                        models.Asset.id == binding.source_id,
                        models.Asset.workspace_id == current_scope.workspace_id,
                        models.Asset.project_id == current_scope.project_id,
                    )
                )
            if row is None:
                raise KeyError(binding.source_id)
            return {
                "asset_id": row.id,
                "checksum": row.checksum,
                "mime_type": row.mime_type,
                "media": "image" if str(row.mime_type).startswith("image/") else "unknown",
                "state": row.state,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
            }

        dispatches: list[dict[str, Any]] = []

        async def dispatch(
            current_scope: ScopeContext, node: Any, *, regenerate: bool, payload: dict[str, Any]
        ) -> dict[str, str]:
            assert current_scope.workspace_id == scope.workspace_id
            assert current_scope.project_id == scope.project_id
            dispatches.append(
                {
                    "node_id": node.node_id,
                    "regenerate": regenerate,
                    "payload": copy.deepcopy(payload),
                }
            )
            return {"run_id": opaque_id("run")}

        dispatcher = CanvasExecutionDispatcher(image_dispatcher=dispatch)
        store = PostgresCanvasStore(factory, dispatcher=dispatcher, source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="3E PostgreSQL references")
        conflict_canvas = await store.create_canvas(scope, title="3E PostgreSQL key conflict")
        canvas_ids.extend((canvas.canvas_id, conflict_canvas.canvas_id))

        target_node = opaque_id("cvn")
        unrelated_target_node = opaque_id("cvn")
        source_a_node = opaque_id("cvn")
        source_b_node = opaque_id("cvn")
        source_c_node = opaque_id("cvn")
        edge_a = opaque_id("cve2")
        edge_b = opaque_id("cve2")
        edge_c = opaque_id("cve2")
        key_prefix = f"mrpg-{opaque_id('tst')}"

        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict[str, Any], key: str) -> Any:
            nonlocal revision
            result = await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": action_type,
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": key,
                    "payload": payload,
                },
            )
            revision = result.revision
            return result

        add_source_a_request = {
            "action_type": "add_node",
            "expected_revision_checksum": revision.checksum,
            "idempotency_key": f"{key_prefix}-add-source-a",
            "payload": {"node": {"node_id": source_a_node, "kind": "asset", "title": "Source A"}},
        }
        source_a_added = await store.execute_action(scope, canvas.canvas_id, add_source_a_request)
        revision = source_a_added.revision
        await apply(
            "add_node",
            {"node": {"node_id": source_b_node, "kind": "asset", "title": "Source B"}},
            f"{key_prefix}-add-source-b",
        )
        await apply(
            "add_node",
            {"node": {"node_id": source_c_node, "kind": "asset", "title": "Source C"}},
            f"{key_prefix}-add-source-c",
        )
        for node_id, title, key in (
            (target_node, "Target", "add-target"),
            (unrelated_target_node, "Unrelated target", "add-unrelated"),
        ):
            await apply(
                "add_node",
                {
                    "node": {
                        "node_id": node_id,
                        "kind": "image",
                        "title": title,
                        "execution": {"kind": "image"},
                    }
                },
                f"{key_prefix}-{key}",
            )

        for node_id, asset_id, key in (
            (source_a_node, source_a, "bind-source-a"),
            (source_b_node, source_b, "bind-source-b"),
            (source_c_node, source_c, "bind-source-c"),
        ):
            await apply(
                "bind_existing_output",
                {
                    "node_id": node_id,
                    "binding": {
                        "source_type": "asset",
                        "source_id": asset_id,
                        "source_checksum": checksums[asset_id],
                    },
                },
                f"{key_prefix}-{key}",
            )

        initial_layout = await store.get_layout(scope, canvas.canvas_id)
        await store.save_layout(
            scope,
            canvas.canvas_id,
            {
                "revision": initial_layout.revision,
                "nodes": {
                    node_id: {
                        "x": float(index * 120),
                        "y": float(index * 40),
                        "width": 100.0,
                        "height": 80.0,
                    }
                    for index, node_id in enumerate(
                        (
                            source_a_node,
                            source_b_node,
                            source_c_node,
                            target_node,
                            unrelated_target_node,
                        )
                    )
                },
                "viewport": {"x": 0.0, "y": 0.0, "zoom": 1.0},
            },
            expected_revision=initial_layout.revision,
        )
        layout_before = await _layout_row_snapshot(factory, scope, canvas.canvas_id)
        assert layout_before is not None

        for edge_id, source_node_id, key in (
            (edge_a, source_a_node, "connect-a"),
            (edge_b, source_b_node, "connect-b"),
        ):
            await apply(
                "connect_nodes",
                {
                    "edge": {
                        "edge_id": edge_id,
                        "source_node_id": source_node_id,
                        "target_node_id": target_node,
                        "source_slot": "output",
                        "target_slot": "reference",
                        "relation": "reference",
                    }
                },
                f"{key_prefix}-{key}",
            )

        refs = [
            edge
            for edge in revision.graph.edges
            if edge.target_node_id == target_node and edge.target_slot == "reference"
        ]
        assert {edge.bound_asset_id for edge in refs} == {source_a, source_b}
        assert all(
            edge.bound_source_type == "asset"
            and edge.bound_source_checksum == checksums[edge.bound_asset_id]
            and edge.bound_source_id == edge.bound_asset_id
            and edge.bound_run_id is None
            and edge.bound_output_version_id is None
            for edge in refs
        )
        assert await _layout_row_snapshot(factory, scope, canvas.canvas_id) == layout_before

        restarted = PostgresCanvasStore(factory, source_resolver=resolve)
        hydrated = await restarted.get_current_revision(scope, canvas.canvas_id)
        hydrated_refs = [
            edge
            for edge in hydrated.graph.edges
            if edge.target_node_id == target_node and edge.target_slot == "reference"
        ]
        assert {edge.bound_asset_id for edge in hydrated_refs} == {source_a, source_b}

        generated = await apply(
            "generate_node", {"node_id": target_node}, f"{key_prefix}-generate-ab"
        )
        target_after_generate = next(
            node for node in generated.revision.graph.nodes if node.node_id == target_node
        )
        expected_checksum = _reference_set_checksum(generated.revision.graph.edges, target_node)
        assert target_after_generate.payload.get("reference_set_checksum") == expected_checksum
        assert len(dispatches) == 1
        assert set(dispatches[0]["payload"]["input_asset_ids"]) == {source_a, source_b}
        assert dispatches[0]["payload"]["attachment_roles"] == {
            source_a: "reference",
            source_b: "reference",
        }
        assert await _layout_row_snapshot(factory, scope, canvas.canvas_id) == layout_before

        # The active target owns an immutable reference set while queued.
        with pytest.raises(CanvasRevisionConflict, match="target is active"):
            await apply(
                "connect_nodes",
                {
                    "edge": {
                        "edge_id": edge_c,
                        "source_node_id": source_c_node,
                        "target_node_id": target_node,
                        "source_slot": "output",
                        "target_slot": "reference",
                        "relation": "reference",
                    }
                },
                f"{key_prefix}-connect-c-while-active",
            )
        with pytest.raises(CanvasRevisionConflict, match="target is active"):
            await apply(
                "disconnect_nodes", {"edge_id": edge_a}, f"{key_prefix}-disconnect-a-while-active"
            )

        await apply(
            "adopt_output",
            {
                "node_id": target_node,
                "binding": {
                    "source_type": "asset",
                    "source_id": target_output,
                    "source_checksum": checksums[target_output],
                },
            },
            f"{key_prefix}-adopt-target-1",
        )
        target_accepted = next(node for node in revision.graph.nodes if node.node_id == target_node)
        assert target_accepted.status == "accepted"
        assert target_accepted.payload.get("reference_set_checksum") == expected_checksum

        # Durable replay wins before the current CAS check, even after later
        # semantic revisions have advanced the Canvas.
        replay = await restarted.execute_action(scope, canvas.canvas_id, add_source_a_request)
        assert replay.revision.revision_id == source_a_added.revision.revision_id
        changed_body = copy.deepcopy(add_source_a_request)
        changed_body["payload"]["node"]["title"] = "Changed body"
        with pytest.raises(IdempotencyConflict):
            await restarted.execute_action(scope, canvas.canvas_id, changed_body)
        conflict_revision = await store.get_current_revision(scope, conflict_canvas.canvas_id)
        with pytest.raises(IdempotencyConflict):
            await store.execute_action(
                scope,
                conflict_canvas.canvas_id,
                {
                    **add_source_a_request,
                    "expected_revision_checksum": conflict_revision.checksum,
                    "payload": {
                        "node": {
                            "node_id": opaque_id("cvn"),
                            "kind": "asset",
                            "title": "Cross canvas",
                        }
                    },
                },
            )

        await apply("disconnect_nodes", {"edge_id": edge_a}, f"{key_prefix}-disconnect-a")
        target_stale_after_remove = next(
            node for node in revision.graph.nodes if node.node_id == target_node
        )
        assert target_stale_after_remove.status == "stale"
        assert target_stale_after_remove.stale_inputs
        assert target_stale_after_remove.current_output is not None
        assert target_stale_after_remove.payload.get("reference_set_checksum") == expected_checksum
        assert await _layout_row_snapshot(factory, scope, canvas.canvas_id) == layout_before

        await apply(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": edge_c,
                    "source_node_id": source_c_node,
                    "target_node_id": target_node,
                    "source_slot": "output",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            f"{key_prefix}-connect-c",
        )
        refs_after_add = [
            edge
            for edge in revision.graph.edges
            if edge.target_node_id == target_node and edge.target_slot == "reference"
        ]
        assert {edge.bound_asset_id for edge in refs_after_add} == {source_b, source_c}
        assert (
            next(node for node in revision.graph.nodes if node.node_id == target_node).status
            == "stale"
        )

        regenerated = await apply(
            "regenerate_node", {"node_id": target_node}, f"{key_prefix}-regenerate-bc"
        )
        target_after_regenerate = next(
            node for node in regenerated.revision.graph.nodes if node.node_id == target_node
        )
        regenerated_checksum = _reference_set_checksum(
            regenerated.revision.graph.edges, target_node
        )
        assert regenerated_checksum != expected_checksum
        assert target_after_regenerate.payload.get("reference_set_checksum") == regenerated_checksum
        assert len(dispatches) == 2
        assert dispatches[1]["regenerate"] is True
        assert set(dispatches[1]["payload"]["input_asset_ids"]) == {source_b, source_c}

        await apply(
            "adopt_output",
            {
                "node_id": target_node,
                "binding": {
                    "source_type": "asset",
                    "source_id": target_output,
                    "source_checksum": checksums[target_output],
                },
            },
            f"{key_prefix}-adopt-target-2",
        )
        revision_before_upstream = revision
        await apply(
            "adopt_output",
            {
                "node_id": source_b_node,
                "binding": {
                    "source_type": "asset",
                    "source_id": source_b_new,
                    "source_checksum": checksums[source_b_new],
                },
            },
            f"{key_prefix}-adopt-source-b-new",
        )
        target_after_upstream = next(
            node for node in revision.graph.nodes if node.node_id == target_node
        )
        unrelated_after_upstream = next(
            node for node in revision.graph.nodes if node.node_id == unrelated_target_node
        )
        assert target_after_upstream.status == "stale"
        assert target_after_upstream.stale_inputs
        assert unrelated_after_upstream.status != "stale"

        counts_before_stale_cas = await _canvas_row_counts(factory, scope, canvas.canvas_id)
        with pytest.raises(CanvasRevisionConflict):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "update_node",
                    "expected_revision_checksum": revision_before_upstream.checksum,
                    "idempotency_key": f"{key_prefix}-stale-cas",
                    "payload": {"node_id": target_node, "changes": {"title": "Stale CAS"}},
                },
            )
        assert await _canvas_row_counts(factory, scope, canvas.canvas_id) == counts_before_stale_cas

        final_restarted = PostgresCanvasStore(factory, source_resolver=resolve)
        final_revision = await final_restarted.get_current_revision(scope, canvas.canvas_id)
        final_target = next(
            node for node in final_revision.graph.nodes if node.node_id == target_node
        )
        assert final_target.status == "stale"
        assert final_target.payload.get("reference_set_checksum") == regenerated_checksum
        assert await _layout_row_snapshot(factory, scope, canvas.canvas_id) == layout_before
    finally:
        if scope is not None:
            async with factory() as session:
                if canvas_ids:
                    await session.execute(
                        delete(models.Canvas).where(
                            models.Canvas.id.in_(canvas_ids),
                            models.Canvas.workspace_id == scope.workspace_id,
                            models.Canvas.project_id == scope.project_id,
                        )
                    )
                if asset_ids:
                    await session.execute(
                        delete(models.Asset).where(
                            models.Asset.id.in_(asset_ids),
                            models.Asset.workspace_id == scope.workspace_id,
                            models.Asset.project_id == scope.project_id,
                        )
                    )
                await session.commit()
        await engine.dispose()
