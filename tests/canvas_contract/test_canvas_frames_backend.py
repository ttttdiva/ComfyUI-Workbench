"""WS06 Frames/Groups semantic and layout contract tests."""

import asyncio

import pytest
from pydantic import ValidationError

from generation_studio.canvas import (
    CanvasActionRequest,
    CanvasGroup,
    CanvasGroupLayout,
    CanvasLayout,
    CanvasGraph,
    CanvasNode,
    CanvasRevision,
    CanvasRevisionConflict,
    InMemoryCanvasStore,
    PostgresCanvasStore,
    canonical_canvas_checksum,
)
from generation_studio.domain import MembershipRole, ScopeContext


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_frames_owner_01",
        session_id="ses_frames_owner_01",
        workspace_id="wsp_frames_owner_01",
        project_id="prj_frames_owner_01",
        role=MembershipRole.OWNER,
    )


async def _add_nodes(store: InMemoryCanvasStore, scope: ScopeContext, canvas_id: str, *node_ids: str):
    revision = await store.get_current_revision(scope, canvas_id)
    for node_id in node_ids:
        result = await store.execute_action(
            scope,
            canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": f"frames-add-{node_id[-8:]}",
                "payload": {"node": {"node_id": node_id, "kind": "image", "title": node_id}},
            },
        )
        revision = result.revision
    return revision


def test_frames_group_membership_rename_reorder_and_ungroup_prune_layout() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Frames")
        revision = await _add_nodes(
            store,
            scope,
            canvas.canvas_id,
            "cvn_frames_node_01",
            "cvn_frames_node_02",
            "cvn_frames_node_03",
        )

        grouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-group-create-01",
                "payload": {
                    "group": {
                        "group_id": "cvg_frames_group_01",
                        "title": "Frame",
                        "node_ids": ["cvn_frames_node_01", "cvn_frames_node_02"],
                        "order_index": 3,
                    }
                },
            },
        )
        revision = grouped.revision
        assert revision.graph.groups[0] == CanvasGroup(
            group_id="cvg_frames_group_01",
            title="Frame",
            node_ids=("cvn_frames_node_01", "cvn_frames_node_02"),
            order_index=3,
        )
        assert [(node.group_id, node.order_index) for node in revision.graph.nodes] == [
            ("cvg_frames_group_01", 0),
            ("cvg_frames_group_01", 1),
            (None, 0),
        ]

        initial_layout = await store.get_layout(scope, canvas.canvas_id)
        saved_layout = await store.save_layout(
            scope,
            canvas.canvas_id,
            {
                "revision": initial_layout.revision,
                "nodes": {},
                "groups": {"cvg_frames_group_01": {"x": 10, "y": 20, "width": 400, "height": 300}},
                "viewport": {"x": 0, "y": 0, "zoom": 1},
            },
            expected_revision=initial_layout.revision,
        )
        assert saved_layout.revision == initial_layout.revision + 1
        semantic_checksum_before_rename = revision.checksum

        renamed = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "reorder_group",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-group-rename-reorder-01",
                "payload": {
                    "id": "cvg_frames_group_01",
                    "title": "Renamed frame",
                    "node_ids": ["cvn_frames_node_02", "cvn_frames_node_03"],
                    "order_index": 4,
                },
            },
        )
        revision = renamed.revision
        assert revision.checksum != semantic_checksum_before_rename
        assert revision.graph.groups[0].title == "Renamed frame"
        assert revision.graph.groups[0].node_ids == ("cvn_frames_node_02", "cvn_frames_node_03")
        node_by_id = {node.node_id: node for node in revision.graph.nodes}
        assert (node_by_id["cvn_frames_node_01"].group_id, node_by_id["cvn_frames_node_01"].order_index) == (None, 0)
        assert (node_by_id["cvn_frames_node_02"].group_id, node_by_id["cvn_frames_node_02"].order_index) == (
            "cvg_frames_group_01",
            0,
        )
        assert (node_by_id["cvn_frames_node_03"].group_id, node_by_id["cvn_frames_node_03"].order_index) == (
            "cvg_frames_group_01",
            1,
        )
        # Semantic group mutations do not consume the independent layout CAS.
        assert (await store.get_layout(scope, canvas.canvas_id)).revision == saved_layout.revision

        ungrouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "ungroup_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-group-ungroup-01",
                "payload": {"group_id": "cvg_frames_group_01"},
            },
        )
        assert ungrouped.revision.graph.groups == ()
        assert all(node.group_id is None and node.order_index == 0 for node in ungrouped.revision.graph.nodes)
        assert (await store.get_layout(scope, canvas.canvas_id)).groups == {}
        assert (await store.get_layout(scope, canvas.canvas_id)).revision == saved_layout.revision

    asyncio.run(scenario())


def test_frames_group_validation_rejects_unknown_duplicate_and_existing_members() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Validation")
        revision = await _add_nodes(store, scope, canvas.canvas_id, "cvn_frames_validation_01", "cvn_frames_validation_02")

        def request(payload: dict, key: str) -> CanvasActionRequest:
            return CanvasActionRequest(
                action_type="group_nodes",
                expected_revision_checksum=revision.checksum,
                idempotency_key=key,
                payload=payload,
            )

        with pytest.raises(ValueError):
            request(
                {
                    "group": {
                        "title": "Frame",
                        "node_ids": ["cvn_frames_validation_01", "cvn_frames_validation_01"],
                    }
                },
                "frames-invalid-duplicate",
            )
        with pytest.raises(ValueError):
            request({"group": {"title": "Frame", "node_ids": []}}, "frames-invalid-empty")
        with pytest.raises(ValueError):
            request({"group": {"title": "Frame", "node_ids": ["cvn_frames_validation_01"], "unknown": 1}}, "frames-invalid-extra")
        with pytest.raises(ValueError):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "group_nodes",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "frames-invalid-unknown-node",
                    "payload": {"group": {"title": "Frame", "node_ids": ["cvn_missing_node_01"]}},
                },
            )

        grouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-validation-group-01",
                "payload": {"group": {"group_id": "cvg_frames_validation_01", "title": "Frame", "node_ids": ["cvn_frames_validation_01"]}},
            },
        )
        with pytest.raises(ValueError):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "group_nodes",
                    "expected_revision_checksum": grouped.revision.checksum,
                    "idempotency_key": "frames-validation-group-overlap",
                    "payload": {"group": {"title": "Second", "node_ids": ["cvn_frames_validation_01"]}},
                },
            )

        # A second group cannot claim a member through reorder_group either.
        second = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": grouped.revision.checksum,
                "idempotency_key": "frames-validation-group-02",
                "payload": {"group": {"group_id": "cvg_frames_validation_02", "title": "Other", "node_ids": ["cvn_frames_validation_02"]}},
            },
        )
        with pytest.raises(ValueError):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "reorder_group",
                    "expected_revision_checksum": second.revision.checksum,
                    "idempotency_key": "frames-validation-reorder-overlap",
                    "payload": {"group_id": "cvg_frames_validation_01", "node_ids": ["cvn_frames_validation_02"]},
                },
            )

        with pytest.raises(ValueError):
            CanvasActionRequest(
                action_type="ungroup_nodes",
                expected_revision_checksum=second.revision.checksum,
                idempotency_key="frames-invalid-ungroup-extra",
                payload={"group_id": "cvg_frames_validation_01", "extra": True},
            )

    asyncio.run(scenario())


def test_frames_layout_geometry_roundtrip_cas_and_integrity_bounds() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Layout")
        revision = await _add_nodes(store, scope, canvas.canvas_id, "cvn_frames_layout_01")
        grouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-layout-group-01",
                "payload": {"group": {"group_id": "cvg_frames_layout_01", "title": "Frame", "node_ids": ["cvn_frames_layout_01"]}},
            },
        )
        semantic_id = grouped.revision.revision_id
        semantic_checksum = grouped.revision.checksum
        layout = await store.get_layout(scope, canvas.canvas_id)
        saved = await store.save_layout(
            scope,
            canvas.canvas_id,
            {
                "revision": layout.revision,
                "nodes": {"cvn_frames_layout_01": {"x": 5, "y": 6}},
                "groups": {"cvg_frames_layout_01": {"x": 0, "y": 0, "width": 600, "height": 400}},
                "viewport": {"x": 0, "y": 0, "zoom": 1},
            },
            expected_revision=layout.revision,
        )
        assert saved.groups["cvg_frames_layout_01"].width == 600
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == semantic_id
        assert (await store.get_current_revision(scope, canvas.canvas_id)).checksum == semantic_checksum

        with pytest.raises(CanvasRevisionConflict):
            await store.save_layout(
                scope,
                canvas.canvas_id,
                {"revision": layout.revision, "nodes": {}, "groups": {}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
                expected_revision=layout.revision,
            )
        with pytest.raises(ValueError):
            await store.save_layout(
                scope,
                canvas.canvas_id,
                {"revision": saved.revision, "nodes": {}, "groups": {"cvg_missing_01": {"x": 0, "y": 0, "width": 1, "height": 1}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
                expected_revision=saved.revision,
            )
        with pytest.raises(ValidationError):
            CanvasGroupLayout(x=0, y=0, width=0, height=10)
        with pytest.raises(ValidationError):
            CanvasGroupLayout(x=float("nan"), y=0, width=10, height=10)
        with pytest.raises(ValidationError):
            CanvasGroupLayout(x=1_000_001, y=0, width=10, height=10)
        with pytest.raises(ValidationError):
            CanvasGroupLayout(x=0, y=0, width=100_001, height=10)
        with pytest.raises(ValidationError):
            CanvasLayout.model_validate(
                {
                    "canvas_id": canvas.canvas_id,
                    "revision": 1,
                    "nodes": {},
                    "groups": {"cvg_frames_layout_01": {"x": 0, "y": 0, "width": 10, "height": 10, "extra": 1}},
                    "viewport": {"x": 0, "y": 0, "zoom": 1},
                }
            )
        # A pre-Frames row remains readable and hydrates an empty group map.
        assert CanvasLayout.model_validate(
            {"canvas_id": canvas.canvas_id, "revision": 1, "nodes": {}, "viewport": {"x": 0, "y": 0, "zoom": 1}}
        ).groups == {}

    asyncio.run(scenario())


def test_frames_empty_group_is_rejected_by_the_canonical_contract() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        CanvasGroup(group_id="cvg_frames_empty_01", title="Empty", node_ids=())


def test_frames_duplicate_remaps_group_ids_and_geometry() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        source = await store.create_canvas(scope, title="Source")
        revision = await _add_nodes(store, scope, source.canvas_id, "cvn_frames_duplicate_01", "cvn_frames_duplicate_02")
        grouped = await store.execute_action(
            scope,
            source.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-duplicate-group-01",
                "payload": {"group": {"group_id": "cvg_frames_duplicate_01", "title": "Source frame", "node_ids": ["cvn_frames_duplicate_01", "cvn_frames_duplicate_02"]}},
            },
        )
        layout = await store.get_layout(scope, source.canvas_id)
        await store.save_layout(
            scope,
            source.canvas_id,
            {
                "revision": layout.revision,
                "nodes": {},
                "groups": {"cvg_frames_duplicate_01": {"x": 22, "y": 33, "width": 500, "height": 240}},
                "viewport": {"x": 0, "y": 0, "zoom": 1},
            },
            expected_revision=layout.revision,
        )
        duplicate = await store.duplicate_canvas(
            scope,
            source.canvas_id,
            expected_revision_id=grouped.revision.revision_id,
            expected_revision_checksum=grouped.revision.checksum,
            expected_layout_revision=2,
            title="Duplicate",
            idempotency_key="frames-duplicate-01",
        )
        duplicate_revision = await store.get_current_revision(scope, duplicate.canvas_id)
        duplicate_layout = await store.get_layout(scope, duplicate.canvas_id)
        assert len(duplicate_revision.graph.groups) == 1
        duplicate_group = duplicate_revision.graph.groups[0]
        assert duplicate_group.group_id != "cvg_frames_duplicate_01"
        assert set(duplicate_group.node_ids) == {node.node_id for node in duplicate_revision.graph.nodes}
        assert set(duplicate_layout.groups) == {duplicate_group.group_id}
        assert duplicate_layout.groups[duplicate_group.group_id] == CanvasGroupLayout(x=22, y=33, width=500, height=240)

    asyncio.run(scenario())


def test_frames_duplicate_drops_orphan_group_geometry() -> None:
    """Only canonical non-empty frames participate in duplication."""

    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        source = await store.create_canvas(scope, title="Legacy source")
        initial = await store.get_current_revision(scope, source.canvas_id)
        source_key = store._key(scope, source.canvas_id)

        live_group_id = "cvg_frames_duplicate_live_01"
        orphan_group_id = "cvg_frames_duplicate_orphan_01"
        node_a_id = "cvn_frames_duplicate_legacy_01"
        node_b_id = "cvn_frames_duplicate_legacy_02"
        legacy_graph = CanvasGraph(
            nodes=(
                CanvasNode(node_id=node_a_id, kind="image", title="A", group_id=live_group_id, order_index=0),
                CanvasNode(node_id=node_b_id, kind="image", title="B", group_id=live_group_id, order_index=1),
            ),
            groups=(CanvasGroup(group_id=live_group_id, title="Live frame", node_ids=(node_a_id, node_b_id)),),
        )
        legacy_revision = CanvasRevision(
            revision_id="cvr_frames_duplicate_legacy_01",
            canvas_id=source.canvas_id,
            principal_id=scope.principal_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            revision=2,
            parent_revision_id=initial.revision_id,
            graph=legacy_graph,
            checksum=canonical_canvas_checksum(source.canvas_id, initial.revision_id, legacy_graph),
            created_by="system",
        )
        store.revisions[source_key].append(legacy_revision)
        store.canvases[source_key] = source.model_copy(
            update={
                "current_revision_id": legacy_revision.revision_id,
                "current_revision_checksum": legacy_revision.checksum,
            }
        )
        store.layouts[source_key] = CanvasLayout(
            canvas_id=source.canvas_id,
            revision=2,
            groups={
                live_group_id: {"x": 20, "y": 30, "width": 400, "height": 300},
                # A stale layout entry is also not a semantic owner and must
                # be dropped while the duplicate is projected.
                orphan_group_id: {"x": 900, "y": 901, "width": 10, "height": 11},
            },
            viewport={"x": 4, "y": -2, "zoom": 1.25},
        )

        duplicate = await store.duplicate_canvas(
            scope,
            source.canvas_id,
            expected_revision_id=legacy_revision.revision_id,
            expected_revision_checksum=legacy_revision.checksum,
            expected_layout_revision=2,
            title="Legacy duplicate",
            idempotency_key="frames-duplicate-legacy-01",
        )
        duplicate_revision = await store.get_current_revision(scope, duplicate.canvas_id)
        duplicate_layout = await store.get_layout(scope, duplicate.canvas_id)

        assert len(duplicate_revision.graph.groups) == 1
        duplicate_group = duplicate_revision.graph.groups[0]
        assert duplicate_group.title == "Live frame"
        assert {node.group_id for node in duplicate_revision.graph.nodes} == {duplicate_group.group_id}
        assert set(duplicate_layout.groups) == {duplicate_group.group_id}
        assert duplicate_layout.groups[duplicate_group.group_id] == CanvasGroupLayout(
            x=20, y=30, width=400, height=300
        )

    asyncio.run(scenario())


def test_frames_remove_last_member_prunes_frame_geometry_without_layout_cas_bump() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Remove")
        revision = await _add_nodes(store, scope, canvas.canvas_id, "cvn_frames_remove_01")
        grouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-remove-group-01",
                "payload": {"group": {"group_id": "cvg_frames_remove_01", "title": "Frame", "node_ids": ["cvn_frames_remove_01"]}},
            },
        )
        layout = await store.get_layout(scope, canvas.canvas_id)
        saved = await store.save_layout(
            scope,
            canvas.canvas_id,
            {"revision": layout.revision, "nodes": {}, "groups": {"cvg_frames_remove_01": {"x": 1, "y": 2, "width": 3, "height": 4}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
            expected_revision=layout.revision,
        )
        removed = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "remove_node",
                "expected_revision_checksum": grouped.revision.checksum,
                "idempotency_key": "frames-remove-node-01",
                "payload": {"node_id": "cvn_frames_remove_01"},
            },
        )
        assert removed.revision.graph.groups == ()
        after = await store.get_layout(scope, canvas.canvas_id)
        assert after.groups == {}
        assert after.revision == saved.revision

    asyncio.run(scenario())


def test_postgres_frames_semantic_mutation_keeps_layout_row_and_prunes_only_reads() -> None:
    """PostgreSQL semantic CAS and display-layout CAS remain independent."""

    async def scenario() -> None:
        # Reuse the durable transaction seam exercised by the Canvas
        # PostgreSQL contract suite.  It models row locks/commit semantics and
        # makes this regression deterministic without requiring a developer DB.
        from tests.canvas_contract.test_canvas_durability import _DurableCanvasFactory, _DurableCanvasState
        from generation_studio import models

        scope = _scope()
        durable = _DurableCanvasState()
        store = PostgresCanvasStore(_DurableCanvasFactory(durable))
        canvas = await store.create_canvas(scope, title="Durable frames")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-pg-add-01",
                "payload": {"node": {"node_id": "cvn_frames_pg_01", "kind": "image", "title": "A"}},
            },
        )
        grouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "frames-pg-group-01",
                "payload": {"group": {"group_id": "cvg_frames_pg_01", "title": "Frame", "node_ids": ["cvn_frames_pg_01"]}},
            },
        )
        layout = await store.get_layout(scope, canvas.canvas_id)
        saved = await store.save_layout(
            scope,
            canvas.canvas_id,
            {
                "revision": layout.revision,
                "nodes": {},
                "groups": {"cvg_frames_pg_01": {"x": 10, "y": 20, "width": 300, "height": 200}},
                "viewport": {"x": 0, "y": 0, "zoom": 1},
            },
            expected_layout_revision=layout.revision,
        )
        row = durable.rows[models.CanvasLayout][0]
        before = (row.layout_revision, row.layout_json.copy(), row.updated_at)

        removed = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "remove_node",
                "expected_revision_checksum": grouped.revision.checksum,
                "idempotency_key": "frames-pg-remove-01",
                "payload": {"node_id": "cvn_frames_pg_01"},
            },
        )
        assert removed.revision.revision == grouped.revision.revision + 1
        assert row.layout_revision == before[0] == saved.revision
        assert row.layout_json == before[1]
        assert row.updated_at == before[2]
        # The stale frame is pruned from the GET projection only.
        projected = await store.get_layout(scope, canvas.canvas_id)
        assert projected.groups == {}
        assert projected.revision == saved.revision
        assert row.layout_json["groups"]["cvg_frames_pg_01"] == {"x": 10.0, "y": 20.0, "width": 300.0, "height": 200.0}

    asyncio.run(scenario())


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(__import__("os").environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_real_postgres_frames_semantic_layout_cas_and_restart() -> None:
    """Exercise frame semantics against the dedicated migrated PostgreSQL DB.

    The environment/bootstrap job is responsible for provisioning the scope
    principal used below, matching the existing PostgreSQL contract tests.
    When that URL is absent this test is explicitly skipped rather than
    substituting SQLite (which cannot prove row-lock/CAS behavior).
    """

    from sqlalchemy import delete, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from generation_studio import models

    url = __import__("os").environ["GENERATION_STUDIO_TEST_DATABASE_URL"]
    engine = create_async_engine(url)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = ScopeContext(
        principal_id="prn_frames_pg01",
        session_id="ses_frames_pg01",
        workspace_id="wsp_frames_pg01",
        project_id="prj_frames_pg01",
        role=MembershipRole.OWNER,
    )
    try:
        store = PostgresCanvasStore(factory)
        canvas = await store.create_canvas(scope, title="PostgreSQL frames")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "frames-real-pg-add-01",
                "payload": {"node": {"node_id": "cvn_frames_real_pg01", "kind": "image", "title": "A"}},
            },
        )
        grouped = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "group_nodes",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "frames-real-pg-group-01",
                "payload": {"group": {"group_id": "cvg_frames_real_pg01", "title": "Frame", "node_ids": ["cvn_frames_real_pg01"]}},
            },
        )
        layout = await store.get_layout(scope, canvas.canvas_id)
        saved = await store.save_layout(
            scope,
            canvas.canvas_id,
            {
                "revision": layout.revision,
                "nodes": {},
                "groups": {"cvg_frames_real_pg01": {"x": 10, "y": 20, "width": 300, "height": 200}},
                "viewport": {"x": 0, "y": 0, "zoom": 1},
            },
            expected_layout_revision=layout.revision,
        )
        async with factory() as session:
            row = (
                await session.execute(
                    select(models.CanvasLayout).where(models.CanvasLayout.canvas_id == canvas.canvas_id)
                )
            ).scalar_one()
            before = (row.layout_revision, dict(row.layout_json), row.updated_at)

        removed = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "remove_node",
                "expected_revision_checksum": grouped.revision.checksum,
                "idempotency_key": "frames-real-pg-remove-01",
                "payload": {"node_id": "cvn_frames_real_pg01"},
            },
        )
        assert removed.revision.revision == grouped.revision.revision + 1
        async with factory() as session:
            row = (
                await session.execute(
                    select(models.CanvasLayout).where(models.CanvasLayout.canvas_id == canvas.canvas_id)
                )
            ).scalar_one()
            assert (row.layout_revision, dict(row.layout_json), row.updated_at) == before
        projected = await PostgresCanvasStore(factory).get_layout(scope, canvas.canvas_id)
        assert projected.groups == {} and projected.revision == saved.revision
    finally:
        # Canvas children cascade from the scoped Canvas row.  The bootstrap
        # scope itself is shared by the dedicated DB and is intentionally
        # retained for other contract tests.
        async with factory() as session:
            await session.execute(
                delete(models.Canvas).where(
                    models.Canvas.workspace_id == scope.workspace_id,
                    models.Canvas.project_id == scope.project_id,
                    models.Canvas.principal_id == scope.principal_id,
                )
            )
            await session.commit()
        await engine.dispose()
