from __future__ import annotations

import asyncio

import pytest

from generation_studio.canvas import (
    CanvasEdge,
    CanvasError,
    CanvasExecutionDispatcher,
    CanvasRevisionConflict,
    InMemoryCanvasStore,
    _reference_set_checksum,
)
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext


def _scope(principal: str = "prn_aaaaaaaaaaaa", project: str = "prj_aaaaaaaaaaaa") -> ScopeContext:
    return ScopeContext(
        principal_id=principal,
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id=project,
        role=MembershipRole.OWNER,
    )


def _asset_binding(asset_id: str, *, checksum: str = "a" * 64, output_version_id: str | None = None, run_id: str | None = None) -> dict:
    value = {"source_type": "asset", "source_id": asset_id, "source_checksum": checksum}
    if output_version_id is not None:
        value.update({"source_type": "output_version", "source_id": output_version_id, "output_version_id": output_version_id, "asset_id": asset_id})
    if run_id is not None:
        value["run_id"] = run_id
    return value


def test_reference_set_checksum_uses_only_sorted_canonical_lineage() -> None:
    first = CanvasEdge(
        edge_id="cve2_checksum_edge_a",
        source_node_id="cvn_checksum_source_a",
        target_node_id="cvn_checksum_target_a",
        source_slot="output",
        target_slot="reference",
        relation="reference",
        bound_source_type="asset",
        bound_source_id="ast_checksum_a",
        bound_source_checksum="a" * 64,
        bound_asset_id="ast_checksum_a",
    )
    second = CanvasEdge(
        edge_id="cve2_checksum_edge_b",
        source_node_id="cvn_checksum_source_b",
        target_node_id="cvn_checksum_target_a",
        source_slot="output",
        target_slot="reference",
        relation="reference",
        bound_source_type="output_version",
        bound_source_id="outv_checksum_b",
        bound_source_checksum="b" * 64,
        bound_asset_id="ast_checksum_b",
        bound_output_version_id="outv_checksum_b",
        bound_run_id="run_checksum_b",
    )
    # Local Canvas IDs and edge order are not semantic input lineage.
    renamed_first = first.model_copy(
        update={
            "edge_id": "cve2_checksum_edge_x",
            "source_node_id": "cvn_checksum_source_x",
            "target_node_id": "cvn_checksum_target_b",
        }
    )
    renamed_second = second.model_copy(update={"edge_id": "cve2_checksum_edge_y", "source_node_id": "cvn_checksum_source_y", "target_node_id": "cvn_checksum_target_b"})
    assert _reference_set_checksum((first, second), "cvn_checksum_target_a") == _reference_set_checksum((renamed_second, renamed_first), "cvn_checksum_target_b")


def test_multi_reference_pins_exact_output_lineage_and_checksum() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {
            "outv_reference_01": {
                "output_version_id": "outv_reference_01",
                "asset_id": "ast_reference_01",
                "run_id": "run_reference_01",
                "checksum": "b" * 64,
                "media": "image",
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            }
        }

        async def resolve(current_scope, binding):
            assert current_scope.project_id == scope.project_id
            return records[binding.source_id]

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Multi-reference lineage")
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

        await act("add_node", {"node": {"node_id": "cvn_reference_source", "kind": "asset", "title": "Source"}}, "ref-lineage-add-s")
        await act("add_node", {"node": {"node_id": "cvn_reference_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}}}, "ref-lineage-add-t")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_reference_source", "binding": {"source_type": "output_version", "source_id": "outv_reference_01"}},
            "ref-lineage-bind",
        )
        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_reference_lineage",
                    "source_node_id": "cvn_reference_source",
                    "target_node_id": "cvn_reference_target",
                    "source_slot": "output",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "ref-lineage-connect",
        )
        edge = revision.graph.edges[0]
        assert edge.bound_source_type == "output_version"
        assert edge.bound_source_id == "outv_reference_01"
        assert edge.bound_source_checksum == "b" * 64
        assert edge.bound_run_id == "run_reference_01"
        assert edge.bound_asset_id == "ast_reference_01"
        assert edge.bound_output_version_id == "outv_reference_01"
        # Connecting an edge only changes the configured set.  The checksum
        # is the last set that reached Generate/Regenerate, so a fresh target
        # has no executed-set marker yet.
        assert "reference_set_checksum" not in revision.graph.nodes[1].payload

    asyncio.run(scenario())


def test_multi_reference_rejects_candidate_or_non_image_before_revision() -> None:
    async def scenario() -> None:
        scope = _scope()
        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Reference reject")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        for node_id, kind, key in (
            ("cvn_reference_candidate", "asset", "ref-reject-add-s"),
            ("cvn_reference_target", "image", "ref-reject-add-t"),
        ):
            revision = (
                await store.execute_action(scope, canvas.canvas_id, {
                    "action_type": "add_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": key,
                    "payload": {"node": {"node_id": node_id, "kind": kind, "title": node_id, **({"execution": {"kind": "image"}} if kind == "image" else {})}},
                })
            ).revision
        before = (revision.revision_id, len(store.actions), len(store.events_by_canvas[store._key(scope, canvas.canvas_id)]))
        with pytest.raises(CanvasError, match="no adopted output"):
            await store.execute_action(scope, canvas.canvas_id, {
                "action_type": "connect_nodes",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "ref-reject-connect",
                "payload": {"edge": {"edge_id": "cve2_reference_candidate", "source_node_id": "cvn_reference_candidate", "target_node_id": "cvn_reference_target", "target_slot": "reference", "relation": "reference"}},
            })
        after = await store.get_current_revision(scope, canvas.canvas_id)
        assert (after.revision_id, len(store.actions), len(store.events_by_canvas[store._key(scope, canvas.canvas_id)])) == before

    asyncio.run(scenario())


def test_multi_reference_target_requires_image_execution_binding() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Reference target gate")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision

        await act("add_node", {"node": {"node_id": "cvn_target_gate_source", "kind": "asset", "title": "Source"}}, "target-gate-add-source")
        await act("add_node", {"node": {"node_id": "cvn_target_gate_target", "kind": "image", "title": "Target"}}, "target-gate-add-target")
        await act("bind_existing_output", {"node_id": "cvn_target_gate_source", "binding": _asset_binding("ast_target_gate_source")}, "target-gate-bind-source")
        with pytest.raises(CanvasError, match="target node is unsupported"):
            await store.execute_action(scope, canvas.canvas_id, {"action_type": "connect_nodes", "expected_revision_checksum": revision.checksum, "idempotency_key": "target-gate-connect", "payload": {"edge": {"edge_id": "cve2_target_gate_edge", "source_node_id": "cvn_target_gate_source", "target_node_id": "cvn_target_gate_target", "target_slot": "reference", "relation": "reference"}}})

    asyncio.run(scenario())


def test_multi_reference_requires_authoritative_image_media_resolution() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def missing_media(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64}

        async def video_media(_scope, binding):
            return {
                "asset_id": binding.source_id,
                "checksum": "a" * 64,
                "media": "video",
                "mime_type": "video/mp4",
            }

        cases = (
            (None, "source resolver is unavailable"),
            (missing_media, "media type is unavailable"),
            (video_media, "not an image"),
        )
        for index, (resolver, message) in enumerate(cases):
            store = InMemoryCanvasStore(source_resolver=resolver)
            canvas = await store.create_canvas(scope, title=f"Reference resolver {index}")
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

            source_node_id = f"cvn_reference_resolve_source_{index:02d}"
            target_node_id = f"cvn_reference_resolve_target_{index:02d}"
            await act(
                "add_node",
                {"node": {"node_id": source_node_id, "kind": "asset", "title": "Source"}},
                f"ref-resolve-add-source-{index:02d}",
            )
            await act(
                "add_node",
                {
                    "node": {
                        "node_id": target_node_id,
                        "kind": "image",
                        "title": "Target",
                        "execution": {"kind": "image"},
                    }
                },
                f"ref-resolve-add-target-{index:02d}",
            )
            await act(
                "bind_existing_output",
                {"node_id": source_node_id, "binding": _asset_binding(f"ast_reference_resolve_{index:02d}")},
                f"ref-resolve-bind-{index:02d}",
            )
            before = (revision.revision_id, len(store.actions), len(store.events_by_canvas[store._key(scope, canvas.canvas_id)]))
            with pytest.raises(CanvasError, match=message):
                await act(
                    "connect_nodes",
                    {
                        "edge": {
                            "edge_id": f"cve2_reference_resolve_{index:02d}",
                            "source_node_id": source_node_id,
                            "target_node_id": target_node_id,
                            "target_slot": "reference",
                            "relation": "reference",
                        }
                    },
                    f"ref-resolve-connect-{index:02d}",
                )
            after = await store.get_current_revision(scope, canvas.canvas_id)
            assert (after.revision_id, len(store.actions), len(store.events_by_canvas[store._key(scope, canvas.canvas_id)])) == before

    asyncio.run(scenario())


def test_multi_reference_max_three_duplicate_and_remove_preserve_layout() -> None:
    async def scenario() -> None:
        scope = _scope()
        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Reference limits")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision

        await act("add_node", {"node": {"node_id": "cvn_reference_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}}}, "ref-limit-add-t")
        for index in range(4):
            source_id = f"cvn_reference_src{index:02d}"
            await act("add_node", {"node": {"node_id": source_id, "kind": "asset", "title": source_id}}, f"ref-limit-add-{index:02d}")
            await act("bind_existing_output", {"node_id": source_id, "binding": _asset_binding(f"ast_reference_{index:02d}")}, f"ref-limit-bind-{index:02d}")
            if index < 3:
                await act("connect_nodes", {"edge": {"edge_id": f"cve2_reference_limit{index:02d}", "source_node_id": source_id, "target_node_id": "cvn_reference_target", "target_slot": "reference", "relation": "reference"}}, f"ref-limit-connect-{index:02d}")
        before = revision
        with pytest.raises(CanvasError, match="at most three"):
            await act("connect_nodes", {"edge": {"edge_id": "cve2_reference_limit03", "source_node_id": "cvn_reference_src03", "target_node_id": "cvn_reference_target", "target_slot": "reference", "relation": "reference"}}, "ref-limit-connect-03")
        assert revision.revision_id == before.revision_id
        # Remove one input first, then attach a second source carrying the
        # same canonical asset ID.  Duplicate assets are rejected even when
        # source node and edge IDs differ.
        await act("disconnect_nodes", {"edge_id": "cve2_reference_limit00"}, "ref-limit-disconnect-first")
        await act("bind_existing_output", {"node_id": "cvn_reference_src03", "binding": _asset_binding("ast_reference_01")}, "ref-limit-bind-duplicate")
        with pytest.raises(CanvasError, match="already attached"):
            await act("connect_nodes", {"edge": {"edge_id": "cve2_reference_duplicate", "source_node_id": "cvn_reference_src03", "target_node_id": "cvn_reference_target", "target_slot": "reference", "relation": "reference"}}, "ref-limit-duplicate")
        layout_before = await store.get_layout(scope, canvas.canvas_id)
        target_before = revision.graph.nodes[0]
        edge_id = revision.graph.edges[0].edge_id
        await act("disconnect_nodes", {"edge_id": edge_id}, "ref-limit-disconnect")
        layout_after = await store.get_layout(scope, canvas.canvas_id)
        assert layout_after.revision == layout_before.revision
        assert revision.graph.nodes[0].current_output == target_before.current_output
        assert len([edge for edge in revision.graph.edges if edge.target_slot == "reference"]) == 1
        assert "reference_set_checksum" not in revision.graph.nodes[0].payload

    asyncio.run(scenario())


def test_multi_reference_source_remove_recomputes_checksum_without_layout_or_output_changes() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Reference source remove")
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

        await act(
            "add_node",
            {
                "node": {
                    "node_id": "cvn_reference_remove_target",
                    "kind": "image",
                    "title": "Target",
                    "execution": {"kind": "image"},
                }
            },
            "ref-remove-add-target",
        )
        await act(
            "add_node",
            {"node": {"node_id": "cvn_reference_remove_source", "kind": "asset", "title": "Source"}},
            "ref-remove-add-source",
        )
        await act(
            "bind_existing_output",
            {"node_id": "cvn_reference_remove_source", "binding": _asset_binding("ast_reference_remove")},
            "ref-remove-bind-source",
        )
        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_reference_remove",
                    "source_node_id": "cvn_reference_remove_source",
                    "target_node_id": "cvn_reference_remove_target",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "ref-remove-connect",
        )
        # Give the target an existing output, then execute the configured
        # reference set.  Subsequent edge removal must stale the target while
        # preserving the last-executed checksum.
        await act(
            "adopt_output",
            {"node_id": "cvn_reference_remove_target", "binding": _asset_binding("ast_reference_remove_target")},
            "ref-remove-adopt-target",
        )
        # The source resolver still proves the pinned image, so Generate may
        # proceed after the target's stale marker is observed.  With no
        # dispatcher this remains a deterministic queued semantic action.
        await act("generate_node", {"node_id": "cvn_reference_remove_target"}, "ref-remove-generate")
        await act(
            "adopt_output",
            {"node_id": "cvn_reference_remove_target", "binding": _asset_binding("ast_reference_remove_target")},
            "ref-remove-adopt-target-again",
        )
        target_before = next(item for item in revision.graph.nodes if item.node_id == "cvn_reference_remove_target")
        checksum_before = target_before.payload["reference_set_checksum"]
        layout_before = await store.get_layout(scope, canvas.canvas_id)
        revision_before_remove = revision

        await act(
            "remove_node",
            {"node_id": "cvn_reference_remove_source"},
            "ref-remove-source",
        )
        target_after = revision.graph.nodes[0]
        assert target_after.node_id == "cvn_reference_remove_target"
        assert target_after.current_output == target_before.current_output
        assert target_after.candidates == target_before.candidates
        assert target_after.payload.get("reference_set_checksum") == checksum_before
        assert target_after.status == "stale"
        assert target_after.stale_inputs
        assert revision.graph.edges == ()
        assert revision.revision == revision_before_remove.revision + 1
        assert await store.get_layout(scope, canvas.canvas_id) == layout_before

        # The old CAS token remains stale after the source removal; no second
        # semantic revision may be created by a caller holding that snapshot.
        with pytest.raises(CanvasRevisionConflict):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "remove_node",
                    "expected_revision_checksum": revision_before_remove.checksum,
                    "idempotency_key": "ref-remove-stale-cas",
                    "payload": {"node_id": "cvn_reference_remove_target"},
                },
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision.revision_id

    asyncio.run(scenario())


def test_multi_reference_generate_dispatches_exact_assets_and_rejects_client_spoof() -> None:
    async def scenario() -> None:
        scope = _scope()
        calls: list[dict] = []

        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_reference_dispatch"}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Reference dispatch")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision

        for node_id, kind, execution, key in (
            ("cvn_reference_source_a", "asset", None, "ref-dispatch-add-a"),
            ("cvn_reference_source_b", "asset", None, "ref-dispatch-add-b"),
            ("cvn_reference_target", "image", {"kind": "image"}, "ref-dispatch-add-t"),
        ):
            node = {"node_id": node_id, "kind": kind, "title": node_id}
            if execution:
                node["execution"] = execution
            await act("add_node", {"node": node}, key)
        # Attach in reverse edge order; provider input order must follow the
        # canonical lineage sort rather than Canvas-local insertion order.
        for suffix, asset_id in (("b", "ast_reference_dispatch_b"), ("a", "ast_reference_dispatch_a")):
            await act("bind_existing_output", {"node_id": f"cvn_reference_source_{suffix}", "binding": _asset_binding(asset_id)}, f"ref-dispatch-bind-{suffix}")
            await act("connect_nodes", {"edge": {"edge_id": f"cve2_reference_dispatch_{suffix}", "source_node_id": f"cvn_reference_source_{suffix}", "target_node_id": "cvn_reference_target", "target_slot": "reference", "relation": "reference"}}, f"ref-dispatch-connect-{suffix}")
        await act(
            "generate_node",
            {
                "node_id": "cvn_reference_target",
                "request": "A canonical reference request",
                "generation_settings": {
                    "reference_mode": "anima_lllite",
                    "reference_patch_id": "anima_kawai_inpaint_lllite",
                    "reference_strength": 0.8,
                    "reference_start_percent": 0.0,
                    "reference_end_percent": 1.0,
                },
                # Unknown intent metadata remains part of the action receipt
                # but must never reach an execution adapter.
                "adapter_private": {"opaque": True},
            },
            "ref-dispatch-generate",
        )
        payload = calls[0]["payload"]
        assert payload["input_asset_ids"] == ("ast_reference_dispatch_a", "ast_reference_dispatch_b")
        assert payload["attachment_roles"] == {"ast_reference_dispatch_a": "reference", "ast_reference_dispatch_b": "reference"}
        assert payload["request"] == "A canonical reference request"
        assert payload["generation_settings"]["reference_patch_id"] == "anima_kawai_inpaint_lllite"
        assert payload["generation_settings"]["reference_start_percent"] == 0.0
        assert payload["generation_settings"]["reference_end_percent"] == 1.0
        assert "adapter_private" not in payload
        assert "node_id" not in payload
        assert "reference_set_checksum" not in payload
        before = revision
        with pytest.raises(ValueError, match="reference inputs and lineage"):
            await store.execute_action(scope, canvas.canvas_id, {"action_type": "generate_node", "expected_revision_checksum": revision.checksum, "idempotency_key": "ref-dispatch-spoof", "payload": {"node_id": "cvn_reference_target", "input_asset_ids": ["ast_spoofed_01"]}})
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == before.revision_id
        assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "spoof",
    (
        {"wrapper": {"assets": ["ast_spoofed_01"]}},
        {"wrapper": {"outputVersionIds": ["outv_spoofed_01"]}},
        {"wrapper": {"referenceAssets": ["ast_spoofed_01"]}},
        {"wrapper": {"legacy_asset_ids": ["ast_spoofed_01"]}},
        {"wrapper": {"lineage": {"sourceNodeId": "cvn_spoofed_01"}}},
    ),
)
def test_generation_rejects_legacy_lineage_aliases_recursively_before_dispatch(spoof: dict) -> None:
    """Legacy asset/output/reference aliases cannot hide in adapter envelopes."""

    async def scenario() -> None:
        scope = _scope()
        calls: list[dict] = []

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_legacy_alias_dispatch"}

        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(
            scope,
            title="Legacy alias rejection",
            graph={
                "nodes": [
                    {
                        "node_id": "cvn_legacy_alias_target",
                        "kind": "image",
                        "title": "Target",
                        "execution": {"kind": "image"},
                    }
                ]
            },
        )
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        with pytest.raises(ValueError, match="generation lineage aliases"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "generate_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "legacy-alias-reject-01",
                    "payload": {"node_id": "cvn_legacy_alias_target", **spoof},
                },
            )
        assert calls == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision.revision_id

    asyncio.run(scenario())


def test_multi_reference_rejects_duplicate_source_node_after_rebind() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def resolve(_scope, binding):
            return {
                "asset_id": binding.source_id,
                "checksum": "a" * 64,
                "mime_type": "image/png",
            }

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Duplicate source node")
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

        await act(
            "add_node",
            {
                "node": {
                    "node_id": "cvn_duplicate_source_node",
                    "kind": "asset",
                    "title": "Source",
                }
            },
            "duplicate-source-add-source",
        )
        await act(
            "add_node",
            {
                "node": {
                    "node_id": "cvn_duplicate_source_target",
                    "kind": "image",
                    "title": "Target",
                    "execution": {"kind": "image"},
                }
            },
            "duplicate-source-add-target",
        )
        await act(
            "bind_existing_output",
            {
                "node_id": "cvn_duplicate_source_node",
                "binding": _asset_binding("ast_duplicate_source_a"),
            },
            "duplicate-source-bind-a",
        )
        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_duplicate_source_a",
                    "source_node_id": "cvn_duplicate_source_node",
                    "target_node_id": "cvn_duplicate_source_target",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "duplicate-source-connect-a",
        )
        # Re-adopting another output changes the source node's current binding,
        # but it must not make a second hidden reference edge legal.
        await act(
            "bind_existing_output",
            {
                "node_id": "cvn_duplicate_source_node",
                "binding": _asset_binding("ast_duplicate_source_b"),
            },
            "duplicate-source-bind-b",
        )
        before = revision
        with pytest.raises(CanvasError, match="source is already attached"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "connect_nodes",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "duplicate-source-connect-b",
                    "payload": {
                        "edge": {
                            "edge_id": "cve2_duplicate_source_b",
                            "source_node_id": "cvn_duplicate_source_node",
                            "target_node_id": "cvn_duplicate_source_target",
                            "target_slot": "reference",
                            "relation": "reference",
                        }
                    },
                },
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == before.revision_id

    asyncio.run(scenario())


def test_multi_reference_active_target_rejects_attach_disconnect_and_source_remove() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Active reference set")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision

        await act("add_node", {"node": {"node_id": "cvn_active_ref_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}}}, "active-ref-add-target")
        for suffix in ("a", "b"):
            await act("add_node", {"node": {"node_id": f"cvn_active_ref_source_{suffix}", "kind": "asset", "title": f"Source {suffix}"}}, f"active-ref-add-source-{suffix}")
            await act("bind_existing_output", {"node_id": f"cvn_active_ref_source_{suffix}", "binding": _asset_binding(f"ast_active_ref_{suffix}")}, f"active-ref-bind-source-{suffix}")
        await act("connect_nodes", {"edge": {"edge_id": "cve2_active_ref_edge_a", "source_node_id": "cvn_active_ref_source_a", "target_node_id": "cvn_active_ref_target", "target_slot": "reference", "relation": "reference"}}, "active-ref-connect-a")
        await act("generate_node", {"node_id": "cvn_active_ref_target"}, "active-ref-generate")
        assert next(item for item in revision.graph.nodes if item.node_id == "cvn_active_ref_target").status == "queued"
        before = revision
        for action_type, payload, key in (
            ("connect_nodes", {"edge": {"edge_id": "cve2_active_ref_edge_b", "source_node_id": "cvn_active_ref_source_b", "target_node_id": "cvn_active_ref_target", "target_slot": "reference", "relation": "reference"}}, "active-ref-connect-b"),
            ("disconnect_nodes", {"edge_id": "cve2_active_ref_edge_a"}, "active-ref-disconnect-a"),
            ("remove_node", {"node_id": "cvn_active_ref_source_a"}, "active-ref-remove-source-a"),
        ):
            with pytest.raises(CanvasRevisionConflict, match="target is active"):
                await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})
            assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == before.revision_id

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "spoof",
    (
        {"wrapper": {"inputAssetIds": ["ast_spoofed_01"]}},
        {"wrapper": {"attachment-roles": {"ast_spoofed_01": "reference"}}},
        {"wrapper": {"referenceSetChecksum": "a" * 64}},
        {"wrapper": {"referenceLineage": {"boundSourceType": "asset"}}},
        {"wrapper": [{"boundSourceId": "ast_spoofed_01"}]},
        {"wrapper": {"bound-source-checksum": "a" * 64}},
        {"wrapper": {"boundRunId": "run_spoofed_01"}},
        {"wrapper": {"boundAssetId": "ast_spoofed_01"}},
        {"wrapper": {"boundOutputVersionId": "outv_spoofed_01"}},
    ),
)
def test_multi_reference_generate_rejects_nested_camelcase_or_kebab_spoof_before_dispatch(spoof: dict) -> None:
    """Server-owned reference fields cannot be hidden in a JSON envelope."""

    async def scenario() -> None:
        scope = _scope()
        calls: list[dict] = []

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_reference_spoof_dispatch"}

        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(
            scope,
            title="Reference spoof",
            graph={
                "nodes": [
                    {
                        "node_id": "cvn_reference_spoof_target",
                        "kind": "image",
                        "title": "Target",
                        "execution": {"kind": "image"},
                    }
                ]
            },
        )
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        key = store._key(scope, canvas.canvas_id)
        before = (
            revision.revision_id,
            len(store.actions),
            len(store.events_by_canvas[key]),
        )
        with pytest.raises(ValueError, match="reference inputs and lineage"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "generate_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "ref-spoof-nested",
                    "payload": {"node_id": "cvn_reference_spoof_target", **spoof},
                },
            )
        after = await store.get_current_revision(scope, canvas.canvas_id)
        assert (
            after.revision_id,
            len(store.actions),
            len(store.events_by_canvas[key]),
        ) == before
        assert calls == []

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "spoof",
    (
        {"wrapper": {"dispatchReceipt": {"runId": "run_spoofed_01"}}},
        {"wrapper": {"dispatchResult": {"jobId": "pgj_spoofed_01"}}},
        {"wrapper": {"dispatch-receipt": {"run_id": "run_spoofed_01"}}},
        {"wrapper": {"dispatch-result": {"job_id": "pgj_spoofed_01"}}},
        {"wrapper": {"result": {"runId": "run_spoofed_01"}}},
    ),
)
def test_generate_rejects_nested_dispatch_lineage_aliases_before_dispatch(spoof: dict) -> None:
    async def scenario() -> None:
        scope = _scope()
        calls: list[dict] = []

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_dispatch_alias"}

        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(
            scope,
            title="Dispatch lineage spoof",
            graph={
                "nodes": [
                    {
                        "node_id": "cvn_dispatch_alias_target",
                        "kind": "image",
                        "title": "Target",
                        "execution": {"kind": "image"},
                    }
                ]
            },
        )
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        key = store._key(scope, canvas.canvas_id)
        before = (revision.revision_id, len(store.actions), len(store.events_by_canvas[key]))
        with pytest.raises(ValueError, match="generation dispatch lineage"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "generate_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "dispatch-alias-spoof",
                    "payload": {"node_id": "cvn_dispatch_alias_target", **spoof},
                },
            )
        after = await store.get_current_revision(scope, canvas.canvas_id)
        assert (after.revision_id, len(store.actions), len(store.events_by_canvas[key])) == before
        assert calls == []

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("bound_source_type", "asset"),
        ("bound_source_id", "ast_initial_spoofed_01"),
        ("bound_source_checksum", "a" * 64),
        ("bound_run_id", "run_initial_spoofed_01"),
        ("bound_asset_id", "ast_initial_spoofed_01"),
        ("bound_output_version_id", "outv_initial_spoofed_01"),
    ),
)
def test_initial_reference_edge_rejects_all_server_lineage_fields(field: str, value: str) -> None:
    """New graph input cannot forge any server-owned reference lineage."""

    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        graph = {
            "nodes": [
                {"node_id": "cvn_initial_ref_source", "kind": "asset", "title": "Source"},
                {
                    "node_id": "cvn_initial_ref_target",
                    "kind": "image",
                    "title": "Target",
                    "execution": {"kind": "image"},
                },
            ],
            "edges": [
                {
                    "edge_id": "cve2_initial_ref_edge",
                    "source_node_id": "cvn_initial_ref_source",
                    "target_node_id": "cvn_initial_ref_target",
                    "source_slot": "output",
                    "target_slot": "reference",
                    "relation": "reference",
                    field: value,
                }
            ],
        }
        with pytest.raises(ValueError, match="output provenance"):
            await store.create_canvas(scope, title="Initial reference spoof", graph=graph)
        assert store.canvases == {}
        assert store.actions == {}

    asyncio.run(scenario())


def test_initial_reference_edge_rejects_unpinned_strict_shape() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        with pytest.raises(ValueError, match="unpinned reference"):
            await store.create_canvas(
                scope,
                title="Initial unpinned reference",
                graph={
                    "nodes": [
                        {"node_id": "cvn_initial_unpinned_source", "kind": "asset", "title": "Source"},
                        {"node_id": "cvn_initial_unpinned_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}},
                    ],
                    "edges": [{
                        "edge_id": "cve2_initial_unpinned_edge",
                        "source_node_id": "cvn_initial_unpinned_source",
                        "target_node_id": "cvn_initial_unpinned_target",
                        "source_slot": "output",
                        "target_slot": "reference",
                        "relation": "reference",
                    }],
                },
            )
        assert store.canvases == {}

    asyncio.run(scenario())


def test_multi_reference_stale_edge_blocks_generate_without_repin() -> None:
    async def scenario() -> None:
        scope = _scope()
        current_asset = {"id": "ast_reference_stale_old", "checksum": "a" * 64}

        async def resolve(_scope, binding):
            if binding.source_id != current_asset["id"]:
                raise ValueError("stale source")
            return {"asset_id": current_asset["id"], "checksum": current_asset["checksum"], "mime_type": "image/png"}

        dispatched: list[dict] = []
        async def dispatch(_scope, _node, **kwargs):
            dispatched.append(kwargs)
            return {"run_id": "run_reference_stale"}

        store = InMemoryCanvasStore(source_resolver=resolve, dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch))
        canvas = await store.create_canvas(scope, title="Reference stale")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (await store.execute_action(scope, canvas.canvas_id, {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})).revision

        await act("add_node", {"node": {"node_id": "cvn_reference_stale_source", "kind": "asset", "title": "Source"}}, "ref-stale-add-s")
        await act("add_node", {"node": {"node_id": "cvn_reference_stale_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}}}, "ref-stale-add-t")
        await act("bind_existing_output", {"node_id": "cvn_reference_stale_source", "binding": _asset_binding(current_asset["id"])}, "ref-stale-bind-old")
        await act("connect_nodes", {"edge": {"edge_id": "cve2_reference_stale", "source_node_id": "cvn_reference_stale_source", "target_node_id": "cvn_reference_stale_target", "target_slot": "reference", "relation": "reference"}}, "ref-stale-connect")
        edge_before = revision.graph.edges[0]
        # Adopt a different current output. The edge remains pinned to the old
        # source, and stale propagation marks only the affected target.
        current_asset.update({"id": "ast_reference_stale_new", "checksum": "b" * 64})
        await act("adopt_output", {"node_id": "cvn_reference_stale_source", "binding": _asset_binding(current_asset["id"], checksum=current_asset["checksum"])}, "ref-stale-adopt-new")
        assert revision.graph.edges[0] == edge_before
        assert revision.graph.nodes[1].status == "stale"
        before = revision
        with pytest.raises(CanvasRevisionConflict):
            await store.execute_action(scope, canvas.canvas_id, {"action_type": "generate_node", "expected_revision_checksum": revision.checksum, "idempotency_key": "ref-stale-generate", "payload": {"node_id": "cvn_reference_stale_target"}})
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == before.revision_id
        assert dispatched == []

    asyncio.run(scenario())


def test_multi_reference_idempotency_and_cas_conflicts_are_unchanged() -> None:
    async def scenario() -> None:
        scope = _scope()
        async def resolve(_scope, binding):
            return {"asset_id": binding.source_id, "checksum": "a" * 64, "mime_type": "image/png"}

        store = InMemoryCanvasStore(source_resolver=resolve)
        first = await store.create_canvas(scope, title="Reference idempotency")
        second = await store.create_canvas(scope, title="Reference idempotency 2")
        revision = await store.get_current_revision(scope, first.canvas_id)
        request = {"action_type": "add_node", "expected_revision_checksum": revision.checksum, "idempotency_key": "ref-idempotency-add", "payload": {"node": {"node_id": "cvn_reference_idem", "kind": "asset", "title": "Source"}}}
        result = await store.execute_action(scope, first.canvas_id, request)
        replay = await store.execute_action(scope, first.canvas_id, request)
        assert replay.revision.revision_id == result.revision.revision_id
        with pytest.raises(IdempotencyConflict):
            await store.execute_action(scope, first.canvas_id, {**request, "payload": {"node": {"node_id": "cvn_reference_idem_other", "kind": "asset", "title": "Other"}}})
        with pytest.raises(IdempotencyConflict):
            await store.execute_action(scope, second.canvas_id, {**request, "expected_revision_checksum": (await store.get_current_revision(scope, second.canvas_id)).checksum})
        with pytest.raises(CanvasRevisionConflict):
            await store.execute_action(scope, first.canvas_id, {"action_type": "connect_nodes", "expected_revision_checksum": revision.checksum, "idempotency_key": "ref-idempotency-stale", "payload": {"edge": {"edge_id": "cve2_reference_stale_cas", "source_node_id": "cvn_reference_idem", "target_node_id": "cvn_reference_idem", "target_slot": "reference", "relation": "reference"}}})

    asyncio.run(scenario())
