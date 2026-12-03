import asyncio

import pytest

from generation_studio.canvas import (
    CanvasError,
    CanvasExecutionDispatcher,
    CanvasNotFound,
    CanvasRevisionConflict,
    InMemoryCanvasStore,
)
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation


def _scope(*, project_id: str = "prj_aaaaaaaaaaaa") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id=project_id,
        role=MembershipRole.OWNER,
    )


def _media(
    scope: ScopeContext,
    asset_id: str,
    *,
    checksum: str = "a" * 64,
    mime_type: str = "image/png",
    state: str = "ready",
    width: int = 64,
    height: int = 64,
    workspace_id: str | None = None,
    project_id: str | None = None,
) -> dict:
    return {
        "asset_id": asset_id,
        "checksum": checksum,
        "mime_type": mime_type,
        "state": state,
        "width": width,
        "height": height,
        "workspace_id": workspace_id or scope.workspace_id,
        "project_id": project_id or scope.project_id,
    }


def test_branch_add_pins_ready_parent_without_parent_execution() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {"ast_branch_parent": _media(scope, "ast_branch_parent")}

        async def resolve(_scope, binding):
            return records[binding.source_id]

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Media branches")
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
            {"node": {"node_id": "cvn_branch_parent", "kind": "image", "title": "Parent"}},
            "branch-parent-add",
        )
        await act(
            "bind_existing_output",
            {
                "node_id": "cvn_branch_parent",
                "binding": {"source_type": "asset", "source_id": "ast_branch_parent"},
            },
            "branch-parent-bind",
        )
        await act(
            "add_node",
            {
                "node": {
                    "node_id": "cvn_branch_child",
                    "kind": "image",
                    "title": "AI edit",
                    "instruction": "Preserve the subject",
                    "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                },
                "branch_source": {
                    "source_node_id": "cvn_branch_parent",
                    "operation": "ai_edit",
                },
            },
            "branch-child-add",
        )

        parent, child = revision.graph.nodes
        assert parent.execution is None
        assert parent.status == "ready"
        assert child.kind == "image"
        assert child.execution is not None and child.execution.kind == "image"
        assert child.execution.model_id == "ims_branch_model_01"
        assert child.status == "draft"
        assert child.payload["branch_operation"] == "ai_edit"
        assert child.payload["branch_source_node_id"] == parent.node_id
        assert child.payload["branch_source_binding"]["source_id"] == "ast_branch_parent"
        assert child.payload["branch_source_lineage"]["bound_source_id"] == "ast_branch_parent"
        assert child.payload["image_semantics"]["image_to_image"] is None
        assert child.payload["image_semantics"]["inpaint"] is None

        assert len(revision.graph.edges) == 1
        edge = revision.graph.edges[0]
        assert edge.relation == "edit_input"
        assert edge.source_node_id == parent.node_id
        assert edge.target_node_id == child.node_id
        assert edge.bound_source_type == "asset"
        assert edge.bound_source_id == "ast_branch_parent"
        assert edge.bound_source_checksum == "a" * 64
        assert edge.bound_asset_id == "ast_branch_parent"
        assert edge.bound_run_id is None
        assert edge.bound_output_version_id is None

    asyncio.run(scenario())


def test_branch_uses_dispatcher_run_store_when_source_resolver_is_absent() -> None:
    async def scenario() -> None:
        scope = _scope()
        record = _media(scope, "ast_branch_run_store")

        class RunStore:
            async def resolve_asset_metadata(self, current_scope, asset_id):
                assert current_scope == scope
                if asset_id != record["asset_id"]:
                    raise ScopeViolation("asset not found")
                return record

        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(run_store=RunStore())
        )
        canvas = await store.create_canvas(scope, title="Run store branch")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "branch-run-store-parent",
                "payload": {"node": {"node_id": "cvn_branch_run_store_parent", "kind": "asset", "title": "Parent"}},
            },
        )
        bound = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "bind_existing_output",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "branch-run-store-bind",
                "payload": {"node_id": "cvn_branch_run_store_parent", "binding": {"source_type": "asset", "source_id": record["asset_id"]}},
            },
        )
        branched = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": bound.revision.checksum,
                "idempotency_key": "branch-run-store-child",
                "payload": {
                    "node_id": "cvn_branch_run_store_child",
                    "kind": "image",
                    "title": "Child",
                    "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                    "branch_source": {"source_node_id": "cvn_branch_run_store_parent", "operation": "variation"},
                },
            },
        )
        assert all(item.status != "stale" for item in branched.revision.graph.nodes)
        parent = next(item for item in branched.revision.graph.nodes if item.node_id == "cvn_branch_run_store_parent")
        assert parent.current_output is not None and parent.current_output.source_checksum == record["checksum"]
        assert branched.revision.graph.edges[0].bound_source_checksum == record["checksum"]

    asyncio.run(scenario())


def test_branch_generate_re_resolves_parent_and_replays_one_winner() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {"ast_branch_generate": _media(scope, "ast_branch_generate")}
        calls: list[dict] = []

        async def resolve(_scope, binding):
            return records[binding.source_id]

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_branch_generate_01"}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Branch dispatch")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(action_type: str, payload: dict, key: str):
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

        await act(
            "add_node",
            {"node": {"node_id": "cvn_branch_gen_parent", "kind": "asset", "title": "Parent"}},
            "branch-gen-parent-add",
        )
        await act(
            "bind_existing_output",
            {"node_id": "cvn_branch_gen_parent", "binding": {"source_type": "asset", "source_id": "ast_branch_generate"}},
            "branch-gen-parent-bind",
        )
        await act(
            "add_node",
            {
                "node_id": "cvn_branch_gen_child",
                "kind": "image",
                "title": "Variation",
                "execution": {"kind": "image", "model_id": "imd_branch_model_01"},
                "branch_source": {"source_node_id": "cvn_branch_gen_parent", "operation": "variation"},
            },
            "branch-gen-child-add",
        )
        before_generate_parent = next(item for item in revision.graph.nodes if item.node_id == "cvn_branch_gen_parent")
        result = await act(
            "generate_node",
            {"node_id": "cvn_branch_gen_child", "request": "A branch variation"},
            "branch-gen-request",
        )
        payload = calls[0]["payload"]
        assert payload["input_asset_ids"] == ("ast_branch_generate",)
        assert payload["attachment_roles"] == {"ast_branch_generate": "reference"}
        assert payload["image_semantics"]["image_to_image"] is None
        assert payload["image_semantics"]["inpaint"] is None
        assert payload["request"] == "A branch variation"
        assert payload["idempotency_key"] == "branch-gen-request"
        assert next(item for item in result.revision.graph.nodes if item.node_id == "cvn_branch_gen_parent") == before_generate_parent

        replay = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": result.action.base_revision_checksum,
                "idempotency_key": "branch-gen-request",
                "payload": {"node_id": "cvn_branch_gen_child", "request": "A branch variation"},
            },
        )
        assert replay.revision.revision_id == result.revision.revision_id
        assert len(calls) == 1

    asyncio.run(scenario())


def test_active_branch_input_pin_protects_parent_and_edge_mutations() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {
            "ast_active_branch_parent": _media(scope, "ast_active_branch_parent", checksum="a" * 64),
            "ast_active_branch_replacement": _media(scope, "ast_active_branch_replacement", checksum="b" * 64),
        }

        async def resolve(_scope, binding):
            return records[binding.source_id]

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": "run_active_branch_01"}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Active branch pin")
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

        await act("add_node", {"node": {"node_id": "cvn_active_branch_parent", "kind": "asset", "title": "Parent"}}, "active-branch-parent-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_active_branch_parent", "binding": {"source_type": "asset", "source_id": "ast_active_branch_parent"}},
            "active-branch-parent-bind",
        )
        await act(
            "add_node",
            {
                "node_id": "cvn_active_branch_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_active_branch_model"},
                "branch_source": {"source_node_id": "cvn_active_branch_parent", "operation": "variation"},
            },
            "active-branch-child-add",
        )
        await act("generate_node", {"node_id": "cvn_active_branch_child", "request": "Run"}, "active-branch-generate")
        edge_id = revision.graph.edges[0].edge_id
        parent_before = next(item for item in revision.graph.nodes if item.node_id == "cvn_active_branch_parent")
        before = revision

        protected_actions = (
            (
                "remove_node",
                {"node_id": "cvn_active_branch_parent"},
                "active-branch-remove-parent",
            ),
            (
                "disconnect_nodes",
                {"edge_id": edge_id},
                "active-branch-disconnect",
            ),
            (
                "adopt_output",
                {"node_id": "cvn_active_branch_parent", "binding": {"source_type": "asset", "source_id": "ast_active_branch_replacement"}},
                "active-branch-replace-parent",
            ),
            (
                "connect_nodes",
                {
                    "edge": {
                        "edge_id": "cve2_active_branch_duplicate",
                        "source_node_id": "cvn_active_branch_parent",
                        "target_node_id": "cvn_active_branch_child",
                        "relation": "edit_input",
                    }
                },
                "active-branch-duplicate-edge",
            ),
        )
        for action_type, payload, key in protected_actions:
            with pytest.raises(CanvasRevisionConflict, match="active"):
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
            current = await store.get_current_revision(scope, canvas.canvas_id)
            assert current.revision_id == before.revision_id
            parent_after = next(item for item in current.graph.nodes if item.node_id == "cvn_active_branch_parent")
            assert parent_after.current_output == parent_before.current_output
            assert current.graph.edges == before.graph.edges

    asyncio.run(scenario())


def test_inpaint_branch_persists_png_mask_checksum_and_dispatches_semantics() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {
            "ast_inpaint_source": _media(scope, "ast_inpaint_source", checksum="a" * 64),
            "ast_inpaint_mask": _media(scope, "ast_inpaint_mask", checksum="b" * 64),
            "ast_inpaint_reference": _media(scope, "ast_inpaint_reference", checksum="c" * 64),
            "ast_inpaint_reference_two": _media(scope, "ast_inpaint_reference_two", checksum="e" * 64),
        }
        calls: list[dict] = []

        async def resolve(_scope, binding):
            return records[binding.source_id]

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_inpaint_branch_01"}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Inpaint branch")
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

        await act("add_node", {"node": {"node_id": "cvn_inpaint_source", "kind": "asset", "title": "Source"}}, "inpaint-source-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_inpaint_source", "binding": {"source_type": "asset", "source_id": "ast_inpaint_source"}},
            "inpaint-source-bind",
        )
        await act("add_node", {"node": {"node_id": "cvn_inpaint_reference", "kind": "asset", "title": "Reference"}}, "inpaint-ref-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_inpaint_reference", "binding": {"source_type": "asset", "source_id": "ast_inpaint_reference"}},
            "inpaint-ref-bind",
        )
        await act("add_node", {"node": {"node_id": "cvn_inpaint_reference_two", "kind": "asset", "title": "Reference two"}}, "inpaint-ref-two-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_inpaint_reference_two", "binding": {"source_type": "asset", "source_id": "ast_inpaint_reference_two"}},
            "inpaint-ref-two-bind",
        )
        await act(
            "add_node",
            {
                "node_id": "cvn_inpaint_child",
                "kind": "image",
                "title": "Inpaint",
                "execution": {"kind": "image", "model_id": "ien_inpaint_model_01"},
                "branch_source": {
                    "source_node_id": "cvn_inpaint_source",
                    "operation": "inpaint",
                    "mask_asset_id": "ast_inpaint_mask",
                },
            },
            "inpaint-child-add",
        )
        child = next(item for item in revision.graph.nodes if item.node_id == "cvn_inpaint_child")
        assert child.payload["branch_mask_asset_id"] == "ast_inpaint_mask"
        assert child.payload["branch_mask_checksum"] == "b" * 64
        assert child.payload["image_semantics"]["inpaint"] == {
            "asset_id": "ast_inpaint_source",
            "mask_asset_id": "ast_inpaint_mask",
            "add_original_image": True,
        }

        records["ast_inpaint_mask"]["checksum"] = "d" * 64
        before_stale_generate = revision
        with pytest.raises(CanvasRevisionConflict, match="checksum|stale"):
            await act("generate_node", {"node_id": "cvn_inpaint_child", "request": "Repair the region"}, "inpaint-stale-generate")
        assert revision.revision_id == before_stale_generate.revision_id
        assert calls == []
        records["ast_inpaint_mask"]["checksum"] = "b" * 64

        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_inpaint_extra_ref",
                    "source_node_id": "cvn_inpaint_reference",
                    "target_node_id": "cvn_inpaint_child",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "inpaint-extra-ref",
        )
        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_inpaint_extra_ref_two",
                    "source_node_id": "cvn_inpaint_reference_two",
                    "target_node_id": "cvn_inpaint_child",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "inpaint-extra-ref-two",
        )
        await act("generate_node", {"node_id": "cvn_inpaint_child", "request": "Repair the region"}, "inpaint-generate")
        payload = calls[0]["payload"]
        assert payload["input_asset_ids"] == (
            "ast_inpaint_source",
            "ast_inpaint_mask",
            "ast_inpaint_reference",
            "ast_inpaint_reference_two",
        )
        assert payload["attachment_roles"] == {
            "ast_inpaint_reference": "reference",
            "ast_inpaint_reference_two": "reference",
        }
        assert payload["image_semantics"]["inpaint"] == {
            "asset_id": "ast_inpaint_source",
            "mask_asset_id": "ast_inpaint_mask",
            "add_original_image": True,
        }
        assert payload["image_semantics"]["image_to_image"] is None

    asyncio.run(scenario())


def test_inpaint_branch_deduplicates_a_generic_reference_to_the_branch_source() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {
            "ast_inpaint_dedupe_source": _media(scope, "ast_inpaint_dedupe_source", checksum="a" * 64),
            "ast_inpaint_dedupe_mask": _media(scope, "ast_inpaint_dedupe_mask", checksum="b" * 64),
            "ast_inpaint_dedupe_reference": _media(scope, "ast_inpaint_dedupe_reference", checksum="c" * 64),
        }
        calls: list[dict] = []

        async def resolve(_scope, binding):
            return records[binding.source_id]

        async def dispatch(_scope, _node, **kwargs):
            calls.append(kwargs)
            return {"run_id": "run_inpaint_dedupe_branch_01"}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Inpaint reference dedupe")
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

        await act("add_node", {"node": {"node_id": "cvn_inpaint_dedupe_source", "kind": "asset", "title": "Source"}}, "inpaint-dedupe-source-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_inpaint_dedupe_source", "binding": {"source_type": "asset", "source_id": "ast_inpaint_dedupe_source"}},
            "inpaint-dedupe-source-bind",
        )
        # This second Canvas node resolves to the same canonical asset.  It is
        # a valid generic reference edge, but the provider input must not carry
        # the branch source twice.
        await act("add_node", {"node": {"node_id": "cvn_inpaint_dedupe_reference_source", "kind": "asset", "title": "Duplicate source"}}, "inpaint-dedupe-duplicate-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_inpaint_dedupe_reference_source", "binding": {"source_type": "asset", "source_id": "ast_inpaint_dedupe_source"}},
            "inpaint-dedupe-duplicate-bind",
        )
        await act("add_node", {"node": {"node_id": "cvn_inpaint_dedupe_reference", "kind": "asset", "title": "Reference"}}, "inpaint-dedupe-reference-add")
        await act(
            "bind_existing_output",
            {"node_id": "cvn_inpaint_dedupe_reference", "binding": {"source_type": "asset", "source_id": "ast_inpaint_dedupe_reference"}},
            "inpaint-dedupe-reference-bind",
        )
        await act(
            "add_node",
            {
                "node_id": "cvn_inpaint_dedupe_child",
                "kind": "image",
                "title": "Inpaint",
                "execution": {"kind": "image", "model_id": "ien_inpaint_dedupe_model"},
                "branch_source": {
                    "source_node_id": "cvn_inpaint_dedupe_source",
                    "operation": "inpaint",
                    "mask_asset_id": "ast_inpaint_dedupe_mask",
                },
            },
            "inpaint-dedupe-child-add",
        )
        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_inpaint_dedupe_duplicate",
                    "source_node_id": "cvn_inpaint_dedupe_reference_source",
                    "target_node_id": "cvn_inpaint_dedupe_child",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "inpaint-dedupe-duplicate-connect",
        )
        await act(
            "connect_nodes",
            {
                "edge": {
                    "edge_id": "cve2_inpaint_dedupe_reference",
                    "source_node_id": "cvn_inpaint_dedupe_reference",
                    "target_node_id": "cvn_inpaint_dedupe_child",
                    "target_slot": "reference",
                    "relation": "reference",
                }
            },
            "inpaint-dedupe-reference-connect",
        )
        await act("generate_node", {"node_id": "cvn_inpaint_dedupe_child", "request": "Repair the region"}, "inpaint-dedupe-generate")

        payload = calls[0]["payload"]
        assert payload["input_asset_ids"] == (
            "ast_inpaint_dedupe_source",
            "ast_inpaint_dedupe_mask",
            "ast_inpaint_dedupe_reference",
        )
        assert payload["input_asset_ids"].count("ast_inpaint_dedupe_source") == 1
        assert payload["attachment_roles"] == {"ast_inpaint_dedupe_reference": "reference"}

    asyncio.run(scenario())


def test_output_version_branch_uses_existing_ready_split_resolvers_for_dimensions() -> None:
    async def scenario() -> None:
        scope = _scope()
        mask = _media(scope, "ast_split_resolver_mask", checksum="b" * 64)

        class RunStore:
            async def resolve_output_version_reference(self, current_scope, output_version_id, *, expected_checksum=None):
                assert current_scope == scope
                assert output_version_id == "outv_split_resolver"
                if expected_checksum is not None:
                    assert expected_checksum == "a" * 64
                # This existing resolver contract proves ready/image through
                # its scoped validation but does not duplicate state/dims.
                return {
                    "output_version_id": output_version_id,
                    "asset_id": "ast_split_resolver_source",
                    "checksum": "a" * 64,
                    "media": "image",
                    "mime_type": "image/png",
                }

            async def resolve_output_version_source(self, current_scope, output_version_id):
                assert current_scope == scope
                return {
                    "output_version_id": output_version_id,
                    "asset_id": "ast_split_resolver_source",
                    "checksum": "a" * 64,
                    "width": 64,
                    "height": 64,
                }

        async def resolve_source(_scope, binding):
            if binding.source_type == "output_version":
                return {
                    "output_version_id": binding.source_id,
                    "asset_id": "ast_split_resolver_source",
                    "checksum": "a" * 64,
                    "media": "image",
                    "mime_type": "image/png",
                }
            if binding.source_id == mask["asset_id"]:
                return mask
            raise ScopeViolation("asset not found")

        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(run_store=RunStore()),
            source_resolver=resolve_source,
        )
        canvas = await store.create_canvas(scope, title="Split output resolver")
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

        await act("add_node", {"node": {"node_id": "cvn_split_resolver_parent", "kind": "asset", "title": "Parent"}}, "split-resolver-parent-add")
        await act(
            "bind_existing_output",
            {
                "node_id": "cvn_split_resolver_parent",
                "binding": {"source_type": "output_version", "source_id": "outv_split_resolver"},
            },
            "split-resolver-parent-bind",
        )
        await act(
            "add_node",
            {
                "node_id": "cvn_split_resolver_child",
                "kind": "image",
                "title": "Inpaint",
                "execution": {"kind": "image", "model_id": "ien_split_resolver_model"},
                "branch_source": {
                    "source_node_id": "cvn_split_resolver_parent",
                    "operation": "inpaint",
                    "mask_asset_id": mask["asset_id"],
                },
            },
            "split-resolver-child-add",
        )
        child = next(item for item in revision.graph.nodes if item.node_id == "cvn_split_resolver_child")
        assert child.payload["branch_mask_checksum"] == mask["checksum"]
        assert child.payload["branch_source_binding"]["asset_id"] == "ast_split_resolver_source"

    asyncio.run(scenario())


def test_branch_can_use_adopted_sibling_and_grandchild_outputs() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {
            "ast_branch_root": _media(scope, "ast_branch_root", checksum="a" * 64),
            "ast_branch_child_output": _media(scope, "ast_branch_child_output", checksum="b" * 64),
        }

        async def resolve(_scope, binding):
            return records[binding.source_id]

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Branch tree")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def act(payload: dict, key: str):
            nonlocal revision
            revision = (
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {
                        "action_type": "add_node",
                        "expected_revision_checksum": revision.checksum,
                        "idempotency_key": key,
                        "payload": payload,
                    },
                )
            ).revision

        await act({"node": {"node_id": "cvn_branch_tree_root", "kind": "asset", "title": "Root"}}, "branch-tree-root")
        revision = (
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "bind_existing_output",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "branch-tree-root-bind",
                    "payload": {"node_id": "cvn_branch_tree_root", "binding": {"source_type": "asset", "source_id": "ast_branch_root"}},
                },
            )
        ).revision
        await act(
            {
                "node_id": "cvn_branch_tree_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_branch_tree_model"},
                "branch_source": {"source_node_id": "cvn_branch_tree_root", "operation": "variation"},
            },
            "branch-tree-child",
        )
        revision = (
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "bind_existing_output",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "branch-tree-child-bind",
                    "payload": {"node_id": "cvn_branch_tree_child", "binding": {"source_type": "asset", "source_id": "ast_branch_child_output"}},
                },
            )
        ).revision
        await act(
            {
                "node_id": "cvn_branch_tree_sibling",
                "kind": "image",
                "title": "Sibling",
                "execution": {"kind": "image", "model_id": "ims_branch_tree_model"},
                "branch_source": {"source_node_id": "cvn_branch_tree_root", "operation": "ai_edit"},
            },
            "branch-tree-sibling",
        )
        await act(
            {
                "node_id": "cvn_branch_tree_grandchild",
                "kind": "image",
                "title": "Grandchild",
                "execution": {"kind": "image", "model_id": "ims_branch_tree_model"},
                "branch_source": {"source_node_id": "cvn_branch_tree_child", "operation": "inpaint", "mask_asset_id": "ast_branch_root"},
            },
            "branch-tree-grandchild",
        )
        assert {item.target_node_id for item in revision.graph.edges} == {
            "cvn_branch_tree_child",
            "cvn_branch_tree_sibling",
            "cvn_branch_tree_grandchild",
        }
        grandchild = next(item for item in revision.graph.nodes if item.node_id == "cvn_branch_tree_grandchild")
        assert grandchild.payload["branch_source_binding"]["source_id"] == "ast_branch_child_output"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("operation", "mask_asset_id"),
    (("inpaint", None), ("ai_edit", "ast_branch_bad_mask"), ("variation", "ast_branch_bad_mask")),
)
def test_branch_operation_mask_shape_is_typed_before_revision(operation: str, mask_asset_id: str | None) -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Invalid branch envelope")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        branch = {"source_node_id": "cvn_missing_source", "operation": operation}
        if mask_asset_id is not None:
            branch["mask_asset_id"] = mask_asset_id
        with pytest.raises(ValueError, match="mask_asset_id|branch_source"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": f"branch-invalid-{operation}",
                    "payload": {
                        "node_id": "cvn_invalid_branch",
                        "kind": "image",
                        "title": "Invalid",
                        "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                        "branch_source": branch,
                    },
                },
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision.revision_id

    asyncio.run(scenario())


def test_branch_missing_source_is_resolver_backed_and_does_not_persist() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore(source_resolver=lambda *_args: None)
        canvas = await store.create_canvas(scope, title="Missing branch source")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        with pytest.raises(CanvasNotFound, match="source node"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "branch-missing-source",
                    "payload": {
                        "node": {
                            "node_id": "cvn_missing_branch_child",
                            "kind": "image",
                            "title": "Child",
                            "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                        },
                        "branch_source": {"source_node_id": "cvn_unknown_branch_source", "operation": "ai_edit"},
                    },
                },
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision.revision_id

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "bad_payload",
    (
        {"payload": {"branch_operation": "ai_edit"}},
        {"node": {"node_id": "cvn_forged_branch", "kind": "image", "title": "Forged", "payload": {"branch_operation": "ai_edit"}}},
    ),
)
def test_branch_server_fields_cannot_enter_normal_add_payload(bad_payload: dict) -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Forged branch")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        with pytest.raises(ValueError, match="unknown|server-owned|raw graph"):
            await store.execute_action(
                scope,
                canvas.canvas_id,
                {
                    "action_type": "add_node",
                    "expected_revision_checksum": revision.checksum,
                    "idempotency_key": "branch-forged-normal",
                    "payload": bad_payload,
                },
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision.revision_id

    asyncio.run(scenario())


def test_branch_invalid_source_scope_checksum_and_mask_metadata_fail_closed() -> None:
    async def scenario() -> None:
        scope = _scope()
        records = {
            "ast_branch_scope": _media(scope, "ast_branch_scope"),
            "ast_branch_foreign": _media(scope, "ast_branch_foreign", project_id="prj_bbbbbbbbbbbb"),
            "ast_branch_wrong_size": _media(scope, "ast_branch_wrong_size", width=128),
            "ast_branch_uploading": _media(scope, "ast_branch_uploading", state="uploading"),
            "ast_branch_jpeg": _media(scope, "ast_branch_jpeg", mime_type="image/jpeg"),
        }

        async def resolve(_scope, binding):
            return records[binding.source_id]

        store = InMemoryCanvasStore(source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Branch validation")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def action(action_type: str, payload: dict, key: str):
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

        await action("add_node", {"node": {"node_id": "cvn_branch_validation_source", "kind": "asset", "title": "Source"}}, "branch-validation-source")
        await action(
            "bind_existing_output",
            {"node_id": "cvn_branch_validation_source", "binding": {"source_type": "asset", "source_id": "ast_branch_scope"}},
            "branch-validation-bind",
        )
        before = revision.revision_id
        with pytest.raises(ScopeViolation):
            await action(
                "add_node",
                {
                    "node_id": "cvn_branch_scope_child",
                    "kind": "image",
                    "title": "Foreign mask",
                    "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                    "branch_source": {"source_node_id": "cvn_branch_validation_source", "operation": "inpaint", "mask_asset_id": "ast_branch_foreign"},
                },
                "branch-validation-foreign",
            )
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == before

        for mask_id, message in (
            ("ast_branch_wrong_size", "dimensions"),
            ("ast_branch_uploading", "ready"),
            ("ast_branch_jpeg", "PNG|image"),
        ):
            with pytest.raises(CanvasError, match=message):
                await action(
                    "add_node",
                    {
                        "node_id": f"cvn_branch_bad_{mask_id.removeprefix('ast_')}",
                        "kind": "image",
                        "title": "Invalid mask",
                        "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                        "branch_source": {"source_node_id": "cvn_branch_validation_source", "operation": "inpaint", "mask_asset_id": mask_id},
                    },
                    f"branch-validation-{mask_id}",
                )

        records["ast_branch_scope"]["checksum"] = "d" * 64
        with pytest.raises(CanvasRevisionConflict, match="checksum|stale"):
            await action(
                "add_node",
                {
                    "node_id": "cvn_branch_checksum_child",
                    "kind": "image",
                    "title": "Stale parent",
                    "execution": {"kind": "image", "model_id": "ims_branch_model_01"},
                    "branch_source": {"source_node_id": "cvn_branch_validation_source", "operation": "variation"},
                },
                "branch-validation-checksum",
            )

    asyncio.run(scenario())


def test_storyboard_add_node_resolver_path_remains_available() -> None:
    async def scenario() -> None:
        scope = _scope()

        async def resolve(_scope, source):
            return {
                "node_id": "cvn_storyboard_regression",
                "kind": "storyboard",
                "title": "Storyboard scene",
                "instruction": "Storyboard instruction",
                "payload": {"sequence_id": source["sequence_id"], "revision": source["revision"]},
            }

        store = InMemoryCanvasStore(storyboard_source_resolver=resolve)
        canvas = await store.create_canvas(scope, title="Storyboard regression")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        result = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "branch-storyboard-regression",
                "payload": {
                    "storyboard_source": {
                        "sequence_id": "seq_storyboard_regression",
                        "revision": 1,
                    }
                },
            },
        )
        assert result.revision.graph.nodes[0].kind == "storyboard"
        assert result.revision.graph.nodes[0].payload["sequence_id"] == "seq_storyboard_regression"
        assert result.revision.graph.edges == ()

    asyncio.run(scenario())
