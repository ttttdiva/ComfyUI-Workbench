"""Canvas branch terminal reconciliation contracts."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

from generation_studio.canvas import (
    CanvasExecutionDispatcher,
    CanvasNode,
    CanvasSourceBinding,
    InMemoryCanvasStore,
    PostgresCanvasStore,
    _branch_dispatch_linkage,
    _validate_branch_output_media,
    reconcile_canvas_bindings,
)
from generation_studio.domain import MembershipRole, ScopeContext


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_branch_reconcile",
        session_id="ses_branch_reconcile",
        workspace_id="wsp_branch_reconcile",
        project_id="prj_branch_reconcile",
        role=MembershipRole.OWNER,
    )


def _asset(scope: ScopeContext, asset_id: str, checksum: str) -> dict[str, str | int]:
    return {
        "asset_id": asset_id,
        "checksum": checksum,
        "mime_type": "image/png",
        "media": "image",
        "state": "ready",
        "width": 64,
        "height": 64,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }


def test_branch_success_auto_adopts_once_and_reuses_child_as_next_parent() -> None:
    async def scenario() -> None:
        scope = _scope()
        source_asset = _asset(scope, "ast_branch_reconcile_source", "a" * 64)
        output_asset = _asset(scope, "ast_branch_reconcile_output", "b" * 64)
        runs = {
            "run_branch_reconcile_child": SimpleNamespace(
                run_id="run_branch_reconcile_child",
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                status="succeeded",
                output_version_id="outv_branch_reconcile_child",
                output_asset_ids=(output_asset["asset_id"],),
            )
        }
        outputs = {
            "outv_branch_reconcile_child": {
                "output_version_id": "outv_branch_reconcile_child",
                "asset_id": output_asset["asset_id"],
                "run_id": "run_branch_reconcile_child",
                "checksum": output_asset["checksum"],
                "mime_type": "image/png",
                "media": "image",
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            }
        }

        async def resolve(_scope: ScopeContext, binding):
            if binding.source_type == "asset":
                return source_asset if binding.source_id == source_asset["asset_id"] else output_asset
            return outputs[binding.source_id]

        class RunStore:
            async def get_run(self, _scope: ScopeContext, run_id: str):
                return runs.get(run_id)

            async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
                return outputs.get(output_version_id)

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": "run_branch_reconcile_child"}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Branch reconcile")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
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

        await apply("add_node", {"node": {"node_id": "cvn_branch_reconcile_source", "kind": "asset", "title": "Source"}}, "branch-reconcile-source-add")
        await apply(
            "bind_existing_output",
            {"node_id": "cvn_branch_reconcile_source", "binding": {"source_type": "asset", "source_id": source_asset["asset_id"], "source_checksum": source_asset["checksum"]}},
            "branch-reconcile-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_branch_reconcile_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_branch_reconcile_model"},
                "branch_source": {"source_node_id": "cvn_branch_reconcile_source", "operation": "variation"},
            },
            "branch-reconcile-child-add",
        )
        generated = await apply("generate_node", {"node_id": "cvn_branch_reconcile_child"}, "branch-reconcile-child-generate")
        child_before = next(node for node in generated.revision.graph.nodes if node.node_id == "cvn_branch_reconcile_child")
        assert child_before.current_output is None

        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_branch_reconcile_child", store=store)
        assert len(events) == 1
        reconciled = await store.get_current_revision(scope, canvas.canvas_id)
        child = next(node for node in reconciled.graph.nodes if node.node_id == "cvn_branch_reconcile_child")
        assert child.status == "ready"
        assert child.current_output is not None
        assert child.current_output.source_id == "outv_branch_reconcile_child"
        assert child.candidates == ()

        revision_id = reconciled.revision_id
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_branch_reconcile_child", store=store) == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision_id
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        await apply(
            "add_node",
            {
                "node_id": "cvn_branch_reconcile_grandchild",
                "kind": "image",
                "title": "Grandchild",
                "execution": {"kind": "image", "model_id": "ims_branch_reconcile_model"},
                "branch_source": {"source_node_id": "cvn_branch_reconcile_child", "operation": "variation"},
            },
            "branch-reconcile-grandchild-add",
        )
        grandchild = next(node for node in revision.graph.nodes if node.node_id == "cvn_branch_reconcile_grandchild")
        assert grandchild.payload["branch_source_binding"]["source_id"] == "outv_branch_reconcile_child"

    asyncio.run(scenario())


def test_branch_failed_same_run_retry_reconciles_once_and_clears_terminal_marker() -> None:
    async def scenario() -> None:
        scope = _scope()
        source = _asset(scope, "ast_branch_retry_source", "a" * 64)
        output = _asset(scope, "ast_branch_retry_output", "b" * 64)
        run = SimpleNamespace(
            run_id="run_branch_retry_same",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status="failed",
            output_version_id=None,
            output_asset_ids=(),
        )
        output_reference = {
            "output_version_id": "outv_branch_retry_same",
            "asset_id": output["asset_id"],
            "run_id": run.run_id,
            "checksum": output["checksum"],
            "mime_type": "image/png",
            "media": "image",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }

        async def resolve(_scope: ScopeContext, binding):
            return source if binding.source_type == "asset" else output_reference

        class RunStore:
            async def get_run(self, _scope: ScopeContext, run_id: str):
                return run if run_id == run.run_id else None

            async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
                return output_reference if output_version_id == output_reference["output_version_id"] else None

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": run.run_id}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Branch retry")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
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

        await apply(
            "add_node",
            {"node": {"node_id": "cvn_branch_retry_source", "kind": "asset", "title": "Source"}},
            "branch-retry-source-add",
        )
        await apply(
            "bind_existing_output",
            {
                "node_id": "cvn_branch_retry_source",
                "binding": {
                    "source_type": "asset",
                    "source_id": source["asset_id"],
                    "source_checksum": source["checksum"],
                },
            },
            "branch-retry-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_branch_retry_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_branch_retry_model"},
                "branch_source": {"source_node_id": "cvn_branch_retry_source", "operation": "variation"},
            },
            "branch-retry-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_branch_retry_child"}, "branch-retry-child-generate")

        failed_events = await reconcile_canvas_bindings(
            scope,
            canvas_id=canvas.canvas_id,
            run_id=run.run_id,
            store=store,
        )
        assert len(failed_events) == 1
        failed_revision = await store.get_current_revision(scope, canvas.canvas_id)
        failed_child = next(node for node in failed_revision.graph.nodes if node.node_id == "cvn_branch_retry_child")
        assert failed_child.status == "failed"
        assert failed_child.current_output is None
        assert failed_child.payload["branch_terminal_status"] == "failed"
        assert failed_child.payload["branch_terminal_run_id"] == run.run_id

        # A repeated failed notification stays terminal and does not append a
        # system revision/event before the explicit same-Run retry.
        assert await reconcile_canvas_bindings(
            scope,
            canvas_id=canvas.canvas_id,
            run_id=run.run_id,
            store=store,
        ) == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == failed_revision.revision_id

        run.status = "succeeded"
        run.output_version_id = output_reference["output_version_id"]
        run.output_asset_ids = (output["asset_id"],)
        success_events = await reconcile_canvas_bindings(
            scope,
            canvas_id=canvas.canvas_id,
            run_id=run.run_id,
            store=store,
        )
        assert len(success_events) == 1
        success_revision = await store.get_current_revision(scope, canvas.canvas_id)
        child = next(node for node in success_revision.graph.nodes if node.node_id == "cvn_branch_retry_child")
        assert child.status == "ready"
        assert child.current_output is not None
        assert child.current_output.source_id == output_reference["output_version_id"]
        assert child.candidates == ()
        assert not {"branch_terminal_status", "branch_terminal_run_id", "branch_terminal_run"}.intersection(child.payload)

        # The successful notification is idempotent after the marker is gone.
        assert await reconcile_canvas_bindings(
            scope,
            canvas_id=canvas.canvas_id,
            run_id=run.run_id,
            store=store,
        ) == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == success_revision.revision_id

    asyncio.run(scenario())


def test_branch_retry_rejects_parent_change_and_historical_run_after_regenerate() -> None:
    async def scenario() -> None:
        scope = _scope()
        source = _asset(scope, "ast_branch_retry_pin_source", "c" * 64)
        replacement = _asset(scope, "ast_branch_retry_pin_replacement", "d" * 64)
        old_output = _asset(scope, "ast_branch_retry_old_output", "e" * 64)
        new_output = _asset(scope, "ast_branch_retry_new_output", "f" * 64)
        old_run = SimpleNamespace(
            run_id="run_branch_retry_old",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status="failed",
            output_version_id=None,
            output_asset_ids=(),
        )
        new_run = SimpleNamespace(
            run_id="run_branch_retry_new",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status="queued",
            output_version_id=None,
            output_asset_ids=(),
        )
        output_references = {
            "outv_branch_retry_old": {
                "output_version_id": "outv_branch_retry_old",
                "asset_id": old_output["asset_id"],
                "run_id": old_run.run_id,
                "checksum": old_output["checksum"],
                "mime_type": "image/png",
                "media": "image",
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            },
            "outv_branch_retry_new": {
                "output_version_id": "outv_branch_retry_new",
                "asset_id": new_output["asset_id"],
                "run_id": new_run.run_id,
                "checksum": new_output["checksum"],
                "mime_type": "image/png",
                "media": "image",
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            },
        }
        assets = {item["asset_id"]: item for item in (source, replacement)}
        runs = {old_run.run_id: old_run, new_run.run_id: new_run}
        dispatch_runs = iter((old_run.run_id, new_run.run_id))

        async def resolve(_scope: ScopeContext, binding):
            if binding.source_type == "asset":
                return assets[binding.source_id]
            return output_references[binding.source_id]

        class RunStore:
            async def get_run(self, _scope: ScopeContext, run_id: str):
                return runs.get(run_id)

            async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
                return output_references.get(output_version_id)

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": next(dispatch_runs)}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Branch retry pin")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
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

        await apply(
            "add_node",
            {"node": {"node_id": "cvn_branch_retry_pin_source", "kind": "asset", "title": "Source"}},
            "branch-retry-pin-source-add",
        )
        await apply(
            "bind_existing_output",
            {
                "node_id": "cvn_branch_retry_pin_source",
                "binding": {"source_type": "asset", "source_id": source["asset_id"], "source_checksum": source["checksum"]},
            },
            "branch-retry-pin-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_branch_retry_pin_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_branch_retry_pin_model"},
                "branch_source": {"source_node_id": "cvn_branch_retry_pin_source", "operation": "variation"},
            },
            "branch-retry-pin-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_branch_retry_pin_child"}, "branch-retry-pin-child-generate")
        await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=old_run.run_id, store=store)
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        old_run.status = "succeeded"
        old_run.output_version_id = "outv_branch_retry_old"
        old_run.output_asset_ids = (old_output["asset_id"],)
        await apply(
            "bind_existing_output",
            {
                "node_id": "cvn_branch_retry_pin_source",
                "binding": {"source_type": "asset", "source_id": replacement["asset_id"], "source_checksum": replacement["checksum"]},
            },
            "branch-retry-pin-source-replace",
        )
        # The old Run has canonical output, but its branch input pin is stale.
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=old_run.run_id, store=store) == []
        failed_revision = await store.get_current_revision(scope, canvas.canvas_id)
        failed_child = next(node for node in failed_revision.graph.nodes if node.node_id == "cvn_branch_retry_pin_child")
        assert failed_child.status == "stale"
        assert failed_child.current_output is None

        await apply(
            "bind_existing_output",
            {
                "node_id": "cvn_branch_retry_pin_source",
                "binding": {"source_type": "asset", "source_id": source["asset_id"], "source_checksum": source["checksum"]},
            },
            "branch-retry-pin-source-restore",
        )
        await apply("regenerate_node", {"node_id": "cvn_branch_retry_pin_child"}, "branch-retry-pin-child-regenerate")
        regenerated = await store.get_current_revision(scope, canvas.canvas_id)
        regenerated_child = next(node for node in regenerated.graph.nodes if node.node_id == "cvn_branch_retry_pin_child")
        assert regenerated_child.status == "queued"
        assert regenerated_child.payload["run_id"] == new_run.run_id
        assert "branch_terminal_run_id" not in regenerated_child.payload

        # A historical completion cannot claim the latest generation after a
        # new action receipt has replaced the active linkage.
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=old_run.run_id, store=store) == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == regenerated.revision_id

        new_run.status = "succeeded"
        new_run.output_version_id = "outv_branch_retry_new"
        new_run.output_asset_ids = (new_output["asset_id"],)
        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=new_run.run_id, store=store)
        assert len(events) == 1
        current = await store.get_current_revision(scope, canvas.canvas_id)
        child = next(node for node in current.graph.nodes if node.node_id == "cvn_branch_retry_pin_child")
        assert child.status == "ready"
        assert child.current_output is not None and child.current_output.source_id == "outv_branch_retry_new"

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal_status", ["failed", "cancelled", "quarantined"])
def test_branch_terminal_status_restores_same_child_without_duplicate_revision(terminal_status: str) -> None:
    async def scenario() -> None:
        scope = _scope()
        source = _asset(scope, "ast_branch_terminal_source", "c" * 64)
        run = SimpleNamespace(
            run_id="run_branch_terminal_child",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status=terminal_status,
            output_version_id=None,
            output_asset_ids=(),
        )

        async def resolve(_scope: ScopeContext, binding):
            return source

        class RunStore:
            async def get_run(self, _scope: ScopeContext, run_id: str):
                return run if run_id == run.run_id else None

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": run.run_id}

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title=f"Branch {terminal_status}")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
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

        await apply("add_node", {"node": {"node_id": "cvn_branch_terminal_source", "kind": "asset", "title": "Source"}}, "branch-terminal-source-add")
        await apply(
            "bind_existing_output",
            {"node_id": "cvn_branch_terminal_source", "binding": {"source_type": "asset", "source_id": source["asset_id"], "source_checksum": source["checksum"]}},
            "branch-terminal-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_branch_terminal_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_branch_terminal_model"},
                "branch_source": {"source_node_id": "cvn_branch_terminal_source", "operation": "variation"},
            },
            "branch-terminal-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_branch_terminal_child"}, "branch-terminal-child-generate")
        before = await store.get_current_revision(scope, canvas.canvas_id)
        await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=store)
        after = await store.get_current_revision(scope, canvas.canvas_id)
        child = next(node for node in after.graph.nodes if node.node_id == "cvn_branch_terminal_child")
        assert child.node_id == "cvn_branch_terminal_child"
        assert child.status == "failed"
        assert child.payload["branch_terminal_status"] == terminal_status
        assert after.revision == before.revision + 1
        after_id = after.revision_id
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=store) == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == after_id

    asyncio.run(scenario())


def test_branch_reconcile_does_not_capture_parent_run_from_source_binding() -> None:
    async def scenario() -> None:
        scope = _scope()
        parent = _asset(scope, "ast_branch_parent_run_source", "d" * 64)
        child_asset = _asset(scope, "ast_branch_child_run_output", "e" * 64)
        parent_output = {
            "output_version_id": "outv_branch_parent_run_output",
            "asset_id": parent["asset_id"],
            "run_id": "run_branch_parent_run",
            "checksum": parent["checksum"],
            "mime_type": "image/png",
            "media": "image",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }
        child_output = {
            "output_version_id": "outv_branch_child_run_output",
            "asset_id": child_asset["asset_id"],
            "run_id": "run_branch_child_run",
            "checksum": child_asset["checksum"],
            "mime_type": "image/png",
            "media": "image",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }
        runs = {
            "run_branch_parent_run": SimpleNamespace(run_id="run_branch_parent_run", workspace_id=scope.workspace_id, project_id=scope.project_id, status="succeeded", output_version_id=parent_output["output_version_id"], output_asset_ids=(parent["asset_id"],)),
            "run_branch_child_run": SimpleNamespace(run_id="run_branch_child_run", workspace_id=scope.workspace_id, project_id=scope.project_id, status="succeeded", output_version_id=child_output["output_version_id"], output_asset_ids=(child_asset["asset_id"],)),
        }

        async def resolve(_scope: ScopeContext, binding, **_kwargs):
            if hasattr(binding, "source_type"):
                if binding.source_type == "output_version":
                    return parent_output if binding.source_id == parent_output["output_version_id"] else child_output
                return parent
            if getattr(binding, "node_id", None) == "cvn_parent_run_child":
                return child_output
            return child_output

        class RunStore:
            async def get_run(self, _scope: ScopeContext, run_id: str):
                return runs.get(run_id)

            async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
                return parent_output if output_version_id == parent_output["output_version_id"] else child_output

        async def dispatch(_scope, _node, **_kwargs):
            # The parent Run appears only in an immutable source envelope;
            # the child Run is a direct field of the known dispatch wrapper.
            return {
                "dispatch": {
                    "branch_source_binding": {"run_id": "run_branch_parent_run"},
                    "run_id": "run_branch_child_run",
                }
            }

        store = InMemoryCanvasStore(
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Parent run pin")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {"action_type": action_type, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload},
                )
            ).revision

        await apply("add_node", {"node": {"node_id": "cvn_branch_parent_run_source", "kind": "asset", "title": "Parent"}}, "branch-parent-run-add")
        await apply(
            "bind_existing_output",
            {"node_id": "cvn_branch_parent_run_source", "binding": {"source_type": "output_version", "source_id": parent_output["output_version_id"], "source_checksum": parent_output["checksum"]}},
            "branch-parent-run-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_parent_run_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_parent_run_model"},
                "branch_source": {"source_node_id": "cvn_branch_parent_run_source", "operation": "variation"},
            },
            "branch-parent-run-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_parent_run_child"}, "branch-parent-run-child-generate")

        before = await store.get_current_revision(scope, canvas.canvas_id)
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_branch_parent_run", store=store) == []
        assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == before.revision_id
        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id="run_branch_child_run", store=store)
        assert len(events) == 1
        child = next(node for node in (await store.get_current_revision(scope, canvas.canvas_id)).graph.nodes if node.node_id == "cvn_parent_run_child")
        assert child.current_output is not None and child.current_output.source_id == child_output["output_version_id"]

    asyncio.run(scenario())


def test_postgres_branch_reconcile_auto_adopts_and_replays_without_extra_rows() -> None:
    """Run the branch-specific reconciliation path through PG persistence."""

    async def scenario() -> None:
        from tests.canvas_contract.test_canvas_durability import (
            _DurableCanvasFactory,
            _DurableCanvasState,
        )

        scope = _scope()
        source = _asset(scope, "ast_pg_branch_reconcile_source", "f" * 64)
        output = _asset(scope, "ast_pg_branch_reconcile_output", "0" * 64)
        run = SimpleNamespace(
            run_id="run_pg_branch_reconcile_child",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status="failed",
            output_version_id=None,
            output_asset_ids=(),
        )
        output_reference = {
            "output_version_id": "outv_pg_branch_reconcile_child",
            "asset_id": output["asset_id"],
            "run_id": run.run_id,
            "checksum": output["checksum"],
            "mime_type": "image/png",
            "media": "image",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }

        async def resolve(_scope: ScopeContext, binding):
            return source if binding.source_id == source["asset_id"] else output_reference

        class RunStore:
            async def get_run(self, _scope: ScopeContext, run_id: str):
                return run if run_id == run.run_id else None

            async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
                return output_reference if output_version_id == run.output_version_id else None

        async def dispatch(_scope, _node, **_kwargs):
            return {"run_id": run.run_id}

        durable = _DurableCanvasState()
        store = PostgresCanvasStore(
            _DurableCanvasFactory(durable),
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="PG branch reconcile")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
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

        await apply("add_node", {"node": {"node_id": "cvn_pg_branch_source", "kind": "asset", "title": "Source"}}, "pg-branch-source-add")
        await apply(
            "bind_existing_output",
            {"node_id": "cvn_pg_branch_source", "binding": {"source_type": "asset", "source_id": source["asset_id"], "source_checksum": source["checksum"]}},
            "pg-branch-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_pg_branch_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_pg_branch_reconcile_model"},
                "branch_source": {"source_node_id": "cvn_pg_branch_source", "operation": "variation"},
            },
            "pg-branch-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_pg_branch_child"}, "pg-branch-child-generate")
        failed_events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=store)
        assert len(failed_events) == 1
        failed = await store.get_current_revision(scope, canvas.canvas_id)
        failed_child = next(node for node in failed.graph.nodes if node.node_id == "cvn_pg_branch_child")
        assert failed_child.status == "failed"
        assert failed_child.current_output is None

        run.status = "succeeded"
        run.output_version_id = "outv_pg_branch_reconcile_child"
        run.output_asset_ids = (output["asset_id"],)
        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=store)
        assert len(events) == 1

        restarted = PostgresCanvasStore(_DurableCanvasFactory(durable), source_resolver=resolve, run_store=RunStore())
        current = await restarted.get_current_revision(scope, canvas.canvas_id)
        child = next(node for node in current.graph.nodes if node.node_id == "cvn_pg_branch_child")
        assert child.status == "ready"
        assert child.current_output is not None and child.current_output.source_id == run.output_version_id
        assert child.candidates == ()
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=restarted) == []
        replayed = await restarted.get_current_revision(scope, canvas.canvas_id)
        assert replayed.revision_id == current.revision_id

    asyncio.run(scenario())


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_real_postgres_branch_reconcile_auto_adopts_same_child() -> None:
    """Exercise branch auto-adoption against migrated PostgreSQL Canvas rows."""

    from sqlalchemy import delete, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from generation_studio import models
    from generation_studio.canvas import PostgresCanvasStore
    from tests.canvas_contract.test_canvas_multi_reference_postgres import _writable_scope

    url = os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"]
    engine = create_async_engine(url)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()


        pytest.skip("dedicated PostgreSQL database has no writable project membership")

    canvas_ids: list[str] = []
    asset_ids = ["ast_real_branch_reconcile_source", "ast_real_branch_reconcile_output"]
    source_checksum = "1" * 64
    output_checksum = "2" * 64
    run = SimpleNamespace(
        run_id="run_real_branch_reconcile_child",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        status="succeeded",
        output_version_id="outv_real_branch_reconcile_child",
        output_asset_ids=(asset_ids[1],),
    )
    output_reference = {
        "output_version_id": run.output_version_id,
        "asset_id": asset_ids[1],
        "run_id": run.run_id,
        "checksum": output_checksum,
        "mime_type": "image/png",
        "media": "image",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }

    async def resolve(current_scope: ScopeContext, binding):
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
            "media": "image",
            "state": row.state,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "width": row.width,
            "height": row.height,
        }

    class RunStore:
        async def get_run(self, _scope: ScopeContext, run_id: str):
            return run if run_id == run.run_id else None

        async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
            return output_reference if output_version_id == run.output_version_id else None

    async def dispatch(_scope, _node, **_kwargs):
        return {"run_id": run.run_id}

    try:
        async with factory() as session:
            for asset_id, checksum in zip(asset_ids, (source_checksum, output_checksum), strict=True):
                session.add(
                    models.Asset(
                        id=asset_id,
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id,
                        checksum=checksum,
                        mime_type="image/png",
                        byte_size=1,
                        width=64,
                        height=64,
                        storage_key=asset_id,
                        state="ready",
                        source="upload",
                        metadata_json={},
                        provenance_json={},
                    )
                )
            await session.commit()

        store = PostgresCanvasStore(
            factory,
            source_resolver=resolve,
            run_store=RunStore(),
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
        )
        canvas = await store.create_canvas(scope, title="Real PG branch reconcile")
        canvas_ids.append(canvas.canvas_id)
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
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

        await apply("add_node", {"node": {"node_id": "cvn_real_branch_source", "kind": "asset", "title": "Source"}}, "real-branch-source-add")
        await apply(
            "bind_existing_output",
            {"node_id": "cvn_real_branch_source", "binding": {"source_type": "asset", "source_id": asset_ids[0], "source_checksum": source_checksum}},
            "real-branch-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_real_branch_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_real_branch_reconcile_model"},
                "branch_source": {"source_node_id": "cvn_real_branch_source", "operation": "variation"},
            },
            "real-branch-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_real_branch_child"}, "real-branch-child-generate")
        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=store)
        assert len(events) == 1

        restarted = PostgresCanvasStore(factory, source_resolver=resolve, run_store=RunStore())
        current = await restarted.get_current_revision(scope, canvas.canvas_id)
        child = next(node for node in current.graph.nodes if node.node_id == "cvn_real_branch_child")
        assert child.status == "ready"
        assert child.current_output is not None
        assert child.current_output.source_id == run.output_version_id
        assert child.current_output.source_checksum == output_checksum
        assert child.candidates == ()
        current_id = current.revision_id
        assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=restarted) == []
        assert (await restarted.get_current_revision(scope, canvas.canvas_id)).revision_id == current_id
    finally:
        async with factory() as session:
            if canvas_ids:
                await session.execute(
                    delete(models.Canvas).where(
                        models.Canvas.id.in_(canvas_ids),
                        models.Canvas.workspace_id == scope.workspace_id,
                        models.Canvas.project_id == scope.project_id,
                    )
                )
            await session.execute(
                delete(models.Asset).where(
                    models.Asset.id.in_(asset_ids),
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                )
            )
            await session.commit()
        await engine.dispose()


def test_branch_dispatch_receipt_skips_source_binding_and_rejects_ambiguity() -> None:
    child = "run_branch_parser_child"
    parent = "run_branch_parser_parent"
    assert _branch_dispatch_linkage(
        {
            "dispatch": {
                "branch_source_binding": {"run_id": parent},
                "run_id": child,
            }
        }
    ) == {"run_id": child}
    assert _branch_dispatch_linkage({"dispatch": {"branch_source_binding": {"run_id": parent}}}) == {}
    assert _branch_dispatch_linkage(
        {"dispatch": {"run_id": child}, "result": {"run_id": "run_branch_parser_other"}}
    ) is None
    assert _branch_dispatch_linkage({"run_id": "not-a-run", "dispatch": {"run_id": child}}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("media", "mime_type"),
    (("video", "video/mp4"), (None, "image/png"), ("image", None)),
)
async def test_image_branch_reconcile_requires_explicit_matching_output_media(media: str | None, mime_type: str | None) -> None:
    scope = _scope()
    output = {
        "output_version_id": "outv_branch_media_check",
        "asset_id": "ast_branch_media_check",
        "run_id": "run_branch_media_check",
        "checksum": "a" * 64,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }
    if media is not None:
        output["media"] = media
    if mime_type is not None:
        output["mime_type"] = mime_type

    class RunStore:
        async def resolve_output_version_reference(self, _scope: ScopeContext, _output_version_id: str, **_kwargs):
            return output

    store = InMemoryCanvasStore(run_store=RunStore())
    node = CanvasNode(
        node_id="cvn_branch_media_check",
        kind="image",
        title="Image branch",
        payload={"branch_operation": "variation"},
    )
    binding = CanvasSourceBinding(
        source_type="output_version",
        source_id="outv_branch_media_check",
        source_checksum="a" * 64,
        run_id="run_branch_media_check",
        asset_id="ast_branch_media_check",
        output_version_id="outv_branch_media_check",
    )
    assert not await _validate_branch_output_media(store, scope, node, binding)
