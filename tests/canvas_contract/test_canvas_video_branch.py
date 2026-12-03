"""Canvas -> Video I2VA branch domain contracts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from generation_studio.canvas import (
    CanvasError,
    CanvasExecutionDispatcher,
    CanvasRevisionConflict,
    InMemoryCanvasStore,
    reconcile_canvas_bindings,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.video import VideoJob

CHECKSUM = "a" * 64


def _scope(*, project_id: str = "prj_video_branch") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_video_branch",
        session_id="ses_video_branch",
        workspace_id="wsp_video_branch",
        project_id=project_id,
        role=MembershipRole.OWNER,
    )


def _media(scope: ScopeContext, asset_id: str, *, checksum: str = CHECKSUM, project_id: str | None = None) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "checksum": checksum,
        "mime_type": "image/png",
        "state": "ready",
        "width": 640,
        "height": 480,
        "workspace_id": scope.workspace_id,
        "project_id": project_id if project_id is not None else scope.project_id,
    }


async def _add_source(
    store: InMemoryCanvasStore,
    scope: ScopeContext,
    *,
    canvas_id: str,
    node_id: str,
    kind: str,
    asset_id: str,
) -> Any:
    current = await store.get_current_revision(scope, canvas_id)
    added = await store.execute_action(
        scope,
        canvas_id,
        {
            "action_type": "add_node",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": f"{node_id}-add",
            "payload": {"node": {"node_id": node_id, "kind": kind, "title": "Source"}},
        },
    )
    bound = await store.execute_action(
        scope,
        canvas_id,
        {
            "action_type": "bind_existing_output",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": f"{node_id}-bind",
            "payload": {
                "node_id": node_id,
                "binding": {"source_type": "asset", "source_id": asset_id},
            },
        },
    )
    return bound.revision


async def _add_video_child(
    store: InMemoryCanvasStore,
    scope: ScopeContext,
    *,
    canvas_id: str,
    expected_checksum: str,
    source_node_id: str,
    node_id: str = "cvn_video_branch_child",
    selector_id: str = "wsl_video_branch_selector",
    mask_asset_id: str | None = None,
    key: str = "video-branch-child-add",
) -> Any:
    branch: dict[str, Any] = {"source_node_id": source_node_id, "operation": "video_i2va"}
    if mask_asset_id is not None:
        branch["mask_asset_id"] = mask_asset_id
    result = await store.execute_action(
        scope,
        canvas_id,
        {
            "action_type": "add_node",
            "expected_revision_checksum": expected_checksum,
            "idempotency_key": key,
            "payload": {
                "node": {
                    "node_id": node_id,
                    "kind": "video",
                    "title": "Video child",
                    "instruction": "Animate the source gently",
                    "execution": {"kind": "video", "workflow_selector_id": selector_id},
                },
                "branch_source": branch,
            },
        },
    )
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ("image", "asset"))
async def test_video_branch_add_pins_canonical_source_in_one_revision(source_kind: str) -> None:
    scope = _scope()
    records = {"ast_video_branch_source": _media(scope, "ast_video_branch_source")}

    async def resolve(_scope: ScopeContext, binding: Any) -> dict[str, Any]:
        return records[binding.source_id]

    store = InMemoryCanvasStore(source_resolver=resolve)
    canvas = await store.create_canvas(scope, title="Canvas video branch")
    revision = await _add_source(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        node_id="cvn_video_branch_source",
        kind=source_kind,
        asset_id="ast_video_branch_source",
    )
    parent_before = next(node for node in revision.graph.nodes if node.node_id == "cvn_video_branch_source")

    result = await _add_video_child(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        expected_checksum=revision.checksum,
        source_node_id=parent_before.node_id,
    )

    assert result.revision.revision == revision.revision + 1
    assert len(result.revision.graph.edges) == 1
    parent, child = result.revision.graph.nodes
    assert parent == parent_before
    assert child.kind == "video"
    assert child.execution is not None
    assert child.execution.kind == "video"
    assert child.execution.workflow_selector_id == "wsl_video_branch_selector"
    assert child.payload["branch_operation"] == "video_i2va"
    assert child.payload["branch_source_node_id"] == parent.node_id
    assert child.payload["branch_source_binding"]["source_id"] == "ast_video_branch_source"
    assert child.payload["branch_source_binding"]["source_checksum"] == CHECKSUM
    assert child.payload["branch_source_lineage"]["bound_asset_id"] == "ast_video_branch_source"
    assert child.payload["h3_mode"] == "I2VA"
    assert "image_semantics" not in child.payload
    assert "input_asset_ids" not in child.payload
    edge = result.revision.graph.edges[0]
    assert edge.relation == "edit_input"
    assert edge.source_node_id == parent.node_id
    assert edge.target_node_id == child.node_id
    assert edge.bound_source_type == "asset"
    assert edge.bound_source_id == "ast_video_branch_source"
    assert edge.bound_source_checksum == CHECKSUM

    tampered_child = child.model_copy(update={"payload": {**child.payload, "h3_mode": "T2VA"}})
    with pytest.raises(CanvasError, match="I2VA"):
        await store._validate_generation_branch(
            scope,
            tampered_child,
            list(result.revision.graph.nodes),
            list(result.revision.graph.edges),
        )


@pytest.mark.asyncio
async def test_video_branch_dispatch_calls_only_explicit_video_lifecycle() -> None:
    scope = _scope()
    records = {"ast_video_dispatch_source": _media(scope, "ast_video_dispatch_source")}
    calls: list[dict[str, Any]] = []

    async def resolve(_scope: ScopeContext, binding: Any) -> dict[str, Any]:
        return records[binding.source_id]

    class VideoStore:
        async def generate_canvas_branch(self, current_scope: ScopeContext, node: Any, *, payload: dict[str, Any]) -> dict[str, str]:
            calls.append({"scope": current_scope, "node": node, "payload": payload})
            return {"run_id": "run_video_dispatch_child", "job_id": "vjob_video_dispatch"}

        async def generate_node(self, *_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("generic video dispatch must not be used")

    store = InMemoryCanvasStore(
        source_resolver=resolve,
        dispatcher=CanvasExecutionDispatcher(video_store=VideoStore()),
    )
    canvas = await store.create_canvas(scope, title="Canvas video dispatch")
    revision = await _add_source(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        node_id="cvn_video_dispatch_source",
        kind="asset",
        asset_id="ast_video_dispatch_source",
    )
    added = await _add_video_child(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        expected_checksum=revision.checksum,
        source_node_id="cvn_video_dispatch_source",
        node_id="cvn_video_dispatch_child",
        key="video-dispatch-child-add",
    )
    generated = await store.execute_action(
        scope,
        canvas.canvas_id,
        {
            "action_type": "generate_node",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": "video-dispatch-child-generate",
            "payload": {
                "node_id": "cvn_video_dispatch_child",
                "request": "A slow camera move",
                "generation_settings": {"duration_ms": 5000, "fps": 24, "codec": "h264"},
            },
        },
    )

    assert len(calls) == 1
    dispatch = calls[0]
    assert dispatch["scope"] == scope
    assert dispatch["node"].node_id == "cvn_video_dispatch_child"
    assert dispatch["payload"]["request"] == "A slow camera move"
    assert dispatch["payload"]["generation_settings"] == {"duration_ms": 5000, "fps": 24, "codec": "h264"}
    assert dispatch["payload"]["branch_operation"] == "video_i2va"
    assert dispatch["payload"]["branch_source_binding"]["source_id"] == "ast_video_dispatch_source"
    assert dispatch["payload"]["branch_source_lineage"]["bound_source_checksum"] == CHECKSUM
    assert "input_asset_ids" not in dispatch["payload"]
    assert "image_semantics" not in dispatch["payload"]
    child = next(node for node in generated.revision.graph.nodes if node.node_id == "cvn_video_dispatch_child")
    assert child.status == "queued"
    assert child.payload["run_id"] == "run_video_dispatch_child"

    replay = await store.execute_action(
        scope,
        canvas.canvas_id,
        {
            "action_type": "generate_node",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": "video-dispatch-child-generate",
            "payload": {
                "node_id": "cvn_video_dispatch_child",
                "request": "A slow camera move",
                "generation_settings": {"duration_ms": 5000, "fps": 24, "codec": "h264"},
            },
        },
    )
    assert replay.revision.revision_id == generated.revision.revision_id
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_video_branch_projects_full_video_job_to_safe_canvas_receipt() -> None:
    scope = _scope()
    records = {"ast_video_job_receipt_source": _media(scope, "ast_video_job_receipt_source")}
    run_id = "run_video_job_receipt"
    video_job_id = "vjob_video_job_receipt"

    async def resolve(_scope: ScopeContext, binding: Any) -> dict[str, Any]:
        return records[binding.source_id]

    class VideoStore:
        async def generate_canvas_branch(self, current_scope: ScopeContext, node: Any, *, payload: dict[str, Any]) -> VideoJob:
            return VideoJob(
                video_job_id=video_job_id,
                video_plan_id="vpl_video_job_receipt",
                video_application_id="vapp_video_job_receipt",
                run_id=run_id,
                workspace_id=current_scope.workspace_id,
                project_id=current_scope.project_id or "",
            )

    store = InMemoryCanvasStore(
        source_resolver=resolve,
        dispatcher=CanvasExecutionDispatcher(video_store=VideoStore()),
    )
    canvas = await store.create_canvas(scope, title="Canvas VideoJob receipt")
    revision = await _add_source(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        node_id="cvn_video_job_receipt_source",
        kind="asset",
        asset_id="ast_video_job_receipt_source",
    )
    added = await _add_video_child(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        expected_checksum=revision.checksum,
        source_node_id="cvn_video_job_receipt_source",
        node_id="cvn_video_job_receipt_child",
        key="video-job-receipt-child-add",
    )

    request = {
        "action_type": "generate_node",
        "expected_revision_checksum": added.revision.checksum,
        "idempotency_key": "video-job-receipt-generate",
        "payload": {"node_id": "cvn_video_job_receipt_child", "request": "Animate"},
    }
    generated = await store.execute_action(scope, canvas.canvas_id, request)
    assert generated.action.result_json == {"dispatch": {"run_id": run_id, "job_id": video_job_id}}
    child = next(node for node in generated.revision.graph.nodes if node.node_id == "cvn_video_job_receipt_child")
    assert child.payload["run_id"] == run_id
    assert child.payload["job_id"] == video_job_id

    replay = await store.execute_action(scope, canvas.canvas_id, request)
    assert replay.action.action_id == generated.action.action_id
    assert replay.action.result_json == generated.action.result_json


@pytest.mark.asyncio
async def test_video_branch_rejects_mask_and_server_owned_generate_inputs_without_side_effect() -> None:
    scope = _scope()
    records = {"ast_video_authority_source": _media(scope, "ast_video_authority_source")}

    async def resolve(_scope: ScopeContext, binding: Any) -> dict[str, Any]:
        return records[binding.source_id]

    store = InMemoryCanvasStore(source_resolver=resolve)
    canvas = await store.create_canvas(scope, title="Canvas video authority")
    revision = await _add_source(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        node_id="cvn_video_authority_source",
        kind="asset",
        asset_id="ast_video_authority_source",
    )
    before_history = len(await store.history(scope, canvas.canvas_id))
    with pytest.raises(ValueError, match="mask_asset_id"):
        await _add_video_child(
            store,
            scope,
            canvas_id=canvas.canvas_id,
            expected_checksum=revision.checksum,
            source_node_id="cvn_video_authority_source",
            node_id="cvn_video_mask_child",
            key="video-mask-child-add",
            mask_asset_id="ast_video_mask_asset",
        )
    assert len(await store.history(scope, canvas.canvas_id)) == before_history

    added = await _add_video_child(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        expected_checksum=revision.checksum,
        source_node_id="cvn_video_authority_source",
        node_id="cvn_video_authority_child",
        key="video-authority-child-add",
    )
    with pytest.raises(ValueError, match="server-issued"):
        await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "video-authority-generate",
                "payload": {
                    "node_id": "cvn_video_authority_child",
                    "branch_source_binding": {"source_type": "asset", "source_id": "ast_foreign_source", "source_checksum": CHECKSUM},
                },
            },
        )
    assert len(await store.history(scope, canvas.canvas_id)) == before_history + 1


@pytest.mark.asyncio
async def test_video_branch_source_checksum_is_rechecked_before_generate() -> None:
    scope = _scope()
    records = {"ast_video_stale_source": _media(scope, "ast_video_stale_source")}

    async def resolve(_scope: ScopeContext, binding: Any) -> dict[str, Any]:
        return records[binding.source_id]

    class VideoStore:
        async def generate_canvas_branch(self, *_args: Any, **_kwargs: Any) -> dict[str, str]:
            raise AssertionError("stale source must fail before dispatch")

    store = InMemoryCanvasStore(
        source_resolver=resolve,
        dispatcher=CanvasExecutionDispatcher(video_store=VideoStore()),
    )
    canvas = await store.create_canvas(scope, title="Canvas stale video source")
    revision = await _add_source(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        node_id="cvn_video_stale_source",
        kind="image",
        asset_id="ast_video_stale_source",
    )
    added = await _add_video_child(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        expected_checksum=revision.checksum,
        source_node_id="cvn_video_stale_source",
        node_id="cvn_video_stale_child",
        key="video-stale-child-add",
    )
    records["ast_video_stale_source"] = _media(scope, "ast_video_stale_source", checksum="b" * 64)
    with pytest.raises(CanvasRevisionConflict, match="checksum"):
        await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "video-stale-child-generate",
                "payload": {"node_id": "cvn_video_stale_child", "request": "Animate"},
            },
        )
    current = await store.get_current_revision(scope, canvas.canvas_id)
    assert current.revision_id == added.revision.revision_id


@pytest.mark.asyncio
async def test_video_branch_reconcile_auto_adopts_once_and_ignores_parent_run() -> None:
    scope = _scope()
    source_asset = _media(scope, "ast_video_reconcile_source", checksum="c" * 64)
    output_asset = _media(scope, "ast_video_reconcile_output", checksum="d" * 64)
    output_asset.update({"mime_type": "video/mp4", "media": "video"})
    records = {source_asset["asset_id"]: source_asset, output_asset["asset_id"]: output_asset}
    output_version = "outv_video_reconcile_output"
    runs = {
        "run_video_reconcile_parent": SimpleNamespace(
            run_id="run_video_reconcile_parent",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status="succeeded",
            output_version_id="outv_video_reconcile_parent",
            output_asset_ids=(source_asset["asset_id"],),
        ),
        "run_video_reconcile_child": SimpleNamespace(
            run_id="run_video_reconcile_child",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            status="succeeded",
            output_version_id=output_version,
            output_asset_ids=(output_asset["asset_id"],),
        ),
    }

    async def resolve(_scope: ScopeContext, binding: Any) -> dict[str, Any]:
        return records[binding.source_id]

    class RunStore:
        async def get_run(self, _scope: ScopeContext, run_id: str) -> Any:
            return runs.get(run_id)

        async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs: Any) -> dict[str, Any] | None:
            if output_version_id != output_version:
                return None
            return {
                "output_version_id": output_version,
                "run_id": "run_video_reconcile_child",
                "asset_id": output_asset["asset_id"],
                "checksum": output_asset["checksum"],
                "mime_type": "video/mp4",
                "media": "video",
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            }

    class VideoStore:
        async def generate_canvas_branch(self, *_args: Any, **_kwargs: Any) -> dict[str, str]:
            return {"run_id": "run_video_reconcile_child", "job_id": "vjob_video_reconcile"}

    store = InMemoryCanvasStore(
        source_resolver=resolve,
        run_store=RunStore(),
        dispatcher=CanvasExecutionDispatcher(video_store=VideoStore(), run_store=RunStore()),
    )
    canvas = await store.create_canvas(scope, title="Canvas video reconcile")
    revision = await _add_source(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        node_id="cvn_video_reconcile_source",
        kind="asset",
        asset_id=source_asset["asset_id"],
    )
    added = await _add_video_child(
        store,
        scope,
        canvas_id=canvas.canvas_id,
        expected_checksum=revision.checksum,
        source_node_id="cvn_video_reconcile_source",
        node_id="cvn_video_reconcile_child",
        key="video-reconcile-child-add",
    )
    generated = await store.execute_action(
        scope,
        canvas.canvas_id,
        {
            "action_type": "generate_node",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": "video-reconcile-child-generate",
            "payload": {"node_id": "cvn_video_reconcile_child", "request": "Animate"},
        },
    )
    child_before = next(node for node in generated.revision.graph.nodes if node.node_id == "cvn_video_reconcile_child")
    parent_run_events = await reconcile_canvas_bindings(
        scope,
        canvas_id=canvas.canvas_id,
        run_id="run_video_reconcile_parent",
        store=store,
    )
    assert parent_run_events == []
    events = await reconcile_canvas_bindings(
        scope,
        canvas_id=canvas.canvas_id,
        run_id="run_video_reconcile_child",
        store=store,
    )
    assert len(events) == 1
    reconciled = await store.get_current_revision(scope, canvas.canvas_id)
    child = next(node for node in reconciled.graph.nodes if node.node_id == "cvn_video_reconcile_child")
    assert child.node_id == child_before.node_id
    assert child.status == "ready"
    assert child.current_output is not None
    assert child.current_output.source_type == "output_version"
    assert child.current_output.source_id == output_version
    assert child.current_output.run_id == "run_video_reconcile_child"
    assert await reconcile_canvas_bindings(
        scope,
        canvas_id=canvas.canvas_id,
        run_id="run_video_reconcile_child",
        store=store,
    ) == []
    assert len(await store.history(scope, canvas.canvas_id)) == generated.revision.revision + 1
