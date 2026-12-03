from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import create_app
from generation_studio.canvas import (
    CanvasExecutionDispatcher,
    InMemoryCanvasStore,
    reconcile_canvas_bindings,
)
from generation_studio.canvas_media import resolve_canvas_image_source
from generation_studio.domain import AssetMetadata, MembershipRole, ScopeContext
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_runtime_reconcile",
        session_id="ses_runtime_reconcile",
        workspace_id="wsp_runtime_reconcile",
        project_id="prj_runtime_reconcile",
        role=MembershipRole.WORKER,
    )


def _png(size: tuple[int, int], color: tuple[int, int, int, int]) -> bytes:
    output = io.BytesIO()
    with Image.new("RGBA", size, color) as image:
        image.save(output, format="PNG")
    return output.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("inpaint", "region_edit"))
async def test_inpaint_reconcile_uses_cas_dimensions_when_asset_rows_are_missing(tmp_path, operation) -> None:
    """A worker-style RunStore with NULL dimensions still recovers a branch.

    Older upload rows legitimately omit width/height.  The branch validator
    must keep its strict dimension witness and obtain it from the same
    checksum-bound CAS object that the API uses.
    """

    scope = _scope()
    storage = CasStorage(tmp_path)
    source_id = "ast_runtime_reconcile_source"
    mask_id = "ast_runtime_reconcile_mask"
    output_id = "ast_runtime_reconcile_output"
    output_version_id = "outv_runtime_reconcile_output"
    run_id = "run_runtime_reconcile_child"
    source_cas = storage.ingest(
        _png((64, 64), (255, 255, 255, 255)),
        mime_type="image/png",
        asset_id=source_id,
    )
    mask_cas = storage.ingest(
        _png((64, 64), (0, 0, 0, 255)),
        mime_type="image/png",
        asset_id=mask_id,
    )
    output_cas = storage.ingest(
        _png((64, 64), (128, 128, 128, 255)),
        mime_type="image/png",
        asset_id=output_id,
    )

    # Mirror the production PostgreSQL metadata shape: the rows are scoped,
    # ready images with canonical storage keys, but dimensions are absent.
    metadata = {
        item.asset_id: AssetMetadata(
            asset_id=item.asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            checksum=item.checksum,
            mime_type=item.mime_type,
            byte_size=item.byte_size,
            width=None,
            height=None,
            storage_key=item.storage_key,
        )
        for item in (source_cas, mask_cas, output_cas)
    }
    output_reference = {
        "output_version_id": output_version_id,
        "asset_id": output_id,
        "run_id": run_id,
        "checksum": output_cas.checksum,
        "mime_type": "image/png",
        "media": "image",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }
    run = SimpleNamespace(
        run_id=run_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        status="succeeded",
        output_version_id=output_version_id,
        output_asset_ids=(output_id,),
    )

    class RunStore:
        async def get_run(self, _scope: ScopeContext, requested_run_id: str):
            return run if requested_run_id == run_id else None

        async def resolve_asset_metadata(self, _scope: ScopeContext, asset_id: str):
            return metadata.get(asset_id)

        async def resolve_output_version_reference(self, _scope: ScopeContext, requested_output_version_id: str, **_kwargs):
            return output_reference if requested_output_version_id == output_version_id else None

    run_store = RunStore()

    async def source_resolver(current_scope: ScopeContext, binding, *, include_dimensions: bool = False):
        return await resolve_canvas_image_source(
            current_scope,
            binding,
            run_store=run_store,
            storage=storage,
            include_dimensions=include_dimensions,
        )

    async def dispatch(_scope: ScopeContext, _node, **_kwargs):
        return {"run_id": run_id}

    store = InMemoryCanvasStore(
        source_resolver=source_resolver,
        run_store=run_store,
        dispatcher=CanvasExecutionDispatcher(
            run_store=run_store,
            image_dispatcher=dispatch,
        ),
    )
    canvas = await store.create_canvas(scope, title="Runtime branch reconcile")
    revision = await store.get_current_revision(scope, canvas.canvas_id)

    async def apply(action_type: str, payload: dict[str, object], key: str):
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

    await apply(
        "add_node",
        {"node": {"node_id": "cvn_runtime_reconcile_source", "kind": "asset", "title": "Source"}},
        "runtime-reconcile-source-add",
    )
    await apply(
        "bind_existing_output",
        {
            "node_id": "cvn_runtime_reconcile_source",
            "binding": {"source_type": "asset", "source_id": source_id},
        },
        "runtime-reconcile-source-bind",
    )
    await apply(
        "add_node",
        {
            "node_id": "cvn_runtime_reconcile_child",
            "kind": "image",
            "title": "Inpaint",
            "execution": {"kind": "image", "model_id": "ims_runtime_reconcile_model"},
            "branch_source": {
                "source_node_id": "cvn_runtime_reconcile_source",
                "operation": operation,
                **({"mask_asset_id": mask_id} if operation == "inpaint" else {
                    "region_plan": {
                        "schema_version": 1, "kind": "edit", "target_aspect_ratio": "1:1",
                        "regions": [{
                            "region_id": "subject_1", "operation": "replace", "description": "灰色の対象",
                            "source_box": {"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                            "target_box": {"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                        }],
                    },
                }),
            },
        },
        "runtime-reconcile-child-add",
    )
    generated = await apply(
        "generate_node",
        {"node_id": "cvn_runtime_reconcile_child"},
        "runtime-reconcile-child-generate",
    )
    child_before = next(node for node in generated.revision.graph.nodes if node.node_id == "cvn_runtime_reconcile_child")
    assert child_before.status == "queued"
    assert child_before.current_output is None

    # A fresh detail GET is the recovery trigger used when the worker lost
    # its immediate projection hook after a successful Run commit.
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        response = client.get(f"/api/v1/canvases/{canvas.canvas_id}")
        assert response.status_code == 200
        current = await store.get_current_revision(scope, canvas.canvas_id)
        public_node = next(
            node
            for node in response.json()["revision"]["graph"]["nodes"]
            if node["node_id"] == "cvn_runtime_reconcile_child"
        )
        assert public_node["status"] == "ready"
        assert public_node["current_output"]["source_id"] == output_version_id

    child = next(node for node in current.graph.nodes if node.node_id == "cvn_runtime_reconcile_child")
    assert child.status == "ready"
    assert child.current_output is not None
    assert child.current_output.source_id == output_version_id
    assert child.current_output.asset_id == output_id
    assert child.current_output.run_id == run_id
    assert child.candidates == ()

    # Recovery remains idempotent after the first projection revision.
    revision_id = current.revision_id
    assert await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run_id, store=store) == []
    assert (await store.get_current_revision(scope, canvas.canvas_id)).revision_id == revision_id
