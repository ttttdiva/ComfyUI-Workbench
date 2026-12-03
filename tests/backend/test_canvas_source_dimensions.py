from __future__ import annotations

import io

import pytest
from PIL import Image

from apps.api.main import _probe_canvas_source_dimensions, create_app
from generation_studio.canvas import CanvasSourceBinding, InMemoryCanvasStore
from generation_studio.domain import AssetMetadata, MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_canvas_probe",
        session_id="ses_canvas_probe",
        workspace_id="wsp_canvas_probe",
        project_id="prj_canvas_probe",
        role=MembershipRole.OWNER,
    )


def _png(size: tuple[int, int], color: tuple[int, int, int, int] = (255, 255, 255, 255)) -> bytes:
    output = io.BytesIO()
    with Image.new("RGBA", size, color) as image:
        image.save(output, format="PNG")
    return output.getvalue()


@pytest.mark.asyncio
async def test_canvas_inpaint_branch_probes_missing_asset_dimensions_from_cas(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    records: dict[str, str] = {}
    metadata_rows: list[AssetMetadata] = []

    for asset_id, data in (
        ("ast_canvas_probe_source", _png((1024, 1024))),
        ("ast_canvas_probe_mask", _png((1024, 1024), (0, 0, 0, 255))),
    ):
        cas = storage.ingest(data, mime_type="image/png", asset_id=asset_id)
        metadata = AssetMetadata(
            asset_id=asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            checksum=cas.checksum,
            mime_type=cas.mime_type,
            byte_size=cas.byte_size,
            width=None,
            height=None,
            storage_key=cas.storage_key,
        )
        await queue.create_asset(scope, metadata)
        metadata_rows.append(metadata)
        records[asset_id] = cas.checksum

    app = create_app(
        scope=scope,
        queue=queue,
        storage=storage,
        canvas_store=InMemoryCanvasStore(),
    )
    # The fake Core projection mirrors the production resolver's public
    # Asset shape.  Its dimensions remain absent so this test exercises the
    # checksum-bound CAS fallback rather than a prefilled metadata path.
    for metadata in metadata_rows:
        app.state.studio.core_store.register_asset(metadata.model_dump(mode="python"))

    store = app.state.studio.canvas_store
    source_checksum = records["ast_canvas_probe_source"]
    mask_checksum = records["ast_canvas_probe_mask"]
    binding = CanvasSourceBinding(
        source_type="asset",
        source_id="ast_canvas_probe_source",
        source_checksum=source_checksum,
        asset_id="ast_canvas_probe_source",
    )

    resolved = await store.source_resolver(scope, binding, include_dimensions=True)
    assert resolved["width"] == 1024
    assert resolved["height"] == 1024
    # Generic source hydration keeps its historical projection and does not
    # require dimensions when a branch is not being validated.
    generic = await store.source_resolver(scope, binding)
    assert "width" not in generic
    assert "height" not in generic

    canvas = await store.create_canvas(scope, title="CAS dimension probe")
    revision = await store.get_current_revision(scope, canvas.canvas_id)
    added = await store.execute_action(
        scope,
        canvas.canvas_id,
        {
            "action_type": "add_node",
            "expected_revision_checksum": revision.checksum,
            "idempotency_key": "canvas-probe-source-add",
            "payload": {
                "node": {
                    "node_id": "cvn_canvas_probe_source",
                    "kind": "image",
                    "title": "Source",
                }
            },
        },
    )
    bound = await store.execute_action(
        scope,
        canvas.canvas_id,
        {
            "action_type": "bind_existing_output",
            "expected_revision_checksum": added.revision.checksum,
            "idempotency_key": "canvas-probe-source-bind",
            "payload": {
                "node_id": "cvn_canvas_probe_source",
                "binding": {
                    "source_type": "asset",
                    "source_id": "ast_canvas_probe_source",
                },
            },
        },
    )
    result = await store.execute_action(
        scope,
        canvas.canvas_id,
        {
            "action_type": "add_node",
            "expected_revision_checksum": bound.revision.checksum,
            "idempotency_key": "canvas-probe-inpaint-add",
            "payload": {
                "node": {
                    "node_id": "cvn_canvas_probe_child",
                    "kind": "image",
                    "title": "Inpaint",
                    "execution": {
                        "kind": "image",
                        "model_id": "ims_canvas_probe_model",
                    },
                },
                "branch_source": {
                    "source_node_id": "cvn_canvas_probe_source",
                    "operation": "inpaint",
                    "mask_asset_id": "ast_canvas_probe_mask",
                },
            },
        },
    )
    child = next(node for node in result.revision.graph.nodes if node.node_id == "cvn_canvas_probe_child")
    assert child.payload["branch_mask_checksum"] == mask_checksum
    assert result.revision.graph.edges[0].relation == "edit_input"


def test_canvas_source_probe_enforces_checksum_mime_and_raster_bounds(tmp_path) -> None:
    storage = CasStorage(tmp_path)
    cas = storage.ingest(_png((32, 16)), mime_type="image/png", asset_id="ast_canvas_probe_safety")

    assert _probe_canvas_source_dimensions(
        storage,
        storage_key=cas.storage_key,
        checksum=cas.checksum,
        mime_type="image/png",
    ) == (32, 16)

    with pytest.raises(ValueError, match="checksum|storage key"):
        _probe_canvas_source_dimensions(
            storage,
            storage_key=cas.storage_key,
            checksum="a" * 64,
            mime_type="image/png",
        )
    with pytest.raises(ValueError, match="MIME"):
        _probe_canvas_source_dimensions(
            storage,
            storage_key=cas.storage_key,
            checksum=cas.checksum,
            mime_type="image/jpeg",
        )

    oversized = storage.ingest(_png((8193, 1)), mime_type="image/png", asset_id="ast_canvas_probe_oversized")
    with pytest.raises(ValueError, match="safety limit"):
        _probe_canvas_source_dimensions(
            storage,
            storage_key=oversized.storage_key,
            checksum=oversized.checksum,
            mime_type="image/png",
        )
