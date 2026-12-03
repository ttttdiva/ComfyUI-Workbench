from __future__ import annotations

from types import SimpleNamespace

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter
from generation_studio.domain import AssetMetadata, MembershipRole, ScopeContext, opaque_id
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )


@pytest.mark.asyncio
async def test_anima_reference_asset_is_scoped_and_staged_as_safe_comfy_name(tmp_path) -> None:
    scope = _scope()
    storage = CasStorage(tmp_path)
    cas = storage.ingest(b"fake-png", mime_type="image/png")
    metadata = AssetMetadata(
        asset_id=cas.asset_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        checksum=cas.checksum,
        mime_type="image/png",
        byte_size=cas.byte_size,
        storage_key=cas.storage_key,
    )

    class Store:
        async def resolve_asset_metadata(self, requested_scope, asset_id):
            assert requested_scope == scope
            assert asset_id == metadata.asset_id
            return metadata

    adapter = FakeComfyAdapter()
    worker = StudioWorker(Store(), adapter, storage, scope, WorkerConfig("wrk_anima_ref"))
    staged = await worker._stage_anima_reference_input(SimpleNamespace(input_asset_ids=(metadata.asset_id,)))

    assert staged is not None
    assert "/" not in staged and "\\" not in staged
    assert staged.startswith("generation_studio_anima_reference_")
    assert adapter.staged_inputs[staged] == b"fake-png"


@pytest.mark.asyncio
async def test_anima_reference_rejects_multiple_assets_fail_closed(tmp_path) -> None:
    scope = _scope()
    worker = StudioWorker(object(), FakeComfyAdapter(), CasStorage(tmp_path), scope, WorkerConfig("wrk_anima_ref"))
    with pytest.raises(ComfyAdapterError) as error:
        await worker._stage_anima_reference_input(SimpleNamespace(input_asset_ids=(opaque_id("ast"), opaque_id("ast"))))
    assert getattr(error.value, "code", None) == "unsupported_reference_mode"
