from __future__ import annotations

import pytest

from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import AssetMetadata, AssetState, MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_execution import H3ExecutionError, bind_h3_execution_graph
from generation_studio.h3_execution import ensure_continuation_summary
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from tests.h3_contract.h3_graph_fixtures import h3_reference_rf2va_graph


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class PostgresShapedRunStore(InMemoryRunQueue):
    """Exercise the durable H3 resolver path without in-memory output maps."""

    def __init__(self) -> None:
        super().__init__()
        self._output_versions = {}
        self._assets = {}


@pytest.mark.asyncio
async def test_resolve_h3_media_metadata_resolves_output_version_without_output_map(tmp_path) -> None:
    scope = _scope()
    store = PostgresShapedRunStore()
    checksum = "f" * 64
    asset_id = opaque_id("ast")
    output_version_id = opaque_id("outv")
    cas = CasStorage(tmp_path)
    cas_object = cas.ingest(b"video-bytes", mime_type="video/mp4")
    await store.create_asset(
        scope,
        AssetMetadata(
            asset_id=asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            checksum=checksum,
            mime_type="video/mp4",
            byte_size=len(b"video-bytes"),
            width=None,
            height=None,
            duration_ms=5000,
            storage_key=cas_object.storage_key,
            state=AssetState.READY,
            source="test",
            metadata={},
            provenance={},
        ).model_dump(mode="json"),
    )
    from generation_studio.models import OutputVersion

    store._output_versions[output_version_id] = OutputVersion(
        id=output_version_id,
        schema_version="1.0",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        output_id=opaque_id("out"),
        version=1,
        asset_id=asset_id,
        run_id=opaque_id("run"),
        manifest_id=opaque_id("man"),
        checksum=checksum,
        provenance_json={},
        decision=None,
        immutable=True,
        expires_at=None,
    )

    metadata = await store.resolve_h3_media_metadata(
        scope,
        source_type="output_version",
        source_id=output_version_id,
        expected_checksum=checksum,
    )
    assert metadata.asset_id == asset_id
    assert metadata.mime_type == "video/mp4"


@pytest.mark.asyncio
async def test_bind_h3_graph_uses_postgres_shaped_store_resolver(tmp_path) -> None:
    scope = _scope()
    store = PostgresShapedRunStore()
    checksum = "a" * 64
    asset_id = opaque_id("ast")
    output_version_id = opaque_id("outv")
    cas = CasStorage(tmp_path)
    cas_object = cas.ingest(b"video-bytes", mime_type="video/mp4")
    await store.create_asset(
        scope,
        AssetMetadata(
            asset_id=asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            checksum=checksum,
            mime_type="video/mp4",
            byte_size=len(b"video-bytes"),
            width=None,
            height=None,
            duration_ms=5000,
            storage_key=cas_object.storage_key,
            state=AssetState.READY,
            source="test",
            metadata={},
            provenance={},
        ).model_dump(mode="json"),
    )
    from generation_studio.models import OutputVersion

    store._output_versions[output_version_id] = OutputVersion(
        id=output_version_id,
        schema_version="1.0",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        output_id=opaque_id("out"),
        version=1,
        asset_id=asset_id,
        run_id=opaque_id("run"),
        manifest_id=opaque_id("man"),
        checksum=checksum,
        provenance_json={},
        decision=None,
        immutable=True,
        expires_at=None,
    )

    class WorkerLike:
        def __init__(self, store: PostgresShapedRunStore, storage: CasStorage) -> None:
            self.store = store
            self.storage = storage
            self.config = type("Cfg", (), {"max_output_bytes": 64 * 1024 * 1024})()

        async def resolve(self, scope, *, source_type, source_id, expected_checksum=None):
            h3_resolver = getattr(self.store, "resolve_h3_media_metadata", None)
            if not callable(h3_resolver):
                raise H3ExecutionError("H3 media resolver is unavailable")
            metadata = await h3_resolver(
                scope,
                source_type=source_type,
                source_id=source_id,
                expected_checksum=expected_checksum,
            )
            with self.storage.open(metadata.storage_key) as handle:
                payload = handle.read(self.config.max_output_bytes + 1)
            return payload, metadata.mime_type

    worker = WorkerLike(store, cas)
    adapter = FakeComfyAdapter()
    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {
            "video_1": {
                "source_type": "output_version",
                "source_id": output_version_id,
                "checksum": checksum,
            }
        },
        "asset_bindings": [],
    }
    graph = await bind_h3_execution_graph(
        h3_reference_rf2va_graph(),
        request,
        scope=scope,
        adapter=adapter,
        resolve_asset_bytes=worker.resolve,
    )
    assert graph["5"]["inputs"]["ref_videos.ref_video_0"][0] in graph


@pytest.mark.asyncio
async def test_studio_worker_resolves_output_version_without_in_memory_maps(tmp_path) -> None:
    from apps.worker.runner import StudioWorker, WorkerConfig

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )
    cas = CasStorage(tmp_path)
    cas_object = cas.ingest(b"video-bytes", mime_type="video/mp4")
    checksum = "a" * 64
    metadata = AssetMetadata(
        asset_id=opaque_id("ast"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        checksum=checksum,
        mime_type="video/mp4",
        byte_size=len(b"video-bytes"),
        width=None,
        height=None,
        duration_ms=5000,
        storage_key=cas_object.storage_key,
        state=AssetState.READY,
        source="test",
        metadata={},
        provenance={},
    )

    class DurableOnlyStore:
        async def resolve_h3_media_metadata(self, scope, *, source_type, source_id, expected_checksum=None):
            assert source_type == "output_version"
            assert str(source_id).startswith("outv_")
            return metadata

    worker = StudioWorker(DurableOnlyStore(), FakeComfyAdapter(), cas, scope, WorkerConfig("worker-h3"))
    payload, mime = await worker._resolve_h3_media_bytes(
        scope,
        source_type="output_version",
        source_id=opaque_id("outv"),
        expected_checksum=checksum,
    )
    assert payload == b"video-bytes"
    assert mime == "video/mp4"
