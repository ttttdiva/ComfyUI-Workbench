from __future__ import annotations

import hashlib
import io
from datetime import timedelta

from PIL import Image, PngImagePlugin

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.domain import AssetMetadata, AssetState, MembershipRole, ScopeContext, opaque_id
from generation_studio.image_transform import (
    ImageTransformOutputFormat,
    ImageTransformSourceSnapshot,
    ImageTransformSpec,
    prepare_image_transform_request,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def editor_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.EDITOR,
    )


def source_png() -> bytes:
    image = Image.new("RGBA", (96, 64), (20, 40, 60, 220))
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", '{"1":{"class_type":"KSampler"}}')
    info.add_text("workflow", '{"nodes":[{"id":1}]}')
    output = io.BytesIO()
    image.save(output, format="PNG", pnginfo=info)
    return output.getvalue()


async def seed_source(
    queue: InMemoryRunQueue,
    storage: CasStorage,
    scope: ScopeContext,
) -> tuple[AssetMetadata, bytes]:
    payload = source_png()
    cas = storage.ingest(
        payload,
        mime_type="image/png",
        width=96,
        height=64,
        metadata={"label": "source.png"},
        provenance={"source": "upload"},
    )
    metadata = AssetMetadata(
        asset_id=cas.asset_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        checksum=cas.checksum,
        mime_type=cas.mime_type,
        byte_size=cas.byte_size,
        width=cas.width,
        height=cas.height,
        storage_key=cas.storage_key,
        state=AssetState.READY,
        source="upload",
        label="source.png",
        metadata=cas.metadata or {},
        provenance=cas.provenance or {},
    )
    await queue.create_asset(scope, metadata.model_dump(mode="json"))
    return metadata, payload


async def test_local_media_worker_creates_derived_asset_output_version_and_sidecar(tmp_path) -> None:
    scope = editor_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=30)
    storage = CasStorage(tmp_path / "cas")
    source, _payload = await seed_source(queue, storage, scope)

    prepared = prepare_image_transform_request(
        ImageTransformSourceSnapshot(
            asset_id=source.asset_id,
            checksum=source.checksum,
            mime_type=source.mime_type,
            width=source.width,
            height=source.height,
            label=source.label,
        ),
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.JPEG,
            resize_percent=50,
            quality=90,
        ),
    )
    created = await queue.create_run(
        scope,
        prepared.model_dump(mode="json"),
        idempotency_key="transform-worker-001",
    )

    worker = StudioWorker(
        queue,
        adapter=object(),
        storage=storage,
        scope=worker_scope,
        config=WorkerConfig("image-transform-test"),
    )
    processed = await worker.run_once()

    assert processed == created.run.run_id
    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status.value == "succeeded"
    assert completed.progress == 1.0
    assert completed.output_version_id is not None
    assert len(completed.output_asset_ids) == 1
    assert len(completed.request_json.get("related_asset_ids", [])) == 1

    output = await queue.resolve_asset_metadata(scope, completed.output_asset_ids[0])
    assert output.mime_type == "image/jpeg"
    assert output.source == "image_transform"
    assert output.metadata["image_transform"]["resolved_output_format"] == "jpeg"
    assert output.metadata["image_transform"]["metadata_embedded"] == []
    assert "source_asset_id" not in output.metadata["image_transform"]
    assert "prompt" not in output.metadata
    assert "workflow" not in output.metadata

    version = queue._output_versions[completed.output_version_id]
    lineage = version.provenance_json["image_transform"]
    assert lineage["source_asset_id"] == source.asset_id
    assert lineage["source_checksum"] == source.checksum
    assert lineage["spec_digest"] == prepared.spec_digest
    assert lineage["metadata_detected"] == ["comfyui"]
    related = version.provenance_json["related_assets"]
    assert related[0]["role"] == "generation_metadata"

    with storage.open(output.storage_key) as handle:
        encoded = handle.read()
    assert hashlib.sha256(encoded).hexdigest() == output.checksum
    with Image.open(io.BytesIO(encoded)) as image:
        assert image.format == "JPEG"
        assert image.size == (48, 32)

    sidecar_id = related[0]["asset_id"]
    sidecar = next(
        asset
        for asset in queue._assets.values()
        if asset.asset_id == sidecar_id
    )
    assert sidecar.mime_type == "application/json"
    assert sidecar.source == "image_transform"


async def test_local_media_output_pending_recovery_is_safe_recompute(tmp_path) -> None:
    scope = editor_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    storage = CasStorage(tmp_path / "cas")
    source, _payload = await seed_source(queue, storage, scope)
    prepared = prepare_image_transform_request(
        ImageTransformSourceSnapshot(
            asset_id=source.asset_id,
            checksum=source.checksum,
            mime_type=source.mime_type,
            width=source.width,
            height=source.height,
            label=source.label,
        ),
        ImageTransformSpec(output_format=ImageTransformOutputFormat.WEBP),
    )
    created = await queue.create_run(
        scope,
        prepared.model_dump(mode="json"),
        idempotency_key="transform-recover-001",
    )
    lease = await queue.claim_next(worker_scope, "worker-recovery")
    assert lease is not None
    await queue.start(worker_scope, lease)
    pending = await queue.mark_output_pending(worker_scope, lease)
    assert pending.status.value == "output_pending"

    recovered = await queue.recover_expired(
        now=lease.expires_at + timedelta(seconds=1)
    )

    assert created.run.run_id in recovered
    run = await queue.get_run(scope, created.run.run_id)
    assert run.status.value == "queued"
    assert run.output_pending is False
    assert run.prompt_id is None
