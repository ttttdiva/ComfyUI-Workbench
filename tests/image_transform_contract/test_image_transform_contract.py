from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.image_transform_routes import create_image_transform_router
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    ExecutionManifest,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.image_transform import (
    ImageTransformLineage,
    ImageTransformOutputFormat,
    ImageTransformSourceSnapshot,
    ImageTransformSpec,
    image_transform_spec_digest,
    prepare_image_transform_request,
)


def scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.EDITOR,
    )


def source(current: ScopeContext, *, mime_type: str = "image/png") -> AssetMetadata:
    return AssetMetadata(
        asset_id=opaque_id("ast"),
        workspace_id=current.workspace_id,
        project_id=current.project_id or "",
        checksum="a" * 64,
        mime_type=mime_type,
        byte_size=1234,
        width=1024,
        height=768,
        storage_key="objects/sha256/aa/" + "a" * 64,
        state=AssetState.READY,
        source="upload",
        metadata={"label": "source.png"},
    )


def test_spec_digest_is_canonical_and_source_is_single_run() -> None:
    current = scope()
    asset = source(current)
    snapshot = ImageTransformSourceSnapshot(
        asset_id=asset.asset_id,
        checksum=asset.checksum,
        mime_type=asset.mime_type,
        width=asset.width,
        height=asset.height,
        label="source.png",
    )
    spec = ImageTransformSpec(
        output_format=ImageTransformOutputFormat.WEBP,
        resize_percent=75,
        quality=88,
        webp_lossless=False,
        optimize_file_size=True,
    )

    prepared = prepare_image_transform_request(snapshot, spec)

    assert prepared.purpose == "image_transform"
    assert prepared.executor_kind == "local_media"
    assert prepared.input_asset_ids == (asset.asset_id,)
    assert prepared.resolved_output_format == "webp"
    assert prepared.output_mime_type == "image/webp"
    assert prepared.spec_digest == image_transform_spec_digest(spec)


def test_invalid_webp_lossless_combination_is_rejected() -> None:
    with pytest.raises(ValueError):
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.JPEG,
            webp_lossless=True,
        )


def test_lineage_requires_atomic_derived_identity() -> None:
    with pytest.raises(ValueError):
        ImageTransformLineage(
            source_asset_id=opaque_id("ast"),
            source_checksum="a" * 64,
            spec_digest="b" * 64,
            derived_asset_id=opaque_id("ast"),
        )


def test_local_media_manifest_is_strictly_non_provider_non_workflow() -> None:
    manifest = ExecutionManifest(
        run_id=opaque_id("run"),
        scope=scope(),
        executor_kind="local_media",
        purpose="image_transform",
        input_asset_ids=(opaque_id("ast"),),
    )
    assert manifest.executor_kind == "local_media"

    with pytest.raises(ValueError):
        ExecutionManifest(
            run_id=opaque_id("run"),
            scope=scope(),
            executor_kind="local_media",
            purpose="image_transform",
            provider_id="example",
            model_id="model",
            input_asset_ids=(opaque_id("ast"),),
        )


class FakeRunStore:
    def __init__(self, metadata: AssetMetadata):
        self.metadata = metadata
        self.created: list[tuple[dict, str]] = []

    async def resolve_asset_metadata(self, current: ScopeContext, asset_id: str) -> AssetMetadata:
        assert current.project_id == self.metadata.project_id
        assert asset_id == self.metadata.asset_id
        return self.metadata

    async def create_run(self, _current: ScopeContext, request: dict, *, idempotency_key: str):
        self.created.append((request, idempotency_key))
        return SimpleNamespace(
            run_id=opaque_id("run"),
            status="queued",
            request_digest="b" * 64,
        )


def test_preview_and_submit_routes_share_the_prepared_contract() -> None:
    current = scope()
    asset = source(current)
    store = FakeRunStore(asset)
    app = FastAPI()

    async def auth():
        return SimpleNamespace(scope=current)

    app.include_router(
        create_image_transform_router(
            auth_context_dependency=auth,
            run_store=store,
        )
    )
    client = TestClient(app)

    capability = client.get("/api/v1/image-transforms/capability")
    assert capability.status_code == 200
    assert capability.json()["preview_available"] is True
    assert capability.json()["submit_available"] is True

    payload = {
        "source_asset_id": asset.asset_id,
        "spec": {
            "output_format": "jpeg",
            "resize_percent": 50,
            "quality": 90,
            "webp_lossless": False,
            "optimize_file_size": True,
            "metadata_policy": "preserve",
            "jpeg_background": "#ffffff",
        },
    }
    preview = client.post("/api/v1/image-transforms/preview", json=payload)
    assert preview.status_code == 200
    body = preview.json()
    assert body["request"]["source"]["checksum"] == asset.checksum
    assert body["request"]["resolved_output_format"] == "jpeg"
    assert body["request"]["executor_kind"] == "local_media"
    assert body["warnings"]

    submit = client.post(
        "/api/v1/image-transforms",
        json={**payload, "idempotency_key": "transform-test-001"},
    )
    assert submit.status_code == 202
    submitted = submit.json()
    assert submitted["status"] == "queued"
    assert submitted["source_asset_id"] == asset.asset_id
    assert store.created[0][1] == "transform-test-001"
    assert store.created[0][0] == body["request"]


def test_core_job_projection_accepts_local_media_image_transform() -> None:
    from datetime import UTC, datetime

    from apps.api.main import _job_response
    from generation_studio.domain import RunStatus

    current = scope()
    source_asset_id = opaque_id("ast")
    run = SimpleNamespace(
        run_id=opaque_id("run"),
        workspace_id=current.workspace_id,
        project_id=current.project_id,
        status=RunStatus.QUEUED,
        progress=0.0,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        attempt=0,
        cancel_requested=False,
        output_asset_ids=(),
        output_version_id=None,
        executor_kind="local_media",
        input_asset_ids=(source_asset_id,),
        purpose="image_transform",
        output_kind="image",
        manifest_id=None,
        h3_application_id=None,
        h3_revision_id=None,
        h3_plan_id=None,
    )

    projected = _job_response(run)

    assert projected.job_id == run.run_id
    assert projected.purpose == "image_transform"
    assert projected.output_kind == "image"
    assert projected.executor_kind == "local_media"
    assert projected.input_asset_ids == (source_asset_id,)
