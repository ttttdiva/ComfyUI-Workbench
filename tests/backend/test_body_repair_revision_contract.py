from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping

import pytest
from PIL import Image

from apps.api.main import (
    _image_generation_response,
    _job_response,
    create_app,
)
from apps.api.body_repair_routes import _resolve_body_repair_source
from generation_studio.comfy import (
    ComfyCapabilities,
    ComfyModelPatchAttestation,
    comfy_model_patch_attestation,
)
from generation_studio.domain import (
    AssetMetadata,
    ExecutionManifest,
    ImageExecutionSelection,
    MembershipRole,
    RunSnapshot,
    ScopeContext,
    ScopeViolation,
    body_digest,
)
from generation_studio.image_semantics import (
    ImageGenerationSemantics,
    ImageInpaintSpec,
)
from generation_studio.image_workflows import (
    ANIMA_RUNTIME_BINDINGS,
    ANIMA_REFERENCE_PATCH_FILENAME,
    bind_anima_body_repair_graph,
    bind_anima_image_graph,
    build_anima_image_graph,
    ImageWorkflowBindingError,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


SOURCE_ASSET = "ast_source123"
MASK_ASSET = "ast_mask12345"
EXTRA_ASSET = "ast_extra1234"


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_revision123",
        session_id="ses_revision123",
        workspace_id="wsp_revision123",
        project_id="prj_revision123",
        role=role,
    )


def _selection(*, max_input_assets: int = 2, max_reference_assets: int = 0) -> ImageExecutionSelection:
    return ImageExecutionSelection(
        image_model_selection_id="ims_anima123",
        engine_id="comfy",
        family_id="anima",
        model_id="imd_anima123",
        max_input_assets=max_input_assets,
        max_reference_assets=max_reference_assets,
        settings={},
    )


def _semantics(source: str = SOURCE_ASSET, mask: str = MASK_ASSET) -> ImageGenerationSemantics:
    return ImageGenerationSemantics(
        image_to_image=None,
        inpaint=ImageInpaintSpec(
            asset_id=source,
            mask_asset_id=mask,
            add_original_image=True,
        ),
        characters=(),
        vibes=(),
    )


def _lineage() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "plan_id": "brp_revision123",
        "plan_revision": 1,
        "source_output_version_id": "outv_source123",
        "source_output_id": "out_source123",
        "source_asset_id": SOURCE_ASSET,
        "source_checksum": "a" * 64,
        "selected_person_index": 0,
        "observed_mask_asset_id": "ast_observed123",
        "inferred_mask_asset_id": "ast_inferred123",
        "final_mask_asset_id": MASK_ASSET,
        "overlay_asset_id": None,
        "sam31_checkpoint_id": "sam3.1_multiplex_fp16.safetensors",
        "sam31_checkpoint_sha256": "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03",
        "sam3d_model_id": "sam_3d_body_dinov3_int8_convrot.safetensors",
        "inpaint_patch_id": "anima_kawai_inpaint_lllite",
        "inpaint_patch_sha256": "0f434b2ec4d636be2bb3344c3426e6cc65e27223f3e9a5acfdef7bf064194384",
        "cleanup": {},
        "generation": {},
    }


def _body_request(
    *,
    input_asset_ids: tuple[str, ...] = (SOURCE_ASSET, MASK_ASSET),
    semantics: ImageGenerationSemantics | None = None,
    selection: ImageExecutionSelection | None = None,
    executor_kind: str = "comfy",
    output_kind: str = "image",
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "purpose": "body_repair",
        "output_kind": output_kind,
        "executor_kind": executor_kind,
        "input_asset_ids": list(input_asset_ids),
        "image_selection": (selection or _selection()).model_dump(mode="json"),
        "image_semantics": (semantics or _semantics()).model_dump(mode="json"),
        "body_repair_lineage": _lineage(),
        "prompt": "repair",
    }
    if executor_kind == "remote_image":
        value.update(
            {
                "provider_id": "novelai",
                "model_id": "nai-v4",
            }
        )
    return value


def _body_run(
    request: Mapping[str, Any] | None = None,
    *,
    purpose: str = "body_repair",
    output_kind: str | None = "image",
    executor_kind: str = "comfy",
    provider_id: str | None = None,
    model_id: str | None = None,
) -> RunSnapshot:
    request_value = dict(request or _body_request())
    return RunSnapshot(
        run_id="run_revision123",
        principal_id=_scope().principal_id,
        workspace_id=_scope().workspace_id,
        project_id=_scope().project_id or "",
        idempotency_key="body-repair-revision-1",
        request_digest=body_digest(request_value),
        request_json=request_value,
        purpose=purpose,
        output_kind=output_kind,
        executor_kind=executor_kind,
        provider_id=provider_id,
        model_id=model_id,
        input_asset_ids=tuple(request_value.get("input_asset_ids") or ()),
    )


def _manifest(
    *,
    purpose: str = "body_repair",
    executor_kind: str = "comfy",
    image_selection: ImageExecutionSelection | None = None,
    semantics: ImageGenerationSemantics | None = None,
    input_asset_ids: tuple[str, ...] = (SOURCE_ASSET, MASK_ASSET),
    provider_id: str | None = None,
    model_id: str | None = None,
    **kwargs: Any,
) -> ExecutionManifest:
    values: dict[str, Any] = {
        "run_id": "run_revision123",
        "scope": _scope(),
        "purpose": purpose,
        "executor_kind": executor_kind,
        "image_selection": (
            image_selection
            if image_selection is not None or executor_kind == "remote_video"
            else _selection()
        ),
        "image_semantics": semantics or _semantics(),
        "input_asset_ids": input_asset_ids,
        "provider_id": provider_id,
        "model_id": model_id,
        "workflow_definition_id": "wfd_revision123" if executor_kind == "comfy" else None,
        "workflow_version_id": "wfv_revision123" if executor_kind == "comfy" else None,
        "workflow_hash": "a" * 64 if executor_kind == "comfy" else None,
        "compiled_graph_hash": "b" * 64 if executor_kind == "comfy" else None,
        "compiler_version": "revision-test" if executor_kind == "comfy" else None,
    }
    values.update(kwargs)
    return ExecutionManifest(**values)


def test_body_repair_run_snapshot_accepts_comfy_image() -> None:
    run = _body_run()
    assert run.purpose == "body_repair"
    assert run.executor_kind == "comfy"
    assert run.output_kind == "image"


def test_body_repair_run_snapshot_rejects_remote_image() -> None:
    request = _body_request(executor_kind="remote_image")
    with pytest.raises(ValueError, match="body_repair|image_generation"):
        _body_run(
            request,
            executor_kind="remote_image",
            provider_id="novelai",
            model_id="nai-v4",
        )


def test_body_repair_run_snapshot_rejects_video_output() -> None:
    request = _body_request(output_kind="video")
    with pytest.raises(ValueError, match="body_repair|image"):
        _body_run(request, output_kind="video")


def test_body_repair_run_snapshot_requires_selection() -> None:
    request = _body_request()
    request.pop("image_selection")
    with pytest.raises(ValueError, match="selection"):
        _body_run(request)


def test_body_repair_run_snapshot_requires_inpaint() -> None:
    request = _body_request(semantics=ImageGenerationSemantics())
    with pytest.raises(ValueError, match="inpaint"):
        _body_run(request)


def test_body_repair_run_snapshot_requires_source_and_mask_pins() -> None:
    request = _body_request(input_asset_ids=(SOURCE_ASSET,))
    with pytest.raises(ValueError, match="exactly|source and mask"):
        _body_run(request)


def test_body_repair_run_snapshot_rejects_generic_reference_asset() -> None:
    request = _body_request(input_asset_ids=(SOURCE_ASSET, MASK_ASSET, EXTRA_ASSET))
    with pytest.raises(ValueError, match="exactly|source and mask"):
        _body_run(request)


def test_body_repair_manifest_accepts_comfy_selection() -> None:
    manifest = _manifest()
    assert manifest.purpose == "body_repair"
    assert manifest.executor_kind == "comfy"
    assert manifest.image_selection is not None


def test_body_repair_manifest_rejects_remote_image() -> None:
    with pytest.raises(ValueError, match="image_generation|body_repair"):
        _manifest(
            executor_kind="remote_image",
            provider_id="novelai",
            model_id="nai-v4",
            input_asset_ids=(),
        )


def test_body_repair_manifest_requires_canonical_inpaint() -> None:
    with pytest.raises(ValueError, match="inpaint"):
        _manifest(semantics=ImageGenerationSemantics())


def test_body_repair_manifest_requires_exact_source_mask_assets() -> None:
    with pytest.raises(ValueError, match="exactly|source and mask"):
        _manifest(input_asset_ids=(SOURCE_ASSET,))


def test_normal_image_manifest_contract_unchanged() -> None:
    manifest = _manifest(
        purpose="image_generation",
        image_selection=_selection(max_input_assets=0),
        semantics=ImageGenerationSemantics(),
        input_asset_ids=(),
    )
    assert manifest.purpose == "image_generation"
    assert manifest.executor_kind == "comfy"


def test_novelai_manifest_contract_unchanged() -> None:
    manifest = _manifest(
        purpose="image_generation",
        executor_kind="remote_image",
        image_selection=_selection(max_input_assets=3, max_reference_assets=3),
        semantics=ImageGenerationSemantics(),
        input_asset_ids=(),
        provider_id="novelai",
        model_id="nai-v4",
        image_width=1024,
        image_height=1024,
        novelai_api_model_id="nai-diffusion-4-5-full",
    )
    assert manifest.executor_kind == "remote_image"
    assert manifest.provider_id == "novelai"


def test_h3_manifest_contract_unchanged() -> None:
    manifest = _manifest(
        purpose="h3_base",
        executor_kind="remote_video",
        image_selection=None,
        semantics=ImageGenerationSemantics(),
        input_asset_ids=(),
        provider_id="minimax",
        model_id="video-01",
    )
    assert manifest.purpose == "h3_base"
    assert manifest.executor_kind == "remote_video"


@pytest.mark.asyncio
async def test_fake_queue_preserves_body_repair_purpose() -> None:
    queue = InMemoryRunQueue()
    result = await queue.create_run(
        _scope(),
        _body_request(),
        idempotency_key="body-repair-queue-1",
    )
    assert result.run.purpose == "body_repair"
    assert result.run.executor_kind == "comfy"
    assert result.run.output_kind == "image"


@pytest.mark.asyncio
async def test_fake_queue_resolves_body_repair_source_output_version(tmp_path) -> None:
    del tmp_path
    scope = _scope()
    worker_scope = _scope(MembershipRole.WORKER)
    queue = InMemoryRunQueue()
    request = _body_request(
        input_asset_ids=(),
        semantics=ImageGenerationSemantics(),
        selection=_selection(max_input_assets=0),
    )
    request["purpose"] = "image_generation"
    request.pop("body_repair_lineage")
    created = await queue.create_run(scope, request, idempotency_key="source-run-queue-1")
    lease = await queue.claim_next(worker_scope, "worker-source-1")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)

    metadata = {
        "asset_id": SOURCE_ASSET,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": "c" * 64,
        "mime_type": "image/png",
        "byte_size": 4,
        "storage_key": "images/source.png",
        "width": 512,
        "height": 512,
        "source": "comfy",
    }
    manifest = _manifest(
        purpose="image_generation",
        image_selection=_selection(max_input_assets=0),
        semantics=ImageGenerationSemantics(),
        input_asset_ids=(),
    ).model_copy(update={"run_id": created.run.run_id, "scope": scope})
    done = await queue.ingest_output(worker_scope, lease, manifest, metadata)
    resolved = await queue.resolve_output_version_source(scope, done.output_version_id or "")
    assert resolved["output_version_id"] == done.output_version_id
    assert resolved["output_id"].startswith("out_")
    assert resolved["asset_id"] == SOURCE_ASSET
    assert resolved["width"] == 512
    assert resolved["height"] == 512


async def _seed_cas_source_output(
    queue: InMemoryRunQueue,
    scope: ScopeContext,
    storage: CasStorage,
    *,
    checksum: str | None = None,
) -> tuple[str, str]:
    """Create one successful image Run whose DB dimensions are incomplete."""

    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    selection = _selection(max_input_assets=0)
    request = {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "comfy",
        "input_asset_ids": [],
        "image_selection": selection.model_dump(mode="json"),
        "image_semantics": ImageGenerationSemantics().model_dump(mode="json"),
        "prompt": "CAS source",
    }
    created = await queue.create_run(
        scope,
        request,
        idempotency_key="cas-source-run-1",
    )
    lease = await queue.claim_next(worker_scope, "wrk_cas_source01")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)

    image = Image.new("RGB", (832, 1216), (12, 34, 56))
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    cas = storage.ingest(
        payload.getvalue(),
        mime_type="image/png",
        width=832,
        height=1216,
        metadata={
            "requested_width": 1024,
            "requested_height": 1024,
        },
        provenance={"source": "test"},
    )
    manifest = _manifest(
        purpose="image_generation",
        image_selection=selection,
        semantics=ImageGenerationSemantics(),
        input_asset_ids=(),
    ).model_copy(update={"run_id": created.run.run_id, "scope": scope})
    metadata = {
        "asset_id": cas.asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": checksum or cas.checksum,
        "mime_type": cas.mime_type,
        "byte_size": cas.byte_size,
        "storage_key": cas.storage_key,
        "width": None,
        "height": None,
        "source": "comfy",
        "metadata": {
            "requested_width": 1024,
            "requested_height": 1024,
        },
    }
    done = await queue.ingest_output(worker_scope, lease, manifest, metadata)
    assert done.output_version_id is not None
    return done.output_version_id, cas.checksum


@pytest.mark.asyncio
async def test_body_repair_source_materializes_dimensions_from_cas(
    tmp_path: Path,
) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    output_version_id, checksum = await _seed_cas_source_output(queue, scope, storage)

    projected = await queue.resolve_output_version_source(scope, output_version_id)
    assert projected["width"] is None
    assert projected["height"] is None

    source = await _resolve_body_repair_source(
        queue,
        storage,
        scope,
        output_version_id,
    )
    assert source["output_version_id"] == output_version_id
    assert source["asset_id"] == projected["asset_id"]
    assert source["checksum"] == checksum
    assert source["width"] == 832
    assert source["height"] == 1216


@pytest.mark.asyncio
async def test_body_repair_source_resolver_preserves_scope_and_rejects_cross_project(
    tmp_path: Path,
) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    output_version_id, _checksum = await _seed_cas_source_output(queue, scope, storage)

    other_scope = scope.model_copy(update={"project_id": "prj_other123"})
    with pytest.raises(ScopeViolation):
        await _resolve_body_repair_source(queue, storage, other_scope, output_version_id)


@pytest.mark.asyncio
async def test_body_repair_source_returns_422_for_bad_cas_checksum(
    tmp_path: Path,
) -> None:
    from fastapi import HTTPException

    scope = _scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    output_version_id, checksum = await _seed_cas_source_output(
        queue,
        scope,
        storage,
        checksum="d" * 64,
    )
    assert checksum != "d" * 64

    with pytest.raises(HTTPException) as caught:
        await _resolve_body_repair_source(queue, storage, scope, output_version_id)
    assert caught.value.status_code == 422


def test_postgres_snapshot_preserves_body_repair_purpose_after_restart() -> None:
    from generation_studio.models import Run
    from generation_studio.repository import PostgresRunRepository

    scope = _scope()
    request = _body_request()
    now = datetime.now(timezone.utc)
    row = Run(
        id="run_restart123",
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        idempotency_key="body-repair-restart-1",
        request_digest=body_digest(request),
        request_json=request,
        status="queued",
        attempt=1,
        cancel_requested=False,
        output_pending=False,
        idempotency_id="idem_restart123",
        created_at=now,
        updated_at=now,
    )
    run = PostgresRunRepository._to_snapshot(row)
    assert run.purpose == "body_repair"
    assert run.executor_kind == "comfy"
    assert run.output_kind == "image"


def test_job_response_projects_body_repair() -> None:
    response = _job_response(_body_run())
    assert response.purpose == "body_repair"
    assert response.executor_kind == "comfy"
    assert response.output_kind == "image"


def test_image_generation_response_projects_body_repair() -> None:
    response = _image_generation_response(_body_run())
    assert response.purpose == "body_repair"
    assert response.executor_kind == "comfy"
    assert response.output_kind == "image"


def _response_plan(*, cleanup: Any | None = None) -> Any:
    from generation_studio.body_repair import (
        BodyRepairCleanupPolicy,
        BodyRepairPlanSnapshot,
        BodyRepairStatus,
    )

    return BodyRepairPlanSnapshot(
        plan_id="brp_response123",
        status=BodyRepairStatus.READY,
        revision=3,
        source_output_version_id="outv_source123",
        source_output_id="out_source123",
        source_asset_id=SOURCE_ASSET,
        source_checksum="a" * 64,
        source_content_url=f"/api/v1/assets/{SOURCE_ASSET}/content",
        source_width=832,
        source_height=1216,
        selected_person_index=0,
        observed_mask_asset_id="ast_observed123",
        observed_mask_content_url="/api/v1/assets/ast_observed123/content",
        inferred_mask_asset_id="ast_inferred123",
        inferred_mask_content_url="/api/v1/assets/ast_inferred123/content",
        final_mask_asset_id=MASK_ASSET,
        final_mask_content_url=f"/api/v1/assets/{MASK_ASSET}/content",
        cleanup=cleanup or BodyRepairCleanupPolicy(),
    )


@pytest.mark.asyncio
async def test_body_repair_generate_returns_formal_plan_and_image_job_contract() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from apps.api.body_repair_routes import create_body_repair_router
    from apps.api.main import ImageGenerationResponse
    from generation_studio.body_repair import (
        BodyRepairCapability,
        BodyRepairStatus,
        SAM3D_INT8_MODEL,
    )
    from generation_studio.image_catalog import body_repair_anima_selection_id

    class FakeRepairStore:
        def __init__(self) -> None:
            self.plan = _response_plan()

        async def get_plan(self, _scope: ScopeContext, _plan_id: str) -> Any:
            return self.plan

        async def link_generation(
            self,
            _scope: ScopeContext,
            *,
            plan_id: str,
            run_id: str,
            expected_revision: int,
            generation: Mapping[str, Any],
        ) -> Any:
            del plan_id, expected_revision, generation
            self.plan = self.plan.model_copy(
                update={
                    "status": BodyRepairStatus.GENERATING,
                    "revision": self.plan.revision + 1,
                    "repair_run_id": run_id,
                }
            )
            return self.plan

    store = FakeRepairStore()
    scope = _scope()

    async def auth_context() -> ScopeContext:
        return scope

    async def capability() -> Any:
        return BodyRepairCapability(
            enabled=True,
            sam31_ready=True,
            sam3d_ready=True,
            anima_inpaint_ready=True,
            structure_guide_ready=False,
            sam3d_model_id=SAM3D_INT8_MODEL,
        )

    async def resolve_selection() -> str:
        return body_repair_anima_selection_id()

    async def prepare_image_request(_payload: Any, _scope: ScopeContext) -> Mapping[str, Any]:
        semantics = _payload.image_semantics.model_dump(mode="json")
        return {
            "executor_kind": "comfy",
            "provider_id": None,
            "model_id": None,
            "image_semantics": semantics,
            "input_asset_ids": [SOURCE_ASSET, MASK_ASSET],
        }

    async def enqueue_image_request(
        _prepared: Mapping[str, Any],
        _idempotency_key: str,
        _scope: ScopeContext,
    ) -> Any:
        return _image_generation_response(_body_run())

    app = FastAPI()
    app.include_router(
        create_body_repair_router(
            auth_context_dependency=auth_context,
            store=store,
            run_store=object(),
            storage=object(),
            capability=capability,
            resolve_anima_selection_id=resolve_selection,
            prepare_image_request=prepare_image_request,
            enqueue_image_request=enqueue_image_request,
            image_generation_response_model=ImageGenerationResponse,
        )
    )

    response = TestClient(app).post(
        "/api/v1/body-repairs/brp_response123/generate",
        json={
            "expected_revision": 3,
            "settings": {
                "structure_guide_enabled": False,
            },
        },
    )
    assert response.status_code == 202, response.text
    payload = response.json()
    assert set(payload) == {"plan", "job"}
    assert payload["plan"]["status"] in {"generating", "completed"}
    assert payload["plan"]["status"] != "ready"
    assert payload["plan"]["repair_run_id"] == payload["job"]["run_id"]
    assert payload["job"]["purpose"] == "body_repair"
    assert payload["job"]["executor_kind"] == "comfy"
    assert payload["job"]["output_kind"] == "image"


@pytest.mark.asyncio
async def test_body_repair_generate_forwards_verified_continuation_creation_pin() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from apps.api.body_repair_routes import create_body_repair_router
    from apps.api.main import ImageGenerationResponse
    from generation_studio.body_repair import (
        BodyRepairCapability,
        BodyRepairCleanupPolicy,
        BodyRepairStatus,
        SAM3D_INT8_MODEL,
    )
    from generation_studio.image_catalog import body_repair_anima_selection_id

    pin = {
        "artifact_id": "pdr_body_pin12345",
        "revision_id": "prv_body_pin12345",
        "revision_checksum": "a" * 64,
        "media": "image",
    }

    class FakeRepairStore:
        def __init__(self) -> None:
            self.plan = _response_plan(
                cleanup=BodyRepairCleanupPolicy(
                    continuation_creation_artifact_pin=pin,
                )
            )

        async def get_plan(self, _scope: ScopeContext, _plan_id: str) -> Any:
            return self.plan

        async def link_generation(
            self,
            _scope: ScopeContext,
            *,
            plan_id: str,
            run_id: str,
            expected_revision: int,
            generation: Mapping[str, Any],
        ) -> Any:
            del plan_id, expected_revision, generation
            self.plan = self.plan.model_copy(
                update={
                    "status": BodyRepairStatus.GENERATING,
                    "revision": self.plan.revision + 1,
                    "repair_run_id": run_id,
                }
            )
            return self.plan

    store = FakeRepairStore()
    scope = _scope()
    prepared_requests: list[Mapping[str, Any]] = []

    async def auth_context() -> ScopeContext:
        return scope

    async def capability() -> Any:
        return BodyRepairCapability(
            enabled=True,
            sam31_ready=True,
            sam3d_ready=True,
            anima_inpaint_ready=True,
            structure_guide_ready=False,
            sam3d_model_id=SAM3D_INT8_MODEL,
        )

    async def resolve_selection() -> str:
        return body_repair_anima_selection_id()

    async def prepare_image_request(_payload: Any, _scope: ScopeContext) -> Mapping[str, Any]:
        return {
            "executor_kind": "comfy",
            "provider_id": None,
            "model_id": None,
            "image_semantics": _payload.image_semantics.model_dump(mode="json"),
            "input_asset_ids": [SOURCE_ASSET, MASK_ASSET],
        }

    async def enqueue_image_request(
        prepared: Mapping[str, Any],
        _idempotency_key: str,
        _scope: ScopeContext,
    ) -> Any:
        prepared_requests.append(dict(prepared))
        return _image_generation_response(_body_run())

    app = FastAPI()
    app.include_router(
        create_body_repair_router(
            auth_context_dependency=auth_context,
            store=store,
            run_store=object(),
            storage=object(),
            capability=capability,
            resolve_anima_selection_id=resolve_selection,
            prepare_image_request=prepare_image_request,
            enqueue_image_request=enqueue_image_request,
            image_generation_response_model=ImageGenerationResponse,
        )
    )

    response = TestClient(app).post(
        "/api/v1/body-repairs/brp_response123/generate",
        json={
            "expected_revision": 3,
            "settings": {"structure_guide_enabled": False},
        },
    )
    assert response.status_code == 202, response.text
    assert prepared_requests[0]["creation_artifact_pin"] == pin


def test_body_repair_cleanup_rejects_non_image_continuation_pin() -> None:
    from generation_studio.body_repair import BodyRepairCleanupPolicy

    with pytest.raises(ValueError, match="image pin"):
        BodyRepairCleanupPolicy(
            continuation_creation_artifact_pin={
                "artifact_id": "pdr_body_pin12345",
                "revision_id": "prv_body_pin12345",
                "revision_checksum": "a" * 64,
                "media": "video",
            }
        )


def test_body_repair_generate_openapi_uses_plan_and_image_job_refs() -> None:
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=_scope(),
        adapter=_body_graph_adapter(),
    )
    document = app.openapi()
    operation = document["paths"]["/api/v1/body-repairs/{plan_id}/generate"]["post"]
    response_schema = operation["responses"]["202"]["content"]["application/json"]["schema"]
    assert response_schema["$ref"] == "#/components/schemas/BodyRepairGenerateResult"
    result_schema = document["components"]["schemas"]["BodyRepairGenerateResult"]
    assert result_schema["properties"]["plan"]["$ref"] == "#/components/schemas/BodyRepairPlanSnapshot"
    assert result_schema["properties"]["job"]["$ref"] == "#/components/schemas/ImageGenerationResponse"


def test_fake_runtime_uses_explicit_inmemory_body_repair_store() -> None:
    from generation_studio.body_repair import InMemoryBodyRepairStore

    app = create_app(
        queue=InMemoryRunQueue(),
        scope=_scope(),
        adapter=_body_graph_adapter(),
    )
    assert isinstance(app.state.studio.body_repair_store, InMemoryBodyRepairStore)


def test_configured_runtime_uses_postgres_body_repair_store_without_memory_fallback() -> None:
    from generation_studio.body_repair_postgres import PostgresBodyRepairStore

    app = create_app(
        database_url="postgresql+asyncpg://user:password@127.0.0.1/generation_studio",
    )
    assert isinstance(app.state.studio.body_repair_store, PostgresBodyRepairStore)


def _body_graph_capabilities() -> ComfyCapabilities:
    classes = (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
        "LoadImage",
        "ImageToMask",
        "VAEEncode",
        "SetLatentNoiseMask",
        "ImageCompositeMasked",
        "ModelPatchLoader",
        "AnimaLLLiteApply",
    )
    return ComfyCapabilities(
        server_version="test",
        object_info_hash="a" * 64,
        node_classes=classes,
        models=(
            "anima-base-v1.0.safetensors",
            "qwen_3_06b_base.safetensors",
            "qwen_image_vae.safetensors",
            ANIMA_REFERENCE_PATCH_FILENAME,
            "anima_kawai_inpaint_lllite.safetensors",
        ),
        available=True,
        node_inputs={
            "UNETLoader": ("unet_name", "weight_dtype"),
            "CLIPLoader": ("clip_name", "type", "device"),
            "VAELoader": ("vae_name",),
            "CLIPTextEncode": ("clip", "text"),
            "EmptyLatentImage": ("width", "height", "batch_size"),
            "KSampler": ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "model", "positive", "negative", "latent_image"),
            "VAEDecode": ("samples", "vae"),
            "SaveImage": ("images", "filename_prefix"),
            "LoadImage": ("image",),
            "ImageToMask": ("image", "channel"),
            "VAEEncode": ("pixels", "vae"),
            "SetLatentNoiseMask": ("samples", "mask"),
            "ImageCompositeMasked": (
                "destination",
                "source",
                "x",
                "y",
                "resize_source",
                "mask",
            ),
            "ModelPatchLoader": ("name",),
            "AnimaLLLiteApply": ("model", "model_patch", "image", "strength", "start_percent", "end_percent", "mask"),
        },
        node_input_enums={
            "UNETLoader": {"unet_name": ("anima-base-v1.0.safetensors",)},
            "CLIPLoader": {"clip_name": ("qwen_3_06b_base.safetensors",), "type": ("stable_diffusion",), "device": ("default",)},
            "VAELoader": {"vae_name": ("qwen_image_vae.safetensors",)},
            "KSampler": {"sampler_name": ("euler", "er_sde"), "scheduler": ("normal", "simple")},
            "ModelPatchLoader": {"name": ("anima_kawai_inpaint_lllite.safetensors", ANIMA_REFERENCE_PATCH_FILENAME)},
        },
    )


def _body_graph_adapter() -> Any:
    from generation_studio.comfy import FakeComfyAdapter

    return FakeComfyAdapter(
        unet_names=("anima-base-v1.0.safetensors",),
        checkpoint_names=("sam3.1_multiplex_fp16.safetensors",),
        sampler_names=("euler", "er_sde"),
        scheduler_names=("normal", "simple"),
        extra_node_classes=(
            "LoadImage",
            "ImageToMask",
            "VAEEncode",
            "SetLatentNoiseMask",
            "ImageCompositeMasked",
            "SAM3_Detect",
            "MaskToImage",
            "SAM3_VideoTrack",
            "SAM3DBody_Loader",
            "SAM3DBody_Predict",
            "SAM3DBody_Render",
            "CLIPLoader",
            "VAELoader",
            "AnimaLLLiteApply",
        ),
        extra_node_input_enums={
            "SAM3DBody_Loader": {
                "model_file": ("sam_3d_body_dinov3_int8_convrot.safetensors",),
            },
            "CLIPLoader": {
                "clip_name": ("qwen_3_06b_base.safetensors",),
            },
            "VAELoader": {
                "vae_name": ("qwen_image_vae.safetensors",),
            },
            "ModelPatchLoader": {
                "name": (
                    "anima_kawai_inpaint_lllite.safetensors",
                    ANIMA_REFERENCE_PATCH_FILENAME,
                )
            },
        },
        model_patch_attestations={
            "anima_kawai_inpaint_lllite.safetensors": ComfyModelPatchAttestation(
                model_patch_name="anima_kawai_inpaint_lllite.safetensors",
                sha256="0f434b2ec4d636be2bb3344c3426e6cc65e27223f3e9a5acfdef7bf064194384",
                cond_in_channels=4,
                inpaint_masked_input=True,
            ),
        },
    )


def _anima_selection() -> dict[str, Any]:
    return {
        "executor_kind": "comfy",
        "image_model_selection_id": "ims_anima123",
        "model_id": "imd_anima123",
        "provider_model_id": "anima-base-v1.0.safetensors",
        "settings": {},
    }


def test_anytest_metadata_is_not_inpaint_capability() -> None:
    from generation_studio.body_repair import (
        SAM3D_INT8_MODEL,
        inspect_body_repair_capability,
    )

    capabilities = _body_graph_capabilities()
    anytest = ComfyModelPatchAttestation(
        model_patch_name="anima-lllite-any-test-like-v2.safetensors",
        sha256="a" * 64,
        cond_in_channels=3,
        inpaint_masked_input=False,
    )
    result = inspect_body_repair_capability(
        capabilities,
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
        inpaint_patch_attestation=anytest,
    )
    assert result.anima_inpaint_ready is False


def test_public_anima_catalog_does_not_advertise_body_repair_inpaint() -> None:
    from generation_studio.image_catalog import ImageCatalogRegistry

    registry = ImageCatalogRegistry(
        capabilities=_body_graph_capabilities(),
        novelai_credential_configured=False,
    )
    selection = next(
        item
        for item in registry.snapshot().selections
        if item.label == "Anima Cat Tower v0.1"
    )
    assert selection.structured_capabilities.inpaint_mode == "unsupported"
    assert all(
        "inpaint" not in control.control_id.lower()
        for control in selection.controls
    )


def test_resolved_anima_selection_projects_available_true() -> None:
    from generation_studio.image_catalog import (
        ImageCatalogRegistry,
        body_repair_anima_selection_id,
    )

    registry = ImageCatalogRegistry(
        capabilities=_body_graph_capabilities(),
        novelai_credential_configured=False,
    )
    resolved = registry.resolve(
        {
            "image_model_selection_id": body_repair_anima_selection_id(),
            "generation_settings": {},
        }
    )
    assert resolved.model_dump(mode="json")["available"] is True


@pytest.mark.asyncio
async def test_api_selection_resolution_projects_available_true() -> None:
    from apps.api.main import _resolve_image_selection
    from generation_studio.image_catalog import (
        ImageCatalogRegistry,
        body_repair_anima_selection_id,
    )
    from generation_studio.security import FakeScopeResolver

    scope = _scope()
    registry = ImageCatalogRegistry(
        capabilities=_body_graph_capabilities(),
        novelai_credential_configured=False,
    )
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=scope,
        adapter=_body_graph_adapter(),
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
    )
    resolved, _catalog = await _resolve_image_selection(
        app.state.studio,
        body_repair_anima_selection_id(),
        {},
    )
    assert resolved["available"] is True


@pytest.mark.asyncio
async def test_unavailable_registry_still_returns_workflow_unavailable_503() -> None:
    from fastapi import HTTPException
    from generation_studio.image_catalog import (
        ImageAvailabilityIssue,
        body_repair_anima_selection_id,
    )
    from generation_studio.security import FakeScopeResolver

    selection_id = body_repair_anima_selection_id()
    issue = ImageAvailabilityIssue(
        code="workflow_unavailable",
        message="Builtin Comfy image workflow is unavailable.",
        action="verify_workflow",
        retryable=True,
    )

    class UnavailableRegistry:
        def snapshot(self) -> dict[str, Any]:
            return {
                "selections": [
                    {
                        "image_model_selection_id": selection_id,
                        "executor_kind": "comfy",
                        "available": False,
                        "issues": [issue.model_dump(mode="json")],
                    }
                ],
                "defaults": {"image_model_selection_id": selection_id},
            }

        def resolve(self, _request: Mapping[str, Any]) -> None:
            error = ValueError("selected image model is unavailable")
            error.issue = issue  # type: ignore[attr-defined]
            raise error

    scope = _scope()
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=scope,
        adapter=_body_graph_adapter(),
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=UnavailableRegistry(),
    )
    from apps.api.main import _resolve_image_selection

    with pytest.raises(HTTPException) as caught:
        await _resolve_image_selection(app.state.studio, selection_id, {})
    assert caught.value.status_code == 503
    assert caught.value.detail["code"] == "workflow_unavailable"


def test_inpaint_v2_exact_live_attestation_enables_inpaint_capability() -> None:
    from generation_studio.body_repair import (
        ANIMA_INPAINT_PATCH_FILENAME,
        ANIMA_INPAINT_PATCH_SHA256,
        SAM3D_INT8_MODEL,
        inspect_body_repair_capability,
    )

    result = inspect_body_repair_capability(
        _body_graph_capabilities(),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
        inpaint_patch_attestation=ComfyModelPatchAttestation(
            model_patch_name=ANIMA_INPAINT_PATCH_FILENAME,
            sha256=ANIMA_INPAINT_PATCH_SHA256,
            cond_in_channels=4,
            inpaint_masked_input=True,
        ),
    )
    assert result.anima_inpaint_ready is True


def test_inpaint_v2_requires_live_modelpatch_enum() -> None:
    from generation_studio.body_repair import (
        ANIMA_INPAINT_PATCH_FILENAME,
        ANIMA_INPAINT_PATCH_SHA256,
    )

    capabilities = _body_graph_capabilities()
    enum_without_inpaint = {
        **capabilities.node_input_enums,
        "ModelPatchLoader": {"name": (ANIMA_REFERENCE_PATCH_FILENAME,)},
    }
    missing_live_enum = replace(
        capabilities,
        node_input_enums=enum_without_inpaint,
    )
    attestation = ComfyModelPatchAttestation(
        model_patch_name=ANIMA_INPAINT_PATCH_FILENAME,
        sha256=ANIMA_INPAINT_PATCH_SHA256,
        cond_in_channels=4,
        inpaint_masked_input=True,
    )

    with pytest.raises(ImageWorkflowBindingError, match="missing"):
        bind_anima_body_repair_graph(
            build_anima_image_graph(),
            selection=_anima_selection(),
            settings={"positive_prompt": "repair", "sampler_name": "euler", "scheduler": "normal"},
            capabilities=missing_live_enum,
            runtime_bindings=ANIMA_RUNTIME_BINDINGS,
            source_image_name="source.png",
            binary_mask_image_name="binary-mask.png",
            soft_mask_image_name="soft-mask.png",
            inpaint_patch_attestation=attestation,
            repair_strength=1.0,
            denoise=0.65,
            structure_guide_enabled=False,
            structure_image_name=None,
            structure_strength=0.55,
        )


def _write_test_safetensors(path: Path, metadata: Mapping[str, Any]) -> str:
    header = json.dumps({"__metadata__": dict(metadata)}, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_inpaint_v2_attestation_uses_comfy_search_order_winner(tmp_path: Path) -> None:
    from generation_studio.body_repair import ANIMA_INPAINT_PATCH_FILENAME

    root = tmp_path / "portable"
    comfy_ui = root / "ComfyUI"
    default_dir = comfy_ui / "models" / "model_patches"
    extra_dir = root / "operator_models" / "patches"
    default_dir.mkdir(parents=True)
    extra_dir.mkdir(parents=True)
    (comfy_ui / "folder_paths.py").write_text("# test root\n", encoding="utf-8")
    (root / "extra_model_paths.yaml").write_text(
        "operator:\n"
        "  is_default: true\n"
        f"  base_path: {root.as_posix()}\n"
        "  model_patches: operator_models/patches\n",
        encoding="utf-8",
    )

    fallback_hash = _write_test_safetensors(
        default_dir / ANIMA_INPAINT_PATCH_FILENAME,
        {"cond_in_channels": "3", "inpaint_masked_input": "false"},
    )
    winner_hash = _write_test_safetensors(
        extra_dir / ANIMA_INPAINT_PATCH_FILENAME,
        {"cond_in_channels": "4", "inpaint_masked_input": "true"},
    )
    capabilities = replace(
        _body_graph_capabilities(),
        node_input_enums={
            **_body_graph_capabilities().node_input_enums,
            "ModelPatchLoader": {
                "name": (ANIMA_INPAINT_PATCH_FILENAME,),
            },
        },
    )

    attestation = comfy_model_patch_attestation(
        capabilities,
        ANIMA_INPAINT_PATCH_FILENAME,
        environ={"GENERATION_STUDIO_COMFY_ROOT": str(root)},
    )
    assert attestation is not None
    assert attestation.sha256 == winner_hash
    assert attestation.sha256 != fallback_hash
    assert attestation.cond_in_channels == 4
    assert attestation.inpaint_masked_input is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("sha256", "a" * 64),
        ("cond_in_channels", 3),
        ("inpaint_masked_input", False),
        ("model_patch_name", "anima-lllite-any-test-like-v2.safetensors"),
    ],
)
def test_inpaint_capability_requires_exact_attestation(field: str, value: Any) -> None:
    from generation_studio.body_repair import (
        ANIMA_INPAINT_PATCH_FILENAME,
        ANIMA_INPAINT_PATCH_SHA256,
        SAM3D_INT8_MODEL,
        inspect_body_repair_capability,
    )

    correct = ComfyModelPatchAttestation(
        model_patch_name=ANIMA_INPAINT_PATCH_FILENAME,
        sha256=ANIMA_INPAINT_PATCH_SHA256,
        cond_in_channels=4,
        inpaint_masked_input=True,
    )
    bad = replace(correct, **{field: value})
    result = inspect_body_repair_capability(
        _body_graph_capabilities(),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
        inpaint_patch_attestation=bad,
    )
    assert result.anima_inpaint_ready is False


def test_body_repair_graph_uses_binary_mask_only_for_inpaint_patch() -> None:
    graph = bind_anima_body_repair_graph(
        build_anima_image_graph(),
        selection=_anima_selection(),
        settings={
            "positive_prompt": "repair",
            "negative_prompt": "blurry",
            "width": 768,
            "height": 768,
            "sampler_name": "euler",
            "scheduler": "normal",
        },
        capabilities=_body_graph_capabilities(),
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
        source_image_name="source.png",
        binary_mask_image_name="binary-mask.png",
        soft_mask_image_name="soft-mask.png",
        inpaint_patch_attestation=ComfyModelPatchAttestation(
            model_patch_name="anima_kawai_inpaint_lllite.safetensors",
            sha256="0f434b2ec4d636be2bb3344c3426e6cc65e27223f3e9a5acfdef7bf064194384",
            cond_in_channels=4,
            inpaint_masked_input=True,
        ),
        repair_strength=1.0,
        denoise=0.65,
        structure_guide_enabled=True,
        structure_image_name="structure.png",
        structure_strength=0.55,
    )
    assert graph["27"]["inputs"]["name"] == "anima_kawai_inpaint_lllite.safetensors"
    assert graph["28"]["inputs"]["mask"] == ["22", 0]
    assert graph["7"]["inputs"]["latent_image"] == ["26", 0]
    assert graph["30"]["inputs"]["name"] == "anima-lllite-any-test-like-v2.safetensors"
    assert "mask" not in graph["31"]["inputs"]


def test_normal_anima_graph_has_no_body_repair_nodes() -> None:
    capabilities = _body_graph_capabilities()
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection=_anima_selection(),
        settings={"positive_prompt": "normal", "sampler_name": "euler", "scheduler": "normal"},
        capabilities=capabilities,
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
    )
    assert set(graph) == {str(index) for index in range(1, 10)}
    assert graph["7"]["inputs"]["model"] == ["1", 0]


def test_existing_anima_lllite_reference_still_has_no_mask() -> None:
    from dataclasses import replace
    capabilities = _body_graph_capabilities()
    capabilities = replace(capabilities, node_input_enums={**capabilities.node_input_enums, "UNETLoader": {"unet_name": ("animaCatTower_v01.safetensors",)}})
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection={**_anima_selection(), "provider_model_id": "animaCatTower_v01.safetensors"},
        settings={
            "reference_mode": "anima_lllite",
            "reference_patch_id": "anima_lllite_v1",
            "sampler_name": "euler",
            "scheduler": "normal",
        },
        capabilities=capabilities,
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
        reference_image_name="reference.png",
    )
    assert graph["12"]["inputs"].get("mask") is None
