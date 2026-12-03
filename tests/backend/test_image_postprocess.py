from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from generation_studio.auto_censor import AutoCensorError
from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter
from generation_studio.domain import AssetMetadata, MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_postprocess import (
    AUTO_MOSAIC_FAILURE_CODE,
    AUTO_MOSAIC_NO_MASK,
    AutoMosaicSettings,
    ImagePostprocessError,
    process_generated_image,
    public_scalar_provenance,
    resolve_auto_mosaic_settings,
)
from generation_studio.image_workflows import builtin_sdxl_workflow_definition
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowRegistry
from PIL import Image

from apps.api.main import create_app
from apps.worker import runner as worker_runner
from apps.worker.runner import StudioWorker, WorkerConfig


def _png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _source() -> bytes:
    image = Image.new("RGBA", (32, 16))
    for y in range(image.height):
        for x in range(image.width):
            image.putpixel((x, y), (x * 7, y * 13, (x + y) * 3, 255))
    return _png(image)


def _mask(*, selected: bool = True) -> bytes:
    image = Image.new("L", (32, 16), 0)
    if selected:
        for y in range(image.height):
            for x in range(16):
                image.putpixel((x, y), 255)
    return _png(image)


def test_auto_mosaic_defaults_off_and_does_not_inherit_detailer_or_hires() -> None:
    settings = resolve_auto_mosaic_settings(
        {
            "detailer": {"enabled": True},
            "hires": {"enabled": True},
        }
    )
    assert settings == AutoMosaicSettings()
    source = _source()
    result = process_generated_image(source, settings=settings, detector=lambda *_: (_ for _ in ()).throw(AssertionError()))
    assert result.status == "disabled"
    assert result.content == source
    assert result.original_checksum == result.output_checksum


def test_auto_mosaic_applies_existing_mosaic_logic_and_tracks_lineage() -> None:
    source = _source()
    calls: list[tuple[bytes, str]] = []

    def detector(content: bytes, preset_id: str) -> bytes:
        calls.append((content, preset_id))
        return _mask()

    result = process_generated_image(
        source,
        settings=AutoMosaicSettings(enabled=True, preset_id="default", block_size=4),
        detector=detector,
    )
    assert calls == [(source, "default")]
    assert result.status == "applied"
    assert result.changed is True
    assert result.step_order == ("generate", "auto_mosaic")
    details = result.provenance["image_postprocess"]
    assert details["source_checksum"] == result.original_checksum
    assert details["output_checksum"] == result.output_checksum
    assert details["block_size"] == 4

    with Image.open(BytesIO(result.content)) as output, Image.open(BytesIO(source)) as original:
        # The unselected half is byte-for-byte equivalent at pixel level, while
        # the selected half is changed by the mosaic stage.
        assert [output.getpixel((x, 4)) for x in range(16, 32)] == [original.getpixel((x, 4)) for x in range(16, 32)]
        assert output.getpixel((2, 4)) != original.getpixel((2, 4))


def test_auto_mosaic_empty_mask_is_a_successful_no_mask_result() -> None:
    source = _source()
    result = process_generated_image(
        source,
        settings=AutoMosaicSettings(enabled=True),
        detector=lambda *_: _mask(selected=False),
    )
    assert result.status == AUTO_MOSAIC_NO_MASK
    assert result.content == source
    assert result.original_checksum == result.output_checksum
    assert result.step_order == ("generate", "auto_mosaic")
    assert result.provenance["image_postprocess"]["status"] == AUTO_MOSAIC_NO_MASK


def test_auto_mosaic_explicit_no_detection_code_is_distinct_from_failure() -> None:
    source = _source()

    def detector(*_args: object) -> bytes:
        raise AutoCensorError("no_detection")

    result = process_generated_image(source, settings=AutoMosaicSettings(enabled=True), detector=detector)
    assert result.status == AUTO_MOSAIC_NO_MASK
    assert result.content == source


def test_auto_mosaic_detection_failure_does_not_return_base_image() -> None:
    source = _source()

    def detector(*_args: object) -> bytes:
        raise AutoCensorError("engine_unavailable")

    with pytest.raises(ImagePostprocessError) as raised:
        process_generated_image(source, settings=AutoMosaicSettings(enabled=True), detector=detector)
    assert raised.value.code == AUTO_MOSAIC_FAILURE_CODE


def test_auto_mosaic_scalar_provenance_is_asset_metadata_safe_and_off_is_empty() -> None:
    source = _source()
    applied = process_generated_image(
        source,
        settings=AutoMosaicSettings(enabled=True),
        detector=lambda *_: _mask(),
    )
    scalar = public_scalar_provenance(applied)
    assert scalar["image_postprocess_status"] == "applied"
    assert json.loads(scalar["image_postprocess_step_order"]) == ["generate", "auto_mosaic"]
    assert all(isinstance(value, str) for value in scalar.values())
    metadata = AssetMetadata(
        asset_id="ast_scalar_provenance",
        workspace_id="wsp_scalar_provenance",
        project_id="prj_scalar_provenance",
        checksum=applied.output_checksum,
        mime_type=applied.mime_type,
        byte_size=len(applied.content),
        width=applied.width,
        height=applied.height,
        storage_key="objects/sha256/aa/bb/" + applied.output_checksum,
        provenance=scalar,
    )
    assert metadata.provenance == scalar
    disabled = process_generated_image(source, settings=AutoMosaicSettings(enabled=False))
    assert public_scalar_provenance(disabled) == {}


def test_auto_mosaic_settings_are_strict_and_flat() -> None:
    assert resolve_auto_mosaic_settings({"auto_mosaic_enabled": True}).enabled is True
    assert resolve_auto_mosaic_settings({"image_selection": {"settings": {"auto_mosaic_enabled": True}}}).enabled is True
    assert resolve_auto_mosaic_settings({"auto_mosaic": {"enabled": True, "preset_id": "safe", "block_size": 8}}) == AutoMosaicSettings(True, "safe", 8)
    with pytest.raises((TypeError, ValueError)):
        resolve_auto_mosaic_settings({"auto_mosaic": {"enabled": "true"}})
    with pytest.raises(ValueError):
        resolve_auto_mosaic_settings({"auto_mosaic": {"enabled": True, "block_size": 1}})


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


async def _worker_and_run(tmp_path, request: dict[str, object]):
    owner_scope = _scope()
    scope = owner_scope.model_copy(update={"role": MembershipRole.WORKER})
    request = {
        "image_selection": {
            "image_model_selection_id": opaque_id("ims"),
            "engine_id": opaque_id("ien"),
            "family_id": opaque_id("ifm"),
            "model_id": opaque_id("imd"),
            "settings": {},
        },
        **request,
    }
    queue = InMemoryRunQueue()
    created = await queue.create_run(owner_scope, request, idempotency_key="auto-mosaic-worker-01")
    lease = await queue.claim_next(scope, "wrk_auto_mosaic")
    assert lease is not None
    await queue.start(scope, lease)
    run = await queue.get_run(scope, created.run.run_id)
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope,
        WorkerConfig("wrk_auto_mosaic"),
    )
    return worker, run, lease


@pytest.mark.asyncio
async def test_worker_postprocess_keeps_real_bytes_and_lease_for_auto_mosaic(monkeypatch, tmp_path) -> None:
    source = _source()
    calls: list[bytes] = []
    real_process = process_generated_image

    def fake_process(content: bytes, *, mime_type: str, settings: AutoMosaicSettings):
        calls.append(content)
        return real_process(content, mime_type=mime_type, settings=settings, detector=lambda *_: _mask())

    monkeypatch.setattr(worker_runner, "process_generated_image", fake_process)
    worker, run, lease = await _worker_and_run(
        tmp_path,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "auto_mosaic": {"enabled": True, "block_size": 4},
        },
    )
    refreshed_lease, result = await worker._postprocess_generated_image(run, lease, source, "image/png")
    assert refreshed_lease.run_id == lease.run_id
    assert calls == [source]
    assert result is not None and result.status == "applied"
    assert result.content != source


@pytest.mark.asyncio
async def test_worker_postprocess_cancel_does_not_publish_detector_result(monkeypatch, tmp_path) -> None:
    started = threading.Event()

    def blocking_process(content: bytes, *, mime_type: str, settings: AutoMosaicSettings):
        del content, mime_type, settings
        started.set()
        time.sleep(1)
        raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE)

    monkeypatch.setattr(worker_runner, "process_generated_image", blocking_process)
    worker, run, lease = await _worker_and_run(
        tmp_path,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "auto_mosaic": {"enabled": True},
        },
    )
    worker._remote_heartbeat_interval = lambda: 0.01
    operation = asyncio.create_task(worker._postprocess_generated_image(run, lease, _source(), "image/png"))
    await asyncio.to_thread(started.wait, 1)
    await worker.store.cancel(worker.scope, run.run_id)
    refreshed_lease, result = await asyncio.wait_for(operation, timeout=2)
    assert refreshed_lease.run_id == run.run_id
    assert result is None
    final = await worker.store.get_run(worker.scope, run.run_id)
    assert final.status.value == "cancelled"
    assert final.output_version_id is None


@pytest.mark.asyncio
async def test_pose_structure_reference_stages_one_scoped_asset(tmp_path) -> None:
    owner_scope = _scope()
    worker_scope = owner_scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    adapter = FakeComfyAdapter()
    worker = StudioWorker(
        queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig("wrk_pose_structure"),
    )
    asset_id = opaque_id("ast")
    cas = storage.ingest(_source(), mime_type="image/png")
    await queue.create_asset(
        owner_scope,
        {
            "asset_id": asset_id,
            "workspace_id": owner_scope.workspace_id,
            "project_id": owner_scope.project_id,
            "checksum": cas.checksum,
            "mime_type": cas.mime_type,
            "byte_size": cas.byte_size,
            "storage_key": cas.storage_key,
            "state": "ready",
        },
    )
    selection = {
        "image_model_selection_id": opaque_id("ims"),
        "engine_id": opaque_id("ien"),
        "family_id": opaque_id("ifm"),
        "model_id": opaque_id("imd"),
        "settings": {"controlnet_enabled": True},
    }
    created = await queue.create_run(
        owner_scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "image_selection": selection,
            "input_asset_ids": [asset_id],
            "attachment_roles": {asset_id: "pose"},
        },
        idempotency_key="pose-structure-stage-01",
    )
    lease = await queue.claim_next(worker_scope, "wrk_pose_structure")
    assert lease is not None
    await queue.start(worker_scope, lease)
    run = await queue.get_run(worker_scope, created.run.run_id)
    resolved = worker._pose_structure_reference_asset_id(run, run.request_json)
    assert resolved == asset_id
    staged = await worker._stage_pose_structure_reference_input(run, resolved)
    assert staged in adapter.staged_inputs
    assert adapter.staged_inputs[staged] == _source()
    assert asset_id not in staged


@pytest.mark.asyncio
async def test_api_pose_run_reaches_worker_without_inpaint_pair_resolution(tmp_path) -> None:
    owner_scope = _scope()
    worker_scope = owner_scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)

    class PoseAdapter(FakeComfyAdapter):
        async def capabilities(self):
            base = await super().capabilities()
            return replace(
                base,
                node_inputs={
                    **base.node_inputs,
                    "LoadImage": ("image",),
                    "ControlNetLoader": ("control_net_name",),
                    "ControlNetApplyAdvanced": (
                        "positive",
                        "negative",
                        "control_net",
                        "image",
                        "strength",
                        "start_percent",
                        "end_percent",
                        "vae",
                    ),
                },
            )

    adapter = PoseAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        extra_node_classes=("LoadImage", "ControlNetLoader", "ControlNetApplyAdvanced"),
        extra_node_input_enums={
            "ControlNetLoader": {
                "control_net_name": ("control/CN-anytest4_illustrious2_A.safetensors",),
            }
        },
    )
    capabilities = await adapter.capabilities()
    catalog = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    public = next(item for item in catalog.snapshot().selections if item.executor_kind == "comfy")

    asset_id = opaque_id("ast")
    cas = storage.ingest(_source(), mime_type="image/png")
    await queue.create_asset(
        owner_scope,
        AssetMetadata(
            asset_id=asset_id,
            workspace_id=owner_scope.workspace_id,
            project_id=owner_scope.project_id or "",
            checksum=cas.checksum,
            mime_type=cas.mime_type,
            byte_size=cas.byte_size,
            width=cas.width,
            height=cas.height,
            storage_key=cas.storage_key,
            state="ready",
        ).model_dump(mode="json"),
    )
    workflows = WorkflowRegistry()
    workflow = workflows.register(
        builtin_sdxl_workflow_definition(),
        definition_id="wfd_builtin_image_sdxl",
    )
    app = create_app(
        queue=queue,
        scope=owner_scope,
        auth_resolver=FakeScopeResolver(owner_scope),
        adapter=adapter,
        storage=storage,
        workflow_registry=workflows,
        image_catalog=catalog,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "pose worker regression",
                "idempotency_key": "pose-worker-regression-01",
                "image_model_selection_id": public.image_model_selection_id,
                "generation_settings": {"controlnet_enabled": True},
                "input_asset_ids": [asset_id],
                "attachment_roles": {asset_id: "pose_structure"},
            },
        )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    run = await queue.get_run(owner_scope, run_id)
    assert run.request_json["workflow_version_id"] == workflow.version_id

    worker = StudioWorker(
        queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig("wrk_pose_worker_regression"),
        workflow_registry=workflows,
    )
    assert await worker.run_once() == run_id
    completed = await queue.get_run(worker_scope, run_id)
    assert completed.status.value == "succeeded"
    assert len(adapter.staged_inputs) == 1
    graph = next(iter(adapter.prompts.values())).graph
    staged_reference = next(
        node["inputs"]["image"]
        for node in graph.values()
        if node["class_type"] == "LoadImage"
    )
    assert staged_reference in adapter.staged_inputs
    assert graph["7"]["inputs"]["images"] != ["13", 0]
    assert any(node["class_type"] == "ControlNetApplyAdvanced" for node in graph.values())
    assert not any(node["class_type"] == "ImageToMask" for node in graph.values())


def test_pose_structure_reference_requires_controlnet_switch(tmp_path) -> None:
    scope = _scope()
    worker = StudioWorker(
        InMemoryRunQueue(),
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_pose_structure_invalid"),
    )
    from types import SimpleNamespace

    run = SimpleNamespace(input_asset_ids=("ast_pose_structure",))
    with pytest.raises(ComfyAdapterError) as raised:
        worker._pose_structure_reference_asset_id(
            run,
            {
                "attachment_roles": {"ast_pose_structure": "pose"},
                "image_selection": {"settings": {"controlnet_enabled": False}},
            },
        )
    assert getattr(raised.value, "code", None) == "unsupported_reference_mode"
