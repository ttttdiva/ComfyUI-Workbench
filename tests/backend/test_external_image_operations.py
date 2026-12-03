"""合成CASと既存Runで外部制作契約のpin・事前拒否・結果を確認する。"""

from __future__ import annotations

import asyncio
import io

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import (
    MembershipRole,
    RunStatus,
    ScopeContext,
    ScopeViolation,
    opaque_id,
)
from generation_studio.preset import InMemoryPresetStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from PIL import Image
from pydantic import ValidationError

from apps.api.external_image_contracts import ExternalImageOperation
from apps.api.external_images import resolve_external_operation
from apps.api.image_generation_contracts import ExternalImageGenerationRequest
from apps.api.main import create_app


def scope():
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def png(width=512, height=512, color="cyan"):
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, format="PNG")
    return out.getvalue()


async def asset(queue, storage, current_scope, *, width=512, height=512, color="cyan"):
    obj = storage.ingest(
        png(width, height, color), mime_type="image/png", width=width, height=height
    )
    await queue.create_asset(
        current_scope,
        {
            "asset_id": obj.asset_id,
            "workspace_id": current_scope.workspace_id,
            "project_id": current_scope.project_id,
            "checksum": obj.checksum,
            "mime_type": obj.mime_type,
            "byte_size": obj.byte_size,
            "storage_key": obj.storage_key,
            "width": width,
            "height": height,
            "state": "ready",
        },
    )
    return obj


def operation_payload(source):
    return {
        "input_asset_ids": [source.asset_id],
        "reference_frames": [
            {
                "input_asset_id": source.asset_id,
                "role": "source",
                "provenance": {
                    "project_id": "cine-project-01",
                    "asset_version_id": "version-immutable-01",
                    "checksum": source.checksum,
                    "source_frame": 42,
                    "fps_num": 24,
                    "fps_den": 1,
                },
            }
        ],
    }


@pytest.mark.asyncio
async def test_bbox_resolves_exact_cas_and_normalizes_source_pixels(tmp_path):
    queue, storage, current_scope = InMemoryRunQueue(), CasStorage(tmp_path), scope()
    source = await asset(queue, storage, current_scope)
    operation = ExternalImageOperation.model_validate(
        {
            **operation_payload(source),
            "spatial": {
                "kind": "bbox",
                "reference_input_asset_id": source.asset_id,
                "coordinate_space": "source_pixels",
                "x": 128,
                "y": 64,
                "width": 256,
                "height": 128,
            },
        }
    )
    result = await resolve_external_operation(
        operation,
        scope=current_scope,
        run_store=queue,
        storage=storage,
        prompt="Change the selected area",
    )
    region = result["image_semantics"].region_plan.regions[0]
    assert region.source_box.model_dump() == {"x": 0.25, "y": 0.125, "width": 0.5, "height": 0.25}
    assert region.target_box == region.source_box
    assert region.operation == "replace"
    assert result["input_asset_ids"] == (source.asset_id,)
    assert not queue._runs


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["checksum", "bounds", "cas_bytes", "cross_scope"])
async def test_stale_or_untrusted_source_is_rejected(tmp_path, failure):
    queue, storage, current_scope = InMemoryRunQueue(), CasStorage(tmp_path), scope()
    source = await asset(queue, storage, current_scope)
    payload = operation_payload(source)
    if failure == "checksum":
        payload["reference_frames"][0]["provenance"]["checksum"] = "a" * 64
    elif failure == "bounds":
        payload["spatial"] = {
            "kind": "bbox",
            "reference_input_asset_id": source.asset_id,
            "coordinate_space": "source_pixels",
            "x": 500,
            "y": 0,
            "width": 64,
            "height": 64,
        }
    elif failure == "cas_bytes":
        (storage.root / source.storage_key).write_bytes(b"tampered synthetic bytes")
    else:
        current_scope = current_scope.model_copy(update={"project_id": opaque_id("prj")})
    with pytest.raises((ValueError, ScopeViolation)):
        await resolve_external_operation(
            ExternalImageOperation.model_validate(payload),
            scope=current_scope,
            run_store=queue,
            storage=storage,
            prompt="Synthetic",
        )
    assert not queue._runs


@pytest.mark.asyncio
async def test_mask_has_distinct_checksum_and_matching_actual_dimensions(tmp_path):
    queue, storage, current_scope = InMemoryRunQueue(), CasStorage(tmp_path), scope()
    source = await asset(queue, storage, current_scope)
    mask = await asset(queue, storage, current_scope, color="white")
    payload = {
        **operation_payload(source),
        "spatial": {
            "kind": "mask",
            "reference_input_asset_id": source.asset_id,
            "mask_input_asset_id": mask.asset_id,
            "mask_checksum": mask.checksum,
            "coordinate_space": "source_pixels",
        },
    }
    result = await resolve_external_operation(
        ExternalImageOperation.model_validate(payload),
        scope=current_scope,
        run_store=queue,
        storage=storage,
        prompt="Synthetic mask edit",
    )
    assert result["image_semantics"].inpaint.mask_asset_id == mask.asset_id
    assert result["input_asset_ids"] == (source.asset_id, mask.asset_id)
    bad_mask = await asset(queue, storage, current_scope, width=256, color="white")
    payload["spatial"].update(
        mask_input_asset_id=bad_mask.asset_id, mask_checksum=bad_mask.checksum
    )
    with pytest.raises(ValueError, match="dimensions"):
        await resolve_external_operation(
            ExternalImageOperation.model_validate(payload),
            scope=current_scope,
            run_store=queue,
            storage=storage,
            prompt="Synthetic",
        )
    payload["spatial"].update(mask_input_asset_id=mask.asset_id, mask_checksum="b" * 64)
    with pytest.raises(ValueError, match="checksum"):
        await resolve_external_operation(
            ExternalImageOperation.model_validate(payload),
            scope=current_scope,
            run_store=queue,
            storage=storage,
            prompt="Synthetic",
        )


@pytest.mark.parametrize(
    "value",
    [
        {"width": 1280, "height": 720},
        {"seed": True},
        {"batch_size": 5},
        {"input_asset_ids": ["https://example.com/frame.png"]},
        {"path": "D:/private/frame.png"},
        {"spatial": {"kind": "range"}},
    ],
)
def test_contract_rejects_unknown_or_unsupported_shape(value):
    with pytest.raises(ValidationError):
        ExternalImageOperation.model_validate(value)


def client_and_request(tmp_path, *, adapter=None):
    current_scope, queue, store = scope(), InMemoryRunQueue(), InMemoryPresetStore()
    storage = CasStorage(tmp_path)
    client = TestClient(
        create_app(
            queue=queue,
            scope=current_scope,
            auth_resolver=FakeScopeResolver(current_scope),
            preset_store=store,
            adapter=adapter or FakeComfyAdapter(checkpoint_names=("test-model.safetensors",)),
            storage=storage,
        )
    )
    selection = next(
        item
        for item in client.get("/api/v1/image-generation/catalog").json()["selections"]
        if item["executor_kind"] == "comfy"
    )
    preset = store.create(
        current_scope,
        {
            "name": "合成外部Preset",
            "prompt": {"positive": "synthetic character"},
            "model_family": "image",
            "model_id": selection["image_model_selection_id"],
            "generation_settings": {"steps": 2, "width": 512, "height": 512, "seed": 42},
        },
    )
    request = {
        "preset": {"preset_id": preset.preset_id},
        "prompt_overlay": {"positive": "smile"},
        "provenance": {"origin_system": "cinegraph", "candidate_id": "candidate-01"},
        "idempotency_key": "cinegraph:synthetic:01",
    }
    return client, queue, store, storage, current_scope, request


def test_preflight_seed_size_overrides_are_exact_and_no_run_is_allocated(tmp_path):
    client, queue, store, _storage, _scope, request = client_and_request(tmp_path)
    request["image_semantics"] = {"width": 768, "height": 512, "seed": 12345}
    preflight = client.post("/api/v1/external/image-generations/preflight", json=request)
    assert preflight.status_code == 200, preflight.text
    assert preflight.json()["max_candidates"] == 1
    assert preflight.json()["effective_settings"]["seed"] == 12345
    assert not queue._runs
    response = client.post("/api/v1/external/image-generations", json=request)
    assert response.status_code == 202, response.text
    run = queue._runs[response.json()["run_id"]]
    assert run.request_json["generation_settings"]["width"] == 768
    assert run.request_json["generation_settings"]["height"] == 512
    assert run.request_json["seed"] == 12345
    assert run.request_json["generation_settings"]["steps"] == 2
    assert response.json()["operation"]["seed"] == 12345
    store.patch(
        _scope,
        request["preset"]["preset_id"],
        {"generation_settings": {"steps": 3}},
        expected_revision=1,
    )
    assert (
        client.post("/api/v1/external/image-generations", json=request).json()["run_id"]
        == run.run_id
    )
    changed = {**request, "image_semantics": {"width": 768, "height": 512, "seed": 12346}}
    assert client.post("/api/v1/external/image-generations", json=changed).status_code == 409
    assert len(queue._runs) == 1


@pytest.mark.parametrize(
    "operation",
    [
        {"batch_size": 2},
        {
            "temporal": {
                "kind": "range",
                "start_frame": 42,
                "end_frame": 66,
                "fps_num": 24,
                "fps_den": 1,
            }
        },
        {"width": 1280, "height": 720},
    ],
)
def test_unsupported_controls_are_rejected_before_run_submission(tmp_path, operation):
    client, queue, _store, _storage, _scope, request = client_and_request(tmp_path)
    for endpoint in (
        "/api/v1/external/image-generations/preflight",
        "/api/v1/external/image-generations",
    ):
        response = client.post(endpoint, json={**request, "image_semantics": operation})
        assert response.status_code == 422, response.text
        assert not queue._runs


def test_reference_unsupported_by_preset_is_rejected_before_enqueue(tmp_path):
    client, queue, _store, storage, current_scope, request = client_and_request(tmp_path)
    source = asyncio.run(asset(queue, storage, current_scope))
    response = client.post(
        "/api/v1/external/image-generations",
        json={**request, "image_semantics": operation_payload(source)},
    )
    assert response.status_code == 422, response.text
    assert not queue._runs


def test_result_dimensions_and_checksums_are_read_from_cas_not_request(tmp_path):
    client, queue, _store, storage, current_scope, request = client_and_request(tmp_path)
    response = client.post("/api/v1/external/image-generations", json=request)
    assert response.status_code == 202, response.text
    source = asyncio.run(asset(queue, storage, current_scope, width=321, height=123))
    # 完了projectionだけを合成。workerの実lease/ingestは別の既存worker suite。
    run = queue._runs[response.json()["run_id"]]
    run.output_asset_ids = [source.asset_id]
    candidate = client.get(f"/api/v1/external/image-generations/{run.run_id}").json()["candidates"][
        0
    ]
    assert (candidate["width"], candidate["height"]) == (321, 123)
    assert candidate["checksum"] == source.checksum
    assert candidate["ordinal"] == 0
    assert candidate["actual_seed"] is None  # requested seed 42を実seedと推測しない。
    assert candidate["seed_provenance"] == "unreported"
    key = next(
        key for key, metadata in queue._assets.items() if metadata.asset_id == source.asset_id
    )
    queue._assets[key] = queue._assets[key].model_copy(
        update={"metadata": {"actual_seed": 12345, "actual_seed_run_id": opaque_id("run")}}
    )
    candidate = client.get(f"/api/v1/external/image-generations/{run.run_id}").json()["candidates"][
        0
    ]
    assert candidate["actual_seed"] is None  # 同checksumの別Runに属するseedを流用しない。
    queue._assets[key] = queue._assets[key].model_copy(
        update={"metadata": {"actual_seed": 12345, "actual_seed_run_id": run.run_id}}
    )
    candidate = client.get(f"/api/v1/external/image-generations/{run.run_id}").json()["candidates"][
        0
    ]
    assert candidate["actual_seed"] is None  # 同Runに見える共有Asset metadataも正本にしない。
    assert candidate["seed_provenance"] == "unreported"


@pytest.mark.asyncio
async def test_provider_reported_actual_seed_is_persisted_by_canonical_worker(tmp_path):
    from generation_studio.image_provider import FakeImageGenerationProvider

    from apps.worker.runner import StudioWorker, WorkerConfig

    current_scope, queue, storage = scope(), InMemoryRunQueue(), CasStorage(tmp_path)

    class ReportedSeedProvider(FakeImageGenerationProvider):
        async def generate(self, request):
            result = await super().generate(request)
            return result.model_copy(update={"actual_seed": 12345})

    provider = ReportedSeedProvider(output=png())
    created = await queue.create_run(
        current_scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": provider.provider_id,
            "model_id": provider.model_id,
            "prompt": "synthetic portrait",
            "input_asset_ids": [],
            "seed": 42,
        },
        idempotency_key="external:actual-seed:01",
    )
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        current_scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("synthetic-seed-worker"),
        image_provider=provider,
    )
    assert await worker.run_once() == created.run.run_id
    run = await queue.get_run(current_scope, created.run.run_id)
    assert run.status.value == "succeeded"
    output = await queue.resolve_asset_metadata(current_scope, run.output_asset_ids[0])
    assert "actual_seed" not in output.metadata
    assert (
        await queue.resolve_output_version_actual_seed(
            current_scope,
            run.output_version_id,
            expected_run_id=run.run_id,
            expected_asset_id=output.asset_id,
            expected_checksum=output.checksum,
        )
        == 12345
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault", [None, "checksum", "missing_pin", "mask_dimensions", "unbound_input"]
)
async def test_worker_rechecks_external_frame_pins_before_provider_call(tmp_path, fault):
    from generation_studio.image_provider import FakeImageGenerationProvider

    from apps.worker.runner import StudioWorker, WorkerConfig

    current_scope, queue, storage = scope(), InMemoryRunQueue(), CasStorage(tmp_path)
    source = await asset(queue, storage, current_scope)
    operation = operation_payload(source)
    inputs = [source.asset_id]
    if fault == "checksum":
        operation["reference_frames"][0]["provenance"]["checksum"] = "b" * 64
    elif fault == "missing_pin":
        operation["reference_frames"][0]["provenance"]["checksum"] = None
    elif fault == "unbound_input":
        unbound = await asset(queue, storage, current_scope, color="red")
        inputs.append(unbound.asset_id)
    elif fault == "mask_dimensions":
        mask = await asset(queue, storage, current_scope, width=256, color="white")
        inputs.append(mask.asset_id)
        operation["spatial"] = {
            "kind": "mask",
            "reference_input_asset_id": source.asset_id,
            "mask_input_asset_id": mask.asset_id,
            "mask_checksum": mask.checksum,
        }
    provider = FakeImageGenerationProvider(output=png())
    created = await queue.create_run(
        current_scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": provider.provider_id,
            "model_id": provider.model_id,
            "prompt": "synthetic external character",
            "input_asset_ids": inputs,
            "external_submission": {"operation": operation},
        },
        idempotency_key="external:worker:pin:01",
    )
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        current_scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("synthetic-pin-worker"),
        image_provider=provider,
    )
    assert await worker.run_once() == created.run.run_id
    done = await queue.get_run(current_scope, created.run.run_id)
    if fault is None:
        assert done.status.value == "succeeded"
        assert provider.requests[0].input_images[0].checksum == source.checksum
    else:
        assert done.status.value == "quarantined"
        assert done.quarantine_reason == "external_reference_stale"
        events = await queue.events(current_scope, done.run_id)
        assert events[-1]["payload"]["reason"] == "external_reference_stale"
        assert not provider.requests


def test_terminal_failure_is_returned_by_external_receipt(tmp_path):
    client, queue, _store, _storage, current_scope, request = client_and_request(tmp_path)
    response = client.post("/api/v1/external/image-generations", json=request)
    assert response.status_code == 202
    worker_scope = current_scope.model_copy(update={"role": MembershipRole.WORKER})
    lease = asyncio.run(queue.claim_next(worker_scope, "synthetic-failure-worker"))
    assert lease is not None
    asyncio.run(queue.start(worker_scope, lease))
    asyncio.run(queue.fail(worker_scope, lease, "external_reference_stale", quarantine=True))
    receipt = client.get(f"/api/v1/external/image-generations/{response.json()['run_id']}")
    assert receipt.status_code == 200
    assert receipt.json()["status"] == "quarantined"
    assert receipt.json()["error_code"] == "external_reference_stale"
    assert receipt.json()["candidates"] == []


def test_external_receipt_bounds_unknown_terminal_error_and_hides_it_while_running(tmp_path):
    client, queue, _store, _storage, _scope, request = client_and_request(tmp_path)
    response = client.post("/api/v1/external/image-generations", json=request)
    assert response.status_code == 202
    run = queue._runs[response.json()["run_id"]]
    raw_reason = r"C:\private\graph.json?token=secret"
    run.status = RunStatus.QUARANTINED
    run.quarantine_reason = raw_reason

    terminal = client.get(f"/api/v1/external/image-generations/{run.run_id}")
    assert terminal.status_code == 200, terminal.text
    assert terminal.json()["error_code"] == "generation_failed"
    assert raw_reason not in terminal.text

    run.status = RunStatus.RUNNING
    running = client.get(f"/api/v1/external/image-generations/{run.run_id}")
    assert running.status_code == 200, running.text
    assert running.json().get("error_code") is None


def test_legacy_request_digest_shape_is_unchanged():
    request = {
        "preset": {"preset_id": "pst_synthetic_01"},
        "provenance": {"origin_system": "cinegraph"},
        "idempotency_key": "legacy:digest:01",
    }
    canonical = ExternalImageGenerationRequest.model_validate(request).model_dump(
        mode="json", exclude={"idempotency_key"}
    )
    assert "image_semantics" not in canonical
    assert canonical == {
        "preset": {
            "preset_id": "pst_synthetic_01",
            "revision_policy": "latest_at_submission",
            "preset_revision_id": None,
        },
        "prompt_overlay": {"positive": "", "negative_additions": ""},
        "provenance": {
            "origin_system": "cinegraph",
            "automation_run_id": None,
            "candidate_id": None,
            "correlation_id": None,
        },
    }


async def _cpu_external_run(client, queue, storage, current_scope, request, provider):
    import hashlib
    import json

    from apps.worker.runner import StudioWorker, WorkerConfig

    pin = client.post("/api/v1/external/image-generations/preflight", json=request).json()[
        "preset_pin"
    ]
    canonical = ExternalImageGenerationRequest.model_validate(request).model_dump(
        mode="json", exclude={"idempotency_key"}
    )
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    created = await queue.create_run(
        current_scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": provider.provider_id,
            "model_id": provider.model_id,
            "prompt": "synthetic external output",
            "input_asset_ids": [],
            "seed": 42,
            "external_submission": {"preset_pin": pin, "request_digest": digest},
            "external_provenance": request["provenance"],
        },
        idempotency_key=request["idempotency_key"],
    )
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        current_scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("synthetic-external-worker"),
        image_provider=provider,
    )
    assert await worker.run_once() == created.run.run_id
    run = await queue.get_run(current_scope, created.run.run_id)
    assert run.status.value == "succeeded"
    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("preuploaded", [False, True])
async def test_deduplicated_bytes_keep_each_run_reported_seed(tmp_path, preuploaded):
    from generation_studio.image_provider import FakeImageGenerationProvider

    client, queue, _store, storage, current_scope, request = client_and_request(tmp_path)
    if preuploaded:
        await asset(queue, storage, current_scope)

    class ReportedSeed(FakeImageGenerationProvider):
        async def generate(self, request):
            result = await super().generate(request)
            return result.model_copy(
                update={"actual_seed": 111 if len(self.requests) == 1 else 222}
            )

    provider = ReportedSeed(output=png())
    runs = []
    for index in (1, 2):
        request["idempotency_key"] = f"synthetic-seed-dedup-{index}"
        runs.append(
            await _cpu_external_run(client, queue, storage, current_scope, request, provider)
        )
        replay = client.post("/api/v1/external/image-generations", json=request)
        assert replay.status_code == 202, replay.text
        assert replay.json()["candidates"][0]["actual_seed"] == index * 111
    assert runs[0].output_asset_ids == runs[1].output_asset_ids
    assert runs[0].output_version_id != runs[1].output_version_id
    for run, expected in zip(runs, (111, 222), strict=True):
        receipt = client.get(f"/api/v1/external/image-generations/{run.run_id}")
        assert receipt.status_code == 200, receipt.text
        assert receipt.json()["candidates"][0]["actual_seed"] == expected
        assert receipt.json()["candidates"][0]["seed_provenance"] == "provider_reported"
    version = queue._output_versions[runs[0].output_version_id]
    with pytest.raises(ScopeViolation):
        await queue.resolve_output_version_actual_seed(
            current_scope,
            version.output_version_id,
            expected_run_id=runs[1].run_id,
            expected_asset_id=version.asset_id,
            expected_checksum=version.checksum,
        )


@pytest.mark.asyncio
async def test_large_valid_output_has_status_and_idempotent_replay(tmp_path):
    import random
    from types import SimpleNamespace

    from generation_studio.canvas_media import resolve_canvas_image_source
    from generation_studio.image_provider import (
        IMAGE_INPUT_MAX_BYTES,
        IMAGE_OUTPUT_MAX_BYTES,
        FakeImageGenerationProvider,
    )

    client, queue, _store, storage, current_scope, request = client_and_request(tmp_path)
    image = Image.frombytes("RGB", (2048, 2048), random.Random(73).randbytes(2048 * 2048 * 3))
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=0)
    data = buf.getvalue()
    assert IMAGE_INPUT_MAX_BYTES < len(data) < IMAGE_OUTPUT_MAX_BYTES
    run = await _cpu_external_run(
        client, queue, storage, current_scope, request, FakeImageGenerationProvider(output=data)
    )
    for response in (
        client.get(f"/api/v1/external/image-generations/{run.run_id}"),
        client.post("/api/v1/external/image-generations", json=request),
    ):
        assert response.status_code in {200, 202}, response.text
        assert response.json()["status"] == "succeeded"
        candidate = response.json()["candidates"][0]
        assert (candidate["width"], candidate["height"]) == (2048, 2048)
        assert candidate["asset_id"] == run.output_asset_ids[0]
    with pytest.raises(ValueError, match="byte limit"):
        await resolve_canvas_image_source(
            current_scope,
            SimpleNamespace(
                source_type="asset", source_id=run.output_asset_ids[0], source_checksum=None
            ),
            run_store=queue,
            storage=storage,
            include_dimensions=True,
        )


@pytest.mark.parametrize("dimensions", [(768, 512), (512, 512)])
def test_local_inpaint_preflight_and_submit_share_binder_dimensions(tmp_path, dimensions):
    from tests.backend.test_local_inpaint_workflow import _adapter

    client, queue, _store, storage, current_scope, request = client_and_request(
        tmp_path, adapter=_adapter()
    )
    source = asyncio.run(asset(queue, storage, current_scope))
    mask = asyncio.run(asset(queue, storage, current_scope, color="white"))
    request["image_semantics"] = {
        **operation_payload(source),
        "width": dimensions[0],
        "height": dimensions[1],
        "spatial": {
            "kind": "mask",
            "reference_input_asset_id": source.asset_id,
            "mask_input_asset_id": mask.asset_id,
            "mask_checksum": mask.checksum,
            "coordinate_space": "source_pixels",
        },
    }
    preflight = client.post("/api/v1/external/image-generations/preflight", json=request)
    submit = client.post("/api/v1/external/image-generations", json=request)
    if dimensions == (512, 512):
        assert preflight.status_code == 200, preflight.text
        assert submit.status_code == 202, submit.text
        assert len(queue._runs) == 1
    else:
        assert preflight.status_code == submit.status_code == 422, (preflight.text, submit.text)
        assert "unsupported_reference_mode" in preflight.text
        assert not queue._runs
