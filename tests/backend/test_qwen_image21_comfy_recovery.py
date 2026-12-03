"""Native Qwen-Image-2.1 Comfy worker run/recovery contract tests.

Exercises the full worker lifecycle against a fake adapter, an
in-memory queue/store, and a fake workflow registry: fresh submit with
pre-submit runtime verification, durable prompt (query-only) recovery
that never re-stages/re-binds/re-submits, cancellation, and typed
failure paths that must never submit.  Synthetic only: no real model
files, GPU, or ComfyUI runtime are involved, and nothing here claims
runtime verification.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import (
    FencingError,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_FILENAME,
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_LORA_FILENAME,
    QWEN_IMAGE21_COMFY_PROFILES,
    QWEN_IMAGE21_COMFY_VAE_FILENAME,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_workflow_key,
)
from generation_studio.qwen_image21_comfy_workflows import (
    qwen_image21_comfy_registry_graph,
    qwen_image21_comfy_workflow_definition,
)
from generation_studio.storage import CasStorage
from generation_studio.workflow import canonical_json, definition_semantic_payload
from PIL import Image

from apps.worker.runner import StudioWorker, WorkerConfig

NORMAL = QWEN_IMAGE21_COMFY_PROFILES["qwen21-comfy-normal"]
LORA = QWEN_IMAGE21_COMFY_PROFILES["qwen21-comfy-thesealpacas-v2"]

DEFINITION_ID = "wfd_qwen_worker_test"
VERSION_ID = "wfv_qwen_worker_test"
COMPILER_VERSION = "test-compiler/1"

_NODE_CLASSES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "TextEncodeQwenImage21",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
    "LoraLoaderModelOnly",
    "LoadImage",
)

_NODE_INPUTS = {
    "UNETLoader": ("unet_name", "weight_dtype"),
    "CLIPLoader": ("clip_name", "type", "device"),
    "VAELoader": ("vae_name",),
    "TextEncodeQwenImage21": ("clip", "prompt", "negative_prompt", "resolution", "vae"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
    "KSampler": (
        "model",
        "positive",
        "negative",
        "latent_image",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
    ),
    "VAEDecode": ("samples", "vae"),
    "SaveImage": ("filename_prefix", "images"),
    "LoraLoaderModelOnly": ("model", "lora_name", "strength_model"),
    "LoadImage": ("image",),
}


def capabilities() -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="q" * 64,
        node_classes=_NODE_CLASSES,
        node_inputs=_NODE_INPUTS,
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    "qwen_image_2.1_int8_convrot.safetensors",
                    "NoctQ_V4_int8_convrot.safetensors",
                    "NoctQA_V1_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
            "LoraLoaderModelOnly": {"lora_name": (QWEN_IMAGE21_COMFY_LORA_FILENAME,)},
        },
        available=True,
    )


class Adapter(FakeComfyAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stage_calls = 0
        self.submitted_manifests = []

    async def submit(self, compiled_graph, manifest):
        self.submitted_manifests.append(manifest)
        return await super().submit(compiled_graph, manifest)

    async def capabilities(self) -> ComfyCapabilities:
        return capabilities()

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        self.stage_calls += 1
        return await super().stage_image_input(filename, data, mime)


@pytest.fixture(autouse=True)
def verified_runtime(monkeypatch):
    """Synthetic runtime proof only; the real helper is another track's."""

    calls: list[str] = []

    async def fake_verify(adapter, capabilities_arg, *, profile, hash_cache=None):
        calls.append(profile.key)
        return {"ready": True, "runtime_roots_attested": True}

    monkeypatch.setattr(
        "generation_studio.qwen_image21_comfy_runtime.verify_qwen_image21_comfy_adapter_runtime",
        fake_verify,
    )
    return calls


class FakeRegistry:
    def __init__(self, record):
        self.record = record

    def get(self, version_id, scope=None):
        assert version_id == VERSION_ID
        return self.record


def make_record(profile: QwenImage21ComfyProfile, operation: str) -> dict:
    definition = qwen_image21_comfy_workflow_definition(profile, operation)
    semantic = definition_semantic_payload(definition)
    graph = qwen_image21_comfy_registry_graph(profile, operation)
    return {
        "definition_id": DEFINITION_ID,
        "version_id": VERSION_ID,
        "version": 1,
        "definition_hash": hashlib.sha256(canonical_json(semantic).encode("utf-8")).hexdigest(),
        "compiled_graph_hash": hashlib.sha256(canonical_json(graph).encode("utf-8")).hexdigest(),
        "compiler_version": COMPILER_VERSION,
        "studio_definition": semantic,
        "compiled_graph": graph,
        "immutable": True,
        "active": True,
        "verification": "verified",
    }


def make_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def png_bytes(width: int, height: int, color=(17, 34, 51)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def add_asset(queue, storage, scope, data: bytes, mime: str, width: int, height: int):
    stored = storage.ingest(data, mime_type=mime, width=width, height=height)
    asset_id = asyncio.run(
        queue.create_asset(
            scope,
            {
                "asset_id": stored.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": stored.checksum,
                "mime_type": mime,
                "byte_size": len(data),
                "storage_key": stored.storage_key,
                "state": "ready",
                "width": width,
                "height": height,
            },
        )
    )
    return asset_id, stored.checksum


def build_run(
    tmp_path,
    profile: QwenImage21ComfyProfile,
    *,
    references: int = 0,
    record_operation: str | None = None,
    settings: dict | None = None,
    record_hook: Callable[[dict], None] | None = None,
    request_hook: Callable[[dict], None] | None = None,
):
    scope = make_scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    adapter = Adapter()
    operation = "image_edit" if references else "t2i"
    facts = []
    asset_ids = []
    for index in range(references):
        data = png_bytes(48, 32, color=(index * 30 % 256, 12, 24))
        asset_id, checksum = add_asset(queue, storage, scope, data, "image/png", 48, 32)
        asset_ids.append(asset_id)
        facts.append(
            {
                "asset_id": asset_id,
                "checksum": checksum,
                "width": 48,
                "height": 32,
                "mime_type": "image/png",
            }
        )
    record = make_record(profile, record_operation or operation)
    if record_hook is not None:
        record_hook(record)
    merged_settings = {"positive_prompt": "synthetic qwen run", "seed": 5}
    merged_settings.update(settings or {})
    request = {
        "purpose": "image_generation",
        "executor_kind": "comfy",
        "output_kind": "image",
        "prompt": "synthetic qwen run",
        "image_selection": {
            "engine_id": profile.engine_id,
            "family_id": profile.family_id,
            "model_id": profile.model_id,
            "image_model_selection_id": profile.image_model_selection_id,
            "settings": merged_settings,
        },
        "workflow_key": qwen_image21_comfy_workflow_key(profile, operation),
        "workflow_version_id": VERSION_ID,
        "workflow_definition_id": DEFINITION_ID,
        "workflow_definition_hash": record["definition_hash"],
        "compiled_graph_hash": record["compiled_graph_hash"],
        "compiler_version": COMPILER_VERSION,
        "input_asset_ids": asset_ids,
        "input_asset_roles": {asset_id: "reference" for asset_id in asset_ids},
        "input_asset_checksums": {item["asset_id"]: item["checksum"] for item in facts},
        "qwen_image21_comfy_reference_facts": facts,
    }
    if request_hook is not None:
        request_hook(request)
    run = asyncio.run(queue.create_run(scope, request, idempotency_key="qwen-worker-test")).run
    worker = StudioWorker(
        queue,
        adapter,
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_qwen_test", poll_seconds=0.001, max_poll_seconds=30.0),
        workflow_registry=FakeRegistry(record),
    )
    return scope, queue, storage, adapter, worker, run


def get_run(queue, scope, run_id):
    return asyncio.run(queue.get_run(scope, run_id))


def manifest_of(adapter):
    assert adapter.submitted_manifests, "worker never submitted a manifest"
    return adapter.submitted_manifests[-1]


# ---------------------------------------------------------------------------
# Fresh runs
# ---------------------------------------------------------------------------


def test_fresh_t2i_run_succeeds_with_verified_runtime(tmp_path, verified_runtime):
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL)
    assert asyncio.run(worker.run_once()) == run.run_id
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value == "succeeded", completed.model_dump()
    assert adapter.submit_count == 1
    assert adapter.stage_calls == 0
    assert verified_runtime == [NORMAL.key]
    manifest = manifest_of(adapter)
    assert manifest is not None
    provenance = manifest.provenance["qwen_image21_comfy"]
    assert provenance["profile_key"] == NORMAL.key
    assert provenance["operation"] == "t2i"
    assert provenance["bound_graph_sha256"]
    assert "synthetic qwen run" not in canonical_json(provenance)


def test_fresh_edit_run_stages_in_order_and_succeeds(tmp_path, verified_runtime):
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL, references=2)
    assert asyncio.run(worker.run_once()) == run.run_id
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value == "succeeded", completed.model_dump()
    assert adapter.submit_count == 1
    assert adapter.stage_calls == 2
    graph = adapter.prompts[completed.prompt_id].graph
    staged = list(adapter.staged_inputs)
    assert graph["100"]["inputs"]["image"] == staged[0]
    assert graph["101"]["inputs"]["image"] == staged[1]
    manifest = manifest_of(adapter)
    provenance = manifest.provenance["qwen_image21_comfy"]
    assert [fact["asset_id"] for fact in provenance["reference_facts"]] == list(run.input_asset_ids)


def test_unverified_runtime_blocks_submit(tmp_path, monkeypatch):
    async def not_ready(adapter, capabilities_arg, *, profile, hash_cache=None):
        return {"ready": False, "runtime_roots_attested": False}

    monkeypatch.setattr(
        "generation_studio.qwen_image21_comfy_runtime.verify_qwen_image21_comfy_adapter_runtime",
        not_ready,
    )
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL)
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0


def test_unattested_runtime_roots_block_submit(tmp_path, monkeypatch):
    async def unattested(adapter, capabilities_arg, *, profile, hash_cache=None):
        return {"ready": True, "runtime_roots_attested": False}

    monkeypatch.setattr(
        "generation_studio.qwen_image21_comfy_runtime.verify_qwen_image21_comfy_adapter_runtime",
        unattested,
    )
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL)
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0


def test_wrong_mode_registry_record_never_submits(tmp_path):
    # The run is an edit, but the registry record pins the t2i contract.
    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1, record_operation="t2i"
    )
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_fresh_run_with_missing_request_pins_never_stages_or_submits(tmp_path):
    # Dots synthetic case 1 at the real worker: the request pins are
    # deleted while the manifest still carries the correct pin.
    def _drop_request_pins(request):
        del request["input_asset_checksums"]

    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1, request_hook=_drop_request_pins
    )
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_fresh_run_with_mask_attachment_role_never_stages_or_submits(tmp_path):
    # Dots synthetic case 3 at the real worker: the legacy roles are
    # removed and the formal attachment role is "mask".
    def _mask_role(request):
        asset_id = request["input_asset_ids"][0]
        del request["input_asset_roles"]
        request["attachment_roles"] = {asset_id: "mask"}

    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1, request_hook=_mask_role
    )
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_fresh_run_with_missing_manifest_input_ids_never_stages_or_submits(tmp_path):
    # Dots independent probe at the real worker: the manifest's input
    # column is lost (None) while the request and pins agree.  The
    # pre-submit envelope gate must reject it before any stage/submit.
    # The tamper simulates a durable manifest whose input column was
    # lost; the validation, staging, and submit paths stay real.
    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1
    )
    real_manifest_for_workflow = worker._manifest_for_workflow

    def _drop_manifest_ids(run_arg, record, current=None):
        made = real_manifest_for_workflow(run_arg, record, current)
        return made.model_copy(update={"input_asset_ids": None})

    worker._manifest_for_workflow = _drop_manifest_ids
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_fresh_run_with_empty_manifest_input_ids_never_stages_or_submits(tmp_path):
    # Worker-level equivalent of a missing input column: the frozen
    # manifest model defaults a lost column to an empty tuple, which
    # must not match a run that carries references.
    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1
    )
    real_manifest_for_workflow = worker._manifest_for_workflow

    def _empty_manifest_ids(run_arg, record, current=None):
        made = real_manifest_for_workflow(run_arg, record, current)
        return made.model_copy(update={"input_asset_ids": ()})

    worker._manifest_for_workflow = _empty_manifest_ids
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_fresh_run_with_renamed_template_graph_never_submits(tmp_path):
    # The record keeps the correct definition hash and bindings, but its
    # compiled graph renames the fixed placeholder reference: the strict
    # template gate must reject it before any stage or submit.
    def _rename_placeholder(record):
        graph = record["compiled_graph"]
        graph["100"]["inputs"]["image"] = "*studio_qwen_image21_reference_renamed*.png"
        record["compiled_graph_hash"] = hashlib.sha256(
            canonical_json(graph).encode()
        ).hexdigest()

    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1, record_hook=_rename_placeholder
    )
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_fresh_run_with_zero_definition_hash_never_submits(tmp_path):
    def _zero_definition_hash(record):
        record["definition_hash"] = "0" * 64

    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1, record_hook=_zero_definition_hash
    )
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


def test_query_only_template_gate_rejects_without_record_validation(tmp_path, monkeypatch):
    # Isolate the stage/submit-boundary template gate: with the
    # fetch-time record validation neutralised, a renamed-placeholder
    # graph must still be rejected before any stage or submit.
    monkeypatch.setattr(
        "generation_studio.qwen_image21_comfy_execution.validate_qwen_image21_comfy_workflow_record",
        lambda *args, **kwargs: None,
    )

    def _rename_placeholder(record):
        graph = record["compiled_graph"]
        graph["100"]["inputs"]["image"] = "*studio_qwen_image21_reference_renamed*.png"
        record["compiled_graph_hash"] = hashlib.sha256(
            canonical_json(graph).encode()
        ).hexdigest()

    scope, queue, _storage, adapter, worker, run = build_run(
        tmp_path, NORMAL, references=1, record_hook=_rename_placeholder
    )
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded"
    assert adapter.submit_count == 0
    assert adapter.stage_calls == 0


# ---------------------------------------------------------------------------
# Query-only recovery
# ---------------------------------------------------------------------------


def test_query_only_recovery_never_restages_or_resubmits(tmp_path, verified_runtime):
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL, references=1)
    original_set_prompt = worker._set_prompt
    calls = {"count": 0}

    async def lost_after_durable_prompt(lease, prompt_id):
        calls["count"] += 1
        await original_set_prompt(lease, prompt_id)
        if calls["count"] == 1:
            raise FencingError("synthetic lost lease after accepted prompt")

    worker._set_prompt = lost_after_durable_prompt
    asyncio.run(worker.run_once())
    interrupted = get_run(queue, scope, run.run_id)
    assert interrupted.prompt_id
    assert interrupted.status.value == "running"
    submits_before = adapter.submit_count
    staged_before = adapter.stage_calls
    assert submits_before == 1 and staged_before == 1

    worker._set_prompt = original_set_prompt

    async def forbidden_stage(*args, **kwargs):
        raise AssertionError("recovery must not stage inputs")

    adapter.stage_image_input = forbidden_stage
    recovered = asyncio.run(queue.recover_expired(datetime.now(UTC) + timedelta(seconds=60)))
    assert run.run_id in recovered
    assert asyncio.run(worker.run_once()) == run.run_id
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value == "succeeded", completed.model_dump()
    assert completed.prompt_id == interrupted.prompt_id
    assert adapter.submit_count == submits_before
    assert adapter.stage_calls == staged_before
    # Runtime verification belongs to fresh submits only.
    assert verified_runtime == [NORMAL.key]


def test_query_only_recovery_rejects_tampered_registry_record(tmp_path):
    # A durable prompt exists, then the registry record is swapped to a
    # wrong-mode record: query-only recovery must reject it and never
    # stage or submit again.
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL, references=1)
    original_set_prompt = worker._set_prompt
    calls = {"count": 0}

    async def lost_after_durable_prompt(lease, prompt_id):
        calls["count"] += 1
        await original_set_prompt(lease, prompt_id)
        if calls["count"] == 1:
            raise FencingError("synthetic lost lease after accepted prompt")

    worker._set_prompt = lost_after_durable_prompt
    asyncio.run(worker.run_once())
    interrupted = get_run(queue, scope, run.run_id)
    assert interrupted.prompt_id
    assert interrupted.status.value == "running"
    submits_before = adapter.submit_count
    staged_before = adapter.stage_calls
    assert submits_before == 1 and staged_before == 1

    worker._set_prompt = original_set_prompt
    worker.workflow_registry.record = make_record(NORMAL, "t2i")
    recovered = asyncio.run(queue.recover_expired(datetime.now(UTC) + timedelta(seconds=60)))
    assert run.run_id in recovered
    assert asyncio.run(worker.run_once()) == run.run_id
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded", completed.model_dump()
    assert adapter.submit_count == submits_before
    assert adapter.stage_calls == staged_before


def test_query_only_recovery_rejects_missing_manifest_input_ids(tmp_path):
    # A durable prompt exists, then the manifest's input column is lost:
    # query-only recovery must reject it and never stage or submit
    # again (no re-upload/re-bind/re-submit).
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL, references=1)
    original_set_prompt = worker._set_prompt
    calls = {"count": 0}

    async def lost_after_durable_prompt(lease, prompt_id):
        calls["count"] += 1
        await original_set_prompt(lease, prompt_id)
        if calls["count"] == 1:
            raise FencingError("synthetic lost lease after accepted prompt")

    worker._set_prompt = lost_after_durable_prompt
    asyncio.run(worker.run_once())
    interrupted = get_run(queue, scope, run.run_id)
    assert interrupted.prompt_id
    assert interrupted.status.value == "running"
    submits_before = adapter.submit_count
    staged_before = adapter.stage_calls
    assert submits_before == 1 and staged_before == 1

    worker._set_prompt = original_set_prompt
    real_manifest_for_workflow = worker._manifest_for_workflow

    def _drop_manifest_ids(run_arg, record, current=None):
        made = real_manifest_for_workflow(run_arg, record, current)
        return made.model_copy(update={"input_asset_ids": None})

    worker._manifest_for_workflow = _drop_manifest_ids
    recovered = asyncio.run(queue.recover_expired(datetime.now(UTC) + timedelta(seconds=60)))
    assert run.run_id in recovered
    assert asyncio.run(worker.run_once()) == run.run_id
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value != "succeeded", completed.model_dump()
    assert adapter.submit_count == submits_before
    assert adapter.stage_calls == staged_before


def test_second_run_once_after_success_is_noop(tmp_path):
    _scope, _queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL)
    assert asyncio.run(worker.run_once()) == run.run_id
    assert asyncio.run(worker.run_once()) is None
    assert adapter.submit_count == 1


# ---------------------------------------------------------------------------
# Cancellation / failure state contract
# ---------------------------------------------------------------------------


def test_cancel_before_submit_never_submits(tmp_path):
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL, references=1)
    asyncio.run(queue.cancel(scope, run.run_id))
    asyncio.run(worker.run_once())
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value == "cancelled"
    assert adapter.submit_count == 0


def test_cancel_during_poll_cancels_prompt(tmp_path):
    scope, queue, _storage, adapter, worker, run = build_run(tmp_path, NORMAL)
    adapter.auto_complete = False

    async def drive():
        task = asyncio.create_task(worker.run_once())
        deadline = asyncio.get_running_loop().time() + 10
        while adapter.submit_count == 0:
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError("worker never submitted")
            await asyncio.sleep(0.005)
        await queue.cancel(scope, run.run_id)
        return await asyncio.wait_for(task, timeout=15)

    assert asyncio.run(drive()) == run.run_id
    completed = get_run(queue, scope, run.run_id)
    assert completed.status.value == "cancelled"
    assert adapter.cancel_count >= 1
