from copy import deepcopy

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import comfy_unet_model_id
from generation_studio.h3_turbo import BASE_MODEL_FILENAME
from generation_studio.h3_video_vae import native_graph_hash
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from tests.h3_contract.turbo_alias_fixture import h3_native_t2va_graph
from tests.video.test_video_worker_h3_routing import _scope, _VideoMarkerAdapter


class Registry:
    def __init__(self):
        self.graph = h3_native_t2va_graph()
        self.hash = native_graph_hash(self.graph)
        self.bindings = {"turbo_mode": "T2VA", "turbo_source_workflow_version_id": "wfv_source0001",
            "turbo_source_render_profile_id": "rpf_source0001", "turbo_source_graph_hash": self.hash}

    async def get(self, version_id, *, scope):
        return {"workflow_version_id": version_id, "compiled_graph_hash": self.hash,
                "compiled_graph": deepcopy(self.graph), "definition": {"runtime_bindings": deepcopy(self.bindings)}}


class Verifier:
    def __init__(self, allowed=True):
        self.allowed = allowed
        self.calls = 0

    async def verify_h3_turbo_execution(self, scope, *, run, workflow_record, adapter):
        self.calls += 1
        if not self.allowed:
            raise ValueError("missing trusted proof")
        return {"receipt_id": "synthetic_verified_receipt"}


def request(registry, steps=6):
    return {"output_kind": "video", "purpose": "video_prompt",
        "workflow_version_id": "wfv_turbo_test", "compiled_graph_hash": registry.hash,
        "video_plan_id": "vpl_turbo_fixture", "video_application_id": "vapp_turbo_fixture", "video_job_id": "vjob_turbo_fixture",
        "model_id": comfy_unet_model_id(BASE_MODEL_FILENAME), "h3_mode": "T2VA",
        "generation_method": "h3_turbo", "relay_hires": False,
        "h3_turbo_settings": {"steps": steps, "strength": 1.0, "low_vram": False},
        "prompt": "synthetic", "named_inputs": {"steps": steps, "seed": 1}, "asset_bindings": [],
        "media_settings": {"duration_ms": 1625, "fps": 24, "width": 1344, "height": 768,
            "codec": "h264", "audio": {"enabled": False, "codec": "none"},
            "poster": {"enabled": False, "mode": "first_frame"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", [4, 6, 8])
async def test_verified_turbo_runs_transform_at_worker_boundary(tmp_path, steps):
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry, steps), idempotency_key="turbo-worker-valid")
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    verifier = Verifier()
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-valid", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=verifier)
    await worker.run_once()
    assert verifier.calls == 1
    assert adapter.submitted_graph is not None
    assert adapter.submitted_graph["8"]["class_type"] == "MiniMaxH3TurboSampler"
    assert adapter.submitted_graph["9"]["inputs"]["steps"] == steps
    assert adapter.submitted_graph["__studio_h3_turbo_lora"]["inputs"]["low_vram"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["missing", "rejected", "hash", "relay", "direct"])
async def test_turbo_rejects_missing_proof_and_mutated_contract(tmp_path, kind):
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    payload = request(registry)
    if kind == "hash": payload["compiled_graph_hash"] = "a" * 64
    if kind == "relay": payload["workflow_controls"] = {"h3_upscale": {"enabled": True}}
    if kind == "direct":
        from generation_studio.domain import opaque_id
        payload.update(purpose="h3_base", h3_application_id=opaque_id("h3a"),
                       h3_revision_id=opaque_id("h3r"), h3_plan_id=opaque_id("h3p"))
        for key in ("video_plan_id", "video_application_id", "video_job_id"):
            payload.pop(key)
    created = await queue.create_run(scope, payload, idempotency_key="turbo-worker-invalid")
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    verifier = None if kind == "missing" else Verifier(allowed=kind != "rejected")
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-invalid", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=verifier)
    await worker.run_once()
    assert adapter.submitted_graph is None
    result = await queue.get_run(scope, created.run.run_id)
    assert result.status.value in {"failed", "quarantined"}


@pytest.mark.asyncio
async def test_durable_prompt_recovery_is_query_only_without_runtime_proof(tmp_path):
    from datetime import timedelta
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-recover")
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    # Pre-existing prompt belongs to an earlier worker; clearing the capture
    # makes any second submission visible.
    # Fake adapter stores provider history at submit time; create a prompt using
    # its ordinary interface, independent of the worker under test.
    submission = await adapter.submit({"media": "video"}, None)
    adapter.submitted_graph = None
    lease = await queue.claim_next(scope, "old-worker")
    await queue.start(scope, lease)
    durable_receipt = {"runtime_receipt": {"request_digest": created.run.request_digest,
        "source_graph_hash": registry.hash, "evidence": {"receipt_id": "synthetic_verified_receipt"}},
        "compiled_graph_hash": "a" * 64}
    await queue.record_h3_turbo_execution_receipt(scope, lease, durable_receipt)
    await queue.set_prompt_id(scope, lease, submission.prompt_id)
    await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-recovery", output_kind="video"), workflow_registry=registry)
    await worker.run_once()
    assert adapter.submitted_graph is None
    run = await queue.get_run(scope, created.run.run_id)
    assert run.prompt_id == submission.prompt_id
    assert run.status.value == "succeeded"

from tests.h3_contract.test_h3_turbo_receipt import evidence


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generic", "generic_old", "local"])
async def test_worker_actual_registry_provider_admission(tmp_path, evidence, monkeypatch, kind):
    from pathlib import Path
    from generation_studio import h3_turbo_readiness as readiness
    from generation_studio.h3_turbo_receipt import H3TurboExecutionVerifier, H3TurboRuntimeProvider
    from generation_studio.video import VideoWorkflowSelection, VideoWorkflowSelector

    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    payload = request(registry)
    pin = {"mode": "T2VA", "source_workflow_version_id": "wfv_source0001",
        "source_render_profile_id": "rpf_source0001", "source_video_profile_id": "vpf_source0001",
        "source_graph_hash": registry.hash, "workflow_version_id": payload["workflow_version_id"],
        "compiled_graph_hash": registry.hash, "selector_id": "wsl_turbotest01",
        "render_profile_id": "rpf_turbotest01", "profile_id": "vpf_turbotest01",
        "model_id": payload["model_id"], "roles": []}
    selector = VideoWorkflowSelector(selector_id=pin["selector_id"], workflow_version_id=pin["workflow_version_id"],
        render_profile_id=pin["render_profile_id"], model_id=pin["model_id"], adapter_id="wad_turbotest01",
        verified=True, capabilities=("text_to_video",), evidence={"native_h3": True, "h3_turbo": True,
        "h3_mode": "T2VA", "supported_binding_roles": [], "turbo_registry": pin})
    selection = VideoWorkflowSelection.model_validate({"workflow_selector_id": selector.selector_id,
        "workflow_version_id": selector.workflow_version_id, "render_profile_id": selector.render_profile_id,
        "generation_model_id": selector.model_id, "adapter_id": selector.adapter_id, "verified": True,
        "generation_method": "h3_turbo", "relay_hires": False})
    payload.update(video_selector_id=selector.selector_id, adapter_id=selector.adapter_id,
        workflow_selection=selection.model_dump(mode="json"), h3_turbo_registry=deepcopy(pin))
    async def resolve(actual_scope, selector_id, **kwargs):
        assert actual_scope == scope and selector_id == selector.selector_id
        return selector
    registry.resolve_video_selector = resolve
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    async def identity(): return deepcopy(evidence["identity"])
    async def receipt():
        envelope = deepcopy(evidence["receipt"])
        if kind == "generic_old":
            del envelope["payload"]["dependencies"]["base_name"]
            envelope["signature"] = evidence["sign"](envelope["payload"])
        return envelope
    async def object_info(): return {"fixture": True}
    monkeypatch.setattr(readiness, "inspect_h3_turbo_dependencies", lambda **kwargs: evidence["snapshot"])
    provider = H3TurboRuntimeProvider(authority=evidence["authority"], process_identity=identity,
        receipt=receipt, object_info=object_info, node_directory=Path("unused"),
        lora_search_roots=[], diffusion_search_roots=[], adapter=adapter)
    calls = []
    if kind != "local":
        original_verify = provider.verify
        async def counted_verify():
            calls.append("verify")
            return await original_verify()
        provider.verify = counted_verify
    if kind == "local":
        import time
        from generation_studio import h3_turbo_runtime as runtime
        from generation_studio.h3_turbo_receipt import H3TurboVerifiedRuntimeReceipt
        monkeypatch.setattr(runtime, "_endpoint", lambda _: None)
        provider = runtime.LocalH3TurboRuntimeProvider(adapter=adapter)
        process = deepcopy(evidence["identity"]["process"])
        async def local_verify():
            calls.append("verify")
            now = int(time.time())
            return H3TurboVerifiedRuntimeReceipt("local-comfy-observer-v1", now, now + 10,
                process, {"process_instance_sha256": process["instance_sha256"], "base_name": BASE_MODEL_FILENAME}, "a" * 64)
        provider.verify = local_verify
        monkeypatch.setattr(runtime, "observe_windows_comfy", lambda _: {"process": process, "observed_at": int(time.time())})
    verifier = H3TurboExecutionVerifier(registry=registry, runtime_provider=provider)
    created = await queue.create_run(scope, payload, idempotency_key="turbo-worker-" + kind)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-signed", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=verifier)
    await worker.run_once()
    run = await queue.get_run(scope, created.run.run_id)
    if kind != "local":
        assert calls == ["verify"]
        assert run.status.value in {"failed", "quarantined"}
        assert adapter.submitted_graph is None
        assert await queue.get_h3_turbo_execution_receipt(scope, created.run.run_id) is None
    else:
        assert run.status.value == "succeeded"
        assert adapter.submitted_graph["8"]["class_type"] == "MiniMaxH3TurboSampler"
        assert calls == ["verify", "verify"]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["cancel", "fence"])
async def test_turbo_readiness_stops_on_cancellation_or_lost_fence(tmp_path, interrupt):
    import asyncio
    started = asyncio.Event()
    class SlowVerifier:
        async def verify_h3_turbo_execution(self, scope, *, run, workflow_record, adapter):
            started.set()
            await asyncio.Event().wait()
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-worker-interrupt")
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-interrupt", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=SlowVerifier())
    worker._remote_heartbeat_interval = lambda: 0.01
    task = asyncio.create_task(worker.run_once())
    await asyncio.wait_for(started.wait(), timeout=2)
    if interrupt == "cancel":
        await queue.cancel(scope, created.run.run_id)
    else:
        queue._runs[created.run.run_id].fencing_token += 1
    await asyncio.wait_for(task, timeout=2)
    assert adapter.submitted_graph is None


@pytest.mark.asyncio
async def test_dedicated_turbo_workflow_never_runs_standard_when_method_omitted(tmp_path):
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    payload = request(registry)
    for key in ("generation_method", "relay_hires", "h3_turbo_settings"):
        payload.pop(key)
    created = await queue.create_run(scope, payload, idempotency_key="turbo-omitted-method")
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-omitted", output_kind="video"), workflow_registry=registry)
    await worker.run_once()
    assert adapter.submitted_graph is None
    assert (await queue.get_run(scope, created.run.run_id)).status.value in {"failed", "quarantined"}

@pytest.mark.asyncio
async def test_durable_turbo_prompt_retries_transient_read_without_resubmit(tmp_path):
    from generation_studio.comfy import ComfyAdapterError
    class RetryAdapter(_VideoMarkerAdapter):
        def __init__(self):
            super().__init__(h3_model=BASE_MODEL_FILENAME)
            self.progress_calls = 0
            self.submit_calls = 0
        async def submit(self, graph, manifest):
            self.submit_calls += 1
            return await super().submit(graph, manifest)
        async def progress(self, prompt_id):
            self.progress_calls += 1
            if self.progress_calls == 1:
                error = ComfyAdapterError("synthetic transient")
                error.retryable = True
                raise error
            return await super().progress(prompt_id)
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-worker-retry")
    adapter = RetryAdapter()
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-retry", output_kind="video", poll_seconds=0.01),
        workflow_registry=registry, h3_turbo_verifier=Verifier())
    await worker.run_once()
    assert (await queue.get_run(scope, created.run.run_id)).status.value == "succeeded"
    assert adapter.submit_calls == 1 and adapter.progress_calls >= 2

def test_registry_rejects_conflicting_workflow_version_aliases():
    from apps.worker.runner import _h3_turbo_check_registry_pin
    from generation_studio.comfy import ComfyAdapterError
    registry = Registry()
    record = {"version_id": "wfv_turbo_test", "workflow_version_id": "wfv_other_test",
              "compiled_graph_hash": registry.hash}
    with pytest.raises(ComfyAdapterError):
        _h3_turbo_check_registry_pin(request(registry), record, registry.graph)

@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_turbo_post_maintains_lease_and_quarantines_unknown_response(tmp_path, fail):
    import asyncio
    from generation_studio.comfy import ComfyAdapterError
    class SlowAdapter(_VideoMarkerAdapter):
        async def submit(self, graph, manifest):
            await asyncio.sleep(0.12)
            if fail:
                raise ComfyAdapterError("synthetic response loss")
            return await super().submit(graph, manifest)
    scope, queue, registry = _scope(), InMemoryRunQueue(lease_seconds=1), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-post-lease")
    adapter = SlowAdapter(h3_model=BASE_MODEL_FILENAME)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-post", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=Verifier())
    worker._remote_heartbeat_interval = lambda: 0.01
    calls = 0
    original = worker._heartbeat
    async def heartbeat(lease):
        nonlocal calls
        calls += 1
        return await original(lease)
    worker._heartbeat = heartbeat
    await worker.run_once()
    result = await queue.get_run(scope, created.run.run_id)
    assert calls >= 3
    if fail:
        assert result.status.value == "quarantined"
        assert result.quarantine_reason == "h3_turbo_submission_uncertain"
        assert result.prompt_id is None
    else:
        assert result.status.value == "succeeded"
        assert result.prompt_id


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["none", "fps", "other_node"])
async def test_turbo_provider_wire_and_history_match_durable_hash(tmp_path, mutation):
    import json

    import httpx
    from generation_studio.comfy import HttpComfyAdapter

    class ProviderAdapter(_VideoMarkerAdapter):
        async def submit(self, graph, manifest):
            def respond(request):
                self.wire_graph = json.loads(request.content)["prompt"]
                return httpx.Response(200, json={"prompt_id": "wire-prompt"})

            async with httpx.AsyncClient(base_url="http://127.0.0.1:8188",
                    transport=httpx.MockTransport(respond)) as client:
                transport = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
                await transport.submit(graph, manifest)
            return await super().submit(graph, manifest)

        async def history(self, prompt_id):
            history = await super().history(prompt_id)
            graph = deepcopy(self.wire_graph)
            output = next(node for node in graph.values()
                          if node["class_type"] == "DaSiWa_EnhancedVideoCombine")
            output["inputs"]["frame_rate"] = float(output["inputs"]["frame_rate"])
            if mutation == "fps":
                output["inputs"]["frame_rate"] = 25.0
            elif mutation == "other_node":
                graph["7"]["inputs"]["noise_seed"] += 1
            history["prompt"] = [0, prompt_id, graph]
            return history

    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    output = next(node for node in registry.graph.values()
                  if node["class_type"] == "DaSiWa_EnhancedVideoCombine")
    output["inputs"]["frame_rate"] = 24
    registry.hash = native_graph_hash(registry.graph)
    registry.bindings["turbo_source_graph_hash"] = registry.hash
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-wire-" + mutation)
    adapter = ProviderAdapter(h3_model=BASE_MODEL_FILENAME)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-wire", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=Verifier())
    await worker.run_once()
    result = await queue.get_run(scope, created.run.run_id)
    receipt = await queue.get_h3_turbo_execution_receipt(scope, created.run.run_id)
    wire_output = next(node for node in adapter.wire_graph.values()
                       if node["class_type"] == "DaSiWa_EnhancedVideoCombine")
    assert type(wire_output["inputs"]["frame_rate"]) is float
    assert wire_output["inputs"]["frame_rate"] == 24.0
    assert receipt["compiled_graph_hash"] == native_graph_hash(adapter.wire_graph)
    if mutation == "none":
        assert result.status.value == "succeeded"
    else:
        assert result.status.value == "quarantined"
        assert result.quarantine_reason == "h3_turbo_execution_receipt_invalid"

@pytest.mark.asyncio
async def test_turbo_history_graph_mismatch_quarantines(tmp_path):
    class BadHistoryAdapter(_VideoMarkerAdapter):
        async def history(self, prompt_id):
            history = await super().history(prompt_id)
            history["prompt"] = [0, prompt_id, {"bad": {"class_type": "Other", "inputs": {}}}]
            return history
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-bad-history")
    adapter = BadHistoryAdapter(h3_model=BASE_MODEL_FILENAME)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-bad-history", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=Verifier())
    await worker.run_once()
    run = await queue.get_run(scope, created.run.run_id)
    assert run.status.value == "quarantined"
    assert run.quarantine_reason == "h3_turbo_execution_receipt_invalid"

@pytest.mark.asyncio
async def test_crash_after_prompt_persistence_restores_durable_evidence(tmp_path):
    from datetime import datetime, timedelta, timezone
    from apps.worker.runner import _h3_turbo_receipt_provenance
    class Crash(BaseException): pass
    class CrashAfterPromptWorker(StudioWorker):
        async def _set_prompt(self, lease, prompt_id):
            await super()._set_prompt(lease, prompt_id)
            raise Crash()
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key="turbo-crash-after-prompt")
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    crashing = CrashAfterPromptWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-crash", output_kind="video"), workflow_registry=registry,
        h3_turbo_verifier=Verifier())
    with pytest.raises(Crash):
        await crashing.run_once()
    snapshot = await queue.get_run(scope, created.run.run_id)
    stored = await queue.get_h3_turbo_execution_receipt(scope, created.run.run_id)
    assert _h3_turbo_receipt_provenance(snapshot, stored)["receipt_id"] == "synthetic_verified_receipt"
    original_prompt_id = snapshot.prompt_id
    await queue.recover_expired(now=datetime.now(timezone.utc) + timedelta(minutes=2))
    adapter.submitted_graph = None
    resumed = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig("worker-turbo-resume", output_kind="video"), workflow_registry=registry)
    await resumed.run_once()
    result = await queue.get_run(scope, created.run.run_id)
    assert result.status.value == "succeeded" and result.prompt_id == original_prompt_id
    assert adapter.submitted_graph is None
