"""課金HTTPなしでBFL Runのfence・復旧・CAS正本を検証する。"""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from generation_studio.bfl_image_provider import (
    BflImageGenerationProviderResult,
    BflImagePollResult,
    BflImageProviderError,
    BflImageSubmitReceipt,
)
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import (
    FencingError,
    IdempotencyConflict,
    InvalidTransition,
    MembershipRole,
    RunSnapshot,
    RunStatus,
    ScopeContext,
)
from generation_studio.image_postprocess import process_generated_image
from generation_studio.image_provider import ImageProviderRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from PIL import Image

from apps.worker import runner as worker_runner
from apps.worker.runner import StudioWorker, WorkerConfig
from apps.api.main import create_app


def scope() -> ScopeContext:
    return ScopeContext(principal_id="prn_bfl_test0001", session_id="ses_bfl_test0001", workspace_id="wsp_bfl_test0001", project_id="prj_bfl_test0001", role=MembershipRole.OWNER)


def request() -> dict:
    return {
        "purpose": "image_generation", "output_kind": "image", "executor_kind": "remote_image",
        "provider_id": "bfl", "model_id": "flux-3-image", "prompt": "A yellow cup",
        "accept_metered_generation": True, "metered": True,
        "input_asset_ids": [], "aspect_ratio": "1:1",
        "image_selection": {
            "image_model_selection_id": "ims_bfl_test0001", "engine_id": "ien_bfl_test0001",
            "family_id": "ifm_bfl_test0001", "model_id": "imd_bfl_test0001",
            "max_input_assets": 10, "max_reference_assets": 10,
            "settings": {"resolution": "1k", "aspect_ratio": "1:1", "grounding": False, "version": "latest", "safety_tolerance": 2},
        },
    }


def receipt(task_id: str = "bfl-test-0001") -> BflImageSubmitReceipt:
    return BflImageSubmitReceipt(provider_generation_id=task_id, polling_url=f"https://api.us1.bfl.ai/v1/get_result?id={task_id}", cost=4.8)


class FakeBfl:
    provider_id = "bfl"
    model_id = "flux-3-image"

    def __init__(self, *, pending: bool = False, uncertain: bool = False):
        self.submit_calls = 0
        self.poll_calls = 0
        self.pending = pending
        self.uncertain = uncertain
        self.inputs = []

    async def generate(self, _request):
        raise AssertionError("BFL must use durable submit/poll")

    async def submit(self, value):
        self.submit_calls += 1
        self.inputs.append(value)
        if self.uncertain:
            raise OSError("private transport response must not escape")
        return receipt()

    async def poll(self, value):
        self.poll_calls += 1
        if self.pending:
            return BflImagePollResult(status="pending", provider_status="Generating")
        stream = io.BytesIO()
        Image.new("RGB", (16, 16), "yellow").save(stream, format="PNG")
        result = BflImageGenerationProviderResult(image_bytes=stream.getvalue(), mime_type="image/png", width=16, height=16, provider_generation_id=value.provider_generation_id, provider_receipt=value)
        return BflImagePollResult(status="ready", provider_status="Ready", result=result)


def worker(tmp_path, queue, provider):
    return StudioWorker(scope=scope(), store=queue, storage=CasStorage(tmp_path), adapter=FakeComfyAdapter(), image_provider_registry=ImageProviderRegistry((provider,)), config=WorkerConfig(worker_id="wrk_bfl_test0001"))


@pytest.mark.asyncio
async def test_submit_receipt_is_private_and_restart_is_poll_only(tmp_path):
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-restart-test")
    first = FakeBfl(pending=True)
    await worker(tmp_path, queue, first).run_once()
    snapshot = await queue.get_run(scope(), created.run.run_id)
    assert first.submit_calls == first.poll_calls == 1
    assert snapshot.provider_generation_id == "bfl-test-0001"
    assert snapshot.provider_execution_receipt["polling_url"].startswith("https://api.us1.bfl.ai/")
    assert "provider_execution_receipt" not in snapshot.model_dump(mode="json")
    assert "polling_url" not in str(snapshot.model_dump(mode="json"))
    await queue.recover_expired(now=snapshot.lease_expires_at + timedelta(seconds=1))
    # actual clockを待たずdueをfixture内で過去へ移す。
    queue._runs[snapshot.run_id].provider_next_reconcile_at = datetime.now(UTC) - timedelta(seconds=1)
    second = FakeBfl()
    await worker(tmp_path, queue, second).run_once()
    completed = await queue.get_run(scope(), created.run.run_id)
    assert completed.status == RunStatus.SUCCEEDED
    assert second.submit_calls == 0 and second.poll_calls == 1
    assert completed.output_version_id is not None
    assert completed.output_asset_ids


@pytest.mark.asyncio
async def test_bfl_worker_postprocess_persists_nested_trace_in_output_version(tmp_path, monkeypatch):
    source = request()
    source["auto_mosaic"] = {"enabled": True, "block_size": 4}
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), source, idempotency_key="bfl-postprocess-trace")

    def deterministic_postprocess(content, *, mime_type, settings):
        mask = io.BytesIO()
        Image.new("L", (16, 16), 255).save(mask, format="PNG")
        return process_generated_image(
            content,
            mime_type=mime_type,
            settings=settings,
            detector=lambda *_args: mask.getvalue(),
        )

    monkeypatch.setattr(worker_runner, "process_generated_image", deterministic_postprocess)
    await worker(tmp_path, queue, FakeBfl()).run_once()

    completed = await queue.get_run(scope(), created.run.run_id)
    assert completed.status == RunStatus.SUCCEEDED
    assert completed.output_version_id is not None
    output_version = queue._output_versions[completed.output_version_id]
    nested = output_version.provenance_json["image_postprocess"]
    assert nested["operation"] == "auto_mosaic"
    assert nested["status"] == "applied"
    assert nested["step_order"] == ["generate", "auto_mosaic"]

    asset = next(
        item
        for item in queue._assets.values()
        if item.asset_id == completed.output_asset_ids[0]
    )
    assert asset.provenance["image_postprocess_status"] == "applied"
    assert asset.provenance["image_postprocess_source_checksum"] == nested["source_checksum"]
    assert asset.provenance["image_postprocess_output_checksum"] == nested["output_checksum"]


@pytest.mark.asyncio
async def test_bfl_worker_disabled_postprocess_reaches_history_as_nested_disabled(tmp_path):
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-disabled-history")
    await worker(tmp_path, queue, FakeBfl()).run_once()
    completed = await queue.get_run(scope(), created.run.run_id)
    assert completed.status == RunStatus.SUCCEEDED
    version = queue._output_versions[completed.output_version_id]
    assert version.provenance_json["image_postprocess"]["status"] == "disabled"

    manifest = queue._manifests[completed.run_id]
    app = create_app(scope=scope(), queue=queue)
    app.state.studio.core_store.register_manifest(
        manifest.manifest_id,
        manifest.model_dump(mode="json"),
        scope(),
    )
    with TestClient(app) as client:
        response = client.get(f"/api/v1/jobs/{completed.run_id}")
    assert response.status_code == 200, response.text
    snapshot = response.json()["generation_snapshot"]
    assert snapshot["postprocess"]["status"] == "disabled"


@pytest.mark.asyncio
async def test_uncertain_submit_is_quarantined_and_never_reposted(tmp_path):
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-uncertain-test")
    provider = FakeBfl(uncertain=True)
    current = worker(tmp_path, queue, provider)
    await current.run_once()
    saved = await queue.get_run(scope(), created.run.run_id)
    assert saved.status == RunStatus.QUARANTINED
    assert saved.provider_generation_state == "submit_uncertain"
    assert provider.submit_calls == 1 and provider.poll_calls == 0
    assert await current.run_once() is None
    with pytest.raises(InvalidTransition):
        await queue.retry(scope(), saved.run_id)


@pytest.mark.asyncio
async def test_receipt_binding_is_fenced_and_immutable():
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-bind-test")
    lease = await queue.claim_next(scope(), "wrk_bfl_test0001")
    await queue.start(scope(), lease)
    await queue.mark_provider_submitting(scope(), lease)
    value = receipt().model_dump(mode="json")
    await queue.bind_provider_generation(scope(), lease, "bfl-test-0001", provider_execution_receipt=value)
    with pytest.raises(IdempotencyConflict):
        await queue.bind_provider_generation(scope(), lease, "bfl-test-0001", provider_execution_receipt={**value, "cost": 10})
    await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    with pytest.raises(FencingError):
        await queue.record_provider_observation(scope(), lease, "succeeded")
    saved = await queue.get_run(scope(), created.run.run_id)
    assert saved.provider_execution_receipt["cost"] == 4.8


@pytest.mark.asyncio
async def test_missing_paid_consent_never_submits(tmp_path):
    queue = InMemoryRunQueue()
    value = request()
    value["accept_metered_generation"] = value["metered"] = False
    await queue.create_run(scope(), value, idempotency_key="bfl-no-consent-test")
    provider = FakeBfl()
    await worker(tmp_path, queue, provider).run_once()
    assert provider.submit_calls == provider.poll_calls == 0


@pytest.mark.asyncio
async def test_known_task_can_resume_from_output_pending(tmp_path):
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-output-recovery")
    first = FakeBfl(pending=True)
    current = worker(tmp_path, queue, first)
    await current.run_once()
    saved = await queue.get_run(scope(), created.run.run_id)
    from generation_studio.queue import Lease
    lease = Lease(saved.run_id, saved.lease_owner, saved.fencing_token, saved.lease_expires_at)
    await queue.record_provider_observation(scope(), lease, "succeeded")
    await queue.mark_output_pending(scope(), lease)
    await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    queue._runs[saved.run_id].provider_next_reconcile_at = datetime.now(UTC) - timedelta(seconds=1)
    second = FakeBfl()
    await worker(tmp_path, queue, second).run_once()
    final = await queue.get_run(scope(), saved.run_id)
    assert final.status == RunStatus.SUCCEEDED
    assert second.submit_calls == 0 and second.poll_calls == 1


@pytest.mark.asyncio
async def test_transient_poll_failure_reuses_one_paid_task(tmp_path):
    class TemporaryFailure(FakeBfl):
        async def poll(self, value):
            self.poll_calls += 1
            raise BflImageProviderError("transport_timeout", retryable=True)

    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-transient-poll")
    first = TemporaryFailure()
    await worker(tmp_path, queue, first).run_once()
    saved = await queue.get_run(scope(), created.run.run_id)
    assert saved.status == RunStatus.RUNNING
    assert saved.provider_generation_id and saved.provider_next_reconcile_at is not None
    queue._runs[saved.run_id].provider_next_reconcile_at = datetime.now(UTC) - timedelta(seconds=1)
    second = FakeBfl()
    await worker(tmp_path, queue, second).run_once()
    assert (await queue.get_run(scope(), saved.run_id)).status == RunStatus.SUCCEEDED
    assert first.submit_calls == 1 and second.submit_calls == 0


@pytest.mark.asyncio
async def test_persisted_deadline_does_not_restart_after_worker_restart(tmp_path):
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-fixed-deadline")
    first = FakeBfl(pending=True)
    await worker(tmp_path, queue, first).run_once()
    internal = queue._runs[created.run.run_id]
    internal.provider_execution_receipt["submitted_at_utc"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    internal.provider_next_reconcile_at = datetime.now(UTC) - timedelta(seconds=1)
    second = FakeBfl()
    await worker(tmp_path, queue, second).run_once()
    saved = await queue.get_run(scope(), internal.run_id)
    assert saved.status == RunStatus.QUARANTINED
    assert saved.quarantine_reason == "bfl_image_poll_deadline_exceeded"
    assert second.submit_calls == second.poll_calls == 0


@pytest.mark.asyncio
async def test_cancelled_task_cannot_publish_or_resubmit(tmp_path):
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-cancel-poll")
    first = FakeBfl(pending=True)
    await worker(tmp_path, queue, first).run_once()
    internal = queue._runs[created.run.run_id]
    internal.cancel_requested = True
    internal.provider_next_reconcile_at = datetime.now(UTC) - timedelta(seconds=1)
    second = FakeBfl()
    await worker(tmp_path, queue, second).run_once()
    saved = await queue.get_run(scope(), internal.run_id)
    assert saved.status == RunStatus.CANCELLED
    assert not saved.output_asset_ids
    assert second.submit_calls == second.poll_calls == 0


@pytest.mark.asyncio
async def test_foreign_provider_cannot_use_bfl_receipt_lifecycle():
    queue = InMemoryRunQueue()
    value = request()
    value["model_id"] = "flux-3-video"
    await queue.create_run(scope(), value, idempotency_key="bfl-no-model-fallback")
    lease = await queue.claim_next(scope(), "wrk_bfl_test0001")
    await queue.start(scope(), lease)
    with pytest.raises(InvalidTransition):
        await queue.mark_provider_submitting(scope(), lease)


def test_receipt_column_is_nullable_and_public_snapshot_does_not_export_it():
    from generation_studio.models import Run

    assert Run.__table__.c.provider_execution_receipt.nullable
    assert "provider_execution_receipt" not in RunSnapshot.model_json_schema(mode="serialization")["properties"]


@pytest.mark.asyncio
async def test_due_paid_task_is_polled_before_new_queued_generation(tmp_path):
    queue = InMemoryRunQueue()
    old = await queue.create_run(scope(), request(), idempotency_key="bfl-due-priority-old")
    first = FakeBfl(pending=True)
    await worker(tmp_path, queue, first).run_once()
    queued = await queue.create_run(scope(), request(), idempotency_key="bfl-due-priority-new")
    queue._runs[old.run.run_id].provider_next_reconcile_at = datetime.now(UTC) - timedelta(seconds=1)
    second = FakeBfl()
    assert await worker(tmp_path, queue, second).run_once() == old.run.run_id
    assert second.submit_calls == 0 and second.poll_calls == 1
    assert (await queue.get_run(scope(), queued.run.run_id)).status == RunStatus.QUEUED


@pytest.mark.asyncio
async def test_snapshot_provider_mismatch_cannot_bypass_durable_dispatch(tmp_path):
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-snapshot-mismatch")
    queue._runs[created.run.run_id].request_json["provider_id"] = "google"
    provider = FakeBfl()
    await worker(tmp_path, queue, provider).run_once()
    assert provider.submit_calls == provider.poll_calls == 0
    assert (await queue.get_run(scope(), created.run.run_id)).status == RunStatus.QUARANTINED


@pytest.mark.asyncio
async def test_known_submit_rejection_preserves_actual_reason(tmp_path):
    class Rejected(FakeBfl):
        async def submit(self, value):
            self.submit_calls += 1
            raise BflImageProviderError("payment_required", submission_uncertain=False)

    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(), idempotency_key="bfl-known-rejection")
    provider = Rejected()
    await worker(tmp_path, queue, provider).run_once()
    saved = await queue.get_run(scope(), created.run.run_id)
    assert saved.status == RunStatus.FAILED
    events = await queue.events(scope(), saved.run_id)
    assert events[-1]["payload"]["reason"] == "payment_required"
    assert saved.provider_generation_state != "submit_uncertain"
    assert provider.submit_calls == 1 and provider.poll_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("setting,value", [("mask", "ignored-mask"), ("cfg", 4), ("batch_size", 2)])
async def test_unknown_pinned_control_is_not_silently_removed_before_submit(tmp_path, setting, value):
    queue = InMemoryRunQueue()
    raw = request()
    raw["image_selection"]["settings"][setting] = value
    created = await queue.create_run(scope(), raw, idempotency_key=f"bfl-unknown-control-{setting}")
    provider = FakeBfl()
    await worker(tmp_path, queue, provider).run_once()
    assert provider.submit_calls == provider.poll_calls == 0
    assert (await queue.get_run(scope(), created.run.run_id)).status == RunStatus.QUARANTINED
