"""プレビズ専用 Run admission・取得再開・receipt の fake/SQL 契約検証。"""
from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from generation_studio.domain import (
    ExecutionManifest,
    FencingError,
    InvalidTransition,
    MembershipRole,
    RunSnapshot,
    RunStatus,
    ScopeContext,
    ScopeViolation,
    body_digest,
    validate_previs_video_manifest,
    validate_previs_video_request,
)
from generation_studio.previs_video import (
    CostQuote,
    FinalSettings,
    PrevisSettings,
    canonical_depth_settings,
    digest,
    stage_run_request,
)
from generation_studio.provider_lifecycle import PREVIS_VIDEO_PAIRS, validated_provider_receipt
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunRepository, PostgresRunStore


def scope():
    return ScopeContext(principal_id="prn_previs_owner_0001", session_id="ses_previs_owner_0001",
                        workspace_id="wsp_previs_workspace1", project_id="prj_previs_project01",
                        role=MembershipRole.OWNER)


def pin(role="source"):
    return {"source_type": "asset", "source_id": "ast_previs_" + role + "0001",
            "asset_id": "ast_previs_" + role + "0001", "checksum": "a" * 64,
            "mime_type": "image/png" if role == "character" else "video/mp4",
            "width": 640, "height": 480, "duration_ms": None if role == "character" else 5000}


def depth_settings():
    settings = canonical_depth_settings()
    settings["execution_identity"] = {
        "upstream_commit": settings["source_revision"], "source_sha256": "b" * 64,
        "runner_sha256": "c" * 64, "python_sha256": "d" * 64,
        "runtime": {name: "1.0.0" for name in ("python", "torch", "torchvision", "numpy", "opencv-python", "einops", "xformers", "tqdm", "easydict")},
        "device": "cpu", "weights_sha256": settings["weights_sha256"],
        "weights_revision": settings["weights_revision"],
    }
    return settings


def request(kind="previs", *, audio="mute"):
    if kind == "depth":
        snapshot = {"source": pin(), "depth_settings": depth_settings()}
    elif kind == "previs":
        snapshot = {"direction_prompt": "被写体へ寄る", "actual_prompt": "被写体へ寄る",
                    "previs_settings": PrevisSettings().model_dump(mode="json")}
    else:
        snapshot = {"source": pin(), "depth": pin("depth"), "character": pin("character"),
                    "depth_settings": depth_settings(), "finish_prompt": "アニメにする",
                    "actual_prompt": "アニメにする", "final_settings": FinalSettings(audio_policy=audio).model_dump(mode="json")}
    stage = {"session_id": "pvp_previs_session01", "stage_id": "pvs_previs_stage0001",
             "stage": kind, "request_snapshot": snapshot, "request_digest": digest(snapshot),
             "dependency_digest": digest(snapshot)}
    if kind != "depth":
        provider, model = PREVIS_VIDEO_PAIRS[kind]
        now = datetime.now(UTC)
        quote = CostQuote(provider_id=provider, model_id=model, currency="USD", source="official",
                          estimated_cost_micros=100, maximum_cost_micros=200,
                          quoted_at=(now - timedelta(seconds=1)).isoformat(),
                          expires_at=(now + timedelta(minutes=10)).isoformat()).model_dump(mode="json")
        approval = {"provider_id": provider, "model_id": model, "stage": kind,
                    "stage_id": stage["stage_id"], "request_digest": stage["request_digest"],
                    "external_asset_ids": [] if kind == "previs" else [pin("depth")["asset_id"], pin("character")["asset_id"]],
                    "external_egress_approved": True, "billing_approved": True,
                    "max_cost_micros": 200, "currency": "USD", "quote_id": quote["quote_id"],
                    "quote": quote, "approved_at": now.isoformat(), "principal_id": scope().principal_id}
        approval["approval_digest"] = digest(approval)
        stage["approval"] = approval
    return stage_run_request(stage)


def run(value=None, **extra):
    value = value or request()
    return RunSnapshot(principal_id=scope().principal_id, workspace_id=scope().workspace_id,
                       project_id=scope().project_id, idempotency_key="previs-contract-test",
                       request_digest=body_digest(value), request_json=deepcopy(value),
                       purpose=value["purpose"], output_kind=value["output_kind"],
                       executor_kind=value["executor_kind"], provider_id=value.get("provider_id"),
                       model_id=value.get("model_id"), input_asset_ids=tuple(value["input_asset_ids"]), **extra)


def receipt(kind="previs", request_id="request_1234"):
    provider, model = PREVIS_VIDEO_PAIRS[kind]
    base = (f"https://queue.fal.run/minimax/h3-max-turbo/requests/{request_id}" if kind == "previs"
            else f"https://api.comfy.org/v2/models/{model}/requests/{request_id}")
    return {"provider_id": provider, "model_id": model, "request_id": request_id,
            "status_url": base + "/status", "response_url": base, "cancel_url": base + "/cancel"}


def rehash(value):
    envelope = value["previs_video"]
    envelope["request_digest"] = digest(envelope["request_snapshot"])
    envelope["dependency_digest"] = envelope["request_digest"]
    approval = envelope.get("approval")
    if approval:
        approval["request_digest"] = envelope["request_digest"]
        approval["approval_digest"] = digest({k: v for k, v in approval.items() if k != "approval_digest"})
    return value


@pytest.mark.parametrize("kind", ["previs", "depth", "final"])
def test_strict_run_and_manifest_accept_only_prepared_stage(kind):
    value = request(kind)
    current = run(value)
    manifest = ExecutionManifest(run_id=current.run_id, scope=scope(), purpose="video_previs",
        executor_kind=value["executor_kind"], provider_id=value.get("provider_id"),
        model_id=value.get("model_id"), input_asset_ids=tuple(value["input_asset_ids"]),
        prompt=value["prompt"], provenance={"previs_video": value["previs_video"]})
    validate_previs_video_manifest(current, manifest)
    assert current.video_plan_id is None
    assert manifest.purpose == "video_previs"


@pytest.mark.parametrize("change", [
    lambda r: r.update(executor_kind="comfy"),
    lambda r: r.update(provider_id="minimax"),
    lambda r: r.update(prompt="unapproved prompt"),
    lambda r: r.update(input_asset_ids=[pin()["asset_id"]]),
    lambda r: r["previs_video"].update(output_policy="generated_output"),
    lambda r: r["previs_video"].update(request_digest="f" * 64),
    lambda r: r["previs_video"].update(dependency_digest="f" * 64),
    lambda r: r["previs_video"].pop("approval"),
    lambda r: r["previs_video"]["approval"].update(billing_approved=False),
    lambda r: r.update(video_plan_id="vpl_unrelated_0001"),
    lambda r: r.update(provider_execution_receipt=receipt()),
])
def test_previs_rejects_unapproved_or_misrouted_envelopes(change):
    value = request()
    change(value)
    with pytest.raises(ValueError):
        validate_previs_video_request(value)


@pytest.mark.parametrize("kind,change", [
    ("depth", lambda r: r.update(provider_id="fal")),
    ("depth", lambda r: r.update(prompt="unexpected")),
    ("depth", lambda r: r["previs_video"].update(output_policy="generated_output")),
    ("depth", lambda r: r["previs_video"]["request_snapshot"]["depth_settings"].update(weights_sha256="f" * 64)),
    ("final", lambda r: r.update(input_asset_ids=[pin("depth")["asset_id"]])),
    ("final", lambda r: r["previs_video"]["request_snapshot"]["character"].update(mime_type="video/mp4")),
    ("final", lambda r: r["previs_video"]["approval"].update(external_asset_ids=[pin()["asset_id"]])),
    ("final", lambda r: r["previs_video"]["approval"].update(max_cost_micros=1)),
    ("final", lambda r: r["previs_video"]["approval"]["quote"].update(maximum_cost_micros=None)),
])
def test_rehashed_semantically_invalid_envelopes_are_rejected(kind, change):
    value = request(kind)
    change(value)
    with pytest.raises(ValueError):
        validate_previs_video_request(rehash(value))


def test_source_audio_asset_is_local_input_only():
    value = request("final", audio="source")
    validated = run(value)
    assert validated.input_asset_ids[-1] == pin()["asset_id"]
    assert pin()["asset_id"] not in value["previs_video"]["approval"]["external_asset_ids"]


def test_local_media_image_transform_contract_is_not_broadened():
    with pytest.raises(ValueError):
        ExecutionManifest(run_id="run_previs_test0001", scope=scope(), executor_kind="local_media",
                          purpose="video_prompt", input_asset_ids=(pin()["asset_id"],))
    with pytest.raises(ValueError):
        ExecutionManifest(run_id="run_previs_test0001", scope=scope(), executor_kind="local_media",
                          purpose="image_transform", input_asset_ids=(pin()["asset_id"],), prompt="no")


@pytest.mark.parametrize("kind", ["previs", "final"])
def test_server_only_receipt_allowlist_and_exact_identity(kind):
    current = run(request(kind))
    good = receipt(kind)
    assert validated_provider_receipt(current, good["request_id"], good) == good
    current.provider_execution_receipt = good
    assert "provider_execution_receipt" not in current.model_dump(mode="json")
    assert "provider_execution_receipt" not in repr(current)
    for field, val in (("response_url", good["response_url"] + "?key=private"),
                       ("status_url", "https://example.org/status"),
                       ("request_id", "different_id"), ("download_url", "https://example.org/file.mp4"),
                       ("token", "secret")):
        bad = {**good, field: val}
        with pytest.raises(ValueError):
            validated_provider_receipt(current, good["request_id"], bad)


async def failed_queue(*, kind="previs", quarantine=False):
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope(), request(kind), idempotency_key="previs-recovery-test")
    lease = await queue.claim_next(scope(), "wrk_previs_old0001")
    await queue.start(scope(), lease)
    await queue.mark_provider_submitting(scope(), lease)
    await queue.bind_provider_generation(scope(), lease, "request_1234", provider_execution_receipt=receipt(kind))
    await queue.record_provider_observation(scope(), lease, "succeeded")
    await queue.mark_output_pending(scope(), lease)
    await queue.fail(scope(), lease, "previs_result_ingest_failed", quarantine=quarantine)
    return queue, created.run.run_id, lease


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,quarantine", [("previs", False), ("final", True)])
async def test_result_resume_never_requeues_and_invalidates_old_fence(kind, quarantine):
    queue, run_id, old_lease = await failed_queue(kind=kind, quarantine=quarantine)
    before = await queue.get_run(scope(), run_id)
    with pytest.raises(InvalidTransition):
        await queue.retry(scope(), run_id)
    resumed = await queue.resume_provider_result(scope(), run_id)
    assert resumed.status == RunStatus.OUTPUT_PENDING and resumed.output_pending
    assert resumed.provider_generation_id == before.provider_generation_id
    assert resumed.provider_execution_receipt == before.provider_execution_receipt
    assert resumed.provider_generation_state == "succeeded"
    assert resumed.fencing_token > old_lease.fencing_token
    assert await queue.claim_next(scope(), "wrk_previs_new0001") is None
    with pytest.raises(FencingError):
        await queue.record_provider_observation(scope(), old_lease, "succeeded")
    fresh = await queue.claim_provider_reconcile_next(scope(), "wrk_previs_new0001")
    assert fresh and fresh.fencing_token > old_lease.fencing_token
    with pytest.raises(InvalidTransition):
        await queue.mark_provider_submitting(scope(), fresh)
    assert resumed.request_json == before.request_json


@pytest.mark.asyncio
@pytest.mark.parametrize("mutate", [
    lambda r: setattr(r, "cancel_requested", True),
    lambda r: setattr(r, "provider_generation_id", None),
    lambda r: setattr(r, "provider_generation_state", "submit_uncertain"),
    lambda r: setattr(r, "provider_generation_state", "failed"),
    lambda r: setattr(r, "quarantine_reason", "previs_result_probe_failed"),
    lambda r: setattr(r, "provider_execution_receipt", None),
    lambda r: setattr(r, "output_version_id", "outv_previs_existing1"),
])
async def test_result_resume_rejects_irrecoverable_states_without_changes(mutate):
    queue, run_id, _ = await failed_queue()
    mutate(queue._runs[run_id])
    previous = deepcopy(queue._runs[run_id].__dict__)
    with pytest.raises(InvalidTransition):
        await queue.resume_provider_result(scope(), run_id)
    assert queue._runs[run_id].__dict__ == previous


@pytest.mark.asyncio
async def test_result_resume_checks_project_scope():
    queue, run_id, _ = await failed_queue()
    other = scope().model_copy(update={"project_id": "prj_previs_other0001"})
    with pytest.raises(ScopeViolation):
        await queue.resume_provider_result(other, run_id)


class FakeSession:
    def __init__(self, current, lease):
        self.rows = [current, lease]
        self.added = []
        self.flush_count = 0
    async def scalar(self, statement):
        assert statement._for_update_arg is not None
        return self.rows.pop(0)
    def add(self, row):
        self.added.append(row)
    async def flush(self):
        self.flush_count += 1


@pytest.mark.asyncio
async def test_postgres_resume_preserves_identity_and_retires_lease():
    current = run(status=RunStatus.FAILED, provider_generation_id="request_1234",
                  provider_generation_state="succeeded", provider_execution_receipt=receipt(),
                  quarantine_reason="previs_result_download_failed")
    row = SimpleNamespace(**current.__dict__, id=current.run_id)
    old = SimpleNamespace(fencing_token=8, lease_expires_at=datetime.now(UTC) + timedelta(minutes=1), heartbeat_at=None)
    session = FakeSession(row, old)
    repo = PostgresRunRepository(session)
    result = await repo.resume_provider_result(scope(), current.run_id)
    assert result.status == RunStatus.OUTPUT_PENDING
    assert old.fencing_token == 9 and old.lease_expires_at <= datetime.now(UTC)
    assert result.provider_generation_id == "request_1234"
    assert result.provider_execution_receipt == receipt()
    assert result.provider_generation_state == "succeeded"
    assert session.flush_count == 1
    assert len(session.added) == 2  # RunEvent と OutboxEvent
    assert hasattr(PostgresRunStore, "resume_provider_result")


@pytest.mark.asyncio
async def test_queued_envelope_is_detached_from_callers_and_duplicate_is_idempotent():
    queue = InMemoryRunQueue()
    value = request()
    original = deepcopy(value)
    first = await queue.create_run(scope(), value, idempotency_key="previs-detached-envelope")
    value["previs_video"]["request_snapshot"]["actual_prompt"] = "changed after create"
    stored = await queue.get_run(scope(), first.run.run_id)
    assert stored.request_json == original
    replay = await queue.create_run(scope(), original, idempotency_key="previs-detached-envelope")
    assert not replay.created and replay.run.run_id == first.run.run_id
    assert len(queue._runs) == 1


def test_manifest_cannot_substitute_other_valid_stage_or_ordinary_purpose():
    original = request()
    current = run(original)
    alternate = deepcopy(original["previs_video"])
    alternate["stage_id"] = "pvs_previs_other0001"
    alternate["approval"]["stage_id"] = alternate["stage_id"]
    alternate["approval"]["approval_digest"] = digest({k: v for k, v in alternate["approval"].items() if k != "approval_digest"})
    manifest = ExecutionManifest(run_id=current.run_id, scope=scope(), purpose="video_previs",
        executor_kind="remote_video", provider_id=current.provider_id, model_id=current.model_id,
        prompt=original["prompt"], provenance={"previs_video": alternate})
    with pytest.raises(ValueError, match="immutable Run"):
        validate_previs_video_manifest(current, manifest)
    with pytest.raises(ValueError):
        ExecutionManifest(run_id=current.run_id, scope=scope(), purpose="video_prompt",
            executor_kind="remote_video", provider_id=current.provider_id, model_id=current.model_id,
            provenance={"previs_video": original["previs_video"]})


@pytest.mark.asyncio
async def test_cancel_requested_late_output_does_not_create_output_rows():
    queue, run_id, _ = await failed_queue()
    await queue.resume_provider_result(scope(), run_id)
    lease = await queue.claim_provider_reconcile_next(scope(), "wrk_previs_new0001")
    current = await queue.cancel(scope(), run_id)
    value = current.request_json
    manifest = ExecutionManifest(run_id=run_id, scope=scope(), purpose="video_previs",
        executor_kind="remote_video", provider_id=current.provider_id, model_id=current.model_id,
        prompt=value["prompt"], provenance={"previs_video": value["previs_video"]})
    output = {"workspace_id": scope().workspace_id, "project_id": scope().project_id,
              "checksum": "b" * 64, "mime_type": "video/mp4", "byte_size": 100,
              "storage_key": "ab/test.mp4", "width": 640, "height": 480, "duration_ms": 5000}
    result = await queue.ingest_output(scope(), lease, manifest, output)
    assert result.status == RunStatus.CANCELLED and result.output_version_id is None
    assert not queue._output_versions and not queue._assets and not queue._manifests
    assert result.provider_generation_id == "request_1234"
    assert result.provider_generation_state == "succeeded"  # Studio取消と外部停止は別状態。


def test_approved_quote_expiry_does_not_invalidate_persisted_result_envelope():
    value = request()
    approval = value["previs_video"]["approval"]
    now = datetime.now(UTC)
    approval["quote"]["quoted_at"] = (now - timedelta(days=2)).isoformat()
    approval["approved_at"] = (now - timedelta(days=2, seconds=-1)).isoformat()
    approval["quote"]["expires_at"] = (now - timedelta(days=1)).isoformat()
    rehash(value)
    assert run(value).purpose == "video_previs"


@pytest.mark.parametrize("change", [
    lambda s: s.pop("execution_identity"),
    lambda s: s["execution_identity"].update(python_path="/private/python"),
    lambda s: s["execution_identity"].update(source_sha256="bad"),
    lambda s: s["execution_identity"].update(upstream_commit="f" * 40),
    lambda s: s["execution_identity"].update(device=["cuda"]),
    lambda s: s["execution_identity"]["runtime"].update(torch="not_installed"),
    lambda s: s["execution_identity"]["runtime"].pop("easydict"),
])
def test_depth_identity_is_bounded_and_checksum_pinned(change):
    value = request("depth")
    change(value["previs_video"]["request_snapshot"]["depth_settings"])
    with pytest.raises(ValueError):
        validate_previs_video_request(rehash(value))


def test_receipts_do_not_extend_ordinary_video_contract():
    ordinary = SimpleNamespace(request_json={"purpose": "video_prompt", "executor_kind": "remote_video",
        "provider_id": "fal", "model_id": PREVIS_VIDEO_PAIRS["previs"][1]})
    with pytest.raises(ValueError):
        validated_provider_receipt(ordinary, "request_1234", receipt())


@pytest.mark.asyncio
async def test_depth_heartbeat_remains_live_during_cas_ingest():
    queue = InMemoryRunQueue()
    await queue.create_run(scope(), request("depth"), idempotency_key="previs-depth-heartbeat")
    lease = await queue.claim_next(scope(), "wrk_previs_depth0001")
    await queue.start(scope(), lease)
    await queue.mark_output_pending(scope(), lease)
    renewed = await queue.heartbeat(scope(), lease)
    assert renewed.fencing_token == lease.fencing_token
    assert renewed.expires_at >= lease.expires_at
