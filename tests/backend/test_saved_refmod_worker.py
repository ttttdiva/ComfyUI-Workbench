"""保存済みRefModのworker再検証。外部GPUを使わない認可境界。"""
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from apps.worker.runner import StudioWorker
from generation_studio.comfy import ComfyAdapterError
from generation_studio.domain import MembershipRole, RunStatus, ScopeContext


@pytest.fixture
def case():
    scope = ScopeContext(principal_id="prn_worker123", session_id="ses_worker123", workspace_id="wsp_test1234", project_id="prj_test1234", role=MembershipRole.WORKER)
    snapshot = {"refmod_id": "h3mod_12345678", "revision": 2, "sha256": "a" * 64,
        "source_checksum": "b" * 64, "source_asset_id": "ast_test1234", "source_reference_id": "h3ref_test1234",
        "source_reference_revision": 1, "runtime_logical_name": "studio/test", "variant": "full",
        "video_vae_sha256": "c" * 64, "extractor_revision": "d" * 40}
    ref = {"kind": "reference", "revision": 1, "asset_id": snapshot["source_asset_id"], "checksum": snapshot["source_checksum"]}
    production_store = SimpleNamespace(get=AsyncMock(return_value=ref), shared_owner=AsyncMock(return_value="prn_owner123"))
    service = SimpleNamespace(store=production_store, saved_video_refmod=AsyncMock(return_value=dict(snapshot)), shared_video_refmod=AsyncMock(return_value=dict(snapshot)))
    worker = SimpleNamespace(scope=scope, saved_refmod_service=service, saved_refmod_connection=AsyncMock(return_value=None),
        store=SimpleNamespace(resolve_h3_media_metadata=AsyncMock(return_value={"checksum": snapshot["source_checksum"], "state": "ready", "mime_type": "image/png"})),
        _record_value=StudioWorker._record_value)
    run = SimpleNamespace(principal_id="prn_owner123", workspace_id=scope.workspace_id, project_id=scope.project_id, request_json={"saved_refmod": snapshot})
    return worker, run


async def test_owner_and_shared_refmod_are_revalidated(case):
    worker, run = case
    await StudioWorker._revalidate_saved_refmod(worker, run)
    worker.saved_refmod_connection.return_value = "con_test1234"
    run.principal_id = "prn_companion123"
    run.request_json["external_video_submission"] = {"connection_id": "con_test1234"}
    await StudioWorker._revalidate_saved_refmod(worker, run)
    worker.saved_refmod_service.shared_video_refmod.assert_awaited_once()
    assert worker.store.resolve_h3_media_metadata.await_args.args[0].principal_id == "prn_owner123"


@pytest.mark.parametrize("changed", ["connection", "snapshot", "reference", "asset", "revoked"])
async def test_worker_rejects_changed_or_revoked_evidence(case, changed):
    worker, run = case
    worker.saved_refmod_connection.return_value = "con_test1234"
    run.request_json["external_video_submission"] = {"connection_id": "con_test1234"}
    if changed == "connection":
        run.request_json["external_video_submission"]["connection_id"] = "con_other1234"
    elif changed == "snapshot":
        worker.saved_refmod_service.shared_video_refmod.return_value["sha256"] = "e" * 64
    elif changed == "reference":
        worker.saved_refmod_service.store.get.return_value["revision"] = 2
    elif changed == "asset":
        worker.store.resolve_h3_media_metadata.return_value["state"] = "deleted"
    else:
        worker.saved_refmod_connection.side_effect = ValueError("revoked")
    with pytest.raises(ComfyAdapterError):
        await StudioWorker._revalidate_saved_refmod(worker, run)


async def test_saved_prompt_retries_transient_reads_with_the_same_id():
    prompt_id = "known-refmod-prompt"
    lease = object()
    operation = AsyncMock(side_effect=[
        ComfyAdapterError("temporary network error", retryable=True),
        {"status": "ready"},
    ])
    known_ids = []

    async def fenced_call(run_id, lease, callback, *, prompt_id, **kwargs):
        known_ids.append(prompt_id)
        return await callback(), lease

    worker = SimpleNamespace(
        config=SimpleNamespace(max_poll_seconds=60, max_poll_attempts=3, poll_seconds=0.05),
        _comfy_call_with_lease=fenced_call,
    )
    result, returned_lease, retries = await StudioWorker._retry_known_prompt_read(
        worker, "saved-refmod-run", lease, operation, prompt_id=prompt_id,
        started=time.monotonic(), retry_attempts_used=0,
    )

    assert result == {"status": "ready"}
    assert returned_lease is lease
    assert retries == 1
    assert operation.await_count == 2
    assert known_ids == [prompt_id, prompt_id, prompt_id]


@pytest.mark.parametrize("uncertain", [False, True])
async def test_saved_refmod_fixes_prompt_id_before_provider_post(uncertain):
    lease = object()
    run = SimpleNamespace(run_id="saved-refmod-run")
    reserved = []
    sent = []

    async def set_prompt(_, prompt_id):
        reserved.append(prompt_id)

    async def submit(graph, manifest, *, prompt_id):
        assert reserved == [prompt_id]
        sent.append(prompt_id)
        if uncertain:
            raise ComfyAdapterError("temporary network error", retryable=True)
        return SimpleNamespace(prompt_id=prompt_id)

    async def fenced_call(run_id, lease, callback, *, prompt_id):
        assert reserved == [prompt_id]
        return await callback(), lease

    worker = SimpleNamespace(
        adapter=SimpleNamespace(submit_reserved=submit),
        _heartbeat=AsyncMock(return_value=lease),
        _get=AsyncMock(return_value=SimpleNamespace(cancel_requested=False, status=RunStatus.RUNNING)),
        _set_prompt=set_prompt,
        _comfy_call_with_lease=fenced_call,
    )
    result, _ = await StudioWorker._submit_saved_refmod(worker, run, lease, {}, object())

    assert len(sent) == 1
    assert sent == reserved
    if uncertain:
        assert result is None
    else:
        assert result.prompt_id == reserved[0]
