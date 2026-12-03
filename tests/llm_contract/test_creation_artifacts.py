from __future__ import annotations

import asyncio
import hashlib
from fastapi.testclient import TestClient
import pytest
from datetime import UTC, datetime
from types import SimpleNamespace

from apps.api.main import ImageGenerationCapability, create_app
from apps.api.assistant_routes import _creation_artifact_payload, list_creation_artifacts_payload
from generation_studio.assistant_editing import AssistantEditingService, ArtifactSnapshot, CreativeRevision, InMemoryAssistantStore
from generation_studio.creative_prompt import ImageCreativePrompt, VideoCreativePrompt
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore
from generation_studio.h3 import H3Store
from generation_studio.queue import InMemoryRunQueue


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_creation_1234",
        session_id="ses_creation_1234",
        workspace_id="wsp_creation_1234",
        project_id="prj_creation_1234",
        role=MembershipRole.OWNER,
    )


def test_creation_artifact_lifecycle_uses_prompt_store() -> None:
    store = InMemoryPromptStore()
    app = create_app(scope=_scope(), llm_store=store)
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/assistant/artifacts",
            json={"media": "image", "prompt": "A quiet portrait", "label": "Portrait", "idempotency_key": "creation-create-123456"},
        )
        assert created.status_code == 201, created.text
        artifact = created.json()
        assert artifact["media"] == "image"
        assert artifact["label"] == "Portrait"
        assert artifact["prompt"] == "A quiet portrait"
        assert artifact["negative"] == ""
        assert artifact["artifact_id"].startswith("pdr_")
        assert artifact["artifact_id"] not in artifact["label"]

        listed = client.get("/api/v1/assistant/artifacts")
        assert listed.status_code == 200
        assert listed.json()["items"][0]["artifact_id"] == artifact["artifact_id"]
        assert listed.json()["items"][0]["prompt"] == "A quiet portrait"

        renamed = client.patch(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}", json={"label": "Renamed"})
        assert renamed.status_code == 200
        assert renamed.json()["label"] == "Renamed"

        saved = client.post(
            f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save",
            json={
                "prompt": "A brighter portrait",
                "expected_revision_id": artifact["current_revision_id"],
                "expected_revision_checksum": artifact["current_revision_checksum"],
                "idempotency_key": "creation-save-123456",
            },
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["revision"] == 2
        assert saved.json()["label"] == "Renamed"
        assert saved.json()["prompt"] == "A brighter portrait"

        stale = client.post(
            f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save",
            json={
                "prompt": "A stale edit",
                "expected_revision_id": artifact["current_revision_id"],
                "expected_revision_checksum": artifact["current_revision_checksum"],
                "idempotency_key": "creation-save-stale-123456",
            },
        )
        assert stale.status_code == 409


def test_creation_artifact_detail_projects_latest_output_across_revision_edit() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    stamp = datetime.now(UTC)

    class RunStore:
        async def latest_run_for_creation_artifact(self, _scope: ScopeContext, _artifact_id: str):
            return SimpleNamespace(
                output_asset_ids=("ast_detail_projection_12345678",),
                output_version_id="outv_detail_projection_12345678",
                status="succeeded",
                created_at=stamp,
                updated_at=stamp,
            )

        async def count_runs_for_creation_artifact(self, _scope: ScopeContext, _artifact_id: str, *, successful_only: bool = False) -> int:
            assert successful_only is True
            return 1

        async def latest_successful_output_for_creation_artifact(self, _scope: ScopeContext, _artifact_id: str):
            return {
                "run_id": "run_detail_projection_12345678",
                "output_version_id": "outv_detail_projection_12345678",
                "asset_id": "ast_detail_projection_12345678",
                "media": "image",
                "status": "succeeded",
                "asset_route": "/api/v1/assets/ast_detail_projection_12345678/content",
                "checksum": "b" * 64,
                "mime_type": "image/png",
                "width": 640,
                "height": 480,
                "created_at": stamp,
                "updated_at": stamp,
            }

    app = create_app(scope=scope, llm_store=store, run_store=RunStore())
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/assistant/artifacts",
            json={"media": "image", "prompt": "Before output", "idempotency_key": "detail-projection-create-123456"},
        )
        assert created.status_code == 201, created.text
        artifact = created.json()

        detail = client.get(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}")
        assert detail.status_code == 200, detail.text
        projected = detail.json()
        assert projected["workspace_id"] == scope.workspace_id
        assert projected["project_id"] == scope.project_id
        assert projected["current_revision_id"] == artifact["current_revision_id"]
        assert projected["current_revision"]["revision_id"] == artifact["current_revision_id"]
        assert projected["current_revision"]["canonical_prompt"]["positive"] == "Before output"
        assert projected["revisions"]
        assert projected["revisions"][-1]["canonical_prompt"]["positive"] == "Before output"
        assert projected["prompt"] == "Before output"
        assert projected["status"] == "succeeded"
        assert projected["latest_output"]["run_id"] == "run_detail_projection_12345678"
        assert projected["latest_output"]["output_version_id"] == "outv_detail_projection_12345678"
        assert projected["latest_output"]["asset_id"] == "ast_detail_projection_12345678"
        assert (projected["latest_output"]["width"], projected["latest_output"]["height"]) == (640, 480)
        assert {"ast_detail_projection_12345678", "outv_detail_projection_12345678"} <= set(projected["output_ids"])

        saved = client.post(
            f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save",
            json={
                "prompt": "After edit",
                "expected_revision_id": artifact["current_revision_id"],
                "expected_revision_checksum": artifact["current_revision_checksum"],
                "idempotency_key": "detail-projection-save-123456",
            },
        )
        assert saved.status_code == 200, saved.text

        edited_detail = client.get(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}")
        assert edited_detail.status_code == 200, edited_detail.text
        edited = edited_detail.json()
        assert edited["prompt"] == "After edit"
        assert edited["revision"] == 2
        assert edited["latest_output"] == projected["latest_output"]
        assert edited["output_ids"] == projected["output_ids"]

    other_scope = scope.model_copy(update={"project_id": "prj_other_creation_1234"})
    with TestClient(create_app(scope=other_scope, llm_store=store, run_store=RunStore())) as other:
        assert other.get(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}").status_code == 404


def test_non_creation_assistant_artifact_detail_keeps_canonical_projection() -> None:
    scope = _scope()
    service = AssistantEditingService(InMemoryAssistantStore())
    artifact = asyncio.run(service.create_artifact(scope, "image", {"positive": "canonical assistant"}))

    with TestClient(create_app(scope=scope, assistant_editing_service=service)) as client:
        response = client.get(f"/api/v1/assistant/artifacts/{artifact.artifact_id}")

    assert response.status_code == 200, response.text
    assert response.json() == artifact.model_dump(mode="json")


def test_creation_artifact_pin_forces_canonical_image_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "fake_image_provider")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_MODEL_ID", "fake-image-model")
    store = InMemoryPromptStore()
    queue = InMemoryRunQueue()
    asset_id = "ast_creation_pin_ref"
    asset_checksum = hashlib.sha256(b"creation-reference").hexdigest()
    asyncio.run(queue.create_asset(_scope(), {
        "asset_id": asset_id,
        "workspace_id": _scope().workspace_id,
        "project_id": _scope().project_id,
        "checksum": asset_checksum,
        "mime_type": "image/png",
        "byte_size": 18,
        "storage_key": "sha256/creation-reference",
        "state": "ready",
    }))
    app = create_app(
        scope=_scope(),
        llm_store=store,
        queue=queue,
        image_generation_capabilities=(
            ImageGenerationCapability(
                capability_id="igcap_creation_pin_01",
                label="Creation pin test",
                enabled=True,
                configured=True,
                verification="configured",
            ).model_dump(mode="json"),
        ),
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/assistant/artifacts",
            json={
                "media": "image",
                "prompt": "Canonical Project portrait",
                "negative": "watermark",
                "references": [{"reference_id": asset_id, "checksum": asset_checksum, "role": "source_asset", "source_type": "asset"}],
                "idempotency_key": "creation-pin-source-123456",
            },
        )
        assert created.status_code == 201, created.text
        artifact = created.json()

        queued = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "Unrelated caller prompt",
                "negative_prompt": "unrelated negative",
                "input_asset_ids": [],
                "creation_artifact_pin": {
                    "artifact_id": artifact["artifact_id"],
                    "revision_id": artifact["current_revision_id"],
                    "revision_checksum": artifact["current_revision_checksum"],
                    "media": "image",
                },
                "idempotency_key": "creation-pin-generate-123456",
            },
        )
        assert queued.status_code == 202, queued.text
        run = queue._runs[queued.json()["run_id"]]
        assert run.request_json["prompt"] == "Canonical Project portrait"
        assert run.request_json["negative_prompt"] == "watermark"
        assert run.request_json["input_asset_ids"] == [asset_id]
        assert run.request_json["creation_artifact_pin"]["artifact_id"] == artifact["artifact_id"]


@pytest.mark.parametrize("pin_format", ["creation", "legacy"])
def test_masked_creation_pin_rejects_dropped_mask_before_any_run(monkeypatch: pytest.MonkeyPatch, pin_format: str) -> None:
    import generation_studio.local_edit as local_edit
    checked_submissions = []
    original_check = local_edit.masked_edit_issue
    def record_check(*args, **kwargs):
        checked_submissions.append(kwargs.get("submitted_semantics"))
        return original_check(*args, **kwargs)
    monkeypatch.setattr(local_edit, "masked_edit_issue", record_check)
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "fake_image_provider")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_MODEL_ID", "fake-image-model")
    queue = InMemoryRunQueue()
    refs = []
    for identity, checksum, role in (("ast_mask_source_123", "a" * 64, "inpaint"), ("ast_mask_region_123", "b" * 64, "mask")):
        asyncio.run(queue.create_asset(_scope(), {"asset_id": identity, "workspace_id": _scope().workspace_id, "project_id": _scope().project_id, "checksum": checksum, "mime_type": "image/png", "byte_size": 18, "storage_key": f"sha256/{checksum}", "state": "ready"}))
        refs.append({"reference_id": identity, "checksum": checksum, "role": role, "source_type": "asset"})
    app = create_app(scope=_scope(), llm_store=InMemoryPromptStore(), queue=queue, image_generation_capabilities=(ImageGenerationCapability(capability_id="igcap_mask_pin_01", label="Masked pin test", enabled=True, configured=True, verification="configured").model_dump(mode="json"),))
    with TestClient(app) as client:
        created = client.post("/api/v1/assistant/artifacts", json={"media": "image", "prompt": "Synthetic character with open eyes", "references": refs, "settings": {"width": 256, "height": 256, "preview_conversation_context": {"kind": "image", "edit_scope": "masked", "target_reference": refs[0]}, "image_semantics": {"inpaint": {"assetId": refs[0]["reference_id"], "maskAssetId": refs[1]["reference_id"], "addOriginalImage": True}}}, "idempotency_key": "masked-pin-source-123456"})
        assert created.status_code == 201, created.text
        artifact = created.json()
        for semantics, dimensions in (({}, {"width": 256, "height": 256}), ({"inpaint": {"asset_id": refs[0]["reference_id"], "mask_asset_id": refs[1]["reference_id"], "add_original_image": True}}, {"width": 512, "height": 512})):
            pin = {"creation_artifact_pin": {"artifact_id": artifact["artifact_id"], "revision_id": artifact["current_revision_id"], "revision_checksum": artifact["current_revision_checksum"], "media": "image"}} if pin_format == "creation" else {"assistant_artifact_id": artifact["artifact_id"], "assistant_revision_id": artifact["current_revision_id"], "assistant_revision_checksum": artifact["current_revision_checksum"]}
            rejected = client.post("/api/v1/image-generations", json={"prompt": "caller prompt", "image_semantics": semantics, "generation_settings": dimensions, **pin, "idempotency_key": f"masked-pin-reject-{dimensions['width']}-123456"})
            assert rejected.status_code in (422, 409), rejected.text
        assert checked_submissions[0]["inpaint"] is None
        if pin_format == "creation":
            assert checked_submissions[1]["inpaint"]["maskAssetId"] == refs[1]["reference_id"]
        assert not queue._runs


def test_creation_artifact_mutations_require_project_write_access() -> None:
    store = InMemoryPromptStore()
    with TestClient(create_app(scope=_scope(), llm_store=store)) as owner:
        created = owner.post(
            "/api/v1/assistant/artifacts",
            json={"media": "image", "prompt": "Owner prompt", "idempotency_key": "creation-owner-123456"},
        ).json()

    viewer_scope = _scope().model_copy(update={"role": MembershipRole.VIEWER})
    with TestClient(create_app(scope=viewer_scope, llm_store=store)) as viewer:
        denied_create = viewer.post(
            "/api/v1/assistant/artifacts",
            json={"media": "image", "prompt": "Viewer prompt", "idempotency_key": "creation-viewer-123456"},
        )
        assert denied_create.status_code == 403
        denied_rename = viewer.patch(
            f"/api/v1/assistant/artifacts/{created['artifact_id']}",
            json={"label": "Viewer rename"},
        )
        assert denied_rename.status_code == 403
        denied_save = viewer.post(
            f"/api/v1/assistant/artifacts/{created['artifact_id']}/save",
            json={
                "prompt": "Viewer edit",
                "expected_revision_id": created["current_revision_id"],
                "expected_revision_checksum": created["current_revision_checksum"],
                "idempotency_key": "creation-viewer-save-123456",
            },
        )
        assert denied_save.status_code == 403


def test_creation_artifact_rejects_unsafe_prompt_before_persistence() -> None:
    store = InMemoryPromptStore()
    with TestClient(create_app(scope=_scope(), llm_store=store)) as client:
        rejected = client.post(
            "/api/v1/assistant/artifacts",
            json={
                "media": "image",
                "prompt": "https://example.invalid/unsafe",
                "idempotency_key": "creation-unsafe-123456",
            },
        )
        assert rejected.status_code == 422
    assert store.drafts == {}


@pytest.mark.asyncio
async def test_creation_artifact_payload_projects_latest_ready_output_from_async_store() -> None:
    scope = _scope()
    stamp = datetime.now(UTC)
    revision = CreativeRevision(
        revision_id="prv_projection_12345678",
        artifact_id="pdr_projection_12345678",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        media="image",
        canonical_prompt=ImageCreativePrompt(positive="Projected output"),
        checksum_override="a" * 64,
        created_at=stamp,
    )
    snapshot = ArtifactSnapshot(
        artifact_id=revision.artifact_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        media="image",
        current_revision_id=revision.revision_id,
        current_revision_checksum=revision.checksum,
        current_revision=revision,
        revisions=(revision,),
        created_at=stamp,
    )

    class Service:
        async def get_artifact(self, _scope: ScopeContext, _artifact_id: str) -> ArtifactSnapshot:
            return snapshot

    class RunStore:
        async def latest_run_for_creation_artifact(self, _scope: ScopeContext, _artifact_id: str):
            return SimpleNamespace(output_asset_ids=("ast_projection_12345678",), output_version_id="outv_projection_12345678", status="succeeded", created_at=stamp, updated_at=stamp)

        async def count_runs_for_creation_artifact(self, _scope: ScopeContext, _artifact_id: str, *, successful_only: bool = False) -> int:
            assert successful_only is True
            return 1

        async def latest_successful_output_for_creation_artifact(self, _scope: ScopeContext, _artifact_id: str):
            return {"run_id": "run_projection_12345678", "output_version_id": "outv_projection_12345678", "asset_id": "ast_projection_12345678", "media": "image", "status": "succeeded", "asset_route": "/api/v1/assets/ast_projection_12345678/content", "checksum": "b" * 64, "mime_type": "image/png", "width": 3, "height": 2, "created_at": stamp, "updated_at": stamp}

    payload = await _creation_artifact_payload(Service(), scope, snapshot.artifact_id, draft=SimpleNamespace(label="Projection"), run_store=RunStore())
    assert payload["status"] == "succeeded"
    assert payload["output_count"] == 1
    assert payload["latest_output"]["output_version_id"] == "outv_projection_12345678"
    assert payload["latest_output"]["asset_route"] == "/api/v1/assets/ast_projection_12345678/content"
    assert (payload["latest_output"]["width"], payload["latest_output"]["height"]) == (3, 2)


@pytest.mark.asyncio
async def test_h3_plan_keeps_project_video_artifact_link_through_processing() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    creation = await store.create_manual_draft(scope, "video", "A linked Project scene", label="Linked video")
    h3 = H3Store(prompt_store=store)
    job = await h3.create_job(
        scope,
        natural_request="A linked Project scene",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="creation-h3-link-123456",
        prompt_draft_id=creation.draft_id,
    )
    plan = await h3.get_plan(scope, job.plan_id or "")
    assert plan.prompt_draft_id == creation.draft_id
    assert plan.prompt_draft_revision_id == creation.current_revision_id
    assert plan.prompt_draft_revision_checksum
    assert job.prompt_draft_revision_id == plan.prompt_draft_revision_id
    assert job.prompt_draft_revision_checksum == plan.prompt_draft_revision_checksum
    processed = await h3.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    assert processed.status == "succeeded"
    processed_plan = await h3.get_plan(scope, job.plan_id or "")
    assert processed_plan.prompt_draft_id == creation.draft_id
    reused = await h3.reuse_revision(
        scope,
        processed_plan.current_revision_id or "",
        idempotency_key="creation-h3-reuse-123456",
    )
    reused_plan = await h3.get_plan(scope, reused.plan_id or "")
    assert reused_plan.prompt_draft_id == creation.draft_id
    assert reused_plan.prompt_draft_revision_id == creation.current_revision_id
    assert reused_plan.prompt_draft_revision_checksum == processed_plan.prompt_draft_revision_checksum


@pytest.mark.asyncio
async def test_h3_reuse_rejects_stale_project_video_revision_without_allocating_a_plan() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    creation = await store.create_manual_draft(scope, "video", "A linked Project scene", label="Linked video")
    h3 = H3Store(prompt_store=store)
    job = await h3.create_job(
        scope,
        natural_request="A linked Project scene",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="creation-h3-stale-base-123456",
        prompt_draft_id=creation.draft_id,
    )
    await h3.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    plan = await h3.get_plan(scope, job.plan_id or "")
    current = await store.get_revision(scope, creation.current_revision_id or "")
    await store.edit_draft(
        scope,
        creation.draft_id,
        current.output.model_copy(update={"positive": "A newer Project scene"}),
        idempotency_key="creation-h3-project-edit-123456",
    )
    job_count = len(h3.jobs)
    plan_count = len(h3.plans)
    with pytest.raises(IdempotencyConflict, match="current revision changed"):
        await h3.reuse_revision(
            scope,
            plan.current_revision_id or "",
            idempotency_key="creation-h3-stale-reuse-123456",
        )
    assert len(h3.jobs) == job_count
    assert len(h3.plans) == plan_count


@pytest.mark.asyncio
async def test_h3_worker_terminalizes_a_stale_project_video_job() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    creation = await store.create_manual_draft(scope, "video", "Pinned scene", label="Pinned video")
    h3 = H3Store(prompt_store=store)
    job = await h3.create_job(
        scope,
        natural_request="Pinned scene",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="creation-h3-stale-worker-123456",
        prompt_draft_id=creation.draft_id,
    )
    current = await store.get_revision(scope, creation.current_revision_id or "")
    await store.edit_draft(
        scope,
        creation.draft_id,
        current.output.model_copy(update={"positive": "Newer scene"}),
        idempotency_key="creation-h3-stale-worker-edit-123456",
    )

    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    failed = await h3.process_next(worker_scope)
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error_code == "stale_prompt_draft_revision"
    prompt_job = await store.get_job(scope, job.prompt_generation_job_id or "")
    assert prompt_job.status == "cancelled"
    assert await h3.process_next(worker_scope) is None


@pytest.mark.asyncio
async def test_h3_initial_job_retry_replays_after_project_revision_advances() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    creation = await store.create_manual_draft(scope, "video", "Pinned scene", label="Pinned video")
    h3 = H3Store(prompt_store=store)
    request = {
        "natural_request": "Pinned scene",
        "purpose": "h3_base",
        "provider_id": "fake",
        "model_id": "fake-v1",
        "mode": "T2VA",
        "idempotency_key": "creation-h3-replay-123456",
        "prompt_draft_id": creation.draft_id,
    }
    first = await h3.create_job(scope, **request)
    current = await store.get_revision(scope, creation.current_revision_id or "")
    await store.edit_draft(
        scope,
        creation.draft_id,
        current.output.model_copy(update={"positive": "Newer scene"}),
        idempotency_key="creation-h3-replay-edit-123456",
    )

    replay = await h3.create_job(scope, **request)
    assert replay.job_id == first.job_id
    assert replay.prompt_draft_revision_id == first.prompt_draft_revision_id
    assert replay.prompt_draft_revision_checksum == first.prompt_draft_revision_checksum


@pytest.mark.asyncio
async def test_pre_pin_standalone_h3_generated_draft_remains_mutable() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    h3 = H3Store(prompt_store=store)
    job = await h3.create_job(
        scope,
        natural_request="A historical standalone scene",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="creation-h3-legacy-standalone-123456",
    )
    await h3.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    plan = await h3.get_plan(scope, job.plan_id or "")
    generic_job = await store.get_job(scope, plan.prompt_generation_job_id or "")
    # Recreate the unambiguous pre-0029 row shape: processed standalone plans
    # adopted their generic PromptJob draft but had no Project revision pin.
    h3.plans[plan.plan_id] = plan.model_copy(update={
        "prompt_draft_id": generic_job.draft_id,
        "prompt_draft_revision_id": None,
        "prompt_draft_revision_checksum": None,
    })
    preview = await h3.preview(scope, plan.plan_id, idempotency_key="creation-h3-legacy-preview-123456")
    assert preview.plan_id == plan.plan_id


@pytest.mark.asyncio
async def test_creation_artifact_list_batch_matches_scoped_queries() -> None:
    scope = _scope()
    stamp = datetime.now(UTC)
    draft = SimpleNamespace(draft_id="pdr_batch_12345678", input=SimpleNamespace(media="image"), label="Batch")
    revision = CreativeRevision(revision_id="prv_batch_12345678", artifact_id=draft.draft_id,
        workspace_id=scope.workspace_id, project_id=scope.project_id or "", media="image",
        canonical_prompt=ImageCreativePrompt(positive="Batch"), checksum_override="a" * 64, created_at=stamp)
    snapshot = ArtifactSnapshot(artifact_id=draft.draft_id, workspace_id=scope.workspace_id,
        project_id=scope.project_id or "", media="image", current_revision_id=revision.revision_id,
        current_revision_checksum=revision.checksum, current_revision=revision, revisions=(revision,), created_at=stamp)
    run = SimpleNamespace(output_asset_ids=("ast_batch_12345678",), output_version_id="outv_batch_12345678", status="succeeded", created_at=stamp, updated_at=stamp)
    output = {"run_id": "run_batch", "output_version_id": run.output_version_id, "asset_id": run.output_asset_ids[0], "media": "image", "created_at": stamp, "updated_at": stamp}

    class PromptStore:
        async def list_drafts(self, *_args, **_kwargs):
            return [draft]
        async def get_draft(self, *_args):
            raise AssertionError("draft was fetched again")

    class Service:
        prompt_store = PromptStore()
        async def project_prompt_draft(self, _scope, supplied):
            assert supplied is draft
            return snapshot
        async def get_artifact(self, *_args):
            raise AssertionError("projection was fetched again")

    class Scoped:
        async def latest_run_for_creation_artifact(self, *_args):
            return run
        async def count_runs_for_creation_artifact(self, *_args, **_kwargs):
            return 1
        async def latest_successful_output_for_creation_artifact(self, *_args):
            return output

    class Batch(Scoped):
        calls = 0
        async def creation_artifact_run_summaries(self, _scope, ids):
            self.calls += 1
            assert ids == [draft.draft_id]
            return {draft.draft_id: {"latest_run": run, "successful_count": 1, "latest_output": output}}
        async def latest_run_for_creation_artifact(self, *_args):
            raise AssertionError("per-artifact query")
        async def count_runs_for_creation_artifact(self, *_args, **_kwargs):
            raise AssertionError("per-artifact query")
        async def latest_successful_output_for_creation_artifact(self, *_args):
            raise AssertionError("per-artifact query")

    class H3:
        calls = 0
        async def load_scope(self, *_args):
            self.calls += 1

    h3 = H3()
    batch = Batch()
    expected = await list_creation_artifacts_payload(Service(), scope, run_store=Scoped(), h3_store=h3, storage=None)
    actual = await list_creation_artifacts_payload(Service(), scope, run_store=batch, h3_store=h3, storage=None)
    assert h3.calls == 0
    assert batch.calls == 1
    assert actual == expected
    assert actual["items"][0]["output_count"] == 1


@pytest.mark.asyncio
async def test_creation_artifact_list_fallback_resolves_h3_link() -> None:
    scope = _scope()
    stamp = datetime.now(UTC)
    artifact_id = "pdr_h3fallback_12345678"
    revision = CreativeRevision(revision_id="prv_h3fallback_12345678", artifact_id=artifact_id,
        workspace_id=scope.workspace_id, project_id=scope.project_id or "", media="video",
        canonical_prompt=VideoCreativePrompt(scene="Scene"), checksum_override="a" * 64, created_at=stamp)
    snapshot = ArtifactSnapshot(artifact_id=artifact_id, workspace_id=scope.workspace_id,
        project_id=scope.project_id or "", media="video", current_revision_id=revision.revision_id,
        current_revision_checksum=revision.checksum, current_revision=revision, revisions=(revision,), created_at=stamp)
    class H3:
        plans = {"h3p_link": SimpleNamespace(prompt_draft_id=artifact_id)}
        loaded = False
        async def load_scope(self, _scope):
            self.loaded = True
    class Runs:
        async def list_runs(self, _scope, *, limit):
            return [SimpleNamespace(request_json={"h3_plan_id": "h3p_link"}, output_asset_ids=("ast_link",),
                output_version_id="outv_link", status="succeeded", updated_at=stamp)]
    h3 = H3()
    payload = await _creation_artifact_payload(SimpleNamespace(), scope, artifact_id, snapshot=snapshot, run_store=Runs(), h3_store=h3)
    assert h3.loaded
    assert payload["output_count"] == 1
    assert "ast_link" in payload["output_ids"]
