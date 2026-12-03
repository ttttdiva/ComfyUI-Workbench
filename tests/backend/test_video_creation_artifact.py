"""通常VideoのProject所有pinと保存設定の再選択に関する回帰。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from generation_studio.assistant_editing import AssistantEditingService, InMemoryAssistantStore
from generation_studio.creative_prompt import GenerationPromptPin, VideoCreativePrompt
from generation_studio.domain import (
    AssetMetadata,
    IdempotencyConflict,
    OutputVersion,
    RunStatus,
    normalize_creation_artifact_pin,
)
from generation_studio.llm import InMemoryPromptStore
from generation_studio.video import PostgresVideoStore, VideoWorkflowUnavailable

from apps.api.main import create_app
from tests.backend.test_video_h3_lora import fixture
from tests.backend.test_video_h3_settings import body_with_controls


def ownership(artifact):
    return {"artifact_id": artifact["artifact_id"], "revision_id": artifact["current_revision_id"], "revision_checksum": artifact["current_revision_checksum"], "media": "video"}


def draft(client, *, settings=None, references=None):
    result = client.post("/api/v1/assistant/artifacts", json={"media": "video", "prompt": "A quiet garden", "label": "New Video Draft", "settings": settings or {}, "references": references or [], "idempotency_key": "video-owner-create-01"})
    assert result.status_code == 201, result.text
    return result.json()


def test_create_save_list_keeps_video_settings_and_references():
    f = fixture()
    settings = {"seed": 730123, "audio": True, "video_profile_id": "vpf_h3video_test", "h3_lora": {"adapter_id": "wad_video_lora_01", "strength": 0.65}, "mode": "manual"}
    refs = [{"reference_id": "ast_video_input_01", "checksum": "a" * 64, "role": "first_frame", "source_type": "asset"}]
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        created = draft(client, settings=settings, references=refs)
        assert all(created["settings"][key] == value for key, value in settings.items())
        assert created["references"] == refs
        settings = {**settings, "seed": 730456, "audio": False, "h3_lora": {"adapter_id": "wad_video_lora_01", "strength": 0.8}}
        saved = client.post(f'/api/v1/assistant/artifacts/{created["artifact_id"]}/save', json={"prompt": "A quiet garden", "settings": settings, "references": refs, "expected_revision_id": created["current_revision_id"], "expected_revision_checksum": created["current_revision_checksum"], "idempotency_key": "video-owner-save-01"})
        assert saved.status_code == 200, saved.text
        listed = client.get("/api/v1/assistant/artifacts")
        assert listed.status_code == 200, listed.text
        row = next(row for row in listed.json()["items"] if row["artifact_id"] == created["artifact_id"])
        assert all(row["settings"][key] == value for key, value in settings.items())
        assert row["references"] == refs
        assert row["current_revision_id"] == saved.json()["current_revision_id"]


@pytest.mark.parametrize(
    ("seed_settings", "seed_present", "expected_seed"),
    [({"seed": None}, True, None), ({"seed": 0}, True, 0), ({}, False, None)],
)
def test_http_creation_get_save_get_preserves_seed_projection(seed_settings, seed_present, expected_seed):
    f = fixture()
    settings = {
        "audio": False,
        "strength": None,
        "denoise": None,
        "variation": None,
        "reasoning_effort": None,
        "max_cost_micros": None,
        **seed_settings,
    }

    def assert_projection(payload):
        projected = payload["settings"]
        assert ("seed" in projected) is seed_present
        if seed_present:
            assert projected["seed"] == expected_seed
        assert projected["audio"] is False
        assert not {"strength", "denoise", "variation", "reasoning_effort", "max_cost_micros"}.intersection(projected)

    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        created = draft(client, settings=settings)
        assert_projection(created)
        first_get = client.get(f'/api/v1/assistant/artifacts/{created["artifact_id"]}')
        assert first_get.status_code == 200, first_get.text
        first = first_get.json()
        assert_projection(first)
        saved = client.post(
            f'/api/v1/assistant/artifacts/{created["artifact_id"]}/save',
            json={
                "prompt": "A quiet garden",
                "settings": settings,
                "expected_revision_id": first["current_revision_id"],
                "expected_revision_checksum": first["current_revision_checksum"],
                "idempotency_key": "video-owner-seed-projection-save-01",
            },
        )
        assert saved.status_code == 200, saved.text
        fresh_get = client.get(f'/api/v1/assistant/artifacts/{created["artifact_id"]}')
        assert fresh_get.status_code == 200, fresh_get.text
        assert_projection(fresh_get.json())


def test_manual_video_http_plan_run_and_list_share_project_owner():
    from tests.video_contract.test_video_contract import _validate

    f = fixture()
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        artifact = draft(client, settings={"seed": 7301011, "audio": False})
        body = body_with_controls(f)
        body["creation_artifact_pin"] = ownership(artifact)
        result = client.post("/api/v1/video/plans/manual", json=body)
        assert result.status_code == 201, result.text
        plan = result.json()
        assert _validate("video-plan.schema.json", plan) == []
        assert _validate("video-plan-requests.schema.json", {**body, "media_settings": plan["media_settings"], "purpose": "video_prompt", "version_refs": None}) == []
        assert plan["creation_artifact_pin"] == ownership(artifact)
        reloaded = PostgresVideoStore._plan_from_row(SimpleNamespace(plan_json=plan))
        assert reloaded.creation_artifact_pin == ownership(artifact)
        preview = client.post(f'/api/v1/video/plans/{plan["video_plan_id"]}/preview', json={"idempotency_key": "video-owner-preview-01", "expected_plan_checksum": plan["plan_checksum"]})
        assert preview.status_code == 200, preview.text
        preview = preview.json()
        application = client.post(f'/api/v1/video/previews/{preview["video_preview_id"]}/apply', json={"confirmed": True, "expected_preview_checksum": preview["preview_checksum"], "idempotency_key": "video-owner-apply-01"})
        assert application.status_code in (200, 201, 202), application.text
        application = application.json()
        run = client.post(f'/api/v1/video/applications/{application["video_application_id"]}/run', json={"proposal_checksum": application["proposal_checksum"], "idempotency_key": "video-owner-run-01"})
        assert run.status_code in (200, 201, 202), run.text
        request = next(iter(f.queue._runs.values())).request_json
        assert request["creation_artifact_pin"] == ownership(artifact)
        assert request["named_inputs"]["seed"] == 7301011
        listed = client.get("/api/v1/assistant/artifacts").json()["items"]
        assert next(row for row in listed if row["artifact_id"] == artifact["artifact_id"])["status"] == "queued"
        # 成功済みRun/OutputVersion/CAS行をfixtureとして公開し、一覧投影の
        # artifact述語から最新動画と保存設定まで同じHTTP経路で読み直す。
        queued = next(iter(f.queue._runs.values()))
        asset = AssetMetadata(asset_id="ast_video_owner_output_01", workspace_id=f.scope.workspace_id, project_id=f.scope.project_id, checksum="c" * 64, mime_type="video/mp4", byte_size=100, storage_key="fixtures/video-owner.mp4", width=1344, height=768, duration_ms=1625)
        output = OutputVersion(output_version_id="outv_video_owner_output_01", output_id="out_video_owner_output_01", workspace_id=f.scope.workspace_id, project_id=f.scope.project_id, asset_id=asset.asset_id, run_id=queued.run_id, manifest_id=queued.manifest_id, version=1, checksum=asset.checksum)
        f.queue._assets[(f.scope.workspace_id, f.scope.project_id, asset.checksum)] = asset
        f.queue._output_versions[output.output_version_id] = output
        f.queue._runs[queued.run_id] = queued.model_copy(update={"status": RunStatus.SUCCEEDED, "output_asset_ids": (asset.asset_id,), "output_version_id": output.output_version_id})
        for response in (client.get("/api/v1/assistant/artifacts"), client.get(f'/api/v1/assistant/artifacts/{artifact["artifact_id"]}')):
            assert response.status_code == 200, response.text
            payload = response.json()
            row = next(item for item in payload["items"] if item["artifact_id"] == artifact["artifact_id"]) if "items" in payload else payload
            assert row["status"] == "succeeded"
            assert row["output_count"] == 1
            assert row["latest_output"]["run_id"] == queued.run_id
            assert row["latest_output"]["asset_id"] == asset.asset_id
            assert row["latest_output"]["output_version_id"] == output.output_version_id
            assert row["latest_output"]["media"] == "video"
            assert row["latest_output"]["checksum"] == asset.checksum
            assert row["latest_output"]["asset_route"] == f"/api/v1/assets/{asset.asset_id}/content"
            assert {asset.asset_id, output.output_version_id} <= set(row["output_ids"])
            assert row["settings"]["seed"] == 7301011 and row["settings"]["audio"] is False


@pytest.mark.parametrize("change", ["checksum", "revision", "foreign", "image"])
def test_video_owner_invalid_pin_is_rejected_before_plan_creation(change):
    f = fixture()
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        artifact = draft(client)
        body = body_with_controls(f)
        pin = ownership(artifact)
        if change == "checksum": pin["revision_checksum"] = "b" * 64
        if change == "revision": pin["revision_id"] = "prv_other_revision_01"
        if change == "foreign": pin["artifact_id"] = "pdr_other_project_01"
        if change == "image": pin["media"] = "image"
        body["creation_artifact_pin"] = pin
        response = client.post("/api/v1/video/plans/manual", json=body)
        assert response.status_code in (403, 409, 422), response.text
        assert not f.store.plans and not f.queue._runs


@pytest.mark.asyncio
async def test_video_owner_is_rechecked_at_run_after_draft_edit():
    f = fixture()
    prompts = InMemoryPromptStore()
    service = AssistantEditingService(InMemoryAssistantStore(), prompt_store=prompts)
    original = await prompts.create_manual_draft(f.scope, "video", "A quiet garden", idempotency_key="video-stale-draft-01")
    pin = await service.prepare_generate(f.scope, original.draft_id)
    f.store.creation_artifact_resolver = service.prepare_generate
    body = body_with_controls(f)
    body["creation_artifact_pin"] = {"artifact_id": pin.artifact_id, "revision_id": pin.revision_id, "revision_checksum": pin.revision_checksum}
    plan = await f.store.create_plan(f.scope, body)
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="video-stale-apply-01", expected_preview_checksum=preview.preview_checksum)
    await prompts.edit_draft_if_current(f.scope, original.draft_id, prompts._manual_output("video", "Another garden"), expected_revision_id=pin.revision_id, expected_checksum=pin.revision_checksum, canonical_json=prompts._manual_canonical("video", "Another garden"), idempotency_key="video-stale-edit-01")
    with pytest.raises(IdempotencyConflict, match="revision changed"):
        await f.store.run_application(f.scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="video-stale-run-01")
    assert not f.queue._runs


def test_natural_video_semantic_pin_stays_distinct_from_project_owner():
    pin = GenerationPromptPin(source="assistant_revision", artifact_id="vpl_natural_video_01", revision_id="prv_natural_video_01", revision_checksum="a" * 64, media="video", canonical_prompt=VideoCreativePrompt(scene="A garden"), compiled_prompt="A garden", settings={})
    owner = {"artifact_id": "pdr_owner_video_01", "revision_id": "prv_owner_video_01", "revision_checksum": "b" * 64, "media": "video"}
    assert normalize_creation_artifact_pin(owner, prompt_pin=pin) == owner
    with pytest.raises(ValueError, match="does not match"):
        normalize_creation_artifact_pin({**owner, "media": "image"}, prompt_pin=pin)
    with pytest.raises(ValueError, match="does not match"):
        normalize_creation_artifact_pin({**owner, "artifact_id": "art_unrelated_video_01"}, prompt_pin=pin)


@pytest.mark.asyncio
async def test_video_owner_fails_closed_without_canonical_resolver():
    f = fixture()
    body = body_with_controls(f)
    body["creation_artifact_pin"] = {"artifact_id": "pdr_owner_video_01", "revision_id": "prv_owner_video_01", "revision_checksum": "b" * 64}
    with pytest.raises(VideoWorkflowUnavailable, match="persistence is unavailable"):
        await f.store.create_plan(f.scope, body)
    assert not f.store.plans


@pytest.mark.asyncio
async def test_natural_video_run_preserves_both_plan_prompt_and_project_owner():
    from tests.video_contract.test_video_contract import _natural_plan

    f = fixture()
    prompts = InMemoryPromptStore()
    service = AssistantEditingService(InMemoryAssistantStore(), prompt_store=prompts)
    original = await prompts.create_manual_draft(f.scope, "video", "A quiet garden", idempotency_key="video-natural-draft-01")
    pin = await service.prepare_generate(f.scope, original.draft_id)
    owner = {"artifact_id": pin.artifact_id, "revision_id": pin.revision_id, "revision_checksum": pin.revision_checksum, "media": "video"}
    f.store.creation_artifact_resolver = service.prepare_generate
    generated = _natural_plan()

    async def generate_video_prompt(scope, payload):
        assert scope == f.scope
        assert payload["creation_artifact_pin"] == owner
        return {key: generated[key] for key in ("prompt", "provider_id", "model_id", "version_refs", "prompt_provenance")}

    f.store.prompt_generator = SimpleNamespace(generate_video_prompt=generate_video_prompt)
    body = body_with_controls(f)
    body.update(mode="natural", natural_request="A quiet garden", version_refs=generated["version_refs"], creation_artifact_pin=owner)
    body.pop("prompt")
    plan = await f.store.create_plan(f.scope, body)
    job = await f.store.create_job(f.scope, plan.video_plan_id, idempotency_key="video-natural-run-01")
    request = (await f.queue.get_run(f.scope, job.run_id)).request_json
    assert request["creation_artifact_pin"] == owner
    assert request["prompt_pin"]["artifact_id"] == plan.video_plan_id
    assert request["prompt_pin"]["revision_id"] == generated["prompt_provenance"]["prompt_revision_id"]
    assert (await f.queue.list_runs_for_creation_artifact(f.scope, original.draft_id))[0].run_id == job.run_id


@pytest.mark.asyncio
async def test_natural_reuse_validates_new_owner_before_edit_and_preserves_it():
    from generation_studio.video import VideoPromptGenerator

    f = fixture()
    prompts = InMemoryPromptStore()
    service = AssistantEditingService(InMemoryAssistantStore(), prompt_store=prompts)
    original = await prompts.create_manual_draft(f.scope, "video", "A quiet garden", idempotency_key="video-reuse-owner-01")
    owner = await service.prepare_generate(f.scope, original.draft_id)
    first_pin = {"artifact_id": owner.artifact_id, "revision_id": owner.revision_id, "revision_checksum": owner.revision_checksum, "media": "video"}
    f.store.creation_artifact_resolver = service.prepare_generate
    generator = VideoPromptGenerator(prompts, allow_fake=True, default_provider_id="llp_fake_local", default_model_id="lmd_fake_local")
    f.store.prompt_generator = generator
    refs = generator._version_refs(prompts.assets.load("video", purpose="video_prompt"))
    body = body_with_controls(f)
    body.update(mode="natural", natural_request="A quiet garden", version_refs=refs, creation_artifact_pin=first_pin)
    body.pop("prompt")
    source = await f.store.create_plan(f.scope, body)
    assert source.prompt_provenance is not None
    await prompts.edit_draft_if_current(f.scope, original.draft_id, prompts._manual_output("video", "A quiet garden"), expected_revision_id=owner.revision_id, expected_checksum=owner.revision_checksum, canonical_json=prompts._manual_canonical("video", "A quiet garden", settings={"seed": 123}), idempotency_key="video-reuse-owner-save-01")
    updated = await service.prepare_generate(f.scope, original.draft_id)
    next_pin = {"artifact_id": updated.artifact_id, "revision_id": updated.revision_id, "revision_checksum": updated.revision_checksum, "media": "video"}
    reuse = {**body, "provider_id": source.provider_id, "model_id": source.model_id, "source_prompt_revision_id": source.prompt_provenance.prompt_revision_id, "expected_source_plan_checksum": source.plan_checksum, "expected_source_revision_checksum": source.prompt_provenance.output_checksum, "idempotency_key": "video-reuse-plan-02"}
    reuse.pop("mode")
    before = len(prompts.revisions)
    with pytest.raises(IdempotencyConflict, match="revision changed"):
        await f.store.reuse_plan(f.scope, source.video_plan_id, reuse)
    assert len(prompts.revisions) == before
    reuse["creation_artifact_pin"] = next_pin
    result = await f.store.reuse_plan(f.scope, source.video_plan_id, reuse)
    assert result.creation_artifact_pin == next_pin
    assert source.creation_artifact_pin == first_pin
    assert result.prompt_provenance.parent_prompt_revision_id == source.prompt_provenance.prompt_revision_id
    job = await f.store.create_job(f.scope, result.video_plan_id, idempotency_key="video-reuse-run-02")
    request = (await f.queue.get_run(f.scope, job.run_id)).request_json
    assert request["creation_artifact_pin"] == next_pin
    assert request["prompt_pin"]["artifact_id"] == result.video_plan_id


@pytest.mark.asyncio
async def test_postgres_video_owner_is_persisted_and_reloaded_without_in_process_cache():
    f = fixture()
    prompts = InMemoryPromptStore()
    service = AssistantEditingService(InMemoryAssistantStore(), prompt_store=prompts)
    draft = await prompts.create_manual_draft(f.scope, "video", "A quiet garden", idempotency_key="video-pg-owner-01")
    pin = await service.prepare_generate(f.scope, draft.draft_id)
    owner = {"artifact_id": pin.artifact_id, "revision_id": pin.revision_id, "revision_checksum": pin.revision_checksum, "media": "video"}

    class Session:
        row = None

        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def scalar(self, query): return self.row
        def add(self, row): self.row = row
        async def commit(self): pass

    session = Session()
    store = PostgresVideoStore(lambda: session, f.queue, workflow_registry=f.registry, h3_runtime_adapter=f.adapter)
    store.creation_artifact_resolver = service.prepare_generate
    body = body_with_controls(f)
    body["creation_artifact_pin"] = owner
    plan = await store.create_plan(f.scope, body, idempotency_key=body["idempotency_key"])
    assert session.row.plan_json["creation_artifact_pin"] == owner
    restarted = PostgresVideoStore(lambda: session, f.queue, workflow_registry=f.registry, h3_runtime_adapter=f.adapter)
    restarted.creation_artifact_resolver = service.prepare_generate
    assert await restarted.create_plan(f.scope, body, idempotency_key=body["idempotency_key"]) == plan
