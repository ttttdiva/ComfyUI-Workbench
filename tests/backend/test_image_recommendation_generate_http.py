"""推薦Preset・Creation pinから通常画像GenerateまでのHTTP回帰。"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter, comfy_lora_adapter_id
from generation_studio.domain import ExecutionManifest, ImageExecutionSelection, MembershipRole, RunStatus, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_semantics import ImageGenerationSemantics
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage

from apps.api.main import create_app


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


@pytest.mark.usefixtures("monkeypatch")
def test_recommendation_preset_creation_reload_and_generate_use_strict_execution_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "vercel_ai_gateway")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_MODEL_ID", "xai/grok-imagine-image-2.0-preview")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_DRIVER_PATH", "packages/vercel-image-driver/dist/cli.js")
    monkeypatch.delenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", raising=False)
    monkeypatch.delenv("NOVELAI_PERSISTENT_API_TOKEN", raising=False)

    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
        )
    )
    catalog = client.get("/api/v1/image-generation/catalog")
    assert catalog.status_code == 200, catalog.text
    selection = next(
        item
        for item in catalog.json()["selections"]
        if item.get("available") is True and item.get("executor_kind") == "remote_image"
    )
    selection_id = selection["image_model_selection_id"]

    preset = client.post(
        "/api/v1/presets",
        json={
            "name": "Recommendation HTTP fixture",
            "prompt": {"positive": "free preset draft", "negative": "preset negative"},
            "model_id": selection_id,
            "metadata": {
                "catalog_recommendations": [{
                    "kind": "catalog_recommendation",
                    "resource_kind": "model",
                    "resource_id": selection_id,
                    "source_ref": "https://example.test/model/recommendation",
                    "revision": "model-http-r1",
                    "settings": {},
                    "positive_prompt": "server recommendation overlay",
                    "negative_prompt": "",
                }],
            },
        },
    )
    assert preset.status_code == 201, preset.text
    preset_row = preset.json()
    preset_ref = {
        "preset_id": preset_row["preset_id"],
        "preset_revision": preset_row["revision"],
        "preset_revision_id": preset_row["revision_id"],
        "checksum": preset_row["checksum"],
    }

    created = client.post(
        "/api/v1/assistant/artifacts",
        json={"media": "image", "prompt": "free creation draft", "idempotency_key": "recommendation-http-create"},
    )
    assert created.status_code == 201, created.text
    artifact = created.json()
    saved = client.post(
        f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save",
        json={
            "prompt": "free creation draft",
            "settings": {
                "image_model_selection_id": selection_id,
                "recommendation_preset_refs": [preset_ref],
                "recommendation_switches": {"model": {"settingsEnabled": True, "promptEnabled": True}, "loras": {}},
            },
            "expected_revision_id": artifact["current_revision_id"],
            "expected_revision_checksum": artifact["current_revision_checksum"],
            "idempotency_key": "recommendation-http-save",
        },
    )
    assert saved.status_code == 200, saved.text
    reloaded = client.get(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}")
    assert reloaded.status_code == 200, reloaded.text
    pin = {
        "artifact_id": artifact["artifact_id"],
        "revision_id": reloaded.json()["current_revision_id"],
        "revision_checksum": reloaded.json()["current_revision_checksum"],
        "media": "image",
    }

    generated = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "caller prompt is replaced by the Creation pin",
            "input_asset_ids": [],
            "image_model_selection_id": selection_id,
            "accept_metered_generation": True,
            "recommendation_preset_refs": [preset_ref],
            "recommendation_switches": {"model": {"settings_enabled": True, "prompt_enabled": True}, "loras": {}},
            "creation_artifact_pin": pin,
            "idempotency_key": "recommendation-http-generate",
        },
    )
    assert generated.status_code == 202, generated.text
    run = queue._runs[generated.json()["run_id"]]
    execution_trace = run.request_json["image_selection"]["recommendation_trace"]
    assert execution_trace
    assert all("positive_overlay" not in item and "negative_overlay" not in item for item in execution_trace)
    assert all("ignored_settings" not in item and "source_ref" not in item for item in execution_trace)
    audit_trace = run.request_json["recommendation_resolution"]["audit_trace"]
    assert audit_trace[0]["positive_overlay"] == "server recommendation overlay"
    assert audit_trace[0]["source_ref"] == "https://example.test/model/recommendation"

    off = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "explicit recommendation off",
            "input_asset_ids": [],
            "image_model_selection_id": selection_id,
            "accept_metered_generation": True,
            "recommendation_switches": {"model": {"settings_enabled": False, "prompt_enabled": False}, "loras": {}},
            "idempotency_key": "recommendation-http-generate-off",
        },
    )
    assert off.status_code == 202, off.text
    off_run = queue._runs[off.json()["run_id"]]
    assert off_run.request_json["recommendation_switches"] == {
        "model": {"settings_enabled": False, "prompt_enabled": False},
        "loras": {},
    }
    off_run.status = RunStatus.SUCCEEDED
    off_run.manifest_id = "man_recommendation_http_history"
    off_selection = ImageExecutionSelection.model_validate(off_run.request_json["image_selection"])
    client.app.state.studio.core_store.register_manifest(
        off_run.manifest_id,
        ExecutionManifest(
            manifest_id=off_run.manifest_id,
            run_id=off_run.run_id,
            scope=scope,
            executor_kind="remote_image",
            provider_id="vercel_ai_gateway",
            model_id=selection_id,
            purpose="image_generation",
            image_selection=off_selection,
            input_asset_ids=(),
        ).model_dump(mode="json"),
        scope,
    )
    restored = client.get(f"/api/v1/jobs/{off_run.run_id}")
    assert restored.status_code == 200, restored.text
    snapshot = restored.json()["generation_snapshot"]
    assert snapshot["recommendation_switches"]["model"] == {"settings_enabled": False, "prompt_enabled": False}
    assert snapshot["recommendation_switches"]["loras"] == {}
    assert snapshot["lora_selections"] == []


def test_normal_lora_generation_persists_catalog_validated_history_selection(tmp_path) -> None:
    scope = _scope()
    adapter = FakeComfyAdapter(
        checkpoint_names=("models/fixture.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        lora_names=("characters/hero.safetensors", "styles/ink.safetensors"),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(
        capabilities=capabilities,
        novelai_credential_configured=True,
    )
    selection = next(
        item
        for item in registry.snapshot().selections
        if item.executor_kind == "comfy"
    )
    hero_id = comfy_lora_adapter_id("characters/hero.safetensors")
    ink_id = comfy_lora_adapter_id("styles/ink.safetensors")
    queue = InMemoryRunQueue()
    client = TestClient(
        create_app(
            queue=queue,
            adapter=adapter,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            storage=CasStorage(tmp_path),
            image_catalog=registry,
        )
    )

    generated = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "two people in a studio",
            "image_model_selection_id": selection.image_model_selection_id,
            "generation_settings": {
                "lora_1_id": hero_id,
                "lora_1_strength": 0.8,
                "lora_2_id": ink_id,
                "lora_2_strength": 1.15,
            },
            "idempotency_key": "normal-lora-history-generate",
        },
    )
    assert generated.status_code == 202, generated.text
    run = queue._runs[generated.json()["run_id"]]
    assert run.request_json["image_selection"]["lora_selections"] == [
        {"adapter_id": hero_id, "strength": 0.8},
        {"adapter_id": ink_id, "strength": 1.15},
    ]

    run.status = RunStatus.SUCCEEDED
    run.manifest_id = "man_normal_lora_history"
    persisted_selection = ImageExecutionSelection.model_validate(
        run.request_json["image_selection"]
    )
    client.app.state.studio.core_store.register_manifest(
        run.manifest_id,
        ExecutionManifest(
            manifest_id=run.manifest_id,
            run_id=run.run_id,
            scope=scope,
            executor_kind="comfy",
            provider_id=None,
            model_id=None,
            purpose="image_generation",
            image_selection=persisted_selection,
            input_asset_ids=(),
            workflow_definition_id="wfd_normal_lora_01",
            workflow_version_id="wfv_normal_lora_01",
            workflow_hash="a" * 64,
            compiled_graph_hash="b" * 64,
            compiler_version="fixture",
        ).model_dump(mode="json"),
        scope,
    )
    restored = client.get(f"/api/v1/jobs/{run.run_id}")
    assert restored.status_code == 200, restored.text
    snapshot = restored.json()["generation_snapshot"]
    assert snapshot["lora_selections"] == [
        {"adapter_id": hero_id, "strength": 0.8, "settings_enabled": None, "prompt_enabled": None},
        {"adapter_id": ink_id, "strength": 1.15, "settings_enabled": None, "prompt_enabled": None},
    ]


def test_structured_semantics_roundtrip_through_http_history_snapshot(tmp_path) -> None:
    scope = _scope()
    adapter = FakeComfyAdapter(
        checkpoint_names=("models/fixture.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        extra_node_classes=("ConditioningSetAreaPercentage", "ConditioningCombine"),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(
        capabilities=capabilities,
        novelai_credential_configured=True,
    )
    selection = next(
        item
        for item in registry.snapshot().selections
        if item.executor_kind == "comfy"
    )
    semantics = {
        "characters": [
            {"prompt": "left person", "region": {"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0}},
            {"prompt": "right person", "region": {"x": 0.5, "y": 0.0, "width": 0.5, "height": 1.0}},
        ],
        "preserve_character_order": True,
        "vibes": [],
    }
    queue = InMemoryRunQueue()
    client = TestClient(
        create_app(
            queue=queue,
            adapter=adapter,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            storage=CasStorage(tmp_path),
            image_catalog=registry,
        )
    )

    generated = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "shared scene",
            "image_model_selection_id": selection.image_model_selection_id,
            "image_semantics": semantics,
            "idempotency_key": "structured-semantics-history",
        },
    )
    assert generated.status_code == 202, generated.text
    run = queue._runs[generated.json()["run_id"]]
    canonical_semantics = ImageGenerationSemantics.model_validate(semantics).model_dump(mode="json")
    assert run.request_json["image_semantics"] == canonical_semantics

    run.status = RunStatus.SUCCEEDED
    run.manifest_id = "man_structured_semantics"
    persisted_selection = ImageExecutionSelection.model_validate(
        run.request_json["image_selection"]
    )
    client.app.state.studio.core_store.register_manifest(
        run.manifest_id,
        ExecutionManifest(
            manifest_id=run.manifest_id,
            run_id=run.run_id,
            scope=scope,
            executor_kind="comfy",
            provider_id=None,
            model_id=None,
            purpose="image_generation",
            prompt="shared scene",
            image_selection=persisted_selection,
            image_semantics=canonical_semantics,
            input_asset_ids=(),
            workflow_definition_id="wfd_structured_semantics",
            workflow_version_id="wfv_structured_semantics",
            workflow_hash="a" * 64,
            compiled_graph_hash="b" * 64,
            compiler_version="fixture",
        ).model_dump(mode="json"),
        scope,
    )
    restored = client.get(f"/api/v1/jobs/{run.run_id}")
    assert restored.status_code == 200, restored.text
    snapshot = restored.json()["generation_snapshot"]
    assert snapshot["prompt"] == "shared scene"
    assert len(snapshot["image_semantics"]["characters"]) == 2
    assert snapshot["image_semantics"]["characters"][0]["region"]["x"] == 0.0
    assert snapshot["image_semantics"]["characters"][1]["region"]["x"] == 0.5
