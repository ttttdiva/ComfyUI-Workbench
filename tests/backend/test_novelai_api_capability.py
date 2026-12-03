from __future__ import annotations

import asyncio
import hashlib

from fastapi.testclient import TestClient
import pytest

from apps.api.main import _build_image_catalog, create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.comfy import ComfyCapabilities, comfy_checkpoint_model_id
from generation_studio.novelai_image_provider import (
    NOVELAI_DEFAULT_API_MODEL_ID,
    NOVELAI_V5_CURATED_API_MODEL_ID,
    NOVELAI_V5_FULL_API_MODEL_ID,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.llm import InMemoryPromptStore


def _set_novelai_env(monkeypatch, external_model_id: str) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", external_model_id)
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")


def _asset_metadata(scope: ScopeContext, asset_id: str, *, state: str = "ready", mime_type: str = "image/png") -> dict[str, object]:
    payload = asset_id.encode("utf-8")
    return {
        "asset_id": asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": hashlib.sha256(payload).hexdigest(),
        "mime_type": mime_type,
        "byte_size": len(payload),
        "storage_key": f"sha256/{asset_id}",
        "state": state,
    }


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_novelai_blank_model_env_uses_v45_default_but_fails_closed_without_token(monkeypatch) -> None:
    for name in (
        "GENERATION_STUDIO_IMAGE_PROVIDER_ID",
        "GENERATION_STUDIO_NOVELAI_API_MODEL_ID",
        "NOVELAI_PERSISTENT_API_TOKEN",
        "GENERATION_STUDIO_IMAGE_MODEL_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    scope = _scope()
    client = TestClient(create_app(queue=InMemoryRunQueue(), scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities")
    assert capability.status_code == 200
    payload = capability.json()
    assert payload["capabilities"][0]["capability_id"] == "igcap_novelai_opus_01"
    assert payload["capabilities"][0]["enabled"] is False
    assert payload["max_input_assets"] == 18
    rejected = client.post(
        "/api/v1/image-generations",
        json={"prompt": "not sent", "input_asset_ids": [], "idempotency_key": "novelai-default-01"},
    )
    assert rejected.status_code == 503


def test_novelai_blank_model_env_pins_the_v45_builtin_when_token_is_configured(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.delenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", raising=False)
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
    assert capability["capability_id"] == "igcap_novelai_opus_01"
    assert capability["enabled"] is True
    assert capability["default_width"] == 1024
    assert capability["default_height"] == 1024

    queued = client.post(
        "/api/v1/image-generations",
        json={"prompt": "default model", "input_asset_ids": [], "idempotency_key": "novelai-default-model-01"},
    )
    assert queued.status_code == 202
    run = queue._runs[queued.json()["run_id"]]
    assert run.model_id == "novelai-diffusion-v4.5-full"
    assert run.request_json["novelai_api_model_id"] == NOVELAI_DEFAULT_API_MODEL_ID


def test_novelai_capability_is_server_owned_and_text_only_when_configured(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", NOVELAI_DEFAULT_API_MODEL_ID)
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities").json()
    assert capability["capabilities"][0]["enabled"] is True
    assert capability["capabilities"][0]["default_steps"] == 28
    assert capability["capabilities"][0]["default_width"] == 1024
    assert capability["max_input_assets"] == 18

    queued = client.post(
        "/api/v1/image-generations",
        json={"prompt": "text only", "input_asset_ids": [], "idempotency_key": "novelai-config-01"},
    )
    assert queued.status_code == 202
    run = queue._runs[queued.json()["run_id"]]
    assert run.provider_id == "novelai"
    assert run.model_id == "novelai-diffusion-v4.5-full"
    assert run.request_json["novelai_api_model_id"] == NOVELAI_DEFAULT_API_MODEL_ID

    ref_rejected = client.post(
        "/api/v1/image-generations",
        json={"prompt": "reference blocked", "input_asset_ids": ["ast_abcdefgh"], "idempotency_key": "novelai-config-02"},
    )
    assert ref_rejected.status_code == 422


def test_novelai_v45_generic_references_require_explicit_roles_and_metered_consent(
    monkeypatch,
) -> None:
    _set_novelai_env(monkeypatch, NOVELAI_DEFAULT_API_MODEL_ID)
    scope = _scope()
    queue = InMemoryRunQueue()
    source_ids = ("ast_v45ref01", "ast_v45ref02")
    for asset_id in source_ids:
        asyncio.run(queue.create_asset(scope, _asset_metadata(scope, asset_id)))
    client = TestClient(
        create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope))
    )

    capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
    assert capability["max_reference_assets"] == 3

    missing_role = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "missing explicit role",
            "input_asset_ids": list(source_ids),
            "attachment_roles": {source_ids[0]: "reference"},
            "accept_metered_generation": True,
            "idempotency_key": "novelai-v45-ref-role",
        },
    )
    assert missing_role.status_code == 422

    missing_consent = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "missing paid consent",
            "input_asset_ids": list(source_ids),
            "attachment_roles": {asset_id: "reference" for asset_id in source_ids},
            "idempotency_key": "novelai-v45-ref-consent",
        },
    )
    assert missing_consent.status_code == 422

    accepted = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "precise references",
            "input_asset_ids": list(source_ids),
            "attachment_roles": {asset_id: "reference" for asset_id in source_ids},
            "accept_metered_generation": True,
            "idempotency_key": "novelai-v45-ref-accepted",
        },
    )
    assert accepted.status_code == 202
    run = queue._runs[accepted.json()["run_id"]]
    assert run.input_asset_ids == source_ids
    assert run.request_json["accept_metered_generation"] is True
    assert run.request_json["_novelai_precise_reference_asset_ids"] == list(source_ids)
    assert run.request_json["image_selection"]["max_reference_assets"] == 3


def test_novelai_v45_generic_references_reject_vibe_or_edit_mixing(monkeypatch) -> None:
    _set_novelai_env(monkeypatch, NOVELAI_DEFAULT_API_MODEL_ID)
    scope = _scope()
    queue = InMemoryRunQueue()
    source_ids = ("ast_v45mix01", "ast_v45mix02")
    for asset_id in source_ids:
        asyncio.run(queue.create_asset(scope, _asset_metadata(scope, asset_id)))
    client = TestClient(
        create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope))
    )
    mixed = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "vibe and precise reference",
            "input_asset_ids": list(source_ids),
            "attachment_roles": {asset_id: "reference" for asset_id in source_ids},
            "image_semantics": {
                "vibes": [{"asset_id": source_ids[0]}],
            },
            "accept_metered_generation": True,
            "idempotency_key": "novelai-v45-ref-vibe-mix",
        },
    )
    assert mixed.status_code == 422


def test_novelai_v45_creation_lineage_is_not_reclassified_as_precise_reference(
    monkeypatch,
) -> None:
    """Server-owned Creation source assets remain lineage, not generic refs."""

    _set_novelai_env(monkeypatch, NOVELAI_DEFAULT_API_MODEL_ID)
    scope = _scope()
    queue = InMemoryRunQueue()
    store = InMemoryPromptStore()
    source_id = "ast_v45creation01"
    source_checksum = hashlib.sha256(b"v45-creation-source").hexdigest()
    asyncio.run(queue.create_asset(scope, {
        "asset_id": source_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": source_checksum,
        "mime_type": "image/png",
        "byte_size": 18,
        "storage_key": "sha256/v45-creation-source",
        "state": "ready",
    }))
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            llm_store=store,
            auth_resolver=FakeScopeResolver(scope),
        )
    )
    created = client.post(
        "/api/v1/assistant/artifacts",
        json={
            "media": "image",
            "prompt": "Pinned V4.5 source",
            "references": [{
                "reference_id": source_id,
                "checksum": source_checksum,
                "role": "source_asset",
                "source_type": "asset",
            }],
            "idempotency_key": "v45-creation-source-01",
        },
    )
    assert created.status_code == 201, created.text
    artifact = created.json()
    queued = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "Caller text is replaced",
            "input_asset_ids": [],
            "creation_artifact_pin": {
                "artifact_id": artifact["artifact_id"],
                "revision_id": artifact["current_revision_id"],
                "revision_checksum": artifact["current_revision_checksum"],
                "media": "image",
            },
            "idempotency_key": "v45-creation-generate-01",
        },
    )
    assert queued.status_code == 202, queued.text
    run = queue._runs[queued.json()["run_id"]]
    assert run.input_asset_ids == (source_id,)
    assert run.request_json["_novelai_precise_reference_asset_ids"] == []


def test_novelai_v5_curated_profile_pins_internal_and_external_model(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", "nai-diffusion-5-curated")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
    assert capability["capability_id"] == "igcap_novelai_v5_curated_01"
    assert capability["label"] == "NovelAI V5 Curated"
    assert capability["free_tier_profile"] == "v5_curated"
    assert capability["default_steps"] == 23
    assert (capability["default_width"], capability["default_height"]) == (832, 1216)
    assert capability["max_reference_assets"] == 18
    assert capability["max_input_assets"] == 18
    assert capability["structured_capabilities"] == {
        "multi_character": True,
        "max_character_prompts": 22,
        "character_positioning": True,
        "character_action_tags": True,
        "per_character_negative_prompt": True,
        "image_to_image": True,
        "inpaint_mode": "fallback",
        "vibe_transfer": False,
        "max_vibes": 0,
        "precise_reference_version": "v5",
        "alpha_output": True,
    }

    queued = client.post(
        "/api/v1/image-generations",
        json={"prompt": "one comic page", "input_asset_ids": [], "idempotency_key": "novelai-v5-curated-01"},
    )

    assert queued.status_code == 202
    run = queue._runs[queued.json()["run_id"]]
    assert run.model_id == "novelai-diffusion-v5-curated"
    assert run.request_json["novelai_api_model_id"] == "nai-diffusion-5-curated"


def test_catalog_selection_ids_are_owned_by_formal_registry() -> None:
    registry = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
    snapshot = registry.snapshot()
    assert {item.label for item in snapshot.selections if item.provider_family == "novelai"} == {
        "NovelAI V4.5 Full",
        "NovelAI V5 Curated",
        "NovelAI V5 Full",
    }

    raw_checkpoint = "foo/bar.safetensors"
    comfy_capabilities = ComfyCapabilities(
        server_version="test",
        object_info_hash="a" * 64,
        node_classes=("CheckpointLoaderSimple", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"),
        available=True,
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": (raw_checkpoint,)}},
    )
    formal_comfy = next(
        item for item in ImageCatalogRegistry(capabilities=comfy_capabilities, novelai_credential_configured=False).snapshot().selections
        if item.executor_kind == "comfy" and item.model_id == comfy_checkpoint_model_id(raw_checkpoint)
    )
    assert formal_comfy.image_model_selection_id.startswith("ims_")
    assert formal_comfy.family_id.startswith("ifm_")
    assert formal_comfy.model_id == comfy_checkpoint_model_id(raw_checkpoint)
    assert formal_comfy.generic_reference_requires_metered_confirmation is False


def test_catalog_fails_closed_when_formal_registry_construction_fails(monkeypatch) -> None:
    import apps.api.main as api_main

    def broken_registry(**_kwargs):
        raise RuntimeError("formal image catalog registry is unavailable")

    monkeypatch.setattr(api_main, "ImageCatalogRegistry", broken_registry)
    scope = _scope()
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
    )

    with pytest.raises(RuntimeError, match="formal image catalog registry is unavailable"):
        asyncio.run(_build_image_catalog(app.state.studio))


def test_catalog_fails_closed_when_injected_registry_lacks_resolver() -> None:
    class SnapshotOnlyRegistry:
        def snapshot(self):
            return ImageCatalogRegistry(include_comfy=False).snapshot()

    scope = _scope()
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=SnapshotOnlyRegistry(),
    )

    with pytest.raises(RuntimeError, match="formal registry contract"):
        asyncio.run(_build_image_catalog(app.state.studio))


def test_novelai_catalog_exposes_only_builtin_models_for_an_unknown_env_value(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", "nai-diffusion-6-full")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    client = TestClient(create_app(queue=InMemoryRunQueue(), scope=scope, auth_resolver=FakeScopeResolver(scope)))

    catalog = client.get("/api/v1/image-generation/catalog")
    assert catalog.status_code == 200
    novelai_rows = [
        item
        for item in catalog.json()["selections"]
        if str(item.get("label", "")).startswith("NovelAI")
    ]
    assert {item["label"] for item in novelai_rows} == {
        "NovelAI V4.5 Full",
        "NovelAI V5 Curated",
        "NovelAI V5 Full",
    }
    assert len(novelai_rows) == 3


def test_novelai_unknown_or_malformed_model_fails_closed_without_v45_projection(monkeypatch) -> None:
    scope = _scope()
    verified_marker_env_name = "GENERATION_STUDIO_NOVELAI_API_MODEL_" + "VERIFIED"
    for external_model_id, key in (
        ("nai-diffusion-6-full", "novelai-unknown-model"),
        ("nai diffusion 5 full", "novelai-malformed-model"),
        (" nai-diffusion-5-full ", "novelai-padded-model"),
    ):
        monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
        monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", external_model_id)
        monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
        monkeypatch.setenv(verified_marker_env_name, external_model_id)
        client = TestClient(
            create_app(
                queue=InMemoryRunQueue(),
                scope=scope,
                auth_resolver=FakeScopeResolver(scope),
            )
        )

        capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
        assert capability["capability_id"] == "igcap_novelai_unsupported_01"
        assert capability["enabled"] is False
        assert capability["configured"] is False
        assert capability["verification"] == "unconfigured"
        assert capability["max_input_assets"] == 0

        rejected = client.post(
            "/api/v1/image-generations",
            json={"prompt": "unsupported model", "input_asset_ids": [], "idempotency_key": key},
        )
        assert rejected.status_code == 503


def test_novelai_v5_full_profile_is_the_manga_default_candidate(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", "nai-diffusion-5-full")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
    assert capability["capability_id"] == "igcap_novelai_v5_full_01"
    assert capability["label"] == "NovelAI V5 Full"
    assert capability["free_tier_profile"] == "v5_full"
    assert capability["max_reference_assets"] == 18
    assert capability["max_input_assets"] == 18
    assert capability["structured_capabilities"]["multi_character"] is True
    assert capability["structured_capabilities"]["max_character_prompts"] == 22
    assert capability["structured_capabilities"]["character_action_tags"] is True
    assert capability["structured_capabilities"]["image_to_image"] is True
    assert capability["structured_capabilities"]["inpaint_mode"] == "native"
    assert capability["structured_capabilities"]["vibe_transfer"] is False
    assert capability["structured_capabilities"]["alpha_output"] is True
    queued = client.post(
        "/api/v1/image-generations",
        json={"prompt": "one full manga panel", "input_asset_ids": [], "idempotency_key": "novelai-v5-full-01"},
    )
    assert queued.status_code == 202
    run = queue._runs[queued.json()["run_id"]]
    assert run.model_id == "novelai-diffusion-v5-full"
    assert run.request_json["novelai_api_model_id"] == "nai-diffusion-5-full"


def test_novelai_structured_character_caps_are_enforced_per_profile(monkeypatch) -> None:
    scope = _scope()
    for external_model_id, count, key in (
        ("nai-diffusion-5-full", 23, "novelai-v5-characters-23"),
        ("nai-diffusion-4-5-full", 7, "novelai-v45-characters-7"),
    ):
        _set_novelai_env(monkeypatch, external_model_id)
        client = TestClient(
            create_app(
                queue=InMemoryRunQueue(),
                scope=scope,
                auth_resolver=FakeScopeResolver(scope),
            )
        )
        response = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "too many characters",
                "input_asset_ids": [],
                "image_semantics": {
                    "characters": [{"prompt": f"character {index}"} for index in range(count)],
                },
                "idempotency_key": key,
            },
        )
        assert response.status_code == 422


def test_novelai_structured_semantics_reject_unsupported_or_ambiguous_edits(monkeypatch) -> None:
    scope = _scope()
    _set_novelai_env(monkeypatch, "nai-diffusion-5-full")
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
        )
    )

    vibe = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "vibe unsupported",
            "input_asset_ids": [],
            "image_semantics": {
                "vibes": [{"asset_id": "ast_abcdefgh"}],
            },
            "idempotency_key": "novelai-v5-vibe-rejected",
        },
    )
    assert vibe.status_code == 422

    duplicate_vibe = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "duplicate vibe",
            "input_asset_ids": [],
            "image_semantics": {
                "vibes": [
                    {"asset_id": "ast_abcdefgh"},
                    {"asset_id": "ast_abcdefgh"},
                ],
            },
            "idempotency_key": "novelai-duplicate-vibe",
        },
    )
    assert duplicate_vibe.status_code == 422

    both_edits = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "ambiguous edit",
            "input_asset_ids": [],
            "image_semantics": {
                "image_to_image": {"asset_id": "ast_abcdefgh"},
                "inpaint": {
                    "asset_id": "ast_ijklmnop",
                    "mask_asset_id": "ast_qrstuvwx",
                },
            },
            "idempotency_key": "novelai-both-edits",
        },
    )
    assert both_edits.status_code == 422

    same_inpaint_assets = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "ambiguous mask",
            "input_asset_ids": [],
            "image_semantics": {
                "inpaint": {
                    "asset_id": "ast_abcdefgh",
                    "mask_asset_id": "ast_abcdefgh",
                },
            },
            "idempotency_key": "novelai-same-inpaint-assets",
        },
    )
    assert same_inpaint_assets.status_code == 422


def test_novelai_v5_rejects_client_noise_schedule_override(monkeypatch) -> None:
    _set_novelai_env(monkeypatch, "nai-diffusion-5-full")
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
        )
    )
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "server owned v5 schedule",
            "input_asset_ids": [],
            "generation_settings": {"noise_schedule": "exponential"},
            "idempotency_key": "novelai-v5-noise-schedule",
        },
    )
    assert response.status_code == 422


def test_novelai_structured_assets_enforce_scope_state_and_image_mime(monkeypatch) -> None:
    scope = _scope()
    _set_novelai_env(monkeypatch, "nai-diffusion-5-full")
    queue = InMemoryRunQueue()
    client = TestClient(
        create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope))
    )

    for asset_id, state, mime_type, key in (
        ("ast_upload01", "uploading", "image/png", "novelai-uploading"),
        ("ast_trashed1", "trashed", "image/png", "novelai-trashed"),
        ("ast_nonimage", "ready", "text/plain", "novelai-non-image"),
    ):
        asyncio.run(
            queue.create_asset(
                scope,
                _asset_metadata(scope, asset_id, state=state, mime_type=mime_type),
            )
        )
        response = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "asset validation",
                "input_asset_ids": [],
                "image_semantics": {
                    "image_to_image": {"asset_id": asset_id},
                },
                "idempotency_key": key,
            },
        )
        assert response.status_code == 422

    other_scope = scope.model_copy(update={"project_id": opaque_id("prj")})
    cross_scope_asset = "ast_crossscope"
    asyncio.run(queue.create_asset(other_scope, _asset_metadata(other_scope, cross_scope_asset)))
    cross_scope = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "cross scope",
            "input_asset_ids": [],
            "image_semantics": {
                "image_to_image": {"asset_id": cross_scope_asset},
            },
            "idempotency_key": "novelai-cross-scope",
        },
    )
    # Cross-scope existence is intentionally hidden as a not-found response.
    assert cross_scope.status_code == 404


def test_novelai_run_snapshot_pins_structured_asset_union_and_semantics(monkeypatch) -> None:
    scope = _scope()
    _set_novelai_env(monkeypatch, "nai-diffusion-5-full")
    queue = InMemoryRunQueue()
    source_id = "ast_source01"
    mask_id = "ast_mask0001"
    for asset_id in (source_id, mask_id):
        asyncio.run(queue.create_asset(scope, _asset_metadata(scope, asset_id)))

    client = TestClient(
        create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope))
    )
    semantics = {
        "characters": [
            {
                "prompt": "hero",
                "negative_prompt": "helmet",
                "position": {"x": 0.2, "y": 0.5},
            }
        ],
        "preserve_character_order": True,
        "image_to_image": None,
        "inpaint": {
            "asset_id": source_id,
            "mask_asset_id": mask_id,
            "add_original_image": True,
        },
        "vibes": [],
    }
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "pinned panel",
            "input_asset_ids": [],
            "image_semantics": semantics,
            "idempotency_key": "novelai-semantic-snapshot",
        },
    )
    assert response.status_code == 202
    run = queue._runs[response.json()["run_id"]]
    assert run.input_asset_ids == (source_id, mask_id)
    assert run.request_json["input_asset_ids"] == [source_id, mask_id]
    # Defaults are normalized by the typed semantic envelope and persisted
    # exactly in the immutable Run snapshot.
    assert run.request_json["image_semantics"] == semantics


def test_novelai_size_catalog_resolves_presets_and_gates_custom_metered_dimensions(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", "nai-diffusion-4-5-full")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
    assert [(item["id"], item["width"], item["height"]) for item in capability["size_presets"]] == [
        ("normal_square", 1024, 1024),
        ("normal_landscape", 1216, 832),
        ("normal_portrait", 832, 1216),
    ]
    assert capability["custom_size"] is True
    assert capability["requires_metered_confirmation"] is True
    assert capability["size_alignment"] == 64

    preset = client.post(
        "/api/v1/image-generations",
        json={"prompt": "landscape", "input_asset_ids": [], "size_preset_id": "normal_landscape", "idempotency_key": "novelai-size-01"},
    )
    assert preset.status_code == 202
    preset_run = queue._runs[preset.json()["run_id"]]
    assert preset_run.request_json["size_preset_id"] == "normal_landscape"
    assert preset_run.request_json["width"] == 1216
    assert preset_run.request_json["height"] == 832
    assert preset_run.request_json["accept_metered_generation"] is False

    nested_override = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "normal preset ignores nested paid controls",
            "input_asset_ids": [],
            "size_preset_id": "normal_square",
            "generation_settings": {
                "width": 64,
                "height": 64,
                "size_preset_id": "custom",
                "accept_metered_generation": True,
            },
            "idempotency_key": "novelai-size-nested-override",
        },
    )
    assert nested_override.status_code == 202
    nested_override_run = queue._runs[nested_override.json()["run_id"]]
    assert nested_override_run.request_json["size_preset_id"] == "normal_square"
    assert nested_override_run.request_json["width"] == 1024
    assert nested_override_run.request_json["height"] == 1024
    assert nested_override_run.request_json["accept_metered_generation"] is False
    nested_settings = nested_override_run.request_json["image_selection"]["settings"]
    assert nested_settings["size_preset_id"] == "normal_square"
    assert nested_settings["width"] == 1024
    assert nested_settings["height"] == 1024
    assert nested_settings["accept_metered_generation"] is False

    missing_confirmation = client.post(
        "/api/v1/image-generations",
        json={"prompt": "custom", "input_asset_ids": [], "size_preset_id": "custom", "width": 1216, "height": 832, "idempotency_key": "novelai-size-02"},
    )
    assert missing_confirmation.status_code == 422

    invalid_alignment = client.post(
        "/api/v1/image-generations",
        json={"prompt": "custom", "input_asset_ids": [], "size_preset_id": "custom", "width": 1217, "height": 832, "accept_metered_generation": True, "idempotency_key": "novelai-size-03"},
    )
    assert invalid_alignment.status_code == 422

    custom = client.post(
        "/api/v1/image-generations",
        json={"prompt": "custom", "input_asset_ids": [], "size_preset_id": "custom", "width": 1216, "height": 832, "accept_metered_generation": True, "idempotency_key": "novelai-size-04"},
    )
    assert custom.status_code == 202
    custom_run = queue._runs[custom.json()["run_id"]]
    assert custom_run.request_json["size_preset_id"] == "custom"
    assert custom_run.request_json["width"] == 1216
    assert custom_run.request_json["height"] == 832
    assert custom_run.request_json["accept_metered_generation"] is True


def test_novelai_request_rejects_dimensions_for_non_custom_preset(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", "nai-diffusion-4-5-full")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    client = TestClient(create_app(queue=InMemoryRunQueue(), scope=scope, auth_resolver=FakeScopeResolver(scope)))
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": "invalid", "input_asset_ids": [], "size_preset_id": "normal_square", "width": 1024, "height": 1024, "idempotency_key": "novelai-size-05"},
    )
    assert response.status_code == 422


def test_novelai_builtin_is_selectable_with_token_configuration(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", "nai-diffusion-4-5-full")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-unit-environment-token")
    scope = _scope()
    client = TestClient(create_app(queue=InMemoryRunQueue(), scope=scope, auth_resolver=FakeScopeResolver(scope)))

    capability = client.get("/api/v1/image-generation/capabilities").json()["capabilities"][0]
    assert capability["enabled"] is True
    assert capability["verification"] == "configured"
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": "not enabled", "input_asset_ids": [], "idempotency_key": "novelai-unverified-01"},
    )
    assert response.status_code == 202


def test_novelai_typed_precise_reference_pins_paid_semantics(monkeypatch) -> None:
    _set_novelai_env(monkeypatch, NOVELAI_DEFAULT_API_MODEL_ID)
    scope = _scope()
    queue = InMemoryRunQueue()
    asset_id = "ast_typedref01"
    asyncio.run(queue.create_asset(scope, _asset_metadata(scope, asset_id)))
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))
    reference = {"asset_id": asset_id, "mode": "character", "strength": 0.4, "fidelity": 0.7}
    payload = {"prompt": "typed reference", "input_asset_ids": [asset_id], "image_semantics": {"precise_references": [reference]}, "idempotency_key": "typed-ref"}
    assert client.post("/api/v1/image-generations", json=payload).status_code == 422
    payload["accept_metered_generation"] = True
    response = client.post("/api/v1/image-generations", json=payload)
    assert response.status_code == 202, response.text
    run = queue._runs[response.json()["run_id"]]
    assert run.request_json["image_semantics"]["precise_references"] == [reference]
    assert run.request_json["accept_metered_generation"] is True
    assert run.request_json["_novelai_precise_reference_asset_ids"] == []
    from apps.worker.runner import StudioWorker
    worker = object.__new__(StudioWorker)
    worker.scope = ScopeContext(session_id=opaque_id("ses"), principal_id=run.principal_id, workspace_id=run.workspace_id, project_id=run.project_id, role=MembershipRole.WORKER)
    assert worker._manifest(run).image_semantics.precise_references[0].model_dump() == reference


def test_novelai_typed_precise_reference_accepts_v5(monkeypatch) -> None:
    _set_novelai_env(monkeypatch, NOVELAI_V5_FULL_API_MODEL_ID)
    scope = _scope()
    queue = InMemoryRunQueue()
    asset_id = "ast_typedref02"
    asyncio.run(queue.create_asset(scope, _asset_metadata(scope, asset_id)))
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))
    reference = {"asset_id": asset_id, "mode": "character", "strength": 3.2, "fidelity": 1.0, "prefer_same_outfit": True}
    payload = {"prompt": "typed", "input_asset_ids": [asset_id], "image_semantics": {"precise_references": [reference]}, "idempotency_key": "typed-ref-v5"}
    assert client.post("/api/v1/image-generations", json=payload).status_code == 422
    response = client.post("/api/v1/image-generations", json={**payload, "accept_metered_generation": True})
    assert response.status_code == 202, response.text
    run = queue._runs[response.json()["run_id"]]
    assert run.request_json["image_semantics"]["precise_references"] == [reference]
    assert run.request_json["accept_metered_generation"] is True
    assert run.request_json["image_selection"]["max_reference_assets"] == 18
