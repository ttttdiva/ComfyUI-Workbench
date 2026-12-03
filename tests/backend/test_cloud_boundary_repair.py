from __future__ import annotations

import asyncio
import hashlib

import pytest
from fastapi.testclient import TestClient

from apps.api.main import (
    _validate_canonical_image_run_semantics,
    create_app,
    prepare_canonical_image_run,
)
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.scenario import InMemoryScenarioStore, ScenarioService
from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceConflict,
    SequenceService,
    merge_inherited_settings,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _native_selection() -> dict[str, object]:
    return {
        "image_model_selection_id": "ims_native_repair",
        "engine_id": "ien_openai_repair",
        "family_id": "ifm_openai_repair",
        "model_id": "imd_openai_repair",
        "executor_kind": "remote_image",
        "provider_id": "openai",
        "provider_model_id": "gpt-image-2",
        "max_input_assets": 4,
        "max_reference_assets": 3,
        "settings": {
            # This simulates a stale persisted catalog/default snapshot.  It
            # must not authorize a fresh request.
            "accept_metered_generation": True,
        },
    }


def _native_payload(*, input_asset_ids: list[str], semantics: dict[str, object] | None = None) -> dict[str, object]:
    payload: dict[str, object] = {
        "executor_kind": "remote_image",
        "provider_id": "openai",
        "model_id": "gpt-image-2",
        "prompt": "native cloud request",
        "negative_prompt": "",
        "seed": None,
        "input_asset_ids": input_asset_ids,
        "generation_settings": {"accept_metered_generation": True},
        "image_selection": _native_selection(),
    }
    if semantics is not None:
        payload["image_semantics"] = semantics
    return payload


def test_sequence_inherited_consent_is_dropped_but_current_request_consent_is_kept() -> None:
    settings = merge_inherited_settings(
        {"accept_metered_generation": True, "quality": "high"},
        {"settings": {"accept_metered_generation": True}},
        {"accept_metered_generation": True},
        {"nested": {"accept_metered_generation": True}},
        {"accept_metered_generation": True},
        {"accept_metered_generation": True},
    )

    assert settings == {
        "quality": "high",
        "settings": {},
        "nested": {},
        "accept_metered_generation": True,
    }


def test_sequence_rejects_a_pre_c049_legacy_digest() -> None:
    class Resolver:
        def resolve(self, selection_id: str) -> dict[str, object]:
            return {
                "image_model_selection_id": selection_id,
                "executor_kind": "fake",
                "provider_id": "fake",
                "provider_model_id": "fake-model",
                "max_input_assets": 4,
                "max_reference_assets": 3,
                "requires_metered_confirmation": True,
                "settings": {"steps": 8},
            }

    store = InMemorySequenceStore()
    service = SequenceService(store=store, selection_resolver=Resolver())
    sequence = service.create(
        {
            "id": "seq_legacy_digest_replay",
            "title": "Legacy replay",
            "image_model_selection_id": "ims_legacy_digest",
            "items": [
                {
                    "item_id": "sqi_legacy_digest",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        }
    )
    operation_key = "legacy-digest-replay-01"
    generated = service.generate_item(
        sequence.id,
        sequence.items[0].item_id,
        generation_settings={"accept_metered_generation": True},
        operation_idempotency_key=operation_key,
    )
    run = generated.items[0].latest_run
    assert run is not None
    legacy_digest = "f" * 64
    legacy_run = run.model_copy(update={"request_digest": legacy_digest}, deep=True)
    legacy_item = generated.items[0].model_copy(update={"runs": (legacy_run,)}, deep=True)
    store.save_sequence(
        generated.model_copy(update={"items": (legacy_item,)}, deep=True)
    )

    with pytest.raises(SequenceConflict, match="different content"):
        service.generate_item(
            sequence.id,
            sequence.items[0].item_id,
            generation_settings={"accept_metered_generation": True},
            operation_idempotency_key=operation_key,
        )


@pytest.mark.asyncio
async def test_shared_prepare_excludes_semantic_assets_from_generic_ceiling() -> None:
    source = "ast_source01"
    mask = "ast_mask0001"
    references = ["ast_ref00001", "ast_ref00002"]

    prepared = await prepare_canonical_image_run(
        object(),
        _scope(),
        _native_payload(
            input_asset_ids=[source, mask, *references],
            semantics={"inpaint": {"asset_id": source, "mask_asset_id": mask}},
        ),
    )

    assert prepared["accept_metered_generation"] is True
    assert "metered" not in prepared


def test_shared_prepare_rejects_four_generic_openai_assets() -> None:
    with pytest.raises(ValueError, match="up to 3 generic reference images"):
        _validate_canonical_image_run_semantics(
            _native_payload(
                input_asset_ids=[
                    "ast_ref00001",
                    "ast_ref00002",
                    "ast_ref00003",
                    "ast_ref00004",
                ]
            ),
            _native_selection(),
        )


def test_http_dto_accepts_semantic_source_mask_plus_two_refs_but_rejects_generic_four() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = ImageCatalogRegistry(
        include_comfy=False,
        novelai_credential_configured=False,
        openai_credential_configured=True,
        gemini_credential_configured=False,
    )
    selection_id = next(
        item.image_model_selection_id
        for item in registry.snapshot().selections
        if item.provider_family == "chatgpt" and item.transport == "api"
    )
    source = "ast_source01"
    mask = "ast_mask0001"
    references = ["ast_ref00001", "ast_ref00002"]
    for asset_id in [source, mask, *references]:
        asyncio.run(
            queue.create_asset(
                scope,
                {
                    "asset_id": asset_id,
                    "workspace_id": scope.workspace_id,
                    "project_id": scope.project_id,
                    "checksum": hashlib.sha256(asset_id.encode()).hexdigest(),
                    "mime_type": "image/png",
                    "byte_size": 1,
                    "storage_key": f"sha256/{asset_id}",
                    "state": "ready",
                },
            )
        )

    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            image_catalog=registry,
        )
    )
    accepted = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "edit the source",
            "image_model_selection_id": selection_id,
            "input_asset_ids": [source, mask, *references],
            "attachment_roles": {reference: "reference" for reference in references},
            "image_semantics": {
                "inpaint": {
                    "asset_id": source,
                    "mask_asset_id": mask,
                }
            },
            "accept_metered_generation": True,
            "idempotency_key": "dto-source-mask-refs-01",
        },
    )
    assert accepted.status_code == 202
    assert queue._runs[accepted.json()["run_id"]].request_json["input_asset_ids"] == [
        source,
        mask,
        *references,
    ]

    rejected = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "generic references",
            "image_model_selection_id": selection_id,
            "input_asset_ids": [source, mask, *references],
            "attachment_roles": {
                asset_id: "reference"
                for asset_id in [source, mask, *references]
            },
            "accept_metered_generation": True,
            "idempotency_key": "dto-generic-four-01",
        },
    )
    assert rejected.status_code == 422
    assert len(queue._runs) == 1


class _NativeSelectionResolver:
    def resolve(self, selection_id: str) -> dict[str, object]:
        return _native_selection() | {"image_model_selection_id": selection_id}


def _preflight(request: object) -> None:
    body = request.to_request_dict()  # type: ignore[attr-defined]
    selection = body["image_selection"]
    _validate_canonical_image_run_semantics(body, selection)


def test_scenario_preflight_rejection_is_atomic_and_regenerate_does_not_reuse_ack() -> None:
    store = InMemoryScenarioStore()
    service = ScenarioService(
        store=store,
        selection_resolver=_NativeSelectionResolver(),
        preflight_hook=_preflight,
        run_queue_hook=lambda request: None,
    )
    draft = service.create_draft(
        character={"name": "Aoi", "positive_prompt": "portrait"},
        situation_id="quiet-cafe",
        scene_count=1,
        image_model_selection_id="ims_native_repair",
    )

    with pytest.raises(ValueError, match="metered generation confirmation"):
        service.generate(draft.id)
    rejected = service.get(draft.id)
    assert rejected is not None
    assert rejected.status == "draft"
    assert rejected.scenes[0].runs == ()

    generated = service.generate(
        draft.id,
        generation_settings={"accept_metered_generation": True},
    )
    assert len(generated.scenes[0].runs) == 1

    with pytest.raises(ValueError, match="metered generation confirmation"):
        service.regenerate_scene(draft.id, 1)
    after_rejected_regenerate = service.get(draft.id)
    assert after_rejected_regenerate is not None
    assert after_rejected_regenerate.status == "queued"
    assert len(after_rejected_regenerate.scenes[0].runs) == 1
