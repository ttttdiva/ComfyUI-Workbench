from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app, prepare_canonical_image_run
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.scenario import (
    build_scene_run_request,
    resolve_image_selection,
)
from generation_studio.security import FakeScopeResolver


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _cloud_registry() -> ImageCatalogRegistry:
    return ImageCatalogRegistry(
        include_comfy=False,
        novelai_credential_configured=False,
        openai_credential_configured=True,
        gemini_credential_configured=True,
    )


def _cloud_selection(provider_id: str) -> tuple[str, dict[str, object]]:
    registry = _cloud_registry()
    provider_family = "chatgpt" if provider_id == "openai" else "gemini"
    selection_id = next(
        item.image_model_selection_id
        for item in registry.snapshot().selections
        if item.provider_family == provider_family and item.transport == "api"
    )
    resolved = registry.resolve(selection_id)
    return selection_id, resolved.model_dump(mode="python")


def test_scenario_can_capture_openai_four_asset_capacity_for_source_and_mask() -> None:
    """A native OpenAI selection with source+mask must survive Scenario capture."""

    selection_id, resolved = _cloud_selection("openai")
    snapshot = resolve_image_selection(selection_id, resolved_selection=resolved)

    request = build_scene_run_request(
        scenario_id="scn_native_cloud_boundary",
        scene_id="scene_native_cloud_boundary",
        scene={
            "ordinal": 1,
            "title": "Source and mask",
            "description": "Edit the source image with the mask.",
            "visual_prompt": "a carefully edited portrait",
            "negative_prompt": "",
            "speaker": "",
            "dialogue": "Ready.",
            "placement": "bottom",
        },
        image_model_selection_id=selection_id,
        resolved_selection=resolved,
        input_asset_ids=("ast_source01", "ast_mask0001"),
    )

    assert snapshot.max_input_assets == 4
    assert request.max_input_assets == 4
    assert request.input_asset_ids == ("ast_source01", "ast_mask0001")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        (
            {},
            "native cloud image generation requires metered generation confirmation",
        ),
        (
            {"accept_metered_generation": True, "seed": 7},
            "the selected native image model does not support seed",
        ),
        (
            {"accept_metered_generation": True, "negative_prompt": "avoid blur"},
            "the selected native image model does not support negative_prompt",
        ),
    ),
)
async def test_prepare_native_cloud_run_rejects_invalid_controls_before_enqueue(
    overrides: dict[str, object],
    message: str,
) -> None:
    """Scenario/Sequence enrichment must share the native cloud preflight."""

    _selection_id, selection = _cloud_selection("openai")
    payload: dict[str, object] = {
        "executor_kind": "remote_image",
        "provider_id": "openai",
        "model_id": "gpt-image-2",
        "prompt": "native cloud request",
        "negative_prompt": "",
        "seed": None,
        "input_asset_ids": [],
        "image_selection": selection,
    }
    payload.update(overrides)

    with pytest.raises(ValueError, match=message):
        await prepare_canonical_image_run(SimpleNamespace(), _scope(), payload)


@pytest.mark.parametrize(
    ("provider_id", "model_id"),
    (
        ("openai", "gpt-image-2"),
        ("google", "gemini-3.1-flash-image"),
    ),
)
def test_generic_retry_rejects_failed_native_metered_runs(
    provider_id: str,
    model_id: str,
) -> None:
    """A failed native metered call needs a fresh explicit submit."""

    scope = _scope()
    queue = InMemoryRunQueue()
    created = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "remote_image",
                "provider_id": provider_id,
                "model_id": model_id,
                "prompt": "native cloud retry",
                "negative_prompt": "",
                "seed": None,
                "input_asset_ids": [],
                "accept_metered_generation": True,
                "metered": True,
                "image_selection": {
                    "image_model_selection_id": "ims_native_retry",
                    "engine_id": "ien_native_retry",
                    "family_id": "ifm_native_retry",
                    "model_id": "imd_native_retry",
                    "max_input_assets": 4 if provider_id == "openai" else 3,
                    "max_reference_assets": 3,
                    "settings": {},
                },
            },
            idempotency_key=f"native-retry-{provider_id}",
        )
    )
    lease = asyncio.run(queue.claim_next(scope, f"worker-{provider_id}-retry"))
    assert lease is not None
    failed = asyncio.run(queue.fail(scope, lease, "native provider failed"))
    assert failed.status.value == "failed"

    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
        )
    )
    with client:
        response = client.post(f"/api/v1/jobs/{created.run.run_id}/retry")

    assert response.status_code == 422
    current = asyncio.run(queue.get_run(scope, created.run.run_id))
    assert current.status.value == "failed"


def test_settings_list_includes_native_cloud_public_aliases(monkeypatch) -> None:
    from apps.api.main import create_app
    monkeypatch.setenv("OPENAI_API_KEY", "native-openai-regression-key")
    monkeypatch.setenv("GEMINI_API_KEY", "native-gemini-regression-key")
    scope = _scope().model_copy(update={"role": MembershipRole.OWNER})
    with TestClient(create_app(scope=scope)) as client:
        response = client.get("/api/v1/settings/llm/providers")
    assert response.status_code == 200
    rows = {item["provider_id"]: item for item in response.json()["providers"]}
    assert rows["openai"]["configured"] is True
    assert rows["google"]["configured"] is True
    assert "native-openai-regression-key" not in response.text
    assert "native-gemini-regression-key" not in response.text
