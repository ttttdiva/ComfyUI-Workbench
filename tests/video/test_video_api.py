from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import (
    InMemoryPromptStore,
    OllamaProvider,
    PromptOutput,
    PromptAssetBundle,
    ProviderRegistry,
)
from generation_studio.video import VideoPromptGenerator


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _selection() -> dict[str, Any]:
    return {
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "generation_model_id": "gmd_aaaaaaaaaaaa",
        "adapter_id": "wad_aaaaaaaaaaaa",
        "pipeline_preset_id": None,
        "stage_settings": [],
        "named_parameters": [],
    }


def _version_refs() -> dict[str, Any]:
    store = InMemoryPromptStore()
    return VideoPromptGenerator._version_refs(store.assets.load("video", purpose="video_prompt"))


def _natural_body(scope: ScopeContext, *, key: str = "video-api-natural-01") -> dict[str, Any]:
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "purpose": "video_prompt",
        "mode": "natural",
        "natural_request": "a slow dolly through a sunlit cedar forest",
        "provider_id": "llp_fake_local",
        "model_id": "lmd_fake_local",
        "version_refs": _version_refs(),
        "workflow_selection": _selection(),
        "asset_bindings": [],
        "media_settings": {
            "duration_ms": 1500,
            "fps": 24,
            "width": 640,
            "height": 360,
            "codec": "h264",
            "audio": {"enabled": False, "codec": "none"},
            "poster": {"enabled": True, "mode": "first_frame"},
        },
        "idempotency_key": key,
    }


def test_natural_video_plan_is_idempotent_and_returns_stable_plan_job() -> None:
    scope = _scope()
    app = create_app(scope=scope)
    with TestClient(app) as client:
        first = client.post("/api/v1/video/plans/natural", json=_natural_body(scope))
        second = client.post("/api/v1/video/plans/natural", json=_natural_body(scope))
    assert first.status_code == 202, first.text
    assert second.status_code == 202, second.text
    assert first.json()["video_plan_id"] == second.json()["video_plan_id"]
    assert first.json()["video_job_id"] == second.json()["video_job_id"]
    assert first.json()["status"] == "queued"


class _RecordingOllama(OllamaProvider):
    """Provider seam used to assert the shared PromptStore asset boundary."""

    def __init__(self) -> None:
        # No network call is made by the overridden generate method.
        super().__init__(base_url="http://127.0.0.1:11434")
        self.calls: list[dict[str, Any]] = []

    async def generate(self, request: Any, assets: PromptAssetBundle, cancel: Any = None) -> PromptOutput:
        self.calls.append(
            {
                "provider": request.provider_id,
                "model": request.model_id,
                "system": assets.system_instruction,
                "few_shot": assets.few_shot_examples,
                "output_format": assets.output_format,
                "checksums": assets.checksums,
            }
        )
        return PromptOutput(
            positive="typed camera motion with stable temporal composition",
            negative="flicker, watermark",
            notes=["mock provider"],
            suggestions=[],
        )


@pytest.mark.asyncio
async def test_video_prompt_generator_pins_assets_swaps_model_and_replays_idempotently() -> None:
    scope = _scope()
    provider = _RecordingOllama()
    store = InMemoryPromptStore(providers=ProviderRegistry(ollama=provider))
    generator = VideoPromptGenerator(store, default_provider_id="llp_ollama_local", default_model_id="lmd_qwen25_32b")
    body = _natural_body(scope, key="video-prompt-adapter-01")
    body["provider_id"] = "llp_ollama_local"
    body["model_id"] = "lmd_qwen25_32b"
    first = await generator.generate_video_prompt(scope, body)
    assert first["version_refs"]["system_instruction"]["checksum"] == provider.calls[0]["checksums"]["system"]
    assert provider.calls[0]["few_shot"] and provider.calls[0]["output_format"]["type"] == "object"
    replay = await generator.generate_video_prompt(scope, body)
    assert replay["prompt_provenance"]["prompt_revision_id"] == first["prompt_provenance"]["prompt_revision_id"]
    assert len(provider.calls) == 1

    swapped = dict(body)
    swapped["idempotency_key"] = "video-prompt-adapter-02"
    swapped["model_id"] = "lmd_gemma4_e4b"
    second = await generator.generate_video_prompt(scope, swapped)
    assert second["model_id"] == "lmd_gemma4_e4b"
    assert provider.calls[-1]["model"] == "gemma4:e4b"


@pytest.mark.asyncio
async def test_video_prompt_generator_fails_closed_without_configured_provider() -> None:
    scope = _scope()
    generator = VideoPromptGenerator(InMemoryPromptStore(), default_provider_id="llp_ollama_local", default_model_id="lmd_qwen25_32b")
    with pytest.raises(Exception) as exc_info:
        await generator.generate_video_prompt(scope, _natural_body(scope, key="video-provider-missing-01"))
    assert exc_info.value.__class__.__name__ == "VideoWorkflowUnavailable"
