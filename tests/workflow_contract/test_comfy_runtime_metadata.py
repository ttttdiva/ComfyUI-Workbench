from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from generation_studio.comfy import (
    HttpComfyAdapter,
    _runtime_metadata_from_system_stats,
)
from generation_studio.flux3_klein_readiness import runtime_dependency_readiness


@pytest.mark.asyncio
async def test_capabilities_attest_versions_from_read_only_system_stats() -> None:
    object_info = {
        "TextGenerate": {"input": {"required": {"prompt": ["STRING", {}]}}},
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [[
                        "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors"
                    ], {}]
                }
            }
        },
    }
    stats = {
        "system": {
            "comfyui_version": "0.41.3",
            "required_frontend_version": "1.55.17",
            "installed_templates_version": "0.11.87",
            "required_templates_version": "0.11.87",
            "comfy_package_versions": [
                {
                    "name": "comfyui-frontend-package",
                    "installed": "1.55.17",
                    "required": "1.55.17",
                },
                {"name": "comfyui-workflow-templates", "installed": "0.11.87"},
            ],
            # These fields must not cross the capability projection.
            "argv": ["--listen", "127.0.0.1"],
            "devices": [{"name": "GPU", "vram_total": 123}],
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/object_info":
            return httpx.Response(200, json=object_info)
        if request.url.path == "/system_stats":
            return httpx.Response(200, json=stats)
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        capabilities = await HttpComfyAdapter(
            "http://127.0.0.1:8188", client=client
        ).capabilities()

    assert capabilities.server_version == "0.41.3"
    assert capabilities.frontend_version == "1.55.17"
    assert capabilities.frontend_required_version == "1.55.17"
    assert capabilities.workflow_templates_version == "0.11.87"
    assert capabilities.workflow_templates_required_version == "0.11.87"
    assert capabilities.runtime_metadata_source == "system_stats"
    assert runtime_dependency_readiness(capabilities)["ready"] is True
    assert capabilities.runtime_metadata_hash == hashlib.sha256(
        json.dumps(
            {
                "server_version": "0.41.3",
                "frontend_version": "1.55.17",
                "frontend_required_version": "1.55.17",
                "workflow_templates_version": "0.11.87",
                "workflow_templates_required_version": "0.11.87",
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def test_system_stats_projection_discards_non_version_runtime_facts() -> None:
    assert _runtime_metadata_from_system_stats(
        {"system": {"argv": ["--listen"], "devices": [{"vram_total": 1}]}}
    ) == {}


@pytest.mark.asyncio
async def test_missing_system_stats_keeps_version_facts_unknown() -> None:
    object_info = {"TextGenerate": {"input": {"required": {}}}}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/object_info":
            return httpx.Response(200, json=object_info)
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        capabilities = await HttpComfyAdapter(
            "http://127.0.0.1:8188", client=client
        ).capabilities()

    assert capabilities.server_version == "unknown"
    assert capabilities.frontend_version is None
    assert capabilities.workflow_templates_version is None
    assert capabilities.runtime_metadata_source is None
