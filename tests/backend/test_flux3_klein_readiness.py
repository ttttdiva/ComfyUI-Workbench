from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_FILENAME,
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_CLIP_TYPE,
    FLUX3_KLEIN_ENCODER_FILENAME,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
    FLUX3_KLEIN_REQUIRED_NODES,
    FLUX3_KLEIN_SD_FILENAME,
    FLUX3_KLEIN_SD_MODEL_ID,
    FLUX3_KLEIN_SD_SELECTION_ID,
    FLUX3_KLEIN_VAE_FILENAME,
)
from generation_studio.flux3_klein_readiness import (
    FLUX3_KLEIN_MIN_COMFY_VERSION,
    FLUX3_KLEIN_PINNED_FRONTEND_VERSION,
    FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION,
    FLUX3_KLEIN_TEXT_GENERATE_NODE,
    FLUX3_KLEIN_UPSAMPLER_FILENAME,
    FLUX3_KLEIN_UPSAMPLER_SIZE_BYTES,
    KLEIN_WORKFLOW_MODES,
    expectation_for_selection,
    missing_prompt_upsampler_components,
    project_catalog_readiness,
    runtime_dependency_readiness,
)
from generation_studio.image_catalog import ImageCatalogRegistry

from apps.api.main import _ensure_image_workflow_refs


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _selection() -> dict[str, object]:
    return {
        "image_model_selection_id": FLUX3_KLEIN_BASE_SELECTION_ID,
        "engine_id": FLUX3_KLEIN_ENGINE_ID,
        "family_id": FLUX3_KLEIN_FAMILY_ID,
        "model_id": FLUX3_KLEIN_BASE_MODEL_ID,
        "provider_model_id": FLUX3_KLEIN_BASE_FILENAME,
        "workflow_binding": {"workflow": "builtin_flux3_klein"},
    }


class _Registry:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = {str(row["workflow_version_id"]): row for row in records}
        self.is_fake = False

    async def list_definitions(self, _scope: ScopeContext) -> list[dict[str, object]]:
        return [{
            "versions": [
                {
                    "workflow_version_id": row["workflow_version_id"],
                    "definition_hash": row["definition_hash"],
                }
                for row in self.records.values()
            ]
        }]

    async def get_version(self, _scope: ScopeContext, version_id: str) -> dict[str, object]:
        return dict(self.records[version_id])


def _record(operation: str, *, ready: bool = True, variant: str = "base") -> dict[str, object]:
    selected = _selection()
    if variant == "distilled":
        selected.update({
            "model_id": FLUX3_KLEIN_SD_MODEL_ID,
            "image_model_selection_id": FLUX3_KLEIN_SD_SELECTION_ID,
            "provider_model_id": FLUX3_KLEIN_SD_FILENAME,
        })
    expectation = expectation_for_selection(selected, operation)
    assert expectation is not None
    return {
        "workflow_definition_id": f"wfd_{variant}_{operation}",
        "workflow_version_id": f"wfv_{variant}_{operation}",
        "definition_hash": expectation.definition_hash,
        "compiled_graph_hash": expectation.compiled_graph_hash,
        "compiler_version": "studio-compiler/1",
        "immutable": True,
        "active": ready,
        "verification": "verified" if ready else "unverified",
    }


@pytest.mark.asyncio
async def test_unverified_klein_refs_are_rejected_before_enqueue() -> None:
    selection = _selection()
    expectation = expectation_for_selection(selection, "t2i")
    assert expectation is not None
    record = _record("t2i", ready=False)
    selection.update({
        "workflow_version_id": record["workflow_version_id"],
        "workflow_definition_id": record["workflow_definition_id"],
        "workflow_definition_hash": record["definition_hash"],
        "compiled_graph_hash": record["compiled_graph_hash"],
    })
    with pytest.raises(HTTPException) as caught:
        await _ensure_image_workflow_refs(
            SimpleNamespace(workflow_registry=_Registry([record])),
            selection,
            scope=_scope(),
            operation="t2i",
        )
    assert caught.value.status_code == 503
    assert caught.value.detail["code"] == "workflow_unavailable"


@pytest.mark.asyncio
async def test_wrong_variant_or_mode_reference_fails_closed() -> None:
    selection = _selection()
    selection["workflow_binding"] = {
        "workflow": "builtin_flux3_klein",
        "variant": "distilled",
    }
    wrong = _record("t2i", variant="distilled")
    selection.update({
        "workflow_version_id": wrong["workflow_version_id"],
        "workflow_definition_id": wrong["workflow_definition_id"],
        "workflow_definition_hash": wrong["definition_hash"],
        "compiled_graph_hash": wrong["compiled_graph_hash"],
    })
    with pytest.raises(HTTPException) as caught:
        await _ensure_image_workflow_refs(
            SimpleNamespace(workflow_registry=_Registry([wrong])),
            selection,
            scope=_scope(),
            operation="image_edit",
        )
    assert caught.value.detail["code"] == "workflow_unavailable"
    selection["workflow_binding"] = {"workflow": "builtin_flux3_klein"}
    with pytest.raises(HTTPException) as caught:
        await _ensure_image_workflow_refs(
            SimpleNamespace(workflow_registry=_Registry([wrong])),
            selection,
            scope=_scope(),
            operation="image_edit",
        )
    assert caught.value.detail["code"] == "workflow_unavailable"


@pytest.mark.asyncio
async def test_verified_klein_t2i_and_edit_versions_resolve() -> None:
    records = [_record(mode, ready=True) for mode in KLEIN_WORKFLOW_MODES]
    registry = _Registry(records)
    app_state = SimpleNamespace(workflow_registry=registry)
    scope = _scope()
    for mode in KLEIN_WORKFLOW_MODES:
        refs = await _ensure_image_workflow_refs(
            app_state,
            _selection(),
            scope=scope,
            operation=mode,
        )
        assert refs["workflow_version_id"] == f"wfv_base_{mode}"
        assert refs["workflow_key"] == "builtin_flux3_klein"


def test_catalog_projects_klein_registry_readiness_without_fabricating_verification() -> None:
    capabilities = ComfyCapabilities(
        server_version="0.41.3",
        object_info_hash="k" * 64,
        node_classes=(
            "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode",
            "KSampler", "VAEDecode", "SaveImage", "LoadImage",
            "ConditioningZeroOut", "ReferenceMultiLatent", "CreateBoundingBoxes",
            *FLUX3_KLEIN_REQUIRED_NODES,
        ),
        available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": (FLUX3_KLEIN_SD_FILENAME, FLUX3_KLEIN_BASE_FILENAME)},
            "CLIPLoader": {
                    "clip_name": (FLUX3_KLEIN_ENCODER_FILENAME, FLUX3_KLEIN_UPSAMPLER_FILENAME),
                "type": (FLUX3_KLEIN_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (FLUX3_KLEIN_VAE_FILENAME,)},
        },
    )
    catalog = ImageCatalogRegistry(capabilities=capabilities).snapshot().model_dump(mode="json")
    projected = project_catalog_readiness(catalog, {})
    klein = [row for row in projected["selections"] if row["family_id"] == FLUX3_KLEIN_FAMILY_ID]
    assert klein and all(not row["available"] for row in klein)
    assert all(row["issues"][0]["code"] == "workflow_unavailable" for row in klein)


def test_prompt_upsampler_dependency_contract_is_explicit_and_read_only() -> None:
    capabilities = {
        "server_version": "0.41.3",
        "node_classes": (FLUX3_KLEIN_TEXT_GENERATE_NODE, "CLIPLoader"),
        "node_input_enums": {"CLIPLoader": {"clip_name": (FLUX3_KLEIN_UPSAMPLER_FILENAME,)}},
    }
    report = runtime_dependency_readiness(
        capabilities,
        frontend_version=FLUX3_KLEIN_PINNED_FRONTEND_VERSION,
        workflow_templates_version=FLUX3_KLEIN_PINNED_WORKFLOW_TEMPLATES_VERSION,
    )
    assert report["ready"] is True
    assert report["required"]["comfyui_minimum"] == FLUX3_KLEIN_MIN_COMFY_VERSION
    assert report["required"]["upsampler_size_bytes"] == FLUX3_KLEIN_UPSAMPLER_SIZE_BYTES
    assert report["resolved_upsampler"] == FLUX3_KLEIN_UPSAMPLER_FILENAME
    assert missing_prompt_upsampler_components(capabilities) == (
        "comfyui-frontend-package==1.55.17",
        "comfyui-workflow-templates==0.11.87",
    )


def test_newer_comfy_does_not_require_downgrade_or_pinned_dependency_versions() -> None:
    capabilities = {
        "server_version": "0.41.4",
        "node_classes": (FLUX3_KLEIN_TEXT_GENERATE_NODE,),
        "node_input_enums": {
            "CLIPLoader": {"clip_name": (f"text_encoders/{FLUX3_KLEIN_UPSAMPLER_FILENAME}",)}
        },
    }
    report = runtime_dependency_readiness(capabilities)
    assert report["ready"] is True
    assert report["missing"] == []


def test_old_comfy_and_missing_upsampler_fail_closed() -> None:
    report = runtime_dependency_readiness(
        {"server_version": "0.41.0", "node_classes": (), "node_input_enums": {}}
    )
    assert report["ready"] is False
    assert "comfyui>=0.41.3" in report["missing"]
    assert any(FLUX3_KLEIN_UPSAMPLER_FILENAME in item for item in report["missing"])
    assert {item["code"] for item in report["issues"]} >= {
        "comfy_version_unsupported",
        "required_node_missing",
        "upsampler_missing",
    }
