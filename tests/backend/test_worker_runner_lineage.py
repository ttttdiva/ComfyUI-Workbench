"""Focused worker-boundary coverage for V2 structured Variation lineage."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from generation_studio.domain import (
    ExecutionManifest,
    ImageExecutionSelection,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderResult,
    ImageProviderRegistry,
)
from generation_studio.qwen_image21_provider import (
    QWEN_IMAGE21_ANYANGLE_MODEL_ID,
    QWEN_IMAGE21_MODEL_ID,
    QWEN_IMAGE21_PROVIDER_ID,
    QwenImage21Provider,
)
from generation_studio.comfy import ComfyAdapterError, ComfyErrorDiagnostic
from generation_studio.variation_program import RenderedPromptAtom, render_typed_prompt_atom

from apps.api.variation_program_routes import _worker_frame_projection
from apps.worker.runner import (
    StudioWorker,
    WorkerConfig,
    _browser_failure_reason,
    _comfy_image_selection,
    _comfy_image_settings,
    _comfy_worker_diagnostic,
    _variation_lineage,
    _with_variation_provenance,
)


def _structured_prompt() -> dict:
    return {
        "common": {
            "scope": "common",
            "slot_index": None,
            "placement": None,
            "renderer_target": "stable_diffusion",
            "renderer_version": "typed-prompt-v1",
            "positive_atoms": [],
            "negative_atoms": [],
        },
        "slots": [
            {
                "scope": "slot",
                "slot_index": 0,
                "placement": {
                    "center": {"x": 0.0, "y": 0.5},
                    "region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
                },
                "renderer_target": "stable_diffusion",
                "renderer_version": "typed-prompt-v1",
                "positive_atoms": [],
                "negative_atoms": [],
            }
        ],
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
    }


def _shared_pin() -> dict:
    return {
        "stage_id": "character",
        "role_id": "character",
        "slot_index": 0,
        "component_id": "vpc_abcdefgh",
        "component_revision_id": "vpcr_abcdefgh",
        "namespace_path": "characters/synthetic",
        "component_checksum": "d" * 64,
        "locked": True,
        "score": 1.0,
    }


def _lineage() -> dict:
    atom = {
        "atom_key": "pose:frame",
        "text": "step left",
        "category": "pose",
        "weight": 1.0,
        "channel": "positive",
        "component_id": "",
        "component_revision_id": "",
        "component_checksum": "",
        "stage_id": "pose",
        "slot_index": None,
        "frame_index": 0,
        "rule_id": "",
        "labels": [],
        "suppressed": False,
    }
    frame = {
        "frame_index": 0,
        "source_order": 1,
        "frame_id": "frame-left",
        "pose_frame_checksum": "a" * 64,
        "structured": _structured_prompt(),
        "common_positive_atoms": [atom],
        "common_negative_atoms": [],
        "slot_overrides": [
            {
                "slot_index": 0,
                "placement": _structured_prompt()["slots"][0]["placement"],
                "positive_atoms": [atom],
                "negative_atoms": [],
                "positive_prompt": "step left",
                "negative_prompt": "",
            }
        ],
        "placements": [_structured_prompt()["slots"][0]["placement"]],
        "shared_revision_pins": [_shared_pin()],
        "fired_rules": [],
        "visibility_traces": [],
        "backtracking_traces": [],
        "common_positive_prompt": "step left",
        "common_negative_prompt": "",
    }
    return {
        "schema_version": "2.0",
        "preview_id": "vpre_abcdefgh",
        "combination_id": "vcom_abcdefgh",
        "source_combination_id": "vcom_source01",
        "program_id": "vpg_abcdefgh",
        "program_revision_id": "vpgr_abcdefgh",
        "prompt_schema_id": "vps_abcdefgh",
        "prompt_schema_revision_id": "vpsr_abcdefgh",
        "program_checksum": "a" * 64,
        "prompt_schema_checksum": "b" * 64,
        "combination_checksum": "c" * 64,
        "compiled_plan_checksum": "e" * 64,
        "trace_checksum": "f" * 64,
        "compiler_version": "prompt-program-v2",
        "master_seed": 4,
        "sample_seed": 4,
        "ordinal": 0,
        "party_size": 1,
        "pose_frame_index": 0,
        "pose_frame_id": "frame-left",
        "pose_frame_checksum": "a" * 64,
        "pose_frame_count": 1,
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
        "placements": [_structured_prompt()["slots"][0]["placement"]],
        "structured_prompt": _structured_prompt(),
        "frames": [frame],
        "shared_revision_pins": [_shared_pin()],
        "pinned_fragments": [],
        "members": [
            {
                "stage_id": "character",
                "role_id": "character",
                "slot_index": 0,
                "component_id": "vpc_abcdefgh",
                "component_revision_id": "vpcr_abcdefgh",
                "component_checksum": "d" * 64,
                "namespace_path": "characters/synthetic",
                "label": "Synthetic character",
                "selection_mode": "fixed",
                "score": 1.0,
            }
        ],
    }


def test_worker_accepts_structured_frames_and_server_provenance() -> None:
    result = _variation_lineage({"variation_lineage": _lineage()})

    assert result is not None
    assert result["renderer_target"] == "stable_diffusion"
    assert result["frames"][0]["frame_id"] == "frame-left"
    assert result["frames"][0]["slot_overrides"][0]["positive_atoms"][0]["text"] == "step left"
    assert result["shared_revision_pins"][0]["component_checksum"] == "d" * 64


def test_worker_rejects_unknown_structured_lineage_keys() -> None:
    forged = {**_lineage(), "private_runtime_graph": {"node_id": "7"}}

    with pytest.raises(ValueError, match="private or unknown"):
        _variation_lineage({"variation_lineage": forged})


def test_catalog_literal_atom_crosses_worker_boundary_and_keeps_provider_rendering() -> None:
    atom = RenderedPromptAtom(
        atom_key="vpcr_abcdefgh:segment:tag",
        text="saber_(fate/stay_night)",
        category="positive",
        literal_tag=True,
        component_id="vpc_abcdefgh",
        component_revision_id="vpcr_abcdefgh",
        component_checksum="d" * 64,
        stage_id="character",
        slot_index=0,
    ).model_dump(mode="json")
    lineage = _lineage()
    lineage["structured_prompt"]["common"]["positive_atoms"] = [atom]
    lineage["structured_prompt"]["slots"][0]["positive_atoms"] = [atom]
    lineage["frames"][0]["common_positive_atoms"] = [atom]
    lineage["frames"][0]["slot_overrides"][0]["positive_atoms"] = [atom]

    safe = _variation_lineage({"variation_lineage": lineage})

    assert safe["structured_prompt"]["common"]["positive_atoms"][0]["literal_tag"] is True
    assert safe["structured_prompt"]["slots"][0]["positive_atoms"][0]["literal_tag"] is True
    assert safe["frames"][0]["common_positive_atoms"][0]["literal_tag"] is True
    assert safe["frames"][0]["slot_overrides"][0]["positive_atoms"][0]["literal_tag"] is True
    assert render_typed_prompt_atom(atom, target="novelai") == "saber (fate/stay night)"
    assert render_typed_prompt_atom(atom, target="stable_diffusion") == r"saber \(fate/stay night\)"

    projected = _worker_frame_projection(lineage["frames"][0])
    assert projected["common_positive_atoms"][0]["literal_tag"] is True
    assert projected["slot_overrides"][0]["positive_atoms"][0]["literal_tag"] is True


def test_literal_atom_marker_is_strict_and_legacy_atoms_stay_unmarked() -> None:
    atom = RenderedPromptAtom(
        atom_key="vpcr_abcdefgh:segment:tag",
        text="saber_(fate/stay_night)",
        category="positive",
        literal_tag=True,
    ).model_dump(mode="json")
    lineage = _lineage()
    lineage["structured_prompt"]["common"]["positive_atoms"] = [atom]
    malformed = deepcopy(lineage)
    malformed["structured_prompt"]["common"]["positive_atoms"][0]["literal_tag"] = 1
    with pytest.raises(ValueError, match="literal_tag"):
        _variation_lineage({"variation_lineage": malformed})

    legacy = dict(atom)
    legacy.pop("literal_tag")
    lineage["structured_prompt"]["common"]["positive_atoms"] = [legacy]
    safe = _variation_lineage({"variation_lineage": lineage})
    assert "literal_tag" not in safe["structured_prompt"]["common"]["positive_atoms"][0]
    assert "literal_tag" not in _worker_frame_projection(lineage["frames"][0])["common_positive_atoms"][0]

    explicit_false = deepcopy(lineage)
    explicit_false["structured_prompt"]["common"]["positive_atoms"] = [{**legacy, "literal_tag": False}]
    explicit_false["frames"][0]["common_positive_atoms"] = [{**legacy, "literal_tag": False}]
    safe_false = _variation_lineage({"variation_lineage": explicit_false})
    assert safe_false["structured_prompt"]["common"]["positive_atoms"][0]["literal_tag"] is False
    assert _worker_frame_projection(explicit_false["frames"][0])["common_positive_atoms"][0]["literal_tag"] is False

    projected_bad = dict(lineage["frames"][0])
    projected_bad["common_positive_atoms"] = [{**legacy, "literal_tag": "true"}]
    with pytest.raises(ValueError, match="literal_tag"):
        _worker_frame_projection(projected_bad)


def test_manifest_merge_accepts_structured_lineage_before_provider_dispatch() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )
    manifest = ExecutionManifest(
        manifest_id=opaque_id("man"),
        run_id=opaque_id("run"),
        scope=scope,
        executor_kind="comfy",
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash="1" * 64,
        compiled_graph_hash="2" * 64,
        compiler_version="test",
        purpose="image_generation",
        image_selection=ImageExecutionSelection(
            image_model_selection_id="ims_abcdefgh",
            engine_id="ien_comfy",
            family_id="ifm_sdxl",
            model_id="imd_abcdefgh",
            max_input_assets=0,
            max_reference_assets=0,
        ),
    )

    merged = _with_variation_provenance(manifest, {"variation_lineage": _lineage()})

    assert merged.provenance["variation"]["renderer_target"] == "stable_diffusion"
    assert merged.provenance["variation"]["frames"][0]["frame_id"] == "frame-left"

    pin = {"component_id": "vpc_sharedpin01", "connection_id": "c" * 64, "shared_id": "12345678-1234-1234-1234-123456789abc",
           "revision_id": "87654321-4321-4321-4321-cba987654321", "revision": 2, "canonical_checksum": "d" * 64, "name": "合成テスト太郎"}
    pinned = _with_variation_provenance(manifest, {"shared_character_pins": [pin]})
    assert pinned.provenance["shared_characters"] == [pin]
    for broken in ({**pin, "revision": 0}, {**pin, "profile": {}}, {**pin, "canonical_checksum": "x"}, {**pin, "shared_id": "not-a-uuid"}):
        with pytest.raises(ValueError):
            _with_variation_provenance(manifest, {"shared_character_pins": [broken]})


def test_worker_registry_registers_exact_qwen_base_and_anyangle_pair(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    from apps.worker.main import _build_image_provider_registry

    registry, _selected = _build_image_provider_registry()
    base = registry.resolve(QWEN_IMAGE21_PROVIDER_ID, QWEN_IMAGE21_MODEL_ID)
    anyangle = registry.resolve(QWEN_IMAGE21_PROVIDER_ID, QWEN_IMAGE21_ANYANGLE_MODEL_ID)
    assert isinstance(base, QwenImage21Provider) and base.profile == "base"
    assert isinstance(anyangle, QwenImage21Provider) and anyangle.profile == "anyangle"
    with pytest.raises(KeyError):
        # Fail closed: AnyAngle model must never resolve to the base provider.
        ImageProviderRegistry([QwenImage21Provider(profile="base")]).resolve(
            QWEN_IMAGE21_PROVIDER_ID,
            QWEN_IMAGE21_ANYANGLE_MODEL_ID,
        )


def test_worker_sanitized_qwen_child_error_hides_paths_and_exception_text() -> None:
    safe = ImageGenerationProviderError("qwen_image21_adapter_load_failed")
    assert _browser_failure_reason(safe, browser_image=False) == "qwen_image21_adapter_load_failed"
    # Provider boundary must only emit short static codes; over-long payloads are rejected.
    oversized = ImageGenerationProviderError("qwen_image21_" + ("x" * 200))
    assert _browser_failure_reason(oversized, browser_image=False) == "ImageGenerationProviderError"
    assert "QI2.1_AnyAngle" not in _browser_failure_reason(safe, browser_image=False)
    assert "\\" not in _browser_failure_reason(safe, browser_image=False)


def test_worker_comfy_diagnostic_projection_keeps_acceptance_facts_only() -> None:
    error = ComfyAdapterError(
        "provider secret and C:\\private\\weights\\model.safetensors",
        code="comfy_node_value_not_in_list",
        status_code=400,
        diagnostic=ComfyErrorDiagnostic(
            stage="submit",
            code="comfy_node_value_not_in_list",
            error_class="HTTPStatusError",
            http_status=400,
            node_class="KSampler",
            requestor_run_id="run_workerdiagnostic1",
            sanitized_reason="node_error",
        ),
    )
    projected = _comfy_worker_diagnostic(
        error,
        stage="submit",
        requestor_run_id="run_workerdiagnostic1",
    )
    assert projected == {
        "stage": "submit",
        "code": "comfy_node_value_not_in_list",
        "error_class": "HTTPStatusError",
        "http_status": 400,
        "node_class": "KSampler",
        "requestor_run_id": "run_workerdiagnostic1",
        "sanitized_reason": "node_error",
    }
    assert "provider secret" not in json.dumps(projected)
    assert "private" not in json.dumps(projected)


def test_comfy_adapter_error_without_code_keeps_legacy_absent_attribute() -> None:
    error = ComfyAdapterError("legacy failure")
    assert not hasattr(error, "code")
    error.with_context(stage="bind", requestor_run_id="run_legacycode1")
    assert error.diagnostic is not None
    assert error.diagnostic.code == "comfy_adapter_error"


def test_comfy_binding_drops_worker_owned_auto_mosaic_control() -> None:
    settings = _comfy_image_settings(
        {
            "image_selection": {
                "settings": {
                    "auto_mosaic_enabled": True,
                    "steps": 30,
                }
            }
        }
    )
    assert settings == {"steps": 30}
    selection = _comfy_image_selection(
        {"settings": {"auto_mosaic_enabled": True, "steps": 30}}
    )
    assert selection == {"settings": {"steps": 30}}


@pytest.mark.asyncio
async def test_worker_keeps_cas_input_order_and_cancel_for_anyangle(tmp_path) -> None:
    import io

    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.storage import CasStorage
    from PIL import Image

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    queue, storage = InMemoryRunQueue(), CasStorage(tmp_path)

    def png_bytes(marker: int = 0) -> bytes:
        output = io.BytesIO()
        Image.new("RGB", (32, 32), (10 + marker, 20, 30)).save(output, "PNG")
        return output.getvalue()

    async def ready_asset(label: str, marker: int) -> str:
        ingested = storage.ingest(png_bytes(marker), mime_type="image/png")
        await queue.create_asset(
            scope,
            {
                "asset_id": ingested.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": ingested.checksum,
                "mime_type": ingested.mime_type,
                "byte_size": ingested.byte_size,
                "storage_key": ingested.storage_key,
                "state": "ready",
                "label": label,
            },
        )
        return ingested.asset_id

    camera_id = await ready_asset("camera.png", 1)
    source_id = await ready_asset("source.png", 2)
    assert camera_id != source_id
    seen = []
    cancelled = []

    class Provider:
        provider_id = QWEN_IMAGE21_PROVIDER_ID
        model_id = QWEN_IMAGE21_ANYANGLE_MODEL_ID
        status = True

        async def generate(self, request):
            raise AssertionError("progress boundary required")

        async def generate_with_progress(self, request, progress_callback):
            seen.append(request)
            await progress_callback(0.4)
            return ImageGenerationProviderResult(
                image_bytes=png_bytes(9),
                mime_type="image/png",
                width=32,
                height=32,
                provider_generation_id=request.run_id,
            )

        async def cancel(self, generation_id):
            cancelled.append(generation_id)

    provider = Provider()
    registry = ImageProviderRegistry(
        [QwenImage21Provider(profile="base"), provider]
    )
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("anyangle-order-worker"),
        image_provider=provider,
        image_provider_registry=registry,
    )
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": QWEN_IMAGE21_PROVIDER_ID,
            "model_id": QWEN_IMAGE21_ANYANGLE_MODEL_ID,
            "prompt": "Change the camera angle from <image2> to <image1>.",
            "input_asset_ids": [camera_id, source_id],
            "attachment_roles": {camera_id: "camera_guide", source_id: "source_image"},
            "generation_settings": {
                "width": 32,
                "height": 32,
                "steps": 40,
                "scale": 3.0,
                "alpha_output": False,
            },
            "image_selection": {
                "image_model_selection_id": "ims_abcdefgh",
                "engine_id": "qwen",
                "family_id": "qwen_image21",
                "model_id": "imd_abcdefgh",
                "max_input_assets": 2,
                "max_reference_assets": 2,
                "recipe_id": "qwen_image21_anyangle_v1",
                "settings": {
                    "width": 32,
                    "height": 32,
                    "steps": 40,
                    "scale": 3.0,
                    "alpha_output": False,
                },
            },
            "width": 32,
            "height": 32,
            "accept_metered_generation": False,
        },
        idempotency_key="anyangle-order-01",
        enqueue=True,
    )
    run = created.run if hasattr(created, "run") else created
    assert await worker.run_once() == run.run_id
    assert [image.asset_id for image in seen[0].input_images] == [camera_id, source_id]
    done = await queue.get_run(scope, run.run_id)
    public = json.dumps(done.request_json)
    assert "QI2.1_AnyAngle.safetensors" not in public
    assert str(Path("D:/AI/models")) not in public
    await provider.cancel(None)
    assert cancelled == [None]
