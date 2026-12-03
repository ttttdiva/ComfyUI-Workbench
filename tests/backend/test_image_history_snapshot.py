from __future__ import annotations

from types import SimpleNamespace

import pytest
from generation_studio.domain import ExecutionManifest as DomainExecutionManifest
from generation_studio.domain import RunSnapshot, RunStatus
from generation_studio.image_semantics import (
    ImageCharacterPrompt,
    ImageCharacterRegion,
    ImageEditRegion,
    ImageGenerationSemantics,
    ImageInpaintSpec,
    ImageNormalizedBox,
    ImageRegionPlan,
    ImageVibeReference,
)

from apps.api.main import (
    ImageGenerationSnapshotResponse,
    _image_output_provenance,
    _job_response,
    _safe_image_generation_snapshot,
)


def _run(*, status: RunStatus = RunStatus.SUCCEEDED, purpose: str = "image_generation", output_kind: str = "image", request: dict | None = None) -> RunSnapshot:
    if request is None:
        request = {} if purpose == "image_tool" else {"image_selection": {"image_model_selection_id": "ims_history_snapshot", "engine_id": "engine_snapshot", "family_id": "family_snapshot", "model_id": "imd_history_snapshot", "settings": {"seed": 6}}}
    return RunSnapshot(
        run_id="run_history_snapshot_01",
        principal_id="prn_history_snapshot_01",
        workspace_id="wsp_history_snapshot_01",
        project_id="prj_history_snapshot_01",
        idempotency_key="history-snapshot-01",
        request_digest="a" * 64,
        request_json=request,
        status=status,
        purpose=purpose,
        output_kind=output_kind,
        executor_kind="remote_video" if output_kind == "video" else "local_image_tool" if purpose == "image_tool" else "comfy",
        provider_id="provider_snapshot" if output_kind == "video" else None,
        model_id="model_snapshot" if output_kind == "video" else None,
        manifest_id="man_history_snapshot_01",
        output_version_id="outv_history_snapshot_01",
        output_asset_ids=("ast_history_snapshot_01",),
    )


def test_completed_image_projects_manifest_settings_and_preset_identity_only() -> None:
    run = _run(request={
        "prompt": "draft request",
        "negative_prompt": "actual negative",
        "recommendation_resolution": {
            "resolved": True,
            "draft_positive_prompt": "draft request",
            "draft_negative_prompt": "",
            "trace": [],
            "preset_refs": [],
        },
        "image_selection": {"image_model_selection_id": "ims_history_snapshot", "engine_id": "engine_snapshot", "family_id": "family_snapshot", "model_id": "imd_history_snapshot", "settings": {"seed": 6}, "lora_selections": [{"adapter_id": "wad_history_snapshot", "strength": 0.8, "settings_enabled": True, "prompt_enabled": False}], "recommendation_trace": [{"resource_kind": "model", "resource_id": "ims_history_snapshot", "revision": "model-r1", "source_ref": "https://example.test/private-source", "settings_enabled": True, "prompt_enabled": False, "effective_settings_enabled": True, "effective_prompt_enabled": False, "settings_applied": {"cfg": 5.5}, "ignored_reasons": []}], "recommendation_preset_refs": [{"preset_id": "pst_history_recommend", "revision": 2, "revision_id": "psr_history_recommend", "checksum": "b" * 64}]},
        "preset_ids": ["pst_history_snapshot_01", "malicious-noise"],
        "generation_settings": {"seed": 6, "cfg": 1, "provider_model_id": "secret-model", "workflow_graph": {"path": "C:/private/graph.json"}},
        "api_key": "must never cross the boundary",
    })
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "prompt": "actual prompt",
        "seed": 7301005,
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "settings": {"seed": 7301005, "steps": 30, "cfg": 5.5, "sampler_name": "dpmpp_2m_sde_gpu", "scheduler": "sgm_uniform", "width": 1536, "height": 1280, "negative_prompt": "actual negative", "hires_enabled": True, "hires_denoise": 0.35, "face_detailer_enabled": False, "hand_detailer_enabled": True, "controlnet_enabled": True, "controlnet_strength": 0.6, "workflow_graph": {"path": "C:/private/graph.json"}, "lora_selections": [{"adapter_id": "wad_history_snapshot", "strength": 0.8, "settings_enabled": True, "prompt_enabled": False}], "recommendation_trace": [{"resource_kind": "model", "resource_id": "ims_history_snapshot", "revision": "model-r1", "source_ref": "https://example.test/private-source", "settings_enabled": True, "prompt_enabled": False, "effective_settings_enabled": True, "effective_prompt_enabled": False, "settings_applied": {"cfg": 5.5}, "ignored_reasons": []}], "recommendation_preset_refs": [{"preset_id": "pst_history_recommend", "revision": 2, "revision_id": "psr_history_recommend", "checksum": "b" * 64}]},
        },
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.model_selection_id == "ims_history_snapshot"
    assert snapshot.preset_ids == ("pst_history_snapshot_01",)
    assert snapshot.prompt == "actual prompt"
    assert snapshot.negative_prompt == "actual negative"
    assert snapshot.draft_positive_prompt == "draft request"
    assert snapshot.draft_negative_prompt == ""
    assert snapshot.settings == {"seed": 7301005, "steps": 30, "cfg": 5.5, "sampler_name": "dpmpp_2m_sde_gpu", "scheduler": "sgm_uniform", "width": 1536, "height": 1280, "hires_enabled": True, "hires_denoise": 0.35, "face_detailer_enabled": False, "hand_detailer_enabled": True, "controlnet_enabled": True, "controlnet_strength": 0.6}
    assert "workflow_graph" not in snapshot.settings
    assert snapshot.lora_selections[0].model_dump(mode="json") == {"adapter_id": "wad_history_snapshot", "strength": 0.8, "settings_enabled": True, "prompt_enabled": False}
    assert snapshot.recommendation_trace[0].resource_id == "ims_history_snapshot"
    assert "source_ref" not in snapshot.recommendation_trace[0].model_dump(mode="json")
    assert snapshot.recommendation_preset_refs[0].revision_id == "psr_history_recommend"


def test_flux3_history_projects_worker_prompt_receipt_and_exact_switches() -> None:
    run = _run(request={
        "prompt": "short source",
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {"prompt_upsampling_enabled": True, "face_refine_enabled": False, "hand_refine_enabled": True},
        },
        "generation_settings": {"prompt_upsampling_enabled": True, "face_refine_enabled": False, "hand_refine_enabled": True},
    })
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "prompt": "short source",
        "workflow_version_id": "wfv_history_flux3",
        "provenance": {
            "flux3_klein": {
                "original_prompt": "short source",
                "prompt_upsampling_enabled": True,
                "prompt_upsampler_model": "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
                "status": "pending",
            },
        },
    }
    snapshot = _safe_image_generation_snapshot(
        run,
        manifest,
        output_provenance={"generation_result": {"flux3_klein": {
            "original_prompt": "short source",
            "expanded_prompt": "worker expanded caption",
            "prompt_upsampling_enabled": True,
            "prompt_upsampler_model": "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
            "status": "captured",
        }}},
    )
    assert snapshot is not None
    assert snapshot.original_prompt == "short source"
    assert snapshot.expanded_prompt == "worker expanded caption"
    assert snapshot.prompt_upsampling_enabled is True
    assert snapshot.prompt_upsampler_model.endswith("_w4a8.safetensors")
    assert snapshot.workflow_version_id == "wfv_history_flux3"
    assert snapshot.settings == {"prompt_upsampling_enabled": True, "face_refine_enabled": False, "hand_refine_enabled": True}


def test_snapshot_is_absent_for_nonterminal_nonimage_or_missing_manifest() -> None:
    assert _safe_image_generation_snapshot(_run(status=RunStatus.RUNNING), {}) is None
    assert _safe_image_generation_snapshot(_run().model_copy(update={"purpose": "body_repair"}), {}) is None
    assert _safe_image_generation_snapshot(_run(), None) is None
    assert _safe_image_generation_snapshot(_run(), {"manifest_id": "man_other", "run_id": "run_other", "scope": {"workspace_id": "wsp_other", "project_id": "prj_other"}}) is None
    empty = _run().model_copy(update={"request_json": {"image_selection": {"settings": {}}}})
    assert _safe_image_generation_snapshot(empty, {"manifest_id": empty.manifest_id, "run_id": empty.run_id, "scope": {"workspace_id": empty.workspace_id, "project_id": empty.project_id}, "image_selection": {"settings": {}}}) is None


def test_job_response_keeps_generation_snapshot_optional_for_legacy_rows() -> None:
    response = _job_response(_run())
    assert response.generation_snapshot is None
    non_image = _job_response(_run().model_copy(update={"purpose": "body_repair"}))
    assert non_image.generation_snapshot is None
    projected = _job_response(_run(), generation_snapshot=ImageGenerationSnapshotResponse(settings={"seed": 7301005}))
    assert projected.model_dump(mode="json")["generation_snapshot"] == {"model_selection_id": None, "preset_ids": None, "prompt": None, "negative_prompt": None, "settings": {"seed": 7301005}}


def test_snapshot_uses_top_level_request_seed_only_when_persisted_selection_lacks_one() -> None:
    run = _run(request={"seed": 7301017, "image_selection": {"image_model_selection_id": "ims_history_snapshot", "engine_id": "engine_snapshot", "family_id": "family_snapshot", "settings": {}}})
    manifest = {"manifest_id": run.manifest_id, "run_id": run.run_id, "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id}, "image_selection": {"image_model_selection_id": "ims_history_snapshot", "settings": {}}}
    snapshot = _safe_image_generation_snapshot(run, manifest)
    assert snapshot is not None
    assert snapshot.settings["seed"] == 7301017


def test_snapshot_preserves_explicit_recommendation_switches_and_legacy_missing_is_unknown() -> None:
    request = {
        "recommendation_switches": {
            "model": {"settings_enabled": False, "prompt_enabled": False},
            "loras": {},
        },
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {"seed": 6},
        },
    }
    run = _run(request=request)
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "image_selection": request["image_selection"],
    }
    snapshot = _safe_image_generation_snapshot(run, manifest)
    assert snapshot is not None
    assert snapshot.recommendation_switches is not None
    assert snapshot.recommendation_switches.model.settings_enabled is False
    assert snapshot.recommendation_switches.model.prompt_enabled is False
    assert dict(snapshot.recommendation_switches.loras) == {}
    assert snapshot.lora_selections == ()

    legacy_run = _run(
        request={
            "image_selection": {
                "image_model_selection_id": "ims_history_snapshot",
                "engine_id": "engine_snapshot",
                "family_id": "family_snapshot",
                "model_id": "imd_history_snapshot",
                "settings": {"seed": 6},
            }
        }
    )
    legacy_manifest = {
        "manifest_id": legacy_run.manifest_id,
        "run_id": legacy_run.run_id,
        "scope": {"workspace_id": legacy_run.workspace_id, "project_id": legacy_run.project_id},
        "image_selection": legacy_run.request_json["image_selection"],
    }
    legacy = _safe_image_generation_snapshot(legacy_run, legacy_manifest)
    assert legacy is not None
    assert legacy.recommendation_switches is None


def test_snapshot_preserves_explicit_empty_lora_list_and_projects_postprocess_provenance() -> None:
    run = _run(request={"image_selection": {"image_model_selection_id": "ims_history_snapshot", "engine_id": "engine_snapshot", "family_id": "family_snapshot", "settings": {}, "lora_selections": []}})
    manifest = {"manifest_id": run.manifest_id, "run_id": run.run_id, "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id}, "image_selection": {"image_model_selection_id": "ims_history_snapshot", "settings": {}, "lora_selections": []}}
    snapshot = _safe_image_generation_snapshot(
        run,
        manifest,
        {
            "image_postprocess": {
                "status": "applied",
                "operation": "auto_mosaic",
                "detector": "71_ManualImageCensor",
                "preset_id": "default",
                "block_size": 16,
                "source_checksum": "a" * 64,
                "output_checksum": "b" * 64,
                "step_order": ["generate", "auto_mosaic"],
            },
        },
    )
    assert snapshot is not None
    assert snapshot.lora_selections == ()
    assert snapshot.postprocess is not None
    assert snapshot.postprocess.status == "applied"
    assert snapshot.postprocess.step_order == ("generate", "auto_mosaic")
    assert snapshot.postprocess.block_size == 16


def test_snapshot_projects_normal_lora_slots_when_selection_projection_is_legacy() -> None:
    request = {
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {
                "lora_1_id": "wad_history_lora_a",
                "lora_1_strength": 0.8,
                "lora_2_id": "wad_history_lora_b",
                "lora_2_strength": 1.15,
            },
        },
    }
    run = _run(request=request)
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {
            "workspace_id": run.workspace_id,
            "project_id": run.project_id,
        },
        "image_selection": request["image_selection"],
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.lora_selections is not None
    assert [item.model_dump(mode="json", exclude_none=True) for item in snapshot.lora_selections] == [
        {"adapter_id": "wad_history_lora_a", "strength": 0.8},
        {"adapter_id": "wad_history_lora_b", "strength": 1.15},
    ]


def test_snapshot_does_not_turn_filename_or_unknown_lora_slot_into_an_opaque_id() -> None:
    request = {
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {
                "lora_1_id": "styles/ink.safetensors",
                "lora_1_strength": 0.8,
            },
        },
    }
    run = _run(request=request)
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {
            "workspace_id": run.workspace_id,
            "project_id": run.project_id,
        },
        "image_selection": request["image_selection"],
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.lora_selections is None


def test_snapshot_preserves_structured_character_regions_without_flattening() -> None:
    semantics = ImageGenerationSemantics(
        characters=(
            ImageCharacterPrompt(
                prompt="left person",
                region=ImageCharacterRegion(x=0.0, y=0.0, width=0.5, height=1.0),
            ),
            ImageCharacterPrompt(
                prompt="right person",
                region=ImageCharacterRegion(x=0.5, y=0.0, width=0.5, height=1.0),
            ),
        )
    )
    run = _run(request={
        "prompt": "shared scene",
        "image_semantics": semantics.model_dump(mode="json"),
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {"seed": 7302},
        },
    })
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {
            "workspace_id": run.workspace_id,
            "project_id": run.project_id,
        },
        "prompt": "shared scene",
        "image_semantics": semantics.model_dump(mode="json"),
        "image_selection": run.request_json["image_selection"],
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.prompt == "shared scene"
    assert snapshot.image_semantics is not None
    assert len(snapshot.image_semantics.characters) == 2
    assert snapshot.image_semantics.characters[0].region is not None
    assert snapshot.image_semantics.characters[1].region is not None
    assert snapshot.image_semantics.characters[0].region.x == 0.0
    assert snapshot.image_semantics.characters[1].region.x == 0.5


def test_snapshot_malformed_semantics_is_unknown_and_explicit_empty_is_preserved() -> None:
    base = _run(request={
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {"seed": 7302},
        },
    })
    malformed = base.model_copy(update={"request_json": {
        **base.request_json,
        "image_semantics": {"characters": [{"prompt": "left"}], "preserve_character_order": "bad"},
    }})
    malformed_manifest = {
        "manifest_id": malformed.manifest_id,
        "run_id": malformed.run_id,
        "scope": {"workspace_id": malformed.workspace_id, "project_id": malformed.project_id},
        "image_semantics": malformed.request_json["image_semantics"],
        "image_selection": malformed.request_json["image_selection"],
    }
    malformed_snapshot = _safe_image_generation_snapshot(malformed, malformed_manifest)
    assert malformed_snapshot is not None
    assert malformed_snapshot.image_semantics is None

    empty_semantics = ImageGenerationSemantics()
    empty = base.model_copy(update={"request_json": {
        **base.request_json,
        "image_semantics": empty_semantics.model_dump(mode="json"),
    }})
    empty_manifest = {
        "manifest_id": empty.manifest_id,
        "run_id": empty.run_id,
        "scope": {"workspace_id": empty.workspace_id, "project_id": empty.project_id},
        "image_semantics": empty.request_json["image_semantics"],
        "image_selection": empty.request_json["image_selection"],
    }
    empty_snapshot = _safe_image_generation_snapshot(empty, empty_manifest)
    assert empty_snapshot is not None
    assert empty_snapshot.image_semantics is not None
    assert empty_snapshot.image_semantics.empty is True


def test_snapshot_falls_back_from_unset_typed_manifest_semantics_but_honors_explicit_empty() -> None:
    semantics = ImageGenerationSemantics(
        characters=(
            ImageCharacterPrompt(
                prompt="left person",
                region=ImageCharacterRegion(x=0.0, y=0.0, width=0.5, height=1.0),
            ),
            ImageCharacterPrompt(
                prompt="right person",
                region=ImageCharacterRegion(x=0.5, y=0.0, width=0.5, height=1.0),
            ),
        ),
        preserve_character_order=False,
        inpaint=ImageInpaintSpec(asset_id="ast_history_source", mask_asset_id="ast_history_mask"),
        vibes=(ImageVibeReference(asset_id="ast_history_vibe", strength=0.75),),
    )
    run = _run(request={
        "prompt": "shared scene",
        "image_semantics": semantics.model_dump(mode="json"),
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {"seed": 7302},
        },
    })
    manifest_payload = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {
            "principal_id": run.principal_id,
            "session_id": "ses_history_snapshot_01",
            "workspace_id": run.workspace_id,
            "project_id": run.project_id,
            "role": "owner",
        },
        "executor_kind": "remote_image",
        "provider_id": "synthetic",
        "model_id": "fixture",
        "purpose": "image_generation",
        "prompt": "shared scene",
        "image_selection": run.request_json["image_selection"],
    }
    typed_legacy_manifest = DomainExecutionManifest.model_validate(manifest_payload)
    assert "image_semantics" not in typed_legacy_manifest.model_fields_set

    snapshot = _safe_image_generation_snapshot(run, typed_legacy_manifest)

    assert snapshot is not None
    assert snapshot.image_semantics is not None
    assert [item.prompt for item in snapshot.image_semantics.characters] == ["left person", "right person"]
    assert [item.region.x for item in snapshot.image_semantics.characters if item.region is not None] == [0.0, 0.5]
    assert snapshot.image_semantics.preserve_character_order is False
    assert snapshot.image_semantics.inpaint is not None
    assert snapshot.image_semantics.inpaint.asset_id == "ast_history_source"
    assert snapshot.image_semantics.vibes[0].asset_id == "ast_history_vibe"

    explicit_empty_manifest = DomainExecutionManifest.model_validate({
        **manifest_payload,
        "image_semantics": {},
    })
    assert "image_semantics" in explicit_empty_manifest.model_fields_set

    explicit_empty_snapshot = _safe_image_generation_snapshot(run, explicit_empty_manifest)

    assert explicit_empty_snapshot is not None
    assert explicit_empty_snapshot.image_semantics is not None
    assert explicit_empty_snapshot.image_semantics.empty is True


def test_snapshot_preserves_region_plan_semantics() -> None:
    semantics = ImageGenerationSemantics(
        region_plan=ImageRegionPlan(
            schema_version=1,
            kind="layout",
            target_aspect_ratio="1:1",
            regions=(
                ImageEditRegion(
                    region_id="region_a",
                    operation="create",
                    description="left area",
                    target_box=ImageNormalizedBox(x=0.0, y=0.0, width=0.5, height=1.0),
                ),
            ),
        )
    )
    run = _run(request={
        "image_selection": {
            "image_model_selection_id": "ims_history_snapshot",
            "engine_id": "engine_snapshot",
            "family_id": "family_snapshot",
            "model_id": "imd_history_snapshot",
            "settings": {"seed": 7302},
        },
        "image_semantics": semantics.model_dump(mode="json"),
    })
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "image_semantics": semantics.model_dump(mode="json"),
        "image_selection": run.request_json["image_selection"],
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.image_semantics is not None
    assert snapshot.image_semantics.region_plan is not None
    assert snapshot.image_semantics.region_plan.regions[0].region_id == "region_a"


def test_scalar_only_legacy_postprocess_is_unknown() -> None:
    run = _run()
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "image_selection": run.request_json["image_selection"],
    }
    snapshot = _safe_image_generation_snapshot(
        run,
        manifest,
        {
            "image_postprocess_status": "applied",
            "image_postprocess_output_checksum": "a" * 64,
        },
    )
    assert snapshot is not None
    assert snapshot.postprocess is None


@pytest.mark.asyncio
async def test_output_provenance_read_uses_existing_scoped_store_resolvers() -> None:
    class Store:
        async def resolve_output_version_reference(self, _scope, _output_version_id, *, expected_media=None):
            assert expected_media == "image"
            return {
                "asset_id": "ast_history_snapshot_01",
                "checksum": "a" * 64,
                "run_id": "run_history_snapshot_01",
            }

        async def resolve_output_version_provenance(self, _scope, output_version_id, **kwargs):
            assert output_version_id == "outv_history_snapshot_01"
            assert kwargs == {
                "expected_run_id": "run_history_snapshot_01",
                "expected_manifest_id": "man_history_snapshot_01",
                "expected_asset_id": "ast_history_snapshot_01",
                "expected_checksum": "a" * 64,
            }
            return {"provenance": {"image_postprocess_status": "no_mask"}}

    run = _run()
    provenance = await _image_output_provenance(Store(), SimpleNamespace(), run)
    assert provenance == {"image_postprocess_status": "no_mask"}


@pytest.mark.asyncio
async def test_legacy_store_without_output_version_provenance_keeps_postprocess_unknown() -> None:
    class LegacyStore:
        async def resolve_output_version_reference(self, _scope, _output_version_id, *, expected_media=None):
            assert expected_media == "image"
            return {
                "asset_id": "ast_history_snapshot_01",
                "checksum": "a" * 64,
                "run_id": "run_history_snapshot_01",
            }

        async def resolve_asset_metadata(self, _scope, _asset_id):
            return SimpleNamespace(provenance={"image_postprocess_status": "applied"})

    assert await _image_output_provenance(LegacyStore(), SimpleNamespace(), _run()) == {}


@pytest.mark.asyncio
async def test_output_provenance_does_not_inherit_postprocess_from_a_shared_asset() -> None:
    class Store:
        async def resolve_output_version_reference(self, _scope, output_version_id, *, expected_media=None):
            assert expected_media == "image"
            return {
                "asset_id": "ast_history_shared_01",
                "checksum": "c" * 64,
                "run_id": "run_history_off_01" if output_version_id.endswith("off") else "run_history_nomask_01",
            }

        async def resolve_output_version_provenance(self, _scope, output_version_id, **_kwargs):
            return {
                "provenance": (
                    {}
                    if output_version_id.endswith("off")
                    else {"image_postprocess_status": "no_mask"}
                )
            }

    store = Store()
    off_run = _run().model_copy(
        update={
            "run_id": "run_history_off_01",
            "manifest_id": "man_history_off_01",
            "output_version_id": "outv_history_off",
            "output_asset_ids": ("ast_history_shared_01",),
        }
    )
    no_mask_run = _run().model_copy(
        update={
            "run_id": "run_history_nomask_01",
            "manifest_id": "man_history_nomask_01",
            "output_version_id": "outv_history_nomask",
            "output_asset_ids": ("ast_history_shared_01",),
        }
    )
    assert await _image_output_provenance(store, SimpleNamespace(), off_run) == {}
    no_mask = await _image_output_provenance(store, SimpleNamespace(), no_mask_run)
    assert no_mask == {"image_postprocess_status": "no_mask"}


def test_snapshot_keeps_kaloscope_style_strength_for_history_restore() -> None:
    run = _run(request={
        "prompt": "balcony",
        "generation_settings": {"seed": 0, "steps": 50, "cfg": 3, "style_strength": 0.6},
        "image_selection": {"image_model_selection_id": "ims_history_snapshot", "engine_id": "engine_snapshot", "family_id": "family_snapshot", "model_id": "imd_history_snapshot", "settings": {"seed": 0}},
    })
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "prompt": "balcony",
        "image_selection": {"image_model_selection_id": "ims_history_snapshot", "settings": {"seed": 0, "steps": 50, "cfg": 3, "style_strength": 0.6}},
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.settings["style_strength"] == 0.6


def test_qwen_history_preserves_large_seed_in_json_projection() -> None:
    from generation_studio.qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_NORMAL_PROFILE

    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    seed = 2**63 - 123
    selection = {"image_model_selection_id": profile.image_model_selection_id, "engine_id": profile.engine_id, "family_id": profile.family_id, "model_id": profile.model_id, "settings": {"seed": seed}}
    run = _run(request={"image_selection": selection, "generation_settings": {"seed": seed}})
    snapshot = _safe_image_generation_snapshot(run, {"run_id": run.run_id, "manifest_id": run.manifest_id, "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id}, "image_selection": selection, "seed": seed})
    assert snapshot is not None
    assert snapshot.model_dump(mode="json")["settings"]["seed"] == str(seed)
