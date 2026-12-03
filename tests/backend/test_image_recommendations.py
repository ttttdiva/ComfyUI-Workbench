from __future__ import annotations

import json
from pathlib import Path

import generation_studio.image_catalog as image_catalog_module
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import (
    ImageExecutionSelection,
    ImageLoraSelectionSnapshot,
    ImageRecommendationTraceSnapshot,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_profile_rules import lavender_author_recommendation_metadata
from generation_studio.image_recommendations import (
    CatalogRecommendationDefinition,
    RecommendationResourceError,
    RecommendationResourceMismatch,
    resolve_image_recommendations,
)
from generation_studio.lora_library import (
    LoraRecommendationMetadata,
    model_recommendation_metadata,
    scan_lora_library,
)
from generation_studio.preset import InMemoryPresetStore, PresetCreate, PresetPatch
from generation_studio.security import FakeScopeResolver
from PIL import Image

from apps.api.image_generation_contracts import ImageGenerationRequest
from apps.api.image_recommendation_routes import create_image_recommendation_router

MODEL_ID = "ims_model_recommend_01"
MODEL_CANONICAL_ID = "imd_model_recommend_01"
LORA_ONE = "wad_lora_recommend_01"
LORA_TWO = "wad_lora_recommend_02"
LAVENDER_SELECTIONS = (
    ("ims_8fd6a065bede5adead3bbea0759ec6b3", "anima-light-lavender.safetensors"),
    ("ims_ae0879fafae5bf0c3b5c819811e46baa", "anima-light-lavender_mxfp8.safetensors"),
)


def recommendation_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def catalog_fixture() -> dict:
    controls = (
        {"control_id": "cfg", "control_type": "number", "minimum": 0, "maximum": 30, "step": 0.1},
        {
            "control_id": "sampler_name",
            "control_type": "select",
            "options": ({"option_id": "sam_euler", "label": "euler"},),
        },
    )
    row = {
        "image_model_selection_id": MODEL_ID,
        "model_id": MODEL_CANONICAL_ID,
        "controls": controls,
        "lora_options": (
            {"adapter_id": LORA_ONE, "label": "style/one.safetensors"},
            {"adapter_id": LORA_TWO, "label": "style/two.safetensors"},
        ),
    }
    return {"models": (row,), "selections": (row,)}


def lavender_catalog_fixture(selection_id: str) -> dict:
    base = dict(catalog_fixture()["models"][0])
    base["image_model_selection_id"] = selection_id
    base["model_id"] = selection_id.replace("ims_", "imd_", 1)
    base["controls"] = tuple(base["controls"]) + (
        {"control_id": "steps", "control_type": "integer", "minimum": 1, "maximum": 150, "step": 1},
    )
    return {"models": (base,), "selections": (base,)}


def definitions() -> tuple[dict, ...]:
    return (
        {
            "kind": "catalog_recommendation",
            "resource_kind": "model",
            "resource_id": MODEL_ID,
            "source_ref": "https://example.test/model/recommendation",
            "revision": "model-r1",
            "settings": {"cfg": 4, "sampler_name": "euler", "unknown_control": 7},
            "positive_prompt": "model overlay",
            "negative_prompt": "model negative",
        },
        {
            "kind": "catalog_recommendation",
            "resource_kind": "lora",
            "resource_id": LORA_ONE,
            "source_ref": "https://example.test/lora/one",
            "revision": "lora-r1",
            "settings": {"cfg": 6},
            "positive_prompt": "one overlay",
            "negative_prompt": "one negative",
        },
        {
            "kind": "catalog_recommendation",
            "resource_kind": "lora",
            "resource_id": LORA_TWO,
            "source_ref": "https://example.test/lora/two",
            "revision": "lora-r2",
            "settings": {"cfg": 8},
            "positive_prompt": "two overlay",
            "negative_prompt": "two negative",
        },
    )


@pytest.mark.parametrize(
    ("model_settings", "model_prompt", "lora_settings", "lora_prompt", "expected_cfg", "expected_prompt"),
    (
        (False, False, False, False, 2, "draft"),
        (True, False, False, False, 4, "draft"),
        (False, True, False, False, 2, "draft\nmodel overlay"),
        (True, True, True, True, 6, "draft\nmodel overlay\none overlay"),
    ),
)
def test_four_switch_combinations_keep_new_lora_opt_in(
    model_settings: bool,
    model_prompt: bool,
    lora_settings: bool,
    lora_prompt: bool,
    expected_cfg: int,
    expected_prompt: str,
) -> None:
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        selected_loras=(
            {
                "resource_id": LORA_ONE,
                "settings_enabled": lora_settings,
                "prompt_enabled": lora_prompt,
            },
        ),
        generation_settings={"cfg": 2},
        positive_prompt="draft",
        recommendations=definitions()[:2],
        catalog=catalog_fixture(),
        model_settings_enabled=model_settings,
        model_prompt_enabled=model_prompt,
    )
    assert result.actual_settings["cfg"] == expected_cfg
    assert result.positive_prompt == expected_prompt
    assert result.draft_positive_prompt == "draft"
    assert result.execution_payload()["recommendation_trace"][0].get("source_ref") is None


def test_later_lora_wins_and_conflict_trace_is_explicit() -> None:
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        selected_loras=(
            {"resource_id": LORA_ONE, "settings_enabled": True},
            {"resource_id": LORA_TWO, "settings_enabled": True},
        ),
        generation_settings={"cfg": 2},
        recommendations=definitions(),
        catalog=catalog_fixture(),
        model_settings_enabled=True,
    )
    assert result.actual_settings["cfg"] == 8
    assert [(item.previous_resource_id, item.winner_resource_id) for item in result.conflicts] == [
        (MODEL_ID, LORA_ONE),
        (LORA_ONE, LORA_TWO),
    ]
    ignored = result.trace[0].ignored_settings
    assert ignored[0].code == "unsupported_setting"
    assert ignored[0].key == "unknown_control"


def test_unknown_or_mismatched_resources_fail_closed() -> None:
    with pytest.raises(RecommendationResourceMismatch):
        resolve_image_recommendations(
            model_id=MODEL_ID,
            selected_loras=(LORA_ONE, "wad_unknown_recommend_01"),
            recommendations=definitions(),
            catalog=catalog_fixture(),
        )


def test_valid_and_foreign_model_definitions_cannot_mix() -> None:
    with pytest.raises(RecommendationResourceMismatch):
        resolve_image_recommendations(
            model_id=MODEL_ID,
            recommendations=(definitions()[0], {**definitions()[0], "resource_id": "ims_foreign_recommend_01"}),
            catalog=catalog_fixture(),
        )


def test_missing_controls_and_invalid_values_are_ignored_with_reasons() -> None:
    catalog = catalog_fixture()
    catalog["models"] = ({**catalog["models"][0], "controls": ()},)
    catalog["selections"] = catalog["models"]
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        generation_settings={"cfg": 2},
        model_settings_enabled=True,
        recommendations=({**definitions()[0], "settings": {"foo": 7, "cfg": 999}},),
        catalog=catalog,
    )
    assert result.actual_settings == {"cfg": 2}
    assert {item.code for item in result.trace[0].ignored_settings} == {"unsupported_setting"}

    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        generation_settings={"cfg": 2},
        model_settings_enabled=True,
        recommendations=({**definitions()[0], "settings": {"cfg": 4.05}},),
        catalog=catalog_fixture(),
    )
    assert result.actual_settings["cfg"] == 2
    assert result.trace[0].ignored_settings[0].code == "unsupported_option"


def test_lora_strength_recommendation_uses_only_bounded_special_mapping() -> None:
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        selected_loras=({"resource_id": LORA_ONE, "settings_enabled": True},),
        generation_settings={"lora_1_id": LORA_ONE, "lora_1_strength": 0.2},
        model_settings_enabled=False,
        recommendations=({**definitions()[1], "settings": {"strength": 1.25}},),
        catalog=catalog_fixture(),
    )
    assert result.actual_settings["lora_1_strength"] == 1.25
    invalid = resolve_image_recommendations(
        model_id=MODEL_ID,
        selected_loras=({"resource_id": LORA_ONE, "settings_enabled": True},),
        generation_settings={"lora_1_id": LORA_ONE, "lora_1_strength": 0.2},
        recommendations=({**definitions()[1], "settings": {"strength": 2.5}},),
        catalog=catalog_fixture(),
    )
    assert invalid.actual_settings["lora_1_strength"] == 0.2
    with pytest.raises(RecommendationResourceError):
        resolve_image_recommendations(
            model_id="ims_unknown_recommend_01",
            recommendations=definitions(),
            catalog=catalog_fixture(),
        )


def test_execution_selection_allowlists_lora_and_omits_source_url() -> None:
    selection = ImageExecutionSelection(
        image_model_selection_id=MODEL_ID,
        engine_id="comfy",
        family_id="sdxl",
        model_id=MODEL_CANONICAL_ID,
        lora_selections=(
            ImageLoraSelectionSnapshot(
                adapter_id=LORA_ONE,
                strength=0.8,
                settings_enabled=True,
                prompt_enabled=False,
            ),
        ),
        recommendation_trace=(
            ImageRecommendationTraceSnapshot(
                resource_kind="model",
                resource_id=MODEL_ID,
                revision="model-r1",
                source_ref="https://example.test/model/recommendation",
                settings_applied={"cfg": 4},
            ),
        ),
    )
    serialized = selection.model_dump(mode="json")
    assert serialized["lora_selections"][0]["adapter_id"] == LORA_ONE
    assert serialized["recommendation_trace"][0]["resource_id"] == MODEL_ID
    assert "source_ref" not in serialized["recommendation_trace"][0]


def test_execution_projection_matches_strict_trace_and_audit_keeps_full_details() -> None:
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        generation_settings={"cfg": 2},
        positive_prompt="draft",
        recommendations=definitions()[:1],
        catalog=catalog_fixture(),
        model_settings_enabled=True,
        model_prompt_enabled=True,
    )
    execution = result.execution_payload()
    selection = ImageExecutionSelection(
        image_model_selection_id=MODEL_ID,
        engine_id="comfy",
        family_id="sdxl",
        model_id=MODEL_CANONICAL_ID,
        settings=dict(execution["generation_settings"]),
        recommendation_trace=tuple(execution["recommendation_trace"]),
    )
    assert selection.recommendation_trace[0].settings_applied == {"cfg": 4, "sampler_name": "euler"}
    assert all(
        key not in execution["recommendation_trace"][0]
        for key in ("order", "positive_overlay", "negative_overlay", "ignored_settings", "source_ref")
    )
    audit = result.audit_payload()
    assert audit["trace"][0]["positive_overlay"] == "model overlay"
    assert audit["trace"][0]["source_ref"] == "https://example.test/model/recommendation"
    assert "ignored_settings" in audit["trace"][0]


def test_civitai_sidecar_uses_only_explicit_recommendation_fields(tmp_path: Path) -> None:
    root = tmp_path / "loras"
    root.mkdir()
    model = root / "style" / "neutral.safetensors"
    model.parent.mkdir()
    model.write_bytes(b"synthetic lora")
    Image.new("RGB", (8, 8), "white").save(model.with_suffix(".png"))
    (model.with_name(model.name + ".civitai.info")).write_text(
        json.dumps(
            {
                "baseModel": "SDXL 1.0",
                "modelVersionId": 42,
                "url": "https://civitai.com/models/1?modelVersionId=42",
                "recommendSettings": {"cfg": 5, "sampler_name": "euler"},
                "positivePrompt": "neutral synthetic prompt",
                "negativePrompt": "low quality",
                "images": [{"meta": {"cfg": 99, "prompt": "sample metadata"}}],
            }
        ),
        encoding="utf-8",
    )
    entry = next(iter(scan_lora_library((root,)).values()))
    public = entry.public()
    assert public["base_model_label"] == "SDXL"
    assert public["recommendation_available"] is True
    assert public["recommendation_settings"] == {"cfg": 5, "sampler_name": "euler"}
    assert public["positive_prompt"] == "neutral synthetic prompt"
    assert public["recommendation_source_ref"].startswith("https://civitai.com/")
    assert public["recommendation_settings"]["cfg"] != 99


def test_civitai_sidecar_revision_path_is_not_projected(tmp_path: Path) -> None:
    root = tmp_path / "loras"
    model = root / "style" / "unsafe.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"synthetic lora")
    (model.with_name(model.name + ".civitai.info")).write_text(
        json.dumps(
            {
                "baseModel": "SDXL",
                "modelVersionId": "C:/private/revision",
                "url": "https://civitai.com/models/1?modelVersionId=42",
                "recommendSettings": {"cfg": 5},
            }
        ),
        encoding="utf-8",
    )
    entry = next(iter(scan_lora_library((root,)).values()))
    public = entry.public()
    assert public["recommendation_available"] is False
    assert public["recommendation_revision"] is None
    assert "C:/private/revision" not in json.dumps(public)


def test_model_civitai_sidecar_lookup_is_bounded_and_explicit(tmp_path: Path) -> None:
    root = tmp_path / "ComfyUI"
    model_root = root / "models" / "checkpoints"
    model = model_root / "anime" / "neutral.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"synthetic checkpoint")
    (model.with_name(model.name + ".civitai.info")).write_text(
        json.dumps(
            {
                "baseModel": "SDXL 1.0",
                "modelVersionId": 7,
                "url": "https://civitai.com/models/2?modelVersionId=7",
                "recommendSettings": {"cfg": 5},
                "positivePrompt": "neutral model prompt",
            }
        ),
        encoding="utf-8",
    )
    metadata, reason = model_recommendation_metadata(
        "anime/neutral.safetensors",
        MODEL_ID,
        env={"GENERATION_STUDIO_COMFY_ROOT": str(tmp_path)},
    )
    assert reason is None
    assert metadata is not None
    assert metadata.base_model_label == "SDXL"
    assert metadata.settings == {"cfg": 5}

    second_root = tmp_path / "second" / "ComfyUI" / "models" / "checkpoints" / "anime"
    second_root.mkdir(parents=True)
    (second_root / "neutral.safetensors").write_bytes(b"different checkpoint")
    (second_root / "neutral.safetensors.civitai.info").write_text(
        json.dumps({"baseModel": "SDXL", "recommendSettings": {"cfg": 6}}),
        encoding="utf-8",
    )
    ambiguous, reason = model_recommendation_metadata(
        "anime/neutral.safetensors",
        MODEL_ID,
        env={
            "GENERATION_STUDIO_COMFY_ROOT": str(tmp_path),
            "COMFYUI_PORTABLE_ROOT": str(tmp_path / "second"),
        },
    )
    assert ambiguous is None
    assert reason == "ambiguous_model_inventory"


def test_catalog_projects_server_model_recommendation_metadata() -> None:
    baseline = ImageCatalogRegistry(include_comfy=False).snapshot()
    target = baseline.models[0]
    registry = ImageCatalogRegistry(
        include_comfy=False,
        recommendation_metadata={
            target.image_model_selection_id: {
                "source_ref": "https://example.test/model/explicit",
                "revision": "model-sidecar-1",
                "settings": {"quality": "high"},
                "positive_prompt": "neutral catalog prompt",
            }
        },
    )
    row = next(item for item in registry.snapshot().models if item.image_model_selection_id == target.image_model_selection_id)
    assert row.recommendation_available is True
    assert row.recommendation is not None
    assert row.recommendation.source_ref == "https://example.test/model/explicit"
    assert row.recommendation.revision == "model-sidecar-1"


def test_lavender_builtin_author_recommendation_projects_exact_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (None, "recommendation_sidecar_missing"),
    )
    monkeypatch.setattr(image_catalog_module, "_model_sidecar_present", lambda _value, **_kwargs: False)

    rows = {
        item.image_model_selection_id: item
        for item in ImageCatalogRegistry(capabilities=None).snapshot().selections
        if item.image_model_selection_id
        in {
            "ims_8fd6a065bede5adead3bbea0759ec6b3",
            "ims_ae0879fafae5bf0c3b5c819811e46baa",
        }
    }
    assert set(rows) == {
        "ims_8fd6a065bede5adead3bbea0759ec6b3",
        "ims_ae0879fafae5bf0c3b5c819811e46baa",
    }
    for row in rows.values():
        assert row.recommendation_available is True
        assert row.recommendation is not None
        assert row.recommendation.source_ref == (
            "https://huggingface.co/Johnny-Z/Anima-Light-Lavender/"
            "blob/28bffb64500395361020adc25d056a55ed1f48cc/README.md"
        )
        assert row.recommendation.revision == "28bffb64500395361020adc25d056a55ed1f48cc"
        assert row.recommendation.settings == {
            "sampler_name": "euler",
            "scheduler": "simple",
            "steps": 25,
            "cfg": 4.0,
        }
        assert row.recommendation.positive_prompt == ""
        assert row.recommendation.negative_prompt == ""


def test_lavender_caller_metadata_precedes_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (None, "recommendation_sidecar_missing"),
    )
    monkeypatch.setattr(image_catalog_module, "_model_sidecar_present", lambda _value, **_kwargs: False)
    row = next(
        item
        for item in ImageCatalogRegistry(
            capabilities=None,
            recommendation_metadata={
                "ims_8fd6a065bede5adead3bbea0759ec6b3": {
                    "source_ref": "https://example.test/lavender/edited",
                    "revision": "caller-r1",
                    "settings": {"cfg": 3.0},
                }
            },
        ).snapshot().selections
        if item.image_model_selection_id == "ims_8fd6a065bede5adead3bbea0759ec6b3"
    )
    assert row.recommendation_available is True
    assert row.recommendation is not None
    assert row.recommendation.source_ref == "https://example.test/lavender/edited"
    assert row.recommendation.revision == "caller-r1"
    assert row.recommendation.settings == {"cfg": 3.0}


def test_lavender_valid_sidecar_precedes_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    sidecar = LoraRecommendationMetadata(
        source_ref="https://example.test/lavender/sidecar",
        revision="sidecar-r1",
        settings={"cfg": 6.0},
    )
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (sidecar, None),
    )
    monkeypatch.setattr(
        image_catalog_module,
        "_model_sidecar_present",
        lambda _value, **_kwargs: (_ for _ in ()).throw(AssertionError("sidecar probe must not run")),
    )
    row = next(
        item
        for item in ImageCatalogRegistry(capabilities=None).snapshot().selections
        if item.image_model_selection_id == "ims_8fd6a065bede5adead3bbea0759ec6b3"
    )
    assert row.recommendation_available is True
    assert row.recommendation is not None
    assert row.recommendation.source_ref == "https://example.test/lavender/sidecar"
    assert row.recommendation.revision == "sidecar-r1"
    assert row.recommendation.settings == {"cfg": 6.0}


@pytest.mark.parametrize(
    ("reason", "sidecar_present"),
    (("ambiguous_model_inventory", False), ("recommendation_sidecar_missing", True)),
)
def test_lavender_builtin_does_not_mask_sidecar_failures(
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
    sidecar_present: bool,
) -> None:
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (None, reason),
    )
    monkeypatch.setattr(
        image_catalog_module,
        "_model_sidecar_present",
        lambda _value, **_kwargs: sidecar_present,
    )
    row = next(
        item
        for item in ImageCatalogRegistry(capabilities=None).snapshot().selections
        if item.image_model_selection_id == "ims_8fd6a065bede5adead3bbea0759ec6b3"
    )
    assert row.recommendation_available is False
    assert row.recommendation is not None
    assert row.recommendation.source_ref is None
    assert row.recommendation.revision is None
    assert row.recommendation.settings == {}


@pytest.mark.parametrize(
    "sidecar_variant",
    ("name_civitai", "stem_civitai", "name_json", "stem_json"),
)
def test_lavender_invalid_json_sidecar_blocks_builtin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sidecar_variant: str,
) -> None:
    model = tmp_path / "anima-light-lavender.safetensors"
    model.write_bytes(b"fixture")
    sidecar = {
        "name_civitai": model.with_name(model.name + ".civitai.info"),
        "stem_civitai": model.with_suffix(".civitai.info"),
        "name_json": model.with_name(model.name + ".json"),
        "stem_json": model.with_suffix(".json"),
    }[sidecar_variant]
    sidecar.write_text("{invalid", encoding="utf-8")
    monkeypatch.setattr(image_catalog_module, "configured_model_roots", lambda: (tmp_path,))
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (None, "recommendation_sidecar_missing"),
    )
    row = next(
        item
        for item in ImageCatalogRegistry(capabilities=None).snapshot().selections
        if item.image_model_selection_id == "ims_8fd6a065bede5adead3bbea0759ec6b3"
    )
    assert row.recommendation_available is False
    assert row.recommendation is not None
    assert row.recommendation.source_ref is None


def test_lavender_missing_first_model_root_does_not_block_builtin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing_root = tmp_path / "missing-root"
    model_root = tmp_path / "model-root"
    model_root.mkdir()
    (model_root / "anima-light-lavender.safetensors").write_bytes(b"fixture")
    monkeypatch.setattr(
        image_catalog_module,
        "configured_model_roots",
        lambda: (missing_root, model_root),
    )
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (None, "recommendation_sidecar_missing"),
    )
    row = next(
        item
        for item in ImageCatalogRegistry(capabilities=None).snapshot().selections
        if item.image_model_selection_id == "ims_8fd6a065bede5adead3bbea0759ec6b3"
    )
    assert row.recommendation_available is True


def test_lavender_model_root_probe_error_blocks_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        image_catalog_module,
        "configured_model_roots",
        lambda: (_ for _ in ()).throw(OSError("probe fixture")),
    )
    monkeypatch.setattr(
        image_catalog_module,
        "model_recommendation_metadata",
        lambda *_args, **_kwargs: (None, "recommendation_sidecar_missing"),
    )
    row = next(
        item
        for item in ImageCatalogRegistry(capabilities=None).snapshot().selections
        if item.image_model_selection_id == "ims_8fd6a065bede5adead3bbea0759ec6b3"
    )
    assert row.recommendation_available is False
    assert row.recommendation is not None
    assert row.recommendation.source_ref is None


def test_lavender_unreadable_sidecar_blocks_builtin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = tmp_path / "anima-light-lavender.safetensors"
    model.write_bytes(b"fixture")
    sidecar = model.with_suffix(".json")
    original_lstat = Path.lstat

    def blocked_lstat(path: Path, *args: object, **kwargs: object) -> object:
        if path == sidecar:
            raise PermissionError("sidecar probe fixture")
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(image_catalog_module, "configured_model_roots", lambda: (tmp_path,))
    monkeypatch.setattr(Path, "lstat", blocked_lstat)
    assert image_catalog_module._model_sidecar_present(model.name) is True


def test_lavender_author_pin_round_trip_keeps_audit_source_out_of_execution() -> None:
    metadata = lavender_author_recommendation_metadata(
        "anima-light-lavender.safetensors",
        selection_id="ims_8fd6a065bede5adead3bbea0759ec6b3",
    )
    assert metadata is not None
    definition = CatalogRecommendationDefinition.model_validate(
        {
            "kind": "catalog_recommendation",
            "resource_kind": "model",
            "resource_id": MODEL_ID,
            **metadata,
        }
    )
    reloaded = CatalogRecommendationDefinition.model_validate(
        definition.model_dump(mode="json")
    )
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        generation_settings={"cfg": 2},
        positive_prompt=definitions()[0]["positive_prompt"],
        negative_prompt=definitions()[0]["negative_prompt"],
        recommendations=(reloaded,),
        catalog=catalog_fixture(),
        model_settings_enabled=True,
        model_prompt_enabled=True,
    )
    assert result.actual_settings["cfg"] == 4.0
    assert result.draft_positive_prompt == definitions()[0]["positive_prompt"]
    assert result.draft_negative_prompt == definitions()[0]["negative_prompt"]
    assert result.trace[0].source_ref == metadata["source_ref"]
    execution = result.execution_payload()
    assert "source_ref" not in execution["recommendation_trace"][0]
    audit = result.audit_payload()
    assert audit["trace"][0]["source_ref"] == metadata["source_ref"]


@pytest.mark.parametrize("selection_id,filename", LAVENDER_SELECTIONS)
@pytest.mark.parametrize(
    ("settings_enabled", "prompt_enabled"),
    ((False, False), (True, False), (False, True), (True, True)),
)
def test_lavender_author_preset_round_trip_all_switches(
    selection_id: str,
    filename: str,
    settings_enabled: bool,
    prompt_enabled: bool,
) -> None:
    current_scope = recommendation_scope()
    metadata = lavender_author_recommendation_metadata(
        filename,
        selection_id=selection_id,
    )
    assert metadata is not None
    definition = CatalogRecommendationDefinition.model_validate(
        {
            "kind": "catalog_recommendation",
            "resource_kind": "model",
            "resource_id": selection_id,
            **metadata,
        }
    )
    store = InMemoryPresetStore()
    saved = store.create(
        current_scope,
        PresetCreate(
            name=f"Lavender {filename}",
            prompt={
                "positive": definitions()[0]["positive_prompt"],
                "negative": definitions()[0]["negative_prompt"],
            },
            model_id=selection_id,
            generation_settings={
                "cfg": 2.0,
                "steps": 7,
                "sampler_name": "er_sde",
                "scheduler": "sgm_uniform",
            },
            metadata={"catalog_recommendations": [definition.model_dump(mode="json")]},
        ),
    )
    reloaded = type(saved).model_validate(saved.model_dump(mode="json"))
    reloaded_definition = CatalogRecommendationDefinition.model_validate(
        reloaded.metadata["catalog_recommendations"][0]
    )
    catalog = lavender_catalog_fixture(selection_id)
    result = resolve_image_recommendations(
        model_id=selection_id,
        generation_settings={
            "cfg": 2.0,
            "steps": 7,
            "sampler_name": "er_sde",
            "scheduler": "sgm_uniform",
        },
        positive_prompt=definitions()[0]["positive_prompt"],
        negative_prompt=definitions()[0]["negative_prompt"],
        recommendations=(reloaded_definition,),
        catalog=catalog,
        model_settings_enabled=settings_enabled,
        model_prompt_enabled=prompt_enabled,
    )
    assert result.draft_positive_prompt == definitions()[0]["positive_prompt"]
    assert result.draft_negative_prompt == definitions()[0]["negative_prompt"]
    assert result.positive_prompt == result.draft_positive_prompt
    assert result.negative_prompt == result.draft_negative_prompt
    assert result.trace[0].resource_id == selection_id
    assert result.trace[0].source_ref == metadata["source_ref"]
    assert result.audit_payload()["trace"][0]["source_ref"] == metadata["source_ref"]
    execution = result.execution_payload()
    assert "source_ref" not in execution["recommendation_trace"][0]
    assert "sha256" not in json.dumps(execution)
    if settings_enabled:
        assert result.actual_settings["cfg"] == 4.0
        assert result.actual_settings["steps"] == 25
        assert result.actual_settings["sampler_name"] == "euler"
        assert any(
            item.code == "unsupported_setting" and item.key == "scheduler"
            for item in result.trace[0].ignored_settings
        )
    else:
        assert result.actual_settings["cfg"] == 2.0
        assert result.actual_settings["steps"] == 7
        assert result.actual_settings["sampler_name"] == "er_sde"
    if selection_id == LAVENDER_SELECTIONS[0][0] and not settings_enabled and not prompt_enabled:
        other_id = LAVENDER_SELECTIONS[1][0]
        other_catalog = lavender_catalog_fixture(other_id)
        combined_catalog = {
            "models": tuple(catalog["models"]) + tuple(other_catalog["models"]),
            "selections": tuple(catalog["selections"]) + tuple(other_catalog["selections"]),
        }
        with pytest.raises(RecommendationResourceMismatch):
            resolve_image_recommendations(
                model_id=other_id,
                generation_settings={"cfg": 2.0},
                recommendations=(reloaded_definition,),
                catalog=combined_catalog,
            )


@pytest.mark.parametrize(
    "source_ref",
    (
        "https://user:password@example.test/model",
        "https://example.test/model?access_token=secret",
        "https://example.test/model?apiKey=secret",
        "https://example.test/model?key=secret",
        "https://example.test/model?auth=secret",
    ),
)
def test_source_ref_rejects_credentials_and_secret_queries(source_ref: str) -> None:
    with pytest.raises(ValueError):
        resolve_image_recommendations(
            model_id=MODEL_ID,
            model_settings_enabled=True,
            recommendations=({**definitions()[0], "source_ref": source_ref},),
            catalog=catalog_fixture(),
        )


def test_preset_save_rejects_unsafe_catalog_recommendation_metadata() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    metadata = {
        "catalog_recommendations": [{
            "resource_kind": "model",
            "resource_id": MODEL_ID,
            "source_ref": "https://user:password@example.test/model",
            "revision": "model-r1",
            "settings": {"cfg": 999},
        }],
    }
    with pytest.raises(ValueError):
        InMemoryPresetStore().create(scope, PresetCreate(name="unsafe recommendation", metadata=metadata))


def test_public_source_ref_allows_explicit_https_port_and_model_version_query() -> None:
    result = resolve_image_recommendations(
        model_id=MODEL_ID,
        model_settings_enabled=True,
        recommendations=({**definitions()[0], "source_ref": "https://example.test:443/model?modelVersionId=42"},),
        catalog=catalog_fixture(),
    )
    assert result.trace[0].source_ref == "https://example.test:443/model?modelVersionId=42"


def test_recommendations_require_a_server_catalog() -> None:
    with pytest.raises(RecommendationResourceError, match="catalog"):
        resolve_image_recommendations(
            model_id=MODEL_ID,
            model_settings_enabled=True,
            recommendations=definitions()[:1],
        )


def test_normal_generation_contract_accepts_empty_free_prompt_with_recommendation_pin() -> None:
    request = ImageGenerationRequest.model_validate(
        {
            "prompt": "",
            "idempotency_key": "recommendation-normal-1",
            "recommendation_preset_refs": [{"preset_id": "pst_aaaaaaaa", "revision": 2}],
            "recommendationSwitches": {
                "model": {"settingsEnabled": True, "promptEnabled": False},
                "loras": {LORA_ONE: {"settingsEnabled": True}},
            },
        }
    )
    assert request.recommendation_preset_refs[0].preset_revision == 2
    assert request.recommendation_switches.model.settings_enabled is True


def test_asgi_resolves_a_reloaded_preset_revision_without_client_recommendation_values() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = InMemoryPresetStore()
    first = store.create(
        scope,
        PresetCreate(
            name="Recommendation fixture",
            prompt={"positive": "free draft", "negative": "avoid"},
            model_id=MODEL_ID,
            image_settings={"loras": [LORA_ONE]},
            generation_settings={"cfg": 2},
            metadata={"catalog_recommendations": list(definitions()[:2])},
        ),
    )
    second = store.patch(
        scope,
        first.preset_id,
        PresetPatch(
            metadata={
                "catalog_recommendations": [
                    {**definitions()[0], "revision": "model-r2", "settings": {"cfg": 9}},
                ]
            }
        ),
        expected_revision=1,
    )
    resolver = FakeScopeResolver(scope)

    async def auth(request):
        return await resolver.resolve(request.headers.get("authorization"))

    app = FastAPI()
    app.include_router(create_image_recommendation_router(store, catalog_fixture(), auth))
    client = TestClient(app)
    request = {
        "preset_id": first.preset_id,
        "preset_revision": 1,
        "model_settings_enabled": True,
        "model_prompt_enabled": True,
    }
    response = client.post("/api/v1/image-recommendations/resolve", json=request)
    assert response.status_code == 200, response.text
    pinned = response.json()
    assert pinned["preset"]["revision"] == 1
    assert pinned["generation_settings"]["cfg"] == 4
    assert pinned["positive_prompt"] == "free draft\nmodel overlay"
    assert "source_ref" not in pinned["execution"]["recommendation_trace"][0]
    assert pinned["audit"]["trace"][0]["source_ref"] == "https://example.test/model/recommendation"

    explicit_empty_loras = client.post(
        "/api/v1/image-recommendations/resolve",
        json={**request, "loras": []},
    )
    assert explicit_empty_loras.status_code == 200, explicit_empty_loras.text
    assert all(item["resource_kind"] == "model" for item in explicit_empty_loras.json()["trace"])

    latest = client.post(
        "/api/v1/image-recommendations/resolve",
        json={**request, "preset_revision": None},
    )
    assert latest.status_code == 200, latest.text
    assert latest.json()["preset"]["revision"] == second.revision
    assert latest.json()["generation_settings"]["cfg"] == 9

    model_recommendation = store.create(
        scope,
        PresetCreate(
            name="Model recommendation",
            model_id=MODEL_ID,
            metadata={"catalog_recommendations": [definitions()[0]]},
        ),
    )
    lora_recommendation = store.create(
        scope,
        PresetCreate(
            name="LoRA recommendation",
            metadata={"catalog_recommendations": [definitions()[1]]},
        ),
    )
    independent = client.post(
        "/api/v1/image-recommendations/resolve",
        json={
            "preset_id": first.preset_id,
            "preset_revision": 1,
            "recommendation_preset_refs": [
                {
                    "preset_id": model_recommendation.preset_id,
                    "preset_revision": 1,
                    "preset_revision_id": model_recommendation.revision_id,
                    "checksum": model_recommendation.checksum,
                },
                {"preset_id": lora_recommendation.preset_id, "preset_revision": 1},
            ],
            "model_settings_enabled": True,
            "model_prompt_enabled": True,
            "loras": [{"resource_id": LORA_ONE, "settings_enabled": True}],
        },
    )
    assert independent.status_code == 200, independent.text
    independent_payload = independent.json()
    assert independent_payload["generation_settings"]["cfg"] == 6
    assert len(independent_payload["recommendation_preset_refs"]) == 2
    assert len(independent_payload["execution"]["recommendation_preset_refs"]) == 2

    stale_numeric_pin = client.post(
        "/api/v1/image-recommendations/resolve",
        json={
            **request,
            "recommendation_preset_refs": [{
                "preset_id": model_recommendation.preset_id,
                "preset_revision": 2,
                "preset_revision_id": model_recommendation.revision_id,
                "checksum": model_recommendation.checksum,
            }],
            "model_settings_enabled": True,
        },
    )
    assert stale_numeric_pin.status_code == 409

    rejected = client.post(
        "/api/v1/image-recommendations/resolve",
        json={
            **request,
            "generation_settings": {"cfg": 99},
            "recommendations": [{"resource_id": LORA_ONE}],
        },
    )
    assert rejected.status_code == 422


def test_catalog_route_allowlists_mapping_projection() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    resolver = FakeScopeResolver(scope)

    async def auth(request):
        return await resolver.resolve(request.headers.get("authorization"))

    leaky_catalog = {
        "models": (
            {
                **catalog_fixture()["models"][0],
                "provider_model_id": "C:/private/model.safetensors",
                "_model_key": "private/model.safetensors",
                "api_token": "must-not-project",
                "recommendation": {
                    "available": True,
                    "source_ref": "https://example.test/model",
                    "settings": {"cfg": 5, "secret_token": "drop"},
                },
            },
        ),
        "selections": (),
    }
    app = FastAPI()
    app.include_router(create_image_recommendation_router(InMemoryPresetStore(), leaky_catalog, auth))
    response = TestClient(app).get("/api/v1/image-recommendations/catalog")
    assert response.status_code == 200
    body = response.json()
    serialized = json.dumps(body)
    assert "provider_model_id" not in serialized
    assert "private/model.safetensors" not in serialized
    assert "must-not-project" not in serialized
    assert "secret_token" not in serialized
