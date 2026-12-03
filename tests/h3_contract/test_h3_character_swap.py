"""Character Swap semantic preset tests."""

from __future__ import annotations

import asyncio
import pytest

from fastapi.testclient import TestClient
from apps.api.main import _assistant_model_id, _assistant_provider_id, create_app
from generation_studio.comfy import FakeComfyAdapter, comfy_lora_adapter_id, comfy_unet_model_id
from generation_studio.h3_character_swap import (
    CHARACTER_SWAP_COMPILER_MODEL_ID,
    CHARACTER_SWAP_COMPILER_PROVIDER_ID,
    CHARACTER_SWAP_DETAILED_DESCRIPTION,
    CHARACTER_SWAP_DURATION_SECONDS,
    CHARACTER_SWAP_NON_DIEGETIC_MUSIC,
    CHARACTER_SWAP_OVERALL_SOUNDSCAPE,
    CHARACTER_SWAP_PRESET_ID,
    CHARACTER_SWAP_LORA_FILENAME,
    CHARACTER_SWAP_PICTURE_SUBJECT_DESCRIPTION,
    CHARACTER_SWAP_REF2VA_MODEL_FILENAME,
    CHARACTER_SWAP_RETENTION_ANALYSIS,
    CHARACTER_SWAP_SUMMARY,
    CHARACTER_SWAP_VIDEO_SUBJECT_DESCRIPTION,
    character_swap_content_mapping,
    character_swap_prompt_request,
    character_swap_requested,
    validate_character_swap_bindings,
    validate_character_swap_content,
)
from generation_studio.domain import MembershipRole, RunStatus, ScopeContext, opaque_id
from generation_studio.h3 import H3Store, StaleJobLease
from generation_studio.llm import InMemoryPromptStore
from generation_studio.queue import InMemoryRunQueue
from tests.h3_contract.h3_graph_fixtures import h3_reference_rf2va_graph
from tests.h3_contract.test_h3_semantic_contract import _schema_errors


SWAP_NODES = ("MiniMaxH3ReferenceToVideo", "LoadImage", "LoadVideo", "GetVideoComponents")


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _swap_adapter(**kwargs) -> FakeComfyAdapter:
    """Character Swap ready adapter for capabilities tests."""
    return FakeComfyAdapter(
        lora_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        unet_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        h3_folder_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        extra_node_classes=SWAP_NODES,
        **kwargs,
    )


def _app(adapter):
    """Create test app with H3Store."""
    scope = _scope()

    async def validate_proposal(_scope: ScopeContext, request: dict) -> None:
        """Validate Character Swap bindings when preset is used."""
        if request.get("workflow_controls", {}).get("pipeline_preset_id") == CHARACTER_SWAP_PRESET_ID:
            validate_character_swap_bindings(request.get("asset_bindings", []))

    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
        workflow_validator=validate_proposal,
    )
    h3_store = H3Store(prompt_store, verified_selectors={"wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa")})
    return scope, create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store, adapter=adapter)


def _install_selectors(app, rows):
    """Mock verified selectors for testing."""
    class Core:
        async def list_verified_h3_selectors(self, scope):
            del scope
            return rows
        def __getattr__(self, name):
            return getattr(original, name)
    original = app.state.studio.core_store
    app.state.studio.core_store = Core()


def _job_request(scope: ScopeContext, guide_id: str, *, kind: str, key: str, **kwargs) -> dict:
    """Build H3 job request following e2e pattern."""
    value = {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "kind": kind,
        "natural_request": "Replace person in video with new character",
        "asset_bindings": [],
        "workflow_controls": {
            "variation": None, "strength": None, "denoise": None, "seed": None,
            "reference_strength": None, "pipeline_preset_id": None,
            "generation_model_id": None, "adapter_id": None,
            "duration_seconds": None, "adapter_strength": None, "stage_settings": [],
            "h3_upscale": {"enabled": False},
        },
        "provider_id": _assistant_provider_id("fake"),
        "model_id": _assistant_model_id("fake-v1", "fake"),
        "h3_guide_revision_id": guide_id,
        "idempotency_key": key,
    }
    value["workflow_controls"].update(kwargs)
    return value


def _video_binding() -> dict[str, str]:
    """Source video binding for Character Swap."""
    return {
        "source_type": "asset",
        "source_id": "ast_video_source",
        "source_checksum": "0" * 64,
        "media_type": "video",
        "label": "<Video 1>",
        "role": "reference",
    }


def _picture_binding() -> dict[str, str]:
    """Replacement picture binding for Character Swap."""
    return {
        "source_type": "asset",
        "source_id": "ast_picture_replacement",
        "source_checksum": "0" * 64,
        "media_type": "picture",
        "label": "<Picture 1>",
        "role": "reference",
    }


class _DelayedPromptStore(InMemoryPromptStore):
    """Hold PromptStore processing at its provider boundary for race tests."""

    def __init__(self) -> None:
        super().__init__(allow_synthetic_confirm=True)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def process_job(self, scope: ScopeContext, job_id: str, *, worker_id: str = "wrk_inmemory"):
        self.started.set()
        await self.release.wait()
        return await super().process_job(scope, job_id, worker_id=worker_id)


# Unit tests for validation functions

def test_character_swap_requested_true_with_preset_id():
    controls = {"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID}
    assert character_swap_requested(controls)


def test_character_swap_requested_false_with_different_preset():
    controls = {"pipeline_preset_id": "other_preset"}
    assert not character_swap_requested(controls)


def test_character_swap_requested_false_with_none():
    assert not character_swap_requested(None)


def test_character_swap_requested_false_with_empty_dict():
    assert not character_swap_requested({})


def test_validate_character_swap_bindings_valid():
    """Valid Character Swap bindings: exactly one <Video 1> and one <Picture 1>."""
    bindings = [_video_binding(), _picture_binding()]
    validate_character_swap_bindings(bindings)  # Should not raise


def test_validate_character_swap_bindings_missing_video():
    """Missing source video should be rejected."""
    bindings = [_picture_binding()]
    with pytest.raises(ValueError, match="exactly one Source Video.*<Video 1>"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_missing_picture():
    """Missing replacement picture should be rejected."""
    bindings = [_video_binding()]
    with pytest.raises(ValueError, match="exactly one Replacement Character.*<Picture 1>"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_wrong_video_label():
    """Wrong video label should be rejected."""
    video = _video_binding()
    video["label"] = "<Video 2>"
    bindings = [video, _picture_binding()]
    with pytest.raises(ValueError, match="exactly one Source Video.*<Video 1>"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_wrong_picture_label():
    """Wrong picture label should be rejected."""
    picture = _picture_binding()
    picture["label"] = "<Picture 2>"
    bindings = [_video_binding(), picture]
    with pytest.raises(ValueError, match="exactly one Replacement Character.*<Picture 1>"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_extra_audio():
    """Extra audio binding should be rejected."""
    audio_binding = {
        "source_type": "asset",
        "source_id": "ast_audio_extra",
        "source_checksum": "0" * 64,
        "media_type": "audio",
        "label": "<Audio 1>",
        "role": "reference",
    }
    bindings = [_video_binding(), _picture_binding(), audio_binding]
    with pytest.raises(ValueError, match="allows only.*Found extra bindings.*Audio 1"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_extra_video2():
    """Extra Video 2 should be rejected."""
    video2 = _video_binding()
    video2["label"] = "<Video 2>"
    video2["source_id"] = "ast_video2_extra"
    bindings = [_video_binding(), _picture_binding(), video2]
    with pytest.raises(ValueError, match="allows only.*Found extra bindings.*Video 2"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_extra_picture2():
    """Extra Picture 2 should be rejected."""
    picture2 = _picture_binding()
    picture2["label"] = "<Picture 2>"
    picture2["source_id"] = "ast_picture2_extra"
    bindings = [_video_binding(), _picture_binding(), picture2]
    with pytest.raises(ValueError, match="allows only.*Found extra bindings.*Picture 2"):
        validate_character_swap_bindings(bindings)


def test_validate_character_swap_bindings_unlabeled_extra():
    """Unlabeled extra binding should be rejected."""
    unlabeled = {
        "source_type": "asset",
        "source_id": "ast_unlabeled",
        "source_checksum": "0" * 64,
        "media_type": "video",
        "label": "",
        "role": "reference",
    }
    bindings = [_video_binding(), _picture_binding(), unlabeled]
    with pytest.raises(ValueError, match="allows only.*Found extra bindings.*unlabeled"):
        validate_character_swap_bindings(bindings)


def test_character_swap_prompt_assigns_scene_ownership_to_video_only():
    natural_request = "Replace the target person while preserving the source clip."
    prompt = character_swap_prompt_request(natural_request)

    assert prompt.startswith(natural_request + "\n\n")
    assert "<Video 1> is the source clip and owns visual style" in prompt
    assert "lighting, palette, environment, camera, background, composition, motion, timing" in prompt
    assert "all non-target people/objects" in prompt
    assert "<Picture 1> is the replacement character reference and owns the target person's identity" in prompt
    assert "outfit, and character design only" in prompt
    assert "<Picture 1> ... visual style" not in prompt


def test_character_swap_contract_requires_in_place_replacement_not_addition():
    """The fixed semantic mapping must describe replacement, never a new person."""

    mapping = character_swap_content_mapping()
    semantic_text = " ".join(
        [
            mapping["subject_definitions"][0]["description"],
            mapping["subject_definitions"][1]["description"],
            mapping["summary"],
            mapping["retention_analysis"],
            mapping["detailed_description"],
        ]
    )

    for phrase in (
        "in-place replacement",
        "not an addition",
        "exactly one existing target person",
        "source person count remains unchanged",
        "original target identity/appearance",
        "target's original spatial/temporal role/trajectory",
        "additional, fourth, or new person",
        "all non-target people are preserved",
    ):
        assert phrase in semantic_text

    prompt = character_swap_prompt_request("Replace the target person in the supplied source clip.")
    assert "in-place replacement, not an addition" in prompt
    assert "exactly one existing target person in <Video 1>" in prompt
    assert "source person count unchanged" in prompt
    assert "original target identity/appearance completely" in prompt
    assert "target's original spatial/temporal role/trajectory" in prompt
    assert "never introduce an additional, fourth, or new person" in prompt
    assert "preserve all non-target people" in prompt


def _valid_character_swap_content() -> dict[str, object]:
    return {
        "kind": "h3_reference",
        "section_order": [
            "subject_definitions",
            "summary",
            "retention_analysis",
            "detailed_description",
            "overall_soundscape",
            "non_diegetic_music",
        ],
        "subject_definitions": [
            {"label": "<Video 1>", "description": CHARACTER_SWAP_VIDEO_SUBJECT_DESCRIPTION},
            {"label": "<Picture 1>", "description": CHARACTER_SWAP_PICTURE_SUBJECT_DESCRIPTION},
        ],
        "summary": CHARACTER_SWAP_SUMMARY,
        "retention_analysis": CHARACTER_SWAP_RETENTION_ANALYSIS,
        "detailed_description": CHARACTER_SWAP_DETAILED_DESCRIPTION,
        "overall_soundscape": CHARACTER_SWAP_OVERALL_SOUNDSCAPE,
        "non_diegetic_music": CHARACTER_SWAP_NON_DIEGETIC_MUSIC,
    }


def test_validate_character_swap_content_accepts_server_owned_contract():
    assert validate_character_swap_content(_valid_character_swap_content()) == []


def test_validate_character_swap_content_rejects_addition_clause_change():
    """Removing the in-place/no-addition clause fails the exact fixed validator."""

    content = _valid_character_swap_content()
    content["summary"] = str(content["summary"]).replace(
        "in-place replacement, not an addition", "identity transfer", 1
    )
    errors = validate_character_swap_content(content)
    assert errors
    assert errors == [
        {
            "code": "character_swap_source_ownership",
            "field": "content",
            "message": "Character Swap content must use the server-owned source/identity contract",
        }
    ]


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("subject_definitions", [{"label": "<Video 1>", "description": "<Video 1> owns an invented scene."}, {"label": "<Picture 1>", "description": "<Picture 1> owns identity, appearance, outfit, and character design only."}]),
        ("retention_analysis", "<Video 1>: partially_preserved - preserve source\n<Picture 1>: attribute_transfer - transfer identity only"),
        ("detailed_description", "[Style] Cinematic. [Shot 1] An invented scene; the camera pushes in."),
    ],
)
def test_validate_character_swap_content_rejects_nonconforming_contract(field: str, replacement: object):
    content = _valid_character_swap_content()
    content[field] = replacement
    errors = validate_character_swap_content(content)
    assert errors
    assert all(error["code"] == "character_swap_source_ownership" for error in errors)
    assert all("invented" not in error["message"] for error in errors)


# HTTP Integration tests for capabilities

def test_author_selector_exposes_fixed_model_and_seed_without_lora():
    from generation_studio.h3_dasiwa_cmmh333 import MODEL_NAME
    from generation_studio.comfy import comfy_unet_model_id

    adapter = FakeComfyAdapter(unet_names=(MODEL_NAME, CHARACTER_SWAP_REF2VA_MODEL_FILENAME),
                               h3_folder_names=(MODEL_NAME, CHARACTER_SWAP_REF2VA_MODEL_FILENAME),
                               lora_names=(CHARACTER_SWAP_LORA_FILENAME,),
                               h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME,), extra_node_classes=SWAP_NODES)
    _, app = _app(adapter)
    _install_selectors(app, [{"workflow_selector_id": "wsl_author_aaaaaaaa", "workflow_version_id": "wfv_author_aaaaaaaa",
                              "render_profile_id": "rpf_author_aaaaaaaa", "supported_purposes": ["h3_reference"],
                              "author_graph_contract": "dasiwa_cmmh333_ref2va_v1",
                              "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []}}])
    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        assert response.status_code == 200
        selector = next(row for row in response.json()["verified_selectors"] if row["workflow_selector_id"] == "wsl_author_aaaaaaaa")
        registry = selector["control_registry"]
        assert registry["model_ids"] == [comfy_unet_model_id(MODEL_NAME)]
        assert "seed" in registry["supported_controls"]
        assert "adapter" not in registry["supported_controls"] and registry["adapter_ids"] == []

def test_character_swap_appears_in_capabilities_with_ref2va_selector():
    """Character Swap preset appears in capabilities when Ref2VA selector is available."""
    scope, app = _app(_swap_adapter())

    # Mock Ref2VA selector
    ref2va_selector = {
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        assert response.status_code == 200
        payload = response.json()
        assert _schema_errors("h3-capabilities.schema.json", payload) == []

        # Find Ref2VA selector
        selectors = payload["verified_selectors"]
        ref2va = next((s for s in selectors if s["supported_purposes"] == ["h3_reference"]), None)
        assert ref2va is not None

        # Character Swap should be in pipeline_preset_ids and semantic_presets
        assert CHARACTER_SWAP_PRESET_ID in ref2va["control_registry"]["pipeline_preset_ids"]
        semantic_presets = ref2va["control_registry"]["semantic_presets"]
        swap_preset = next((p for p in semantic_presets if p["id"] == CHARACTER_SWAP_PRESET_ID), None)
        assert swap_preset is not None
        assert swap_preset["kind"] == "character_swap"
        assert swap_preset["adapter_id"] == comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME)
        assert swap_preset["generation_model_id"] == comfy_unet_model_id(CHARACTER_SWAP_REF2VA_MODEL_FILENAME)
        assert swap_preset["default_strength"] == 1.0
        assert swap_preset["recommended_duration_seconds"] == CHARACTER_SWAP_DURATION_SECONDS
        assert swap_preset["source_audio_preserved"] is False


def test_character_swap_unavailable_on_h3_base_selectors():
    """Character Swap unavailable on h3_base selectors."""
    scope, app = _app(_swap_adapter())

    # Mock h3_base selector (not h3_reference)
    base_selector = {
        "workflow_selector_id": "wsl_bbbbbbbbbbbb",
        "workflow_version_id": "wfv_bbbbbbbbbbbb",
        "render_profile_id": "rpf_bbbbbbbbbbbb",
        "supported_purposes": ["h3_base"],  # Not h3_reference
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [base_selector])

    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        payload = response.json()

        # Character Swap should NOT be advertised on h3_base
        selectors = payload["verified_selectors"]
        base = next((s for s in selectors if s["supported_purposes"] == ["h3_base"]), None)
        assert base is not None
        assert CHARACTER_SWAP_PRESET_ID not in base["control_registry"]["pipeline_preset_ids"]
        semantic_presets = base["control_registry"].get("semantic_presets", [])
        assert not any(p.get("id") == CHARACTER_SWAP_PRESET_ID for p in semantic_presets)


def test_character_swap_stale_h3_base_i2va_registry_preset_is_removed():
    """A stale I2VA registry entry must not expose Character Swap on h3_base."""
    scope, app = _app(_swap_adapter())

    stale_i2va_selector = {
        "workflow_selector_id": "wsl_i2va_stale",
        "workflow_version_id": "wfv_i2va_stale",
        "render_profile_id": "rpf_i2va_stale",
        "label": "Verified H3 I2VA (stale Character Swap registry)",
        "mode": "I2VA",
        "supported_purposes": ["h3_base"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {
            "supported_controls": ["pipeline_preset"],
            "pipeline_preset_ids": [CHARACTER_SWAP_PRESET_ID, "ppl_h3_other_v1"],
            "model_ids": [],
            "adapter_ids": [],
            "stage_controls": [],
        },
        "verification": "verified",
        "enabled": True,
    }
    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va_stale-check",
        "workflow_version_id": "wfv_ref2va_stale-check",
        "render_profile_id": "rpf_ref2va_stale-check",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {
            "supported_controls": [],
            "pipeline_preset_ids": [],
            "model_ids": [],
            "adapter_ids": [],
            "stage_controls": [],
        },
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [stale_i2va_selector, ref2va_selector])

    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        assert response.status_code == 200
        by_id = {selector["workflow_selector_id"]: selector for selector in response.json()["verified_selectors"]}

    stale_registry = by_id["wsl_i2va_stale"]["control_registry"]
    assert CHARACTER_SWAP_PRESET_ID not in stale_registry["pipeline_preset_ids"]
    assert "ppl_h3_other_v1" in stale_registry["pipeline_preset_ids"]
    assert not any(item.get("id") == CHARACTER_SWAP_PRESET_ID for item in stale_registry.get("semantic_presets", []))

    ref2va_registry = by_id["wsl_ref2va_stale-check"]["control_registry"]
    assert CHARACTER_SWAP_PRESET_ID in ref2va_registry["pipeline_preset_ids"]
    assert "native_graph_contract" not in by_id["wsl_i2va_stale"]
    assert "native_graph_contract" not in by_id["wsl_ref2va_stale-check"]


def test_character_swap_unavailable_when_lora_missing():
    """Character Swap unavailable when required LoRA is missing."""
    # Adapter without Character Swap LoRA
    adapter = FakeComfyAdapter(
        lora_names=("other_h3.safetensors",),
        h3_lora_folder_names=("other_h3.safetensors",),
        unet_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        h3_folder_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        extra_node_classes=SWAP_NODES,
    )

    scope, app = _app(adapter)

    ref2va_selector = {
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        payload = response.json()

        # Character Swap should NOT be advertised when LoRA missing
        selectors = payload["verified_selectors"]
        ref2va = next(s for s in selectors if s["supported_purposes"] == ["h3_reference"])
        assert CHARACTER_SWAP_PRESET_ID not in ref2va["control_registry"]["pipeline_preset_ids"]


def test_character_swap_unavailable_when_ref2va_model_missing():
    """Character Swap unavailable when required Ref2VA model is missing."""
    # Adapter without Character Swap Ref2VA model
    adapter = FakeComfyAdapter(
        lora_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        unet_names=("minimax_h3_fl2va_pruned_int8_convrot.safetensors",), # Different model
        h3_folder_names=("minimax_h3_fl2va_pruned_int8_convrot.safetensors",),
        extra_node_classes=SWAP_NODES,
    )

    scope, app = _app(adapter)
    ref2va_selector = {
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        payload = response.json()

        selectors = payload["verified_selectors"]
        ref2va = next(s for s in selectors if s["supported_purposes"] == ["h3_reference"])
        assert CHARACTER_SWAP_PRESET_ID not in ref2va["control_registry"]["pipeline_preset_ids"]


def test_character_swap_unavailable_when_nodes_missing():
    """Character Swap unavailable when required node classes are missing."""
    # Adapter without required node classes
    adapter = FakeComfyAdapter(
        lora_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        unet_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        h3_folder_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        # Missing MiniMaxH3ReferenceToVideo, LoadImage, LoadVideo, GetVideoComponents
    )

    scope, app = _app(adapter)
    ref2va_selector = {
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        payload = response.json()

        selectors = payload["verified_selectors"]
        ref2va = next(s for s in selectors if s["supported_purposes"] == ["h3_reference"])
        assert CHARACTER_SWAP_PRESET_ID not in ref2va["control_registry"]["pipeline_preset_ids"]


# HTTP Job tests

def test_character_swap_job_happy_pin():
    """Happy path: valid video+picture, swap adapter, Ref2VA selector, omit adapter_id/strength/duration/generation_model_id → 202."""
    scope, app = _app(_swap_adapter())

    # Install both verified native Ref2VA selector and h3_base selector
    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    h3_base_selector = {
        "workflow_selector_id": "wsl_base",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_base"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector, h3_base_selector])

    # Register assets AFTER _install_selectors so __getattr__ forwards
    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        # Get reference guide
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-happy")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 202, f"Expected 202, got {response.status_code}: {response.text}"

        # Assert workflow_controls defaults are populated
        job = response.json()
        controls = job["workflow_controls"]
        assert controls["pipeline_preset_id"] == CHARACTER_SWAP_PRESET_ID
        assert controls["adapter_id"] == comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME)
        assert controls["generation_model_id"] == comfy_unet_model_id(CHARACTER_SWAP_REF2VA_MODEL_FILENAME)
        assert controls["adapter_strength"] == 1.0
        assert controls["duration_seconds"] == CHARACTER_SWAP_DURATION_SECONDS


def test_character_swap_job_missing_source_video():
    """Missing Source Video → 422, message mentions Source Video / Video 1."""
    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-missing-video")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_missing_replacement_picture():
    """Missing Replacement Picture → 422."""
    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-missing-picture")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_wrong_labels():
    """Wrong labels Video 2 / Picture 2 → 422."""
    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-wrong-labels")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 2>",  # Wrong label
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 2>",  # Wrong label
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_extra_audio_slot():
    """Extra audio slot → 422."""
    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    # Register video, picture, and audio assets
    for asset_id, kind, mime_type, checksum in [
        ("ast_aaaaaaaaaaaa", "video", "video/mp4", "0" * 64),
        ("ast_bbbbbbbbbbbb", "image", "image/png", "1" * 64),
        ("ast_cccccccccccc", "audio", "audio/wav", "2" * 64),
    ]:
        app.state.studio.core_store.register_asset({
            "schema_version": "1.0", "asset_id": asset_id,
            "workspace_id": scope.workspace_id, "project_id": scope.project_id,
            "kind": kind, "mime_type": mime_type, "checksum": checksum, "byte_size": 500,
            "storage_key": f"objects/sha256/00/{checksum[:4]}", "state": "ready",
            "provenance": {"checksum": {"value": checksum, "provenance": "exact"}},
            "created_at": "2026-08-08T00:00:00Z",
        })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-extra-audio")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_cccccccccccc",
                "source_checksum": "2" * 64,
                "media_type": "audio",
                "label": "<Audio 1>",  # Extra audio binding
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_character_swap_lora_missing():
    """Character Swap LoRA missing from inventory → 409."""
    # Adapter without Character Swap LoRA
    adapter = FakeComfyAdapter(
        lora_names=("other_h3.safetensors",),  # Missing CHARACTER_SWAP_LORA_FILENAME
        h3_lora_folder_names=("other_h3.safetensors",),
        unet_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        h3_folder_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        extra_node_classes=SWAP_NODES,
    )

    scope, app = _app(adapter)

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    # Register assets
    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-lora-missing")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 409


def test_character_swap_job_exact_lora_substitution():
    """Exact LoRA substitution: inventory has CHARACTER_SWAP_LORA_FILENAME AND other_h3.safetensors; request adapter_id of other_h3 while preset is Character Swap → 422."""
    scope, app = _app(_swap_adapter())  # Has both LoRAs

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    # Register assets
    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-wrong-lora")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id("other_h3.safetensors")  # Wrong LoRA for Character Swap
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_stale_adapter():
    """Stale adapter: adapter_id=comfy_lora_adapter_id("gone.safetensors") → 422."""
    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    # Register assets
    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-stale-adapter")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id("gone.safetensors")  # Stale/non-existent LoRA
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_outside_h3_inventory():
    """Outside H3 inventory: include wan_only_lora.safetensors in lora_names but NOT h3_lora_folder_names; pass that adapter_id with Character Swap preset → 422."""
    # Adapter with wan_only_lora.safetensors in general inventory but not H3 inventory
    adapter = FakeComfyAdapter(
        lora_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors", "wan_only_lora.safetensors"),
        h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),  # wan_only_lora NOT in H3 inventory
        unet_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        h3_folder_names=(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        extra_node_classes=SWAP_NODES,
    )

    scope, app = _app(adapter)

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    # Register assets
    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key="swap-outside-h3")
        request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
        request["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id("wan_only_lora.safetensors")  # Not in H3 inventory
        request["asset_bindings"] = [
            {
                "source_type": "asset",
                "source_id": "ast_aaaaaaaaaaaa",
                "source_checksum": "0" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": "ast_bbbbbbbbbbbb",
                "source_checksum": "1" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ]

        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_character_swap_job_strength_boundaries():
    """Strength 0 and 2 accepted (202) when adapter_id is the exact Character Swap LoRA id. Strength 2.01 and -0.01 → 422."""
    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_ref2va",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    # Register assets
    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "video", "mime_type": "video/mp4", "checksum": "0" * 64, "byte_size": 1000,
        "storage_key": "objects/sha256/00/0000", "state": "ready",
        "provenance": {"checksum": {"value": "0" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    app.state.studio.core_store.register_asset({
        "schema_version": "1.0", "asset_id": "ast_bbbbbbbbbbbb",
        "workspace_id": scope.workspace_id, "project_id": scope.project_id,
        "kind": "image", "mime_type": "image/png", "checksum": "1" * 64, "byte_size": 500,
        "storage_key": "objects/sha256/11/1111", "state": "ready",
        "provenance": {"checksum": {"value": "1" * 64, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    })

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")

        # Test valid strengths (0.0, 2.0)
        for strength in [0.0, 2.0]:
            request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key=f"swap-strength-{strength}")
            request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
            request["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME)  # Exact Character Swap LoRA
            request["workflow_controls"]["adapter_strength"] = strength
            request["asset_bindings"] = [
                {
                    "source_type": "asset",
                    "source_id": "ast_aaaaaaaaaaaa",
                    "source_checksum": "0" * 64,
                    "media_type": "video",
                    "label": "<Video 1>",
                    "role": "reference",
                },
                {
                    "source_type": "asset",
                    "source_id": "ast_bbbbbbbbbbbb",
                    "source_checksum": "1" * 64,
                    "media_type": "picture",
                    "label": "<Picture 1>",
                    "role": "reference",
                }
            ]

            response = client.post("/api/v1/h3/jobs", json=request)
            assert response.status_code == 202, f"Strength {strength} should be accepted"

        # Test invalid strengths (2.01, -0.01)
        for strength in [2.01, -0.01]:
            request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_reference", key=f"swap-bad-strength-{strength}")
            request["workflow_controls"]["pipeline_preset_id"] = CHARACTER_SWAP_PRESET_ID
            request["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME)
            request["workflow_controls"]["adapter_strength"] = strength
            request["asset_bindings"] = [
                {
                    "source_type": "asset",
                    "source_id": "ast_aaaaaaaaaaaa",
                    "source_checksum": "0" * 64,
                    "media_type": "video",
                    "label": "<Video 1>",
                    "role": "reference",
                },
                {
                    "source_type": "asset",
                    "source_id": "ast_bbbbbbbbbbbb",
                    "source_checksum": "1" * 64,
                    "media_type": "picture",
                    "label": "<Picture 1>",
                    "role": "reference",
                }
            ]

            response = client.post("/api/v1/h3/jobs", json=request)
            assert response.status_code == 422, f"Strength {strength} should be rejected"


# Schema validation tests

def test_h3_capabilities_schema_validates_envelopes():
    """Schema test validates FULL envelopes via _schema_errors."""
    import copy

    scope, app = _app(_swap_adapter())

    ref2va_selector = {
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
        "supported_purposes": ["h3_reference"],
        "native_graph_contract": "generation_studio.h3.native.v1",
        "control_registry": {"supported_controls": [], "pipeline_preset_ids": [], "model_ids": [], "adapter_ids": [], "stage_controls": []},
        "verification": "verified",
        "enabled": True,
    }

    _install_selectors(app, [ref2va_selector])

    with TestClient(app) as client:
        # Get live capabilities payload
        response = client.get("/api/v1/h3/capabilities")
        assert response.status_code == 200
        live_payload = response.json()

        # Test 1: Omit semantic_presets key on control_registry (still valid)
        payload_omitted = copy.deepcopy(live_payload)
        for selector in payload_omitted["verified_selectors"]:
            if "semantic_presets" in selector["control_registry"]:
                del selector["control_registry"]["semantic_presets"]

        errors = _schema_errors("h3-capabilities.schema.json", payload_omitted)
        assert errors == [], f"Omitting semantic_presets should be valid: {errors}"

        # Test 2: Empty array (valid)
        payload_empty = copy.deepcopy(live_payload)
        for selector in payload_empty["verified_selectors"]:
            selector["control_registry"]["semantic_presets"] = []

        errors = _schema_errors("h3-capabilities.schema.json", payload_empty)
        assert errors == [], f"Empty semantic_presets array should be valid: {errors}"

        # Test 3: Valid object with required pattern
        payload_valid_object = copy.deepcopy(live_payload)

        # Construct full envelope with valid semantic preset
        valid_semantic_preset = {
            "id": "ppl_character_swap",  # Pattern: ppl_
            "kind": "character_swap",
            "label": "Character Swap",
            "adapter_id": "wad_aaaaaaaaaaaa",  # Pattern: wad_
            "generation_model_id": "gmd_aaaaaaaaaaaa",  # Pattern: gmd_ (NOT mod_)
            "default_strength": 1.0,
            "recommended_duration_seconds": CHARACTER_SWAP_DURATION_SECONDS,
            "source_audio_preserved": False,
        }

        for selector in payload_valid_object["verified_selectors"]:
            if selector["supported_purposes"] == ["h3_reference"]:
                selector["control_registry"]["semantic_presets"] = [valid_semantic_preset]
            else:
                selector["control_registry"]["semantic_presets"] = []

        errors = _schema_errors("h3-capabilities.schema.json", payload_valid_object)
        assert errors == [], f"Valid semantic preset object should be valid: {errors}"


@pytest.mark.asyncio
async def test_extend_run_rejects_character_swap_parent_for_extend_and_reference() -> None:
    """Character Swap output cannot be re-entered through either lineage action."""

    scope = _scope()
    queue = InMemoryRunQueue()

    async def selector_resolver(_scope: ScopeContext, selector_id: str):
        if selector_id == "wsl_reference":
            return ("wfv_reference", "rpf_reference", h3_reference_rf2va_graph())
        return None

    store = H3Store(
        InMemoryPromptStore(allow_synthetic_confirm=True),
        verified_selectors={"wsl_reference": ("wfv_reference", "rpf_reference")},
        selector_resolver=selector_resolver,
        run_store=queue,
    )
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_reference",
            "output_kind": "video",
            "provider_id": "fake",
            "model_id": "fake-v1",
            "h3_application_id": opaque_id("h3a"),
            "h3_revision_id": opaque_id("h3r"),
            "h3_plan_id": opaque_id("h3p"),
            "workflow_controls": {"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        },
        idempotency_key="character-swap-parent",
    )
    run = queue._runs[created.run.run_id]
    run.transition(RunStatus.CLAIMED)
    run.transition(RunStatus.RUNNING)
    run.output_kind = "video"
    run.output_version_id = opaque_id("outv")
    run.output_asset_ids = (opaque_id("ast"),)
    run.transition(RunStatus.OUTPUT_PENDING)
    run.transition(RunStatus.SUCCEEDED)

    for index, as_reference in enumerate((False, True), start=1):
        with pytest.raises(ValueError, match="Character Swap output cannot be extended or used as a reference"):
            await store.extend_run(
                scope,
                run.run_id,
                workflow_selector_id="wsl_reference",
                idempotency_key=f"character-swap-extend-{index}",
                as_reference=as_reference,
            )


@pytest.mark.asyncio
async def test_apply_revision_keeps_regular_pipeline_preset_in_core_named_inputs() -> None:
    """Only the server-owned Character Swap preset is omitted from named_inputs."""

    scope = _scope()
    workflow_id = "wfv_pipeline_aaaaaaaa"
    profile_id = "rpf_pipeline_aaaaaaaa"
    selector_id = "wsl_pipeline_aaaaaaaa"
    regular_preset_id = "ppl_h3_reference_v1"
    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={workflow_id},
        verified_profile_ids={profile_id},
        workflow_named_inputs={"prompt": "string", "pipeline_preset_id": "string"},
    )
    store = H3Store(prompt_store, verified_selectors={selector_id: (workflow_id, profile_id)})

    job = await store.create_job(
        scope,
        natural_request="Create a safe cinematic bakery scene.",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        workflow_controls={"pipeline_preset_id": regular_preset_id},
        idempotency_key="regular-preset-job",
    )
    await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    plan = await store.get_plan(scope, job.plan_id or "")
    preview = await store.preview(scope, plan.plan_id, idempotency_key="regular-preset-preview")
    await store.validate_preview(
        scope,
        preview.preview_id,
        idempotency_key="regular-preset-validation",
        expected_plan_checksum=plan.plan_checksum,
    )
    revision = await store.get_revision(scope, plan.current_revision_id or "")
    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id=selector_id,
        idempotency_key="regular-preset-apply",
    )

    proposal = prompt_store.proposals[application.workflow_proposal_id or ""]
    assert proposal.named_inputs["pipeline_preset_id"] == regular_preset_id
    assert application.workflow_controls.pipeline_preset_id == regular_preset_id


@pytest.mark.asyncio
async def test_character_swap_plan_edit_inherits_bindings_before_validation() -> None:
    """Omitted edit bindings reuse the immutable Character Swap source slots."""

    scope = _scope()
    store = H3Store(InMemoryPromptStore(allow_synthetic_confirm=True))
    controls = {"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID}
    initial = await store.create_job(
        scope,
        natural_request="Replace the person in the source video.",
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        asset_bindings=[_video_binding(), _picture_binding()],
        workflow_controls=controls,
        idempotency_key="character-swap-plan",
    )
    prompt_job = store.prompt_store.jobs[initial.prompt_generation_job_id]
    assert prompt_job.request.h3_character_swap is True
    assert prompt_job.request.context_asset_ids == (
        "ast_video_source",
        "ast_picture_replacement",
    )
    plan = await store.get_plan(scope, initial.plan_id or "")

    edited = await store.create_job(
        scope,
        natural_request="Replace the person in the source video.",
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        workflow_controls=controls,
        current_plan_id=plan.plan_id,
        edit_instruction_ja="人物の表情だけを調整する。",
        expected_plan_checksum=plan.plan_checksum,
        idempotency_key="character-swap-edit",
    )

    assert edited.plan_id == plan.plan_id
    assert store.plans[plan.plan_id].asset_bindings == plan.asset_bindings


@pytest.mark.asyncio
async def test_character_swap_fixed_content_is_gated_at_process_preview_and_revision() -> None:
    """Provider/browser content must remain the exact server-owned envelope."""

    scope = _scope()
    store = H3Store(InMemoryPromptStore(allow_synthetic_confirm=True))
    job = await store.create_job(
        scope,
        natural_request="Replace the person in the source video.",
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        asset_bindings=[_video_binding(), _picture_binding()],
        workflow_controls={"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        idempotency_key="character-swap-fixed-content",
    )
    processed = await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    assert processed.status == "succeeded"
    prompt_job = await store.prompt_store.get_job(scope, job.prompt_generation_job_id or "")
    assert prompt_job.provider_generation_id is None
    plan = await store.get_plan(scope, job.plan_id or "")
    assert plan.content is not None
    assert validate_character_swap_content(plan.content) == []
    revision = await store.get_revision(scope, plan.current_revision_id or "")
    assert revision.provider_id == CHARACTER_SWAP_COMPILER_PROVIDER_ID
    assert revision.model_id == CHARACTER_SWAP_COMPILER_MODEL_ID

    preview = await store.preview(scope, plan.plan_id, idempotency_key="character-swap-fixed-preview")
    invented = _valid_character_swap_content()
    invented["detailed_description"] += " An invented outdoor brick-wall scene appears."
    invalid = await store.validate_preview(
        scope,
        preview.preview_id,
        idempotency_key="character-swap-invented-validation",
        content=invented,
        expected_plan_checksum=plan.plan_checksum,
    )
    assert not invalid.valid
    assert invalid.errors and invalid.errors[0].code == "character_swap_source_ownership"
    assert (await store.get_plan(scope, plan.plan_id)).content == plan.content

    with pytest.raises(ValueError, match="character_swap_source_ownership"):
        await store.create_revision(
            scope,
            plan.plan_id,
            invented,
            idempotency_key="character-swap-invented-revision",
            expected_plan_checksum=plan.plan_checksum,
            preview_id=preview.preview_id,
        )


@pytest.mark.asyncio
async def test_character_swap_preview_rejects_tampered_plan_ownership_content() -> None:
    """The preview boundary rechecks controls even if a local projection was tampered."""

    scope = _scope()
    store = H3Store(InMemoryPromptStore(allow_synthetic_confirm=True))
    job = await store.create_job(
        scope,
        natural_request="Replace the person in the source video.",
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        asset_bindings=[_video_binding(), _picture_binding()],
        workflow_controls={"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        idempotency_key="character-swap-tamper-content",
    )
    await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    plan = await store.get_plan(scope, job.plan_id or "")
    assert plan.content is not None
    contradictory = _valid_character_swap_content()
    contradictory["subject_definitions"][1]["description"] = (
        contradictory["subject_definitions"][1]["description"]
        + " Picture 1 owns the source visual style and camera."
    )
    store.plans[plan.plan_id] = plan.model_copy(update={"content": contradictory})

    with pytest.raises(ValueError, match="character_swap_source_ownership"):
        await store.preview(scope, plan.plan_id, idempotency_key="character-swap-tamper-preview")


@pytest.mark.asyncio
async def test_character_swap_cancel_during_delayed_prompt_processing_is_fenced() -> None:
    """A delayed Character Swap provider cannot create a revision after cancel."""

    scope = _scope()
    prompt_store = _DelayedPromptStore()
    store = H3Store(prompt_store)
    job = await store.create_job(
        scope,
        natural_request="Replace the person in the supplied source video.",
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        asset_bindings=[_video_binding(), _picture_binding()],
        workflow_controls={"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        idempotency_key="character-swap-cancel-race",
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    processing = asyncio.create_task(store.process_job(worker_scope, job.job_id))
    await asyncio.wait_for(prompt_store.started.wait(), timeout=1)

    cancelled = await store.cancel_job(scope, job.job_id)
    assert cancelled.status == "cancelled"
    prompt_store.release.set()
    processed = await processing

    assert processed.status == "cancelled"
    assert not store.revisions
    plan = await store.get_plan(scope, job.plan_id or "")
    assert plan.current_revision_id is None
    assert plan.content is None


@pytest.mark.asyncio
async def test_generic_h3_cancel_during_delayed_prompt_processing_is_fenced() -> None:
    """The same fence applies to ordinary H3 jobs, not only Character Swap."""

    scope = _scope()
    prompt_store = _DelayedPromptStore()
    store = H3Store(prompt_store)
    job = await store.create_job(
        scope,
        natural_request="Create a cinematic bakery scene.",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="generic-h3-cancel-race",
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    processing = asyncio.create_task(store.process_job(worker_scope, job.job_id))
    await asyncio.wait_for(prompt_store.started.wait(), timeout=1)

    cancelled = await store.cancel_job(scope, job.job_id)
    assert cancelled.status == "cancelled"
    prompt_store.release.set()
    processed = await processing

    assert processed.status == "cancelled"
    assert not store.revisions
    plan = await store.get_plan(scope, job.plan_id or "")
    assert plan.current_revision_id is None
    assert plan.content is None


@pytest.mark.asyncio
async def test_h3_heartbeat_rechecks_cancelled_fence_and_never_resurrects_snapshot() -> None:
    """A heartbeat after cancellation cannot write its pre-cancel lease snapshot."""

    scope = _scope()
    store = H3Store(InMemoryPromptStore(allow_synthetic_confirm=True))
    queued = await store.create_job(
        scope,
        natural_request="Create a cinematic bakery scene.",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="heartbeat-stale-snapshot",
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    running, fencing_token = await store._claim_job_for_processing(
        worker_scope,
        queued.job_id,
        worker_id="wrk_h3_heartbeat_01",
    )
    assert running.status == "running"
    assert fencing_token is not None

    cancelled = await store.cancel_job(scope, queued.job_id)
    assert cancelled.status == "cancelled"
    assert cancelled.cancel_requested is True
    assert cancelled.fencing_token == fencing_token + 1

    with pytest.raises(StaleJobLease, match="stale"):
        await store.heartbeat_job(
            worker_scope,
            queued.job_id,
            worker_id="wrk_h3_heartbeat_01",
            fencing_token=fencing_token,
        )

    latest = await store.get_job(scope, queued.job_id)
    assert latest.status == "cancelled"
    assert latest.cancel_requested is True
    assert latest.fencing_token == cancelled.fencing_token
    assert latest.lease_owner is None
    assert latest.lease_expires_at is None
