from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from generation_studio.body_repair import (
    ANIMA_INPAINT_PATCH_FILENAME,
    ANIMA_STRUCTURE_PATCH_FILENAME,
    SAM31_CHECKPOINT,
    SAM3D_INT8_MODEL,
    inspect_body_repair_capability,
)
from generation_studio.comfy import ComfyCapabilities
from generation_studio.comfy import (
    ComfyModelPatchAttestation,
    comfy_model_patch_attestation,
)


SAM3D_NODES = (
    "SAM3DBody_Loader",
    "SAM3DBody_Predict",
    "SAM3DBody_Render",
)
SAM31_NODES = (
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "LoadImage",
    "SAM3_Detect",
    "MaskToImage",
    "ImageToMask",
    "SAM3_VideoTrack",
    "SaveImage",
)
INPAINT_NODES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "VAEEncode",
    "SetLatentNoiseMask",
    "ImageCompositeMasked",
    "KSampler",
    "VAEDecode",
    "ModelPatchLoader",
    "AnimaLLLiteApply",
)


VALID_ANIMA_INPAINT_ATTESTATION = ComfyModelPatchAttestation(
    model_patch_name=ANIMA_INPAINT_PATCH_FILENAME,
    sha256="0f434b2ec4d636be2bb3344c3426e6cc65e27223f3e9a5acfdef7bf064194384",
    cond_in_channels=4,
    inpaint_masked_input=True,
)


def _inspect(
    capabilities: ComfyCapabilities,
    *,
    sam3d_model_id: str | None,
    anima_inpaint_selection_ready: bool,
    inpaint_patch_attestation: ComfyModelPatchAttestation | None = VALID_ANIMA_INPAINT_ATTESTATION,
):
    return inspect_body_repair_capability(
        capabilities,
        sam3d_model_id=sam3d_model_id,
        anima_inpaint_selection_ready=anima_inpaint_selection_ready,
        inpaint_patch_attestation=inpaint_patch_attestation,
    )


def _model_patch_root(tmp_path: Path, filename: str) -> tuple[Path, Path]:
    root = tmp_path / "portable"
    model_dir = root / "ComfyUI" / "models" / "model_patches"
    model_dir.mkdir(parents=True)
    (root / "ComfyUI" / "folder_paths.py").write_text("# test root\n", encoding="utf-8")
    path = model_dir / filename
    path.write_bytes(b"test patch header")
    return root, path


def test_official_lllite_metadata_is_attested(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import generation_studio.comfy as comfy_module

    root, _path = _model_patch_root(tmp_path, ANIMA_INPAINT_PATCH_FILENAME)
    monkeypatch.setattr(
        comfy_module,
        "_read_safetensors_metadata",
        lambda _candidate: {
            "lllite.cond_in_channels": "4",
            "lllite.inpaint_masked_input": "true",
        },
    )
    comfy_module._MODEL_PATCH_ATTESTATION_CACHE.clear()

    attestation = comfy_model_patch_attestation(
        _capabilities(),
        ANIMA_INPAINT_PATCH_FILENAME,
        environ={"GENERATION_STUDIO_COMFY_ROOT": str(root)},
    )
    assert attestation is not None
    assert attestation.cond_in_channels == 4
    assert attestation.inpaint_masked_input is True


def test_anytest_lllite_metadata_is_not_inpaint_capability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import generation_studio.comfy as comfy_module

    from generation_studio.body_repair import _verified_anima_inpaint_patch

    root, _path = _model_patch_root(tmp_path, ANIMA_STRUCTURE_PATCH_FILENAME)
    monkeypatch.setattr(
        comfy_module,
        "_read_safetensors_metadata",
        lambda _candidate: {
            "lllite.cond_in_channels": "3",
            "lllite.inpaint_masked_input": "false",
        },
    )
    comfy_module._MODEL_PATCH_ATTESTATION_CACHE.clear()

    attestation = comfy_model_patch_attestation(
        _capabilities(inpaint_patch=ANIMA_STRUCTURE_PATCH_FILENAME),
        ANIMA_STRUCTURE_PATCH_FILENAME,
        environ={"GENERATION_STUDIO_COMFY_ROOT": str(root)},
    )
    assert attestation is not None
    assert attestation.cond_in_channels == 3
    assert attestation.inpaint_masked_input is False
    assert _verified_anima_inpaint_patch(attestation) is False


def test_conflicting_prefixed_and_legacy_patch_metadata_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import generation_studio.comfy as comfy_module

    root, _path = _model_patch_root(tmp_path, ANIMA_INPAINT_PATCH_FILENAME)
    monkeypatch.setattr(
        comfy_module,
        "_read_safetensors_metadata",
        lambda _candidate: {
            "cond_in_channels": "4",
            "lllite.cond_in_channels": "3",
            "inpaint_masked_input": "true",
            "lllite.inpaint_masked_input": "true",
        },
    )
    comfy_module._MODEL_PATCH_ATTESTATION_CACHE.clear()

    assert (
        comfy_model_patch_attestation(
            _capabilities(),
            ANIMA_INPAINT_PATCH_FILENAME,
            environ={"GENERATION_STUDIO_COMFY_ROOT": str(root)},
        )
        is None
    )


def _capabilities(
    *,
    available: bool = True,
    sam31_checkpoint: str = SAM31_CHECKPOINT,
    sam3d_model: str = SAM3D_INT8_MODEL,
    inpaint_patch: str = ANIMA_INPAINT_PATCH_FILENAME,
    structure_patch: str = ANIMA_STRUCTURE_PATCH_FILENAME,
) -> ComfyCapabilities:
    classes = tuple(dict.fromkeys((*SAM31_NODES, *SAM3D_NODES, *INPAINT_NODES)))
    return ComfyCapabilities(
        server_version="test",
        object_info_hash="test-object-info",
        node_classes=classes,
        available=available,
        node_input_enums={
            "CheckpointLoaderSimple": {"ckpt_name": (sam31_checkpoint,)},
            "SAM3DBody_Loader": {"model_file": (sam3d_model,)},
            "ModelPatchLoader": {
                "name": (inpaint_patch, structure_patch),
            },
        },
    )


def test_complete_body_repair_capability_is_enabled() -> None:
    result = _inspect(
        _capabilities(),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
    )

    assert result.enabled is True
    assert result.sam31_ready is True
    assert result.sam3d_ready is True
    assert result.anima_inpaint_ready is True
    assert result.structure_guide_ready is True
    assert result.sam3d_model_id == SAM3D_INT8_MODEL
    assert result.issues == ()


def test_missing_image_composite_fails_closed_for_anima_inpaint() -> None:
    capabilities = _capabilities()
    capabilities = replace(
        capabilities,
        node_classes=tuple(
            item
            for item in capabilities.node_classes
            if item != "ImageCompositeMasked"
        ),
    )

    result = _inspect(
        capabilities,
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
    )

    assert result.enabled is False
    assert result.anima_inpaint_ready is False
    assert any(
        issue.code == "anima_inpaint_unavailable"
        for issue in result.issues
    )


def test_missing_sam31_fails_closed() -> None:
    capabilities = _capabilities()
    capabilities = replace(
        capabilities,
        node_classes=tuple(
            item for item in capabilities.node_classes if item != "SAM3_Detect"
        ),
    )

    result = _inspect(
        capabilities,
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
    )

    assert result.enabled is False
    assert result.sam31_ready is False
    assert any(issue.code == "sam31_unavailable" for issue in result.issues)


def test_missing_sam3d_model_fails_closed() -> None:
    result = _inspect(
        _capabilities(),
        sam3d_model_id=None,
        anima_inpaint_selection_ready=True,
    )

    assert result.enabled is False
    assert result.sam3d_ready is False
    assert result.sam3d_model_id is None
    assert any(issue.code == "sam3d_unavailable" for issue in result.issues)


def test_missing_inpainting_patch_fails_closed() -> None:
    result = _inspect(
        _capabilities(inpaint_patch="anima-lllite-inpainting-v1.safetensors"),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
        inpaint_patch_attestation=replace(
            VALID_ANIMA_INPAINT_ATTESTATION,
            model_patch_name="anima-lllite-inpainting-v1.safetensors",
        ),
    )

    assert result.enabled is False
    assert result.anima_inpaint_ready is False
    assert any(issue.code == "anima_inpaint_unavailable" for issue in result.issues)


def test_anytest_missing_disables_only_optional_structure_guide() -> None:
    result = _inspect(
        _capabilities(structure_patch="anima-lllite-other.safetensors"),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
    )

    assert result.enabled is True
    assert result.structure_guide_ready is False
    assert result.issues == ()


def test_unset_sam3d_environment_value_is_fail_closed() -> None:
    # ``None`` is what the production environment factory passes when the
    # explicit SAM3D model setting is absent; no implicit model fallback is
    # allowed.
    result = _inspect(
        _capabilities(),
        sam3d_model_id=None,
        anima_inpaint_selection_ready=True,
    )
    assert result.enabled is False
    assert result.sam3d_model_id is None


@pytest.mark.parametrize(
    ("sam31_checkpoint", "sam3d_model"),
    [
        ("models/sam3.1_multiplex_fp16.safetensors", SAM3D_INT8_MODEL),
        (SAM31_CHECKPOINT, "models/sam_3d_body_dinov3_int8_convrot.safetensors"),
        ("sam3.1_multiplex_fp16-v2.safetensors", SAM3D_INT8_MODEL),
    ],
)
def test_similar_basename_or_nested_path_is_not_exact_model_match(
    sam31_checkpoint: str,
    sam3d_model: str,
) -> None:
    result = _inspect(
        _capabilities(
            sam31_checkpoint=sam31_checkpoint,
            sam3d_model=sam3d_model,
        ),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
    )

    assert result.enabled is False
    if sam31_checkpoint != SAM31_CHECKPOINT:
        assert result.sam31_ready is False
    if sam3d_model != SAM3D_INT8_MODEL:
        assert result.sam3d_ready is False


def test_unavailable_object_info_fails_closed_even_with_matching_enums() -> None:
    result = _inspect(
        _capabilities(available=False),
        sam3d_model_id=SAM3D_INT8_MODEL,
        anima_inpaint_selection_ready=True,
        inpaint_patch_attestation=None,
    )

    assert result.enabled is False
    assert result.sam31_ready is False
    assert result.sam3d_ready is False
    assert result.anima_inpaint_ready is False
