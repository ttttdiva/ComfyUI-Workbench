"""Native Qwen-Image-2.1 Comfy worker execution contract tests.

Covers strict native determination, the immutable Run/Manifest
envelope, Registry workflow record validation (including the
arbitrary-filename template / zero-hash regression), CAS staging, the
pure binder connection, and safe manifest provenance.  All inputs are
harmless in-memory images behind a fake adapter/store; no real model
files, GPU, or runtime are involved.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json

import pytest
from generation_studio.comfy import ComfyAdapterError, ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.qwen_image21_comfy_execution import (
    QwenImage21ComfyExecutionError,
    is_qwen_image21_comfy_image_request,
    qwen_image21_comfy_manifest_provenance,
    qwen_image21_comfy_operation,
    qwen_image21_comfy_registry_template_matches,
    qwen_image21_comfy_staged_filename,
    validate_qwen_image21_comfy_envelope,
    validate_qwen_image21_comfy_staged_name,
    validate_qwen_image21_comfy_workflow_record,
)
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_FILENAME,
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_LORA_FILENAME,
    QWEN_IMAGE21_COMFY_PROFILES,
    QWEN_IMAGE21_COMFY_VAE_FILENAME,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_expected_edit_dimensions,
    qwen_image21_comfy_workflow_key,
)
from generation_studio.qwen_image21_comfy_workflows import (
    qwen_image21_comfy_registry_graph,
    qwen_image21_comfy_runtime_bindings,
    qwen_image21_comfy_workflow_definition,
)
from generation_studio.storage import CasStorage
from generation_studio.workflow import canonical_json, definition_semantic_payload
from PIL import Image

from apps.worker.runner import StudioWorker, WorkerConfig

NORMAL = QWEN_IMAGE21_COMFY_PROFILES["qwen21-comfy-normal"]
NOCT = QWEN_IMAGE21_COMFY_PROFILES["qwen21-comfy-noct-v4"]
NOCT_ANIME = QWEN_IMAGE21_COMFY_PROFILES["qwen21-comfy-noct-anime-v1"]
LORA = QWEN_IMAGE21_COMFY_PROFILES["qwen21-comfy-thesealpacas-v2"]
ALL_PROFILES = (NORMAL, NOCT, NOCT_ANIME, LORA)

_NODE_CLASSES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "TextEncodeQwenImage21",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
    "LoraLoaderModelOnly",
    "LoadImage",
)

_NODE_INPUTS = {
    "UNETLoader": ("unet_name", "weight_dtype"),
    "CLIPLoader": ("clip_name", "type", "device"),
    "VAELoader": ("vae_name",),
    "TextEncodeQwenImage21": ("clip", "prompt", "negative_prompt", "resolution", "vae"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
    "KSampler": (
        "model",
        "positive",
        "negative",
        "latent_image",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
    ),
    "VAEDecode": ("samples", "vae"),
    "SaveImage": ("filename_prefix", "images"),
    "LoraLoaderModelOnly": ("model", "lora_name", "strength_model"),
    "LoadImage": ("image",),
}


def capabilities() -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="q" * 64,
        node_classes=_NODE_CLASSES,
        node_inputs=_NODE_INPUTS,
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    "qwen_image_2.1_int8_convrot.safetensors",
                    "NoctQ_V4_int8_convrot.safetensors",
                    "NoctQA_V1_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
            "LoraLoaderModelOnly": {"lora_name": (QWEN_IMAGE21_COMFY_LORA_FILENAME,)},
        },
        available=True,
    )


class Adapter(FakeComfyAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stage_calls = 0

    async def capabilities(self) -> ComfyCapabilities:
        return capabilities()

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        self.stage_calls += 1
        return await super().stage_image_input(filename, data, mime)


def selection(
    profile: QwenImage21ComfyProfile,
    *,
    operation: str | None = None,
    settings: dict | None = None,
    **overrides,
) -> dict:
    payload = {
        "engine_id": profile.engine_id,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "image_model_selection_id": profile.image_model_selection_id,
        "settings": dict(settings or {}),
    }
    if operation is not None:
        payload["operation"] = operation
    payload.update(overrides)
    return payload


def rich_selection(profile: QwenImage21ComfyProfile, operation: str, **overrides) -> dict:
    """Full server-shaped selection used by the helper-level strict tests."""

    payload = selection(profile, operation=operation)
    payload.update(
        {
            "selection_id": profile.image_model_selection_id,
            "executor_kind": "comfy",
            "transport": "local",
            "provider_family": "qwen",
            "provider_model_id": profile.provider_model_id,
            "workflow": qwen_image21_comfy_workflow_key(profile, operation),
        }
    )
    payload.update(overrides)
    return payload


def png_bytes(width: int, height: int, color=(17, 34, 51)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_exif6_bytes(width: int, height: int) -> bytes:
    """JPEG whose stored pixels are width x height with EXIF orientation 6."""

    image = Image.new("RGB", (width, height), (91, 82, 73))
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif.tobytes())
    return buffer.getvalue()


def fact(asset_id: str, data: bytes, width: int, height: int, mime: str) -> dict:
    return {
        "asset_id": asset_id,
        "checksum": hashlib.sha256(data).hexdigest(),
        "width": width,
        "height": height,
        "mime_type": mime,
    }


def edit_request(profile, facts, **overrides) -> dict:
    asset_ids = [item["asset_id"] for item in facts]
    request = {
        "image_selection": selection(
            profile,
            settings={"positive_prompt": "synthetic edit", "seed": 11},
        ),
        "workflow_key": qwen_image21_comfy_workflow_key(profile, "image_edit"),
        "input_asset_ids": asset_ids,
        "input_asset_roles": {asset_id: "reference" for asset_id in asset_ids},
        "input_asset_checksums": {item["asset_id"]: item["checksum"] for item in facts},
        "qwen_image21_comfy_reference_facts": [dict(item) for item in facts],
    }
    request.update(overrides)
    return request


def t2i_request(profile, **overrides) -> dict:
    request = {
        "image_selection": selection(
            profile, settings={"positive_prompt": "synthetic image", "seed": 7}
        ),
        "workflow_key": qwen_image21_comfy_workflow_key(profile, "t2i"),
        "input_asset_ids": [],
    }
    request.update(overrides)
    return request


# ---------------------------------------------------------------------------
# Strict native determination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_determination_accepts_each_profile_t2i(profile):
    request = {"image_selection": rich_selection(profile, "t2i")}
    bindings = qwen_image21_comfy_runtime_bindings(profile, "t2i")
    graph = qwen_image21_comfy_registry_graph(profile, "t2i")
    assert is_qwen_image21_comfy_image_request(request, bindings, graph) is True


def test_determination_accepts_edit_with_bindings_and_graph():
    request = {"image_selection": rich_selection(NORMAL, "image_edit")}
    bindings = qwen_image21_comfy_runtime_bindings(NORMAL, "image_edit")
    graph = qwen_image21_comfy_registry_graph(NORMAL, "image_edit")
    assert is_qwen_image21_comfy_image_request(request, bindings, graph) is True


def test_determination_ignores_non_qwen_selections():
    assert is_qwen_image21_comfy_image_request({}) is False
    assert is_qwen_image21_comfy_image_request({"image_selection": {}}) is False
    other = {
        "image_selection": {
            "engine_id": "ien_other",
            "family_id": "ifm_other",
            "model_id": "imd_other",
            "image_model_selection_id": "ims_other",
        }
    }
    assert is_qwen_image21_comfy_image_request(other) is False
    # The engine/family identities are shared by every local Comfy
    # family: carrying them with a foreign model is not a Qwen claim
    # and must fall through to the other family, never raise.
    shared_engine = {
        "image_selection": {
            "engine_id": NORMAL.engine_id,
            "family_id": NORMAL.family_id,
            "model_id": "imd_foreign_model",
            "image_model_selection_id": "ims_foreign_selection",
            "executor_kind": "comfy",
            "transport": "local",
            "provider_family": "minimax",
        }
    }
    assert is_qwen_image21_comfy_image_request(shared_engine) is False


@pytest.mark.parametrize(
    "override",
    [
        {"executor_kind": "diffusers"},
        {"executor_kind": "remote_image"},
        {"transport": "remote"},
        {"provider_family": "flux"},
        {"provider_model_id": "some-other-model"},
        {"workflow": "builtin_other_workflow"},
    ],
)
def test_determination_rejects_claimed_identity_mismatches(override):
    request = {"image_selection": rich_selection(NORMAL, "t2i", **override)}
    bindings = qwen_image21_comfy_runtime_bindings(NORMAL, "t2i")
    graph = qwen_image21_comfy_registry_graph(NORMAL, "t2i")
    with pytest.raises(QwenImage21ComfyExecutionError):
        is_qwen_image21_comfy_image_request(request, bindings, graph)


def test_determination_rejects_wrong_workflow_key_bindings_and_graph():
    request = {
        "image_selection": rich_selection(NORMAL, "t2i"),
        "workflow_key": qwen_image21_comfy_workflow_key(NORMAL, "image_edit"),
    }
    with pytest.raises(QwenImage21ComfyExecutionError):
        is_qwen_image21_comfy_image_request(request)
    bindings = qwen_image21_comfy_runtime_bindings(NORMAL, "t2i")
    tampered = dict(bindings)
    tampered["checkpoint"] = {"node_id": "1", "input": "unet_name"}
    with pytest.raises(QwenImage21ComfyExecutionError):
        is_qwen_image21_comfy_image_request(
            {"image_selection": rich_selection(NORMAL, "t2i")}, tampered
        )
    graph = qwen_image21_comfy_registry_graph(NORMAL, "t2i")
    graph["3"]["inputs"]["clip_name"] = "other_clip.safetensors"
    with pytest.raises(QwenImage21ComfyExecutionError):
        is_qwen_image21_comfy_image_request(
            {"image_selection": rich_selection(NORMAL, "t2i")}, bindings, graph
        )


def test_operation_derivation():
    assert qwen_image21_comfy_operation({}, []) == "t2i"
    assert qwen_image21_comfy_operation({}, ["ast_aaaaaaaa"]) == "image_edit"
    explicit = {"image_selection": {"operation": "t2i"}}
    assert qwen_image21_comfy_operation(explicit, ["ast_aaaaaaaa"]) == "t2i"
    with pytest.raises(QwenImage21ComfyExecutionError):
        qwen_image21_comfy_operation({"image_selection": {"operation": "video"}}, [])


# ---------------------------------------------------------------------------
# Immutable envelope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_envelope_t2i_for_each_profile(profile):
    envelope = validate_qwen_image21_comfy_envelope(t2i_request(profile), [])
    assert envelope.profile is profile
    assert envelope.operation == "t2i"
    assert envelope.settings["steps"] == profile.default_steps
    assert envelope.settings["cfg"] == profile.default_cfg
    assert envelope.workflow_key == profile.workflow


@pytest.mark.parametrize("count", [1, 2, 10])
def test_envelope_edit_reference_counts(count):
    facts = []
    for index in range(count):
        data = png_bytes(48, 32, color=(index * 20 % 256, 10, 20))
        facts.append(fact(f"ast_ref{index:05d}x", data, 48, 32, "image/png"))
    envelope = validate_qwen_image21_comfy_envelope(
        edit_request(NORMAL, facts), [item["asset_id"] for item in facts]
    )
    assert envelope.operation == "image_edit"
    assert len(envelope.facts) == count
    expected = qwen_image21_comfy_expected_edit_dimensions(48, 32)
    assert (envelope.settings["width"], envelope.settings["height"]) == expected


def test_envelope_rejects_eleven_and_duplicate_references():
    facts = []
    for index in range(11):
        data = png_bytes(32, 32, color=(index, 1, 2))
        facts.append(fact(f"ast_ref{index:05d}x", data, 32, 32, "image/png"))
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(
            edit_request(NORMAL, facts), [item["asset_id"] for item in facts]
        )
    one = fact("ast_dup00001", png_bytes(32, 32), 32, 32, "image/png")
    request = edit_request(NORMAL, [one, one])
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [one["asset_id"]] * 2)


def test_envelope_rejects_fake_role_and_unsupported_semantics():
    item = fact("ast_role0001", png_bytes(32, 32), 32, 32, "image/png")
    request = edit_request(NORMAL, [item])
    request["input_asset_roles"] = {item["asset_id"]: "mask"}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [item["asset_id"]])
    request = edit_request(NORMAL, [item], image_semantics={"characters": [{"name": "x"}]})
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [item["asset_id"]])
    request = edit_request(NORMAL, [item])
    manifest = {"image_semantics": {"inpaint": {"x": 1}}}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [item["asset_id"]], manifest)


def test_envelope_accepts_default_semantics_payload():
    item = fact("ast_sem00001", png_bytes(32, 32), 32, 32, "image/png")
    semantics = {
        "characters": [],
        "region_plan": None,
        "preserve_character_order": True,
        "image_to_image": None,
        "inpaint": None,
        "vibes": [],
    }
    envelope = validate_qwen_image21_comfy_envelope(
        edit_request(NORMAL, [item], image_semantics=semantics), [item["asset_id"]]
    )
    assert envelope.operation == "image_edit"


def test_envelope_rejects_fact_and_pin_mismatches():
    item = fact("ast_pin00001", png_bytes(32, 32), 32, 32, "image/png")
    asset_id = item["asset_id"]
    unknown_field = dict(item, extra="nope")
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(edit_request(NORMAL, [unknown_field]), [asset_id])
    bad_checksum = dict(item, checksum="0" * 64)
    request = edit_request(NORMAL, [item])
    request["qwen_image21_comfy_reference_facts"] = [bad_checksum]
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id])
    request = edit_request(NORMAL, [item])
    request["input_asset_checksums"] = {asset_id: "0" * 64}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id])
    request = edit_request(NORMAL, [item])
    manifest = {"input_asset_checksums": {asset_id: "0" * 64}}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)
    manifest = {"input_asset_ids": ["ast_other999"]}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)
    bad_dims = dict(item, width=15)
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(edit_request(NORMAL, [bad_dims]), [asset_id])
    bad_mime = dict(item, mime_type="image/gif")
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(edit_request(NORMAL, [bad_mime]), [asset_id])


def test_envelope_rejects_missing_request_pins():
    # Dots synthetic case 1: the request pins are deleted while the
    # manifest still carries the correct pin.
    item = fact("ast_pin00001", png_bytes(32, 32), 32, 32, "image/png")
    asset_id = item["asset_id"]
    request = edit_request(NORMAL, [item])
    del request["input_asset_checksums"]
    manifest = {"input_asset_checksums": {asset_id: item["checksum"]}}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)


def test_envelope_rejects_missing_manifest_pins():
    # Dots synthetic case 2: the request pins are correct but the
    # manifest pins are deleted.
    item = fact("ast_pin00001", png_bytes(32, 32), 32, 32, "image/png")
    asset_id = item["asset_id"]
    request = edit_request(NORMAL, [item])
    manifest = {"input_asset_ids": [asset_id]}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)


def test_envelope_rejects_missing_manifest_input_ids():
    # Dots independent probe (2026-11-09 02:38:40-42, exit 0): with the
    # request and manifest pins in agreement, deleting only the
    # manifest's input_asset_ids was ACCEPTED.  A supplied manifest must
    # carry the input column: a missing column is a mismatch, not an
    # absence.
    item = fact("ast_pin00001", png_bytes(32, 32), 32, 32, "image/png")
    asset_id = item["asset_id"]
    request = edit_request(NORMAL, [item])
    manifest = {"input_asset_checksums": {asset_id: item["checksum"]}}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)


def test_envelope_rejects_null_manifest_input_ids():
    # Dots independent probe case 2: the manifest's input_asset_ids set
    # to None was ACCEPTED.  Same contract as the missing column, and a
    # non-list column (e.g. a bare string) is rejected the same way.
    item = fact("ast_pin00001", png_bytes(32, 32), 32, 32, "image/png")
    asset_id = item["asset_id"]
    request = edit_request(NORMAL, [item])
    manifest = {
        "input_asset_ids": None,
        "input_asset_checksums": {asset_id: item["checksum"]},
    }
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)
    manifest["input_asset_ids"] = asset_id
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id], manifest)


def test_envelope_rejects_mask_attachment_role():
    # Dots synthetic case 3: the legacy roles are removed and the formal
    # attachment role is "mask" instead of "reference".
    item = fact("ast_pin00001", png_bytes(32, 32), 32, 32, "image/png")
    asset_id = item["asset_id"]
    request = edit_request(NORMAL, [item])
    del request["input_asset_roles"]
    request["attachment_roles"] = {asset_id: "mask"}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id])
    # A formal "reference" role is accepted, as is an agreeing legacy alias.
    request["attachment_roles"] = {asset_id: "reference"}
    validate_qwen_image21_comfy_envelope(request, [asset_id])
    request["input_asset_roles"] = {asset_id: "reference"}
    validate_qwen_image21_comfy_envelope(request, [asset_id])
    # A legacy alias that contradicts the formal role is rejected.
    request["input_asset_roles"] = {asset_id: "mask"}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id])
    # Roles for an unknown asset are rejected.
    request["input_asset_roles"] = {asset_id: "reference"}
    request["attachment_roles"] = {"ast_unknown999": "reference"}
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [asset_id])


def test_envelope_rejects_request_id_column_mismatch():
    # Dots synthetic case 4: the Run arguments, facts, and manifest name
    # ast_review001, but the request's own input_asset_ids column names an
    # unrelated asset.
    item = fact("ast_review001", png_bytes(32, 32), 32, 32, "image/png")
    request = edit_request(NORMAL, [item])
    request["input_asset_ids"] = ["ast_unrelated001"]
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [item["asset_id"]])


def test_envelope_rejects_order_mismatch_and_dimension_disagreement():
    first = fact("ast_ord00001", png_bytes(48, 32), 48, 32, "image/png")
    second = fact("ast_ord00002", png_bytes(48, 32, color=(9, 9, 9)), 48, 32, "image/png")
    request = edit_request(NORMAL, [first, second])
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [second["asset_id"], first["asset_id"]])
    expected = qwen_image21_comfy_expected_edit_dimensions(48, 32)
    wrong = {"width": expected[0], "height": expected[1] + 32}
    request = edit_request(NORMAL, [first], generation_settings=wrong)
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(request, [first["asset_id"]])


def test_envelope_exif_orientation_six_facts():
    data = jpeg_exif6_bytes(64, 32)
    # Stored pixels are 64x32; EXIF orientation 6 makes them 32x64.
    item = fact("ast_exif0001", data, 32, 64, "image/jpeg")
    envelope = validate_qwen_image21_comfy_envelope(
        edit_request(NORMAL, [item]), [item["asset_id"]]
    )
    expected = qwen_image21_comfy_expected_edit_dimensions(32, 64)
    assert (envelope.settings["width"], envelope.settings["height"]) == expected


def test_envelope_lora_strength_default_and_changed():
    envelope = validate_qwen_image21_comfy_envelope(t2i_request(LORA), [])
    assert envelope.settings["lora_strength"] == 0.8
    request = t2i_request(LORA)
    request["image_selection"]["settings"]["lora_strength"] = 0.35
    envelope = validate_qwen_image21_comfy_envelope(request, [])
    assert envelope.settings["lora_strength"] == 0.35
    generic = t2i_request(LORA)
    generic["image_selection"]["lora_selections"] = [{"lora_id": "x"}]
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(generic, [])
    non_lora = t2i_request(NORMAL)
    non_lora["image_selection"]["settings"]["lora_strength"] = 0.5
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_envelope(non_lora, [])


# ---------------------------------------------------------------------------
# Registry workflow record validation
# ---------------------------------------------------------------------------


def make_record(profile, operation, **overrides) -> dict:
    definition = qwen_image21_comfy_workflow_definition(profile, operation)
    semantic = definition_semantic_payload(definition)
    graph = qwen_image21_comfy_registry_graph(profile, operation)
    record = {
        "definition_id": "wfd_qwen_test",
        "version_id": "wfv_qwen_test",
        "version": 1,
        "definition_hash": hashlib.sha256(canonical_json(semantic).encode("utf-8")).hexdigest(),
        "compiled_graph_hash": hashlib.sha256(canonical_json(graph).encode("utf-8")).hexdigest(),
        "compiler_version": "test-compiler/1",
        "studio_definition": semantic,
        "compiled_graph": graph,
        "immutable": True,
        "active": True,
        "verification": "verified",
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize("operation", ["t2i", "image_edit"])
def test_workflow_record_accepts_formal_contract(operation):
    validate_qwen_image21_comfy_workflow_record(make_record(NORMAL, operation), NORMAL, operation)


def test_workflow_record_rejects_arbitrary_filename_template_and_zero_hash():
    # Regression: an edit template authored with an arbitrary reference
    # filename plus a definition_hash of '0'*64 previously passed.
    record = make_record(NORMAL, "image_edit")
    graph = json.loads(json.dumps(record["compiled_graph"]))
    graph["100"]["inputs"]["image"] = "arbitrary_name.png"
    record["compiled_graph"] = graph
    record["compiled_graph_hash"] = hashlib.sha256(
        canonical_json(graph).encode("utf-8")
    ).hexdigest()
    record["definition_hash"] = "0" * 64
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_workflow_record(record, NORMAL, "image_edit")


def test_workflow_record_rejects_hash_shape_only_and_wrong_bindings():
    record = make_record(NORMAL, "t2i")
    record["definition_hash"] = "f" * 64
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_workflow_record(record, NORMAL, "t2i")
    record = make_record(NORMAL, "t2i")
    semantic = json.loads(json.dumps(record["studio_definition"]))
    semantic["runtime_bindings"]["steps"] = {"node_id": "6", "input": "steps", "value": True}
    record["studio_definition"] = semantic
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_workflow_record(record, NORMAL, "t2i")


def test_workflow_record_rejects_unverified_inactive_mutable_and_wrong_mode():
    for overrides in (
        {"verification": "unverified"},
        {"active": False},
        {"immutable": False},
    ):
        record = make_record(NORMAL, "t2i", **overrides)
        with pytest.raises(QwenImage21ComfyExecutionError):
            validate_qwen_image21_comfy_workflow_record(record, NORMAL, "t2i")
    record = make_record(NORMAL, "t2i")
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_workflow_record(record, NORMAL, "image_edit")
    record = make_record(NORMAL, "t2i")
    record["compiled_graph_hash"] = "0" * 64
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_workflow_record(record, NORMAL, "t2i")


def test_registry_template_matches_only_fixed_placeholder():
    template = qwen_image21_comfy_registry_graph(NORMAL, "image_edit")
    assert qwen_image21_comfy_registry_template_matches(NORMAL, "image_edit", template)
    renamed = json.loads(json.dumps(template))
    renamed["100"]["inputs"]["image"] = "user_supplied.png"
    assert not qwen_image21_comfy_registry_template_matches(NORMAL, "image_edit", renamed)


# ---------------------------------------------------------------------------
# Staged filenames
# ---------------------------------------------------------------------------


def test_staged_filename_is_deterministic_and_validated():
    checksum = "a" * 64
    name = qwen_image21_comfy_staged_filename("run_123", 0, checksum, "image/png")
    assert name == qwen_image21_comfy_staged_filename("run_123", 0, checksum, "image/png")
    assert validate_qwen_image21_comfy_staged_name(name, mime_type="image/png") == name
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_staged_name(name, mime_type="image/jpeg")


@pytest.mark.parametrize(
    "bad",
    [
        "../escape.png",
        "/absolute.png",
        "C:drive.png",
        "dir\\file.png",
        "a//b.png",
        "a/./b.png",
        "a/../b.png",
        "",
        "generation_studio_qwen_image21_comfy_ref_00_short.png",
        "generation_studio_flux3_klein_ref_00_0123456789abcdef01234567.png",
    ],
)
def test_staged_name_rejects_unsafe_or_foreign_names(bad):
    with pytest.raises(QwenImage21ComfyExecutionError):
        validate_qwen_image21_comfy_staged_name(bad)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_provenance_is_safe_and_complete():
    item = fact("ast_prov0001", png_bytes(48, 32), 48, 32, "image/png")
    request = edit_request(LORA, [item])
    bound = {"9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}}}
    provenance = qwen_image21_comfy_manifest_provenance(request, bound_graph=bound)
    assert provenance["profile_key"] == LORA.key
    assert provenance["operation"] == "image_edit"
    unet = provenance["components"]["unet"]
    assert unet["repository"] == LORA.unet_repository
    assert unet["revision"] == LORA.unet_revision
    assert unet["sha256"] == LORA.unet_sha256
    assert unet["size"] == LORA.unet_size
    assert provenance["components"]["lora"]["sha256"] == LORA.lora_sha256
    assert provenance["reference_facts"] == [item]
    assert provenance["lora_strength"] == 0.8
    assert (
        provenance["bound_graph_sha256"]
        == hashlib.sha256(canonical_json(bound).encode("utf-8")).hexdigest()
    )
    serialized = json.dumps(provenance)
    assert "synthetic edit" not in serialized
    assert "C:\\" not in serialized and "/home/" not in serialized


# ---------------------------------------------------------------------------
# Worker staging and binding
# ---------------------------------------------------------------------------


def make_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def add_asset(queue, storage, scope, data: bytes, mime: str, width: int, height: int):
    stored = storage.ingest(data, mime_type=mime, width=width, height=height)
    asset_id = asyncio.run(
        queue.create_asset(
            scope,
            {
                "asset_id": stored.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": stored.checksum,
                "mime_type": mime,
                "byte_size": len(data),
                "storage_key": stored.storage_key,
                "state": "ready",
                "width": width,
                "height": height,
            },
        )
    )
    return asset_id, stored.checksum


def make_worker(queue, adapter, storage, scope) -> StudioWorker:
    return StudioWorker(
        queue,
        adapter,
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_qwen_test", poll_seconds=0.001, max_poll_seconds=2.0),
    )


def stage_harness(tmp_path, facts_data):
    """facts_data: list of (data, mime, fact_width, fact_height)."""

    scope = make_scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    adapter = Adapter()
    facts = []
    asset_ids = []
    for data, mime, width, height in facts_data:
        asset_id, checksum = add_asset(queue, storage, scope, data, mime, width, height)
        asset_ids.append(asset_id)
        facts.append(
            {
                "asset_id": asset_id,
                "checksum": checksum,
                "width": width,
                "height": height,
                "mime_type": mime,
            }
        )
    request = edit_request(NORMAL, facts)
    run = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "executor_kind": "comfy",
                "output_kind": "image",
                **request,
            },
            idempotency_key="qwen-stage-test",
        )
    ).run
    worker = make_worker(queue, adapter, storage, scope)
    return scope, queue, storage, adapter, worker, run, facts


def test_worker_staging_uses_cas_and_deterministic_names(tmp_path):
    first = png_bytes(48, 32, color=(1, 2, 3))
    second = png_bytes(48, 32, color=(4, 5, 6))
    _, _, _, adapter, worker, run, facts = stage_harness(
        tmp_path,
        [(first, "image/png", 48, 32), (second, "image/png", 48, 32)],
    )
    names = asyncio.run(worker._stage_qwen_image21_comfy_inputs(run))
    expected = tuple(
        qwen_image21_comfy_staged_filename(run.run_id, index, item["checksum"], "image/png")
        for index, item in enumerate(facts)
    )
    assert names == expected
    assert list(adapter.staged_inputs) == list(expected)
    assert adapter.stage_calls == 2


def test_worker_staging_validates_all_inputs_before_staging(tmp_path):
    good = png_bytes(48, 32, color=(1, 2, 3))
    bad = png_bytes(48, 32, color=(4, 5, 6))
    scope = make_scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    adapter = Adapter()
    facts = []
    for data in (good, bad):
        asset_id, checksum = add_asset(queue, storage, scope, data, "image/png", 48, 32)
        facts.append(
            {
                "asset_id": asset_id,
                "checksum": checksum,
                "width": 48,
                "height": 32,
                "mime_type": "image/png",
            }
        )
    # The second fact pin disagrees with the stored asset metadata (the
    # request and manifest pins agree with each other): every input is
    # validated before staging, so nothing may be staged at all.
    facts[1]["checksum"] = "0" * 64
    request = edit_request(NORMAL, facts)
    run = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "executor_kind": "comfy",
                "output_kind": "image",
                **request,
            },
            idempotency_key="qwen-stage-corrupt",
        )
    ).run
    worker = make_worker(queue, adapter, storage, scope)
    with pytest.raises(ComfyAdapterError) as exc_info:
        asyncio.run(worker._stage_qwen_image21_comfy_inputs(run))
    assert getattr(exc_info.value, "code", None)
    assert adapter.stage_calls == 0
    assert adapter.submit_count == 0


def test_worker_staging_rejects_missing_manifest_input_ids_without_staging(tmp_path):
    # Real StudioWorker stage entry: a manifest whose input column was
    # lost (None) must be rejected before anything is staged.
    _scope, _queue, _storage, adapter, worker, run, _facts = stage_harness(
        tmp_path, [(png_bytes(48, 32), "image/png", 48, 32)]
    )
    manifest = worker._manifest(run).model_copy(update={"input_asset_ids": None})
    with pytest.raises(ComfyAdapterError) as exc_info:
        asyncio.run(worker._stage_qwen_image21_comfy_inputs(run, manifest))
    assert getattr(exc_info.value, "code", None)
    assert adapter.stage_calls == 0
    assert adapter.submit_count == 0


def test_worker_staging_rejects_post_exif_dimension_mismatch(tmp_path):
    data = jpeg_exif6_bytes(64, 32)
    _, _, _, adapter, worker, run, _facts = stage_harness(tmp_path, [(data, "image/jpeg", 64, 32)])
    # Facts claim the stored (pre-EXIF) dimensions; the real post-EXIF
    # dimensions are 32x64, so staging must fail before any upload.
    with pytest.raises(ComfyAdapterError):
        asyncio.run(worker._stage_qwen_image21_comfy_inputs(run))
    assert adapter.stage_calls == 0


def test_worker_staging_accepts_post_exif_dimensions(tmp_path):
    data = jpeg_exif6_bytes(64, 32)
    scope = make_scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    adapter = Adapter()
    asset_id, checksum = add_asset(queue, storage, scope, data, "image/jpeg", 64, 32)
    item = {
        "asset_id": asset_id,
        "checksum": checksum,
        "width": 32,
        "height": 64,
        "mime_type": "image/jpeg",
    }
    request = edit_request(NORMAL, [item])
    run = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "executor_kind": "comfy",
                "output_kind": "image",
                **request,
            },
            idempotency_key="qwen-stage-exif",
        )
    ).run
    worker = make_worker(queue, adapter, storage, scope)
    names = asyncio.run(worker._stage_qwen_image21_comfy_inputs(run))
    assert len(names) == 1 and names[0].endswith(".jpg")


def test_worker_bind_connects_pure_binder_in_order(tmp_path):
    first = png_bytes(48, 32, color=(1, 2, 3))
    second = png_bytes(48, 32, color=(4, 5, 6))
    _, _, _, adapter, worker, run, _facts = stage_harness(
        tmp_path,
        [(first, "image/png", 48, 32), (second, "image/png", 48, 32)],
    )
    names = asyncio.run(worker._stage_qwen_image21_comfy_inputs(run))
    template = qwen_image21_comfy_registry_graph(NORMAL, "image_edit")
    bindings = qwen_image21_comfy_runtime_bindings(NORMAL, "image_edit")
    bound = asyncio.run(
        worker._bind_image_graph(
            template,
            run.request_json,
            runtime_bindings=bindings,
            reference_image_names=names,
        )
    )
    assert bound["100"]["inputs"]["image"] == names[0]
    assert bound["101"]["inputs"]["image"] == names[1]
    assert bound["8"]["inputs"]["filename_prefix"].startswith(
        "codex_validation/generation_studio_qwen_image21"
    )
    # The registry template itself is never mutated by binding.
    assert template["100"]["inputs"]["image"] == "*studio_qwen_image21_reference_1*.png"
    assert adapter.submit_count == 0


def test_worker_bind_applies_lora_strength(tmp_path):
    scope = make_scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    adapter = Adapter()
    worker = make_worker(queue, adapter, storage, scope)
    request = t2i_request(LORA)
    request["image_selection"]["settings"]["lora_strength"] = 0.35
    template = qwen_image21_comfy_registry_graph(LORA, "t2i")
    bindings = qwen_image21_comfy_runtime_bindings(LORA, "t2i")
    bound = asyncio.run(worker._bind_image_graph(template, request, runtime_bindings=bindings))
    lora_nodes = [
        node for node in bound.values() if node.get("class_type") == "LoraLoaderModelOnly"
    ]
    assert len(lora_nodes) == 1
    assert lora_nodes[0]["inputs"]["strength_model"] == 0.35
