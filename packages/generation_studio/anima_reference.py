"""Anima参照方式の契約。外部ComfyUIを変更せず、生成前に条件を検証する。"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

ANYTEST_ID = "anima_lllite_v1"
INPAINT_ID = "anima_kawai_inpaint_lllite"
ANYTEST_FILENAME = "anima-lllite-any-test-like-v2.safetensors"
INPAINT_FILENAME = "anima_kawai_inpaint_lllite.safetensors"
INPAINT_SHA256 = "0f434b2ec4d636be2bb3344c3426e6cc65e27223f3e9a5acfdef7bf064194384"
INPAINT_SIZE = 148_454_168
INPAINT_SOURCE_URL = "https://huggingface.co/kawaimasa/Anima_Kawai_Inpaint_ControlNet-LLLite"
INPAINT_REVISION = "3a2bb828323ab627cd81b19c49c7f901e50cf49e"
INPAINT_DOWNLOAD_URL = INPAINT_SOURCE_URL + "/resolve/" + INPAINT_REVISION + "/" + INPAINT_FILENAME
# 旧identityは履歴読込専用。実行用PATCHESへ戻さない。
LEGACY_INPAINT_ID = "anima_lllite_inpaint_v2"
LEGACY_INPAINT_FILENAME = "anima-lllite-inpainting-v2.safetensors"
LEGACY_INPAINT_SHA256 = "5242e677d2be34ee70ca7c97c3b14ff5ee49838c03fc1e60ac4852a180db6ef5"
PATCHES: Mapping[str, str] = {
    ANYTEST_ID: ANYTEST_FILENAME,
    INPAINT_ID: INPAINT_FILENAME,
}

# マスクは条件画像のRGBを保持するためのもの。生成領域を制限するnoise maskではない。
INPAINT_REQUIRED_INPUTS: Mapping[str, frozenset[str]] = {
    "LoadImage": frozenset({"image"}),
    "ModelPatchLoader": frozenset({"name"}),
    "AnimaLLLiteApply": frozenset({
        "model", "model_patch", "image", "mask", "strength",
        "start_percent", "end_percent",
    }),
    "SolidMask": frozenset({"value", "width", "height"}),
}


class AnimaReferenceError(ValueError):
    """既存APIのunsupported_reference_mode内で原因を区別する。"""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        self.message = message
        super().__init__(f"[{reason}] {message}")


class AnimaReferencePatchIdentity(BaseModel):
    """実ファイル照合後だけ記録する固定release来歴。旧履歴に既定値を足さない。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    patch_id: Literal[INPAINT_ID]
    sha256: Literal[INPAINT_SHA256]
    revision: Literal[INPAINT_REVISION]
    filename: Literal[INPAINT_FILENAME]
    byte_size: Literal[INPAINT_SIZE]
    cond_in_channels: Literal[4]
    inpaint_masked_input: Literal[True]


def attested_inpaint_identity(capabilities: Any, loader: Callable[[str], Any]) -> AnimaReferencePatchIdentity:
    """SHA/headerを照合してから、そのexact bytesに対応する公式releaseをpinする。"""

    attest_inpaint_reference(capabilities, loader)
    return AnimaReferencePatchIdentity(
        patch_id=INPAINT_ID, sha256=INPAINT_SHA256, revision=INPAINT_REVISION,
        filename=INPAINT_FILENAME, byte_size=INPAINT_SIZE,
        cond_in_channels=4, inpaint_masked_input=True,
    )


@dataclass(frozen=True)
class ReferenceReadiness:
    patch_id: str
    patch_name: str | None
    ready: bool
    reason: str | None = None
    message: str = ""

    def require(self) -> str:
        if not self.ready or self.patch_name is None:
            raise AnimaReferenceError(
                self.reason or "anima_reference_unavailable",
                self.message or "The selected Anima reference adapter is unavailable.",
            )
        return self.patch_name


def _enum_names(capabilities: Any) -> tuple[str, ...]:
    enums = getattr(capabilities, "node_input_enums", {})
    if not isinstance(enums, Mapping):
        return ()
    loader = enums.get("ModelPatchLoader", {})
    if not isinstance(loader, Mapping):
        return ()
    values = loader.get("name", ())
    if not isinstance(values, (tuple, list, set, frozenset)):
        return ()
    result: list[str] = []
    for raw in values:
        if not isinstance(raw, str) or not raw or len(raw) > 256:
            continue
        name = raw.replace("\\", "/")
        if (
            name.startswith("/") or re.match(r"^[A-Za-z]:", name)
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or any(ord(char) < 32 for char in name)
        ):
            continue
        if name not in result:
            result.append(name)
    return tuple(result)


def inspect_reference(capabilities: Any, patch_id: str) -> ReferenceReadiness:
    """軽量なlive node/enum検査。モデルbytesの検証済みとは表示しない。"""

    def unavailable(reason: str, message: str) -> ReferenceReadiness:
        return ReferenceReadiness(patch_id, None, False, reason, message)

    if not isinstance(patch_id, str) or patch_id not in PATCHES:
        return unavailable("anima_reference_unknown_adapter", "Choose a supported Anima reference adapter.")
    if getattr(capabilities, "available", False) is not True:
        return unavailable("anima_reference_comfy_unavailable", "The connected ComfyUI inventory is unavailable.")
    raw_classes = getattr(capabilities, "node_classes", ())
    classes = set(raw_classes) if isinstance(raw_classes, (tuple, list, set, frozenset)) else set()
    required = set(INPAINT_REQUIRED_INPUTS) if patch_id == INPAINT_ID else {
        "LoadImage", "ModelPatchLoader", "AnimaLLLiteApply",
    }
    missing = sorted(required - classes)
    if missing:
        return unavailable("anima_reference_node_missing", f"ComfyUI is missing the required node: {missing[0]}.")
    if patch_id == INPAINT_ID:
        node_inputs = getattr(capabilities, "node_inputs", {})
        if not isinstance(node_inputs, Mapping):
            node_inputs = {}
        for node, expected in INPAINT_REQUIRED_INPUTS.items():
            actual = node_inputs.get(node, ())
            names = set(actual) if isinstance(actual, (tuple, list, set, frozenset)) else set()
            if not expected.issubset(names):
                return unavailable(
                    "anima_reference_schema_mismatch",
                    f"ComfyUI node {node} has incompatible inputs; refresh the runtime inventory.",
                )
    filename = PATCHES[patch_id]
    names = _enum_names(capabilities)
    # 既存Anytestのexact enum動作を維持し、同名basenameへの暗黙付替えをしない。
    if patch_id == ANYTEST_ID:
        candidates = (filename,) if filename in names else ()
    else:
        candidates = tuple(name for name in names if name.rsplit("/", 1)[-1] == filename)
    if len(candidates) > 1:
        return unavailable(
            "anima_reference_model_ambiguous",
            "Multiple Kawai inpaint entries are visible; resolve the duplicate model mappings.",
        )
    if not candidates:
        return unavailable(
            "anima_reference_model_missing",
            f"{filename} is missing from ModelPatchLoader; check the external model mapping.",
        )
    return ReferenceReadiness(patch_id, candidates[0], True)



V2_MODE = "anima_ref_adapter_v2"
V2_FILENAME = "anima_ref_adapter_v2_r64.safetensors"
V2_REQUIRED_INPUTS = frozenset({
    "model", "vae", "image", "lora_name", "strength", "ref_guidance",
    "correction", "ref_end", "ref_megapixels",
})


def inspect_reference_v2(capabilities: Any) -> ReferenceReadiness:
    """Node の enum は未取得重みも列挙するため、実 LoRA inventory を別途確認する。"""
    def unavailable(reason: str, message: str) -> ReferenceReadiness:
        return ReferenceReadiness(V2_MODE, None, False, reason, message)

    if getattr(capabilities, "available", False) is not True:
        return unavailable("anima_reference_comfy_unavailable", "The connected ComfyUI inventory is unavailable.")
    classes = getattr(capabilities, "node_classes", ())
    if not isinstance(classes, (tuple, list, set, frozenset)) or not {"LoadImage", "AnimaRefAdapter"}.issubset(classes):
        return unavailable("anima_reference_node_missing", "ComfyUI is missing LoadImage or AnimaRefAdapter.")
    inputs = getattr(capabilities, "node_inputs", {}) or {}
    if not isinstance(inputs, Mapping) or not V2_REQUIRED_INPUTS.issubset(inputs.get("AnimaRefAdapter", ())):
        return unavailable("anima_reference_schema_mismatch", "ComfyUI AnimaRefAdapter inputs are incompatible.")
    enums = getattr(capabilities, "node_input_enums", {}) or {}
    if not isinstance(enums, Mapping):
        enums = {}
    adapter = enums.get("AnimaRefAdapter", {})
    loader = enums.get("LoraLoaderModelOnly", {})
    adapter_names = adapter.get("lora_name", ()) if isinstance(adapter, Mapping) else ()
    actual_names = loader.get("lora_name", ()) if isinstance(loader, Mapping) else ()
    if V2_FILENAME not in adapter_names or V2_FILENAME not in actual_names:
        return unavailable("anima_reference_model_missing", f"{V2_FILENAME} is missing from the live LoRA inventory.")
    return ReferenceReadiness(V2_MODE, V2_FILENAME, True)

def reference_options(capabilities: Any) -> tuple[dict[str, str], ...]:
    labels = {
        ANYTEST_ID: "Anima Any-test-like v2",
        INPAINT_ID: "Anima Kawai Inpaint - character reference (experimental)",
    }
    result: list[dict[str, str]] = []
    for patch_id, label in labels.items():
        readiness = inspect_reference(capabilities, patch_id)
        suffix = " (live file preflight required)" if readiness.ready and patch_id == INPAINT_ID else ""
        if not readiness.ready:
            suffix = " - " + readiness.message
        result.append({"option_id": patch_id, "label": (label + suffix)[:240]})
    return tuple(result)


def default_reference_patch(capabilities: Any, supported_patches: tuple[str, ...] = tuple(PATCHES)) -> str:
    for patch_id in supported_patches:
        if inspect_reference(capabilities, patch_id).ready:
            return patch_id
    return supported_patches[0] if supported_patches else ANYTEST_ID


def attest_inpaint_reference(
    capabilities: Any,
    loader: Callable[[str], Any],
) -> str:
    """enumの実ファイルを照合。別の場所の同名コピーで証明を代用しない。"""

    name = inspect_reference(capabilities, INPAINT_ID).require()
    try:
        attestation = loader(name)
    except (OSError, ValueError, TypeError):
        attestation = None
    if attestation is None:
        raise AnimaReferenceError(
            "anima_reference_file_unreadable",
            "The API/worker cannot verify the live Kawai inpaint file. Check its ComfyUI root and model search paths.",
        )
    if getattr(attestation, "model_patch_name", None) != name:
        raise AnimaReferenceError(
            "anima_reference_file_identity_mismatch",
            "The verified file does not match the selected live model entry.",
        )
    if getattr(attestation, "sha256", None) != INPAINT_SHA256:
        raise AnimaReferenceError(
            "anima_reference_hash_mismatch",
            "The Kawai inpaint file checksum does not match the supported weights. No generation was submitted.",
        )
    if (
        getattr(attestation, "cond_in_channels", None) != 4
        or getattr(attestation, "inpaint_masked_input", None) is not True
    ):
        raise AnimaReferenceError(
            "anima_reference_metadata_mismatch",
            "Inpainting reference requires the Kawai 4-channel masked-input weights.",
        )
    return name


def add_inpaint_reference_mask(
    graph: dict[str, Any], *, image_node_id: str = "10", patch_node_id: str = "11",
    apply_node_id: str = "12", mask_node_id: str = "13",
) -> dict[str, Any]:
    """bind済みAnima参照graphへ条件用黒マスクを明示接続する。"""

    def invalid() -> None:
        raise AnimaReferenceError(
            "anima_reference_graph_mismatch",
            "Inpainting reference requires the server-owned fresh-latent Anima graph.",
        )

    try:
        if mask_node_id in graph or graph["6"]["class_type"] != "EmptyLatentImage":
            invalid()
        if graph["7"]["inputs"]["latent_image"] != ["6", 0]:
            invalid()
        if graph["7"]["inputs"]["model"] != [apply_node_id, 0]:
            invalid()
        if graph[apply_node_id]["class_type"] != "AnimaLLLiteApply":
            invalid()
        if graph[apply_node_id]["inputs"]["image"] != [image_node_id, 0]:
            invalid()
        if graph[apply_node_id]["inputs"]["model_patch"] != [patch_node_id, 0]:
            invalid()
        if "mask" in graph[apply_node_id]["inputs"]:
            invalid()
        width, height = (graph["6"]["inputs"][key] for key in ("width", "height"))
        if any(isinstance(value, bool) or not isinstance(value, int) or not 64 <= value <= 4096 for value in (width, height)):
            invalid()
        denoise = graph["7"]["inputs"]["denoise"]
        if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or not math.isfinite(denoise) or denoise != 1:
            raise AnimaReferenceError(
                "anima_reference_requires_full_denoise",
                "Character reference starts from a fresh latent. Set Denoise to 1.0; use Body Repair for masked edits.",
            )
    except (KeyError, TypeError) as exc:
        raise AnimaReferenceError(
            "anima_reference_graph_mismatch",
            "The Anima character-reference graph is incomplete.",
        ) from exc
    graph[mask_node_id] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": width, "height": height}}
    graph[apply_node_id]["inputs"]["mask"] = [mask_node_id, 0]
    return graph


def reject_retired_inpaint_request(request: Mapping[str, Any]) -> None:
    """履歴は変えず、新規作成・retry・worker実行の境界で旧patchを拒否する。"""
    def check_settings(value: Any) -> None:
        if isinstance(value, Mapping) and isinstance(value.get("reference_patch_id"), str) and value.get("reference_patch_id") in {
            LEGACY_INPAINT_ID, LEGACY_INPAINT_FILENAME,
        }:
            raise AnimaReferenceError(
                "anima_inpaint_retired",
                "The recorded Kohya inpaint adapter is retired. Select Kawai Inpaint for a new run; history is unchanged.",
            )

    check_settings(request)
    for key in ("settings", "generation_settings", "image_settings"):
        check_settings(request.get(key))
    for key in ("image_selection", "semantic_image_selection", "selection"):
        selection = request.get(key)
        if hasattr(selection, "model_dump"):
            selection = selection.model_dump(mode="json")
        if isinstance(selection, Mapping):
            check_settings(selection.get("settings"))
    lineage = request.get("body_repair_lineage")
    if isinstance(lineage, Mapping) and (
        lineage.get("inpaint_patch_id") == LEGACY_INPAINT_ID
        or lineage.get("inpaint_patch_sha256") == LEGACY_INPAINT_SHA256
    ):
        raise AnimaReferenceError(
            "anima_inpaint_retired",
            "The recorded Kohya Body Repair patch is retired. Create a new Kawai repair; history is unchanged.",
        )
    if isinstance(lineage, Mapping) and (
        lineage.get("inpaint_patch_id") != INPAINT_ID
        or lineage.get("inpaint_patch_sha256") != INPAINT_SHA256
    ):
        raise AnimaReferenceError(
            "anima_inpaint_identity_missing",
            "Body Repair requires an explicit current patch identity and checksum. Create a new Kawai repair; history is unchanged.",
        )


def reject_retired_inpaint_graph(graph: Mapping[str, Any]) -> None:
    """保存済みworkflowも旧modelを再実行しない。prompt本文は検査しない。"""
    for node in graph.values():
        if not isinstance(node, Mapping) or node.get("class_type") != "ModelPatchLoader":
            continue
        inputs = node.get("inputs")
        name = inputs.get("name") if isinstance(inputs, Mapping) else None
        if isinstance(name, str) and name.replace("\\", "/").rsplit("/", 1)[-1].casefold() == LEGACY_INPAINT_FILENAME.casefold():
            raise AnimaReferenceError(
                "anima_inpaint_retired",
                "This workflow records a retired Kohya inpaint patch. Select Kawai Inpaint in a new workflow.",
            )
