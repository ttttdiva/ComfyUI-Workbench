"""SnapRef releaseとlive inventoryの独立したfail-closed契約。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

RELEASE_REVISION = "b0305384815f16db9c9bd2572fd78191eca5a69a"
V2S_REVISION = "c6545c1c278fe15018c5a8bf3a23c6e99810a6cb"
V2S_MODE = "anima_snapref_v2s"
V2S_ADAPTER_ID = "snapref_v2s_pre1_bf16"
V2S_MODES = ("Character & Style", "Character", "Style")
V2S_MAX_REFERENCES = 8
V2S_SETTING_KEYS = frozenset({"snapref_mode", "snapref_fidelity", *(f"snapref_strength_{i}" for i in range(1, 9))})
ADAPTERS = {
    V2S_ADAPTER_ID: ("snapref_v2s_pre1.safetensors", 543395968, "95f91797827cbf5efd86e29fac5b2646df1505d46acb20f913877b3c9a429609"),
    "snapref_v2s_pre1_fp8": ("snapref_v2s_pre1_fp8.safetensors", 278127904, "55a429f078d74f3e144a89d14aaaaedbd9f51c2ac598728f8f0135a6e67a1600"),
    "snapref_v1b_bf16": ("snapref_v1b.safetensors", 910324208, "a64f273a51c2f1db3e484507d8d4e74e1c98f74e2f4810cd1a86293a89599fc3"),
    "snapref_v1b_fp8": ("snapref_v1b_fp8.safetensors", 460246968, "b2929430778c7470b3624f00c91d1ad8b24eaa6e03b46f1fb6174b92e7d06f25"),
}
SNAPREF_MODE = "anima_snapref_char"
SNAPREF_ADAPTER_ID = "snapref_v1b_bf16"
REQUIRED_INPUTS = {
    "LoadImage": frozenset({"image"}),
    "SnapRef": frozenset({"model", "clip", "vae", "image", "adapter", "mode", "ref_in_uncond", "ref_megapixels", "strength", "ref_caption", "ref_guidance_on", "ref_guidance", "ref_end"}),
}


@dataclass(frozen=True)
class SnapRefReadiness:
    ready: bool
    reason: str
    message: str
    adapter_name: str | None = None


def inspect_snapref(capabilities: Any, adapter_id: str) -> SnapRefReadiness:
    """live nodeとenumの利用可能性を確認する。生成品質の保証ではない。"""
    def unavailable(reason: str, message: str) -> SnapRefReadiness:
        return SnapRefReadiness(False, reason, message)

    if adapter_id not in ADAPTERS:
        return unavailable("snapref_adapter_unknown", "Unsupported SnapRef adapter.")
    if getattr(capabilities, "available", False) is not True:
        return unavailable("snapref_inventory_unavailable", "ComfyUI inventory is unavailable.")
    raw_classes = getattr(capabilities, "node_classes", ())
    classes = set(raw_classes) if isinstance(raw_classes, (tuple, list, set, frozenset)) else set()
    inputs = getattr(capabilities, "node_inputs", {}) or {}
    enums = getattr(capabilities, "node_input_enums", {}) or {}
    if not isinstance(inputs, Mapping) or not isinstance(enums, Mapping):
        return unavailable("snapref_schema_unavailable", "SnapRef input schema is unavailable.")
    for node, required in REQUIRED_INPUTS.items():
        actual = inputs.get(node, ())
        if node not in classes or not isinstance(actual, (tuple, list, set, frozenset)) or not required.issubset(actual):
            return unavailable("snapref_schema_unavailable", f"Compatible {node} inputs are unavailable.")
    fields = enums.get("SnapRef", {})
    modes = fields.get("mode", ()) if isinstance(fields, Mapping) else ()
    if not isinstance(modes, (tuple, list)) or "char" not in modes:
        return unavailable("snapref_mode_unavailable", "SnapRef char mode is unavailable.")
    filename = ADAPTERS[adapter_id][0]
    names = fields.get("adapter", ())
    if not isinstance(names, (tuple, list)) or filename not in names:
        return unavailable("snapref_adapter_unavailable", "The exact SnapRef adapter enum is unavailable.")
    return SnapRefReadiness(True, "", "SnapRef char and adapter are available.", filename)


def inspect_snapref_v2s(capabilities: Any) -> SnapRefReadiness:
    """PRE1 requires the Simple node and all eight ordered reference slots."""
    if getattr(capabilities, "available", False) is not True:
        return SnapRefReadiness(False, "snapref_inventory_unavailable", "ComfyUI inventory is unavailable.")
    node = "SnapRefSimple"
    required = {"model", "clip", "vae", "adapter", "mode", "reference", "strength", "fidelity"}
    required.update(f"{field}_{i}" for i in range(2, V2S_MAX_REFERENCES + 1) for field in ("reference", "strength"))
    inputs = (getattr(capabilities, "node_inputs", {}) or {}).get(node, ())
    if node not in getattr(capabilities, "node_classes", ()) or not required.issubset(inputs):
        return SnapRefReadiness(False, "snapref_schema_unavailable", "SnapRef v2s Simple node is unavailable.")
    fields = (getattr(capabilities, "node_input_enums", {}) or {}).get(node, {})
    if not set(V2S_MODES).issubset(fields.get("mode", ())):
        return SnapRefReadiness(False, "snapref_mode_unavailable", "SnapRef v2s modes are unavailable.")
    filename = ADAPTERS[V2S_ADAPTER_ID][0]
    if filename not in fields.get("adapter", ()):
        return SnapRefReadiness(False, "snapref_adapter_unavailable", "SnapRef v2s BF16 adapter is unavailable.")
    return SnapRefReadiness(True, "", "SnapRef v2s PRE1 is available.", filename)
