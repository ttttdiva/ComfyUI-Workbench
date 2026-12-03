"""未昇格の Pika 6 NFE + Relay 固定 Source 契約。

出典: tazmannner/ComfyUI-H3-RelayHires revision 6522864d6cda72ae133de555385a2ba7d6844955,
example_workflows/1_B_relay_hires_PIKA6STEP.json SHA-256:
3e107978f00a2a813393b15a532854aa1104b974d3d7c64a32dfaab3c677b822.
4_B SHA-256: 7928604d21867c33d6e02ce7c19d59b81c0044eb33bbae56690eb4071adeb1f8;
追加処理は非対応。原例 1344x768 から比較候補 960x544 に変更し、
未知の FastDeropeTAELoader は core VAELoader taeh3 に置換した。
実機・品質・Registry・モデル実 SHA の認定は別途必要。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

RECIPE_ID = "h3-pika-relay-fl2va-960-v1"
RECIPE_SHA256 = "232f15fd7479290dfc0d02d45d87b27f3bea77a5fd8c2829f482c445e40956ae"
RECIPE_PATH = Path(__file__).parent / "data" / "h3_pika_relay_candidate_v1.json"
PIKA_LORA_SHA256 = "cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7"
MODEL_FAMILY_SHA256 = "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"
_ROLES = {"T2VA": (), "FL2VA": ("first_frame", "last_frame")}
_SAFE = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*\Z")


class PikaRelayContractError(ValueError):
    """固定候補または許可された binding と不一致。"""


def _equal(a: Any, b: Any) -> bool:
    try:
        return json.dumps(a, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
            b, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (ValueError, TypeError):
        return False


def build_pika_relay_candidate(
    *, recipe_id: str = RECIPE_ID, method: str = "pika_h3_flex"
) -> dict[str, Any]:
    if recipe_id != RECIPE_ID or method != "pika_h3_flex":
        raise PikaRelayContractError("unsupported recipe or method")
    raw = RECIPE_PATH.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != RECIPE_SHA256:
        raise PikaRelayContractError("source hash mismatch")
    return json.loads(raw)


def candidate_runtime_bindings(
    *, recipe_id: str = RECIPE_ID, method: str = "pika_h3_flex"
) -> dict[str, Any]:
    build_pika_relay_candidate(recipe_id=recipe_id, method=method)
    seed = {"node_id": "7", "input_name": "noise_seed"}
    return {
        "seed": seed,
        "candidate_recipe_id": RECIPE_ID,
        "candidate_generation_method": "pika_h3_flex",
        "candidate_seed_targets": [seed.copy(), {"node_id": "18", "input_name": "seed"}],
        "candidate_outputs": {"preview": "14", "final": "21"},
        "candidate_canvas": {
            "source_node_id": "6",
            "relay_node_id": "18",
            "scale": 2,
            "width": 960,
            "height": 544,
            "length": 124,
            "fps": 24,
        },
        "candidate_prompt_targets": [{"node_id": "6", "input_name": "prompt"}],
        "candidate_conditioning_consumers": [
            {"node_id": "10", "input_name": "conditioning"},
            {"node_id": "18", "input_name": "positive"},
        ],
        "candidate_modes": ["T2VA", "FL2VA"],
        "candidate_source_sha256": RECIPE_SHA256,
    }


def validate_candidate_metadata(
    metadata: Any, *, recipe_id: str = RECIPE_ID, method: str = "pika_h3_flex"
) -> None:
    if not _equal(metadata, candidate_runtime_bindings(recipe_id=recipe_id, method=method)):
        raise PikaRelayContractError("metadata mismatch")


def validate_pika_relay_candidate(
    graph: Any, *, recipe_id: str = RECIPE_ID, method: str = "pika_h3_flex"
) -> None:
    if not _equal(graph, build_pika_relay_candidate(recipe_id=recipe_id, method=method)):
        raise PikaRelayContractError("template mismatch")


def validate_bound_pika_relay_candidate(
    graph: Any,
    *,
    mode: str,
    prompt: str,
    seed: int,
    output_prefixes: dict[str, str],
    image_files: dict[str, str] | None = None,
    audio: bool = True,
) -> None:
    """検証値は全て信頼済み worker から渡し、graph 自身から推測しない。"""
    expected = build_pika_relay_candidate()
    if mode not in _ROLES or not isinstance(prompt, str) or len(prompt) > 20000 or "\x00" in prompt:
        raise PikaRelayContractError("mode or prompt invalid")
    if type(seed) is not int or not 0 <= seed <= 2**53 - 1 or type(audio) is not bool:
        raise PikaRelayContractError("seed or audio invalid")
    if type(output_prefixes) is not dict or set(output_prefixes) != {"14", "21"}:
        raise PikaRelayContractError("prefix bindings invalid")
    if (
        any(
            type(v) is not str or len(v) > 240 or not _SAFE.fullmatch(v)
            for v in output_prefixes.values()
        )
        or output_prefixes["14"] == output_prefixes["21"]
    ):
        raise PikaRelayContractError("prefix invalid")
    if image_files is None:
        image_files = {}
    if type(image_files) is not dict or set(image_files) != set(_ROLES[mode]):
        raise PikaRelayContractError("image roles invalid")
    for role, filename in image_files.items():
        if type(filename) is not str or not re.fullmatch(
            r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*\.(?:png|jpg|jpeg|webp)", filename
        ):
            raise PikaRelayContractError("staged image name invalid")
        node = "__studio_h3_load_" + role
        expected[node] = {"class_type": "LoadImage", "inputs": {"image": filename}}
        expected["6"]["inputs"][role] = [node, 0]
    expected["6"]["inputs"]["prompt"] = prompt
    expected["7"]["inputs"]["noise_seed"] = seed
    expected["18"]["inputs"]["seed"] = seed
    for node in ("14", "21"):
        expected[node]["inputs"]["filename_prefix"] = output_prefixes[node]
        if not audio:
            del expected[node]["inputs"]["audio"]
    if not _equal(graph, expected):
        raise PikaRelayContractError("bound graph mismatch")


def validate_t2va_runtime_graph(graph: Any, *, mode: str = "T2VA") -> None:
    """履歴の型付き実行値を固定 T2VA graph 全体と照合する。入力資産の証明には使わない。"""
    if mode != "T2VA" or not isinstance(graph, dict):
        raise PikaRelayContractError("runtime mode is not T2VA")
    try:
        prompt = graph["6"]["inputs"]["prompt"]
        seed = graph["7"]["inputs"]["noise_seed"]
        finish_seed = graph["18"]["inputs"]["seed"]
        prefixes = {node: graph[node]["inputs"]["filename_prefix"] for node in ("14", "21")}
        audio_states = ["audio" in graph[node]["inputs"] for node in ("14", "21")]
        if not isinstance(prompt, str) or not prompt.strip() or prompt != prompt.strip():
            raise PikaRelayContractError("runtime prompt invalid")
        if (
            type(seed) is not int
            or type(finish_seed) is not int
            or seed != finish_seed
            or audio_states[0] != audio_states[1]
        ):
            raise PikaRelayContractError("runtime seed or audio mismatch")
        validate_bound_pika_relay_candidate(
            graph,
            mode="T2VA",
            prompt=prompt,
            seed=seed,
            output_prefixes=prefixes,
            image_files={},
            audio=audio_states[0],
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise PikaRelayContractError("runtime graph malformed") from exc


def candidate_workflow_definition():
    """Registry 用の未検証 definition。登録や有効化は行わない。"""
    from .workflow import WorkflowDefinitionInput

    graph = build_pika_relay_candidate()
    models = [
        graph[node]["inputs"][key]
        for node, key in (
            ("1", "unet_name"),
            ("3", "clip_name"),
            ("4", "vae_name"),
            ("5", "vae_name"),
            ("15", "lora_name"),
            ("17", "vae_name"),
            ("22", "lora_name"),
        )
    ]
    return WorkflowDefinitionInput(
        name=RECIPE_ID,
        description="未受入のPika 6 NFE + Relay固定候補",
        output_slots=("preview", "final"),
        required_models=tuple(models),
        required_custom_nodes=("DaSiWa_EnhancedVideoCombine", "H3RelayHires"),
        runtime_bindings=candidate_runtime_bindings(),
        graph_template=copy.deepcopy(graph),
    )
