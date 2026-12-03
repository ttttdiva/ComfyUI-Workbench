"""Hash-pinned source candidate for an H3 Relay composite profile.

This profile is inactive until Registry, dependency and runtime gates pass.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .h3_video_vae import OFFICIAL, bind_video_vae, normalize_video_vae_for_validation

RECIPE_ID = "h3-relay-candidate-v1"
LANCZOS_RECIPE_ID = "h3-relay-lanczos-candidate-v1"
RELAY_RECIPE_IDS = frozenset((RECIPE_ID, LANCZOS_RECIPE_ID))
RECIPE_SHA256 = "9f4cb7d3560a496dc8c44550c3baf6f7477adacfbadd7da76b432b3aca78bbda"
RECIPE_PATH = Path(__file__).parent / "data" / "h3_relay_candidate_v1.json"
BASE_RECIPE_ID = "h3-base-candidate-v1"
BASE_RECIPE_SHA256 = "bf7f36d02e385ab9ab2192d98069c06bce0ae39ae451b222079c85e43cdb5ed3"
BASE_RECIPE_PATH = Path(__file__).parent / "data" / "h3_base_candidate_v1.json"


class RelayContractError(ValueError):
    """Untrusted recipe or unsupported selection."""


@dataclass(frozen=True)
class RelayCandidate:
    graph: dict[str, Any]
    preview_output_node: str | None
    final_output_node: str
    recipe_id: str = RECIPE_ID


def build_relay_candidate(*, recipe_id: str, method: Literal["h3", "h3_fast_tail"], seed: int,
                          upscale_model: object = None, video_vae_id: str = OFFICIAL) -> RelayCandidate:
    """Instantiate only the pinned candidate, never caller-provided graph edges.

    Output node identities are explicit; Registry must still validate the final
    immutable graph/version and runtime capability before promotion.
    """
    if recipe_id not in (*RELAY_RECIPE_IDS, BASE_RECIPE_ID) or method not in ("h3", "h3_fast_tail"):
        raise RelayContractError("unknown recipe or unsupported method")
    if upscale_model is not None:
        raise RelayContractError("external upscaler extension is not verified")
    if type(seed) is not int or not 0 <= seed <= 0xffffffffffffffff:
        raise RelayContractError("invalid seed")
    path, expected = (RECIPE_PATH, RECIPE_SHA256) if recipe_id in RELAY_RECIPE_IDS else (BASE_RECIPE_PATH, BASE_RECIPE_SHA256)
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RelayContractError("candidate recipe hash mismatch")
    graph = json.loads(raw)
    if recipe_id == LANCZOS_RECIPE_ID:
        graph["18"]["inputs"]["upscaler"] = "lanczos"
    graph["7"]["inputs"]["noise_seed"] = seed
    if recipe_id in RELAY_RECIPE_IDS:
        graph["18"]["inputs"]["seed"] = seed
    if method == "h3_fast_tail":
        graph["8"] = {"class_type": "H3FastTailSampler", "inputs": {
            "decide_above": 0.79, "tail_steps": 4, "tail_solver": "dpmpp_2m_flow"}}
    try:
        graph = bind_video_vae(graph, "relay", video_vae_id)
    except ValueError as exc:
        raise RelayContractError("invalid video VAE selection or graph") from exc
    return RelayCandidate(graph=graph, preview_output_node="14" if recipe_id in RELAY_RECIPE_IDS else None, final_output_node="21" if recipe_id in RELAY_RECIPE_IDS else "14", recipe_id=recipe_id)



def candidate_runtime_bindings(*, recipe_id: str, method: str, video_vae_id: str = OFFICIAL) -> dict[str, Any]:
    """Return immutable Registry metadata; identity must come from the Registry."""
    build_relay_candidate(recipe_id=recipe_id, method=method, seed=0, video_vae_id=video_vae_id)
    relay = recipe_id in RELAY_RECIPE_IDS
    seed = {"node_id": "7", "input_name": "noise_seed"}
    canvas: dict[str, Any] = {"source_node_id": "6", "scale": 2 if relay else 1,
                              "width": 960, "height": 544, "length": 124, "fps": 24}
    if relay:
        canvas["relay_node_id"] = "18"
    result = {"seed": seed, "candidate_recipe_id": recipe_id, "candidate_generation_method": method,
            "candidate_seed_targets": [seed.copy(), *([{"node_id": "18", "input_name": "seed"}] if relay else [])],
            "candidate_outputs": {"preview": "14", "final": "21" if relay else "14"},
            "candidate_canvas": canvas}
    if video_vae_id != OFFICIAL:
        result["video_vae_id"] = video_vae_id
    return result


def validate_candidate_metadata(metadata: Any, *, recipe_id: str, method: str, video_vae_id: str = OFFICIAL) -> None:
    """Validate server-owned bindings exactly; never derive identity from client data."""
    expected = candidate_runtime_bindings(recipe_id=recipe_id, method=method, video_vae_id=video_vae_id)
    if not isinstance(metadata, dict) or set(metadata) != set(expected) or not _json_equal(metadata, expected):
        raise RelayContractError("candidate metadata mismatch")


def _json_equal(left: Any, right: Any) -> bool:
    try:
        return json.dumps(left, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(right, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return False


def validate_relay_candidate(graph: Any, *, recipe_id: str, method: str, video_vae_id: str = OFFICIAL) -> None:
    """Recognize only an exact pinned Registry graph at seed zero."""
    expected = build_relay_candidate(recipe_id=recipe_id, method=method, seed=0).graph
    try:
        normalized = normalize_video_vae_for_validation(graph, "relay", video_vae_id)
    except (ValueError, TypeError) as exc:
        raise RelayContractError("candidate graph mismatch") from exc
    if not isinstance(graph, dict) or not _json_equal(normalized, expected):
        raise RelayContractError("candidate graph mismatch")


def validate_bound_relay_candidate(graph: Any, *, recipe_id: str, method: str,
                                   output_prefixes: dict[str, str] | None = None,
                                   video_vae_id: str = OFFICIAL) -> None:
    """Validate permitted runtime bindings against the entire pinned template.

    output_prefixes is an exact node-ID mapping constructed by the trusted
    worker, never supplied directly by a client. Omit it for template prefixes.
    """
    expected = build_relay_candidate(recipe_id=recipe_id, method=method, seed=0).graph
    if not isinstance(graph, dict):
        raise RelayContractError("bound graph is invalid")
    try:
        copied = normalize_video_vae_for_validation(graph, "relay", video_vae_id)
    except (ValueError, TypeError) as exc:
        raise RelayContractError("bound graph is invalid") from exc
    relay = recipe_id in RELAY_RECIPE_IDS
    node_ids = ("14", "21") if relay else ("14",)
    try:
        source = copied["6"]["inputs"]
        prompt = source["prompt"]
        if not isinstance(prompt, str) or len(prompt) > 20000 or "\x00" in prompt:
            raise RelayContractError("prompt is invalid")
        for key, value in (("width", 960), ("height", 544), ("length", 124)):
            if type(source[key]) is not int or source[key] != value:
                raise RelayContractError("source canvas is not certified")
        seed = copied["7"]["inputs"]["noise_seed"]
        if type(seed) is not int or not 0 <= seed <= 0xffffffffffffffff:
            raise RelayContractError("seed is invalid")
        if relay:
            finish = copied["18"]["inputs"]
            if type(finish["seed"]) is not int or finish["seed"] != seed:
                raise RelayContractError("relay seed differs")
            for key, value in (("width", 1920), ("height", 1088)):
                if type(finish[key]) is not int or finish[key] != value:
                    raise RelayContractError("relay canvas is not certified")
            finish["seed"] = 0
        copied["7"]["inputs"]["noise_seed"] = 0
        source["prompt"] = ""
        if output_prefixes is None:
            output_prefixes = {node: expected[node]["inputs"]["filename_prefix"] for node in node_ids}
        if not isinstance(output_prefixes, dict) or set(output_prefixes) != set(node_ids):
            raise RelayContractError("output prefix bindings are invalid")
        if relay and output_prefixes["14"] == output_prefixes["21"]:
            raise RelayContractError("preview and final prefixes must differ")
        audio_states = []
        for node in node_ids:
            fields = copied[node]["inputs"]
            prefix = output_prefixes[node]
            if not isinstance(prefix, str) or len(prefix) > 240 or not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", prefix):
                raise RelayContractError("output prefix is unsafe")
            if fields["filename_prefix"] != prefix:
                raise RelayContractError("output prefix mismatch")
            if type(fields["frame_rate"]) not in (int, float) or fields["frame_rate"] != 24:
                raise RelayContractError("frame rate is not certified")
            fields["frame_rate"] = expected[node]["inputs"]["frame_rate"]
            audio_states.append("audio" in fields)
            if "audio" not in fields:
                fields["audio"] = expected[node]["inputs"]["audio"]
            fields["filename_prefix"] = expected[node]["inputs"]["filename_prefix"]
        if len(set(audio_states)) != 1:
            raise RelayContractError("encoder audio controls disagree")
    except (KeyError, TypeError, IndexError) as exc:
        raise RelayContractError("bound graph shape is invalid") from exc
    if not _json_equal(copied, expected):
        raise RelayContractError("bound graph differs from certified template")

def candidate_workflow_definition(*, recipe_id: str, method: Literal["h3", "h3_fast_tail"], video_vae_id: str = OFFICIAL):
    """Build an inactive Registry definition; caller owns registration and promotion."""
    from .workflow import WorkflowDefinitionInput

    candidate = build_relay_candidate(recipe_id=recipe_id, method=method, seed=0, video_vae_id=video_vae_id)
    custom_nodes = ["DaSiWa_EnhancedVideoCombine"]
    if method == "h3_fast_tail":
        custom_nodes.append("H3FastTailSampler")
    if recipe_id in RELAY_RECIPE_IDS:
        custom_nodes.append("H3RelayHires")
    graph = candidate.graph
    required_models = [graph["1"]["inputs"]["unet_name"], graph["3"]["inputs"]["clip_name"],
                       graph["4"]["inputs"]["vae_name"], graph["5"]["inputs"]["vae_name"]]
    if recipe_id in RELAY_RECIPE_IDS:
        required_models.extend([graph["15"]["inputs"]["lora_name"], graph["17"]["inputs"]["vae_name"]])
    return WorkflowDefinitionInput(
        name=f"{recipe_id}-{method}",
        description="未検証のH3固定graph候補",
        output_slots=("preview", "final") if candidate.preview_output_node else ("final",),
        required_models=tuple(required_models),
        required_custom_nodes=tuple(custom_nodes),
        runtime_bindings=candidate_runtime_bindings(recipe_id=recipe_id, method=method, video_vae_id=video_vae_id),
        graph_template=candidate.graph,
    )
