"""Server-owned MiniMax H3 execution graph hydration for verified workflows."""

from __future__ import annotations

import copy
import hashlib
import math
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

from .comfy import MMH3_UPSCALE_CERTIFIED_PROFILE
from .domain import ScopeContext
from .h3_character_swap import character_swap_requested
from .security import reject_secret_or_path

CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
H3_FPS = 24
H3_VIDEO_DENOISE_FIXED = 1.0
# ``v1`` is retained as a historical identifier for persisted provenance, but
# is deliberately no longer accepted by the transform: its fixed spatial
# tiling produced repeated content in the runtime quality gate.  The certified
# path is whole-frame (temporal splitting remains enabled) until a new,
# reference-aware tile profile is independently verified.
H3_UPSCALE_PROFILE_V1 = "mmh3_2x_balanced_v1"
H3_UPSCALE_PROFILE_V2 = MMH3_UPSCALE_CERTIFIED_PROFILE
# The only whole-frame visual acceptance evidence currently covers a 1536px
# square target.  Keep larger/unknown canvases fail-closed until a certified
# tiled profile (or additional whole-frame evidence) exists.
H3_UPSCALE_V2_MAX_TARGET_WIDTH = 1536
H3_UPSCALE_V2_MAX_TARGET_HEIGHT = 1536
_REFERENCE_SLOT = re.compile(r"^(picture|video|audio)_(\d+)$")
_FORBIDDEN_COMFY_FILENAME = re.compile(r"^(?:ast_|outv_)")
_REFERENCE_DYNAMIC_GROUPS = ("ref_images", "ref_videos", "ref_video_audios", "ref_audios")
_NATIVE_H3_CONDITIONING_CLASSES = frozenset(
    {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
)
_NATIVE_H3_DIRECTOR_CLASSES = frozenset(
    {"MiniMaxH3Director", "MiniMaxH3DirectorGuide"}
)


class H3ExecutionError(Exception):
    """H3 graph binding or media staging failure."""


def _graph_reference(
    graph: Mapping[str, Any],
    value: Any,
    *,
    label: str,
    expected_node: str | None = None,
    expected_output: int | None = None,
) -> list[Any]:
    """Validate and normalize an API-format graph edge.

    Comfy's API graph represents an input edge as ``[node_id, output_index]``.
    The native H3 transform only accepts concrete references to nodes that are
    actually present in the graph.  Keeping this check in one place prevents a
    malformed edge from being copied into an injected MMH3 node and producing
    a less actionable Comfy error later in the worker.
    """

    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise H3ExecutionError(f"H3 upscale {label} edge is missing or invalid")
    node_id, output_index = value
    if not isinstance(node_id, str) or node_id not in graph:
        raise H3ExecutionError(f"H3 upscale {label} edge targets a missing node")
    if isinstance(output_index, bool) or not isinstance(output_index, int) or output_index < 0:
        raise H3ExecutionError(f"H3 upscale {label} edge has an invalid output")
    if expected_node is not None and node_id != expected_node:
        raise H3ExecutionError(f"H3 upscale {label} edge targets the wrong node")
    if expected_output is not None and output_index != expected_output:
        raise H3ExecutionError(f"H3 upscale {label} edge targets the wrong output")
    return [node_id, output_index]


def _upscale_node_id(graph: Mapping[str, Any], suffix: str) -> str:
    """Return a collision-free, server-owned node id for injected nodes."""

    base = f"__studio_h3_upscale_{suffix}"
    candidate = base
    counter = 1
    while candidate in graph:
        candidate = f"{base}_{counter}"
        counter += 1
    return candidate


def _validate_h3_dimension(value: Any, *, label: str) -> int:
    """Require a concrete, positive 32px-aligned H3 dimension."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value % CANVAS_MULTIPLE:
        raise H3ExecutionError(f"H3 upscale base {label} must be a positive 32px-aligned integer")
    return value


def _validate_v2_conditioning_shape(h3_node: Mapping[str, Any]) -> None:
    """Keep the certified whole-frame envelope to tested reference shapes."""

    class_type = str(h3_node.get("class_type"))
    inputs = h3_node.get("inputs")
    if not isinstance(inputs, Mapping):
        raise H3ExecutionError("H3 upscale conditioning node inputs are invalid")
    if class_type == "MiniMaxH3ImageToVideo":
        # T2VA and one first-frame I2VA are the accepted whole-frame paths;
        # L2VA/dual-frame conditioning has not been visually certified.
        if inputs.get("last_frame") is not None:
            raise H3ExecutionError("H3 whole-frame v2 does not certify last-frame conditioning")
        if any(str(key).startswith("ref_") for key in inputs):
            raise H3ExecutionError("H3 whole-frame v2 does not accept reference inputs on a base node")
        return
    if class_type == "MiniMaxH3ReferenceToVideo":
        raise H3ExecutionError("H3 whole-frame v2 does not certify RF2VA reference conditioning")
    raise H3ExecutionError("H3 upscale conditioning node is not native H3")


def _native_h3_graph_contract_errors(graph: Any) -> list[str]:
    """Return structural errors for the server-owned native H3 graph shape.

    This probe intentionally stops at topology.  Native H3 registry rows may
    use runtime-bound dimensions, prompts, and dotted dynamic reference slots;
    those values are validated by the binder and worker.  In particular, the
    probe must not call the upscale transform because RF2VA is native H3 even
    though the currently certified whole-frame upscale profile rejects it.
    """

    if not isinstance(graph, Mapping) or not graph:
        return ["H3 native graph is not an API-format mapping"]
    if any(
        not isinstance(node_id, str)
        or not isinstance(node, Mapping)
        or not isinstance(node.get("class_type"), str)
        or not isinstance(node.get("inputs"), Mapping)
        for node_id, node in graph.items()
    ):
        return ["H3 native graph is not an API-format graph"]

    class_types = {str(node.get("class_type")) for node in graph.values()}
    forbidden_directors = sorted(class_types & _NATIVE_H3_DIRECTOR_CLASSES)
    if forbidden_directors:
        return [
            "H3 native graph must not contain DaSiWa Director/Guide nodes: "
            + ", ".join(forbidden_directors)
        ]

    conditioning_ids = [
        node_id
        for node_id, node in graph.items()
        if str(node.get("class_type")) in _NATIVE_H3_CONDITIONING_CLASSES
    ]
    if len(conditioning_ids) != 1:
        return [
            f"H3 native graph requires exactly one MiniMaxH3ImageToVideo or MiniMaxH3ReferenceToVideo (found {len(conditioning_ids)})"
        ]
    conditioning_id = conditioning_ids[0]
    conditioning_inputs = graph[conditioning_id].get("inputs")
    if isinstance(conditioning_inputs, Mapping):
        legacy_groups = [group for group in _REFERENCE_DYNAMIC_GROUPS if group in conditioning_inputs]
        if legacy_groups:
            return [
                f"H3 native graph must use flattened dotted dynamic inputs; legacy nested group {legacy_groups[0]!r} is unsupported"
            ]

    sampler_ids = _node_ids_by_class(graph, "SamplerCustomAdvanced")
    if len(sampler_ids) != 1:
        return [
            f"H3 native graph requires exactly one SamplerCustomAdvanced (found {len(sampler_ids)})"
        ]
    sampler_id = sampler_ids[0]
    sampler = graph[sampler_id]
    sampler_inputs = sampler.get("inputs")
    if not isinstance(sampler_inputs, Mapping):  # guarded above, kept explicit for type narrowing
        return ["H3 native sampler inputs are invalid"]
    try:
        _graph_reference(
            graph,
            sampler_inputs.get("latent_image"),
            label="native latent_image",
            expected_node=conditioning_id,
            expected_output=1,
        )
    except H3ExecutionError as exc:
        return [str(exc)]

    guider_ids = _node_ids_by_class(graph, "BasicGuider")
    if len(guider_ids) != 1:
        return [
            f"H3 native graph requires exactly one BasicGuider (found {len(guider_ids)})"
        ]
    guider_id = guider_ids[0]
    guider = graph[guider_id]
    guider_inputs = guider.get("inputs")
    if not isinstance(guider_inputs, Mapping):  # guarded above, kept explicit for type narrowing
        return ["H3 native BasicGuider inputs are invalid"]

    try:
        _graph_reference(
            graph,
            sampler_inputs.get("guider"),
            label="native guider",
            expected_node=guider_id,
            expected_output=0,
        )
        _graph_reference(
            graph,
            guider_inputs.get("conditioning"),
            label="native conditioning",
            expected_node=conditioning_id,
            expected_output=0,
        )
        # These four inputs are deliberately checked as graph edges but not
        # tied to particular loader class names.  The canonical workflows
        # insert model/scheduler nodes (and Character Swap can insert a LoRA
        # model node) without changing the native H3 topology.
        _graph_reference(graph, guider_inputs.get("model"), label="native model")
        for input_name in ("noise", "sampler", "sigmas"):
            _graph_reference(
                graph,
                sampler_inputs.get(input_name),
                label=f"native {input_name}",
            )
    except H3ExecutionError as exc:
        return [str(exc)]

    def _matching_decode(node: Any, class_type: str) -> bool:
        if not isinstance(node, Mapping) or str(node.get("class_type")) != class_type:
            return False
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            return False
        samples = inputs.get("samples")
        return (
            isinstance(samples, (list, tuple))
            and len(samples) == 2
            and samples[0] == sampler_id
            and isinstance(samples[1], int)
            and not isinstance(samples[1], bool)
            and samples[1] == 0
        )

    video_decode_nodes = _node_ids_by_class(graph, "VAEDecode")
    video_decode_ids = [
        node_id for node_id in video_decode_nodes if _matching_decode(graph[node_id], "VAEDecode")
    ]
    if len(video_decode_nodes) != 1 or len(video_decode_ids) != 1:
        return [
            f"H3 native graph requires exactly one VAEDecode from sampler output 0 (found {len(video_decode_ids)})"
        ]

    # Official native H3 I2V and Ref2VA workflows both decode the packed H3
    # latent through one VAEDecodeAudio.  Do not inspect reference audio
    # bindings here: Character Swap intentionally leaves ref_video_audios and
    # ref_audios unbound while still using the canonical generated-audio decode.
    audio_decode_nodes = _node_ids_by_class(graph, "VAEDecodeAudio")
    audio_decode_ids = [
        node_id
        for node_id in audio_decode_nodes
        if _matching_decode(graph[node_id], "VAEDecodeAudio")
    ]
    if len(audio_decode_nodes) != 1 or len(audio_decode_ids) != 1:
        return [
            f"H3 native graph requires exactly one VAEDecodeAudio from sampler output 0 (found {len(audio_decode_ids)})"
        ]
    return []


def validate_native_h3_graph_contract(graph: Any) -> list[str]:
    """Validate native H3 topology without mutating or profile-checking it.

    The returned list follows :func:`validate_h3_native_graph`: an empty list
    attests the canonical native topology, and a non-empty list explains why
    the graph cannot receive the internal native marker.
    """

    return _native_h3_graph_contract_errors(graph)


# Short aliases make the topology probe convenient for internal callers while
# keeping the descriptive public name available to registry and contract code.
validate_native_h3_graph = validate_native_h3_graph_contract


def is_native_h3_graph(graph: Any) -> bool:
    """Return whether ``graph`` satisfies the native H3 topology contract."""

    return not validate_native_h3_graph_contract(graph)


def inject_h3_ultimate_upscale(
    graph: Mapping[str, Any],
    *,
    enabled: bool = True,
    profile: str = H3_UPSCALE_PROFILE_V2,
    base_width: int | None = None,
    base_height: int | None = None,
    enforce_profile_limits: bool = True,
) -> dict[str, Any]:
    """Inject the fixed MMH3 latent upscale profile into a native H3 graph.

    The transform deliberately discovers the native H3 conditioning,
    ``SamplerCustomAdvanced``, ``BasicGuider`` and both decode edges by their
    graph topology.  No node ids are assumed and no DaSiWa Director graph is
    accepted.  The input mapping is deep-copied before any changes, so callers
    can safely reuse a verified workflow template and the disabled path is
    byte-for-byte structurally unchanged.  The native H3 node and sampler
    remain at the base canvas; a server-owned target-canvas clone is used only
    as MMH3's conditioning edge.

    ``profile`` and all MMH3 parameters are server-owned.  The certified v2
    profile intentionally leaves ``spatial_split_param`` disconnected: the
    runtime quality gate showed that the old fixed tile profile repeats a
    text-only H3 scene across tiles.  The optional base dimensions are an
    internal assertion for callers that already resolved dimensions; when
    omitted they are read from the native H3 node.  ``enforce_profile_limits``
    is only disabled by the server's immutable registry topology probe; worker
    execution always keeps it enabled.
    """

    if not isinstance(graph, Mapping):
        raise H3ExecutionError("H3 upscale graph is invalid")
    if not isinstance(enabled, bool):
        raise H3ExecutionError("H3 upscale enabled flag is invalid")
    if not isinstance(enforce_profile_limits, bool):
        raise H3ExecutionError("H3 upscale profile-limit flag is invalid")
    copied = copy.deepcopy(dict(graph))
    if not enabled:
        return copied
    if profile != H3_UPSCALE_PROFILE_V2:
        raise H3ExecutionError("unsupported H3 upscale profile")
    if not copied or any(
        not isinstance(node_id, str)
        or not isinstance(node, Mapping)
        or not isinstance(node.get("class_type"), str)
        or not isinstance(node.get("inputs"), Mapping)
        for node_id, node in copied.items()
    ):
        raise H3ExecutionError("H3 upscale graph is not an API-format graph")

    # A Generation Studio native graph has exactly one conditioning node.  In
    # particular, do not broaden this contract to DaSiWa's Director/Guide
    # nodes, which expose a different topology and conditioning metadata.
    h3_nodes = [
        node_id
        for node_id, node in copied.items()
        if isinstance(node, Mapping)
        and str(node.get("class_type"))
        in {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
    ]
    if len(h3_nodes) != 1:
        raise H3ExecutionError(
            f"H3 upscale requires exactly one native H3 conditioning node (found {len(h3_nodes)})"
        )
    h3_node_id = str(h3_nodes[0])
    h3_node = copied[h3_node_id]
    if not isinstance(h3_node, Mapping) or not isinstance(h3_node.get("inputs"), Mapping):
        raise H3ExecutionError("H3 upscale conditioning node is invalid")
    h3_inputs = h3_node["inputs"]
    if enforce_profile_limits:
        _validate_v2_conditioning_shape(h3_node)

    graph_width = _validate_h3_dimension(h3_inputs.get("width"), label="width")
    graph_height = _validate_h3_dimension(h3_inputs.get("height"), label="height")
    if base_width is not None:
        asserted_width = _validate_h3_dimension(base_width, label="width")
        if asserted_width != graph_width:
            raise H3ExecutionError("H3 upscale base width does not match the conditioning node")
    if base_height is not None:
        asserted_height = _validate_h3_dimension(base_height, label="height")
        if asserted_height != graph_height:
            raise H3ExecutionError("H3 upscale base height does not match the conditioning node")
    target_width = graph_width * 2
    target_height = graph_height * 2
    if target_width % CANVAS_MULTIPLE or target_height % CANVAS_MULTIPLE:
        # This is implied by the base validation, but keeping the explicit
        # guard makes the fixed-profile invariant obvious and future-proof.
        raise H3ExecutionError("H3 upscale target dimensions are not 32px-aligned")
    if enforce_profile_limits and (
        target_width != H3_UPSCALE_V2_MAX_TARGET_WIDTH
        or target_height != H3_UPSCALE_V2_MAX_TARGET_HEIGHT
    ):
        raise H3ExecutionError(
            "H3 whole-frame v2 currently certifies only a 1536x1536 target canvas; use a verified profile"
        )

    def _matching_h3_latent_sampler(node_id: str, node: Any) -> bool:
        if not isinstance(node, Mapping) or str(node.get("class_type")) != "SamplerCustomAdvanced":
            return False
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            return False
        latent_image = inputs.get("latent_image")
        return (
            isinstance(latent_image, (list, tuple))
            and len(latent_image) == 2
            and latent_image[0] == h3_node_id
            and isinstance(latent_image[1], int)
            and not isinstance(latent_image[1], bool)
            and latent_image[1] == 1
        )

    sampler_ids = [node_id for node_id, node in copied.items() if _matching_h3_latent_sampler(str(node_id), node)]
    if len(sampler_ids) != 1:
        raise H3ExecutionError(
            f"H3 upscale requires exactly one SamplerCustomAdvanced for native H3 latent (found {len(sampler_ids)})"
        )
    sampler_id = str(sampler_ids[0])
    sampler_node = copied[sampler_id]
    if not isinstance(sampler_node, Mapping) or not isinstance(sampler_node.get("inputs"), Mapping):
        raise H3ExecutionError("H3 upscale sampler node is invalid")
    sampler_inputs = sampler_node["inputs"]

    guider_edge = _graph_reference(copied, sampler_inputs.get("guider"), label="guider", expected_output=0)
    guider_id = guider_edge[0]
    guider_node = copied.get(guider_id)
    if not isinstance(guider_node, Mapping) or str(guider_node.get("class_type")) != "BasicGuider":
        raise H3ExecutionError("H3 upscale requires a BasicGuider on the native H3 sampler")
    guider_inputs = guider_node.get("inputs")
    if not isinstance(guider_inputs, Mapping):
        raise H3ExecutionError("H3 upscale BasicGuider inputs are invalid")

    # The canonical native graph's positive conditioning is output 0 of the
    # H3 node.  This also rejects a CFGGuider or a guider wired to another
    # prompt branch instead of silently guessing a replacement edge.
    conditioning_edge = _graph_reference(
        copied,
        guider_inputs.get("conditioning"),
        label="conditioning",
        expected_node=h3_node_id,
        expected_output=0,
    )
    model_edge = _graph_reference(copied, guider_inputs.get("model"), label="model")
    noise_edge = _graph_reference(copied, sampler_inputs.get("noise"), label="noise")
    sampler_edge = _graph_reference(copied, sampler_inputs.get("sampler"), label="sampler")
    sigmas_edge = _graph_reference(copied, sampler_inputs.get("sigmas"), label="sigmas")
    _graph_reference(
        copied,
        sampler_inputs.get("latent_image"),
        label="latent_image",
        expected_node=h3_node_id,
        expected_output=1,
    )

    def _matching_decode(node_id: str, node: Any, class_type: str) -> bool:
        if not isinstance(node, Mapping) or str(node.get("class_type")) != class_type:
            return False
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            return False
        samples = inputs.get("samples")
        return (
            isinstance(samples, (list, tuple))
            and len(samples) == 2
            and samples[0] == sampler_id
            and isinstance(samples[1], int)
            and not isinstance(samples[1], bool)
            and samples[1] == 0
        )

    video_decode_ids = [
        node_id for node_id, node in copied.items() if _matching_decode(str(node_id), node, "VAEDecode")
    ]
    if len(video_decode_ids) != 1:
        raise H3ExecutionError(
            f"H3 upscale requires exactly one VAEDecode for native H3 sampler (found {len(video_decode_ids)})"
        )
    audio_decode_ids = [
        node_id for node_id, node in copied.items() if _matching_decode(str(node_id), node, "VAEDecodeAudio")
    ]
    if len(audio_decode_ids) != 1:
        raise H3ExecutionError(
            f"H3 upscale requires exactly one VAEDecodeAudio for native H3 sampler (found {len(audio_decode_ids)})"
        )

    latent_params_id = _upscale_node_id(copied, "latent_params")
    temporal_params_id = _upscale_node_id(copied, "temporal_params")
    ultimate_id = _upscale_node_id(copied, "ultimate")
    copied[latent_params_id] = {
        "class_type": "MMH3LatentUpscaleWithModelParams",
        "inputs": {
            "model_name": "minimax_h3_latent_upscaler_3d_fp16.safetensors",
            "width": target_width,
            "height": target_height,
            "device": "cuda",
            "precision": "fp16",
        },
    }
    copied[temporal_params_id] = {
        "class_type": "MMH3TemporalSplitParams",
        "inputs": {
            "chunk_length": 85,
            "temporal_overlap": 17,
            "anchor_strength": 0.999,
        },
    }
    # MMH3's tile sampler must receive conditioning encoded for the target
    # canvas.  Do not resize the native conditioning node in-place: its AV
    # latent remains the base-resolution latent consumed by the original
    # ``SamplerCustomAdvanced`` path.  Instead clone the exact, already-bound
    # H3 node (including all reference edges) and change only its canvas
    # dimensions.  Deep-copying the node/input mapping is intentional here;
    # RF2VA bindings may contain server-created LoadVideo/GetVideoComponents
    # edges and must not alias the base node's input dictionary.
    target_conditioning_id = _upscale_node_id(copied, "target_conditioning")
    target_conditioning_inputs = copy.deepcopy(dict(h3_inputs))
    target_conditioning_inputs["width"] = target_width
    target_conditioning_inputs["height"] = target_height
    copied[target_conditioning_id] = {
        **copy.deepcopy(dict(h3_node)),
        "inputs": target_conditioning_inputs,
    }

    copied[ultimate_id] = {
        "class_type": "MMH3UltimateUpscale",
        "inputs": {
            "model": model_edge,
            "conditioning": [target_conditioning_id, conditioning_edge[1]],
            "latent": [sampler_id, 0],
            "noise": noise_edge,
            "sampler": sampler_edge,
            "sigmas": sigmas_edge,
            "cfg": 1.0,
            "latent_upscale_param": [latent_params_id, 0],
            "temporal_split_param": [temporal_params_id, 0],
        },
    }

    for decode_id in (*video_decode_ids, *audio_decode_ids):
        decode_node = copied.get(decode_id)
        if not isinstance(decode_node, Mapping) or not isinstance(decode_node.get("inputs"), Mapping):
            raise H3ExecutionError("H3 upscale decode node is invalid")
        decode_inputs = dict(decode_node["inputs"])
        decode_inputs["samples"] = [ultimate_id, 0]
        copied[decode_id] = {**dict(decode_node), "inputs": decode_inputs}

    # The certified v2 path uses ComfyUI's core PyAV video boundary.  The
    # portable DaSiWa encoder is known to reject 1536px Windows stdin; replace
    # only that terminal node (and preserve its image/audio/prefix edges) so a
    # verified production selector cannot silently route the accepted upscale
    # through the failing encoder.
    for combine_id, combine_node in list(copied.items()):
        if not isinstance(combine_node, Mapping) or combine_node.get("class_type") != "DaSiWa_EnhancedVideoCombine":
            continue
        combine_inputs = combine_node.get("inputs")
        if not isinstance(combine_inputs, Mapping):
            raise H3ExecutionError("H3 upscale video encoder inputs are invalid")
        images_edge = _graph_reference(copied, combine_inputs.get("images"), label="encoder images")
        audio_value = combine_inputs.get("audio")
        audio_edge = _graph_reference(copied, audio_value, label="encoder audio") if audio_value is not None else None
        fps_value = combine_inputs.get("frame_rate", combine_inputs.get("fps", 24.0))
        try:
            fps = float(fps_value)
        except (TypeError, ValueError) as exc:
            raise H3ExecutionError("H3 upscale encoder fps is invalid") from exc
        save_id = _upscale_node_id(copied, "core_video_save")
        copied[combine_id] = {
            "class_type": "CreateVideo",
            "inputs": {
                "images": images_edge,
                "fps": fps,
                **({"audio": audio_edge} if audio_edge is not None else {}),
                "bit_depth": 8,
            },
        }
        prefix = combine_inputs.get("filename_prefix")
        if not isinstance(prefix, str) or not prefix.strip():
            prefix = "codex_validation/h3_upscale"
        copied[save_id] = {
            "class_type": "SaveVideo",
            "inputs": {
                "video": [combine_id, 0],
                "filename_prefix": prefix,
                "format": "mp4",
                "codec": "h264",
            },
        }
    return copied


# Keep an explicit descriptive alias for callers that prefer the verb used in
# the design note.  Both names are exported and intentionally share the same
# pure transform implementation.
apply_h3_ultimate_upscale_graph = inject_h3_ultimate_upscale
apply_h3_ultimate_upscale = inject_h3_ultimate_upscale


@runtime_checkable
class H3MediaStagingAdapter(Protocol):
    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str: ...
    async def stage_video_input(self, filename: str, data: bytes, mime: str) -> str: ...
    async def stage_audio_input(self, filename: str, data: bytes, mime: str) -> str: ...


@runtime_checkable
class H3AssetBytesResolver(Protocol):
    async def __call__(
        self,
        scope: ScopeContext,
        *,
        source_type: str,
        source_id: str,
        expected_checksum: str | None = None,
    ) -> tuple[bytes, str]: ...


def normalize_h3_length(*, duration_seconds: float | None = None, frames: int | None = None) -> int:
    """Snap frame count to the official 17k+5 grid (n % 17 == 5)."""

    if frames is not None:
        value = int(frames)
    elif duration_seconds is not None:
        value = max(5, round(float(duration_seconds) * H3_FPS))
    else:
        value = 124
    while value % 17 != 5:
        value += 1
    return max(5, value)


def normalize_h3_canvas(width: int, height: int) -> tuple[int, int]:
    """768 short-edge canvas with area cap and 32px alignment."""

    ratio = width / max(height, 1)
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, float(BASE_SHORT_EDGE)
    else:
        nom_w, nom_h = float(BASE_SHORT_EDGE), BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w *= scale
        nom_h *= scale
    out_w = max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    out_h = max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return int(out_w), int(out_h)


def normalize_h3_video_canvas(width: int, height: int) -> tuple[int, int]:
    """通常Videoの初期値/拒否理由は、再正規化しても変わらないcanvasを示す。"""
    canvas = (width, height)
    for _ in range(32):
        normalized = normalize_h3_canvas(*canvas)
        if normalized == canvas:
            return canvas
        canvas = normalized
    raise H3ExecutionError("H3 Video canvas does not have a stable normalized size")


def validate_h3_video_settings(
    media: Mapping[str, Any],
    named: Mapping[str, Any],
    *,
    stage_settings: Any = (),
) -> None:
    """通常Videoが実行時に黙って変更・無視される設定を固定しないよう検証する。"""
    if not isinstance(media, Mapping) or not isinstance(named, Mapping):
        raise H3ExecutionError("H3 Video settings must be an object")
    supported = {"seed", "width", "height", "fps", "duration_ms", "denoise", "audio"}
    if set(named) - supported or stage_settings:
        raise H3ExecutionError("H3 Video does not support strength, variation, or generic stage controls")
    for key in ("width", "height", "fps", "duration_ms", "audio"):
        value = media.get(key)
        if key == "audio" and isinstance(value, Mapping):
            value = value.get("enabled", False)
        if named.get(key) is not None and value is not None and named[key] != value:
            raise H3ExecutionError(f"H3 Video {key} conflicts with media_settings")
    media = dict(media)
    for key in ("width", "height", "fps", "duration_ms", "audio"):
        if media.get(key) is None and named.get(key) is not None:
            media[key] = {"enabled": named[key]} if key == "audio" else named[key]
    seed = named.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF):
        raise H3ExecutionError("H3 Video seed must be an unsigned 64-bit integer")
    width, height = media.get("width"), media.get("height")
    if (width is None) != (height is None):
        raise H3ExecutionError("H3 Video width and height must be supplied together")
    if width is not None:
        for key, value in (("width", width), ("height", height)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 16384:
                raise H3ExecutionError(f"H3 Video {key} must be a positive integer")
        actual = normalize_h3_video_canvas(width, height)
        if actual != (width, height):
            raise H3ExecutionError(f"H3 Video canvas must be {actual[0]}x{actual[1]} for this aspect ratio; dimensions are not silently resized")
    fps = media.get("fps")
    if fps is not None and (isinstance(fps, bool) or fps != H3_FPS):
        raise H3ExecutionError("H3 Video requires 24 fps")
    duration = media.get("duration_ms")
    if duration is not None:
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            raise H3ExecutionError("H3 Video duration_ms must be positive")
        frames = normalize_h3_length(duration_seconds=duration / 1000)
        actual_ms = round(frames * 1000 / H3_FPS)
        if abs(duration - actual_ms) > 0.5:
            raise H3ExecutionError(f"H3 Video duration requires 17k+5 frames at 24 fps; use {actual_ms} ms ({frames} frames)")
    if media.get("codec", "h264") != "h264":
        raise H3ExecutionError("H3 Video currently supports H.264 output only")
    audio = media.get("audio") or {}
    if not isinstance(audio, Mapping) or not isinstance(audio.get("enabled", False), bool):
        raise H3ExecutionError("H3 Video audio.enabled must be boolean")
    if audio.get("enabled") and audio.get("codec", "none") != "aac":
        raise H3ExecutionError("H3 Video currently supports AAC audio only")
    for key in ("sample_rate_hz", "channels"):
        if audio.get("enabled") and audio.get(key) is not None:
            raise H3ExecutionError(f"H3 Video {key} is decoder-owned; omit this unsupported control")
    denoise = named.get("denoise")
    if denoise is not None and (
        isinstance(denoise, bool)
        or not isinstance(denoise, (int, float))
        or not math.isfinite(denoise)
        or denoise != H3_VIDEO_DENOISE_FIXED
    ):
        raise H3ExecutionError("H3 Video denoise is fixed at 1; inputs condition an empty AV latent")


def _bind_h3_video_output_controls(graph: dict[str, Any], media: Mapping[str, Any], named: Mapping[str, Any]) -> None:
    """通常Video専用。登録graphのcopy内の既知の結線だけを変更する。"""
    samplers = _node_ids_by_class(graph, "SamplerCustomAdvanced")
    if len(samplers) != 1:
        raise H3ExecutionError("H3 Video denoise target is ambiguous")
    edge = _graph_reference(graph, graph[samplers[0]]["inputs"].get("sigmas"), label="denoise scheduler")
    scheduler = graph[edge[0]]
    from .pika_h3_flex import pika_candidate_mode
    if pika_candidate_mode(graph) is not None:
        # The immutable candidate was fully validated before this binder is
        # called; only the optional generated-audio output is selectable.
        output = graph["14"]["inputs"]
        audio = media.get("audio") or {"enabled": named.get("audio", False)}
        if not audio.get("enabled", False):
            output.pop("audio", None)
        return
    if edge[1] != 0 or scheduler["class_type"] != "BasicScheduler":
        raise H3ExecutionError("H3 Video denoise requires a verified BasicScheduler")
    scheduler["inputs"]["denoise"] = H3_VIDEO_DENOISE_FIXED
    if not media and "audio" not in named:
        return
    outputs = _node_ids_by_class(graph, "DaSiWa_EnhancedVideoCombine")
    if len(outputs) != 1:
        raise H3ExecutionError("H3 Video output controls require one verified DaSiWa encoder")
    inputs = graph[outputs[0]]["inputs"]
    inputs["frame_rate"] = H3_FPS
    inputs["codec"] = "H.264"
    audio = media.get("audio") or {"enabled": named.get("audio", False)}
    if audio.get("enabled", False):
        edge = _graph_reference(graph, inputs.get("audio"), label="audio output")
        if edge[1] != 0 or graph[edge[0]]["class_type"] != "VAEDecodeAudio":
            raise H3ExecutionError("H3 Video audio output is not a verified decoded stream")
        inputs["audio_codec"] = "AAC"
    else:
        # 音声latentの生成契約は維持し、出力encoderへ音声を渡さない。
        inputs.pop("audio", None)


def _node_ids_by_class(graph: Mapping[str, Any], class_type: str) -> list[str]:
    return [
        str(node_id)
        for node_id, node in graph.items()
        if isinstance(node, Mapping) and str(node.get("class_type")) == class_type
    ]


def validate_h3_native_graph(graph: Mapping[str, Any], *, mode: str) -> list[str]:
    """Validate exactly one official H3 conditioning node is present."""

    if not graph or not all(isinstance(node, Mapping) and isinstance(node.get("class_type"), str) for node in graph.values()):
        return ["H3 workflow graph is not an API-format graph"]
    base = _node_ids_by_class(graph, "MiniMaxH3ImageToVideo")
    reference = _node_ids_by_class(graph, "MiniMaxH3ReferenceToVideo")
    if mode in {"T2VA", "I2VA", "FL2VA", "L2VA", "h3_base"}:
        if len(base) != 1:
            return [f"H3 base workflow requires exactly one MiniMaxH3ImageToVideo (found {len(base)})"]
        if reference:
            return ["H3 base workflow must not contain MiniMaxH3ReferenceToVideo"]
        return []
    if mode in {"RF2VA", "h3_reference", "reference"}:
        if len(reference) != 1:
            return [f"H3 reference workflow requires exactly one MiniMaxH3ReferenceToVideo (found {len(reference)})"]
        if base:
            return ["H3 reference workflow must not contain MiniMaxH3ImageToVideo"]
        return []
    return [f"unsupported H3 execution mode: {mode}"]


def _safe_staged_basename(filename: str, *, default_ext: str) -> str:
    text = str(filename or "").strip().replace("\\", "/")
    if not text or "/" in text or text.startswith(".") or ".." in text.split("/"):
        text = f"studio_h3_{default_ext}"
    base = text.rsplit("/", 1)[-1]
    if not base or base in {".", ".."} or _FORBIDDEN_COMFY_FILENAME.match(base):
        base = f"studio_h3_input.{default_ext}"
    if "." not in base:
        base = f"{base}.{default_ext}"
    return base[:200]


def _extension_for_mime(mime: str, *, kind: str) -> str:
    lowered = (mime or "").lower()
    if kind == "image":
        if "png" in lowered:
            return "png"
        if "jpeg" in lowered or "jpg" in lowered:
            return "jpg"
        if "webp" in lowered:
            return "webp"
        return "png"
    if kind == "video":
        if "webm" in lowered:
            return "webm"
        return "mp4"
    if "wav" in lowered:
        return "wav"
    if "mpeg" in lowered or "mp3" in lowered:
        return "mp3"
    return "wav"


def _unpack_reference_binding(
    slot: str,
    value: Any,
    binding_by_source: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str, str | None] | None:
    """Normalize Core nested bindings and legacy string slot values."""

    if _ref_slot_to_native_key(str(slot)) is None:
        return None
    if isinstance(value, Mapping):
        source_id = str(value.get("source_id") or "")
        if not source_id:
            return None
        source_type = str(
            value.get("source_type")
            or ("output_version" if source_id.startswith("outv_") else "asset")
        )
        checksum = str(value.get("checksum") or value.get("source_checksum") or "") or None
        return source_type, source_id, checksum
    source_id = str(value)
    binding = binding_by_source.get(source_id, {})
    checksum = str(binding.get("source_checksum") or binding.get("checksum") or "") or None
    source_type = str(
        binding.get("source_type")
        or ("output_version" if source_id.startswith("outv_") else "asset")
    )
    return source_type, source_id, checksum


def _ref_slot_to_native_key(slot: str) -> tuple[str, str] | None:
    match = _REFERENCE_SLOT.fullmatch(str(slot))
    if match is None:
        return None
    media, index = match.group(1), int(match.group(2)) - 1
    if media == "picture":
        return f"ref_image_{index}", "image"
    if media == "video":
        return f"ref_video_{index}", "video"
    return f"ref_audio_{index}", "audio"


def _seed_target(
    graph: Mapping[str, Any],
    runtime_bindings: Mapping[str, Any] | None,
) -> tuple[str, str] | None:
    binding = (runtime_bindings or {}).get("seed") if isinstance(runtime_bindings, Mapping) else None
    if isinstance(binding, Mapping):
        node_id = binding.get("node_id")
        input_name = binding.get("input_name")
        if isinstance(node_id, str) and isinstance(input_name, str) and node_id in graph:
            return node_id, input_name
    noise_nodes = _node_ids_by_class(graph, "RandomNoise")
    if len(noise_nodes) == 1:
        return noise_nodes[0], "noise_seed"
    candidates: list[tuple[str, str]] = []
    for node_id, node in graph.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        inputs = node["inputs"]
        for key in ("noise_seed", "seed"):
            if key in inputs and not isinstance(inputs.get(key), list):
                candidates.append((str(node_id), key))
    if len(candidates) == 1:
        return candidates[0]
    return None


def _next_loader_id(graph: dict[str, Any], prefix: str) -> str:
    candidate = f"__studio_h3_load_{prefix}"
    counter = 0
    while candidate in graph:
        counter += 1
        candidate = f"__studio_h3_load_{prefix}_{counter}"
    return candidate


def _clear_reference_dynamic_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Reject legacy groups and drop stale dotted slots.

    ComfyUI 0.34 owns these ``COMFY_DYNAMICCOMBO_V3`` inputs as top-level
    dotted names.  Legacy nested groups are not converted or sanitized: a
    template containing one is invalid and must be re-exported from ComfyUI.
    Existing dotted slots are server-owned stale state and are cleared before
    the request bindings are rebuilt.
    """

    cleaned: dict[str, Any] = {}
    for name, value in inputs.items():
        key = str(name)
        if key in _REFERENCE_DYNAMIC_GROUPS:
            raise H3ExecutionError(
                "H3 reference graph uses unsupported legacy nested dynamic group "
                f"{key!r}; export ComfyUI 0.34 flattened dotted inputs"
            )
        if any(key.startswith(f"{group}.") for group in _REFERENCE_DYNAMIC_GROUPS):
            continue
        cleaned[key] = value
    return cleaned


def _set_reference_dynamic_input(
    inputs: dict[str, Any],
    *,
    group: str,
    key: str,
    value: list[Any],
) -> None:
    """Set one reference slot using ComfyUI 0.34's canonical spelling."""

    inputs[f"{group}.{key}"] = value


async def _stage_bytes(
    adapter: H3MediaStagingAdapter,
    *,
    data: bytes,
    mime: str,
    kind: str,
    suggested_name: str,
) -> str:
    ext = _extension_for_mime(mime, kind=kind)
    basename = _safe_staged_basename(suggested_name, default_ext=ext)
    # queue待ちの別Runが同じrole名を使っても、異なる入力bytesを上書きしない。
    stem, suffix = basename.rsplit(".", 1)
    basename = f"{stem[:96]}_{hashlib.sha256(data).hexdigest()[:24]}.{suffix}"
    if kind == "image":
        return await adapter.stage_image_input(basename, data, mime)
    if kind == "video":
        return await adapter.stage_video_input(basename, data, mime)
    return await adapter.stage_audio_input(basename, data, mime)


def certified_video_vae_id(request: Mapping[str, Any], bindings: Mapping[str, Any] | None) -> str:
    """照合対象は server-owned metadata と Run に固定された選択のみ。"""
    from .h3_video_vae import OFFICIAL, video_vae_filename

    selected = request.get("h3_video_vae", OFFICIAL)
    certified = bindings.get("video_vae_id", OFFICIAL) if isinstance(bindings, Mapping) else OFFICIAL
    if selected is None or certified is None:
        raise H3ExecutionError("invalid H3 video VAE selection")
    try:
        video_vae_filename(selected)
        video_vae_filename(certified)
    except ValueError as exc:
        raise H3ExecutionError(str(exc)) from exc
    if selected != certified:
        raise H3ExecutionError("H3 video VAE selection does not match registered workflow")
    return selected


def verify_certified_video_vae(graph: Mapping[str, Any], family: str, video_vae_id: str) -> None:
    from .h3_video_vae import normalize_video_vae_for_validation
    try:
        normalize_video_vae_for_validation(graph, family, video_vae_id)
    except ValueError as exc:
        raise H3ExecutionError(str(exc)) from exc


def _bind_certified_relay(graph: dict[str, Any], request: Mapping[str, Any], bindings: Mapping[str, Any], prefixes: dict[str, str] | None) -> dict[str, Any]:
    from .h3_relay import BASE_RECIPE_ID, RELAY_RECIPE_IDS, RelayContractError, validate_candidate_metadata, validate_relay_candidate, validate_bound_relay_candidate

    recipe, method = bindings.get("candidate_recipe_id"), bindings.get("candidate_generation_method")
    video_vae_id = certified_video_vae_id(request, bindings)
    try:
        if recipe not in (*RELAY_RECIPE_IDS, BASE_RECIPE_ID) or method not in ("h3", "h3_fast_tail"):
            raise RelayContractError("unsupported candidate recipe")
        validate_candidate_metadata(dict(bindings), recipe_id=recipe, method=method, video_vae_id=video_vae_id)
        validate_relay_candidate(graph, recipe_id=recipe, method=method, video_vae_id=video_vae_id)
        if request.get("h3_mode", request.get("mode", "T2VA")) != "T2VA" or request.get("asset_bindings") or request.get("reference_bindings"):
            raise RelayContractError("candidate requires T2VA without references")
        named = request.get("named_inputs") or {}
        media = request.get("media_settings") or {}
        controls = request.get("workflow_controls") or {}
        if not all(isinstance(x, Mapping) for x in (named, media, controls)):
            raise RelayContractError("invalid candidate settings")
        if set(named) - {"prompt", "seed", "width", "height", "fps", "duration_ms", "denoise", "audio"}:
            raise RelayContractError("unsupported candidate input")
        if set(controls) - {"seed"}:
            raise RelayContractError("candidate overrides are forbidden")
        prompt = named.get("prompt") or request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RelayContractError("candidate prompt is required")
        for key, expected in (("width", 960), ("height", 544), ("fps", 24), ("duration_ms", 5167), ("denoise", 1)):
            for source in (named, media):
                value = source.get(key)
                if value is not None and (isinstance(value, bool) or value != expected):
                    raise RelayContractError("candidate settings outside certified range")
        if media.get("codec", "h264") != "h264" or media.get("postprocess"):
            raise RelayContractError("candidate codec or postprocess is unsupported")
        audio = media.get("audio") or {"enabled": named.get("audio", False)}
        if not isinstance(audio, Mapping) or type(audio.get("enabled", False)) is not bool or (audio.get("enabled") and audio.get("codec", "aac") != "aac") or audio.get("sample_rate_hz") is not None or audio.get("channels") is not None:
            raise RelayContractError("candidate audio settings are unsupported")
        if named.get("audio") is not None and named["audio"] != audio.get("enabled", False):
            raise RelayContractError("candidate audio settings disagree")
        seed = controls.get("seed", named.get("seed", 0))
        if type(seed) is not int or not 0 <= seed <= 9007199254740991 or (named.get("seed") is not None and named["seed"] != seed):
            raise RelayContractError("candidate seed is invalid")
        if prefixes is None:
            raise RelayContractError("server output prefixes are required")
        graph["6"]["inputs"]["prompt"] = prompt.strip()
        for target in bindings["candidate_seed_targets"]:
            graph[target["node_id"]]["inputs"][target["input_name"]] = seed
        for node, prefix in prefixes.items():
            graph[node]["inputs"]["filename_prefix"] = prefix
            if not audio.get("enabled", False):
                graph[node]["inputs"].pop("audio", None)
        validate_bound_relay_candidate(graph, recipe_id=recipe, method=method, output_prefixes=prefixes, video_vae_id=video_vae_id)
        return graph
    except (RelayContractError, KeyError, TypeError, ValueError) as exc:
        raise H3ExecutionError(str(exc)) from exc


def _bind_certified_pika_relay(graph: dict[str, Any], request: Mapping[str, Any],
                               bindings: Mapping[str, Any], prefixes: dict[str, str] | None) -> dict[str, Any]:
    """C の T2VA binding。FL2VA は独立 proof の接続まで拒否する。"""
    from .h3_pika_relay import (PikaRelayContractError, validate_bound_pika_relay_candidate,
                                validate_candidate_metadata, validate_pika_relay_candidate)

    try:
        recipe, method = bindings.get("candidate_recipe_id"), bindings.get("candidate_generation_method")
        validate_candidate_metadata(dict(bindings), recipe_id=recipe, method=method)
        validate_pika_relay_candidate(graph, recipe_id=recipe, method=method)
        if certified_video_vae_id(request, bindings) != "official":
            raise PikaRelayContractError("candidate requires official VAE")
        if request.get("h3_mode", request.get("mode", "T2VA")) != "T2VA" or request.get("asset_bindings") or request.get("reference_bindings"):
            raise PikaRelayContractError("candidate requires separately verified T2VA")
        named, media, controls = (request.get(k) or {} for k in ("named_inputs", "media_settings", "workflow_controls"))
        if not all(isinstance(x, Mapping) for x in (named, media, controls)):
            raise PikaRelayContractError("invalid candidate settings")
        if set(named) - {"prompt", "seed", "width", "height", "fps", "duration_ms", "denoise", "audio"} or set(controls) - {"seed"}:
            raise PikaRelayContractError("candidate overrides are forbidden")
        prompt = named.get("prompt") or request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise PikaRelayContractError("candidate prompt is required")
        for key, expected in (("width", 960), ("height", 544), ("fps", 24), ("duration_ms", 5167), ("denoise", 1)):
            for source in (named, media):
                value = source.get(key)
                if value is not None and (type(value) not in ((int, float) if key in {"fps", "denoise"} else (int,)) or value != expected):
                    raise PikaRelayContractError("candidate settings outside certified range")
        if media.get("codec", "h264") != "h264" or media.get("postprocess"):
            raise PikaRelayContractError("candidate codec or postprocess is unsupported")
        audio = media.get("audio") or {"enabled": named.get("audio", False)}
        if not isinstance(audio, Mapping) or type(audio.get("enabled", False)) is not bool or (audio.get("enabled") and audio.get("codec", "aac") != "aac") or audio.get("sample_rate_hz") is not None or audio.get("channels") is not None:
            raise PikaRelayContractError("candidate audio settings are unsupported")
        if named.get("audio") is not None and named["audio"] != audio.get("enabled", False):
            raise PikaRelayContractError("candidate audio settings disagree")
        seed = controls.get("seed", named.get("seed", 0))
        if type(seed) is not int or not 0 <= seed <= 9007199254740991 or (named.get("seed") is not None and (type(named["seed"]) is not int or named["seed"] != seed)):
            raise PikaRelayContractError("candidate seed is invalid")
        if prefixes is None:
            raise PikaRelayContractError("server output prefixes are required")
        graph["6"]["inputs"]["prompt"] = prompt.strip()
        graph["7"]["inputs"]["noise_seed"] = graph["18"]["inputs"]["seed"] = seed
        for node, prefix in prefixes.items():
            graph[node]["inputs"]["filename_prefix"] = prefix
            if not audio.get("enabled", False):
                graph[node]["inputs"].pop("audio", None)
        validate_bound_pika_relay_candidate(graph, mode="T2VA", prompt=prompt.strip(), seed=seed,
                                            output_prefixes=prefixes, image_files={}, audio=audio.get("enabled", False))
        return graph
    except (PikaRelayContractError, KeyError, TypeError, ValueError) as exc:
        raise H3ExecutionError(str(exc)) from exc


async def bind_h3_execution_graph(
    compiled_graph: Mapping[str, Any],
    request_json: Mapping[str, Any],
    *,
    scope: ScopeContext,
    adapter: H3MediaStagingAdapter,
    resolve_asset_bytes: H3AssetBytesResolver,
    runtime_bindings: Mapping[str, Any] | None = None,
    verified_video_modes: Iterable[str] = (),
    validate_reference_video: Callable[[bytes, str], Awaitable[None]] | None = None,
    candidate_output_prefixes: dict[str, str] | None = None,
    native_vae_source_verified: bool = False,
    staged_frame_observer: Callable[..., Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Hydrate a deep-copied verified graph with H3 semantic request data."""

    reject_secret_or_path(request_json, "h3_run_request")
    graph = copy.deepcopy(dict(compiled_graph))
    video_vae_id = certified_video_vae_id(request_json, runtime_bindings)
    mode = str(request_json.get("h3_mode") or request_json.get("mode") or "T2VA")
    purpose = str(request_json.get("purpose") or "")
    if purpose == "h3_reference":
        mode = "h3_reference"
    from .h3_pika_relay import RECIPE_ID as PIKA_RELAY_RECIPE_ID
    if isinstance(runtime_bindings, Mapping) and runtime_bindings.get("candidate_recipe_id") == PIKA_RELAY_RECIPE_ID:
        return _bind_certified_pika_relay(graph, request_json, runtime_bindings, candidate_output_prefixes)
    if isinstance(runtime_bindings, Mapping) and any(str(k).startswith("candidate_") for k in runtime_bindings):
        return _bind_certified_relay(graph, request_json, runtime_bindings, candidate_output_prefixes)
    from .h3_relay import BASE_RECIPE_ID, RELAY_RECIPE_IDS, validate_relay_candidate
    for candidate_recipe in (BASE_RECIPE_ID, *RELAY_RECIPE_IDS):
        for candidate_method in ("h3", "h3_fast_tail"):
            for candidate_vae in ("official", "seamless_anime"):
                try:
                    validate_relay_candidate(graph, recipe_id=candidate_recipe, method=candidate_method, video_vae_id=candidate_vae)
                except ValueError:
                    continue
                raise H3ExecutionError("certified candidate requires registry metadata")
    from .pika_h3_flex import pika_candidate_mode, validate_pika_candidate
    pika_mode = pika_candidate_mode(graph)
    if video_vae_id != "official" and pika_mode is None and native_vae_source_verified is not True:
        # Native variant proof/registration is not yet wired to this binder.
        # Metadata alone must never authorize a new VAE on a generic graph.
        raise H3ExecutionError("native H3 video VAE variant is not certified")
    if pika_mode is not None:
        try:
            validate_pika_candidate(graph, pika_mode, video_vae_id=video_vae_id)
        except ValueError as exc:
            raise H3ExecutionError(str(exc)) from exc
        if mode not in ({"RF2VA", "h3_reference", "reference"} if pika_mode == "RF2VA" else {"T2VA", "I2VA", "L2VA", "FL2VA"}):
            raise H3ExecutionError("Pika model and requested mode do not match")
        controls = request_json.get("workflow_controls") or {}
        from .comfy import comfy_unet_model_id
        if not isinstance(controls, Mapping) or any(controls.get(k) not in (None, [], ()) for k in ("adapter_id", "h3_loras", "upscale")) or controls.get("generation_model_id") not in (None, comfy_unet_model_id(graph["1"]["inputs"]["unet_name"])):
            raise H3ExecutionError("Pika candidate does not allow model, LoRA or upscale overrides")
    check_video_vae = "h3_video_vae" in request_json or (isinstance(runtime_bindings, Mapping) and "video_vae_id" in runtime_bindings)
    if check_video_vae:
        verify_certified_video_vae(graph, "pika" if pika_mode else "native", video_vae_id)
    # This allowlist is a worker seam fed by the server-owned workflow
    # registry.  Request JSON and the selector's boolean ``verified`` flag
    # never populate it.  Ignore malformed values rather than widening the
    # gate; an omitted/empty iterable retains the historical fail-closed path.
    supplied_video_modes = (verified_video_modes,) if isinstance(verified_video_modes, str) else verified_video_modes
    trusted_video_modes = frozenset(
        value.upper()
        for value in supplied_video_modes
        if isinstance(value, str) and value.strip()
    )
    # Standalone VideoPlan requests are allowed to use the native H3 binder
    # only through a verified mode projection.  Keep the historical direct H3
    # assistant paths compatible (including their legacy FL2VA fixtures), but
    # never let a generic Video request silently fall back to T2VA or execute
    # an unverified FL2VA branch.
    if purpose in {"video_prompt", "h3_native_fl2va_proof", "h3_native_vae_proof", "h3_official_alias_proof", "h3_turbo_proof"}:
        normalized_mode = str(request_json.get("h3_mode") or "").upper()
        if pika_mode == "FL2VA":
            allowed_roles = {"T2VA": set(), "I2VA": {"first_frame"}, "L2VA": {"last_frame"}, "FL2VA": {"first_frame", "last_frame"}}
            items = request_json.get("asset_bindings") or ()
            roles = [str(item.get("role") or "") for item in items if isinstance(item, Mapping)]
            if normalized_mode not in allowed_roles or len(roles) != len(items) or len(roles) != len(set(roles)) or set(roles) != allowed_roles[normalized_mode]:
                raise H3ExecutionError("Pika mode requires its exact frame roles")
        if normalized_mode == "FL2VA" and normalized_mode not in trusted_video_modes:
            raise H3ExecutionError("FL2VA is not verified for standalone Video requests")
        if normalized_mode == "I2VA":
            video_bindings = request_json.get("asset_bindings") or ()
            if not any(isinstance(item, Mapping) and str(item.get("role") or "") == "first_frame" for item in video_bindings):
                raise H3ExecutionError("I2VA requires a first_frame asset binding")
        if normalized_mode == "FL2VA":
            video_bindings = request_json.get("asset_bindings") or ()
            roles = {
                str(item.get("role") or "")
                for item in video_bindings
                if isinstance(item, Mapping)
            }
            if not {"first_frame", "last_frame"}.issubset(roles):
                raise H3ExecutionError("FL2VA requires first_frame and last_frame asset bindings")
    errors = validate_h3_native_graph(graph, mode=mode)
    if errors:
        raise H3ExecutionError(errors[0])

    named_inputs = dict(request_json.get("named_inputs") or {})
    if purpose in {"video_prompt", "h3_native_fl2va_proof", "h3_native_vae_proof", "h3_official_alias_proof", "h3_turbo_proof"}:
        video_media = request_json.get("media_settings") or {}
        validate_h3_video_settings(video_media, named_inputs)
        _bind_h3_video_output_controls(graph, video_media, named_inputs)
        if not video_media.get("duration_ms") and named_inputs.get("duration_ms") is not None:
            named_inputs["duration_seconds"] = named_inputs["duration_ms"] / 1000.0
    # Generic VideoPlan requests persist media settings rather than H3's
    # ``named_inputs`` envelope.  When a verified native H3 workflow is
    # selected through that public Video contract, project the bounded canvas
    # and duration controls into the binder without accepting a raw graph or
    # arbitrary client fields.  Explicit named inputs remain authoritative so
    # legacy H3 requests are byte-for-byte compatible.
    media_settings = request_json.get("media_settings")
    if isinstance(media_settings, Mapping):
        for key in ("width", "height"):
            if named_inputs.get(key) is None and media_settings.get(key) is not None:
                named_inputs[key] = media_settings.get(key)
        if named_inputs.get("duration_seconds") is None:
            duration_ms = media_settings.get("duration_ms")
            if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool) and math.isfinite(float(duration_ms)):
                named_inputs["duration_seconds"] = float(duration_ms) / 1000.0
    workflow_controls = dict(request_json.get("workflow_controls") or {})
    is_character_swap = character_swap_requested(workflow_controls)
    prompt = str(named_inputs.get("prompt") or request_json.get("prompt") or "").strip()
    if not prompt:
        raise H3ExecutionError("H3 prompt is required")

    width = named_inputs.get("width")
    height = named_inputs.get("height")
    if width is None or height is None:
        width, height = 1344, 768
    canvas_w, canvas_h = normalize_h3_canvas(int(width), int(height))
    if pika_mode is not None and (canvas_w, canvas_h) != (width, height):
        raise H3ExecutionError("Pika candidate canvas must be a supported 768 canvas; dimensions are not silently resized")
    duration_seconds: float | int | None = None
    if workflow_controls.get("duration_seconds") is not None:
        duration_seconds = workflow_controls["duration_seconds"]
    elif named_inputs.get("duration_seconds") is not None:
        duration_seconds = named_inputs["duration_seconds"]
    elif named_inputs.get("duration") is not None:
        duration_seconds = named_inputs["duration"]
    frames: int | None = None
    if duration_seconds is None:
        if named_inputs.get("frames") is not None:
            frames = int(named_inputs["frames"])
        elif named_inputs.get("length") is not None:
            frames = int(named_inputs["length"])
    length = normalize_h3_length(duration_seconds=duration_seconds, frames=frames)
    if pika_mode is not None:
        if min(canvas_w, canvas_h) < 768:
            raise H3ExecutionError("Pika candidate supports 768 canvas only; 480 is not supported")
        if not 124 <= length <= 362:
            raise H3ExecutionError("Pika candidate requires 124–362 frames on the 17n+5 grid")

    is_reference = mode in {"RF2VA", "h3_reference", "reference"}
    target_id = (
        _node_ids_by_class(graph, "MiniMaxH3ReferenceToVideo")[0]
        if is_reference
        else _node_ids_by_class(graph, "MiniMaxH3ImageToVideo")[0]
    )
    target = graph[target_id]
    if not isinstance(target, Mapping) or not isinstance(target.get("inputs"), Mapping):
        raise H3ExecutionError("H3 target node is invalid")
    target_inputs = dict(target["inputs"])
    target_inputs["prompt"] = prompt
    target_inputs["width"] = canvas_w
    target_inputs["height"] = canvas_h
    target_inputs["length"] = length
    graph[target_id] = {**dict(target), "inputs": target_inputs}

    seed_value = workflow_controls.get("seed", named_inputs.get("seed"))
    if seed_value is not None:
        seed_target = _seed_target(graph, runtime_bindings)
        if seed_target is None:
            raise H3ExecutionError("H3 workflow seed target is ambiguous")
        node_id, input_name = seed_target
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            raise H3ExecutionError("H3 seed target node is invalid")
        patched_inputs = dict(node["inputs"])
        patched_inputs[input_name] = int(seed_value)
        graph[node_id] = {**dict(node), "inputs": patched_inputs}

    asset_bindings = list(request_json.get("asset_bindings") or ())
    reference_bindings = dict(request_json.get("reference_bindings") or {})
    if pika_mode == "RF2VA" and purpose == "video_prompt":
        if reference_bindings or len(asset_bindings) != 1 or not isinstance(asset_bindings[0], Mapping) or asset_bindings[0].get("role") not in {"reference_picture", "reference_video"}:
            raise H3ExecutionError("Pika Ref2VA requires exactly one reference picture or video")
        slot = "picture_1" if asset_bindings[0]["role"] == "reference_picture" else "video_1"
        reference_bindings = {slot: asset_bindings[0]}
    if pika_mode == "RF2VA" and set(reference_bindings) not in ({"picture_1"}, {"video_1"}):
        raise H3ExecutionError("Pika Ref2VA requires exactly one reference picture or video")
    binding_by_source: dict[str, Mapping[str, Any]] = {}
    for item in asset_bindings:
        if isinstance(item, Mapping):
            binding_by_source[str(item.get("source_id", ""))] = item
    if pika_mode == "RF2VA":
        slot = next(iter(reference_bindings))
        if _unpack_reference_binding(slot, reference_bindings[slot], binding_by_source) is None:
            raise H3ExecutionError("Pika Ref2VA reference is missing")

    async def _resolve_source(source_type: str, source_id: str, checksum: str | None = None) -> tuple[bytes, str]:
        if source_id.startswith(("ast_", "outv_")):
            payload = await resolve_asset_bytes(scope, source_type=source_type, source_id=source_id, expected_checksum=checksum)
            if isinstance(payload, tuple) and len(payload) == 2:
                return payload[0], str(payload[1])
        raise H3ExecutionError("H3 media source is invalid")

    if is_reference:
        # Dynamic-combo slots are server-owned.  Reject legacy nested groups
        # and clear every stale dotted slot before rebuilding the bindings.
        target_inputs = _clear_reference_dynamic_inputs(target_inputs)
        for slot, binding_value in reference_bindings.items():
            unpacked = _unpack_reference_binding(str(slot), binding_value, binding_by_source)
            if unpacked is None:
                continue
            source_type, source_id, checksum = unpacked
            native = _ref_slot_to_native_key(str(slot))
            if native is None:
                continue
            key, kind = native
            if is_character_swap and kind == "audio":
                # Character Swap intentionally has no reference soundtrack or
                # standalone audio input.  Drop any stale audio slot above
                # and ignore an invalid direct audio binding here as well.
                continue
            data, mime = await _resolve_source(source_type, source_id, checksum)
            if kind == "image":
                loader_id = _next_loader_id(graph, key)
                staged = await _stage_bytes(adapter, data=data, mime=mime, kind="image", suggested_name=f"{key}.png")
                graph[loader_id] = {"class_type": "LoadImage", "inputs": {"image": staged}}
                _set_reference_dynamic_input(
                    target_inputs,
                    group="ref_images",
                    key=key,
                    value=[loader_id, 0],
                )
            elif kind == "video":
                if pika_mode == "RF2VA":
                    if validate_reference_video is None:
                        raise H3ExecutionError("Pika reference video metadata validation is unavailable")
                    await validate_reference_video(data, mime)
                loader_id = _next_loader_id(graph, f"{key}_video")
                staged = await _stage_bytes(adapter, data=data, mime=mime, kind="video", suggested_name=f"{key}.mp4")
                graph[loader_id] = {"class_type": "LoadVideo", "inputs": {"file": staged}}
                components_id = _next_loader_id(graph, f"{key}_components")
                graph[components_id] = {"class_type": "GetVideoComponents", "inputs": {"video": [loader_id, 0]}}
                _set_reference_dynamic_input(
                    target_inputs,
                    group="ref_videos",
                    key=key,
                    value=[components_id, 0],
                )
                if not is_character_swap:
                    index = int(key.rsplit("_", 1)[-1])
                    _set_reference_dynamic_input(
                        target_inputs,
                        group="ref_video_audios",
                        key=f"ref_video_audio_{index}",
                        value=[components_id, 1],
                    )
            else:
                loader_id = _next_loader_id(graph, key)
                staged = await _stage_bytes(adapter, data=data, mime=mime, kind="audio", suggested_name=f"{key}.wav")
                graph[loader_id] = {"class_type": "LoadAudio", "inputs": {"audio": staged}}
                _set_reference_dynamic_input(
                    target_inputs,
                    group="ref_audios",
                    key=key,
                    value=[loader_id, 0],
                )
        graph[target_id] = {**dict(graph[target_id]), "inputs": target_inputs}
    else:
        h3_mode = str(request_json.get("h3_mode") or mode).upper()
        for item in asset_bindings:
            if not isinstance(item, Mapping):
                continue
            role = str(item.get("role") or "")
            if role not in {"first_frame", "last_frame"}:
                continue
            if h3_mode == "T2VA":
                continue
            if h3_mode == "I2VA" and role != "first_frame":
                continue
            if h3_mode == "L2VA" and role != "last_frame":
                continue
            source_id = str(item.get("source_id", ""))
            checksum = str(item.get("source_checksum") or "") or None
            source_type = str(item.get("source_type") or "asset")
            data, mime = await _resolve_source(source_type, source_id, checksum)
            loader_id = _next_loader_id(graph, role)
            staged = await _stage_bytes(adapter, data=data, mime=mime, kind="image", suggested_name=f"{role}.png")
            if staged_frame_observer is not None:
                await staged_frame_observer(role=role, source_type=source_type, source_id=source_id,
                    expected_checksum=checksum, data=data, mime=mime, staged_name=staged)
            graph[loader_id] = {"class_type": "LoadImage", "inputs": {"image": staged}}
            target_inputs[role] = [loader_id, 0]
        graph[target_id] = {**dict(graph[target_id]), "inputs": target_inputs}

    for node_id, node in graph.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        for key, value in node["inputs"].items():
            if isinstance(value, str) and _FORBIDDEN_COMFY_FILENAME.match(value):
                raise H3ExecutionError("opaque asset identifiers must not reach Comfy media inputs")

    if check_video_vae:
        verify_certified_video_vae(graph, "pika" if pika_mode else "native", video_vae_id)
    return graph


def continuation_summary_prefix() -> str:
    return "[video continuation]"


def ensure_continuation_summary(summary: str) -> str:
    text = str(summary or "").strip()
    prefix = continuation_summary_prefix()
    if text.lower().startswith(prefix):
        return text
    return f"{prefix} {text}".strip()


__all__ = [
    "H3_UPSCALE_PROFILE_V1",
    "H3_UPSCALE_PROFILE_V2",
    "H3_UPSCALE_V2_MAX_TARGET_HEIGHT",
    "H3_UPSCALE_V2_MAX_TARGET_WIDTH",
    "H3AssetBytesResolver",
    "H3ExecutionError",
    "H3MediaStagingAdapter",
    "apply_h3_ultimate_upscale",
    "apply_h3_ultimate_upscale_graph",
    "bind_h3_execution_graph",
    "continuation_summary_prefix",
    "ensure_continuation_summary",
    "inject_h3_ultimate_upscale",
    "is_native_h3_graph",
    "normalize_h3_canvas",
    "normalize_h3_length",
    "validate_h3_native_graph",
    "validate_native_h3_graph",
    "validate_native_h3_graph_contract",
]
