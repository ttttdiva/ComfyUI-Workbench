"""ローカルComfy動画実行から、worker側の確定事実だけを投影する。

workerがserver-owned bindingを適用したAPI graphとsemantic requestを読み、
既存の ``OutputVersion.provenance_json["generation_result"]`` seamへ渡せる
小さなJSON snapshotを返すpure projectionである。graph、request、runtime
binding、Asset metadata、provider responseの汎用dumpは行わず、契約外・不完全な
値はunknownとして扱い、正常な動画生成を新しいsnapshotエラーで止めない。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from itertools import islice
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .security import reject_prompt_source

VIDEO_EXECUTION_FACTS_SCHEMA_VERSION: Literal["1.0"] = "1.0"
_MAX_GRAPH_NODES = 10_000
_MAX_FACT_ROWS = 64
_MAX_BINDINGS = 32
_MAX_PROMPT_LENGTH = 20_000
_MAX_NODE_ID_LENGTH = 128
_MAX_ENUM_LENGTH = 256
_MAX_SEED = 2**64 - 1

_SAFE_NODE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SAFE_OPAQUE_ID = re.compile(r"^(?:ast|outv)_[A-Za-z0-9_-]{1,160}$")
_SAFE_ROLE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_SAFE_CLASS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_SECRET_MARKER = re.compile(
    r"(?:bearer\s+|(?:access[_-]?token|api[_-]?key|password|secret|credential)\s*[:=])",
    re.IGNORECASE,
)

# These are the model-loader classes whose selected enum is meaningful for a
# video generation receipt.  The suffix variants are Comfy/custom-node loader
# names, but the input names remain fixed and explicitly allowlisted below.
_UNET_LOADER_CLASSES = frozenset({"UNETLoader", "UNETLoaderGGUF"})
_CHECKPOINT_INPUT_CLASSES = frozenset(
    {
        "CheckpointLoader",
        "CheckpointLoaderSimple",
        "CheckpointLoaderNF4",
        "CheckpointLoaderGGUF",
    }
)
_LORA_CLASS = "LoraLoaderModelOnly"
_PROMPT_NODE_CLASSES = frozenset(
    {
        "CLIPTextEncode",
        "CLIPTextEncodeSDXL",
        "CLIPTextEncodeFlux",
        "CLIPTextEncodeHunyuanVideo",
        "CLIPTextEncodeHunyuanVideo2",
        "TextEncodeQwenImageEdit",
        "WanVideoTextEncode",
    }
)
_NATIVE_H3_PROMPT_CLASSES = frozenset(
    {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
)
_VIDEO_MODES = frozenset({"natural", "manual"})
_H3_MODES = frozenset({"T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"})
_VIDEO_CODECS = frozenset({"h264", "h265", "vp9", "av1", "prores", "webm", "other"})
_AUDIO_CODECS = frozenset({"aac", "opus", "pcm", "flac", "none", "other"})
_OPERATIONS = frozenset(
    {
        "video_i2va",
        "video_t2va",
        "video_v2v",
        "video_i2v",
        "video_s2v",
        "video_l2va",
        "video_fl2va",
        "video_rf2va",
    }
)
PromptProvenance = Literal["request", "bound_graph", "consistent", "mismatch", "unreported"]
NegativePromptProvenance = Literal["bound_graph", "mismatch", "unreported"]


class VideoExecutionModelFact(BaseModel):
    """allowlist済みloader nodeから得た生成modelの1件。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")
    class_type: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
    input_name: Literal["unet_name", "ckpt_name"]
    model_name: str = Field(min_length=1, max_length=_MAX_ENUM_LENGTH)


class VideoExecutionLoraFact(BaseModel):
    """model-only LoRAとgraphへ適用されたmodel強度の1件。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")
    lora_name: str = Field(min_length=1, max_length=_MAX_ENUM_LENGTH)
    strength_model: float = Field(ge=-4, le=4, allow_inf_nan=False)


class VideoSourceBindingFact(BaseModel):
    """既存source objectへ結び付く不変identity/checksumのリンク。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version"]
    source_id: str = Field(pattern=r"^(?:ast|outv)_[A-Za-z0-9_-]{1,160}$")
    source_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: Literal["image", "video", "audio"] | None = None
    role: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_.-]{0,63}$")


class VideoExecutionFacts(BaseModel):
    """OutputVersion provenanceへ保存できるsecret-free bounded facts。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = VIDEO_EXECUTION_FACTS_SCHEMA_VERSION
    facts_status: Literal["reported", "partial", "unknown"] = "unknown"
    prompt: str | None = Field(default=None, max_length=_MAX_PROMPT_LENGTH)
    prompt_provenance: PromptProvenance = "unreported"
    negative_prompt: str | None = Field(default=None, max_length=_MAX_PROMPT_LENGTH)
    negative_prompt_provenance: NegativePromptProvenance = "unreported"
    actual_seed: int | None = Field(default=None, ge=0, le=_MAX_SEED)
    actual_seeds: tuple[int, ...] = ()
    noise_seeds: tuple[int, ...] = ()
    # bound graphはprovider responseではないため、実整数を持っていても
    # provider未報告として扱う。根拠はseed_evidenceで区別する。
    seed_provenance: Literal["unreported"] = "unreported"
    seed_status: Literal["reported", "multiple", "unreported"] = "unreported"
    seed_evidence: Literal["comfy_bound_graph"] | None = None
    models: tuple[VideoExecutionModelFact, ...] = ()
    loras: tuple[VideoExecutionLoraFact, ...] = ()
    source_bindings: tuple[VideoSourceBindingFact, ...] = ()
    processing_intent: dict[str, Any] = Field(default_factory=dict)


def _safe_relative_comfy_enum(value: Any) -> str | None:
    """Return a canonical relative Comfy enum, or ``None``.

    This intentionally mirrors the existing Comfy enum boundary.  A model or
    LoRA name is a server/runtime enum, never an absolute filesystem path.
    """

    if not isinstance(value, str) or not value or len(value) > _MAX_ENUM_LENGTH or "\x00" in value:
        return None
    if value.startswith(("//", "\\\\", "/", "\\")) or re.match(r"^[A-Za-z]:", value):
        return None
    canonical = value.replace("\\", "/")
    if canonical.startswith("/") or re.match(r"^[A-Za-z]:", canonical):
        return None
    if any(part in {"", ".", ".."} for part in canonical.split("/")):
        return None
    if _SECRET_MARKER.search(canonical):
        return None
    return canonical


def _safe_node_id(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_NODE_ID_LENGTH or not _SAFE_NODE_ID.fullmatch(value):
        return None
    return value


def _safe_class_type(value: Any) -> str | None:
    if not isinstance(value, str) or not _SAFE_CLASS_NAME.fullmatch(value):
        return None
    return value


def _safe_prompt(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > _MAX_PROMPT_LENGTH or "\x00" in value:
        return None
    try:
        reject_prompt_source(value, "video.execution.prompt")
    except (TypeError, ValueError):
        return None
    return value


def _safe_seed(value: Any) -> int | None:
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        return None
    return value


def _safe_number(value: Any, *, minimum: float, maximum: float) -> int | float | None:
    if type(value) is int:
        result: int | float = value
    elif type(value) is float and math.isfinite(value):
        result = value
    else:
        return None
    if not minimum <= float(result) <= maximum:
        return None
    return result


def _safe_bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _safe_target_list(value: Any) -> tuple[Mapping[str, Any], ...]:
    if isinstance(value, Mapping):
        return (value,)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(item for item in islice(value, _MAX_FACT_ROWS) if isinstance(item, Mapping))
    return ()


def _prompt_targets(
    runtime_bindings: Mapping[str, Any] | None,
    *,
    negative: bool = False,
) -> tuple[Mapping[str, Any], ...]:
    """Read only declared positive or negative prompt targets."""

    if not isinstance(runtime_bindings, Mapping):
        return ()
    names = ("negative_prompt",) if negative else ("prompt", "positive_prompt")
    targets: list[Mapping[str, Any]] = []
    for container_name in ("named_inputs", "scalar_inputs"):
        container = runtime_bindings.get(container_name)
        if isinstance(container, Mapping):
            for name in names:
                targets.extend(_safe_target_list(container.get(name)))
    direct_names = (*names, *(f"{name}_node" for name in names))
    for name in direct_names:
        targets.extend(_safe_target_list(runtime_bindings.get(name)))
    return tuple(targets[:_MAX_FACT_ROWS])


def _graph_prompt_values(
    graph: Mapping[str, Any], runtime_bindings: Mapping[str, Any] | None, *, negative: bool = False,
) -> tuple[str, ...]:
    values: list[str] = []
    allowed_classes = _PROMPT_NODE_CLASSES if negative else _PROMPT_NODE_CLASSES | _NATIVE_H3_PROMPT_CLASSES
    for target in _prompt_targets(runtime_bindings, negative=negative):
        node_id = _safe_node_id(target.get("node_id"))
        input_name = target.get("input_name", target.get("input"))
        if node_id is None:
            continue
        node = graph.get(node_id)
        if not isinstance(node, Mapping):
            continue
        class_type = _safe_class_type(node.get("class_type"))
        if class_type not in allowed_classes:
            continue
        expected_input = "prompt" if class_type in _NATIVE_H3_PROMPT_CLASSES else "text"
        if input_name != expected_input:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        value = _safe_prompt(inputs.get(expected_input))
        if value is not None:
            values.append(value)
    # Native H3 conditioning nodes carry the positive prompt directly.  Their
    # ``prompt`` input is an explicit allowlist seam even when the registry
    # runtime binding has no separate named-input target.
    if not negative:
        for _, raw_node in islice(graph.items(), _MAX_GRAPH_NODES):
            if not isinstance(raw_node, Mapping) or raw_node.get("class_type") not in _NATIVE_H3_PROMPT_CLASSES:
                continue
            inputs = raw_node.get("inputs")
            if isinstance(inputs, Mapping):
                value = _safe_prompt(inputs.get("prompt"))
                if value is not None:
                    values.append(value)
    return tuple(values)


def _prompt_snapshot(
    request: Mapping[str, Any], graph: Mapping[str, Any], runtime_bindings: Mapping[str, Any] | None,
) -> tuple[
    str | None,
    PromptProvenance,
    str | None,
    NegativePromptProvenance,
]:
    request_prompt = _safe_prompt(request.get("prompt"))
    graph_values = _graph_prompt_values(graph, runtime_bindings)
    distinct = tuple(dict.fromkeys(graph_values))
    prompt: str | None
    prompt_provenance: PromptProvenance
    if len(distinct) > 1:
        prompt, prompt_provenance = None, "mismatch"
    else:
        graph_prompt = distinct[0] if distinct else None
        if request_prompt is not None and graph_prompt is not None:
            prompt, prompt_provenance = (
                (request_prompt, "consistent")
                if request_prompt == graph_prompt
                else (None, "mismatch")
            )
        elif graph_prompt is not None:
            prompt, prompt_provenance = graph_prompt, "bound_graph"
        elif request_prompt is not None:
            prompt, prompt_provenance = request_prompt, "request"
        else:
            prompt, prompt_provenance = None, "unreported"

    negative_values = _graph_prompt_values(graph, runtime_bindings, negative=True)
    negative_distinct = tuple(dict.fromkeys(negative_values))
    request_negative = _safe_prompt(request.get("negative_prompt"))
    negative: str | None
    negative_provenance: NegativePromptProvenance
    if len(negative_distinct) > 1:
        negative, negative_provenance = None, "mismatch"
    elif not negative_distinct:
        # An unbound request negative prompt is intent, not an actual graph
        # value, so it is deliberately not copied into the snapshot.
        negative, negative_provenance = None, "unreported"
    elif request_negative is not None and request_negative != negative_distinct[0]:
        negative, negative_provenance = None, "mismatch"
    else:
        negative, negative_provenance = negative_distinct[0], "bound_graph"
    return prompt, prompt_provenance, negative, negative_provenance


def _model_facts(graph: Mapping[str, Any]) -> tuple[VideoExecutionModelFact, ...]:
    facts: list[VideoExecutionModelFact] = []
    for raw_node_id, raw_node in islice(graph.items(), _MAX_GRAPH_NODES):
        node_id = _safe_node_id(raw_node_id)
        if node_id is None or not isinstance(raw_node, Mapping):
            continue
        class_type = _safe_class_type(raw_node.get("class_type"))
        inputs = raw_node.get("inputs")
        if class_type is None or not isinstance(inputs, Mapping):
            continue
        if class_type in _UNET_LOADER_CLASSES:
            input_name: Literal["unet_name", "ckpt_name"] = "unet_name"
        elif class_type in _CHECKPOINT_INPUT_CLASSES or (
            class_type.startswith("CheckpointLoader") and class_type[16:].isalnum()
        ):
            input_name = "ckpt_name"
        else:
            continue
        model_name = _safe_relative_comfy_enum(inputs.get(input_name))
        if model_name is None:
            continue
        try:
            facts.append(VideoExecutionModelFact(node_id=node_id, class_type=class_type, input_name=input_name, model_name=model_name))
        except (TypeError, ValueError):
            continue
        if len(facts) >= _MAX_FACT_ROWS:
            break
    return tuple(facts)


def _lora_facts(graph: Mapping[str, Any]) -> tuple[VideoExecutionLoraFact, ...]:
    facts: list[VideoExecutionLoraFact] = []
    for raw_node_id, raw_node in islice(graph.items(), _MAX_GRAPH_NODES):
        node_id = _safe_node_id(raw_node_id)
        if node_id is None or not isinstance(raw_node, Mapping) or raw_node.get("class_type") != _LORA_CLASS:
            continue
        inputs = raw_node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        lora_name = _safe_relative_comfy_enum(inputs.get("lora_name"))
        strength = _safe_number(inputs.get("strength_model"), minimum=-4, maximum=4)
        if lora_name is None or strength is None:
            continue
        try:
            facts.append(VideoExecutionLoraFact(node_id=node_id, lora_name=lora_name, strength_model=float(strength)))
        except (TypeError, ValueError):
            continue
        if len(facts) >= _MAX_FACT_ROWS:
            break
    return tuple(facts)


def _seed_facts(
    graph: Mapping[str, Any],
) -> tuple[
    tuple[int, ...],
    int | None,
    Literal["unreported"],
    Literal["reported", "multiple", "unreported"],
    Literal["comfy_bound_graph"] | None,
]:
    values: list[int] = []
    invalid = False
    seed_inputs = {
        "RandomNoise": "noise_seed",
        "KSampler": "seed",
        "KSamplerAdvanced": "noise_seed",
    }
    for raw_node_id, raw_node in islice(graph.items(), _MAX_GRAPH_NODES):
        del raw_node_id
        if not isinstance(raw_node, Mapping):
            continue
        class_type = raw_node.get("class_type")
        if not isinstance(class_type, str):
            continue
        input_name = seed_inputs.get(class_type)
        if input_name is None:
            continue
        inputs = raw_node.get("inputs")
        if not isinstance(inputs, Mapping) or input_name not in inputs:
            invalid = True
            continue
        seed = _safe_seed(inputs.get(input_name))
        if seed is None:
            invalid = True
            continue
        values.append(seed)
        if len(values) >= _MAX_FACT_ROWS:
            invalid = True
            break
    actual_seeds = tuple(values)
    if len(actual_seeds) == 1 and not invalid:
        return actual_seeds, actual_seeds[0], "unreported", "reported", "comfy_bound_graph"
    if len(actual_seeds) > 1 and not invalid:
        return actual_seeds, None, "unreported", "multiple", None
    return actual_seeds, None, "unreported", "unreported", None


def _media_settings_snapshot(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    int_limits = {
        "duration_ms": (1, 86_400_000),
        "width": (1, 16_384),
        "height": (1, 16_384),
    }
    float_limits = {"fps": (1, 240)}
    for key, (minimum, maximum) in int_limits.items():
        item = value.get(key)
        if type(item) is int and minimum <= item <= maximum:
            result[key] = item
    for key, (minimum, maximum) in float_limits.items():
        item = _safe_number(value.get(key), minimum=minimum, maximum=maximum)
        if item is not None:
            result[key] = item
    codec = value.get("codec")
    if isinstance(codec, str) and codec in _VIDEO_CODECS:
        result["codec"] = codec
    audio = value.get("audio")
    if isinstance(audio, Mapping):
        audio_result: dict[str, Any] = {}
        enabled = _safe_bool(audio.get("enabled"))
        if enabled is not None:
            audio_result["enabled"] = enabled
        audio_codec = audio.get("codec")
        if isinstance(audio_codec, str) and audio_codec in _AUDIO_CODECS:
            audio_result["codec"] = audio_codec
        for key, (minimum, maximum) in {"sample_rate_hz": (8_000, 192_000), "channels": (1, 32)}.items():
            item = audio.get(key)
            if type(item) is int and minimum <= item <= maximum:
                audio_result[key] = item
        if audio_result:
            result["audio"] = audio_result
    return result


def _postprocess_snapshot(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key in ("frame_interpolation", "upscale"):
        flag = _safe_bool(value.get(key))
        if flag is not None:
            result[key] = flag
    for key, (minimum, maximum) in {"target_fps": (0.000001, 120), "scale": (1.000001, 4)}.items():
        number = _safe_number(value.get(key), minimum=minimum, maximum=maximum)
        if number is not None:
            result[key] = number
    return result


def _processing_intent_snapshot(request: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    mode = request.get("video_mode", request.get("mode"))
    if isinstance(mode, str) and mode in _VIDEO_MODES:
        result["mode"] = mode
    h3_mode = request.get("h3_mode")
    if isinstance(h3_mode, str) and h3_mode in _H3_MODES:
        result["h3_mode"] = h3_mode
    operation = request.get("operation")
    if isinstance(operation, str) and operation in _OPERATIONS:
        result["operation"] = operation
    media = _media_settings_snapshot(request.get("media_settings"))
    if media:
        result["media_settings"] = media
    postprocess = _postprocess_snapshot(
        (request.get("media_settings") or {}).get("postprocess")
        if isinstance(request.get("media_settings"), Mapping)
        else request.get("postprocess")
    )
    if postprocess:
        result["postprocess"] = postprocess
    named = request.get("named_inputs")
    if isinstance(named, Mapping):
        named_result: dict[str, Any] = {}
        for key in ("width", "height", "length", "duration_ms"):
            item = named.get(key)
            if type(item) is int and 1 <= item <= 86_400_000:
                named_result[key] = item
        for key in ("fps", "strength", "denoise"):
            item = _safe_number(named.get(key), minimum=0, maximum=240)
            if item is not None:
                named_result[key] = item
        audio = _safe_bool(named.get("audio"))
        if audio is not None:
            named_result["audio"] = audio
        if named_result:
            result["named_inputs"] = named_result
    controls = request.get("workflow_controls")
    if isinstance(controls, Mapping):
        upscale = controls.get("h3_upscale")
        if isinstance(upscale, Mapping):
            enabled = _safe_bool(upscale.get("enabled"))
            if enabled is not None:
                result["h3_upscale"] = {"enabled": enabled}
    return result


def _source_binding_facts(request: Mapping[str, Any]) -> tuple[VideoSourceBindingFact, ...]:
    raw_bindings = request.get("asset_bindings")
    if not isinstance(raw_bindings, Sequence) or isinstance(raw_bindings, (str, bytes, bytearray)):
        raw_bindings = request.get("input_bindings")
    if not isinstance(raw_bindings, Sequence) or isinstance(raw_bindings, (str, bytes, bytearray)):
        return ()
    facts: list[VideoSourceBindingFact] = []
    for raw in raw_bindings[:_MAX_BINDINGS]:
        if not isinstance(raw, Mapping):
            continue
        source_type = raw.get("source_type")
        source_id = raw.get("source_id")
        checksum = raw.get("source_checksum", raw.get("checksum"))
        if source_type not in {"asset", "output_version"} or not _SAFE_OPAQUE_ID.fullmatch(str(source_id or "")):
            continue
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            continue
        media_type = raw.get("media_type")
        role = raw.get("role")
        media_value = media_type if media_type in {"image", "video", "audio"} else None
        role_value = role if isinstance(role, str) and _SAFE_ROLE.fullmatch(role) else None
        try:
            facts.append(
                VideoSourceBindingFact(
                    source_type=source_type,
                    source_id=str(source_id),
                    source_checksum=checksum,
                    media_type=media_value,
                    role=role_value,
                )
            )
        except (TypeError, ValueError):
            continue
    return tuple(facts)


def _facts_status(
    prompt: str | None,
    actual_seed: int | None,
    models: Sequence[VideoExecutionModelFact],
    loras: Sequence[VideoExecutionLoraFact],
    source_bindings: Sequence[VideoSourceBindingFact],
    processing_intent: Mapping[str, Any],
) -> Literal["reported", "partial", "unknown"]:
    count = sum(
        bool(value)
        for value in (prompt, actual_seed is not None, models, loras, source_bindings, processing_intent)
    )
    return "reported" if count >= 2 else "partial" if count == 1 else "unknown"


def build_video_execution_facts(
    request: Mapping[str, Any] | None,
    graph: Mapping[str, Any] | None,
    runtime_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """bound API graph/requestからboundedなsecret-free動画実績snapshotを作る。

    ``graph``はworkerがComfyへsubmitする直前のAPI graph、``request``は不変Run
    requestである。任意の ``runtime_bindings`` はpositive/negative prompt nodeを
    特定するserver-owned宣言だけに使い、結果へコピーしない。入力は変更せず、
    不正値はunknownとしてJSON-ready dictionaryへ投影する。
    """

    request_map = request if isinstance(request, Mapping) else {}
    graph_map = graph if isinstance(graph, Mapping) else {}
    try:
        prompt, prompt_provenance, negative_prompt, negative_prompt_provenance = _prompt_snapshot(
            request_map, graph_map, runtime_bindings,
        )
        seeds, actual_seed, seed_provenance, seed_status, seed_evidence = _seed_facts(graph_map)
        models = _model_facts(graph_map)
        loras = _lora_facts(graph_map)
        source_bindings = _source_binding_facts(request_map)
        processing_intent = _processing_intent_snapshot(request_map)
        facts = VideoExecutionFacts(
            facts_status=_facts_status(prompt, actual_seed, models, loras, source_bindings, processing_intent),
            prompt=prompt,
            prompt_provenance=prompt_provenance,
            negative_prompt=negative_prompt,
            negative_prompt_provenance=negative_prompt_provenance,
            actual_seed=actual_seed,
            actual_seeds=seeds,
            noise_seeds=seeds,
            seed_provenance=seed_provenance,
            seed_status=seed_status,
            seed_evidence=seed_evidence,
            models=models,
            loras=loras,
            source_bindings=source_bindings,
            processing_intent=processing_intent,
        )
        return facts.model_dump(mode="json")
    except Exception:  # noqa: BLE001 - facts are recoverable provenance only
        return VideoExecutionFacts().model_dump(mode="json")


def extract_video_execution_facts(
    request: Mapping[str, Any] | None,
    graph: Mapping[str, Any] | None,
    runtime_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``extract``という命名を使うcaller向けの互換alias。"""

    return build_video_execution_facts(request, graph, runtime_bindings)


__all__ = [
    "VIDEO_EXECUTION_FACTS_SCHEMA_VERSION",
    "VideoExecutionFacts",
    "VideoExecutionLoraFact",
    "VideoExecutionModelFact",
    "VideoSourceBindingFact",
    "build_video_execution_facts",
    "extract_video_execution_facts",
]
