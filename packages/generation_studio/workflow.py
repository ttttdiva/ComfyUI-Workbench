"""Semantic workflow registry and server-owned graph compiler."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import struct
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.exc import IntegrityError

from .comfy import ComfyCapabilities
from .anima_reference import reject_retired_inpaint_graph
from .domain import DomainError, IdempotencyConflict, ScopeContext, ScopeViolation, body_digest, opaque_id
from .security import reject_secret_or_path
from .flux3_klein_profiles import (
    FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT,
    FLUX3_KLEIN_T2I_SYSTEM_PROMPT,
)


# 組込MOSS定義はprincipal単位のreplayとproject row lockを使い、startupと
# project切替の競合でimmutable rowが重複しないようにする。対象キーはこの
# 2件に限定し、任意workflow登録へMOSS lockを拡張しない。
_MOSS_IMAGE_SEED_IDEMPOTENCY_KEYS = frozenset(
    {
        "builtin-image-moss-image-v1",
        "builtin-image-moss-image-v1-dmd-8",
    }
)


class WorkflowDefinitionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=2000)
    input_slots: tuple[str, ...] = ()
    output_slots: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    required_models: tuple[str, ...] = ()
    required_custom_nodes: tuple[str, ...] = ()
    runtime_bindings: dict[str, Any] = Field(default_factory=dict)
    graph_template: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input_slots", "output_slots", "required_capabilities", "required_models", "required_custom_nodes")
    @classmethod
    def clean_slots(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("workflow slots/capabilities must be unique")
        if any(not value or "/" in value or "\\" in value or ".." in value for value in values):
            raise ValueError("unsafe workflow slot")
        return values


@dataclass(frozen=True)
class WorkflowVersionRecord:
    definition_id: str
    version_id: str
    version: int
    definition_hash: str
    compiled_graph_hash: str
    compiler_version: str
    definition: WorkflowDefinitionInput
    compiled_graph: dict[str, Any]


class WorkflowRegistry:
    """In-process registry fake; production persistence is ``workflow_*`` tables."""

    def __init__(self, compiler_version: str = "studio-compiler/1"):
        self.compiler_version = compiler_version
        self._definitions: dict[str, list[WorkflowVersionRecord]] = {}

    def register(self, definition: WorkflowDefinitionInput, *, definition_id: str | None = None) -> WorkflowVersionRecord:
        reject_secret_or_path(definition.graph_template, "graph_template")
        did = definition_id or opaque_id("wfd")
        versions = self._definitions.get(did, [])
        version = len(versions) + 1
        canonical = canonical_json(definition_semantic_payload(definition))
        definition_hash = hashlib.sha256(canonical.encode()).hexdigest()
        graph = self._compile(definition, server_values={})
        reject_retired_inpaint_graph(graph)
        graph_hash = hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        record = WorkflowVersionRecord(
            definition_id=did,
            version_id=opaque_id("wfv"),
            version=version,
            definition_hash=definition_hash,
            compiled_graph_hash=graph_hash,
            compiler_version=self.compiler_version,
            definition=definition,
            compiled_graph=graph,
        )
        versions.append(record)
        self._definitions[did] = versions
        return record

    def get(self, version_id: str) -> WorkflowVersionRecord:
        for versions in self._definitions.values():
            for record in versions:
                if record.version_id == version_id:
                    return record
        raise KeyError("workflow version not found")

    def latest(self, definition_id: str) -> WorkflowVersionRecord:
        versions = self._definitions.get(definition_id)
        if not versions:
            raise KeyError("workflow definition not found")
        return versions[-1]

    def compile_for(
        self,
        version_id: str,
        *,
        capabilities: ComfyCapabilities,
        server_values: Mapping[str, Any],
    ) -> dict[str, Any]:
        record = self.get(version_id)
        if not capabilities.available:
            raise DomainError("workflow capability inventory is unverified")
        missing = [item for item in record.definition.required_capabilities if item not in capabilities.node_classes]
        missing_models = [item for item in record.definition.required_models if item not in capabilities.models]
        missing_nodes = [item for item in record.definition.required_custom_nodes if item not in capabilities.node_classes]
        missing.extend(missing_models)
        missing.extend(missing_nodes)
        if missing:
            raise DomainError(f"workflow capability preflight failed: {','.join(missing)}")
        return self._compile(record.definition, server_values=server_values)

    @staticmethod
    def _compile(definition: WorkflowDefinitionInput, server_values: Mapping[str, Any]) -> dict[str, Any]:
        # Templates are semantic and server-owned.  Runtime values are merged
        # only by this compiler; callers cannot submit arbitrary /prompt graph.
        graph = json.loads(json.dumps(definition.graph_template))
        # Formal API-format workflow templates already contain the complete
        # provider graph.  Persist/submit that graph verbatim so the durable
        # compiled hash is exactly the hash Comfy reports in /history.  The
        # legacy in-process pipeline fixture uses a semantic non-node mapping;
        # retain its metadata envelope for backwards-compatible fake tests.
        if _is_api_graph(graph):
            return graph
        for key, value in server_values.items():
            if key in {"path", "model_path", "storage_path", "filename_prefix"} and isinstance(value, str):
                if value.startswith(("/", "\\")) or ":\\" in value or ".." in value:
                    raise DomainError("server graph value contains an unsafe path")
            graph[f"__studio_{key}"] = value
        graph["__studio_slots"] = {"inputs": list(definition.input_slots), "outputs": list(definition.output_slots)}
        graph["__studio_compiler"] = "server-owned"
        return graph


def canonical_json(value: Any) -> str:
    """Return the one canonical JSON representation used by registry hashes."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def definition_semantic_payload(definition: WorkflowDefinitionInput) -> dict[str, Any]:
    """Return the stable semantic hash payload for a workflow definition.

    ``runtime_bindings`` is an optional server-owned compiler hint.  An empty
    default must not change the public definition digest (or make an old
    client hash differ solely because the field was added); non-empty bindings
    remain part of the immutable semantic identity.
    """

    payload = definition.model_dump(mode="json")
    if not payload.get("runtime_bindings"):
        payload.pop("runtime_bindings", None)
    return payload


def _is_api_graph(value: Any) -> bool:
    """Whether a mapping is a non-empty Comfy API-format node graph."""

    return isinstance(value, Mapping) and bool(value) and all(
        isinstance(node, Mapping)
        and isinstance(node.get("class_type"), str)
        and isinstance(node.get("inputs"), Mapping)
        for node in value.values()
    )


_GRAPH_NODE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_GRAPH_CLASS = re.compile(r"^[A-Za-z0-9_.:-]{1,240}$")
_PROMPT_ID = re.compile(r"^[A-Za-z0-9._:-]{1,160}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_INITIAL_PROOF_CAPABILITY = "runtime_initial_proof"
_INITIAL_PROOF_STATES = frozenset({"reserved", "submitting", "submitted", "uncertain", "verified"})
_VALIDATION_PREFIX_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")
_DYNAMIC_MODEL_SELECTOR = re.compile(r"^__studio_[A-Za-z0-9_-]+__$")
# Windows では "*" をファイル名に使えないため、実在の Comfy input と衝突しない。
_QWEN_IMAGE21_REFERENCE_PLACEHOLDER = re.compile(r"^\*studio_qwen_image21_reference_1\*\.png$")


def _is_dynamic_model_selector(value: Any) -> bool:
    """Return whether a graph model value is bound only at execution time.

    Code-owned image workflows persist a safe placeholder (for example
    ``__studio_checkpoint__``) and replace it with an exact live Comfy enum
    value in the worker binder.  The placeholder is not itself a model that
    should be required from ``/object_info`` during workflow preflight.
    """

    return isinstance(value, str) and bool(_DYNAMIC_MODEL_SELECTOR.fullmatch(value))


def _validate_filename_prefix(value: str) -> None:
    """Allow only the server-owned validation output prefix.

    Comfy's SaveImage/Video nodes use a relative ``filename_prefix``.  The
    registry permits the one output namespace owned by Studio while keeping
    every other path-like graph string rejected.
    """

    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError("workflow filename_prefix is invalid")
    if "\\" in value or re.search(r"^[A-Za-z]:|^[A-Za-z][A-Za-z0-9+.-]*://", value):
        raise ValueError("workflow filename_prefix is unsafe")
    segments = value.split("/")
    if not segments or segments[0] != "codex_validation" or any(
        not segment or segment == ".." or not _VALIDATION_PREFIX_SEGMENT.fullmatch(segment)
        for segment in segments
    ):
        raise ValueError("workflow filename_prefix is outside codex_validation")


def validate_api_graph(value: Any, *, allow_empty: bool = True) -> dict[str, Any]:
    """Validate a ComfyUI API-format graph before it reaches PostgreSQL.

    UI workflow JSON (``nodes``/``links``) and arbitrary prompt payloads are
    deliberately rejected.  The graph remains a server-owned source template;
    callers never submit a graph directly to ``/prompt``.
    """

    if not isinstance(value, Mapping):
        raise ValueError("workflow API graph must be an object")
    if not value and not allow_empty:
        raise ValueError("workflow API graph must contain at least one node")
    reject_secret_or_path(value, "workflow.api_graph")

    def plan_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, child in pairs:
            if key in result:
                raise ValueError("Context Loop plan_jsonのkeyが重複しています")
            result[key] = child
        return result

    def reject_json_constant(_: str) -> None:
        raise ValueError("Context Loop plan_jsonに非JSON数値があります")

    def reject_graph_keys(node: Any, *, class_type: str | None = None, inputs: bool = False) -> None:
        if isinstance(node, Mapping):
            for raw_key, child in node.items():
                lowered = str(raw_key).lower()
                if (inputs and (class_type, lowered) in {
                        ("MiniMaxH3RefModsLoader", "max_total_tokens"),
                        ("MiniMaxH3RefModExtract", "max_tokens")}
                        and type(child) is int and 0 <= child <= 2**31 - 1):
                    continue
                if any(token in lowered for token in ("path", "directory", "cwd", "command", "token", "secret", "credential")):
                    raise ValueError("workflow graph contains an unsafe field")
                if (inputs and class_type in {"MiniMaxH3ChainPlan", "MiniMaxH3ChainPlanModern"}
                        and lowered == "plan_json"):
                    # JSONの改行escapeをpathと誤認しない。元の文字列はhashのため保持し、
                    # decodeしたobjectに既存のsecret/path検査を再帰適用する。
                    if not isinstance(child, str) or len(child) > 1024 * 1024:
                        raise ValueError("Context Loop plan_jsonの文字列が不正です")
                    try:
                        plan = json.loads(child, object_pairs_hook=plan_object,
                                          parse_constant=reject_json_constant)
                    except (ValueError, RecursionError) as exc:
                        raise ValueError("Context Loop plan_jsonが不正です") from exc
                    if not isinstance(plan, dict):
                        raise ValueError("Context Loop plan_jsonはobjectである必要があります")
                    reject_secret_or_path(plan, "workflow.plan_json")
                    reject_graph_keys(plan)
                    continue
                if (inputs and class_type == "PrimitiveStringMultiline"
                        and raw_key == "value" and isinstance(child, str)
                        and child in (FLUX3_KLEIN_T2I_SYSTEM_PROMPT,
                                      FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT)):
                    # 公式の固定命令中の省略記号・escapeはfilesystem selectorではない。
                    # この2定数との完全一致だけを許可し、任意textや別inputへ拡張しない。
                    # 原文を保持してimmutable定義/hashとruntime検証を変えない。
                    continue
                if lowered == "filename_prefix":
                    _validate_filename_prefix(child)
                    continue
                # Context Loopの専用出力先だけを許可し、任意の相対pathは拒否する。
                if (inputs and class_type == "MiniMaxH3ChainAssemble"
                        and lowered == "output_subfolder"
                        and child == "codex_validation/h3_production"):
                    continue
                if (inputs and class_type == "MiniMaxH3ContexMaskedTarget"
                        and lowered == "mask_conversion"):
                    # This exact Context Loop combo label contains a slash but
                    # is a typed mask policy, never a filesystem path. Keep the
                    # exception closed to the installed H3 exact mode; live
                    # node-schema validation still checks its enum membership.
                    if child != "H3 exact (causal/token max)":
                        raise ValueError("H3 masked-target conversion mode is unsupported")
                    continue
                if _is_known_model_enum_input(class_type, lowered, inputs=inputs) and isinstance(child, str):
                    if not _is_safe_relative_model_enum(child):
                        raise ValueError("workflow model enum is not a safe relative value")
                    # A model/LoRA filename is a server-owned enum label.  It
                    # is still checked against the live exact enum by the
                    # adapter/worker gate; this exception only prevents the
                    # generic path scanner from rejecting a safe subfolder.
                    continue
                if (inputs and isinstance(child, str)
                        and ((class_type == "LoadImage" and lowered == "image"
                              and re.fullmatch(r"codex_validation/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?:png|jpg|jpeg|webp)", child))
                             or (class_type == "MiniMaxH3RefModsLoader"
                                 and re.fullmatch(r"mod_[1-8]", lowered)
                                 and re.fullmatch(r"(?:codex_validation|studio)/[A-Za-z0-9_-][A-Za-z0-9_.-]*", child)))
                        and ".." not in child and not child.endswith((".", " "))):
                    continue
                if "filename" in lowered and isinstance(child, str) and ("/" in child or "\\" in child or ".." in child):
                    raise ValueError("workflow filename label contains a path")
                reject_graph_keys(child, class_type=class_type, inputs=False)
        elif isinstance(node, str):
            if "/" in node or "\\" in node or ".." in node or re.search(r"^[A-Za-z]:|^[A-Za-z][A-Za-z0-9+.-]*://", node):
                raise ValueError("workflow graph contains a path-like value")
        elif isinstance(node, (list, tuple)):
            for child in node:
                reject_graph_keys(child)

    graph: dict[str, Any] = {}
    for raw_node_id, raw_node in value.items():
        node_id = str(raw_node_id)
        if not _GRAPH_NODE_ID.fullmatch(node_id):
            raise ValueError("workflow graph node id is invalid")
        if not isinstance(raw_node, Mapping):
            raise ValueError("workflow graph node must be an object")
        if "class_type" not in raw_node or not isinstance(raw_node.get("class_type"), str) or not _GRAPH_CLASS.fullmatch(str(raw_node["class_type"])):
            raise ValueError("workflow graph node class_type is required")
        inputs = raw_node.get("inputs")
        if not isinstance(inputs, Mapping):
            raise ValueError("workflow graph node inputs must be an object")
        reject_graph_keys(inputs, class_type=str(raw_node["class_type"]), inputs=True)
        reject_graph_keys({key: child for key, child in raw_node.items() if key != "inputs"})
        # Paths/credentials can be hidden under arbitrary input names.  The
        # recursive guard catches absolute/traversal values and secret keys;
        # this explicit key check also blocks relative filesystem selectors.
        graph[node_id] = json.loads(json.dumps(dict(raw_node), ensure_ascii=False))
    return graph


_MODEL_SELECTOR_KEY = re.compile(r"(?:^|_)(?:model|ckpt|checkpoint|lora|vae|embedding|clip|unet|controlnet|upscale|audio_encoder|text_encoder)(?:$|_)", re.IGNORECASE)
_SAFE_MODEL_ENUM_INPUTS = frozenset(
    {
        ("UNETLoader", "unet_name"),
        ("CheckpointLoaderSimple", "ckpt_name"),
        ("CLIPLoader", "clip_name"),
        ("VAELoader", "vae_name"),
        ("AudioEncoderLoader", "audio_encoder_name"),
        ("LTXAVTextEncoderLoader", "text_encoder"),
        ("LTXAVTextEncoderLoader", "ckpt_name"),
        ("LTXVAudioVAELoader", "ckpt_name"),
        ("LatentUpscaleModelLoader", "model_name"),
        ("LoraLoaderModelOnly", "lora_name"),
        # Kaloscope MOSS: adapter 重み・artist bank・encoder の model folder も live enum で照合する。
        ("KaloscopeStyleAdapterLoader", "checkpoint"),
        ("KaloscopeStyleEncoderLoader", "model_folder"),
        ("KaloscopeStyleArtist", "bank"),
        ("KaloscopeStyleArtistMix", "bank"),
        ("FeiHouEasyH3RemixLoader", "remix_model"),
        ("FeiHouEasyH3RemixLoader", "text_encoder"),
        ("FeiHouEasyH3RemixLoader", "video_vae"),
        ("FeiHouEasyH3RemixLoader", "audio_vae"),
        ("FeiHouEasyH3SampleEnhancer2nd", "latent_upscaler"),
    }
)


def _is_safe_relative_model_enum(value: Any) -> bool:
    """Accept a server-owned relative Comfy enum without granting path access.

    This predicate is intentionally limited to known model-loader input pairs
    at its call sites.  It validates the enum label shape only; live exact
    enum membership remains the responsibility of the Comfy capability gate.
    """

    if (
        not isinstance(value, str)
        or not value
        or len(value) > 256
        or value != value.strip()
        or any(ord(char) < 32 for char in value)
    ):
        return False
    if value.startswith(("/", "\\")) or re.fullmatch(r"[A-Za-z]:.*", value) or ":" in value:
        return False
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value):
        return False
    canonical = value.replace("\\", "/")
    parts = canonical.split("/")
    if any(part in {"", ".", ".."} or part.endswith((".", " ")) for part in parts):
        return False
    return True


def _is_known_model_enum_input(class_type: str | None, input_name: str, *, inputs: bool) -> bool:
    return bool(inputs and class_type is not None and (str(class_type), input_name) in _SAFE_MODEL_ENUM_INPUTS)


def _is_non_model_selector(class_type: str, input_name: str) -> bool:
    # This is the LoRA loader's mode enum, not a model filename; its value is
    # still checked against the live node/input enum in _missing_graph_inputs.
    return (class_type, input_name) in {("DaSiWa_LTX2LoraLoader", "model_type"),
        ("FeiHouEasyH3RemixLoader", "second_sampling_model")}


def _graph_class_types(graph: Mapping[str, Any]) -> set[str]:
    return {str(node.get("class_type")) for node in graph.values() if isinstance(node, Mapping) and isinstance(node.get("class_type"), str)}


def _graph_model_selectors(graph: Mapping[str, Any]) -> set[str]:
    """Extract model selector labels without treating node links as paths."""

    values: set[str] = set()
    for node in graph.values():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        class_type = str(node.get("class_type") or "")
        for raw_key, raw_value in node["inputs"].items():
            key = str(raw_key)
            if _is_non_model_selector(class_type, key):
                continue
            if (not _MODEL_SELECTOR_KEY.search(key) and not _is_known_model_enum_input(class_type, key, inputs=True)) or not isinstance(raw_value, str):
                continue
            if _is_known_model_enum_input(class_type, key, inputs=True):
                if not _is_safe_relative_model_enum(raw_value):
                    raise ValueError("workflow model selector is not a safe relative enum")
            elif "/" in raw_value or "\\" in raw_value or ".." in raw_value or "\x00" in raw_value:
                raise ValueError("workflow model selector contains a path")
            elif not raw_value.strip() or len(raw_value) > 256:
                raise ValueError("workflow model selector is invalid")
            values.add(raw_value)
    return values


def _model_inventory_evidence(
    definition: WorkflowDefinitionInput,
    capabilities: ComfyCapabilities,
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Return model inventory plus graph-bound exact enum evidence.

    ``ComfyAdapter.capabilities().models`` intentionally omits some relative
    subfolder labels.  For known model-loader pairs, the exact value in that
    node/input enum is equally strong server-owned evidence.  Unknown fields
    and same-named values from another node never receive this supplement.
    """

    models = set(capabilities.models or ())
    known_values: set[str] = set()
    exact_values: set[str] = set()
    strict_values: set[str] = set()
    unknown_values: set[str] = set()
    nodes = set(capabilities.node_classes or ())
    enum_by_class = capabilities.node_input_enums or {}
    for node in definition.graph_template.values():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        class_type = str(node.get("class_type") or "")
        for raw_input, raw_value in node["inputs"].items():
            input_name = str(raw_input)
            if _is_non_model_selector(class_type, input_name):
                continue
            if ((not _MODEL_SELECTOR_KEY.search(input_name) and (class_type, input_name) not in _SAFE_MODEL_ENUM_INPUTS)
                    or not isinstance(raw_value, str) or _is_dynamic_model_selector(raw_value)):
                continue
            if (class_type, input_name) not in _SAFE_MODEL_ENUM_INPUTS:
                unknown_values.add(raw_value)
                continue
            known_values.add(raw_value)
            if not _is_safe_relative_model_enum(raw_value) or class_type not in nodes:
                continue
            class_enums = enum_by_class.get(class_type, {})
            allowed = class_enums.get(input_name) if isinstance(class_enums, Mapping) else None
            if isinstance(allowed, Sequence) and allowed:
                strict_values.add(raw_value)
                if raw_value in {str(item) for item in allowed}:
                    exact_values.add(raw_value)
            elif "/" in raw_value or "\\" in raw_value:
                strict_values.add(raw_value)
    models.update(exact_values)
    return models, known_values, exact_values, unknown_values, strict_values


def _missing_graph_inputs(definition: WorkflowDefinitionInput, capabilities: ComfyCapabilities) -> set[str]:
    if not capabilities.node_inputs and not capabilities.node_input_enums:
        return set()
    missing: set[str] = set()
    for node_id, node in definition.graph_template.items():
        if not isinstance(node, Mapping):
            continue
        class_name = str(node.get("class_type", ""))
        allowed = set(capabilities.node_inputs.get(class_name, ()))
        enum_inputs = capabilities.node_input_enums.get(class_name, {})
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        for input_name in inputs:
            input_name = str(input_name)
            if capabilities.node_inputs and class_name in capabilities.node_inputs and input_name not in allowed:
                missing.add(f"{class_name}.{input_name}")
                continue
            allowed_values = enum_inputs.get(input_name)
            if not allowed_values:
                continue
            raw_value = inputs[input_name]
            # Dynamic server-owned model bindings are intentionally not
            # provider enum values until the execution selection is resolved.
            # Their exact live value is checked later by the image workflow
            # binder against the selected catalog model.
            if _is_dynamic_model_selector(raw_value):
                continue
            # Qwen-Image-2.1 image_edit の登録 template は参照画像を
            # server-owned placeholder で持つ。実ファイル名は worker binder が
            # staged 名へ置換・検証するため、この固定形だけを enum 照合から外す。
            if (
                class_name == "LoadImage"
                and input_name == "image"
                and isinstance(raw_value, str)
                and _QWEN_IMAGE21_REFERENCE_PLACEHOLDER.fullmatch(raw_value)
            ):
                continue
            # API-format links are represented as ``[node_id, socket]`` and
            # are not combo values.  Every other scalar/list value must be an
            # exact member of the provider enum.  This checks list-valued
            # combo inputs element-by-element without weakening scalar checks.
            if (
                isinstance(raw_value, (list, tuple))
                and len(raw_value) == 2
                and isinstance(raw_value[1], int)
                and isinstance(raw_value[0], (str, int))
                and str(raw_value[0]) in definition.graph_template
            ):
                continue
            values = list(raw_value) if isinstance(raw_value, (list, tuple)) else [raw_value]
            if any(not isinstance(value, str) or value not in allowed_values for value in values):
                missing.add(f"{class_name}.{input_name}")
    return missing


def _slot_names(values: Any, field: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, Mapping) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"workflow {field} must be an array")
    result: list[str] = []
    for item in values:
        if isinstance(item, Mapping):
            item = item.get("name")
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"workflow {field} contains an invalid slot")
        result.append(item.strip())
    if len(result) != len(set(result)):
        raise ValueError(f"workflow {field} must be unique")
    return tuple(result)


def normalize_definition_payload(payload: Mapping[str, Any], *, compiler_version: str | None = None) -> tuple[WorkflowDefinitionInput, dict[str, Any], str | None, str]:
    """Normalize supported API DTO aliases into the semantic registry model."""

    nested = payload.get("studio_definition")
    if nested is None:
        nested = payload.get("definition")
    source: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else {}
    # Top-level fields intentionally override a nested object.  This keeps the
    # wire format convenient while retaining one canonical hash.
    for key, value in payload.items():
        if key not in {"studio_definition", "definition", "api_graph", "api_workflow", "workflow_json", "workflow", "idempotency_key"}:
            source[key] = value
    name = source.get("name") or source.get("label")
    if not isinstance(name, str):
        raise ValueError("workflow name/label is required")
    graph = payload.get("api_graph")
    if graph is None:
        graph = payload.get("api_workflow")
    if graph is None:
        graph = payload.get("workflow_json")
    if graph is None:
        candidate = payload.get("workflow")
        # ``workflow`` may be a graph, but a semantic nested object is not.
        graph = candidate if isinstance(candidate, Mapping) and any(isinstance(v, Mapping) and "class_type" in v for v in candidate.values()) else source.get("graph_template", {})
    graph = validate_api_graph(graph or {}, allow_empty=False)
    _graph_model_selectors(graph)
    semantic = WorkflowDefinitionInput(
        name=name,
        description=str(source.get("description") or ""),
        input_slots=_slot_names(source.get("input_slots", source.get("inputs", ())), "input_slots"),
        output_slots=_slot_names(source.get("output_slots", source.get("outputs", ())), "output_slots"),
        required_capabilities=tuple(str(value) for value in (source.get("required_capabilities") or source.get("capabilities") or ())),
        required_models=tuple(str(value) for value in (source.get("required_models") or ())),
        required_custom_nodes=tuple(str(value) for value in (source.get("required_custom_nodes") or ())),
        # Builtin code-owned workflows use this server-side binding map to
        # keep worker node IDs out of execution branches.  Preserve it during
        # payload normalization so durable Workflow Registry versions retain
        # the exact immutable semantic contract instead of silently dropping
        # the map before hashing/persistence.
        runtime_bindings=dict(source.get("runtime_bindings") or {}) if isinstance(source.get("runtime_bindings") or {}, Mapping) else {},
        graph_template=graph,
    )
    reject_secret_or_path(semantic.model_dump(mode="json"), "workflow.definition")
    ui_source_ref = source.get("ui_source_ref")
    if ui_source_ref is not None:
        if not isinstance(ui_source_ref, str) or not ui_source_ref or re.search(r"(?:^[A-Za-z]:[\\/]|^[\\/]|\\\\|\.\.)", ui_source_ref):
            raise ValueError("workflow ui_source_ref is unsafe")
    compiler = compiler_version or source.get("compiler_version") or "studio-compiler/1"
    if not isinstance(compiler, str) or not compiler.strip() or len(compiler) > 80:
        raise ValueError("workflow compiler_version is invalid")
    return semantic, graph, ui_source_ref, compiler.strip()


def _capability_names(definition: WorkflowDefinitionInput) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (
                *definition.required_capabilities,
                *definition.required_models,
                *definition.required_custom_nodes,
                *_graph_class_types(definition.graph_template),
                *(item for item in _graph_model_selectors(definition.graph_template) if not _is_dynamic_model_selector(item)),
            )
        )
    )


def _missing_capabilities(definition: WorkflowDefinitionInput, capabilities: ComfyCapabilities) -> list[str]:
    """Return category-aware live capability misses.

    Models and custom-node classes are distinct inventories even when a
    provider happens to expose the same string in both.  Treating them as one
    union would let a model declaration be satisfied by a node (or vice
    versa), weakening the render-profile and runtime verification gate.
    """

    static_model_selectors = {item for item in _graph_model_selectors(definition.graph_template) if not _is_dynamic_model_selector(item)}
    if not capabilities.available:
        return sorted(set(_capability_names(definition)) | _graph_class_types(definition.graph_template) | static_model_selectors | _missing_graph_inputs(definition, capabilities) | {"capability_inventory"})
    nodes = set(capabilities.node_classes)
    models, _known_model_values, exact_model_values, unknown_model_values, strict_model_values = _model_inventory_evidence(definition, capabilities)
    missing = (
        (set(definition.required_capabilities) - nodes)
        | (set(definition.required_custom_nodes) - nodes)
        | (set(definition.required_models) - models)
        | (_graph_class_types(definition.graph_template) - nodes)
        | (static_model_selectors - models)
        | (strict_model_values - exact_model_values)
        | unknown_model_values
        | _missing_graph_inputs(definition, capabilities)
    )
    # Mode enums are not model files, but omitting their live enum evidence
    # must not turn an unavailable or unknown mode into a verified workflow.
    for node in definition.graph_template.values():
        if not isinstance(node, Mapping) or node.get("class_type") != "DaSiWa_LTX2LoraLoader":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping) or "model_type" not in inputs:
            continue
        enums = capabilities.node_input_enums.get("DaSiWa_LTX2LoraLoader", {})
        allowed = enums.get("model_type", ()) if isinstance(enums, Mapping) else ()
        if not allowed or inputs["model_type"] not in allowed:
            missing.add("DaSiWa_LTX2LoraLoader.model_type")
    graph_required_models = set(definition.required_models) & strict_model_values
    missing |= graph_required_models - exact_model_values
    return sorted(missing)


def _capability_available(name: str, definition: WorkflowDefinitionInput, capabilities: ComfyCapabilities) -> bool:
    if not capabilities.available:
        return False
    nodes = set(capabilities.node_classes)
    models, _known_model_values, exact_model_values, unknown_model_values, strict_model_values = _model_inventory_evidence(definition, capabilities)
    result = True
    if name in definition.required_capabilities or name in definition.required_custom_nodes or name in _graph_class_types(definition.graph_template):
        result = result and name in nodes
    if name in definition.required_models or name in {item for item in _graph_model_selectors(definition.graph_template) if not _is_dynamic_model_selector(item)}:
        if name in unknown_model_values or name in strict_model_values:
            result = result and name in exact_model_values
        else:
            result = result and name in models
    return result


def _is_runtime_verified(capabilities: Sequence[Any]) -> bool:
    for row in capabilities:
        if str(getattr(row, "capability", "")) == "runtime_smoke" and bool(getattr(row, "available", False)):
            evidence = getattr(row, "evidence_json", {}) or {}
            if isinstance(evidence, Mapping) and evidence.get("status") == "verified":
                return True
    return False


def _assert_immutable_hashes(version: Any) -> None:
    """Recompute persisted hashes before exposing or verifying a version."""

    raw_semantic = getattr(version, "studio_definition_json", {}) if not isinstance(version, Mapping) else version.get("studio_definition")
    raw_compiled = getattr(version, "compiled_graph_json", {}) if not isinstance(version, Mapping) else version.get("compiled_graph")
    if not isinstance(raw_semantic, Mapping) or not isinstance(raw_compiled, Mapping):
        raise DomainError("workflow immutable source is not valid JSON")
    semantic = dict(raw_semantic or {})
    compiled = dict(raw_compiled or {})
    try:
        semantic_model = WorkflowDefinitionInput.model_validate(semantic)
        expected_semantic = definition_semantic_payload(semantic_model)
    except Exception as exc:
        raise DomainError("workflow immutable source is not valid") from exc
    expected_definition = hashlib.sha256(canonical_json(expected_semantic).encode()).hexdigest()
    # Rows written before the optional runtime-binding field was made
    # hash-stable used the full serialized model (including an empty `{}`).
    # Accept that representation during hydration while emitting the compact
    # semantic digest for all new registrations.
    legacy_definition = hashlib.sha256(canonical_json(semantic).encode()).hexdigest()
    expected_compiled = hashlib.sha256(canonical_json(compiled).encode()).hexdigest()
    stored_definition = str(getattr(version, "definition_hash", "") if not isinstance(version, Mapping) else version.get("definition_hash") or "")
    stored_compiled = str(getattr(version, "compiled_graph_hash", "") if not isinstance(version, Mapping) else version.get("compiled_graph_hash") or "")
    if not _SHA256.fullmatch(stored_definition) or stored_definition not in {expected_definition, legacy_definition}:
        raise DomainError("workflow definition hash does not match immutable source")
    if not _SHA256.fullmatch(stored_compiled) or stored_compiled != expected_compiled:
        raise DomainError("workflow compiled graph hash does not match immutable source")


def _assert_persisted_version_safe(version: Any) -> WorkflowDefinitionInput:
    """Re-run immutable hash and graph safety checks on every DB read."""

    _assert_immutable_hashes(version)
    raw = getattr(version, "studio_definition_json", {}) if not isinstance(version, Mapping) else version.get("studio_definition")
    semantic = WorkflowDefinitionInput.model_validate(dict(raw or {}))
    if _is_api_graph(semantic.graph_template):
        validate_api_graph(semantic.graph_template, allow_empty=False)
        _graph_model_selectors(semantic.graph_template)
    else:
        # Keep the typed in-process/legacy semantic compiler contract
        # available to the pipeline fake; its exact metadata envelope is
        # still cross-linked below and is never accepted by formal API rows.
        reject_secret_or_path(semantic.graph_template, "workflow.graph_template")
    compiled = getattr(version, "compiled_graph_json", {}) if not isinstance(version, Mapping) else version.get("compiled_graph")
    if not isinstance(compiled, Mapping):
        raise DomainError("workflow compiled graph is not an object")
    # Recompile the immutable semantic source with the server compiler and
    # bind it byte-for-byte to the stored graph/hash.  Individual hash checks
    # alone would allow an operator/DB mutation to update semantic and
    # compiled columns independently while retaining internally valid hashes.
    recompiled = WorkflowRegistry._compile(semantic, server_values={})
    if canonical_json(compiled) != canonical_json(recompiled):
        raise DomainError("workflow compiled graph does not match semantic source")
    stored_compiled_hash = str(getattr(version, "compiled_graph_hash", "") if not isinstance(version, Mapping) else version.get("compiled_graph_hash") or "")
    recompiled_hash = hashlib.sha256(canonical_json(recompiled).encode()).hexdigest()
    if stored_compiled_hash != recompiled_hash:
        raise DomainError("workflow compiled graph hash does not match server compilation")
    if _is_api_graph(semantic.graph_template):
        # Formal registry versions must remain pure API graphs.  Legacy
        # semantic fixtures use the server metadata envelope above and are
        # still checked by the exact compiler cross-link.
        validate_api_graph(compiled, allow_empty=False)
    else:
        reject_secret_or_path(compiled, "workflow.compiled_graph")
    return semantic


class InMemoryWorkflowRegistry(WorkflowRegistry):
    """Explicit fake implementation of the server-owned HTTP registry."""

    is_fake = True

    def __init__(self, compiler_version: str = "studio-compiler/1") -> None:
        super().__init__(compiler_version)
        self._scoped: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._idempotency: dict[tuple[str, str, str, str], tuple[str, str, dict[str, Any]]] = {}

    @staticmethod
    def _scope(scope: ScopeContext) -> tuple[str, str]:
        if scope.project_id is None:
            raise ScopeViolation("workflow registry requires project scope")
        return scope.workspace_id, scope.project_id

    def _require_admin(self, scope: ScopeContext) -> None:
        if not scope.can_admin():
            raise ScopeViolation("workflow registry mutation requires owner or admin")

    def _prepare(self, payload: Mapping[str, Any]) -> tuple[WorkflowDefinitionInput, dict[str, Any], str | None, str]:
        return normalize_definition_payload(payload, compiler_version=self.compiler_version)

    def _idempotency_lookup(
        self,
        scope: ScopeContext,
        key: str,
        purpose: str,
        digest: str,
    ) -> dict[str, Any] | None:
        if scope.project_id is None:
            return None
        previous = self._idempotency.get((scope.principal_id, scope.workspace_id, scope.project_id, key))
        if previous is None:
            return None
        previous_purpose, previous_digest, response = previous
        if previous_purpose != purpose or previous_digest != digest:
            raise IdempotencyConflict("workflow idempotency key was reused with a different request")
        return response

    @staticmethod
    def _response(scope: ScopeContext, item: Mapping[str, Any]) -> dict[str, Any]:
        result = json.loads(json.dumps(dict(item), default=str))
        result.setdefault("workspace_id", scope.workspace_id)
        result.setdefault("project_id", scope.project_id)
        return result

    def _definition_response(self, scope: ScopeContext, bucket: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(bucket["definition"])
        result["versions"] = [
            {
                "workflow_version_id": item.get("workflow_version_id"),
                "version": item.get("version"),
                "definition_hash": item.get("definition_hash"),
                "verification": item.get("verification", "unverified"),
                "active": bool(item.get("active")),
                "immutable": bool(item.get("immutable", True)),
            }
            for item in bucket.get("versions", ())
        ]
        return self._response(scope, result)

    async def create_definition(self, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str | None = None, adapter: Any | None = None) -> dict[str, Any]:
        self._require_admin(scope)
        workspace_id, project_id = self._scope(scope)
        if not idempotency_key:
            raise DomainError("workflow registration requires Idempotency-Key")
        digest = body_digest(dict(payload))
        idem = (scope.principal_id, workspace_id, project_id, idempotency_key)
        previous = self._idempotency_lookup(scope, idempotency_key, "workflow_definition", digest)
        if previous is not None:
            return self._response(scope, previous)
        definition, _graph, ui_source_ref, compiler = self._prepare(payload)
        definition_id = str(payload.get("definition_id") or opaque_id("wfd"))
        version_id = opaque_id("wfv")
        compiled = self._compile(definition, server_values={})
        reject_retired_inpaint_graph(compiled)
        now = datetime.now(timezone.utc).isoformat()
        item = {
            "workflow_definition_id": definition_id,
            "workflow_version_id": version_id,
            "version": 1,
            "name": definition.name,
            "label": definition.name,
            "description": definition.description,
            "definition_hash": hashlib.sha256(canonical_json(definition_semantic_payload(definition)).encode()).hexdigest(),
            "compiled_graph_hash": hashlib.sha256(canonical_json(compiled).encode()).hexdigest(),
            "compiler_version": compiler,
            "studio_definition": definition.model_dump(mode="json"),
            "compiled_graph": compiled,
            "ui_source_ref": ui_source_ref,
            "capabilities": [{"capability": name, "available": False, "evidence": {"source": "registration"}} for name in _capability_names(definition)],
            "verification": "unverified",
            "active": False,
            "active_version_id": None,
            "immutable": True,
            "created_at": now,
        }
        key = (workspace_id, project_id, definition_id)
        if key in self._scoped:
            raise DomainError("workflow definition registration conflict")
        self._scoped[key] = {"definition": item, "versions": [item]}
        self._idempotency[idem] = ("workflow_definition", digest, item)
        return self._response(scope, item)

    async def create_version(self, scope: ScopeContext, definition_id: str, payload: Mapping[str, Any], *, idempotency_key: str | None = None, adapter: Any | None = None) -> dict[str, Any]:
        self._require_admin(scope)
        workspace_id, project_id = self._scope(scope)
        if not idempotency_key:
            raise DomainError("workflow registration requires Idempotency-Key")
        digest = body_digest({"definition_id": definition_id, **dict(payload)})
        idem = (scope.principal_id, workspace_id, project_id, idempotency_key)
        previous = self._idempotency_lookup(scope, idempotency_key, "workflow_version", digest)
        if previous is not None:
            return self._response(scope, previous)
        bucket = self._scoped.get((workspace_id, project_id, definition_id))
        if bucket is None:
            raise ScopeViolation("workflow definition not found")
        definition, _graph, ui_source_ref, compiler = self._prepare({**payload, "name": bucket["definition"]["name"]})
        version = len(bucket["versions"]) + 1
        compiled = self._compile(definition, server_values={})
        reject_retired_inpaint_graph(compiled)
        item = {
            "workflow_definition_id": definition_id,
            "workflow_version_id": opaque_id("wfv"),
            "version": version,
            "name": bucket["definition"]["name"],
            "label": bucket["definition"]["name"],
            "description": definition.description,
            "definition_hash": hashlib.sha256(canonical_json(definition_semantic_payload(definition)).encode()).hexdigest(),
            "compiled_graph_hash": hashlib.sha256(canonical_json(compiled).encode()).hexdigest(),
            "compiler_version": compiler,
            "studio_definition": definition.model_dump(mode="json"),
            "compiled_graph": compiled,
            "ui_source_ref": ui_source_ref,
            "capabilities": [{"capability": name, "available": False, "evidence": {"source": "registration"}} for name in _capability_names(definition)],
            "verification": "unverified",
            "active": False,
            "immutable": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        bucket["versions"].append(item)
        self._idempotency[idem] = ("workflow_version", digest, item)
        return self._response(scope, item)

    async def list_definitions(self, scope: ScopeContext) -> list[dict[str, Any]]:
        workspace_id, project_id = self._scope(scope)
        return [self._definition_response(scope, bucket) for (ws, prj, _), bucket in self._scoped.items() if ws == workspace_id and prj == project_id]

    async def get_definition(self, scope: ScopeContext, definition_id: str) -> dict[str, Any]:
        workspace_id, project_id = self._scope(scope)
        bucket = self._scoped.get((workspace_id, project_id, definition_id))
        if bucket is None:
            raise ScopeViolation("workflow definition not found")
        return self._definition_response(scope, bucket)

    async def list_versions(self, scope: ScopeContext, definition_id: str) -> list[dict[str, Any]]:
        workspace_id, project_id = self._scope(scope)
        bucket = self._scoped.get((workspace_id, project_id, definition_id))
        if bucket is None:
            raise ScopeViolation("workflow definition not found")
        return [self._response(scope, item) for item in bucket["versions"]]

    async def get_version(self, scope: ScopeContext, version_id: str) -> dict[str, Any]:
        workspace_id, project_id = self._scope(scope)
        for (ws, prj, _), bucket in self._scoped.items():
            if (ws, prj) != (workspace_id, project_id):
                continue
            for item in bucket["versions"]:
                if item["workflow_version_id"] == version_id:
                    return self._response(scope, item)
        raise ScopeViolation("workflow version not found")

    def _find_item(self, scope: ScopeContext, version_id: str) -> dict[str, Any]:
        workspace_id, project_id = self._scope(scope)
        for (ws, prj, _), bucket in self._scoped.items():
            if (ws, prj) != (workspace_id, project_id):
                continue
            for item in bucket["versions"]:
                if item["workflow_version_id"] == version_id:
                    return item
        raise ScopeViolation("workflow version not found")

    async def validate(self, scope: ScopeContext, version_id: str, *, adapter: Any) -> dict[str, Any]:
        self._require_admin(scope)
        item = self._find_item(scope, version_id)
        capabilities = await adapter.capabilities()
        semantic = WorkflowDefinitionInput.model_validate(item["studio_definition"])
        required = set(_capability_names(semantic))
        missing = _missing_capabilities(semantic, capabilities)
        item["capabilities"] = [{"capability": name, "available": _capability_available(name, semantic, capabilities), "evidence": {"server_version": capabilities.server_version, "object_info_hash": capabilities.object_info_hash, "source": "comfy.object_info"}} for name in required]
        item["preflight"] = "ready" if not missing else "blocked"
        item["missing_capabilities"] = missing
        return self._response(scope, item)

    async def verify(self, scope: ScopeContext, version_id: str, evidence: Mapping[str, Any], *, adapter: Any, idempotency_key: str | None = None) -> dict[str, Any]:
        self._require_admin(scope)
        if not idempotency_key:
            raise DomainError("workflow verification requires Idempotency-Key")
        item = self._find_item(scope, version_id)
        digest = body_digest({"version_id": version_id, **dict(evidence)})
        idem = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        previous = self._idempotency_lookup(scope, idempotency_key, "workflow_verify", digest)
        if previous is not None:
            return self._response(scope, previous)
        live = await adapter.capabilities()
        semantic = WorkflowDefinitionInput.model_validate(item["studio_definition"])
        missing = _missing_capabilities(semantic, live)
        if missing:
            raise DomainError(f"workflow capability preflight failed:{','.join(missing)}")
        checked = await _verify_runtime_evidence(item, evidence, adapter, scope=scope)
        item["capabilities"] = list(item.get("capabilities") or ()) + [{"capability": "runtime_smoke", "available": True, "evidence": checked}]
        item["verification"] = "verified"
        item["active"] = True
        for (ws, prj, _), bucket in self._scoped.items():
            if (ws, prj) == (scope.workspace_id, scope.project_id):
                bucket["definition"]["active_version_id"] = version_id if version_id in {row.get("workflow_version_id") for row in bucket["versions"]} else bucket["definition"].get("active_version_id")
                for row in bucket["versions"]:
                    row["active"] = row.get("workflow_version_id") == bucket["definition"].get("active_version_id")
        item["evidence"] = checked
        self._idempotency[idem] = ("workflow_verify", digest, item)
        return self._response(scope, item)

    async def assert_render_profile_allowed(self, scope: ScopeContext, version_id: str, payload: Mapping[str, Any], capabilities: ComfyCapabilities | None = None) -> dict[str, Any]:
        item = await self.get_version(scope, version_id)
        if item.get("verification") != "verified" or not item.get("active"):
            raise DomainError("render profile requires an active, verified workflow version")
        definition = item.get("studio_definition") or {}
        required = set(definition.get("required_capabilities", ())) | set(definition.get("required_models", ())) | set(definition.get("required_custom_nodes", ()))
        requested = set(payload.get("capability_ids") or payload.get("required_capabilities") or ()) | set(payload.get("required_models") or ()) | set(payload.get("required_custom_nodes") or ())
        if requested and requested != required:
            raise DomainError("render profile capabilities do not match workflow registry")
        if capabilities is not None:
            semantic = WorkflowDefinitionInput.model_validate(definition)
            if _missing_capabilities(semantic, capabilities):
                raise DomainError("render profile capability preflight failed")
        return item


async def _verify_h3_refmod_artifact(
    item: Mapping[str, Any], artifact: Mapping[str, Any], adapter: Any, scope: ScopeContext | None,
    *, runtime_profiles: Any | None = None,
) -> dict[str, Any]:
    """固定Extract graphの成果物だけを、承認済みruntime rootで再検証する。"""
    from .h3_production import ProductionError
    from .h3_production_runtime import RuntimeProfiles

    if (scope is None or set(artifact) != {"kind", "profile_id", "sha256"}
            or artifact.get("kind") != "h3_refmod"
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(artifact.get("profile_id") or ""))
            or not _SHA256.fullmatch(str(artifact.get("sha256") or ""))):
        raise DomainError("RefMod検証のartifact指定が不正です")
    profiles = runtime_profiles if runtime_profiles is not None else RuntimeProfiles()
    try:
        profile = profiles.get(scope, artifact["profile_id"])
        pin = profile.refmod_creation
        version_id = item.get("workflow_version_id") or item.get("version_id")
        if (pin is None or pin.version_id != version_id
                or pin.compiled_graph_hash != item.get("compiled_graph_hash")):
            raise DomainError("RefMod検証Profileと固定workflowが一致しません")
        semantic = item.get("studio_definition") or {}
        graph = semantic.get("graph_template") or {}
        if (len(graph) != 3 or {node.get("class_type") for node in graph.values()} !=
                {"LoadImage", "VAELoader", "MiniMaxH3RefModExtract"}
                or graph.get(pin.output_node, {}).get("class_type") != "MiniMaxH3RefModExtract"
                or hashlib.sha256(canonical_json(graph).encode()).hexdigest() != pin.compiled_graph_hash):
            raise DomainError("RefMod検証には固定の画像/VAE/Extract graphが必要です")
        source_id = next(key for key, node in graph.items() if node["class_type"] == "LoadImage")
        vae_id = next(key for key, node in graph.items() if node["class_type"] == "VAELoader")
        inputs = graph[pin.output_node]["inputs"]
        name = inputs.get("name")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", name)
                or inputs.get("subfolder") != "studio" or inputs.get("save") is not True
                or inputs.get("vae") != [vae_id, 0]
                or inputs.get("refs_image.ref_image_0") != [source_id, 0]
                or len(pin.references) != 1 or pin.references[0].media != "image"
                or pin.references[0].source.node != source_id or pin.references[0].source.input != "image"):
            raise DomainError("RefMod検証の保存先または画像bindingが不正です")
        mode = {"Full Reference": "encode", "Compressed Reference": "training"}.get(inputs.get("mode"))
        if mode is None:
            raise DomainError("RefMod検証の抽出modeが不正です")
        # Registryのverified状態には依存せず、Git・model・schemaのpinを確認する。
        await profiles.verify(profile, adapter)

        def read_artifact() -> dict[str, Any]:
            resolved = profiles.resolve_refmod("studio/" + name, artifact["sha256"])
            with resolved["path"].open("rb") as stream:
                raw = stream.read(8)
                if len(raw) != 8:
                    raise ValueError("header")
                size = struct.unpack("<Q", raw)[0]
                if not 2 <= size <= 1024 * 1024 or 8 + size >= resolved["byte_size"]:
                    raise ValueError("header size")
                header = json.loads(stream.read(size))
            if not isinstance(header, dict) or not isinstance(header.get("__metadata__"), dict):
                raise ValueError("metadata")
            metadata = json.loads(header["__metadata__"].get("refmod_meta", "{}"))
            if (not isinstance(metadata, dict) or metadata.get("name") != name
                    or metadata.get("kind") != "image" or metadata.get("mode") != mode):
                raise ValueError("metadata identity")
            tensors = [row for key, row in header.items() if key != "__metadata__"]
            if not tensors:
                raise ValueError("tensors")
            data_size = resolved["byte_size"] - 8 - size
            for tensor in tensors:
                if not isinstance(tensor, dict):
                    raise ValueError("tensor")
                offsets, shape = tensor.get("data_offsets"), tensor.get("shape")
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or any(type(value) is not int for value in offsets)
                        or not 0 <= offsets[0] <= offsets[1] <= data_size
                        or not isinstance(shape, list) or any(type(value) is not int or value < 0 for value in shape)
                        or not isinstance(tensor.get("dtype"), str)):
                    raise ValueError("tensor bounds")
            safe = {key: metadata[key] for key in
                    ("name", "kind", "mode", "tokens", "latent_t", "latent_h", "latent_w", "concept_type")
                    if key in metadata}
            # header読取り中の差し替えもchecksum再確認で拒否する。
            profiles.resolve_refmod("studio/" + name, artifact["sha256"])
            receipt = {"kind": "h3_refmod", "profile_id": profile.profile_id,
                       "sha256": resolved["sha256"], "byte_size": resolved["byte_size"], "metadata": safe}
            reject_secret_or_path(receipt, "workflow.runtime_artifact")
            return receipt

        return await asyncio.to_thread(read_artifact)
    except ProductionError as exc:
        raise DomainError("RefMod検証のruntime pinまたはartifactを確認できません") from exc
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise DomainError("RefMod検証のsafetensorsまたはmetadataが不正です") from exc


def _initial_proof_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _PROMPT_ID.fullmatch(value):
        raise DomainError(f"initial runtime proof {field} is invalid")
    try:
        reject_secret_or_path(value, f"workflow.initial_proof.{field}")
    except ValueError as exc:
        raise DomainError(f"initial runtime proof {field} is unsafe") from exc
    return value


def _normalize_initial_proof_binding(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping) and value.get("kind") == "ph3_image_technical":
        # This is only a typed receipt shape; insertion must be atomic with
        # the server-authored Run, and the worker must recheck its digest.
        if set(value) != {"kind", "run_key", "request_digest", "manifest_digest"}:
            raise DomainError("P-H3 technical initial proof binding is invalid")
        run_key = _initial_proof_text(value["run_key"], "run_key")
        checksum = value["request_digest"]
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise DomainError("P-H3 technical initial proof checksum is invalid")
        manifest_digest = value["manifest_digest"]
        if not isinstance(manifest_digest, str) or not _SHA256.fullmatch(manifest_digest):
            raise DomainError("P-H3 technical manifest checksum is invalid")
        return {"kind": "ph3_image_technical", "run_key": run_key, "request_digest": checksum, "manifest_digest": manifest_digest}
    if isinstance(value, Mapping) and value.get("kind") == "official_alias_technical":
        keys = {"kind", "run_key", "request_digest", "manifest_digest"}
        if set(value) != keys:
            raise DomainError("official alias proof binding is invalid")
        for key in ("request_digest", "manifest_digest"):
            if not isinstance(value[key], str) or not _SHA256.fullmatch(value[key]):
                raise DomainError("official alias proof digest is invalid")
        return {"kind": value["kind"], "run_key": _initial_proof_text(value["run_key"], "run_key"),
                "request_digest": value["request_digest"], "manifest_digest": value["manifest_digest"]}
    if isinstance(value, Mapping) and value.get("kind") in {"native_h3_technical", "turbo_technical"}:
        keys = {"kind", "mode", "run_key", "render_profile_id", "video_profile_id", "selector_id", "model_id", "request_digest", "assets"}
        if value.get("kind") == "turbo_technical":
            keys.add("manifest_digest")
        roles = {"T2VA": [], "I2VA": ["first_frame"]}
        if set(value) != keys or value.get("mode") not in roles:
            raise DomainError("technical initial proof binding is invalid")
        normalized = {"kind": value["kind"], "mode": value["mode"]}
        for key in keys - {"kind", "mode", "request_digest", "manifest_digest", "assets"}:
            normalized[key] = _initial_proof_text(value[key], key)
        if not isinstance(value["request_digest"], str) or not _SHA256.fullmatch(value["request_digest"]):
            raise DomainError("technical initial proof checksum is invalid")
        normalized["request_digest"] = value["request_digest"]
        if value["kind"] == "turbo_technical":
            if not isinstance(value["manifest_digest"], str) or not _SHA256.fullmatch(value["manifest_digest"]):
                raise DomainError("technical initial proof manifest digest is invalid")
            normalized["manifest_digest"] = value["manifest_digest"]
        assets = value["assets"]
        if not isinstance(assets, list) or [p.get("role") for p in assets if isinstance(p, Mapping)] != roles[value["mode"]] or len(assets) != len(roles[value["mode"]]):
            raise DomainError("technical initial proof roles are invalid")
        normalized["assets"] = []
        for pin in assets:
            if set(pin) != {"role", "asset_id", "checksum"} or not isinstance(pin["checksum"], str) or not _SHA256.fullmatch(pin["checksum"]):
                raise DomainError("technical initial proof asset is invalid")
            normalized["assets"].append({"role": pin["role"], "asset_id": _initial_proof_text(pin["asset_id"], "asset_id"), "checksum": pin["checksum"]})
        return normalized
    if isinstance(value, Mapping) and value.get("kind") == "native_fl2va_technical":
        keys = {"kind", "run_key", "render_profile_id", "video_profile_id", "selector_id", "model_id",
                "request_digest", "first_asset_id", "first_checksum", "last_asset_id", "last_checksum"}
        if set(value) != keys:
            raise DomainError("technical initial proof binding is invalid")
        normalized = {"kind": "native_fl2va_technical"}
        for key in keys - {"kind", "request_digest", "first_checksum", "last_checksum"}:
            normalized[key] = _initial_proof_text(value[key], key)
        for key in ("request_digest", "first_checksum", "last_checksum"):
            if not isinstance(value[key], str) or not _SHA256.fullmatch(value[key]):
                raise DomainError("technical initial proof checksum is invalid")
            normalized[key] = value[key]
        return normalized
    expected = {
        "production_id", "production_revision", "scene_id", "run_key",
        "snapshot_sha256", "reference_pins",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise DomainError("initial runtime proof binding is invalid")
    production_revision = value.get("production_revision")
    if isinstance(production_revision, bool) or not isinstance(production_revision, int) or production_revision < 1:
        raise DomainError("initial runtime proof production_revision is invalid")
    snapshot_sha256 = value.get("snapshot_sha256")
    if not isinstance(snapshot_sha256, str) or not _SHA256.fullmatch(snapshot_sha256):
        raise DomainError("initial runtime proof snapshot hash is invalid")
    pins = value.get("reference_pins")
    if not isinstance(pins, (list, tuple)):
        raise DomainError("initial runtime proof reference pins are invalid")
    normalized_pins: list[dict[str, Any]] = []
    for pin in pins:
        if not isinstance(pin, Mapping) or set(pin) != {"reference_id", "revision", "asset_id", "checksum"}:
            raise DomainError("initial runtime proof reference pin is invalid")
        revision = pin.get("revision")
        checksum = pin.get("checksum")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise DomainError("initial runtime proof reference revision is invalid")
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise DomainError("initial runtime proof reference checksum is invalid")
        normalized_pins.append({
            "reference_id": _initial_proof_text(pin.get("reference_id"), "reference_id"),
            "revision": revision,
            "asset_id": _initial_proof_text(pin.get("asset_id"), "asset_id"),
            "checksum": checksum,
        })
    normalized = {
        "production_id": _initial_proof_text(value.get("production_id"), "production_id"),
        "production_revision": production_revision,
        "scene_id": _initial_proof_text(value.get("scene_id"), "scene_id"),
        "run_key": _initial_proof_text(value.get("run_key"), "run_key"),
        "snapshot_sha256": snapshot_sha256,
        "reference_pins": normalized_pins,
    }
    try:
        reject_secret_or_path(normalized, "workflow.initial_proof.binding")
    except ValueError as exc:
        raise DomainError("initial runtime proof binding is unsafe") from exc
    return normalized


def _initial_proof_payload(capability: Any, version_id: str) -> dict[str, Any]:
    if capability is None or bool(getattr(capability, "available", False)):
        raise DomainError("initial runtime proof receipt is invalid")
    evidence = getattr(capability, "evidence_json", None)
    if not isinstance(evidence, Mapping):
        raise DomainError("initial runtime proof receipt is invalid")
    if set(evidence) - {"proof_id", "state", "binding", "run_id", "graph_hash", "prompt_id"}:
        raise DomainError("initial runtime proof receipt contains unsupported fields")
    proof_id = _initial_proof_text(evidence.get("proof_id"), "proof_id")
    state = evidence.get("state")
    if not isinstance(state, str) or state not in _INITIAL_PROOF_STATES:
        raise DomainError("initial runtime proof state is invalid")
    binding = _normalize_initial_proof_binding(evidence.get("binding"))
    receipt: dict[str, Any] = {
        "workflow_version_id": version_id,
        "proof_id": proof_id,
        "state": state,
        "binding": binding,
    }
    run_id = evidence.get("run_id")
    graph_hash = evidence.get("graph_hash")
    prompt_id = evidence.get("prompt_id")
    if run_id is not None:
        receipt["run_id"] = _initial_proof_text(run_id, "run_id")
    if graph_hash is not None:
        if not isinstance(graph_hash, str) or not _SHA256.fullmatch(graph_hash):
            raise DomainError("initial runtime proof graph hash is invalid")
        receipt["graph_hash"] = graph_hash
    if prompt_id is not None:
        receipt["prompt_id"] = _initial_proof_text(prompt_id, "prompt_id")
    if state == "reserved" and ((run_id is not None and binding.get("kind") != "turbo_technical") or graph_hash is not None or prompt_id is not None):
        raise DomainError("reserved initial runtime proof contains transport fields")
    if state in {"submitting", "uncertain"} and (run_id is None or graph_hash is None or prompt_id is not None):
        raise DomainError("initial runtime proof transport receipt is incomplete")
    if state in {"submitted", "verified"} and (run_id is None or graph_hash is None or prompt_id is None):
        raise DomainError("initial runtime proof transport receipt is incomplete")
    if state == "reserved" and (graph_hash is not None or prompt_id is not None):
        raise DomainError("initial runtime proof has premature provider receipt fields")
    try:
        reject_secret_or_path(receipt, "workflow.initial_proof")
    except ValueError as exc:
        raise DomainError("initial runtime proof receipt is unsafe") from exc
    return receipt


async def _verify_dynamic_graph(item: Mapping[str, Any], history: Mapping[str, Any], adapter: Any) -> None:
    """履歴 graph と immutable graph のプレースホルダー以外を厳密に照合する。"""
    from .comfy import ComfyAdapterError, _history_provider_graph_hash, _safe_upload_basename

    template = item.get("compiled_graph")
    prompt = history.get("prompt")
    bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else prompt
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if (not isinstance(template, Mapping) or not isinstance(bound, Mapping)
            or hashlib.sha256(canonical_json(template).encode()).hexdigest() != item.get("compiled_graph_hash")
            or _history_provider_graph_hash(history) != history.get("provider_graph_hash")):
        raise DomainError("runtime smoke history is not bound to the immutable compiled workflow")
    capabilities = await adapter.capabilities()
    if set(template) != set(bound):
        raise DomainError("runtime smoke graph nodes differ from the immutable workflow")
    for node_id, original in template.items():
        actual = bound[node_id]
        if not isinstance(original, Mapping) or not isinstance(actual, Mapping):
            raise DomainError("runtime smoke graph node is invalid")
        original_inputs, actual_inputs = original.get("inputs"), actual.get("inputs")
        if (not isinstance(original_inputs, Mapping) or not isinstance(actual_inputs, Mapping)
                or set(original_inputs) != set(actual_inputs)
                or canonical_json({k: v for k, v in original.items() if k != "inputs"})
                != canonical_json({k: v for k, v in actual.items() if k != "inputs"})):
            raise DomainError("runtime smoke graph node differs from the immutable workflow")
        class_type = original.get("class_type")
        for name, value in original_inputs.items():
            candidate = actual_inputs[name]
            if not _is_dynamic_model_selector(value):
                if canonical_json(value) != canonical_json(candidate):
                    raise DomainError("runtime smoke graph fixed input differs from the immutable workflow")
                continue
            if not isinstance(candidate, str) or _is_dynamic_model_selector(candidate):
                raise DomainError("runtime smoke graph binding is invalid")
            if class_type == "LoadImage" and name == "image":
                try:
                    if _safe_upload_basename(candidate) != candidate or any(ord(ch) < 32 for ch in candidate):
                        raise ValueError("invalid basename")
                except (ValueError, ComfyAdapterError) as exc:
                    raise DomainError("runtime smoke image binding is invalid") from exc
            else:
                enums = capabilities.node_input_enums.get(class_type, {})
                allowed = enums.get(name) if isinstance(enums, Mapping) else None
                if ((class_type, name) not in _SAFE_MODEL_ENUM_INPUTS or not _is_safe_relative_model_enum(candidate)
                        or not allowed or candidate not in allowed):
                    raise DomainError("runtime smoke model binding is not a live node input candidate")


async def _verify_runtime_evidence(
    item: Mapping[str, Any], evidence: Mapping[str, Any], adapter: Any, *, scope: ScopeContext | None = None,
    runtime_profiles: Any | None = None, initial_proof: Mapping[str, Any] | None = None,
    trusted_native_unet_name: str | None = None, turbo_checked: bool = False,
    alias_recovery_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-read Comfy history and output bytes; persist only a sanitized receipt."""

    prompt_id = evidence.get("prompt_id")
    if not isinstance(prompt_id, str) or not _PROMPT_ID.fullmatch(prompt_id):
        raise DomainError("runtime smoke evidence requires a valid prompt_id")
    # ``source_hash`` is deliberately bound to the immutable compiled graph
    # only.  A definition/semantic hash (or a caller-provided fallback) does
    # not prove which graph was submitted to Comfy and must never satisfy the
    # runtime gate.
    source_hash = str(evidence.get("source_hash") or "")
    binding_hash = str(evidence.get("compiled_graph_hash") or "")
    expected_compiled_hash = str(item.get("compiled_graph_hash") or "")
    if not _SHA256.fullmatch(binding_hash) or binding_hash != expected_compiled_hash:
        raise DomainError("runtime smoke prompt is not bound to the immutable compiled workflow")
    if not _SHA256.fullmatch(source_hash) or source_hash != expected_compiled_hash:
        raise DomainError("runtime smoke source hash does not match the immutable workflow")
    try:
        history = await adapter.history(prompt_id)
    except Exception as exc:
        raise DomainError("runtime smoke history could not be rechecked") from exc
    if not isinstance(history, Mapping):
        raise DomainError("runtime smoke history is invalid")
    status = history.get("status") if isinstance(history.get("status"), Mapping) else {}
    status_name = str(status.get("status_str") or status.get("status") or "").lower()
    provider_graph_hash = str(history.get("provider_graph_hash") or "")
    semantic = item.get("studio_definition") if isinstance(item.get("studio_definition"), Mapping) else {}
    graph_template = semantic.get("graph_template") if isinstance(semantic, Mapping) else {}
    dynamic_binding = any(
        _is_dynamic_model_selector(value)
        for node in graph_template.values()
        if isinstance(node, Mapping) and isinstance(node.get("inputs"), Mapping)
        for value in node["inputs"].values()
    ) if isinstance(graph_template, Mapping) else False
    bindings = semantic.get("runtime_bindings") or {}
    feihou_candidate = isinstance(bindings, Mapping) and "feihou" in bindings
    if feihou_candidate:
        from .h3_feihou_proof import validate_feihou_history
        try:
            if initial_proof is not None:
                raise ValueError("FeiHou requires the fixed graph smoke")
            from .comfy import _decode_comfy_mapping
            from .feihou_video_execution import feihou_schema_hash
            info = _decode_comfy_mapping(await adapter._request("GET", "/object_info"), "/object_info")
            validate_feihou_history(item, history, feihou_schema_hash(info))
        except Exception as exc:
            raise DomainError("FeiHou runtime history differs from the immutable graph") from exc
    relay_recipe = bindings.get("candidate_recipe_id") if isinstance(bindings, Mapping) else None
    from .h3_dasiwa_cmmh333 import I2VA_RECIPE, RECIPE as DASIWA_CMMH333_RECIPE
    author_candidate = isinstance(bindings, Mapping) and bindings.get("dasiwa_cmmh333") in {DASIWA_CMMH333_RECIPE, I2VA_RECIPE}
    relay_primary_node = None
    native_candidate = isinstance(bindings, Mapping) and any(
        key in bindings for key in ("native_h3_mode", "native_h3_official_workflow_version_id",
                                    "native_h3_official_render_profile_id", "native_h3_official_graph_hash"))
    fixed_candidate = native_candidate or author_candidate or relay_recipe is not None or (isinstance(bindings, Mapping) and "pika_h3_mode" in bindings)
    turbo_candidate = isinstance(bindings, Mapping) and any(str(key).startswith("turbo_") for key in bindings)
    if turbo_candidate:
        if (not turbo_checked or not isinstance(initial_proof, Mapping)
                or (initial_proof.get("binding") or {}).get("kind") != "turbo_technical"
                or status.get("completed") is not True or status_name != "success"):
            raise DomainError("Turbo runtime requires its scoped technical proof")
        outputs = [key for key, node in graph_template.items() if isinstance(node, Mapping)
                   and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
        if len(outputs) != 1:
            raise DomainError("Turbo output node is ambiguous")
        relay_primary_node = outputs[0]
    if trusted_native_unet_name is not None and (not native_candidate or not isinstance(initial_proof, Mapping)
            or not isinstance(initial_proof.get("binding"), Mapping)
            or initial_proof["binding"].get("kind") not in {"native_h3_technical", "native_fl2va_technical"}):
        raise DomainError("trusted native model requires a technical proof")
    if initial_proof is not None:
        alias_recovery_matches = False
        if alias_recovery_evidence is not None:
            if (initial_proof.get("binding") or {}).get("kind") != "official_alias_technical":
                raise DomainError("alias recovery evidence is not applicable")
            from .h3_official_alias_recovery_graph import validate_alias_recovery_history
            try:
                _, recovered = validate_alias_recovery_history(
                    history, prompt_id=prompt_id, fenced_graph_hash=initial_proof.get("graph_hash"))
                alias_recovery_matches = all(alias_recovery_evidence.get(k) == v for k, v in recovered.items())
            except (ValueError, TypeError, KeyError) as exc:
                raise DomainError("alias recovery history mismatch") from exc
        if (initial_proof.get("state") != "submitted"
                or initial_proof.get("prompt_id") != prompt_id
                or not _SHA256.fullmatch(str(initial_proof.get("graph_hash") or ""))
                or (provider_graph_hash != initial_proof.get("graph_hash") and not alias_recovery_matches)):
            raise DomainError("runtime smoke history does not match the reserved initial proof")
    elif not _SHA256.fullmatch(provider_graph_hash):
        raise DomainError("runtime smoke history is not bound to the immutable compiled workflow")
    from .ph3_image_verification import is_ph3_image_verification_related, verify_ph3_image_history

    ph3_image_candidate = is_ph3_image_verification_related(item)
    if ph3_image_candidate:
        try:
            verify_ph3_image_history(item, history, await adapter.capabilities())
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise DomainError("runtime smoke history is not bound to the immutable compiled workflow") from exc
        dynamic_binding = True
    from .flux3_klein_verification import verify_flux3_klein_history

    try:
        klein_candidate = verify_flux3_klein_history(item, history, await adapter.capabilities())
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DomainError("runtime smoke Klein graph differs from the immutable binder contract") from exc
    if klein_candidate:
        dynamic_binding = True
    from .qwen_image21_comfy_verification import (
        is_qwen_image21_comfy_verification_related, verify_qwen_image21_comfy_history,
    )

    qwen_candidate = is_qwen_image21_comfy_verification_related(item)
    if qwen_candidate:
        try:
            await verify_qwen_image21_comfy_history(item, history, adapter, await adapter.capabilities())
        except Exception:
            raise DomainError("runtime smoke Qwen verification failed") from None
        dynamic_binding = True
        relay_primary_node = "8"
    if dynamic_binding and not fixed_candidate and not ph3_image_candidate and not klein_candidate and not qwen_candidate:
        if status.get("completed") is not True or status_name != "success":
            raise DomainError("runtime smoke history did not complete successfully")
        await _verify_dynamic_graph(item, history, adapter)
    if fixed_candidate or (initial_proof is None and not dynamic_binding and not feihou_candidate and provider_graph_hash != expected_compiled_hash):
        # Fixed candidate recipes allow only their typed runtime bindings. Keep
        # the generic immutable-hash gate closed for all other workflow graphs.
        from .comfy import _history_provider_graph_hash

        prompt = history.get("prompt")
        bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else prompt
        if not isinstance(bound, Mapping):
            bound = history.get("prompt_graph")
        try:
            if (status.get("completed") is not True or status_name != "success"
                    or _history_provider_graph_hash(history) != provider_graph_hash):
                raise ValueError("candidate runtime history is not successful or hash-bound")
            video_vae_id = bindings.get("video_vae_id", "official") if isinstance(bindings, Mapping) else "official"
            if not isinstance(video_vae_id, str):
                raise ValueError("invalid certified video VAE")
            if author_candidate:
                from .h3_dasiwa_cmmh333 import author_graph_recipe, validate_author_history

                if set(bindings) != {"dasiwa_cmmh333"} or author_graph_recipe(graph_template) != bindings["dasiwa_cmmh333"]:
                    raise ValueError("invalid DaSiWa C-MMH3 metadata")
                validate_author_history(bound, graph_template)
                relay_primary_node = "2568"
            elif native_candidate:
                from .h3_video_vae import native_graph_hash, validate_bound_native_vae_variant

                native_keys = {"video_vae_id", "native_h3_mode", "native_h3_official_workflow_version_id",
                               "native_h3_official_render_profile_id", "native_h3_official_graph_hash"}
                mode = bindings.get("native_h3_mode")
                if (set(bindings) != native_keys or video_vae_id != "seamless_anime"
                        or not isinstance(bindings.get("native_h3_official_graph_hash"), str)
                        or not _SHA256.fullmatch(bindings["native_h3_official_graph_hash"])
                        or any(not isinstance(bindings.get(key), str) or not bindings[key]
                               for key in ("native_h3_official_workflow_version_id", "native_h3_official_render_profile_id"))
                        or native_graph_hash(graph_template) != expected_compiled_hash):
                    raise ValueError("invalid native candidate metadata or source hash")
                role_map = {"T2VA": [], "I2VA": ["first_frame"], "L2VA": ["last_frame"],
                            "FL2VA": ["first_frame", "last_frame"]}
                if mode == "RF2VA":
                    targets = [node for node in bound.values() if isinstance(node, Mapping)
                               and node.get("class_type") == "MiniMaxH3ReferenceToVideo"]
                    if len(targets) != 1 or not isinstance(targets[0].get("inputs"), Mapping):
                        raise ValueError("ambiguous native reference conditioning")
                    keys = targets[0]["inputs"]
                    roles = [role for prefix, role in (("ref_images.ref_image_", "reference_picture"),
                                                       ("ref_videos.ref_video_", "reference_video"),
                                                       ("ref_audios.ref_audio_", "reference_audio"))
                             if any(isinstance(key, str) and key.startswith(prefix) for key in keys)]
                else:
                    roles = role_map.get(mode)
                validate_bound_native_vae_variant(bound, graph_template, mode=mode,
                                                  video_vae_id=video_vae_id, proven_roles=roles,
                                                  expected_unet_name=trusted_native_unet_name)
                outputs = [key for key, node in graph_template.items() if isinstance(node, Mapping)
                           and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
                if len(outputs) != 1:
                    raise ValueError("ambiguous native output")
                relay_primary_node = outputs[0]
            elif relay_recipe == "h3-pika-relay-fl2va-960-v1":
                from .h3_pika_relay import (validate_candidate_metadata as validate_pika_relay_metadata,
                                            validate_pika_relay_candidate, validate_t2va_runtime_graph)

                method = bindings.get("candidate_generation_method")
                validate_pika_relay_metadata(dict(bindings), recipe_id=relay_recipe, method=method)
                validate_pika_relay_candidate(graph_template, recipe_id=relay_recipe, method=method)
                if hashlib.sha256(canonical_json(graph_template).encode("utf-8")).hexdigest() != expected_compiled_hash:
                    raise ValueError("Pika Relay source hash mismatch")
                validate_t2va_runtime_graph(bound, mode="T2VA")
                if not isinstance(evidence.get("output_sha256"), str) or not _SHA256.fullmatch(evidence["output_sha256"]):
                    raise ValueError("Pika Relay output hash is required")
                relay_primary_node = "21"
            elif relay_recipe is not None:
                from .h3_relay import (validate_bound_relay_candidate,
                                       validate_candidate_metadata,
                                       validate_relay_candidate)

                method = bindings.get("candidate_generation_method")
                validate_candidate_metadata(dict(bindings), recipe_id=relay_recipe, method=method, video_vae_id=video_vae_id)
                validate_relay_candidate(graph_template, recipe_id=relay_recipe, method=method, video_vae_id=video_vae_id)
                nodes = set(bindings["candidate_outputs"].values())
                prefixes = {node: bound[node]["inputs"]["filename_prefix"] for node in nodes}
                validate_bound_relay_candidate(bound, recipe_id=relay_recipe, method=method,
                                               output_prefixes=prefixes, video_vae_id=video_vae_id)
                relay_primary_node = bindings["candidate_outputs"]["final"]
            elif not bindings and any(
                isinstance(node, Mapping) and node.get("class_type") == "MiniMaxH3ReferenceToVideo"
                for node in graph_template.values()
            ):
                from .h3_video_vae import validate_native_reference_image_history

                validate_native_reference_image_history(bound, graph_template)
                outputs = [key for key, node in graph_template.items() if isinstance(node, Mapping)
                           and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
                if len(outputs) != 1:
                    raise ValueError("ambiguous native output")
                relay_primary_node = outputs[0]
            else:
                from .pika_h3_flex import validate_pika_bound_mode, validate_pika_candidate

                mode = bindings.get("pika_h3_mode") if isinstance(bindings, Mapping) else None
                family = "RF2VA" if mode == "RF2VA" else "FL2VA"
                validate_pika_candidate(graph_template, family, video_vae_id=video_vae_id)
                validate_pika_bound_mode(bound, mode, video_vae_id=video_vae_id)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise DomainError("runtime smoke history is not bound to the immutable compiled workflow") from exc
        dynamic_binding = True
    if not bool(status.get("completed")) and status_name not in {"success", "succeeded", "completed"}:
        raise DomainError("runtime smoke history did not complete successfully")
    runtime_artifact = evidence.get("runtime_artifact")
    if feihou_candidate and runtime_artifact is not None:
        raise DomainError("FeiHou runtime smoke requires a video output")
    if runtime_artifact is not None:
        if (not isinstance(runtime_artifact, Mapping) or provider_graph_hash != expected_compiled_hash
                or status.get("completed") is not True or status_name != "success"
                or evidence.get("output_reference") is not None or evidence.get("output_sha256") is not None):
            raise DomainError("RefMod検証には固定graphの成功historyとartifactだけが必要です")
        artifact = await _verify_h3_refmod_artifact(item, runtime_artifact, adapter, scope, runtime_profiles=runtime_profiles)
        return {"status": "verified", "prompt_id": prompt_id, "history_status": status_name,
                "source_hash": source_hash, "compiled_graph_hash": binding_hash,
                "provider_graph_hash": provider_graph_hash, "dynamic_binding": False,
                "runtime_artifact": artifact, "checked_at": datetime.now(timezone.utc).isoformat()}
    outputs = history.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise DomainError("runtime smoke history has no outputs")
    raw_ref = evidence.get("output_reference") or evidence.get("output")
    if not isinstance(raw_ref, Mapping):
        # Infer the first image-like output while still requiring the server
        # side /view recheck below.
        raw_ref = None
        for node_id, node in outputs.items():
            if not isinstance(node, Mapping):
                continue
            for key in ("images", "gifs", "videos", "video"):
                values = node.get(key)
                if isinstance(values, Mapping):
                    values = [values]
                if isinstance(values, list) and values and isinstance(values[0], Mapping):
                    raw_ref = {"node_id": str(node_id), **dict(values[0])}
                    break
            if raw_ref:
                break
    if not isinstance(raw_ref, Mapping):
        raise DomainError("runtime smoke evidence requires an output reference")
    node_id = str(raw_ref.get("node_id") or "")
    if alias_recovery_evidence is not None and node_id != alias_recovery_evidence.get("node_id"):
        raise DomainError("alias recovery requires the proven output node")
    if relay_primary_node is not None and node_id != relay_primary_node:
        raise DomainError("candidate runtime smoke requires the final output node")
    filename = str(raw_ref.get("filename") or "")
    if feihou_candidate and (node_id != "output" or not filename.lower().endswith(".mp4")
                             or str(raw_ref.get("type") or raw_ref.get("file_type") or "output") != "output"):
        raise DomainError("FeiHou runtime smoke requires its final MP4 output")
    if qwen_candidate and not filename.lower().endswith(".png"):
        raise DomainError("Qwen runtime smoke requires its PNG image output")
    subfolder = str(raw_ref.get("subfolder") or "")
    file_type = str(raw_ref.get("type") or raw_ref.get("file_type") or "output")
    if qwen_candidate and file_type != "output":
        raise DomainError("Qwen runtime smoke requires a permanent image output")
    if not node_id or not filename or not _GRAPH_NODE_ID.fullmatch(node_id) or not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise DomainError("runtime smoke output reference is unsafe")
    if subfolder and (subfolder.startswith(("/", "\\")) or any(part in {"", ".", ".."} for part in subfolder.replace("\\", "/").split("/"))):
        raise DomainError("runtime smoke output reference is unsafe")
    if file_type not in {"output", "temp"} or not re.fullmatch(r"[A-Za-z0-9._:-]{1,32}", file_type):
        raise DomainError("runtime smoke output reference is unsafe")
    matched = False
    node_payload = outputs.get(node_id) if isinstance(outputs, Mapping) else None
    if isinstance(node_payload, Mapping):
        for key in (("images",) if qwen_candidate else ("images", "gifs", "videos", "video")):
            values = node_payload.get(key)
            if isinstance(values, Mapping):
                values = [values]
            if not isinstance(values, list):
                continue
            for value in values:
                if isinstance(value, Mapping) and str(value.get("filename", "")) == filename and str(value.get("subfolder", "")) == subfolder and str(value.get("type", "output")) == file_type:
                    matched = True
                    break
            if matched:
                break
    if not matched:
        raise DomainError("runtime smoke output reference is not present in Comfy history")
    from .comfy import OutputReference

    reference = OutputReference(prompt_id, node_id, filename, subfolder, file_type)
    try:
        payload = await adapter.fetch_output(reference)
    except Exception as exc:
        raise DomainError("runtime smoke /view could not be rechecked") from exc
    if not isinstance(payload, (bytes, bytearray)) or not payload:
        raise DomainError("runtime smoke /view returned no output")
    if len(payload) > 64 * 1024 * 1024:
        raise DomainError("runtime smoke output exceeds the verification size cap")
    output_hash = hashlib.sha256(bytes(payload)).hexdigest()
    _assert_output_signature(filename, bytes(payload))
    expected_output_hash = evidence.get("output_sha256") or evidence.get("view_sha256")
    if expected_output_hash is not None and str(expected_output_hash) != output_hash:
        raise DomainError("runtime smoke output hash mismatch")
    receipt = {
        "status": "verified",
        "prompt_id": prompt_id,
        "history_status": status_name or "completed",
        "output_reference": {"node_id": node_id, "filename": filename, "subfolder": subfolder, "type": file_type},
        "output_sha256": output_hash,
        "source_hash": source_hash,
        "compiled_graph_hash": binding_hash,
        "provider_graph_hash": provider_graph_hash,
        "dynamic_binding": dynamic_binding,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    reject_secret_or_path(receipt, "workflow.runtime_receipt")
    return receipt


def _assert_output_signature(filename: str, payload: bytes) -> None:
    """Require a bounded, recognized image/video magic signature."""

    lowered = filename.lower()
    signatures: dict[str, tuple[bytes, ...]] = {
        ".png": (b"\x89PNG\r\n\x1a\n",),
        ".jpg": (b"\xff\xd8\xff",),
        ".jpeg": (b"\xff\xd8\xff",),
        ".webp": (b"RIFF",),
        ".gif": (b"GIF87a", b"GIF89a"),
        ".mp4": (b"ftyp",),
        ".m4v": (b"ftyp",),
        ".webm": (b"\x1a\x45\xdf\xa3",),
    }
    extension = next((suffix for suffix in signatures if lowered.endswith(suffix)), None)
    if extension is None:
        raise DomainError("runtime smoke output type is unsupported")
    if extension == ".webp":
        valid = len(payload) >= 12 and payload.startswith(b"RIFF") and payload[8:12] == b"WEBP"
    elif extension in {".mp4", ".m4v"}:
        valid = len(payload) >= 8 and payload[4:8] == b"ftyp"
    else:
        valid = any(payload.startswith(signature) for signature in signatures[extension])
    if not valid:
        raise DomainError("runtime smoke output signature does not match its type")


class PostgresWorkflowRegistry:
    """Durable, scope-bound Workflow Registry used by the API and worker.

    Definitions, immutable versions, capability rows, and the idempotency
    receipt are committed in one PostgreSQL transaction.  The service never
    reads or copies a portable workflow file; only the caller's validated API
    graph is persisted in the dedicated registry row.
    """

    is_fake = False

    def __init__(self, session_factory: Any, *, compiler_version: str = "studio-compiler/1") -> None:
        self.session_factory = session_factory
        self.compiler_version = compiler_version

    @staticmethod
    def _project_scope(scope: ScopeContext) -> tuple[str, str]:
        if scope.project_id is None:
            raise ScopeViolation("workflow registry requires project scope")
        return scope.workspace_id, scope.project_id

    @staticmethod
    def _require_admin(scope: ScopeContext) -> None:
        if not scope.can_admin():
            raise ScopeViolation("workflow registry mutation requires owner or admin")

    @staticmethod
    def _moss_project_lock_query(scope: ScopeContext) -> Any:
        from sqlalchemy import select
        from .models import Project

        return (
            select(Project)
            .where(
                Project.id == scope.project_id,
                Project.workspace_id == scope.workspace_id,
            )
            .with_for_update(key_share=True)
        )

    @staticmethod
    def _definition_row_to_payload(row: Any, versions: Sequence[Any] = (), verified_ids: set[str] | None = None) -> dict[str, Any]:
        active_id = getattr(row, "active_version_id", None)
        return {
            "workflow_definition_id": row.id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "name": row.name,
            "label": row.name,
            "description": row.description,
            "capabilities": dict(getattr(row, "capability_json", {}) or {}),
            "active_version_id": active_id,
            "versions": [{"workflow_version_id": item.id, "version": item.version, "definition_hash": item.definition_hash, "verification": "verified" if item.id in (verified_ids or set()) else "unverified", "active": item.id == active_id, "immutable": bool(item.immutable), "created_at": item.created_at} for item in versions],
            "created_at": row.created_at,
        }

    @staticmethod
    def _version_payload(row: Any, definition: Any, capabilities: Sequence[Any]) -> dict[str, Any]:
        verified = _is_runtime_verified(capabilities)
        active = bool(definition is not None and getattr(definition, "active_version_id", None) == row.id)
        evidence = {}
        for capability in capabilities:
            if str(getattr(capability, "capability", "")) == "runtime_smoke":
                evidence = dict(getattr(capability, "evidence_json", {}) or {})
        return {
            "workflow_definition_id": row.definition_id,
            "workflow_version_id": row.id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "version": row.version,
            "definition_hash": row.definition_hash,
            "compiled_graph_hash": row.compiled_graph_hash,
            "compiler_version": row.compiler_version,
            "studio_definition": dict(row.studio_definition_json or {}),
            "compiled_graph": dict(row.compiled_graph_json or {}),
            "ui_source_ref": row.ui_source_ref,
            "immutable": bool(row.immutable),
            "verification": "verified" if verified else "unverified",
            "active": active,
            "capabilities": [{"capability": item.capability, "available": bool(item.available), "evidence": dict(item.evidence_json or {})} for item in capabilities],
            "evidence": evidence,
            "created_at": row.created_at,
        }

    @staticmethod
    def _idempotency_query(scope: ScopeContext, key: str, purpose: str | None = None) -> Any:
        from sqlalchemy import select
        from .models import IdempotencyKey

        predicates = [
            IdempotencyKey.principal_id == scope.principal_id,
            IdempotencyKey.workspace_id == scope.workspace_id,
            IdempotencyKey.project_id == scope.project_id,
            IdempotencyKey.key == key,
        ]
        if purpose is not None:
            predicates.append(IdempotencyKey.purpose == purpose)
        return select(IdempotencyKey).where(*predicates).with_for_update()

    async def _replay(self, session: Any, scope: ScopeContext, key: str, purpose: str, digest: str) -> dict[str, Any] | None:
        row = await session.scalar(self._idempotency_query(scope, key))
        if row is None:
            return None
        if row.purpose != purpose or row.request_digest != digest:
            raise IdempotencyConflict("workflow idempotency key was reused with a different request")
        response = row.response_json or {}
        if not isinstance(response, Mapping):
            raise DomainError("workflow idempotency receipt is invalid")
        return dict(response)

    @staticmethod
    def _idempotency_row(scope: ScopeContext, key: str, digest: str, purpose: str, response: Mapping[str, Any]) -> Any:
        from .models import IdempotencyKey

        # JSONB cannot encode Python datetime/enum instances returned by the
        # ORM projection; receipts are intentionally wire-JSON snapshots.
        safe_response = json.loads(json.dumps(dict(response), ensure_ascii=False, default=str))
        return IdempotencyKey(id=opaque_id("idem"), principal_id=scope.principal_id, workspace_id=scope.workspace_id, project_id=scope.project_id, key=key, request_digest=digest, purpose=purpose, response_json=safe_response)

    @staticmethod
    def _capability_rows(version_id: str, names: Sequence[str], *, available: Mapping[str, bool] | None = None, evidence: Mapping[str, Any] | None = None) -> list[Any]:
        from .models import WorkflowCapability

        available = available or {}
        evidence = evidence or {}
        return [WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=version_id, capability=name, available=bool(available.get(name, False)), evidence_json=dict(evidence.get(name, {})) if isinstance(evidence.get(name), Mapping) else {}) for name in names]

    async def create_definition(self, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str | None = None, adapter: Any | None = None) -> dict[str, Any]:
        del adapter
        self._require_admin(scope)
        self._project_scope(scope)
        if not idempotency_key:
            raise DomainError("workflow registration requires Idempotency-Key")
        digest = body_digest(dict(payload))
        semantic, _graph, ui_source_ref, compiler = normalize_definition_payload(payload, compiler_version=self.compiler_version)
        compiled = WorkflowRegistry._compile(semantic, server_values={})
        definition_id = str(payload.get("definition_id") or opaque_id("wfd"))
        version_id = opaque_id("wfv")
        definition_hash = hashlib.sha256(canonical_json(definition_semantic_payload(semantic)).encode()).hexdigest()
        graph_hash = hashlib.sha256(canonical_json(compiled).encode()).hexdigest()
        moss_seed = idempotency_key in _MOSS_IMAGE_SEED_IDEMPOTENCY_KEYS
        from sqlalchemy import select
        from .models import WorkflowDefinition, WorkflowVersion

        async with self.session_factory() as session:
            try:
                if moss_seed:
                    # MOSS seed receipts are principal-scoped.  Lock the
                    # project row in this transaction so concurrent owner
                    # switches serialize the exact-row recheck and insert.
                    project_row = await session.scalar(self._moss_project_lock_query(scope))
                    if project_row is None:
                        raise ScopeViolation("workflow project not found")
                replay = await self._replay(session, scope, idempotency_key, "workflow_definition", digest)
                if replay is not None:
                    await session.commit()
                    return replay
                if moss_seed:
                    existing_version = await session.scalar(
                        select(WorkflowVersion)
                        .where(
                            WorkflowVersion.workspace_id == scope.workspace_id,
                            WorkflowVersion.project_id == scope.project_id,
                            WorkflowVersion.definition_hash == definition_hash,
                            WorkflowVersion.compiled_graph_hash == graph_hash,
                            WorkflowVersion.compiler_version == compiler,
                            WorkflowVersion.immutable.is_(True),
                        )
                        .order_by(WorkflowVersion.created_at, WorkflowVersion.version, WorkflowVersion.id)
                    )
                    if existing_version is not None:
                        existing_version, existing_definition, capabilities = await self._load_version(
                            session,
                            scope,
                            existing_version.id,
                            lock=True,
                        )
                        _assert_immutable_hashes(existing_version)
                        if (
                            existing_version.definition_hash != definition_hash
                            or existing_version.compiled_graph_hash != graph_hash
                            or existing_version.compiler_version != compiler
                        ):
                            raise DomainError("MOSS seed existing version hash changed")
                        response = self._version_payload(
                            existing_version,
                            existing_definition,
                            capabilities,
                        )
                        session.add(
                            self._idempotency_row(
                                scope,
                                idempotency_key,
                                digest,
                                "workflow_definition",
                                response,
                            )
                        )
                        await session.commit()
                        return response
                reject_retired_inpaint_graph(compiled)
                definition_row = WorkflowDefinition(id=definition_id, workspace_id=scope.workspace_id, project_id=scope.project_id, name=semantic.name, description=semantic.description, capability_json={"required_capabilities": list(semantic.required_capabilities), "required_models": list(semantic.required_models), "required_custom_nodes": list(semantic.required_custom_nodes)})
                version_row = WorkflowVersion(id=version_id, workspace_id=scope.workspace_id, project_id=scope.project_id, definition_id=definition_id, version=1, definition_hash=definition_hash, studio_definition_json=semantic.model_dump(mode="json"), ui_source_ref=ui_source_ref, compiled_graph_json=compiled, compiled_graph_hash=graph_hash, compiler_version=compiler, immutable=True)
                session.add(definition_row)
                # These tables intentionally have no ORM relationships.  An
                # explicit flush establishes the parent FK rows before the
                # capability/idempotency children, including on PostgreSQL
                # with autoflush disabled.
                await session.flush()
                session.add(version_row)
                await session.flush()
                for row in self._capability_rows(version_id, _capability_names(semantic)):
                    session.add(row)
                await session.flush()
                response = self._version_payload(version_row, definition_row, [])
                response["capabilities"] = [{"capability": name, "available": False, "evidence": {"source": "registration"}} for name in _capability_names(semantic)]
                session.add(self._idempotency_row(scope, idempotency_key, digest, "workflow_definition", response))
                await session.commit()
                return response
            except IntegrityError:
                await session.rollback()
                async with self.session_factory() as retry_session:
                    replay = await self._replay(retry_session, scope, idempotency_key, "workflow_definition", digest)
                    if replay is not None:
                        await retry_session.commit()
                        return replay
                raise DomainError("workflow definition registration conflict")
            except Exception:
                await session.rollback()
                raise

    async def create_version(self, scope: ScopeContext, definition_id: str, payload: Mapping[str, Any], *, idempotency_key: str | None = None, adapter: Any | None = None) -> dict[str, Any]:
        del adapter
        self._require_admin(scope)
        self._project_scope(scope)
        if not idempotency_key:
            raise DomainError("workflow registration requires Idempotency-Key")
        digest = body_digest({"definition_id": definition_id, **dict(payload)})
        semantic, _graph, ui_source_ref, compiler = normalize_definition_payload(payload, compiler_version=self.compiler_version)
        compiled = WorkflowRegistry._compile(semantic, server_values={})
        definition_hash = hashlib.sha256(canonical_json(definition_semantic_payload(semantic)).encode()).hexdigest()
        graph_hash = hashlib.sha256(canonical_json(compiled).encode()).hexdigest()
        from sqlalchemy import select
        from .models import WorkflowDefinition, WorkflowVersion

        async with self.session_factory() as session:
            try:
                replay = await self._replay(session, scope, idempotency_key, "workflow_version", digest)
                if replay is not None:
                    await session.commit()
                    return replay
                reject_retired_inpaint_graph(compiled)
                definition_row = await session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == definition_id, WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id).with_for_update())
                if definition_row is None:
                    raise ScopeViolation("workflow definition not found")
                versions = (await session.scalars(select(WorkflowVersion).where(WorkflowVersion.definition_id == definition_id, WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())).all()
                version_number = max((int(item.version) for item in versions), default=0) + 1
                version_row = WorkflowVersion(id=opaque_id("wfv"), workspace_id=scope.workspace_id, project_id=scope.project_id, definition_id=definition_id, version=version_number, definition_hash=definition_hash, studio_definition_json=semantic.model_dump(mode="json"), ui_source_ref=ui_source_ref, compiled_graph_json=compiled, compiled_graph_hash=graph_hash, compiler_version=compiler, immutable=True)
                session.add(version_row)
                await session.flush()
                for row in self._capability_rows(version_row.id, _capability_names(semantic)):
                    session.add(row)
                await session.flush()
                response = self._version_payload(version_row, definition_row, [])
                response["capabilities"] = [{"capability": name, "available": False, "evidence": {"source": "registration"}} for name in _capability_names(semantic)]
                session.add(self._idempotency_row(scope, idempotency_key, digest, "workflow_version", response))
                await session.commit()
                return response
            except IntegrityError:
                await session.rollback()
                async with self.session_factory() as retry_session:
                    replay = await self._replay(retry_session, scope, idempotency_key, "workflow_version", digest)
                    if replay is not None:
                        await retry_session.commit()
                        return replay
                raise DomainError("workflow version registration conflict")
            except Exception:
                await session.rollback()
                raise

    async def list_definitions(self, scope: ScopeContext) -> list[dict[str, Any]]:
        self._project_scope(scope)
        from sqlalchemy import select
        from .models import WorkflowCapability, WorkflowDefinition, WorkflowVersion

        async with self.session_factory() as session:
            definitions = (await session.scalars(select(WorkflowDefinition).where(WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id).order_by(WorkflowDefinition.created_at, WorkflowDefinition.id))).all()
            result: list[dict[str, Any]] = []
            for definition in definitions:
                versions = (await session.scalars(select(WorkflowVersion).where(WorkflowVersion.definition_id == definition.id, WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).order_by(WorkflowVersion.version))).all()
                version_ids = [item.id for item in versions]
                smoke_rows = (await session.scalars(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id.in_(version_ids), WorkflowCapability.capability == "runtime_smoke", WorkflowCapability.available.is_(True)))).all() if version_ids else []
                result.append(self._definition_row_to_payload(definition, versions, {item.workflow_version_id for item in smoke_rows if (item.evidence_json or {}).get("status") == "verified"}))
            return result

    async def get_definition(self, scope: ScopeContext, definition_id: str) -> dict[str, Any]:
        self._project_scope(scope)
        from sqlalchemy import select
        from .models import WorkflowCapability, WorkflowDefinition, WorkflowVersion

        async with self.session_factory() as session:
            definition = await session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == definition_id, WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id))
            if definition is None:
                raise ScopeViolation("workflow definition not found")
            versions = (await session.scalars(select(WorkflowVersion).where(WorkflowVersion.definition_id == definition.id, WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).order_by(WorkflowVersion.version))).all()
            version_ids = [item.id for item in versions]
            smoke_rows = (await session.scalars(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id.in_(version_ids), WorkflowCapability.capability == "runtime_smoke", WorkflowCapability.available.is_(True)))).all() if version_ids else []
            return self._definition_row_to_payload(definition, versions, {item.workflow_version_id for item in smoke_rows if (item.evidence_json or {}).get("status") == "verified"})

    async def list_versions(self, scope: ScopeContext, definition_id: str) -> list[dict[str, Any]]:
        self._project_scope(scope)
        from sqlalchemy import select
        from .models import WorkflowCapability, WorkflowDefinition, WorkflowVersion

        async with self.session_factory() as session:
            definition = await session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == definition_id, WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id))
            if definition is None:
                raise ScopeViolation("workflow definition not found")
            versions = (await session.scalars(select(WorkflowVersion).where(WorkflowVersion.definition_id == definition_id, WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).order_by(WorkflowVersion.version))).all()
            result = []
            for version in versions:
                caps = (await session.scalars(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == version.id))).all()
                result.append(self._version_payload(version, definition, caps))
            return result

    async def _load_version(self, session: Any, scope: ScopeContext, version_id: str, *, lock: bool = False) -> tuple[Any, Any, list[Any]]:
        from sqlalchemy import select
        from .models import WorkflowCapability, WorkflowDefinition, WorkflowVersion

        version_scope = (
            WorkflowVersion.id == version_id,
            WorkflowVersion.workspace_id == scope.workspace_id,
            WorkflowVersion.project_id == scope.project_id,
        )
        # All mutating registry paths lock the parent definition before its
        # child version.  Probe the version without a lock only to discover
        # the FK parent; then acquire Definition -> Version in that order.
        # This avoids the create_version (Definition -> Version) versus
        # verify/validate (Version -> Definition) deadlock cycle.
        probe = await session.scalar(select(WorkflowVersion).where(*version_scope))
        if probe is None:
            raise ScopeViolation("workflow version not found")
        definition_query = select(WorkflowDefinition).where(
            WorkflowDefinition.id == probe.definition_id,
            WorkflowDefinition.workspace_id == scope.workspace_id,
            WorkflowDefinition.project_id == scope.project_id,
        )
        if lock:
            definition_query = definition_query.with_for_update()
        definition = await session.scalar(definition_query)
        if definition is None:
            raise ScopeViolation("workflow definition not found")
        version_query = select(WorkflowVersion).where(*version_scope)
        if lock:
            version_query = version_query.with_for_update()
        version = await session.scalar(version_query)
        if version is None or version.definition_id != definition.id:
            raise ScopeViolation("workflow version not found")
        _assert_persisted_version_safe(version)
        caps = (await session.scalars(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == version.id))).all()
        return version, definition, caps

    async def get_version(self, scope: ScopeContext, version_id: str) -> dict[str, Any]:
        self._project_scope(scope)
        async with self.session_factory() as session:
            version, definition, caps = await self._load_version(session, scope, version_id)
            return self._version_payload(version, definition, caps)

    @staticmethod
    def _require_initial_proof_worker_or_admin(scope: ScopeContext) -> None:
        if not scope.can_admin() and str(scope.role) != "worker":
            raise ScopeViolation("initial runtime proof access requires a worker or administrator")

    @staticmethod
    def _find_initial_proof(capabilities: Sequence[Any]) -> Any | None:
        return next((item for item in capabilities if str(getattr(item, "capability", "")) == _INITIAL_PROOF_CAPABILITY), None)

    async def reserve_initial_proof(
        self, scope: ScopeContext, version_id: str, expected_compiled_graph_hash: str, *,
        proof_id: str, binding: Mapping[str, Any], idempotency_key: str,
    ) -> dict[str, Any]:
        self._require_admin(scope)
        self._project_scope(scope)
        proof_id = _initial_proof_text(proof_id, "proof_id")
        normalized_binding = _normalize_initial_proof_binding(binding)
        if normalized_binding.get("kind") in {"native_fl2va_technical", "native_h3_technical", "ph3_image_technical", "official_alias_technical", "turbo_technical"}:
            raise DomainError("technical proof must be reserved atomically with its Run")
        if not isinstance(expected_compiled_graph_hash, str) or not _SHA256.fullmatch(expected_compiled_graph_hash):
            raise DomainError("initial runtime proof graph hash is invalid")
        if not isinstance(idempotency_key, str) or not idempotency_key or len(idempotency_key) > 256:
            raise DomainError("initial runtime proof requires Idempotency-Key")
        try:
            reject_secret_or_path(idempotency_key, "workflow.initial_proof.idempotency_key")
        except ValueError as exc:
            raise DomainError("initial runtime proof Idempotency-Key is unsafe") from exc
        digest = body_digest({
            "workflow_version_id": version_id,
            "expected_compiled_graph_hash": expected_compiled_graph_hash,
            "proof_id": proof_id,
            "binding": normalized_binding,
        })
        from .models import WorkflowCapability

        async with self.session_factory() as session:
            try:
                replay = await self._replay(session, scope, idempotency_key, "workflow_initial_proof", digest)
                version, definition, rows = await self._load_version(session, scope, version_id, lock=True)
                existing = self._find_initial_proof(rows)
                if replay is not None:
                    receipt = _initial_proof_payload(existing, version.id)
                    if (replay.get("workflow_version_id") != version.id
                            or replay.get("proof_id") != receipt.get("proof_id")):
                        raise IdempotencyConflict("initial runtime proof idempotency receipt does not match")
                    await session.commit()
                    return receipt
                if not bool(version.immutable):
                    raise DomainError("initial runtime proof requires an immutable workflow version")
                _assert_immutable_hashes(version)
                if expected_compiled_graph_hash != version.compiled_graph_hash:
                    raise DomainError("initial runtime proof graph hash does not match the immutable workflow")
                if _is_runtime_verified(rows) or definition.active_version_id == version.id:
                    raise DomainError("initial runtime proof requires an unverified, inactive workflow version")
                if existing is not None:
                    raise DomainError("initial runtime proof is one-shot for this workflow version")
                receipt = {
                    "workflow_version_id": version.id,
                    "proof_id": proof_id,
                    "state": "reserved",
                    "binding": normalized_binding,
                }
                row = WorkflowCapability(
                    id=opaque_id("wfc"),
                    workflow_version_id=version.id,
                    capability=_INITIAL_PROOF_CAPABILITY,
                    available=False,
                    evidence_json={key: value for key, value in receipt.items() if key != "workflow_version_id"},
                )
                session.add(row)
                session.add(self._idempotency_row(scope, idempotency_key, digest, "workflow_initial_proof", receipt))
                await session.commit()
                return receipt
            except IntegrityError:
                await session.rollback()
                async with self.session_factory() as retry_session:
                    replay = await self._replay(retry_session, scope, idempotency_key, "workflow_initial_proof", digest)
                    if replay is None:
                        raise
                    version, _definition, rows = await self._load_version(retry_session, scope, version_id)
                    receipt = _initial_proof_payload(self._find_initial_proof(rows), version.id)
                    if (replay.get("workflow_version_id") != version.id
                            or replay.get("proof_id") != receipt.get("proof_id")):
                        raise IdempotencyConflict("initial runtime proof idempotency receipt does not match")
                    await retry_session.commit()
                    return receipt
            except Exception:
                await session.rollback()
                raise

    async def get_initial_proof(self, scope: ScopeContext, version_id: str, proof_id: str) -> dict[str, Any]:
        self._require_initial_proof_worker_or_admin(scope)
        self._project_scope(scope)
        proof_id = _initial_proof_text(proof_id, "proof_id")
        async with self.session_factory() as session:
            version, _definition, rows = await self._load_version(session, scope, version_id)
            receipt = _initial_proof_payload(self._find_initial_proof(rows), version.id)
            if receipt["proof_id"] != proof_id:
                raise ScopeViolation("initial runtime proof not found")
            return receipt

    async def record_initial_proof_transport(
        self, scope: ScopeContext, version_id: str, proof_id: str, *, run_key: str, run_id: str,
        graph_hash: str, state: str, prompt_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_initial_proof_worker_or_admin(scope)
        self._project_scope(scope)
        proof_id = _initial_proof_text(proof_id, "proof_id")
        run_key = _initial_proof_text(run_key, "run_key")
        run_id = _initial_proof_text(run_id, "run_id")
        if not isinstance(state, str) or state not in {"submitting", "submitted", "uncertain"}:
            raise DomainError("initial runtime proof transport state is invalid")
        if not isinstance(graph_hash, str) or not _SHA256.fullmatch(graph_hash):
            raise DomainError("initial runtime proof graph hash is invalid")
        if prompt_id is not None:
            prompt_id = _initial_proof_text(prompt_id, "prompt_id")
        if state in {"submitting", "uncertain"} and prompt_id is not None:
            raise DomainError("initial runtime proof prompt_id requires submitted state")
        if state == "submitted" and (graph_hash is None or prompt_id is None):
            raise DomainError("submitted initial runtime proof requires graph hash and prompt_id")

        async with self.session_factory() as session:
            try:
                version, _definition, rows = await self._load_version(session, scope, version_id, lock=True)
                capability = self._find_initial_proof(rows)
                receipt = _initial_proof_payload(capability, version.id)
                if receipt["proof_id"] != proof_id:
                    raise ScopeViolation("initial runtime proof not found")
                if receipt["binding"]["run_key"] != run_key:
                    raise ScopeViolation("initial runtime proof run binding does not match")
                current_state = receipt["state"]
                requested_fields = {"run_id": run_id, "graph_hash": graph_hash}
                if prompt_id is not None:
                    requested_fields["prompt_id"] = prompt_id
                if state == current_state:
                    if any(receipt.get(key) != value for key, value in requested_fields.items()) or any(
                        key in receipt and key not in requested_fields for key in ("graph_hash", "prompt_id")
                    ):
                        raise IdempotencyConflict("initial runtime proof transport replay differs")
                    await session.commit()
                    return receipt
                allowed = {
                    "reserved": {"submitting"},
                    "submitting": {"submitted", "uncertain"},
                    "uncertain": {"submitted"},
                }
                if state not in allowed.get(current_state, set()):
                    raise DomainError("initial runtime proof transport state cannot move backwards")
                if receipt.get("run_id") is not None and receipt["run_id"] != run_id:
                    raise ScopeViolation("initial runtime proof run identity does not match")
                if receipt.get("graph_hash") is not None and receipt["graph_hash"] != graph_hash:
                    raise ScopeViolation("initial runtime proof graph identity does not match")
                updated = {
                    "proof_id": receipt["proof_id"],
                    "state": state,
                    "binding": receipt["binding"],
                    "run_id": run_id,
                }
                updated["graph_hash"] = graph_hash
                if prompt_id is not None:
                    updated["prompt_id"] = prompt_id
                capability.available = False
                capability.evidence_json = updated
                session.add(capability)
                await session.commit()
                return _initial_proof_payload(capability, version.id)
            except Exception:
                await session.rollback()
                raise

    async def validate(self, scope: ScopeContext, version_id: str, *, adapter: Any) -> dict[str, Any]:
        self._require_admin(scope)
        self._project_scope(scope)
        capabilities = await adapter.capabilities()
        async with self.session_factory() as session:
            try:
                version, definition, rows = await self._load_version(session, scope, version_id, lock=True)
                if not bool(version.immutable):
                    raise DomainError("workflow version is mutable")
                _assert_immutable_hashes(version)
                semantic = WorkflowDefinitionInput.model_validate(dict(version.studio_definition_json or {}))
                required = set(_capability_names(semantic))
                missing = _missing_capabilities(semantic, capabilities)
                by_name = {str(item.capability): item for item in rows}
                for name in required:
                    row = by_name.get(name)
                    if row is None:
                        from .models import WorkflowCapability

                        row = WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=version.id, capability=name)
                        session.add(row)
                    row.available = _capability_available(name, semantic, capabilities)
                    row.evidence_json = {"source": "comfy.object_info", "server_version": capabilities.server_version, "object_info_hash": capabilities.object_info_hash}
                await session.commit()
                refreshed = await self._load_version(session, scope, version_id)
                result = self._version_payload(*refreshed)
                result["preflight"] = "ready" if not missing else "blocked"
                result["missing_capabilities"] = missing
                return result
            except Exception:
                await session.rollback()
                raise

    async def verify(
        self, scope: ScopeContext, version_id: str, evidence: Mapping[str, Any], *, adapter: Any,
        idempotency_key: str | None = None, _runtime_profiles: Any | None = None, _storage: Any | None = None,
        _technical_storage: Any | None = None,
    ) -> dict[str, Any]:
        self._require_admin(scope)
        self._project_scope(scope)
        if not idempotency_key:
            raise DomainError("workflow verification requires Idempotency-Key")
        digest = body_digest({"version_id": version_id, **dict(evidence)})
        # Runtime calls are intentionally performed before opening the write
        # transaction.  The final SELECT FOR UPDATE rechecks every immutable
        # hash and binds the receipt atomically with the active pointer.
        async with self.session_factory() as session:
            replay = await self._replay(session, scope, idempotency_key, "workflow_verify", digest)
            if replay is not None:
                replay_version, _, replay_rows = await self._load_version(session, scope, version_id, lock=True)
                replay_cap = self._find_initial_proof(replay_rows)
                replay_proof = _initial_proof_payload(replay_cap, version_id) if replay_cap is not None else None
                if replay_proof is not None and replay_proof["binding"].get("kind") == "official_alias_technical":
                    from .h3_official_alias_proof import verify_official_alias_promotion
                    try:
                        await verify_official_alias_promotion(session, scope, version_id=version_id,
                            receipt=replay_proof, evidence=evidence, adapter=adapter, storage=_storage, allow_verified=True)
                    except (ValueError, TypeError, KeyError) as exc:
                        raise DomainError("official alias verification replay is invalid") from exc
                await session.commit()
                return replay
            version, definition, rows = await self._load_version(session, scope, version_id, lock=True)
            if not bool(version.immutable):
                raise DomainError("workflow version is mutable")
            _assert_immutable_hashes(version)
            semantic = WorkflowDefinitionInput.model_validate(dict(version.studio_definition_json or {}))
            available = set()
            proof_capability = self._find_initial_proof(rows)
            initial_proof = _initial_proof_payload(proof_capability, version.id) if proof_capability is not None else None
            if initial_proof is not None and (
                initial_proof["state"] != "submitted"
                or initial_proof.get("prompt_id") != evidence.get("prompt_id")
            ):
                raise DomainError("runtime smoke evidence does not match the submitted initial proof")
            if initial_proof is not None and (initial_proof.get("binding") or {}).get("kind") == "ph3_image_technical":
                from .ph3_image_bootstrap import require_succeeded_proof
                try:
                    await require_succeeded_proof(session, scope, version.id, initial_proof, output_sha256=evidence.get("output_sha256"), storage=_storage)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    raise DomainError("P-H3 proof Run is not successful") from exc
            alias_recovery_evidence = None
            if initial_proof is not None and (initial_proof.get("binding") or {}).get("kind") == "official_alias_technical":
                from .h3_official_alias_proof import verify_official_alias_promotion
                try:
                    alias_output = await verify_official_alias_promotion(session, scope, version_id=version.id,
                        receipt=initial_proof, evidence=evidence, adapter=adapter, storage=_storage)
                    alias_recovery_evidence = alias_output.get("recovery_evidence")
                except (ValueError, TypeError, KeyError) as exc:
                    raise DomainError("official alias technical proof is invalid") from exc
            live = await adapter.capabilities()
            missing = _missing_capabilities(semantic, live)
            if missing:
                raise DomainError(f"workflow capability preflight failed:{','.join(missing)}")
            trusted_native_unet_name = None
            if initial_proof is not None and (initial_proof.get("binding") or {}).get("kind") in {"native_h3_technical", "native_fl2va_technical"}:
                from .h3_native_fl2va_proof import resolve_trusted_native_model
                try:
                    trusted_native_unet_name = await resolve_trusted_native_model(session, scope,
                        workflow_id=version.id, initial_proof=initial_proof,
                        source_hash=version.compiled_graph_hash,
                        output_sha256=str(evidence.get("output_sha256") or ""), adapter=adapter)
                except (ValueError, TypeError, KeyError) as exc:
                    raise DomainError("trusted native model evidence is invalid") from exc
            turbo_checked = False
            if initial_proof is not None and (initial_proof.get("binding") or {}).get("kind") == "turbo_technical":
                from .h3_turbo_bootstrap import _get_in_session
                from .h3_turbo_proof import verify_turbo_technical_run
                try:
                    record = await _get_in_session(session, scope, version.id,
                        run_id=initial_proof["run_id"], run_key=initial_proof["binding"]["run_key"])
                    if _technical_storage is None:
                        raise ValueError("Turbo proof storage is required")
                    history = await adapter.history(initial_proof["prompt_id"])
                    await verify_turbo_technical_run(session, scope, _technical_storage, workflow_id=version.id,
                        initial=initial_proof, source_graph=record["compiled_graph"],
                        runtime_bindings=record["definition"]["runtime_bindings"], history=history,
                        output_sha256=str(evidence.get("output_sha256") or ""), adapter=adapter)
                    turbo_checked = True
                except (ValueError, TypeError, KeyError) as exc:
                    raise DomainError("Turbo technical proof is invalid") from exc
            checked = await _verify_runtime_evidence(
                {"workflow_version_id": version.id, "compiled_graph_hash": version.compiled_graph_hash,
                 "compiled_graph": dict(version.compiled_graph_json or {}),
                 "definition_hash": version.definition_hash, "studio_definition": dict(version.studio_definition_json or {}),
                 # 上の行ロック後検査で immutable を確認済み。Qwen 検証はこの key を必須とする。
                 "immutable": bool(version.immutable)},
                evidence, adapter, scope=scope, runtime_profiles=_runtime_profiles, initial_proof=initial_proof,
                trusted_native_unet_name=trusted_native_unet_name, turbo_checked=turbo_checked,
                alias_recovery_evidence=alias_recovery_evidence,
            )
            from .models import WorkflowCapability

            if proof_capability is not None:
                proof_evidence = dict(proof_capability.evidence_json or {})
                proof_evidence["state"] = "verified"
                proof_capability.available = False
                proof_capability.evidence_json = proof_evidence
            smoke = next((item for item in rows if str(item.capability) == "runtime_smoke"), None)
            if smoke is None:
                smoke = WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=version.id, capability="runtime_smoke")
                session.add(smoke)
            smoke.available = True
            smoke.evidence_json = checked
            # Capability rows are refreshed from this live /object_info probe
            # in the same transaction as the runtime receipt and active pointer.
            by_name = {str(item.capability): item for item in rows}
            for name in _capability_names(semantic):
                row = by_name.get(name)
                if row is None:
                    row = WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=version.id, capability=name)
                    session.add(row)
                row.available = True
                row.evidence_json = {"source": "comfy.object_info", "server_version": live.server_version, "object_info_hash": live.object_info_hash}
            definition.active_version_id = version.id
            response = self._version_payload(version, definition, [*rows, smoke])
            response["verification"] = "verified"
            response["active"] = True
            response["evidence"] = checked
            session.add(self._idempotency_row(scope, idempotency_key, digest, "workflow_verify", response))
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                async with self.session_factory() as retry_session:
                    replay = await self._replay(retry_session, scope, idempotency_key, "workflow_verify", digest)
                    if replay is not None:
                        await retry_session.commit()
                        return replay
                raise
            except Exception:
                await session.rollback()
                raise
            return response

    async def assert_render_profile_allowed(self, scope: ScopeContext, version_id: str, payload: Mapping[str, Any], capabilities: ComfyCapabilities | None = None) -> dict[str, Any]:
        item = await self.get_version(scope, version_id)
        _assert_immutable_hashes(item)
        if item["verification"] != "verified" or not item["active"]:
            raise DomainError("render profile requires an active, verified workflow version")
        definition = item["studio_definition"]
        required = set(definition.get("required_capabilities", ())) | set(definition.get("required_models", ())) | set(definition.get("required_custom_nodes", ()))
        requested = set(payload.get("capability_ids") or payload.get("required_capabilities") or ()) | set(payload.get("required_models") or ()) | set(payload.get("required_custom_nodes") or ())
        if requested and requested != required:
            raise DomainError("render profile capabilities do not match workflow registry")
        if capabilities is not None:
            semantic = WorkflowDefinitionInput.model_validate(definition)
            if _missing_capabilities(semantic, capabilities):
                raise DomainError("render profile capability preflight failed")
        return item


def build_manifest(
    *,
    scope: ScopeContext,
    run_id: str,
    record: WorkflowVersionRecord,
    prompt: str,
    seed: int | None,
    input_asset_ids: tuple[str, ...] = (),
    prompt_pin: Any | None = None,
) -> "ExecutionManifest":
    from .domain import ExecutionManifest

    return ExecutionManifest(
        run_id=run_id,
        scope=scope,
        workflow_definition_id=record.definition_id,
        workflow_version_id=record.version_id,
        workflow_hash=record.definition_hash,
        compiled_graph_hash=record.compiled_graph_hash,
        compiler_version=record.compiler_version,
        prompt=prompt,
        seed=seed,
        input_asset_ids=input_asset_ids,
        prompt_pin=prompt_pin,
    )


__all__ = [
    "WorkflowDefinitionInput",
    "WorkflowRegistry",
    "InMemoryWorkflowRegistry",
    "PostgresWorkflowRegistry",
    "WorkflowVersionRecord",
    "build_manifest",
    "canonical_json",
    "normalize_definition_payload",
    "validate_api_graph",
]

