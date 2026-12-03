"""Execution-time provenance helpers for the FLUX.3 Image Klein lane.

The native Klein graph owns prompt expansion.  The API therefore persists the
user prompt and the immutable switch/model/settings envelope before submit,
while the worker records the expanded string only after Comfy history proves
that ``TextGenerate`` (or an explicit text-output node) returned it.

This module is intentionally independent from the Comfy adapter so CPU tests
can exercise the capture and fail-closed rules without loading a model.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .flux3_klein_profiles import FLUX3_KLEIN_UPSAMPLER_FILENAME
from .security import reject_secret_or_path

FLUX3_KLEIN_PROMPT_CAPTURE_SCHEMA = "flux3-klein-prompt-capture/v1"
FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL = FLUX3_KLEIN_UPSAMPLER_FILENAME
FLUX3_KLEIN_PROMPT_MAX_LENGTH = 100_000
FLUX3_KLEIN_PROMPT_STATUS = Literal["pending", "captured", "disabled", "missing"]

_TEXT_NODE_CLASSES = frozenset(
    {
        "ComfyTextGenerate",
        "TextGenerate",
        "SaveText",
        "PreviewAny",
        "StringConcatenate",
    }
)
_TEXT_OUTPUT_KEYS = frozenset(
    {
        "generated_text",
        "text",
        "texts",
        "string",
        "strings",
        "output",
        "value",
        "values",
    }
)
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_SAFE_WORKFLOW_ID = re.compile(r"^(?:wfd|wfv)_[A-Za-z0-9_-]{8,160}$")
_SAFE_HASH = re.compile(r"^[0-9a-f]{64}$")


class Flux3KleinPromptCaptureError(ValueError):
    """A bounded, secret-free prompt capture failure."""

    def __init__(self, message: str, *, code: str = "flux3_prompt_expansion_missing") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Flux3KleinPromptCapture:
    """The only worker-authoritative expanded prompt receipt."""

    original_prompt: str
    expanded_prompt: str | None
    enabled: bool
    status: FLUX3_KLEIN_PROMPT_STATUS
    model: str = FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL
    source_node_id: str | None = None
    source_node_class: str | None = None

    @property
    def captured(self) -> bool:
        return self.status == "captured" and isinstance(self.expanded_prompt, str)

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema": FLUX3_KLEIN_PROMPT_CAPTURE_SCHEMA,
            "original_prompt": self.original_prompt,
            "prompt_upsampling_enabled": self.enabled,
            "prompt_upsampler_model": self.model,
            "status": self.status,
        }
        # Never fill this from original_prompt.  Absence means the provider
        # did not return a separately captured expansion.
        if self.expanded_prompt is not None:
            result["expanded_prompt"] = self.expanded_prompt
        if self.source_node_id is not None:
            result["source_node_id"] = self.source_node_id
        if self.source_node_class is not None:
            result["source_node_class"] = self.source_node_class
        return result


def _safe_prompt(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value or len(value) > FLUX3_KLEIN_PROMPT_MAX_LENGTH:
        raise Flux3KleinPromptCaptureError(f"{field} is invalid", code="flux3_prompt_capture_invalid")
    if any(ord(char) < 0x20 and char not in "\t\n\r" for char in value):
        raise Flux3KleinPromptCaptureError(f"{field} contains a control character", code="flux3_prompt_capture_invalid")
    try:
        reject_secret_or_path({field: value}, "flux3_klein_prompt")
    except ValueError as exc:
        raise Flux3KleinPromptCaptureError(f"{field} is unsafe", code="flux3_prompt_capture_invalid") from exc
    if not value.strip():
        raise Flux3KleinPromptCaptureError(f"{field} is empty", code="flux3_prompt_capture_invalid")
    return value


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _history_row(history: Mapping[str, Any], prompt_id: str | None) -> Mapping[str, Any]:
    if prompt_id and isinstance(history.get(prompt_id), Mapping):
        return _mapping(history[prompt_id])
    return history


def _history_graph(history: Mapping[str, Any], fallback: Mapping[str, Any] | None) -> Mapping[str, Any]:
    prompt = history.get("prompt")
    if isinstance(prompt, Mapping):
        return prompt
    if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 and isinstance(prompt[2], Mapping):
        return prompt[2]
    for key in ("prompt_graph", "graph"):
        value = history.get(key)
        if isinstance(value, Mapping):
            return value
    return fallback if isinstance(fallback, Mapping) else {}


def _node_class(graph: Mapping[str, Any], node_id: str) -> str | None:
    node = graph.get(node_id)
    if not isinstance(node, Mapping):
        return None
    value = node.get("class_type", node.get("type"))
    return value if isinstance(value, str) else None


def _candidate_texts(value: Any, *, key: str | None = None, depth: int = 0) -> list[str]:
    """Extract text values from a typed output without reading graph inputs."""

    if depth > 8:
        return []
    if isinstance(value, str):
        if key is None or key in _TEXT_OUTPUT_KEYS:
            return [value]
        return []
    if isinstance(value, Mapping):
        result: list[str] = []
        for raw_key, child in value.items():
            child_key = str(raw_key).casefold()
            if child_key in {item.casefold() for item in _TEXT_OUTPUT_KEYS}:
                result.extend(_candidate_texts(child, key=child_key, depth=depth + 1))
            elif child_key in {"ui", "result", "data", "outputs", "output"}:
                result.extend(_candidate_texts(child, key=None, depth=depth + 1))
        return result
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for child in value:
            result.extend(_candidate_texts(child, key=key, depth=depth + 1))
        return result
    return []


def _node_order(graph: Mapping[str, Any], outputs: Mapping[str, Any]) -> list[tuple[str, str]]:
    preferred: list[tuple[str, str]] = []

    def reaches_text_generate(node_id: str, visiting: set[str] | None = None) -> bool:
        visiting = set() if visiting is None else visiting
        if node_id in visiting:
            return False
        visiting.add(node_id)
        node = graph.get(node_id)
        if not isinstance(node, Mapping):
            return False
        class_name = node.get("class_type", node.get("type"))
        if class_name in {"TextGenerate", "ComfyTextGenerate"}:
            return True
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            return False
        values = inputs.values()
        if class_name == "ComfySwitchNode":
            switch_value = inputs.get("switch")
            if not isinstance(switch_value, bool):
                return False
            selected_name = "on_true" if switch_value else "on_false"
            values = (inputs.get(selected_name),)
        for value in values:
            if (
                isinstance(value, (list, tuple))
                and len(value) == 2
                and isinstance(value[0], str)
                and reaches_text_generate(value[0], visiting)
            ):
                return True
        return False

    def reaches_class(
        node_id: str,
        targets: set[str],
        visiting: set[str] | None = None,
    ) -> bool:
        visiting = set() if visiting is None else visiting
        if node_id in visiting:
            return False
        visiting.add(node_id)
        node = graph.get(node_id)
        if not isinstance(node, Mapping):
            return False
        class_name = node.get("class_type", node.get("type"))
        if class_name in targets:
            return True
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            return False
        for value in inputs.values():
            if (
                isinstance(value, (list, tuple))
                and len(value) == 2
                and isinstance(value[0], str)
                and reaches_class(value[0], targets, visiting)
            ):
                return True
        return False

    for raw_id, node in graph.items():
        node_id = str(raw_id)
        class_name = node.get("class_type", node.get("type")) if isinstance(node, Mapping) else None
        effective_concat_exists = any(
            isinstance(candidate, Mapping)
            and candidate.get("class_type", candidate.get("type")) == "StringConcatenate"
            for candidate in graph.values()
        )
        authorized = (
            (class_name in {"TextGenerate", "ComfyTextGenerate"} and not effective_concat_exists)
            or (class_name == "StringConcatenate" and reaches_text_generate(node_id))
            or (
            class_name in {"SaveText", "PreviewAny"}
            and reaches_text_generate(node_id)
            and (
                not effective_concat_exists
                or reaches_class(node_id, {"StringConcatenate"})
            )
            )
        )
        if isinstance(class_name, str) and authorized and node_id in outputs:
            preferred.append((node_id, class_name))
    priority = {
        "StringConcatenate": 0,
        "SaveText": 1,
        "PreviewAny": 2,
        "TextGenerate": 3,
        "ComfyTextGenerate": 3,
    }
    return sorted(preferred, key=lambda item: (priority.get(item[1], 9), item[0]))


def capture_flux3_klein_prompt(
    history: Mapping[str, Any],
    *,
    original_prompt: str,
    enabled: bool,
    prompt_id: str | None = None,
    graph: Mapping[str, Any] | None = None,
    model: str = FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL,
    require_capture: bool = True,
) -> Flux3KleinPromptCapture:
    """Capture a TextGenerate result from one Comfy history response.

    ``PreviewAny`` is accepted as a compatibility pass-through only when its
    output contains a typed string.  The worker never treats the request
    prompt, graph input, or a missing output as an expanded prompt.
    """

    original = _safe_prompt(original_prompt, field="original_prompt")
    if not isinstance(model, str) or model != FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL:
        raise Flux3KleinPromptCaptureError("prompt upsampler model is not the server-owned W4A8 model", code="model_missing")
    if not isinstance(enabled, bool):
        raise Flux3KleinPromptCaptureError("prompt upsampling switch is invalid", code="flux3_prompt_capture_invalid")
    if not enabled:
        return Flux3KleinPromptCapture(original, None, False, "disabled", model)

    row = _history_row(_mapping(history), prompt_id)
    outputs = row.get("outputs")
    if not isinstance(outputs, Mapping):
        outputs = {}
    resolved_graph = _history_graph(row, graph)
    for node_id, class_name in _node_order(resolved_graph, outputs):
        values = _candidate_texts(outputs.get(node_id))
        for value in values:
            try:
                expanded = _safe_prompt(value, field="expanded_prompt")
            except Flux3KleinPromptCaptureError:
                continue
            return Flux3KleinPromptCapture(
                original,
                expanded,
                True,
                "captured",
                model,
                node_id,
                class_name or _node_class(resolved_graph, node_id),
            )

    if require_capture:
        raise Flux3KleinPromptCaptureError(
            "Comfy history did not contain the FLUX3 Klein TextGenerate output",
            code="flux3_prompt_expansion_missing",
        )
    return Flux3KleinPromptCapture(original, None, True, "missing", model)


def _settings_from_request(request: Mapping[str, Any] | None) -> dict[str, Any]:
    source = _mapping(request)
    result: dict[str, Any] = {}
    selection = _mapping(source.get("image_selection"))
    for candidate in (selection.get("settings"), source.get("generation_settings")):
        if isinstance(candidate, Mapping):
            result.update(candidate)
    for key in (
        "seed", "steps", "cfg", "width", "height", "prompt_upsampling_enabled",
        "face_refine_enabled", "hand_refine_enabled", "prompt_upsampler_model",
    ):
        if key in source:
            result[key] = source[key]
    return result


def prompt_upsampling_enabled(request: Mapping[str, Any] | None, *, graph: Mapping[str, Any] | None = None) -> bool:
    settings = _settings_from_request(request)
    value = settings.get("prompt_upsampling_enabled")
    if value is not None:
        if not isinstance(value, bool):
            raise Flux3KleinPromptCaptureError("prompt upsampling switch is invalid", code="flux3_prompt_capture_invalid")
        return value
    # The API pins the new default explicitly.  An absent switch belongs to a
    # legacy/direct snapshot and must stay unknown rather than being inferred
    # from a graph that may have been reconstructed after a restart.
    return False


def prompt_upsampler_model(request: Mapping[str, Any] | None) -> str:
    value = _settings_from_request(request).get("prompt_upsampler_model")
    if value is None:
        return FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL
    if value != FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL:
        raise Flux3KleinPromptCaptureError("prompt upsampler model is not the server-owned W4A8 model", code="model_missing")
    return value


def flux3_klein_manifest_provenance(
    request: Mapping[str, Any] | None,
    *,
    manifest: Mapping[str, Any] | None = None,
    capture: Flux3KleinPromptCapture | None = None,
    status: FLUX3_KLEIN_PROMPT_STATUS | None = None,
) -> dict[str, Any]:
    """Build a bounded provenance envelope for Run/manifest/output reuse."""

    request_mapping = _mapping(request)
    manifest_mapping = _mapping(manifest)
    settings = _settings_from_request(request_mapping)
    original = manifest_mapping.get("prompt") if isinstance(manifest_mapping.get("prompt"), str) else request_mapping.get("prompt", "")
    original = _safe_prompt(original, field="original_prompt") if original else ""
    enabled = prompt_upsampling_enabled(request_mapping)
    model = prompt_upsampler_model(request_mapping)
    if capture is not None:
        enabled = capture.enabled
        model = capture.model
        expanded = capture.expanded_prompt
        capture_status = capture.status
    else:
        expanded = None
        capture_status = (status if enabled else "disabled") or "pending"

    def scalar(name: str, *, integer: bool = False) -> int | float | bool | None:
        value = settings.get(name)
        if isinstance(value, bool):
            return value if not integer else None
        if integer and isinstance(value, int) and 0 <= value <= 2**63 - 1:
            return value
        if not integer and isinstance(value, (int, float)) and math.isfinite(float(value)):
            return value
        return None

    envelope: dict[str, Any] = {
        "schema": FLUX3_KLEIN_PROMPT_CAPTURE_SCHEMA,
        "original_prompt": original,
        "prompt_upsampling_enabled": enabled,
        "prompt_upsampler_model": model,
        "status": capture_status,
    }
    if expanded is not None:
        envelope["expanded_prompt"] = _safe_prompt(expanded, field="expanded_prompt")
    for key in ("seed", "steps", "width", "height"):
        value = scalar(key, integer=True)
        if value is not None:
            envelope[key] = value
    cfg = scalar("cfg")
    if cfg is not None:
        envelope["cfg"] = cfg
    if isinstance(manifest_mapping.get("image_selection"), Mapping):
        selection = _mapping(manifest_mapping["image_selection"])
        model_id = selection.get("model_id")
        if isinstance(model_id, str) and _SAFE_ID.fullmatch(model_id):
            envelope["model_id"] = model_id
    for key in ("workflow_definition_id", "workflow_version_id"):
        value = manifest_mapping.get(key) or request_mapping.get(key)
        if isinstance(value, str) and _SAFE_WORKFLOW_ID.fullmatch(value):
            envelope[key] = value
    for key in ("workflow_hash", "compiled_graph_hash"):
        value = manifest_mapping.get(key) or request_mapping.get(key)
        if isinstance(value, str) and _SAFE_HASH.fullmatch(value):
            envelope[key] = value
    for key in ("face_refine_enabled", "hand_refine_enabled"):
        value = settings.get(key)
        if isinstance(value, bool):
            envelope[key] = value
    return envelope


__all__ = [
    "FLUX3_KLEIN_PROMPT_CAPTURE_SCHEMA",
    "FLUX3_KLEIN_PROMPT_UPSAMPLER_MODEL",
    "Flux3KleinPromptCapture",
    "Flux3KleinPromptCaptureError",
    "capture_flux3_klein_prompt",
    "flux3_klein_manifest_provenance",
    "prompt_upsampler_model",
    "prompt_upsampling_enabled",
]
