"""Native Qwen-Image-2.1 ComfyUI execution helpers.

Worker-side glue for the native Qwen-Image-2.1 (``comfy-local``) path:
strict native determination, the immutable Run/Manifest envelope,
CAS-only staging names, the pure binder connection, and the safe
manifest provenance envelope.

This module only reuses the prior tracks' formal public entry points
(``resolve_qwen_image21_comfy_profile``,
``normalize_qwen_image21_comfy_settings``,
``validate_qwen_image21_comfy_semantics``,
``qwen_image21_comfy_registry_graph``,
``qwen_image21_comfy_runtime_bindings``,
``qwen_image21_comfy_workflow_definition``) and never duplicates their
logic:

* Semantics are judged solely by the formal
  ``validate_qwen_image21_comfy_semantics`` and the typed semantics are
  handed to the binder unchanged; there is no local semantic validator
  and no ``semantics=None`` substitution.
* A Registry workflow record is accepted only when its studio
  definition is canonically equal to the formal workflow definition
  for the profile x operation, its ``definition_hash`` equals the
  formal semantic hash of that definition (not merely a 64-hex shape),
  its compiled graph is exactly the fixed-placeholder Registry
  template, and its runtime bindings canonically equal
  ``qwen_image21_comfy_runtime_bindings(profile, operation)`` (the
  canonical JSON comparison separates bool/int/float).
* Error messages are static strings; raw exception text is never
  reflected into a user-facing message or receipt.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_DEVICE,
    QWEN_IMAGE21_COMFY_CLIP_FILENAME,
    QWEN_IMAGE21_COMFY_CLIP_SHA256,
    QWEN_IMAGE21_COMFY_CLIP_SIZE,
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_EDIT_OPERATION,
    QWEN_IMAGE21_COMFY_MAX_REFERENCES,
    QWEN_IMAGE21_COMFY_OPERATIONS,
    QWEN_IMAGE21_COMFY_T2I_OPERATION,
    QWEN_IMAGE21_COMFY_VAE_FILENAME,
    QWEN_IMAGE21_COMFY_VAE_SHA256,
    QWEN_IMAGE21_COMFY_VAE_SIZE,
    QwenImage21ComfyProfile,
    is_qwen_image21_comfy_selection,
    qwen_image21_comfy_required_nodes,
    qwen_image21_comfy_workflow_key,
    resolve_qwen_image21_comfy_profile,
)
from generation_studio.qwen_image21_comfy_workflows import (
    QwenImage21ComfyWorkflowError,
    normalize_qwen_image21_comfy_settings,
    qwen_image21_comfy_registry_graph,
    qwen_image21_comfy_runtime_bindings,
    qwen_image21_comfy_workflow_definition,
    validate_qwen_image21_comfy_graph,
    validate_qwen_image21_comfy_semantics,
)
from generation_studio.workflow import canonical_json, definition_semantic_payload

__all__ = [
    "QWEN_IMAGE21_COMFY_MANIFEST_SCHEMA",
    "QWEN_IMAGE21_COMFY_REFERENCE_MIME_TYPES",
    "QWEN_IMAGE21_COMFY_STAGED_SUFFIXES",
    "QwenImage21ComfyEnvelope",
    "QwenImage21ComfyExecutionError",
    "is_qwen_image21_comfy_image_request",
    "qwen_image21_comfy_manifest_provenance",
    "qwen_image21_comfy_operation",
    "qwen_image21_comfy_registry_template_matches",
    "qwen_image21_comfy_staged_filename",
    "validate_qwen_image21_comfy_envelope",
    "validate_qwen_image21_comfy_staged_name",
    "validate_qwen_image21_comfy_workflow_record",
]

QWEN_IMAGE21_COMFY_MANIFEST_SCHEMA = "qwen-image21-comfy-manifest/v1"

QWEN_IMAGE21_COMFY_REFERENCE_MIME_TYPES = ("image/png", "image/jpeg", "image/webp")

QWEN_IMAGE21_COMFY_STAGED_SUFFIXES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
_SAFE_WORKFLOW_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,79}$")
_REFERENCE_FACT_FIELDS = ("asset_id", "checksum", "width", "height", "mime_type")


class QwenImage21ComfyExecutionError(ValueError):
    """Typed native Qwen-Image-2.1 execution failure (carries ``.code``)."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _fail(message: str, *, code: str = "workflow_unavailable") -> None:
    raise QwenImage21ComfyExecutionError(message, code=code)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _mapping(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            dumped = dump(mode="json")
        except TypeError:
            dumped = dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return None


def _selection_payload(request_json: Any) -> dict[str, Any] | None:
    request = _mapping(request_json)
    if request is None:
        return None
    for key in ("image_selection", "semantic_image_selection"):
        payload = _mapping(request.get(key))
        if payload is not None:
            return payload
    return None


def _claims_qwen_image21_identity(selection: Mapping[str, Any]) -> bool:
    """Return True when a selection names a Qwen profile's model.

    Only the per-profile ``model_id`` and selection identity are
    discriminating: the engine and family identities are shared by
    every local Comfy family (P-H3, Klein, ...), so they must never
    claim a request on their own.  A selection that names a Qwen model
    but cannot be resolved to the pinned profile (for example an
    executor, transport, or provider family mismatch) is a claimed
    native request: it must be rejected, never treated as another
    model.
    """

    from generation_studio.qwen_image21_comfy_profiles import (
        QWEN_IMAGE21_COMFY_PROFILES,
    )

    model_id = selection.get("model_id")
    selection_id = (
        selection.get("image_model_selection_id")
        or selection.get("selection_id")
        or selection.get("image_selection_id")
    )
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        if model_id is not None and model_id == profile.model_id:
            return True
        if selection_id is not None and selection_id == profile.image_model_selection_id:
            return True
    return False


def qwen_image21_comfy_operation(request_json: Any, input_asset_ids: Sequence[str] | None) -> str:
    """Derive the native operation from the selection, else the reference count.

    An explicit selection operation wins; otherwise 0 inputs is t2i and
    1-10 inputs is image-edit.  An invalid explicit operation fails closed.
    """

    selection = _selection_payload(request_json)
    if selection is not None:
        operation = selection.get("operation")
        if operation is not None:
            if operation not in QWEN_IMAGE21_COMFY_OPERATIONS:
                _fail("Qwen-Image-2.1 Comfy operation is invalid")
            return operation
    count = len(input_asset_ids) if isinstance(input_asset_ids, (list, tuple)) else 0
    if count == 0:
        return QWEN_IMAGE21_COMFY_T2I_OPERATION
    return QWEN_IMAGE21_COMFY_EDIT_OPERATION


def _node_sort_key(key: Any) -> tuple[int, int, str]:
    text = str(key)
    if text.isdigit():
        return (0, int(text), "")
    return (1, 0, text)


def _reference_names_from_graph(graph: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for node_id in sorted(graph, key=_node_sort_key):
        node = graph[node_id]
        if not isinstance(node, Mapping):
            continue
        if node.get("class_type") != "LoadImage":
            continue
        inputs = node.get("inputs")
        image = inputs.get("image") if isinstance(inputs, Mapping) else None
        if isinstance(image, str) and image:
            names.append(image)
    return tuple(names)


def _check_graph_shape(profile: QwenImage21ComfyProfile, operation: str, graph: Any) -> None:
    if not isinstance(graph, Mapping):
        _fail("Qwen-Image-2.1 Comfy graph is invalid")
    names = _reference_names_from_graph(graph)
    try:
        validate_qwen_image21_comfy_graph(
            graph, profile=profile, operation=operation, reference_image_names=names
        )
    except QwenImage21ComfyWorkflowError as exc:
        raise QwenImage21ComfyExecutionError(str(exc), code=exc.code) from exc
    # ``validate_qwen_image21_comfy_graph`` checks structure and links
    # but not scalar values; pin the remaining shape the native path
    # depends on.
    classes = {node.get("class_type") for node in graph.values() if isinstance(node, Mapping)}
    required = set(qwen_image21_comfy_required_nodes(profile, operation=operation))
    if not required <= classes:
        _fail("Qwen-Image-2.1 Comfy graph is missing a required node")
    clip = graph.get("2")
    clip_inputs = clip.get("inputs") if isinstance(clip, Mapping) else None
    clip_type = clip_inputs.get("type") if isinstance(clip_inputs, Mapping) else None
    if clip_type != QWEN_IMAGE21_COMFY_CLIP_TYPE:
        _fail("Qwen-Image-2.1 Comfy graph does not use the qwen_image CLIP")
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION and len(names) < 1:
        _fail("Qwen image-edit requires at least one reference image")
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION and names:
        _fail("Qwen text-to-image must not carry reference images")


def is_qwen_image21_comfy_image_request(
    request_json: Any,
    runtime_bindings: Any = None,
    graph: Any = None,
) -> bool:
    """Return True only for a strictly native Qwen-Image-2.1 request.

    A selection that claims the Qwen identity but cannot resolve to a
    pinned profile (for example a wrong executor kind, transport, or
    provider family), a wrong workflow key, wrong runtime bindings, or
    a graph that does not match the profile x operation template
    raises ``QwenImage21ComfyExecutionError`` instead of returning
    False, so the run can never fall through to another model.
    Non-Qwen selections return False.  Determination never uses a
    model label, provider filename, checkpoint binding, or a generic
    reference.
    """

    request = _mapping(request_json)
    if request is None:
        return False
    selection = _selection_payload(request)
    if selection is None:
        return False
    if not is_qwen_image21_comfy_selection(selection):
        if _claims_qwen_image21_identity(selection):
            _fail("Qwen-Image-2.1 Comfy selection does not resolve to a pinned profile")
        return False
    profile = resolve_qwen_image21_comfy_profile(selection)
    if profile is None:
        _fail("Qwen-Image-2.1 Comfy selection does not resolve to a pinned profile")
    asset_ids = request.get("input_asset_ids") or ()
    operation = qwen_image21_comfy_operation(request, asset_ids)
    expected_workflow = qwen_image21_comfy_workflow_key(profile, operation)
    workflow_key = request.get("workflow_key")
    if workflow_key is not None and workflow_key != expected_workflow:
        _fail("Qwen-Image-2.1 Comfy workflow does not match the native profile and operation")
    if isinstance(runtime_bindings, Mapping):
        expected_bindings = qwen_image21_comfy_runtime_bindings(profile, operation)
        if canonical_json(dict(runtime_bindings)) != canonical_json(expected_bindings):
            _fail("Qwen-Image-2.1 Comfy runtime bindings do not match the server-owned template")
    if graph is not None:
        _check_graph_shape(profile, operation, graph)
    return True


def _validate_formal_semantics(semantics: Any) -> None:
    """Reject semantics the native Qwen graph does not implement.

    The only judge is the formal ``validate_qwen_image21_comfy_semantics``;
    the typed semantics are never replaced or weakened here.  Error text
    from the validator is static and carries no request content.
    """

    try:
        validate_qwen_image21_comfy_semantics(semantics)
    except QwenImage21ComfyWorkflowError as exc:
        raise QwenImage21ComfyExecutionError(str(exc), code=exc.code) from exc


def _raw_qwen_settings(request: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble raw settings with the runner's precedence.

    Mirrors ``runner._image_settings`` / ``_comfy_image_settings``:
    nested ``image_selection.settings`` first, else
    ``generation_settings``, then top-level prompt/seed aliases, with
    worker-owned postprocess switches dropped.  The legacy ``positive``
    / ``negative`` aliases are folded onto the canonical prompt keys so
    the formal settings validator never sees an unknown key.
    """

    settings: Mapping[str, Any] | None = None
    nested_selection = _mapping(request.get("image_selection"))
    if nested_selection is not None:
        nested = nested_selection.get("settings")
        if isinstance(nested, Mapping):
            settings = nested
    if settings is None:
        generation = request.get("generation_settings")
        if isinstance(generation, Mapping):
            settings = generation
    result = dict(settings or {})
    for key, alias in (
        ("prompt", "prompt"),
        ("positive_prompt", "positive"),
        ("negative_prompt", "negative"),
        ("seed", "seed"),
    ):
        if key not in result or result[key] is None:
            for source in (key, alias):
                if request.get(source) is not None:
                    result[key] = request[source]
                    break
    result.pop("positive", None)
    result.pop("negative", None)
    for key in (
        "auto_mosaic_enabled",
        "image_save",
        "face_refine_enabled",
        "hand_refine_enabled",
    ):
        result.pop(key, None)
    if result.get("seed") is None:
        result.pop("seed", None)
    return result


def _check_dimension_sources(request: Mapping[str, Any], width: int, height: int) -> None:
    sources: list[tuple[str, Any, Any]] = []
    if "width" in request or "height" in request:
        if "width" not in request or "height" not in request:
            _fail(
                "Qwen-Image-2.1 Comfy dimensions must be provided together",
                code="invalid_settings",
            )
        sources.append(("top-level", request.get("width"), request.get("height")))
    generation = request.get("generation_settings")
    if isinstance(generation, Mapping) and ("width" in generation or "height" in generation):
        if "width" not in generation or "height" not in generation:
            _fail(
                "Qwen-Image-2.1 Comfy dimensions must be provided together",
                code="invalid_settings",
            )
        sources.append(("generation_settings", generation.get("width"), generation.get("height")))
    nested_selection = _mapping(request.get("image_selection"))
    if nested_selection is not None:
        nested = nested_selection.get("settings")
        if isinstance(nested, Mapping) and ("width" in nested or "height" in nested):
            if "width" not in nested or "height" not in nested:
                _fail(
                    "Qwen-Image-2.1 Comfy dimensions must be provided together",
                    code="invalid_settings",
                )
            sources.append(("nested settings", nested.get("width"), nested.get("height")))
    for _label, source_width, source_height in sources:
        if not _is_int(source_width) or not _is_int(source_height):
            _fail(
                "Qwen-Image-2.1 Comfy dimensions must be integers",
                code="invalid_settings",
            )
        if (source_width, source_height) != (width, height):
            _fail(
                "Qwen-Image-2.1 Comfy dimensions disagree across the request",
                code="invalid_settings",
            )


def _validate_reference_facts(
    request: Mapping[str, Any], asset_ids: tuple[str, ...]
) -> tuple[dict[str, str | int], ...]:
    raw = request.get("qwen_image21_comfy_reference_facts")
    if raw is None:
        raw = ()
    if not isinstance(raw, (list, tuple)):
        _fail(
            "Qwen-Image-2.1 Comfy reference facts are invalid",
            code="invalid_reference_facts",
        )
    facts: list[dict[str, str | int]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            _fail(
                "Qwen-Image-2.1 Comfy reference facts are invalid",
                code="invalid_reference_facts",
            )
        if set(item) != set(_REFERENCE_FACT_FIELDS):
            _fail(
                "Qwen-Image-2.1 Comfy reference facts carry unknown or missing fields",
                code="invalid_reference_facts",
            )
        asset_id = item.get("asset_id")
        checksum = item.get("checksum")
        width = item.get("width")
        height = item.get("height")
        mime_type = item.get("mime_type")
        if not isinstance(asset_id, str) or not _ASSET_ID_RE.fullmatch(asset_id):
            _fail(
                "Qwen-Image-2.1 Comfy reference fact asset ids are invalid",
                code="invalid_reference_facts",
            )
        if not isinstance(checksum, str) or not _SHA256_RE.fullmatch(checksum):
            _fail(
                "Qwen-Image-2.1 Comfy reference fact checksums are invalid",
                code="invalid_reference_facts",
            )
        if (
            not _is_int(width)
            or not _is_int(height)
            or not (16 <= width <= 16384)
            or not (16 <= height <= 16384)
        ):
            _fail(
                "Qwen-Image-2.1 Comfy reference fact dimensions are invalid",
                code="invalid_reference_facts",
            )
        if (
            not isinstance(mime_type, str)
            or mime_type not in QWEN_IMAGE21_COMFY_REFERENCE_MIME_TYPES
        ):
            _fail(
                "Qwen-Image-2.1 Comfy reference fact media types are invalid",
                code="invalid_reference_facts",
            )
        facts.append(
            {
                "asset_id": asset_id,
                "checksum": checksum,
                "width": width,
                "height": height,
                "mime_type": mime_type,
            }
        )
    fact_ids = tuple(fact["asset_id"] for fact in facts)
    if len(set(fact_ids)) != len(fact_ids):
        _fail(
            "Qwen-Image-2.1 Comfy reference facts duplicate an asset",
            code="invalid_reference_facts",
        )
    if fact_ids != asset_ids:
        _fail(
            "Qwen-Image-2.1 Comfy reference facts do not match the ordered input assets",
            code="invalid_reference_facts",
        )
    return tuple(facts)


def _check_checksums_against_pins(
    request: Mapping[str, Any],
    facts: tuple[dict[str, str | int], ...],
    manifest: Mapping[str, Any] | None,
) -> None:
    """Require the checksum pins to match the facts in every column.

    The request pins and, when a manifest is supplied, the manifest
    pins must both be present for an edit run (missing pins are a
    mismatch, not an absence) and must equal the fact-derived pins
    exactly.  A manifest-less pure helper call keeps the request-only
    check; a t2i run with no references accepts absent or empty pins.
    """

    expected = {fact["asset_id"]: fact["checksum"] for fact in facts}
    _check_pin_column("request", request.get("input_asset_checksums"), expected)
    if manifest is not None:
        _check_pin_column(
            "manifest", manifest.get("input_asset_checksums"), expected
        )


def _check_pin_column(
    source: str,
    pins: Any,
    expected: dict[str, str | int],
) -> None:
    if pins is None:
        if expected:
            _fail(
                f"Qwen-Image-2.1 Comfy input checksums in the {source} are missing",
                code="invalid_reference_facts",
            )
        return
    if not isinstance(pins, Mapping):
        _fail(
            f"Qwen-Image-2.1 Comfy input checksums in the {source} are invalid",
            code="invalid_reference_facts",
        )
    if set(pins) != set(expected):
        _fail(
            f"Qwen-Image-2.1 Comfy input checksums in the {source} do not "
            "match the reference facts",
            code="invalid_reference_facts",
        )
    for asset_id, checksum in expected.items():
        if pins.get(asset_id) != checksum:
            _fail(
                f"Qwen-Image-2.1 Comfy input checksums in the {source} do "
                "not match the reference facts",
                code="invalid_reference_facts",
            )


def _check_input_roles(request: Mapping[str, Any], asset_ids: tuple[str, ...]) -> None:
    """Validate the asset role mappings, formal first.

    Both the formal ``attachment_roles`` and the legacy
    ``input_asset_roles`` are validated when present: each must be a
    mapping whose keys name known inputs and whose values normalize to
    ``"reference"`` (the same normalization the API and the Kaloscope
    check use).  The legacy mapping must still cover every input (its
    historical contract); when both are present they must agree on
    their shared keys.  Neither mapping is required: the API may
    produce an empty formal mapping, and a role it never sets cannot
    be demanded.
    """

    def _normalized_roles(source: str, roles: Any) -> dict[str, str]:
        if not isinstance(roles, Mapping):
            _fail(
                f"Qwen-Image-2.1 Comfy input roles in the {source} are invalid",
                code="unsupported_input_role",
            )
        normalized: dict[str, str] = {}
        for asset_id, role in roles.items():
            if asset_id not in asset_ids:
                _fail(
                    "Qwen-Image-2.1 Comfy inputs are reference-only",
                    code="unsupported_input_role",
                )
            normalized[str(asset_id)] = str(role).strip().casefold().replace("-", "_")
        for role in normalized.values():
            if role != "reference":
                _fail(
                    "Qwen-Image-2.1 Comfy inputs are reference-only",
                    code="unsupported_input_role",
                )
        return normalized

    formal = request.get("attachment_roles")
    formal_roles = (
        _normalized_roles("attachment_roles", formal) if formal is not None else None
    )
    legacy = request.get("input_asset_roles")
    legacy_roles = (
        _normalized_roles("input_asset_roles", legacy) if legacy is not None else None
    )
    if legacy_roles is not None and set(legacy_roles) != set(asset_ids):
        _fail(
            "Qwen-Image-2.1 Comfy inputs are reference-only",
            code="unsupported_input_role",
        )
    if formal_roles is not None and legacy_roles is not None:
        for asset_id in set(formal_roles) & set(legacy_roles):
            if formal_roles[asset_id] != legacy_roles[asset_id]:
                _fail(
                    "Qwen-Image-2.1 Comfy inputs are reference-only",
                    code="unsupported_input_role",
                )


@dataclass(frozen=True)
class QwenImage21ComfyEnvelope:
    """Validated immutable native execution envelope."""

    profile: QwenImage21ComfyProfile
    operation: str
    asset_ids: tuple[str, ...]
    facts: tuple[dict[str, str | int], ...]
    reference_dimensions: tuple[tuple[int, int], ...]
    settings: dict[str, Any]
    workflow_key: str


def validate_qwen_image21_comfy_envelope(
    request_json: Any,
    input_asset_ids: Sequence[str] | None,
    manifest: Mapping[str, Any] | None = None,
) -> QwenImage21ComfyEnvelope:
    """Validate the immutable Run/Manifest envelope for a native run.

    Checks the canonical selection/profile/settings/operation, the
    ordered duplicate-free input asset ids, reference-only roles,
    formal semantics acceptance, workflow-key consistency, the
    server-private reference facts, and the checksum pins shared by the
    request and the manifest.  Settings normalization itself is left to
    the prior track's formal ``normalize_qwen_image21_comfy_settings``.
    """

    request = _mapping(request_json)
    if request is None:
        _fail("Qwen-Image-2.1 Comfy request is invalid")
    selection = _selection_payload(request)
    if selection is None or not is_qwen_image21_comfy_selection(selection):
        _fail("Qwen-Image-2.1 Comfy selection is not native")
    profile = resolve_qwen_image21_comfy_profile(selection)
    if profile is None:
        _fail("Qwen-Image-2.1 Comfy selection does not resolve to a pinned profile")
    if selection.get("lora_selections"):
        _fail(
            "Qwen-Image-2.1 Comfy does not accept generic LoRA selections",
            code="unsupported_lora",
        )
    if input_asset_ids is None:
        raw_ids: Any = request.get("input_asset_ids") or ()
    else:
        raw_ids = input_asset_ids
    if isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, (list, tuple)):
        _fail(
            "Qwen-Image-2.1 Comfy input asset ids are invalid",
            code="invalid_input_assets",
        )
    asset_ids = tuple(raw_ids)
    for asset_id in asset_ids:
        if not isinstance(asset_id, str) or not _ASSET_ID_RE.fullmatch(asset_id):
            _fail(
                "Qwen-Image-2.1 Comfy input asset ids are invalid",
                code="invalid_input_assets",
            )
    if len(asset_ids) > QWEN_IMAGE21_COMFY_MAX_REFERENCES:
        _fail(
            "Qwen image-edit accepts at most 10 reference images",
            code="too_many_references",
        )
    if len(set(asset_ids)) != len(asset_ids):
        _fail(
            "Qwen-Image-2.1 Comfy input assets must not repeat",
            code="duplicate_input_assets",
        )
    if input_asset_ids is not None:
        # The request's own input column must name exactly the Run
        # inputs; a request that disagrees with its Run arguments is
        # rejected even when the facts match the Run arguments.  A
        # pure helper call passes no ids and the column itself is the
        # source, so no separate check applies there.
        request_ids = request.get("input_asset_ids")
        if not isinstance(request_ids, (list, tuple)) or tuple(request_ids) != asset_ids:
            _fail(
                "Qwen-Image-2.1 Comfy request inputs do not match the run inputs",
                code="invalid_input_assets",
            )
    operation = qwen_image21_comfy_operation(request, asset_ids)
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION and asset_ids:
        _fail(
            "Qwen text-to-image must not carry reference images",
            code="invalid_input_assets",
        )
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION and not asset_ids:
        _fail(
            "Qwen image-edit requires at least one reference image",
            code="invalid_input_assets",
        )
    _check_input_roles(request, asset_ids)
    semantics_raw = request.get("image_semantics")
    if semantics_raw is not None:
        _validate_formal_semantics(semantics_raw)
    if manifest is not None:
        manifest_semantics = manifest.get("image_semantics")
        if manifest_semantics is not None:
            _validate_formal_semantics(manifest_semantics)
        manifest_ids = manifest.get("input_asset_ids")
        # A supplied manifest must carry the input column as a correctly
        # typed ordered list: missing/null is a mismatch, not an absence.
        # (A manifest-less pure helper call passes no manifest at all.)
        if not isinstance(manifest_ids, (list, tuple)) or tuple(manifest_ids) != asset_ids:
            _fail(
                "Qwen-Image-2.1 Comfy manifest inputs do not match the run",
                code="invalid_input_assets",
            )
    workflow_key = qwen_image21_comfy_workflow_key(profile, operation)
    request_workflow = request.get("workflow_key")
    if request_workflow is not None and (
        not isinstance(request_workflow, str)
        or not _SAFE_WORKFLOW_ID_RE.fullmatch(request_workflow)
        or request_workflow != workflow_key
    ):
        _fail("Qwen-Image-2.1 Comfy workflow key does not match the native profile and operation")
    facts = _validate_reference_facts(request, asset_ids)
    _check_checksums_against_pins(request, facts, manifest)
    reference_dimensions = tuple((int(fact["width"]), int(fact["height"])) for fact in facts)
    raw_settings = _raw_qwen_settings(request)
    try:
        settings = normalize_qwen_image21_comfy_settings(
            raw_settings,
            profile=profile,
            operation=operation,
            reference_count=len(asset_ids),
            reference_dimensions=(
                {
                    "width": reference_dimensions[0][0],
                    "height": reference_dimensions[0][1],
                }
                if reference_dimensions
                else None
            ),
        )
    except QwenImage21ComfyWorkflowError as exc:
        raise QwenImage21ComfyExecutionError(str(exc), code=exc.code) from exc
    _check_dimension_sources(request, int(settings["width"]), int(settings["height"]))
    return QwenImage21ComfyEnvelope(
        profile=profile,
        operation=operation,
        asset_ids=asset_ids,
        facts=facts,
        reference_dimensions=reference_dimensions,
        settings=settings,
        workflow_key=workflow_key,
    )


def qwen_image21_comfy_staged_filename(
    run_id: str, index: int, checksum: str, mime_type: str
) -> str:
    """Deterministic safe staged filename inside the native namespace."""

    suffix = QWEN_IMAGE21_COMFY_STAGED_SUFFIXES.get(mime_type)
    if suffix is None:
        _fail(
            "Qwen-Image-2.1 Comfy reference media type is unsupported",
            code="unsupported_reference_media",
        )
    if not _is_int(index) or not (0 <= index < QWEN_IMAGE21_COMFY_MAX_REFERENCES):
        _fail("Qwen-Image-2.1 Comfy staged index is invalid", code="invalid_stage")
    if not isinstance(checksum, str) or not _SHA256_RE.fullmatch(checksum):
        _fail("Qwen-Image-2.1 Comfy staged checksum is invalid", code="invalid_stage")
    if not isinstance(run_id, str) or not run_id:
        _fail("Qwen-Image-2.1 Comfy staged run id is invalid", code="invalid_stage")
    digest = hashlib.sha256(f"{run_id}:qwen-image21-comfy:{index}:{checksum}".encode()).hexdigest()[
        :24
    ]
    return f"generation_studio_qwen_image21_comfy_ref_{index:02d}_{digest}{suffix}"


_STAGED_NAME_RE = re.compile(
    r"^generation_studio_qwen_image21_comfy_ref_\d{2}_[0-9a-f]{24}\.(png|jpg|webp)$"
)


def validate_qwen_image21_comfy_staged_name(name: Any, *, mime_type: str | None = None) -> str:
    """Validate a staged name returned by the adapter (never trust it)."""

    if not isinstance(name, str) or not name:
        _fail("Qwen-Image-2.1 Comfy staged name is invalid", code="invalid_stage")
    if (
        ":" in name
        or "\\" in name
        or name.startswith(("/", "\\"))
        or any(segment in ("", ".", "..") for segment in name.split("/"))
    ):
        _fail("Qwen-Image-2.1 Comfy staged name is unsafe", code="invalid_stage")
    if not _STAGED_NAME_RE.fullmatch(name):
        _fail("Qwen-Image-2.1 Comfy staged name is unexpected", code="invalid_stage")
    if mime_type is not None:
        suffix = QWEN_IMAGE21_COMFY_STAGED_SUFFIXES.get(mime_type)
        if suffix is None or not name.endswith(suffix):
            _fail(
                "Qwen-Image-2.1 Comfy staged name does not match its media type",
                code="invalid_stage",
            )
    return name


def _template_graph(graph: Any) -> dict[str, Any] | None:
    """Graph copy without top-level ``__studio_*`` annotations."""

    if not isinstance(graph, Mapping):
        return None
    return {
        key: value
        for key, value in graph.items()
        if not (isinstance(key, str) and key.startswith("__studio_"))
    }


def qwen_image21_comfy_registry_template_matches(profile: Any, operation: str, graph: Any) -> bool:
    """True when ``graph`` is exactly the fixed Registry template.

    The expectation is the formal ``qwen_image21_comfy_registry_graph``
    for the profile x operation, placeholder reference name included.
    It is never rebuilt from input-supplied reference filenames, so a
    template authored with an arbitrary reference basename cannot pass.
    """

    canonical = resolve_qwen_image21_comfy_profile(profile)
    if canonical is None:
        return False
    template = _template_graph(graph)
    if template is None:
        return False
    expected = qwen_image21_comfy_registry_graph(canonical, operation)
    return canonical_json(template) == canonical_json(expected)


def _record_value(record: Any, *names: str) -> Any:
    if isinstance(record, Mapping):
        for name in names:
            value = record.get(name)
            if value is not None:
                return value
        return None
    for name in names:
        value = getattr(record, name, None)
        if value is not None:
            return value
    return None


def validate_qwen_image21_comfy_workflow_record(record: Any, profile: Any, operation: str) -> None:
    """Validate a Registry workflow record against the formal contract.

    Accepts only records whose studio definition is canonically equal
    to the profile x operation formal workflow definition, whose
    ``definition_hash`` equals that definition's expected semantic
    hash, whose compiled graph is exactly the fixed Registry template
    and hashes to ``compiled_graph_hash``, and whose runtime bindings
    canonically equal the formal bindings.  Mapping records must also
    prove the prior readiness contract: immutable, active, verified.
    """

    canonical = resolve_qwen_image21_comfy_profile(profile)
    if canonical is None:
        _fail("Qwen-Image-2.1 Comfy selection does not resolve to a pinned profile")
    if isinstance(record, Mapping):
        if record.get("immutable") is not True:
            _fail("Qwen-Image-2.1 Comfy workflow record is not immutable")
        if record.get("active") is not True:
            _fail("Qwen-Image-2.1 Comfy workflow record is not active")
        if record.get("verification") != "verified":
            _fail("Qwen-Image-2.1 Comfy workflow record is not verified")
    studio_definition = _mapping(_record_value(record, "studio_definition"))
    if studio_definition is None:
        studio_definition = _mapping(_record_value(record, "definition"))
    compiled_graph = _record_value(record, "compiled_graph")
    definition_id = _record_value(record, "definition_id", "workflow_definition_id")
    version_id = _record_value(record, "version_id", "workflow_version_id")
    definition_hash = _record_value(record, "definition_hash", "workflow_definition_hash")
    compiled_graph_hash = _record_value(record, "compiled_graph_hash", "workflow_hash")
    compiler_version = _record_value(record, "compiler_version")
    for label, value in (
        ("definition id", definition_id),
        ("version id", version_id),
        ("compiler version", compiler_version),
    ):
        if not isinstance(value, str) or not value:
            _fail(f"Qwen-Image-2.1 Comfy workflow record is missing its {label}")
    if studio_definition is None:
        _fail("Qwen-Image-2.1 Comfy workflow record is missing its definition")
    if not isinstance(compiled_graph, Mapping):
        _fail("Qwen-Image-2.1 Comfy workflow record is missing its compiled graph")
    try:
        definition = qwen_image21_comfy_workflow_definition(canonical, operation)
    except QwenImage21ComfyWorkflowError as exc:
        raise QwenImage21ComfyExecutionError(str(exc), code=exc.code) from exc
    semantic_payload = definition_semantic_payload(definition)
    if canonical_json(studio_definition) != canonical_json(semantic_payload):
        _fail(
            "Qwen-Image-2.1 Comfy workflow definition does not match the "
            "native profile and operation"
        )
    expected_definition_hash = hashlib.sha256(
        canonical_json(semantic_payload).encode("utf-8")
    ).hexdigest()
    if definition_hash != expected_definition_hash:
        _fail(
            "Qwen-Image-2.1 Comfy workflow definition hash does not match the "
            "expected semantic hash"
        )
    bindings = studio_definition.get("runtime_bindings")
    expected_bindings = qwen_image21_comfy_runtime_bindings(canonical, operation)
    if not isinstance(bindings, Mapping) or canonical_json(dict(bindings)) != canonical_json(
        expected_bindings
    ):
        _fail(
            "Qwen-Image-2.1 Comfy workflow runtime bindings do not match the server-owned template"
        )
    if not qwen_image21_comfy_registry_template_matches(canonical, operation, compiled_graph):
        _fail("Qwen-Image-2.1 Comfy workflow template does not match the server-owned template")
    graph_digest = hashlib.sha256(canonical_json(dict(compiled_graph)).encode("utf-8")).hexdigest()
    if compiled_graph_hash != graph_digest:
        _fail("Qwen-Image-2.1 Comfy workflow graph hash does not match its graph")


def qwen_image21_comfy_manifest_provenance(
    request_json: Any,
    *,
    manifest: Mapping[str, Any] | None = None,
    bound_graph: Mapping[str, Any] | None = None,
    status: str = "verified",
) -> dict[str, Any]:
    """Safe provenance for the existing manifest (no prompts, no paths)."""

    envelope = validate_qwen_image21_comfy_envelope(request_json, None, manifest)
    profile = envelope.profile
    components: dict[str, Any] = {
        "unet": {
            "repository": profile.unet_repository,
            "revision": profile.unet_revision,
            "filename": profile.unet_filename,
            "sha256": profile.unet_sha256,
            "size": profile.unet_size,
        },
        "clip": {
            "filename": profile.clip_filename or QWEN_IMAGE21_COMFY_CLIP_FILENAME,
            "sha256": QWEN_IMAGE21_COMFY_CLIP_SHA256,
            "size": QWEN_IMAGE21_COMFY_CLIP_SIZE,
            "type": profile.clip_type or QWEN_IMAGE21_COMFY_CLIP_TYPE,
            "device": profile.clip_device or QWEN_IMAGE21_COMFY_CLIP_DEVICE,
        },
        "vae": {
            "filename": profile.vae_filename or QWEN_IMAGE21_COMFY_VAE_FILENAME,
            "sha256": QWEN_IMAGE21_COMFY_VAE_SHA256,
            "size": QWEN_IMAGE21_COMFY_VAE_SIZE,
        },
    }
    if profile.has_lora:
        components["lora"] = {
            "repository": profile.lora_repository,
            "revision": profile.lora_revision,
            "filename": profile.lora_filename,
            "sha256": profile.lora_sha256,
            "size": profile.lora_size,
        }
    settings = envelope.settings
    graph_hash = None
    if bound_graph is not None:
        graph_for_hash = _template_graph(bound_graph) or dict(bound_graph)
        graph_hash = hashlib.sha256(canonical_json(graph_for_hash).encode("utf-8")).hexdigest()
    return {
        "schema": QWEN_IMAGE21_COMFY_MANIFEST_SCHEMA,
        "status": status,
        "profile_key": profile.key,
        "workflow_key": envelope.workflow_key,
        "operation": envelope.operation,
        "components": components,
        "reference_facts": [dict(fact) for fact in envelope.facts],
        "final_dimensions": {
            "width": int(settings["width"]),
            "height": int(settings["height"]),
        },
        "steps": int(settings["steps"]),
        "cfg": float(settings["cfg"]),
        "seed": int(settings["seed"]),
        "lora_strength": (
            float(settings["lora_strength"]) if settings.get("lora_strength") is not None else None
        ),
        "bound_graph_sha256": graph_hash,
    }
