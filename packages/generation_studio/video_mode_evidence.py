"""Pure validation helpers for server-owned native Video mode evidence.

The regular Video request is allowed to mention a mode, but a request-side
boolean is never evidence that a mode was exercised successfully.  This
module keeps the FL2VA promotion decision independent from HTTP, database,
ComfyUI, and GPU clients.  Callers provide the immutable selector and
WorkflowVersion projections that the registry already resolved; the pure
verifier compares their exact pins with a sanitized runtime receipt.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .security import reject_secret_or_path

FL2VA_MODE: Literal["FL2VA"] = "FL2VA"
FL2VA_EVIDENCE_SCHEMA: Literal["fl2va-runtime-evidence.v1"] = "fl2va-runtime-evidence.v1"
FL2VA_REQUIRED_INPUT_ROLES = ("first_frame", "last_frame")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_SUCCESS_STATUSES = frozenset({"success", "succeeded", "completed", "verified"})


class VideoModeEvidenceError(ValueError):
    """Raised when a native Video mode receipt cannot be promoted."""


class FL2VAOutputMetadata(BaseModel):
    """Bounded Comfy output probe metadata for the certified temporal shape."""

    model_config = ConfigDict(extra="allow", frozen=True)

    mime_type: Literal["video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "video/other"]
    codec: Literal["h264", "h265", "vp9", "av1", "prores", "webm", "other"]
    width: int = Field(gt=0, le=16384)
    height: int = Field(gt=0, le=16384)
    frame_count: int = Field(gt=0, le=1_000_000)
    fps: float = Field(gt=0, le=240)
    duration_ms: int = Field(gt=0, le=86_400_000)

    @model_validator(mode="after")
    def validate_h3_temporal_shape(self) -> FL2VAOutputMetadata:
        if self.fps != 24:
            raise ValueError("FL2VA output fps must be 24")
        if self.frame_count % 17 != 5:
            raise ValueError("FL2VA output frame_count must be 17k+5")
        expected_ms = round(self.frame_count * 1000 / 24)
        if abs(self.duration_ms - expected_ms) > 1:
            raise ValueError("FL2VA output duration_ms does not match frame_count at 24 fps")
        return self


class FL2VAValidationDTO(BaseModel):
    """Sanitized, immutable evidence required to expose standalone FL2VA.

    The two frame checksums and the output checksum are deliberately separate
    fields so a caller cannot satisfy the gate with one generic ``verified``
    flag.  ``output_metadata`` is the server-side probe result; it is not a
    client supplied media hint.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["fl2va-runtime-evidence.v1"] = FL2VA_EVIDENCE_SCHEMA
    status: Literal["verified"] = "verified"
    receipt_status: Literal["succeeded"] = "succeeded"
    receipt_id: str = Field(min_length=1, max_length=256)
    selector_id: str = Field(min_length=1, max_length=256)
    workflow_version_id: str = Field(min_length=1, max_length=256)
    compiled_graph_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_id: str = Field(min_length=1, max_length=256)
    model_filename: str = Field(min_length=1, max_length=256)
    model_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    node_pins: tuple[str, ...] = Field(min_length=1, max_length=256)
    first_frame_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    last_frame_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    output_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    output_metadata: FL2VAOutputMetadata
    gpu_device: str = Field(min_length=1, max_length=160)
    gpu_profile: str = Field(min_length=1, max_length=160)
    mode: Literal["FL2VA"] = FL2VA_MODE

    @model_validator(mode="after")
    def validate_pins(self) -> FL2VAValidationDTO:
        if len(set(self.node_pins)) != len(self.node_pins):
            raise ValueError("FL2VA node pins must be unique")
        if any(not item.strip() for item in self.node_pins):
            raise ValueError("FL2VA node pins must be non-empty")
        reject_secret_or_path(self.output_metadata.model_dump(mode="json"), "fl2va.output_metadata")
        return self

    @property
    def input_sha256(self) -> Mapping[str, str]:
        """Return the canonical two-input checksum map."""

        return {
            "first_frame": self.first_frame_sha256,
            "last_frame": self.last_frame_sha256,
        }

    @property
    def result_output_sha256(self) -> str:
        """Compatibility name used by receipt writers."""

        return self.output_sha256

    @property
    def verified_video_modes(self) -> tuple[str, ...]:
        """The only mode this DTO can authorize."""

        return (FL2VA_MODE,)


# Names used by callers and receipts in earlier slices.  Keep one DTO so a
# successful proof cannot diverge depending on the import spelling.
Fl2VAVerificationEvidence = FL2VAValidationDTO
Fl2VAVerificationDTO = FL2VAValidationDTO
VideoModeEvidence = FL2VAValidationDTO


def _plain(value: Any) -> Any:
    """Copy model-like values into a mapping without performing I/O."""

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except TypeError:
            return model_dump()
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return value


def _mapping(value: Any) -> dict[str, Any]:
    plain = _plain(value)
    if not isinstance(plain, Mapping):
        raise VideoModeEvidenceError("FL2VA evidence must be an object")
    return {str(key): child for key, child in plain.items()}


def _first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _nested_evidence(raw: Any) -> dict[str, Any]:
    """Unwrap known server receipt envelopes without accepting a boolean."""

    data = _mapping(raw)
    for key in (
        "fl2va_verification",
        "fl2va_evidence",
        "video_mode_evidence",
        "runtime_receipt",
        "receipt",
        "runtime_bindings",
    ):
        nested = data.get(key)
        if isinstance(_plain(nested), Mapping):
            data = {**data, **dict(_plain(nested))}
    return data


def _text(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str) or not value.strip():
        raise VideoModeEvidenceError(f"FL2VA evidence requires {field}")
    return value.strip()


def _sha(value: Any, field: str) -> str:
    text = _text(value, field)
    if not _SHA256.fullmatch(text):
        raise VideoModeEvidenceError(f"FL2VA evidence {field} must be a lowercase SHA-256")
    return text


def _normalise_status(data: Mapping[str, Any]) -> tuple[Literal["verified"], Literal["succeeded"]]:
    status = _first(data, "verification_status", "status", "verification")
    receipt_status = _first(data, "receipt_status", "runtime_status", "result_status", "outcome")
    # A request-side ``verified: true`` is intentionally ignored.  It is not
    # a runtime receipt and therefore leaves the required status absent.
    if not isinstance(status, str):
        status = ""
    if not isinstance(receipt_status, str):
        receipt_status = status
    status_text = status.strip().lower()
    receipt_text = receipt_status.strip().lower()
    if status_text not in _SUCCESS_STATUSES and receipt_text not in _SUCCESS_STATUSES:
        raise VideoModeEvidenceError("FL2VA evidence is not a successful verified receipt")
    return "verified", "succeeded"


def _normalise_mode(data: Mapping[str, Any]) -> Literal["FL2VA"]:
    raw = _first(data, "mode", "h3_mode", "native_h3_mode", "profile_mode")
    if not isinstance(raw, str) or raw.upper() != FL2VA_MODE:
        raise VideoModeEvidenceError("FL2VA evidence mode is not FL2VA")
    return FL2VA_MODE


def _normalise_model(data: Mapping[str, Any]) -> tuple[str, str, str]:
    raw = _first(data, "model_pin", "model")
    model_id = None
    model_filename = None
    checksum = None
    if isinstance(_plain(raw), Mapping):
        payload = dict(_plain(raw))
        model_id = _first(payload, "model_id", "generation_model_id", "id", "name")
        model_filename = _first(payload, "filename", "model_filename", "model_file", "unet_filename")
        checksum = _first(payload, "sha256", "checksum", "model_checksum", "model_sha256", "revision_checksum")
    elif raw is not None:
        model_id = raw
    model_id = _first(data, "generation_model_id", "model_id") if model_id is None else model_id
    model_filename = _first(data, "model_filename", "model_file", "unet_filename") if model_filename is None else model_filename
    checksum = _first(data, "model_checksum", "model_sha256", "model_checksum_sha256") if checksum is None else checksum
    model_text = _text(model_id, "model_id")
    filename_text = _text(model_filename, "model_filename")
    if any(part in filename_text for part in ("/", "\\", "..")):
        raise VideoModeEvidenceError("FL2VA evidence model_filename must be a basename")
    checksum_text = _sha(checksum, "model_checksum")
    return model_text, filename_text, checksum_text


def _node_pin_text(value: Any, *, key: str | None = None) -> str:
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
    payload = _plain(value)
    if isinstance(payload, Mapping):
        node_id = _first(payload, "node_id", "id") or key
        class_type = _first(payload, "class_type", "node_class", "class")
        revision = _first(payload, "revision", "version", "pin", "sha256", "checksum")
        pieces = [str(item).strip() for item in (node_id, class_type, revision) if item is not None and str(item).strip()]
        if pieces:
            return "|".join(pieces)
        return json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if key is not None and value is not None:
        return f"{key}|{value}"
    raise VideoModeEvidenceError("FL2VA evidence node pin is invalid")


def _normalise_node_pins(data: Mapping[str, Any]) -> tuple[str, ...]:
    raw = _first(data, "node_pins", "required_node_pins", "nodes")
    if raw is None:
        raise VideoModeEvidenceError("FL2VA evidence requires node_pins")
    values: list[str] = []
    if isinstance(_plain(raw), Mapping):
        raw_mapping = dict(_plain(raw))
        for original_key, item in sorted(raw_mapping.items(), key=lambda pair: str(pair[0])):
            values.append(_node_pin_text(item, key=str(original_key)))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        values = [_node_pin_text(item) for item in raw]
    else:
        values = [_node_pin_text(raw)]
    values = [item for item in values if item]
    if not values:
        raise VideoModeEvidenceError("FL2VA evidence requires node_pins")
    return tuple(dict.fromkeys(values))


def _input_value(payload: Mapping[str, Any], role: str) -> Any:
    aliases = (
        role,
        f"{role}_sha256",
        f"{role}_checksum",
        "first_sha256" if role == "first_frame" else "last_sha256",
        "first_sha" if role == "first_frame" else "last_sha",
    )
    raw = _first(payload, *aliases)
    if isinstance(_plain(raw), Mapping):
        raw = _first(dict(_plain(raw)), "sha256", "checksum", "digest", "sha")
    return raw


def _normalise_inputs(data: Mapping[str, Any]) -> tuple[str, str]:
    raw = _first(data, "input_frames", "input_sha256", "input_checksums", "inputs")
    payload = dict(_plain(raw)) if isinstance(_plain(raw), Mapping) else {}
    first = _input_value(payload, "first_frame") if payload else _first(data, "first_frame_sha256", "first_frame_checksum")
    last = _input_value(payload, "last_frame") if payload else _first(data, "last_frame_sha256", "last_frame_checksum")
    first = _first(data, "first_frame_sha256", "first_frame_checksum") if first is None else first
    last = _first(data, "last_frame_sha256", "last_frame_checksum") if last is None else last
    if (first is None or last is None) and isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        # Accept a list of typed frame records as a receipt writer format.
        for item in raw:
            item_map = _plain(item)
            if not isinstance(item_map, Mapping):
                continue
            role = str(_first(item_map, "role", "name") or "")
            digest = _first(item_map, "sha256", "checksum", "digest")
            if role == "first_frame":
                first = digest
            elif role == "last_frame":
                last = digest
    return _sha(first, "first_frame_sha256"), _sha(last, "last_frame_sha256")


def _normalise_output(data: Mapping[str, Any]) -> tuple[str, FL2VAOutputMetadata]:
    raw = _first(data, "output", "result", "result_output")
    payload = dict(_plain(raw)) if isinstance(_plain(raw), Mapping) else {}
    output_sha = _first(data, "output_sha256", "result_output_sha256", "output_checksum", "result_sha256")
    if output_sha is None:
        output_sha = _first(payload, "sha256", "checksum", "digest", "output_sha256")
    metadata = _first(data, "output_metadata", "result_metadata", "probe_metadata")
    if metadata is None and isinstance(_plain(payload.get("metadata")), Mapping):
        metadata = dict(_plain(payload["metadata"]))
    if metadata is None and payload:
        metadata = {key: value for key, value in payload.items() if key not in {"sha256", "checksum", "digest", "output_sha256"}}
    if not isinstance(_plain(metadata), Mapping) or not dict(_plain(metadata)):
        raise VideoModeEvidenceError("FL2VA evidence requires output metadata")
    normalized = dict(_plain(metadata))
    aliases = {
        "mime": "mime_type",
        "mimeType": "mime_type",
        "frames": "frame_count",
        "frameCount": "frame_count",
        "duration": "duration_ms",
        "durationMs": "duration_ms",
    }
    for source, target in aliases.items():
        if target not in normalized and source in normalized:
            normalized[target] = normalized[source]
    try:
        output_metadata = FL2VAOutputMetadata.model_validate(normalized)
    except (ValidationError, ValueError) as exc:
        raise VideoModeEvidenceError("FL2VA evidence output metadata is invalid") from exc
    return _sha(output_sha, "output_sha256"), output_metadata


def _normalise_gpu(data: Mapping[str, Any]) -> tuple[str, str]:
    raw = _first(data, "gpu", "gpu_runtime", "runtime")
    payload = dict(_plain(raw)) if isinstance(_plain(raw), Mapping) else {}
    device = _first(payload, "device", "device_id", "device_uuid", "gpu_device") if payload else None
    profile = _first(payload, "profile", "profile_id", "gpu_profile") if payload else None
    device = _first(data, "gpu_device", "device", "device_uuid") if device is None else device
    profile = _first(data, "gpu_profile", "profile_id", "profile") if profile is None else profile
    return _text(device, "gpu_device"), _text(profile, "gpu_profile")


def _evidence_projection(raw: Any) -> dict[str, Any]:
    """Project selector/workflow/model wrappers into the canonical receipt."""

    data = _nested_evidence(raw)
    selector = _plain(data.get("selector"))
    workflow = _plain(data.get("workflow_version") or data.get("workflow"))
    model = _plain(data.get("model_pin") or data.get("model"))
    gpu = _plain(data.get("gpu") or data.get("gpu_runtime"))
    for child in (selector, workflow, model, gpu):
        if not isinstance(child, Mapping):
            continue
        for key, value in child.items():
            data.setdefault(str(key), value)
    if isinstance(selector, Mapping):
        data.setdefault("selector_id", _first(selector, "selector_id", "workflow_selector_id", "id"))
    if isinstance(workflow, Mapping):
        data.setdefault("workflow_version_id", _first(workflow, "workflow_version_id", "version_id", "id"))
        data.setdefault(
            "compiled_graph_hash",
            _first(workflow, "compiled_graph_hash", "compiled_graph_sha256", "graph_checksum", "workflow_hash"),
        )
    if isinstance(model, Mapping):
        data.setdefault("model_id", _first(model, "model_id", "generation_model_id", "id", "name"))
        data.setdefault("model_filename", _first(model, "filename", "model_filename", "model_file", "unet_filename"))
        data.setdefault("model_checksum", _first(model, "model_checksum", "model_sha256", "sha256", "checksum"))
    if isinstance(gpu, Mapping):
        data.setdefault("gpu_device", _first(gpu, "gpu_device", "device", "device_id", "device_uuid"))
        data.setdefault("gpu_profile", _first(gpu, "gpu_profile", "profile", "profile_id"))
        data.setdefault("mode", _first(gpu, "mode", "h3_mode", "profile_mode"))
    return data


def parse_fl2va_evidence(raw: Mapping[str, Any] | FL2VAValidationDTO | Any) -> FL2VAValidationDTO:
    """Normalize one successful FL2VA runtime receipt without I/O."""

    if isinstance(raw, FL2VAValidationDTO):
        return raw
    data = _evidence_projection(raw)
    status, receipt_status = _normalise_status(data)
    mode = _normalise_mode(data)
    selector_id = _text(_first(data, "selector_id", "workflow_selector_id"), "selector_id")
    workflow_version_id = _text(_first(data, "workflow_version_id", "version_id"), "workflow_version_id")
    graph_hash = _first(data, "compiled_graph_hash", "compiled_graph_sha256", "compiled_graph_checksum", "graph_checksum", "exact_graph_checksum", "workflow_hash", "graph_sha256")
    graph_hash = _sha(graph_hash, "compiled_graph_hash")
    model_id, model_filename, model_checksum = _normalise_model(data)
    first_sha, last_sha = _normalise_inputs(data)
    output_sha, output_metadata = _normalise_output(data)
    gpu_device, gpu_profile = _normalise_gpu(data)
    receipt_id = _first(data, "receipt_id", "runtime_receipt_id", "prompt_id", "run_id")
    receipt_text = _text(receipt_id, "receipt_id")
    try:
        return FL2VAValidationDTO(
            status=status,
            receipt_status=receipt_status,
            receipt_id=receipt_text,
            selector_id=selector_id,
            workflow_version_id=workflow_version_id,
            compiled_graph_hash=graph_hash,
            model_id=model_id,
            model_filename=model_filename,
            model_checksum=model_checksum,
            node_pins=_normalise_node_pins(data),
            first_frame_sha256=first_sha,
            last_frame_sha256=last_sha,
            output_sha256=output_sha,
            output_metadata=output_metadata,
            gpu_device=gpu_device,
            gpu_profile=gpu_profile,
            mode=mode,
        )
    except (ValidationError, ValueError) as exc:
        raise VideoModeEvidenceError(f"FL2VA evidence is invalid: {exc}") from exc


def _authority_projection(raw: Any) -> dict[str, Any]:
    """補足の証拠を展開し、Registry本体のID・検証状態を上書きさせない。"""

    data = _mapping(raw)
    for key in ("evidence", "fl2va_verification", "fl2va_evidence", "video_mode_evidence"):
        nested = data.get(key)
        if isinstance(_plain(nested), Mapping):
            data = {**dict(_plain(nested)), **data}
    for key in ("selector", "workflow_version", "workflow", "model_pin", "model", "gpu", "gpu_runtime"):
        nested = _plain(data.get(key))
        if not isinstance(nested, Mapping):
            continue
        for child_key, child_value in nested.items():
            data.setdefault(str(child_key), child_value)
    return data


def _authority_value(data: Mapping[str, Any], *keys: str) -> Any:
    value = _first(data, *keys)
    if value is not None:
        return value
    workflow = _plain(data.get("workflow_version"))
    if isinstance(workflow, Mapping):
        return _first(workflow, *keys)
    return None


def _graph_hash_from_authority(data: Mapping[str, Any]) -> str | None:
    value = _authority_value(data, "compiled_graph_hash", "compiled_graph_sha256", "compiled_graph_checksum", "graph_checksum", "workflow_hash", "graph_sha256")
    if value is not None:
        return str(value)
    graph = _authority_value(data, "compiled_graph", "compiled_graph_json", "graph")
    if isinstance(_plain(graph), Mapping) and graph:
        canonical = json.dumps(dict(_plain(graph)), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()
    return None


def _compare_authority(
    dto: FL2VAValidationDTO,
    selector: Any,
    workflow_version: Any,
    *,
    require_complete: bool = False,
    allow_unverified_selector: bool = False,
) -> None:
    selector_data = _authority_projection(selector)
    workflow_data = _authority_projection(workflow_version)
    if require_complete and selector_data.get("verified") is not True:
        raise VideoModeEvidenceError("FL2VA selector must be server-verified")
    if selector_data.get("verified") is False and not allow_unverified_selector:
        raise VideoModeEvidenceError("FL2VA selector is not verified")
    if require_complete and workflow_data.get("immutable") is not True:
        raise VideoModeEvidenceError("FL2VA WorkflowVersion must be immutable")
    if workflow_data.get("immutable") is False:
        raise VideoModeEvidenceError("FL2VA WorkflowVersion is not immutable")

    selector_id = _authority_value(selector_data, "selector_id", "workflow_selector_id", "id")
    workflow_id = _authority_value(selector_data, "workflow_version_id", "version_id")
    workflow_id = workflow_id or _authority_value(workflow_data, "workflow_version_id", "version_id", "id")
    if selector_id is None or str(selector_id) != dto.selector_id:
        raise VideoModeEvidenceError("FL2VA selector ID does not match the registry")
    if workflow_id is None or str(workflow_id) != dto.workflow_version_id:
        raise VideoModeEvidenceError("FL2VA WorkflowVersion ID does not match the registry")

    for authority, label in ((selector_data, "selector"), (workflow_data, "WorkflowVersion")):
        graph_hash = _graph_hash_from_authority(authority)
        if require_complete and graph_hash is None:
            raise VideoModeEvidenceError(f"FL2VA {label} graph checksum is missing")
        if graph_hash is not None and graph_hash != dto.compiled_graph_hash:
            raise VideoModeEvidenceError(f"FL2VA {label} graph checksum does not match the receipt")

    model_id = _authority_value(selector_data, "generation_model_id", "model_id")
    if require_complete and model_id is None:
        raise VideoModeEvidenceError("FL2VA selector model pin is missing")
    if model_id is not None and str(model_id) != dto.model_id:
        raise VideoModeEvidenceError("FL2VA model pin does not match the selector")
    model_filename = _authority_value(selector_data, "model_filename", "model_file", "unet_filename")
    if require_complete and model_filename is None:
        raise VideoModeEvidenceError("FL2VA selector model filename is missing")
    if model_filename is not None and str(model_filename) != dto.model_filename:
        raise VideoModeEvidenceError("FL2VA model filename does not match the selector")
    model_checksum = _authority_value(selector_data, "model_checksum", "model_sha256", "model_checksum_sha256")
    if require_complete and model_checksum is None:
        raise VideoModeEvidenceError("FL2VA selector model checksum is missing")
    if model_checksum is not None and _sha(model_checksum, "selector.model_checksum") != dto.model_checksum:
        raise VideoModeEvidenceError("FL2VA model checksum does not match the selector")

    authority_mode = _authority_value(selector_data, "mode", "h3_mode", "native_h3_mode", "profile_mode")
    if authority_mode is not None and str(authority_mode).upper() != FL2VA_MODE:
        raise VideoModeEvidenceError("FL2VA mode does not match the selector")
    authority_pins = _first(selector_data, "node_pins", "required_node_pins")
    if require_complete and authority_pins is None:
        raise VideoModeEvidenceError("FL2VA selector node pins are missing")
    if authority_pins is not None:
        expected_pins = _normalise_node_pins({"node_pins": authority_pins})
        if expected_pins != dto.node_pins:
            raise VideoModeEvidenceError("FL2VA node pins do not match the selector")
    authority_device = _authority_value(selector_data, "gpu_device", "device")
    if authority_device is not None and str(authority_device) != dto.gpu_device:
        raise VideoModeEvidenceError("FL2VA GPU device does not match the selector")
    # ``profile_id`` is the Studio render-profile identity, not the GPU
    # runtime profile.  Using it as a fallback makes every Postgres selector
    # reject a valid receipt whose GPU profile is, for example, ``rtx5090``.
    authority_profile = _authority_value(selector_data, "gpu_profile", "profile")
    if authority_profile is not None and str(authority_profile) != dto.gpu_profile:
        raise VideoModeEvidenceError("FL2VA GPU profile does not match the selector")

    if require_complete:
        authority_mode = _authority_value(selector_data, "mode", "h3_mode", "native_h3_mode", "profile_mode")
        if authority_mode is None:
            raise VideoModeEvidenceError("FL2VA selector mode evidence is missing")
        authority_inputs = _first(selector_data, "input_frames", "input_sha256", "input_checksums", "inputs")
        # sanitized DTOはfirst/lastをflat fieldへ固定して保存する。
        # 両方のchecksumは下のnormalizerで引き続き必須検証する。
        if authority_inputs is None and not (
            _first(selector_data, "first_frame_sha256", "first_frame_checksum") is not None
            and _first(selector_data, "last_frame_sha256", "last_frame_checksum") is not None
        ):
            raise VideoModeEvidenceError("FL2VA selector input checksums are missing")
        authority_first, authority_last = _normalise_inputs(selector_data)
        if (authority_first, authority_last) != (dto.first_frame_sha256, dto.last_frame_sha256):
            raise VideoModeEvidenceError("FL2VA input checksums do not match the selector")
        authority_output = _first(selector_data, "output", "result", "result_output", "output_sha256", "result_output_sha256", "output_checksum", "result_sha256")
        if authority_output is None:
            raise VideoModeEvidenceError("FL2VA selector output checksum is missing")
        authority_output_sha, authority_metadata = _normalise_output(selector_data)
        if authority_output_sha != dto.output_sha256 or FL2VAOutputMetadata.model_validate(authority_metadata) != dto.output_metadata:
            raise VideoModeEvidenceError("FL2VA output proof does not match the selector")
        if _authority_value(selector_data, "gpu_device", "device") is None or _authority_value(selector_data, "gpu_profile", "profile") is None:
            raise VideoModeEvidenceError("FL2VA selector GPU evidence is missing")


def verify_fl2va_evidence(
    raw: Mapping[str, Any] | FL2VAValidationDTO | Any,
    *,
    selector: Any | None = None,
    workflow_version: Any | None = None,
) -> FL2VAValidationDTO:
    """Parse evidence and, when supplied, compare it to registry authority.

    The parser is useful for receipt creation tests.  Production mode
    promotion should always pass both ``selector`` and ``workflow_version``;
    :func:`verify_fl2va_registry_evidence` enforces that stricter shape.
    """

    dto = parse_fl2va_evidence(raw)
    if (selector is None) != (workflow_version is None):
        raise VideoModeEvidenceError("FL2VA verification requires selector and WorkflowVersion together")
    if selector is not None and workflow_version is not None:
        _compare_authority(dto, selector, workflow_version, require_complete=True)
    return dto


def verify_fl2va_operator_evidence(
    raw: Mapping[str, Any] | FL2VAValidationDTO | Any,
    *,
    selector: Any,
    workflow_version: Any,
) -> FL2VAValidationDTO:
    """Verify a local operator candidate without promoting a selector.

    This path still checks the immutable graph/model/node pins and the full
    runtime receipt, but accepts ``selector.verified=false`` for the initial
    chicken-and-egg smoke.  The caller must keep the resulting receipt in the
    operator-validation scope; production promotion uses the strict verifier.
    """

    dto = parse_fl2va_evidence(raw)
    _compare_authority(
        dto,
        selector,
        workflow_version,
        require_complete=False,
        allow_unverified_selector=True,
    )
    return dto


def _selector_receipt(selector: Any) -> Mapping[str, Any]:
    data = _authority_projection(selector)
    for key in ("fl2va_verification", "fl2va_evidence", "video_mode_evidence", "runtime_receipt"):
        nested = data.get(key)
        if isinstance(_plain(nested), Mapping):
            return dict(_plain(nested))
    evidence = data.get("evidence")
    if isinstance(_plain(evidence), Mapping):
        return dict(_plain(evidence))
    return data


def verify_fl2va_registry_evidence(
    *,
    selector: Any,
    workflow_version: Any,
    evidence: Mapping[str, Any] | FL2VAValidationDTO | None = None,
) -> FL2VAValidationDTO:
    """Require complete registry authority before authorizing standalone FL2VA."""

    source = evidence if evidence is not None else _selector_receipt(selector)
    return verify_fl2va_evidence(source, selector=selector, workflow_version=workflow_version)


def verified_video_modes_from_registry(
    *,
    selector: Any,
    workflow_version: Any,
    evidence: Mapping[str, Any] | FL2VAValidationDTO | None = None,
) -> tuple[str, ...]:
    """Return the server-owned mode allowlist, empty on any mismatch."""

    try:
        verify_fl2va_registry_evidence(selector=selector, workflow_version=workflow_version, evidence=evidence)
    except (VideoModeEvidenceError, TypeError, ValueError, KeyError):
        return ()
    return (FL2VA_MODE,)


# Short aliases make the runner seam readable while retaining the explicit
# registry wording in the canonical function name.
verified_video_modes = verified_video_modes_from_registry
validate_fl2va_registry_evidence = verify_fl2va_registry_evidence
validate_fl2va_evidence = verify_fl2va_evidence
verify_video_mode_evidence = verify_fl2va_registry_evidence


__all__ = [
    "FL2VA_EVIDENCE_SCHEMA",
    "FL2VA_MODE",
    "FL2VA_REQUIRED_INPUT_ROLES",
    "FL2VAOutputMetadata",
    "FL2VAValidationDTO",
    "Fl2VAVerificationDTO",
    "Fl2VAVerificationEvidence",
    "VideoModeEvidence",
    "VideoModeEvidenceError",
    "parse_fl2va_evidence",
    "validate_fl2va_evidence",
    "validate_fl2va_registry_evidence",
    "verified_video_modes",
    "verified_video_modes_from_registry",
    "verify_fl2va_evidence",
    "verify_fl2va_operator_evidence",
    "verify_fl2va_registry_evidence",
    "verify_video_mode_evidence",
]
