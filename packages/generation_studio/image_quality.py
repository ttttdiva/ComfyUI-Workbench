"""Optional image quality passes for the code-owned ComfyUI graph.

The ordinary image graph deliberately remains a small core-node graph.  This
module owns the bounded, opt-in extensions that are appended after the base
conditioning graph: latent Hires, ControlNet pose conditioning, and Impact
Pack detailers.  Concrete node names and model values are accepted only from
the live capability inventory; request settings carry opaque model IDs.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .comfy import ComfyCapabilities
from .image_semantics import ImageGenerationSemantics
from .regional_refine import RegionalRefineError, apply_regional_refine, regional_refine_availability

# These keys are intentionally flat.  They are copied into image catalog
# controls by the catalog owner and are also accepted by the worker binder.
# Every feature has an independent switch and all switches default to False.
IMAGE_QUALITY_SETTING_KEYS = frozenset(
    {
        "hires_enabled",
        "hires_scale_by",
        "hires_upscale_method",
        "hires_steps",
        "hires_cfg",
        "hires_sampler_name",
        "hires_scheduler",
        "hires_denoise",
        "regional_local_refine_enabled",
        "regional_local_refine_denoise",
        "face_detailer_enabled",
        "hand_detailer_enabled",
        "controlnet_enabled",
        "controlnet_model_id",
        "controlnet_preprocessor",
        "controlnet_strength",
        "controlnet_start_percent",
        "controlnet_end_percent",
    }
)

IMAGE_QUALITY_ACCEPTED_SETTING_KEYS = IMAGE_QUALITY_SETTING_KEYS
IMAGE_QUALITY_ALLOWED_SETTINGS = IMAGE_QUALITY_ACCEPTED_SETTING_KEYS

CONTROLNET_PREPROCESSOR_OPTIONS = ("none", "openpose", "dwpose", "depth")
_PREPROCESSOR_NODE_CANDIDATES: Mapping[str, tuple[str, ...]] = {
    "openpose": ("OpenposePreprocessor", "OpenPosePreprocessor"),
    "dwpose": ("DWPreprocessor", "DWPosePreprocessor", "DWPose_Preprocessor"),
    "depth": (
        "DepthAnythingV2Preprocessor",
        "DepthAnythingPreprocessor",
        "MiDaS-DepthMapPreprocessor",
        "DepthPreprocessor",
    ),
}
_PREPROCESSOR_REQUIRED_INPUTS: Mapping[str, tuple[str, ...]] = {
    "openpose": (
        "image",
        "detect_hand",
        "detect_body",
        "detect_face",
        "resolution",
        "scale_stick_for_xinsr_cn",
    ),
    "dwpose": (
        "image",
        "detect_hand",
        "detect_body",
        "detect_face",
        "resolution",
        "bbox_detector",
        "pose_estimator",
        "scale_stick_for_xinsr_cn",
    ),
    "depth": ("image", "ckpt_name", "resolution"),
}
_PREPROCESSOR_REQUIRED_ENUMS: Mapping[str, Mapping[str, frozenset[str]]] = {
    "openpose": {
        "detect_hand": frozenset({"enable", "disable"}),
        "detect_body": frozenset({"enable", "disable"}),
        "detect_face": frozenset({"enable", "disable"}),
        "scale_stick_for_xinsr_cn": frozenset({"disable", "enable"}),
    },
    "dwpose": {
        "detect_hand": frozenset({"enable", "disable"}),
        "detect_body": frozenset({"enable", "disable"}),
        "detect_face": frozenset({"enable", "disable"}),
        "bbox_detector": frozenset({"None", "yolox_l.torchscript.pt", "yolox_l.onnx", "yolo_nas_l_fp16.onnx", "yolo_nas_m_fp16.onnx", "yolo_nas_s_fp16.onnx"}),
        "pose_estimator": frozenset({"dw-ll_ucoco_384_bs5.torchscript.pt", "dw-ll_ucoco_384.onnx", "dw-ll_ucoco.onnx"}),
        "scale_stick_for_xinsr_cn": frozenset({"disable", "enable"}),
    },
    "depth": {
        "ckpt_name": frozenset({"depth_anything_v2_vitg.pth", "depth_anything_v2_vitl.pth", "depth_anything_v2_vitb.pth", "depth_anything_v2_vits.pth"}),
    },
}
_PREPROCESSOR_DEFAULTS: Mapping[str, Mapping[str, Any]] = {
    "openpose": {
        "detect_hand": "enable",
        "detect_body": "enable",
        "detect_face": "enable",
        "resolution": 512,
        "scale_stick_for_xinsr_cn": "disable",
    },
    "dwpose": {
        "detect_hand": "enable",
        "detect_body": "enable",
        "detect_face": "enable",
        "resolution": 512,
        "bbox_detector": "yolox_l.onnx",
        "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
        "scale_stick_for_xinsr_cn": "disable",
    },
    "depth": {"ckpt_name": "depth_anything_v2_vitl.pth", "resolution": 512},
}

CONTROLNET_MODEL_ID_PREFIX = "cnm_"
CONTROLNET_ANYTEST_DEFAULT_NAME = "CN-anytest4_illustrious2_A.safetensors"
PIXEL_HIRES_UPSCALE_METHOD = "lanczos"
IMAGE_QUALITY_MAX_DIMENSION = 4096
IMAGE_QUALITY_MAX_PIXELS = 16_000_000
_CONTROLNET_MODEL_ID_RE = re.compile(r"^cnm_[a-f0-9]{32}$")
_SAFE_STAGED_NAME_RE = re.compile(r"^[^\\/\x00-\x1f]+$")
_PIXEL_HIRES_REQUIRED_INPUTS = {
    "ImageScaleBy": ("image", "upscale_method", "scale_by"),
    "VAEEncode": ("pixels", "vae"),
}


class ImageQualityBindingError(ValueError):
    """Fail-closed error raised when an enabled quality pass is unavailable."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageQualitySettings:
    """Validated flat settings for all optional graph passes."""

    hires_enabled: bool = False
    hires_scale_by: float = 1.5
    hires_upscale_method: str = "bislerp"
    hires_steps: int = 12
    hires_cfg: float | None = None
    hires_sampler_name: str | None = None
    hires_scheduler: str | None = None
    hires_denoise: float = 0.35
    regional_local_refine_enabled: bool = False
    regional_local_refine_denoise: float = 0.25
    face_detailer_enabled: bool = False
    hand_detailer_enabled: bool = False
    controlnet_enabled: bool = False
    controlnet_model_id: str | None = None
    controlnet_preprocessor: str = "none"
    controlnet_strength: float = 0.35
    controlnet_start_percent: float = 0.0
    controlnet_end_percent: float = 1.0

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | ImageQualitySettings | None,
        *,
        default_hires_upscale_method: str = "bislerp",
    ) -> ImageQualitySettings:
        if value is None:
            return cls(hires_upscale_method=default_hires_upscale_method)
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ImageQualityBindingError("image quality settings must be an object", code="unsupported_feature_combination")

        selected = {key: value[key] for key in IMAGE_QUALITY_SETTING_KEYS if key in value}

        def boolean(name: str, default: bool) -> bool:
            raw = selected.get(name, default)
            if not isinstance(raw, bool):
                raise ImageQualityBindingError(
                    f"image quality setting {name} must be a boolean",
                    code="unsupported_feature_combination",
                )
            return raw

        def number(
            name: str,
            default: float | None,
            *,
            minimum: float,
            maximum: float,
            integer: bool = False,
            optional: bool = False,
        ) -> int | float | None:
            raw = selected.get(name, default)
            if raw is None and optional:
                return None
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ImageQualityBindingError(
                    f"image quality setting {name} is invalid",
                    code="unsupported_feature_combination",
                )
            if integer and not isinstance(raw, int):
                raise ImageQualityBindingError(
                    f"image quality setting {name} must be an integer",
                    code="unsupported_feature_combination",
                )
            if float(raw) < minimum or float(raw) > maximum:
                raise ImageQualityBindingError(
                    f"image quality setting {name} is outside the supported range",
                    code="unsupported_feature_combination",
                )
            return raw

        def required_number(
            name: str,
            default: float,
            *,
            minimum: float,
            maximum: float,
            integer: bool = False,
        ) -> int | float:
            result = number(
                name,
                default,
                minimum=minimum,
                maximum=maximum,
                integer=integer,
            )
            assert result is not None
            return result

        def text(name: str, default: str | None) -> str | None:
            raw = selected.get(name, default)
            if raw is None and default is None:
                return None
            if not isinstance(raw, str) or not raw or "\x00" in raw:
                raise ImageQualityBindingError(
                    f"image quality setting {name} is invalid",
                    code="unsupported_feature_combination",
                )
            return raw

        preprocessor = text("controlnet_preprocessor", "none")
        assert preprocessor is not None
        if preprocessor not in CONTROLNET_PREPROCESSOR_OPTIONS:
            raise ImageQualityBindingError(
                "controlnet preprocessor is unsupported",
                code="unsupported_feature_combination",
            )
        model_id = text("controlnet_model_id", None)
        if model_id is not None and not _CONTROLNET_MODEL_ID_RE.fullmatch(model_id):
            raise ImageQualityBindingError(
                "controlnet model selection must be an opaque live ID",
                code="unsupported_feature_combination",
            )
        start = number(
            "controlnet_start_percent",
            0.0,
            minimum=0.0,
            maximum=1.0,
        )
        end = number(
            "controlnet_end_percent",
            1.0,
            minimum=0.0,
            maximum=1.0,
        )
        assert isinstance(start, (int, float)) and isinstance(end, (int, float))
        if float(start) > float(end):
            raise ImageQualityBindingError(
                "controlnet start percent must not exceed end percent",
                code="unsupported_feature_combination",
            )

        raw_hires_cfg = number(
            "hires_cfg",
            None,
            minimum=0.0,
            maximum=30.0,
            optional=True,
        )
        result = cls(
            hires_enabled=boolean("hires_enabled", False),
            hires_scale_by=float(required_number("hires_scale_by", 1.5, minimum=1.0, maximum=4.0)),
            hires_upscale_method=text("hires_upscale_method", default_hires_upscale_method) or default_hires_upscale_method,
            hires_steps=int(required_number("hires_steps", 12, minimum=1, maximum=150, integer=True)),
            hires_cfg=(None if raw_hires_cfg is None else float(raw_hires_cfg)),
            hires_sampler_name=text("hires_sampler_name", None),
            hires_scheduler=text("hires_scheduler", None),
            hires_denoise=float(required_number("hires_denoise", 0.35, minimum=0.0, maximum=1.0)),
            regional_local_refine_enabled=boolean("regional_local_refine_enabled", False),
            regional_local_refine_denoise=float(required_number("regional_local_refine_denoise", 0.25, minimum=0.05, maximum=1.0)),
            face_detailer_enabled=boolean("face_detailer_enabled", False),
            hand_detailer_enabled=boolean("hand_detailer_enabled", False),
            controlnet_enabled=boolean("controlnet_enabled", False),
            controlnet_model_id=model_id,
            controlnet_preprocessor=preprocessor,
            controlnet_strength=float(required_number("controlnet_strength", 0.35, minimum=0.0, maximum=10.0)),
            controlnet_start_percent=float(start),
            controlnet_end_percent=float(end),
        )
        return result

    @property
    def active(self) -> bool:
        return self.hires_enabled or self.regional_local_refine_enabled or self.face_detailer_enabled or self.hand_detailer_enabled or self.controlnet_enabled


@dataclass(frozen=True)
class QualityAvailability:
    feature: str
    available: bool
    issues: tuple[str, ...] = ()
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "available": self.available,
            "issues": list(self.issues),
            "reason": self.reason,
        }


def _node_classes(capabilities: ComfyCapabilities | None) -> set[str]:
    if not isinstance(capabilities, ComfyCapabilities):
        return set()
    return {str(item) for item in capabilities.node_classes}


def _node_inputs(capabilities: ComfyCapabilities | None, class_name: str) -> set[str]:
    if not isinstance(capabilities, ComfyCapabilities) or not isinstance(capabilities.node_inputs, Mapping):
        return set()
    raw = capabilities.node_inputs.get(class_name, ())
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        return set()
    return {str(item) for item in raw}


def _enum_values(capabilities: ComfyCapabilities | None, class_name: str, input_name: str) -> tuple[str, ...]:
    if not isinstance(capabilities, ComfyCapabilities) or not isinstance(capabilities.node_input_enums, Mapping):
        return ()
    fields = capabilities.node_input_enums.get(class_name, {})
    if not isinstance(fields, Mapping):
        return ()
    raw = fields.get(input_name, ())
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        return ()
    return tuple(str(item) for item in raw if isinstance(item, str) and item)


def _has_contract(capabilities: ComfyCapabilities | None, class_name: str, inputs: Sequence[str]) -> bool:
    return class_name in _node_classes(capabilities) and set(inputs).issubset(_node_inputs(capabilities, class_name))


def _unavailable(capabilities: ComfyCapabilities | None, feature: str, required: Sequence[tuple[str, Sequence[str]]]) -> QualityAvailability:
    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        return QualityAvailability(feature, False, ("comfy_unavailable",))
    missing = [class_name for class_name, inputs in required if not _has_contract(capabilities, class_name, inputs)]
    if missing:
        return QualityAvailability(feature, False, ("required_node_missing",))
    return QualityAvailability(feature, True)


def _pixel_hires_available(capabilities: ComfyCapabilities | None) -> bool:
    """Return whether the live runtime supports the pixel Lanczos Hires lane."""

    return all(
        _has_contract(capabilities, class_name, inputs)
        for class_name, inputs in _PIXEL_HIRES_REQUIRED_INPUTS.items()
    ) and PIXEL_HIRES_UPSCALE_METHOD in _enum_values(
        capabilities,
        "ImageScaleBy",
        "upscale_method",
    )


def _preprocessor_contract(capabilities: ComfyCapabilities | None, option: str) -> tuple[str | None, str]:
    classes = _node_classes(capabilities)
    required = set(_PREPROCESSOR_REQUIRED_INPUTS.get(option, ()))
    enum_requirements = _PREPROCESSOR_REQUIRED_ENUMS.get(option, {})
    if not required:
        return None, "unknown preprocessor option"
    for class_name in _PREPROCESSOR_NODE_CANDIDATES.get(option, ()):
        if class_name not in classes:
            continue
        declared = _node_inputs(capabilities, class_name)
        missing = sorted(required - declared)
        if missing:
            continue
        bad_enum = next(
            (
                input_name
                for input_name, expected in enum_requirements.items()
                if not expected.issubset(set(_enum_values(capabilities, class_name, input_name)))
            ),
            None,
        )
        if bad_enum is not None:
            continue
        return class_name, ""
    return None, "live preprocessor node/input/model contract is incomplete; verify model cache and dependency registration"


def _find_preprocessor_class(capabilities: ComfyCapabilities | None, option: str) -> str | None:
    return _preprocessor_contract(capabilities, option)[0]


def _anytest_model_name(capabilities: ComfyCapabilities | None) -> str | None:
    values = _enum_values(capabilities, "ControlNetLoader", "control_net_name")
    exact = [
        value
        for value in values
        if value.replace("\\", "/").rsplit("/", 1)[-1].casefold() == CONTROLNET_ANYTEST_DEFAULT_NAME.casefold()
    ]
    return exact[0] if len(exact) == 1 else None


def _anytest_default_reason(capabilities: ComfyCapabilities | None) -> str:
    values = _enum_values(capabilities, "ControlNetLoader", "control_net_name")
    exact = [
        value
        for value in values
        if value.replace("\\", "/").rsplit("/", 1)[-1].casefold() == CONTROLNET_ANYTEST_DEFAULT_NAME.casefold()
    ]
    if len(exact) > 1:
        return "multiple live ControlNet entries match the AnyTest default basename"
    if not exact:
        return f"live ControlNet enum does not contain {CONTROLNET_ANYTEST_DEFAULT_NAME}"
    return ""


def opaque_controlnet_model_id(model_name: str) -> str:
    """Derive a stable opaque ID from one live ControlNet enum value."""

    if not isinstance(model_name, str) or not model_name or "\x00" in model_name:
        raise ValueError("controlnet model name is invalid")
    digest = hashlib.sha256(f"generation-studio:controlnet:{model_name}".encode()).hexdigest()[:32]
    return f"{CONTROLNET_MODEL_ID_PREFIX}{digest}"


def controlnet_model_options(capabilities: ComfyCapabilities | None) -> tuple[dict[str, str], ...]:
    """Return UI-safe model options derived only from the live enum."""

    values = _enum_values(capabilities, "ControlNetLoader", "control_net_name")
    result: list[dict[str, str]] = []
    for raw in sorted(set(values), key=str.casefold):
        label = raw.replace("\\", "/").rsplit("/", 1)[-1]
        result.append({"option_id": opaque_controlnet_model_id(raw), "label": label})
    return tuple(result)


def default_controlnet_model_id(capabilities: ComfyCapabilities | None) -> str | None:
    raw = _anytest_model_name(capabilities)
    return opaque_controlnet_model_id(raw) if raw is not None else None


def _resolve_controlnet_model(capabilities: ComfyCapabilities, model_id: str | None) -> str:
    values = _enum_values(capabilities, "ControlNetLoader", "control_net_name")
    if not values:
        raise ImageQualityBindingError(
            "ControlNet model enum is unavailable",
            code="model_missing",
        )
    desired = model_id or default_controlnet_model_id(capabilities)
    if desired is None:
        raise ImageQualityBindingError(
            f"AnyTest default is unavailable: {_anytest_default_reason(capabilities)}; choose an explicit opaque ControlNet model ID",
            code="model_missing",
        )
    for value in values:
        if opaque_controlnet_model_id(value) == desired:
            return value
    raise ImageQualityBindingError(
        "selected ControlNet model is missing from the live inventory",
        code="model_missing",
    )


def _resolve_preprocessor(capabilities: ComfyCapabilities, option: str) -> str | None:
    if option == "none":
        return None
    class_name, reason = _preprocessor_contract(capabilities, option)
    if class_name is None:
        raise ImageQualityBindingError(
            f"ControlNet {option} preprocessor is unavailable: {reason}",
            code="required_node_missing",
        )
    return class_name


def image_quality_availability(
    capabilities: ComfyCapabilities | None,
    *,
    workflow_kind: str = "sdxl",
) -> dict[str, QualityAvailability]:
    """Expose fail-visible availability for catalog projections.

    ``workflow_kind="anima"`` keeps Hires available when its live core
    contract exists and marks the SDXL-only passes unavailable.
    """

    latent_hires = _unavailable(
        capabilities,
        "hires",
        (
            ("LatentUpscaleBy", ("samples", "upscale_method", "scale_by")),
            ("KSampler", ("model", "positive", "negative", "latent_image", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")),
        ),
    )
    if latent_hires.available and not _enum_values(capabilities, "LatentUpscaleBy", "upscale_method"):
        latent_hires = QualityAvailability("hires", False, ("workflow_unavailable",))
    hires = QualityAvailability("hires", True) if _pixel_hires_available(capabilities) else latent_hires

    if workflow_kind.casefold() != "sdxl":
        unavailable = QualityAvailability("unsupported", False, ("unsupported_feature_combination",))
        regional_unavailable = QualityAvailability(
            "regional_local_refine",
            False,
            ("unsupported_feature_combination",),
            "regional local refine is available only for SDXL workflows",
        )
        return {
            "hires": hires,
            "regional_local_refine": regional_unavailable,
            "controlnet": unavailable,
            "controlnet_default": unavailable,
            "face_detailer": unavailable,
            "hand_detailer": unavailable,
            "controlnet_preprocessor_openpose": unavailable,
            "controlnet_preprocessor_dwpose": unavailable,
            "controlnet_preprocessor_depth": unavailable,
        }

    controlnet = _unavailable(
        capabilities,
        "controlnet",
        (
            ("LoadImage", ("image",)),
            ("ControlNetLoader", ("control_net_name",)),
            ("ControlNetApplyAdvanced", ("positive", "negative", "control_net", "image", "strength", "start_percent", "end_percent")),
        ),
    )
    # Any live ControlNet enum is enough for the generic lane.  The default
    # AnyTest choice is resolved at bind time; an installation with only an
    # OpenPose/Depth model can still use that explicitly selected opaque ID.
    if controlnet.available and not _enum_values(capabilities, "ControlNetLoader", "control_net_name"):
        controlnet = QualityAvailability("controlnet", False, ("model_missing",))

    default_controlnet_id = default_controlnet_model_id(capabilities)
    default_controlnet = QualityAvailability(
        "controlnet_default",
        controlnet.available and default_controlnet_id is not None,
        () if default_controlnet_id is not None else ("model_missing",),
        "" if default_controlnet_id is not None else _anytest_default_reason(capabilities),
    )
    result: dict[str, QualityAvailability] = {
        "hires": hires,
        "controlnet": controlnet,
        "controlnet_default": default_controlnet,
    }
    regional_ready, regional_reason = regional_refine_availability(
        capabilities,
        sampler_name="euler",
        scheduler="normal",
    )
    if regional_ready:
        result["regional_local_refine"] = QualityAvailability("regional_local_refine", True)
    else:
        # Keep the stable issue code for generic catalog consumers while
        # exposing the exact live Impact contract failure in ``reason``.
        issue = "comfy_unavailable" if regional_reason == "comfy_unavailable" else "required_node_missing"
        result["regional_local_refine"] = QualityAvailability(
            "regional_local_refine",
            False,
            (issue,),
            regional_reason,
        )
    for option in ("openpose", "dwpose", "depth"):
        preprocessor_class, reason = _preprocessor_contract(capabilities, option)
        result[f"controlnet_preprocessor_{option}"] = QualityAvailability(
            f"controlnet_preprocessor_{option}",
            controlnet.available and preprocessor_class is not None,
            () if controlnet.available and preprocessor_class is not None else ("required_node_missing",),
            "" if controlnet.available and preprocessor_class is not None else reason,
        )

    detailer_required = (
        ("UltralyticsDetectorProvider", ("model_name",)),
    )
    face = _unavailable(capabilities, "face_detailer", (("FaceDetailer", ("image", "model", "clip", "vae", "positive", "negative", "bbox_detector")), *detailer_required))
    # Impact Pack ships FaceDetailer; hand refinement uses the same node with
    # a live hand detector unless a runtime also exposes a dedicated
    # HandDetailer class (for example an auxiliary pack).
    hand_class = "HandDetailer" if "HandDetailer" in _node_classes(capabilities) else "FaceDetailer"
    hand = _unavailable(capabilities, "hand_detailer", ((hand_class, ("image", "model", "clip", "vae", "positive", "negative", "bbox_detector")), *detailer_required))
    if face.available and not any("face" in value.casefold() and "hand" not in value.casefold() for value in _enum_values(capabilities, "UltralyticsDetectorProvider", "model_name")):
        face = QualityAvailability("face_detailer", False, ("model_missing",))
    if hand.available and not any("hand" in value.casefold() for value in _enum_values(capabilities, "UltralyticsDetectorProvider", "model_name")):
        hand = QualityAvailability("hand_detailer", False, ("model_missing",))
    result.update({"face_detailer": face, "hand_detailer": hand})
    return result


def image_quality_controls(
    capabilities: ComfyCapabilities | None,
    *,
    workflow_kind: str = "sdxl",
) -> tuple[dict[str, Any], ...]:
    """Return catalog-ready flat controls without provider paths."""

    latent_upscale_methods = _enum_values(capabilities, "LatentUpscaleBy", "upscale_method")
    pixel_hires_available = _pixel_hires_available(capabilities)
    upscale_methods = tuple(
        dict.fromkeys(
            ((PIXEL_HIRES_UPSCALE_METHOD,) if pixel_hires_available else ())
            + latent_upscale_methods
        )
    )
    default_upscale_method = (
        PIXEL_HIRES_UPSCALE_METHOD
        if pixel_hires_available
        else "bislerp"
        if "bislerp" in upscale_methods
        else min(upscale_methods, key=str.casefold)
        if upscale_methods
        else "bislerp"
    )
    controls: list[dict[str, Any]] = [
        {"control_id": "hires_enabled", "label": "Hires", "control_type": "boolean", "default": False},
        {"control_id": "hires_scale_by", "label": "Hires scale", "control_type": "number", "default": 1.5, "minimum": 1.0, "maximum": 4.0, "step": 0.05},
        {"control_id": "hires_upscale_method", "label": "Hires upscale method", "control_type": "select", "default": default_upscale_method, "options": [{"option_id": value, "label": value} for value in upscale_methods]},
        {"control_id": "hires_steps", "label": "Hires steps", "control_type": "integer", "default": 12, "minimum": 1, "maximum": 150},
        {"control_id": "hires_cfg", "label": "Hires CFG", "control_type": "number", "default": None, "minimum": 0.0, "maximum": 30.0, "step": 0.1},
        {"control_id": "hires_denoise", "label": "Hires denoise", "control_type": "number", "default": 0.35, "minimum": 0.0, "maximum": 1.0, "step": 0.01},
        {"control_id": "controlnet_enabled", "label": "Pose ControlNet", "control_type": "boolean", "default": False},
        {"control_id": "controlnet_model_id", "label": "Pose ControlNet model", "control_type": "select", "default": default_controlnet_model_id(capabilities), "options": list(controlnet_model_options(capabilities))},
        {"control_id": "controlnet_preprocessor", "label": "Pose preprocessor", "control_type": "select", "default": "none", "options": [{"option_id": option, "label": option} for option in CONTROLNET_PREPROCESSOR_OPTIONS]},
        {"control_id": "controlnet_strength", "label": "Pose strength", "control_type": "number", "default": 0.35, "minimum": 0.0, "maximum": 10.0, "step": 0.01},
        {"control_id": "controlnet_start_percent", "label": "Pose start", "control_type": "number", "default": 0.0, "minimum": 0.0, "maximum": 1.0, "step": 0.01},
        {"control_id": "controlnet_end_percent", "label": "Pose end", "control_type": "number", "default": 1.0, "minimum": 0.0, "maximum": 1.0, "step": 0.01},
        {"control_id": "face_detailer_enabled", "label": "Face detailer", "control_type": "boolean", "default": False},
        {"control_id": "hand_detailer_enabled", "label": "Hand detailer", "control_type": "boolean", "default": False},
    ]
    if workflow_kind.casefold() == "sdxl":
        controls.extend(
            (
                {"control_id": "regional_local_refine_enabled", "label": "Regional local refine", "control_type": "boolean", "default": False},
                {"control_id": "regional_local_refine_denoise", "label": "Regional refine denoise", "control_type": "number", "default": 0.25, "minimum": 0.05, "maximum": 1.0, "step": 0.05},
            )
        )
    return tuple(controls)


def image_quality_availability_payload(
    capabilities: ComfyCapabilities | None,
    *,
    workflow_kind: str = "sdxl",
) -> dict[str, dict[str, Any]]:
    """JSON-safe availability projection for API/catalog composition."""

    return {
        feature: item.as_dict()
        for feature, item in image_quality_availability(capabilities, workflow_kind=workflow_kind).items()
    }


def _as_link(value: Any, *, name: str) -> list[Any]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not isinstance(value[0], str) or not isinstance(value[1], int):
        raise ImageQualityBindingError(f"quality graph {name} edge is invalid")
    return [value[0], value[1]]


def _validate_hires_dimensions(graph: Mapping[str, Any], sampler_node_id: str, scale_by: float) -> None:
    sampler = graph.get(sampler_node_id)
    sampler_inputs = sampler.get("inputs") if isinstance(sampler, Mapping) else None
    latent_ref = sampler_inputs.get("latent_image") if isinstance(sampler_inputs, Mapping) else None
    if not isinstance(latent_ref, (list, tuple)) or len(latent_ref) != 2 or not isinstance(latent_ref[0], str):
        raise ImageQualityBindingError("Hires source dimensions are unavailable", code="workflow_unavailable")
    latent_node = graph.get(latent_ref[0])
    latent_inputs = latent_node.get("inputs") if isinstance(latent_node, Mapping) else None
    width = latent_inputs.get("width") if isinstance(latent_inputs, Mapping) else None
    height = latent_inputs.get("height") if isinstance(latent_inputs, Mapping) else None
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ImageQualityBindingError("Hires source dimensions are unavailable", code="workflow_unavailable")
    output_width = math.ceil(width * scale_by)
    output_height = math.ceil(height * scale_by)
    if (
        output_width > IMAGE_QUALITY_MAX_DIMENSION
        or output_height > IMAGE_QUALITY_MAX_DIMENSION
        or output_width * output_height > IMAGE_QUALITY_MAX_PIXELS
    ):
        raise ImageQualityBindingError(
            f"Hires output dimensions exceed the supported limit ({IMAGE_QUALITY_MAX_DIMENSION}px and {IMAGE_QUALITY_MAX_PIXELS} pixels)",
            code="unsupported_feature_combination",
        )


def _safe_staged_name(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 200 or not _SAFE_STAGED_NAME_RE.fullmatch(value):
        raise ImageQualityBindingError(
            "ControlNet reference must be a staged input filename",
            code="unsupported_reference_mode",
        )
    if any(part in {".", ".."} for part in value.split("/")) or value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", value):
        raise ImageQualityBindingError(
            "ControlNet reference must be a staged input filename",
            code="unsupported_reference_mode",
        )
    if value.startswith(("ast_", "outv_")):
        raise ImageQualityBindingError(
            "ControlNet reference must be a staged input filename",
            code="unsupported_reference_mode",
        )
    return value


def _select_detector_name(capabilities: ComfyCapabilities, detailer: str) -> str:
    values = _enum_values(capabilities, "UltralyticsDetectorProvider", "model_name")
    if detailer == "face":
        preferred = [value for value in values if "hand" not in value.casefold() and "face" in value.casefold()]
    else:
        preferred = [value for value in values if "hand" in value.casefold()]
    if not preferred:
        raise ImageQualityBindingError(
            f"Impact {detailer} detector model is unavailable",
            code="model_missing",
        )
    return min(preferred, key=str.casefold)


def _next_node_id(graph: Mapping[str, Any]) -> str:
    numeric = [int(str(key)) for key in graph if str(key).isdigit()]
    return str(max(numeric, default=0) + 1)


def _allocate(graph: dict[str, Any]) -> str:
    node_id = _next_node_id(graph)
    while node_id in graph:
        node_id = str(int(node_id) + 1)
    return node_id


def _preprocessor_inputs(capabilities: ComfyCapabilities, class_name: str, image_ref: list[Any]) -> dict[str, Any]:
    option = next(
        (
            name
            for name, candidates in _PREPROCESSOR_NODE_CANDIDATES.items()
            if class_name in candidates
        ),
        None,
    )
    if option is None:
        raise ImageQualityBindingError("unknown ControlNet preprocessor node", code="workflow_unavailable")
    declared = _node_inputs(capabilities, class_name)
    inputs: dict[str, Any] = {"image": image_ref}
    for name, value in _PREPROCESSOR_DEFAULTS[option].items():
        if name != "image" and name in declared:
            inputs[name] = value
    return inputs


def _detailer_inputs(
    capabilities: ComfyCapabilities,
    class_name: str,
    *,
    image_ref: list[Any],
    model_ref: list[Any],
    clip_ref: list[Any],
    vae_ref: list[Any],
    positive_ref: list[Any],
    negative_ref: list[Any],
    detector_ref: list[Any],
    sampler_inputs: Mapping[str, Any],
) -> dict[str, Any]:
    declared = _node_inputs(capabilities, class_name)
    required = {"image", "model", "clip", "vae", "positive", "negative"}
    detector_name = "bbox_detector" if "bbox_detector" in declared else "detector" if "detector" in declared else None
    if not required.issubset(declared) or detector_name is None:
        raise ImageQualityBindingError(
            f"Impact {class_name} input contract is unavailable",
            code="workflow_unavailable",
        )
    inputs: dict[str, Any] = {
        "image": image_ref,
        "model": model_ref,
        "clip": clip_ref,
        "vae": vae_ref,
        "positive": positive_ref,
        "negative": negative_ref,
        detector_name: detector_ref,
    }
    sampler_defaults: Mapping[str, Any] = {
        "guide_size": 512,
        "guide_size_for": True,
        "max_size": 1024,
        "seed": sampler_inputs.get("seed", 0),
        "steps": sampler_inputs.get("steps", 20),
        "cfg": sampler_inputs.get("cfg", 7.0),
        "sampler_name": sampler_inputs.get("sampler_name", "euler"),
        "scheduler": sampler_inputs.get("scheduler", "normal"),
        "denoise": 0.35,
        "feather": 5,
        "noise_mask": True,
        "force_inpaint": True,
        "bbox_threshold": 0.5,
        "bbox_dilation": 10,
        "bbox_crop_factor": 3.0,
        "sam_detection_hint": "center-1",
        "sam_dilation": 0,
        "sam_threshold": 0.93,
        "sam_bbox_expansion": 0,
        "sam_mask_hint_threshold": 0.7,
        "sam_mask_hint_use_negative": "False",
        "drop_size": 10,
        "wildcard": "",
        "cycle": 1,
        "inpaint_model": False,
        "noise_mask_feather": 20,
        "tiled_encode": False,
        "tiled_decode": False,
    }
    for name, value in sampler_defaults.items():
        if name in declared:
            inputs[name] = value
    return inputs


def apply_image_quality_passes(
    graph: Mapping[str, Any],
    *,
    settings: Mapping[str, Any] | ImageQualitySettings | None,
    capabilities: ComfyCapabilities,
    sampler_node_id: str,
    decode_node_id: str,
    save_node_id: str,
    clip_ref: list[Any],
    vae_ref: list[Any],
    workflow_kind: str = "sdxl",
    reference_image_name: str | None = None,
    allow_controlnet: bool = True,
    allow_detailers: bool = True,
    regional_semantics: ImageGenerationSemantics | None = None,
) -> dict[str, Any]:
    """Append enabled quality passes to a previously bound graph.

    The helper mutates only a deep copy.  When every switch is off, it
    returns a copy with the same graph content, preserving the ordinary graph
    contract and avoiding optional node dependencies.
    """

    quality = ImageQualitySettings.from_mapping(
        settings,
        default_hires_upscale_method=(
            PIXEL_HIRES_UPSCALE_METHOD
            if _pixel_hires_available(capabilities)
            else "bislerp"
        ),
    )
    result = copy.deepcopy({str(key): value for key, value in graph.items()})
    if not quality.active:
        return result
    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise ImageQualityBindingError("ComfyUI capability inventory is unavailable", code="comfy_unavailable")
    if quality.controlnet_enabled and not allow_controlnet:
        raise ImageQualityBindingError("ControlNet is unavailable for this image workflow", code="unsupported_feature_combination")
    if (quality.face_detailer_enabled or quality.hand_detailer_enabled) and not allow_detailers:
        raise ImageQualityBindingError("Impact detailers are unavailable for this image workflow", code="unsupported_feature_combination")
    if quality.regional_local_refine_enabled:
        if workflow_kind.casefold() != "sdxl" or regional_semantics is None or not getattr(regional_semantics, "characters", ()):
            raise ImageQualityBindingError(
                "regional local refine requires SDXL regional mask semantics",
                code="unsupported_feature_combination",
            )
        assert regional_semantics is not None

    availability = image_quality_availability(capabilities, workflow_kind=workflow_kind)
    for enabled, feature in (
        (quality.hires_enabled, "hires"),
        (quality.controlnet_enabled, "controlnet"),
        (quality.face_detailer_enabled, "face_detailer"),
        (quality.hand_detailer_enabled, "hand_detailer"),
    ):
        if enabled and not availability[feature].available:
            issue = availability[feature].issues[0] if availability[feature].issues else "workflow_unavailable"
            raise ImageQualityBindingError(
                f"image quality feature {feature} is unavailable",
                code=issue,
            )

    sampler = result.get(sampler_node_id)
    decode = result.get(decode_node_id)
    save = result.get(save_node_id)
    if not isinstance(sampler, Mapping) or not isinstance(sampler.get("inputs"), Mapping):
        raise ImageQualityBindingError("quality graph sampler is unavailable")
    if not isinstance(decode, Mapping) or not isinstance(decode.get("inputs"), Mapping):
        raise ImageQualityBindingError("quality graph decoder is unavailable")
    if not isinstance(save, Mapping) or not isinstance(save.get("inputs"), Mapping):
        raise ImageQualityBindingError("quality graph output is unavailable")
    result[sampler_node_id] = dict(sampler)
    result[sampler_node_id]["inputs"] = dict(sampler["inputs"])
    result[decode_node_id] = dict(decode)
    result[decode_node_id]["inputs"] = dict(decode["inputs"])
    result[save_node_id] = dict(save)
    result[save_node_id]["inputs"] = dict(save["inputs"])
    sampler_inputs = result[sampler_node_id]["inputs"]
    positive_ref = _as_link(sampler_inputs.get("positive"), name="sampler positive")
    negative_ref = _as_link(sampler_inputs.get("negative"), name="sampler negative")
    base_positive_ref = list(positive_ref)
    base_negative_ref = list(negative_ref)

    if quality.controlnet_enabled:
        if reference_image_name is None:
            raise ImageQualityBindingError(
                "pose_structure ControlNet requires one staged reference image",
                code="unsupported_reference_mode",
            )
        staged_name = _safe_staged_name(reference_image_name)
        controlnet_name = _resolve_controlnet_model(capabilities, quality.controlnet_model_id)
        preprocessor_class = _resolve_preprocessor(capabilities, quality.controlnet_preprocessor)
        reference_id = _allocate(result)
        result[reference_id] = {"class_type": "LoadImage", "inputs": {"image": staged_name}}
        control_image_ref = [reference_id, 0]
        if preprocessor_class is not None:
            preprocessor_id = _allocate(result)
            result[preprocessor_id] = {
                "class_type": preprocessor_class,
                "inputs": _preprocessor_inputs(capabilities, preprocessor_class, control_image_ref),
            }
            control_image_ref = [preprocessor_id, 0]
        loader_id = _allocate(result)
        result[loader_id] = {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": controlnet_name},
        }
        if not quality.regional_local_refine_enabled:
            apply_id = _allocate(result)
            apply_inputs: dict[str, Any] = {
                "positive": positive_ref,
                "negative": negative_ref,
                "control_net": [loader_id, 0],
                "image": control_image_ref,
                "strength": quality.controlnet_strength,
                "start_percent": quality.controlnet_start_percent,
                "end_percent": quality.controlnet_end_percent,
            }
            if "vae" in _node_inputs(capabilities, "ControlNetApplyAdvanced"):
                apply_inputs["vae"] = vae_ref
            result[apply_id] = {"class_type": "ControlNetApplyAdvanced", "inputs": apply_inputs}
            positive_ref = [apply_id, 0]
            negative_ref = [apply_id, 1]
            result[sampler_node_id]["inputs"]["positive"] = positive_ref
            result[sampler_node_id]["inputs"]["negative"] = negative_ref

    current_model_ref = _as_link(result[sampler_node_id]["inputs"].get("model"), name="sampler model")
    regional_latent_ref: list[Any] | None = None
    if quality.regional_local_refine_enabled:
        available, reason = regional_refine_availability(
            capabilities,
            sampler_name=str(sampler_inputs.get("sampler_name", "euler")),
            scheduler=str(sampler_inputs.get("scheduler", "normal")),
        )
        if not available:
            raise ImageQualityBindingError(
                f"regional local refine contract unavailable: {reason}",
                code="required_node_missing",
            )
        if regional_semantics is None:
            raise ImageQualityBindingError(
                "regional local refine semantics are unavailable",
                code="unsupported_feature_combination",
            )
        controlnet_context: dict[str, Any] | None = None
        if quality.controlnet_enabled:
            controlnet_context = {
                "control_net": [loader_id, 0],
                "image": control_image_ref,
                "strength": quality.controlnet_strength,
                "start_percent": quality.controlnet_start_percent,
                "end_percent": quality.controlnet_end_percent,
            }
            if "vae" in _node_inputs(capabilities, "ControlNetApplyAdvanced"):
                controlnet_context["vae"] = vae_ref
        try:
            result, regional_latent_ref = apply_regional_refine(
                result,
                regional_semantics,
                capabilities=capabilities,
                model_ref=current_model_ref,
                clip_ref=clip_ref,
                vae_ref=vae_ref,
                positive_ref=base_positive_ref,
                negative_ref=base_negative_ref,
                default_negative_ref=base_negative_ref,
                sampler_node_id=sampler_node_id,
                decode_node_id=decode_node_id,
                sampler_name=str(sampler_inputs.get("sampler_name", "euler")),
                scheduler=str(sampler_inputs.get("scheduler", "normal")),
                cfg=float(sampler_inputs.get("cfg", 7.0)),
                steps=int(sampler_inputs.get("steps", 20)),
                seed=int(sampler_inputs.get("seed", 0)),
                denoise=quality.regional_local_refine_denoise,
                controlnet=controlnet_context,
            )
        except RegionalRefineError as exc:
            raise ImageQualityBindingError(str(exc), code=exc.code) from exc

    current_image_ref = [decode_node_id, 0]
    current_positive_ref = _as_link(result[sampler_node_id]["inputs"].get("positive"), name="sampler positive")
    current_negative_ref = _as_link(result[sampler_node_id]["inputs"].get("negative"), name="sampler negative")

    if quality.hires_enabled:
        _validate_hires_dimensions(result, sampler_node_id, quality.hires_scale_by)
        upscale_method = quality.hires_upscale_method
        use_pixel_hires = (
            upscale_method == PIXEL_HIRES_UPSCALE_METHOD
            and _pixel_hires_available(capabilities)
        )
        latent_upscale_methods = _enum_values(capabilities, "LatentUpscaleBy", "upscale_method")
        if not use_pixel_hires and upscale_method not in latent_upscale_methods:
            raise ImageQualityBindingError(
                "selected Hires upscale method is missing from the live enum",
                code="workflow_unavailable",
            )
        if use_pixel_hires:
            upscale_id = _allocate(result)
            result[upscale_id] = {
                "class_type": "ImageScaleBy",
                "inputs": {
                    "image": [decode_node_id, 0],
                    "upscale_method": PIXEL_HIRES_UPSCALE_METHOD,
                    "scale_by": quality.hires_scale_by,
                },
            }
            latent_id = _allocate(result)
            result[latent_id] = {
                "class_type": "VAEEncode",
                "inputs": {
                    "pixels": [upscale_id, 0],
                    "vae": vae_ref,
                },
            }
            hires_latent_ref = [latent_id, 0]
        else:
            upscale_id = _allocate(result)
            result[upscale_id] = {
                "class_type": "LatentUpscaleBy",
                "inputs": {
                    "samples": regional_latent_ref or [sampler_node_id, 0],
                    "upscale_method": upscale_method,
                    "scale_by": quality.hires_scale_by,
                },
            }
            hires_latent_ref = [upscale_id, 0]
        hires_id = _allocate(result)
        base_sampler_inputs = result[sampler_node_id]["inputs"]
        hires_sampler = base_sampler_inputs.get("sampler_name", "euler") if quality.hires_sampler_name is None else quality.hires_sampler_name
        hires_scheduler = base_sampler_inputs.get("scheduler", "normal") if quality.hires_scheduler is None else quality.hires_scheduler
        sampler_values = _enum_values(capabilities, "KSampler", "sampler_name")
        scheduler_values = _enum_values(capabilities, "KSampler", "scheduler")
        if sampler_values and hires_sampler not in sampler_values:
            raise ImageQualityBindingError(
                "selected Hires sampler is missing from the live enum",
                code="workflow_unavailable",
            )
        if scheduler_values and hires_scheduler not in scheduler_values:
            raise ImageQualityBindingError(
                "selected Hires scheduler is missing from the live enum",
                code="workflow_unavailable",
            )
        hires_inputs = {
            "model": current_model_ref,
            "positive": current_positive_ref,
            "negative": current_negative_ref,
            "latent_image": hires_latent_ref,
            "seed": base_sampler_inputs.get("seed", 0),
            "steps": quality.hires_steps,
            "cfg": base_sampler_inputs.get("cfg", 7.0) if quality.hires_cfg is None else quality.hires_cfg,
            "sampler_name": hires_sampler,
            "scheduler": hires_scheduler,
            "denoise": quality.hires_denoise,
        }
        result[hires_id] = {"class_type": "KSampler", "inputs": hires_inputs}
        if use_pixel_hires:
            final_decode_id = _allocate(result)
            result[final_decode_id] = {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": [hires_id, 0],
                    "vae": vae_ref,
                },
            }
            current_image_ref = [final_decode_id, 0]
        else:
            result[decode_node_id]["inputs"]["samples"] = [hires_id, 0]
        # KSampler output 0 is LATENT; detailers still need the model edge
        # consumed by the second sampler (which may point at a LoRA node).
        current_model_ref = _as_link(hires_inputs["model"], name="hires model")
        current_positive_ref = _as_link(hires_inputs["positive"], name="hires positive")
        current_negative_ref = _as_link(hires_inputs["negative"], name="hires negative")

    for detailer_kind, enabled in (("face", quality.face_detailer_enabled), ("hand", quality.hand_detailer_enabled)):
        if not enabled:
            continue
        detailer_class = (
            "FaceDetailer"
            if detailer_kind == "face" or "HandDetailer" not in _node_classes(capabilities)
            else "HandDetailer"
        )
        detector_name = _select_detector_name(capabilities, detailer_kind)
        detector_id = _allocate(result)
        result[detector_id] = {
            "class_type": "UltralyticsDetectorProvider",
            "inputs": {"model_name": detector_name},
        }
        detailer_id = _allocate(result)
        detailer_inputs = _detailer_inputs(
            capabilities,
            detailer_class,
            image_ref=current_image_ref,
            model_ref=current_model_ref,
            clip_ref=clip_ref,
            vae_ref=vae_ref,
            positive_ref=current_positive_ref,
            negative_ref=current_negative_ref,
            detector_ref=[detector_id, 0],
            sampler_inputs=result[sampler_node_id]["inputs"],
        )
        result[detailer_id] = {"class_type": detailer_class, "inputs": detailer_inputs}
        current_image_ref = [detailer_id, 0]

    result[save_node_id]["inputs"]["images"] = current_image_ref
    return result


__all__ = [
    "CONTROLNET_ANYTEST_DEFAULT_NAME",
    "CONTROLNET_MODEL_ID_PREFIX",
    "CONTROLNET_PREPROCESSOR_OPTIONS",
    "PIXEL_HIRES_UPSCALE_METHOD",
    "IMAGE_QUALITY_ACCEPTED_SETTING_KEYS",
    "IMAGE_QUALITY_ALLOWED_SETTINGS",
    "IMAGE_QUALITY_MAX_DIMENSION",
    "IMAGE_QUALITY_MAX_PIXELS",
    "IMAGE_QUALITY_SETTING_KEYS",
    "ImageQualityBindingError",
    "ImageQualitySettings",
    "QualityAvailability",
    "apply_image_quality_passes",
    "controlnet_model_options",
    "default_controlnet_model_id",
    "image_quality_availability",
    "image_quality_availability_payload",
    "image_quality_controls",
    "opaque_controlnet_model_id",
]
