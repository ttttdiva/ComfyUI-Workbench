"""Independent durable worker with bounded Comfy polling and recovery."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_WORKFLOW as _FLUX3_KLEIN_WORKFLOW,
    is_flux3_klein_selection,
)
from generation_studio.flux3_klein_execution import (
    Flux3KleinPromptCapture,
    Flux3KleinPromptCaptureError,
    capture_flux3_klein_prompt,
    flux3_klein_manifest_provenance,
    prompt_upsampler_model,
    prompt_upsampling_enabled,
)
from generation_studio.flux3_klein_refine import (
    Flux3KleinDetector,
    Flux3KleinEditCallback,
    Flux3KleinEditRequest,
    Flux3KleinRefineError,
    refine_flux3_klein_image,
)
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE as _MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_WORKFLOW as _MOSS_IMAGE_WORKFLOW,
    MOSS_KALOSCOPE_REFERENCE_PROFILE,
    MossImageProfile,
    is_moss_image_selection,
    moss_image_required_nodes,
    resolve_moss_image_profile,
)

from generation_studio.anima_reference import (
    INPAINT_ID,
    AnimaReferenceError,
    AnimaReferencePatchIdentity,
    reject_retired_inpaint_request,
    reject_retired_inpaint_graph,
)
from generation_studio.image_transform import (
    ImageTransformError,
    ImageTransformPreparedRequest,
    transform_image_bytes,
)
from generation_studio.image_postprocess import (
    AUTO_MOSAIC_FAILURE_CODE,
    AutoMosaicSettings,
    ImagePostprocessError,
    ImagePostprocessResult,
    process_generated_image,
    public_scalar_provenance,
    resolve_auto_mosaic_settings,
)
from generation_studio.generated_image_save import (
    GeneratedImageSaveError,
    ImageSaveSettings,
    build_generation_studio_projection,
    capture_image_metadata,
    normalize_image_save_settings,
    public_image_save_provenance,
    save_generated_image,
)

from generation_studio.drawing_plan_retention import validate_reference_checksums


_LOG = logging.getLogger(__name__)

# Single bounded, non-authoritative observation; never includes hook arguments or errors.
_WORKER_LOOP_PHASE_PATH = Path(__file__).resolve().parents[2] / ".runtime" / "worker-loop-phase.json"
_WORKER_LOOP_PHASES = (
    "reconcile_storage", "recover", "run_storyboard_automation_due_once",
    "run_prompt_once", "run_moss_caption_once", "run_h3_once",
    "run_pipeline_once", "run_body_repair_once", "run_once",
)
_WORKER_RECOVERY_PHASES = (
    "recover_prompt_jobs", "recover_runs", "recover_pipeline_leases",
    "reconcile_canvas_completed_runs",
)


def _log_worker_failure_location(phase: str, exc: BaseException) -> None:
    """loop で捕捉した失敗の型と位置だけを記録する（値・message・locals は出さない）。"""

    try:
        locations: list[str] = []
        failure: BaseException | None = exc
        for _ in range(4):
            if failure is None:
                break
            label = type(failure).__name__
            if isinstance(failure, ImagePostprocessError):
                # 後処理の失敗 message はサーバー定数で秘密値を含まない。
                label = f"{label}({failure})"
            locations.append(label)
            trace = failure.__traceback__
            while trace is not None:
                code = trace.tb_frame.f_code
                parts = Path(code.co_filename).parts
                if "apps" in parts or "generation_studio" in parts:
                    locations.append(f"{Path(code.co_filename).name}:{trace.tb_lineno}:{code.co_name}")
                trace = trace.tb_next
            failure = failure.__cause__ or failure.__context__
        _LOG.warning("worker loop %s 失敗位置: %s", phase, " > ".join(locations[-16:]))
    except Exception:
        pass


def _write_worker_loop_phase(worker_id: str, phase: str, state: str,
                             started_at: datetime, started_monotonic: float) -> None:
    """Best-effort last observation; failures must never alter worker behavior."""
    temporary = None
    try:
        if phase not in (*_WORKER_LOOP_PHASES, *_WORKER_RECOVERY_PHASES) or state not in ("start", "done", "failed", "cancelled"):
            return
        completed_at = datetime.now(timezone.utc) if state != "start" else None
        record = {
            "phase": phase, "state": state, "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat() if completed_at else None,
            "elapsed_ms": max(0, int((time.monotonic() - started_monotonic) * 1000)),
            "pid": os.getpid(), "worker_id": worker_id,
        }
        _WORKER_LOOP_PHASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=_WORKER_LOOP_PHASE_PATH.parent,
                                         prefix=".worker-loop-phase-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, ensure_ascii=True, separators=(",", ":"))
        os.replace(temporary, _WORKER_LOOP_PHASE_PATH)
    except BaseException:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except BaseException:
                pass


# The API derives this key from the validated public ``input_asset_ids`` and
# persists it inside the immutable Run request snapshot.  It is deliberately
# private: browser payloads cannot provide it, and a worker never treats it as
# an authority outside the exact NovelAI V4.5 bridge below.
_NOVELAI_PRECISE_REFERENCE_ASSET_IDS_KEY = "_novelai_precise_reference_asset_ids"
_NOVELAI_PROVIDER_ID = "novelai"
_NOVELAI_V4_5_MODEL_ID = "novelai-diffusion-v4.5-full"
_NOVELAI_V4_5_API_MODEL_ID = "nai-diffusion-4-5-full"
_NOVELAI_PRECISE_REFERENCE_MAX_ASSETS = 3
_ASSET_ID_PATTERN = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
_NATIVE_CLOUD_IMAGE_PAIRS = frozenset({
    ("openai", "gpt-image-2"),
    ("google", "gemini-3.1-flash-image"),
    ("bfl", "flux-3-image"),
})
_BROWSER_IMAGE_PAIRS = frozenset({
    ("chatgpt_browser", "chatgpt-web-images"),
    ("gemini_browser", "nano-banana-web"),
})
_UNSUPPORTED_FEATURE_COMBINATION_CODE = "unsupported_feature_combination"
_LOCAL_REGIONAL_INPAINT_ERROR = (
    "regional character conditioning cannot be combined with local inpainting"
)

def _is_ph3_image_request(request_json: Mapping[str, Any] | None, graph: Mapping[str, Any] | None = None) -> bool:
    from generation_studio.ph3_image_profiles import (
        is_ph3_image_selection, PH3_IMAGE_WORKFLOW, PH3_IMAGE_SELECTION_ID, PH3_IMAGE_MODEL_ID,
    )
    from generation_studio.ph3_image_workflows import build_ph3_image_graph
    request = request_json if isinstance(request_json, Mapping) else {}
    selection = _image_selection_payload(request) or {}
    candidate = (
        request.get("workflow_key") == PH3_IMAGE_WORKFLOW
        or selection.get("image_model_selection_id") == PH3_IMAGE_SELECTION_ID
        or selection.get("model_id") == PH3_IMAGE_MODEL_ID
    )
    if not candidate:
        return False
    if (
        not is_ph3_image_selection(selection)
        or request.get("workflow_key") != PH3_IMAGE_WORKFLOW
        or (graph is not None and json.dumps(graph, sort_keys=True, separators=(",", ":")) != json.dumps(build_ph3_image_graph(), sort_keys=True, separators=(",", ":")))
    ):
        error = ComfyAdapterError("P-H3-Image selection, dispatch key or immutable graph mismatch")
        error.code = "workflow_unavailable"
        raise error
    return True


def _is_qwen_image21_comfy_image_request(
    request_json: Mapping[str, Any],
    runtime_bindings: Mapping[str, Any] | None = None,
    graph: Mapping[str, Any] | None = None,
) -> bool:
    """Return True only for the strict native Qwen-Image-2.1 Comfy path.

    Determination is delegated to the native execution helper: a
    selection that claims the Qwen identity but does not resolve to a
    pinned profile (or whose workflow key, runtime bindings, or graph
    disagree with the profile x operation template) raises a typed
    Comfy error instead of falling through to another model.
    """

    from generation_studio.qwen_image21_comfy_execution import (
        QwenImage21ComfyExecutionError,
        is_qwen_image21_comfy_image_request,
    )

    try:
        return is_qwen_image21_comfy_image_request(
            request_json, runtime_bindings, graph
        )
    except QwenImage21ComfyExecutionError as exc:
        error = ComfyAdapterError(str(exc))
        error.code = exc.code
        raise error from exc


def _is_flux3_klein_image_request(
    request_json: Mapping[str, Any] | None,
    runtime_bindings: Mapping[str, Any] | None = None,
    graph: Mapping[str, Any] | None = None,
) -> bool:
    """Recognize exact catalog identity plus the code-owned Klein graph."""

    request_json = request_json if isinstance(request_json, Mapping) else {}
    selection = _image_selection_payload(request_json) or {}
    if not is_flux3_klein_selection(selection):
        return False
    workflow = request_json.get("workflow_key")
    if workflow not in (None, _FLUX3_KLEIN_WORKFLOW):
        return False
    if graph is None:
        # Before registry hydration, the API's server-owned workflow key is
        # the only available graph identity.  It is safe only alongside the
        # exact opaque selection above.
        return workflow == _FLUX3_KLEIN_WORKFLOW
    classes = {
        str(node.get("class_type") or "")
        for node in graph.values()
        if isinstance(node, Mapping)
    }
    required = {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "EmptyFlux2LatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }
    if not required.issubset(classes):
        return False
    clip_flux3 = any(
        isinstance(node, Mapping)
        and str(node.get("class_type") or "") == "CLIPLoader"
        and str((node.get("inputs") or {}).get("type") or "").lower() == "flux3"
        for node in graph.values()
        if isinstance(node, Mapping)
    )
    if not clip_flux3:
        return False
    if isinstance(runtime_bindings, Mapping):
        if not {"unet_name", "clip_name", "vae_name"}.issubset(runtime_bindings):
            return False
    return True


def _flux3_klein_refine_requested(request_json: Mapping[str, Any] | None) -> bool:
    """Return true only for an explicit face/hand worker postprocess switch."""

    request = request_json if isinstance(request_json, Mapping) else {}
    settings = _image_settings(request)
    return (
        request.get("face_refine_enabled") is True
        or request.get("hand_refine_enabled") is True
        or settings.get("face_refine_enabled") is True
        or settings.get("hand_refine_enabled") is True
    )


def _is_moss_image_image_request(
    request_json: Mapping[str, Any] | None,
    runtime_bindings: Mapping[str, Any] | None = None,
    graph: Mapping[str, Any] | None = None,
) -> bool:
    """Recognize exact catalog identity plus the code-owned MOSS-Image graph."""

    request_json = request_json if isinstance(request_json, Mapping) else {}
    selection = _image_selection_payload(request_json) or {}
    if not is_moss_image_selection(selection):
        return False
    profile = resolve_moss_image_profile(selection)
    if profile is None:
        return False
    workflow = request_json.get("workflow_key")
    expected_workflow = getattr(profile, "workflow", _MOSS_IMAGE_WORKFLOW)
    if workflow is not None and workflow != expected_workflow:
        return False
    if graph is None:
        return workflow == expected_workflow
    classes = {
        str(node.get("class_type") or "")
        for node in graph.values()
        if isinstance(node, Mapping)
    }
    # Base SFT owns the SLG node; DMD uses the same DiT without SLG.  Resolve
    # the exact profile from the opaque selection so either topology remains
    # recognized without weakening catalog identity checks.
    required = set(moss_image_required_nodes(profile))
    if bool(getattr(profile, "requires_dmd_lora", False)):
        # Serenity Turbo's LoraLoaderModelOnly node is injected by the graph
        # binder after this static template precheck.  Capability and
        # allowlist validation remains in bind_moss_image_graph.
        required.discard("LoraLoaderModelOnly")
    if not required.issubset(classes):
        return False
    clip_moss = any(
        isinstance(node, Mapping)
        and str(node.get("class_type") or "") == "CLIPLoader"
        and str((node.get("inputs") or {}).get("type") or "").lower() == _MOSS_IMAGE_CLIP_TYPE
        for node in graph.values()
        if isinstance(node, Mapping)
    )
    if not clip_moss:
        return False
    if isinstance(runtime_bindings, Mapping):
        if not {"unet_name", "clip_name", "vae_name"}.issubset(runtime_bindings):
            return False
    return True


def _immutable_image_controls(request_json: Mapping[str, Any]) -> tuple[int | None, int | None, bool | None]:
    """Read server-sanitized image controls without coercing untrusted values.

    The API stores ``accept_metered_generation`` as the sole user-facing
    billing acknowledgement. Dimensions are likewise required to be concrete
    ints before they enter an immutable manifest or provider DTO.
    """

    # Canonical top-level billing consent wins. Fall back to the same canonical
    # field in the server-owned selection settings when it is not duplicated at
    # the top level.
    # New snapshots carry both canonical dimensions at the top level.  If
    # either key is present, do not mix a partial top-level pair with a nested
    # compatibility value; malformed snapshots must fail closed.
    if "width" in request_json or "height" in request_json:
        if "width" not in request_json or "height" not in request_json:
            raise ValueError("image dimensions must be provided together")
        raw_width = request_json.get("width")
        raw_height = request_json.get("height")
    else:
        raw_width = _image_control(request_json, "width")
        raw_height = _image_control(request_json, "height")
    if raw_width is None and raw_height is None:
        width = height = None
    else:
        if isinstance(raw_width, bool) or not isinstance(raw_width, int) or isinstance(raw_height, bool) or not isinstance(raw_height, int):
            raise ValueError("image dimensions must be integers")
        width, height = raw_width, raw_height
    if "accept_metered_generation" in request_json:
        raw_metered = request_json.get("accept_metered_generation")
    else:
        raw_metered = _image_control(request_json, "accept_metered_generation")
    if raw_metered is not None and not isinstance(raw_metered, bool):
        raise ValueError("accept_metered_generation must be a boolean")
    return width, height, raw_metered


def _image_settings(request_json: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the server-sanitized image settings for a run.

    New image catalog requests keep the resolved selection and its controls in
    ``image_selection.settings`` (with ``generation_settings`` retained as a
    compatibility alias).  Older remote requests stored prompt/size controls
    at the top level.  The worker never merges arbitrary nested objects into a
    provider payload; this helper only returns a mapping for the explicitly
    typed settings envelope and callers pick individual known keys below.
    """

    nested = request_json.get("image_selection")
    settings: Mapping[str, Any] | None = None
    if isinstance(nested, Mapping):
        nested_settings = nested.get("settings")
        if isinstance(nested_settings, Mapping):
            settings = nested_settings
    if settings is None:
        generation_settings = request_json.get("generation_settings")
        if isinstance(generation_settings, Mapping):
            settings = generation_settings
    result = dict(settings or {})
    # Scenario requests keep the immutable scene prompt at the top-level
    # ``prompt``/``negative_prompt`` fields while the catalog controls remain
    # nested.  Promote only these typed prompt aliases so the server binder
    # cannot silently encode an empty prompt for a durable scene run.
    for key in ("prompt", "positive_prompt", "negative_prompt", "positive", "negative", "seed"):
        if key in request_json and key not in result and request_json[key] is not None:
            result[key] = request_json[key]
    result.pop("image_save", None)
    return result


def _comfy_image_settings(request_json: Mapping[str, Any]) -> dict[str, Any]:
    """Return graph-bound settings, leaving postprocess controls to worker CPU stages."""

    settings = dict(_image_settings(request_json))
    # Auto mosaic is a worker-owned postprocess switch.  Older immutable Runs
    # may still carry it inside image_selection.settings; it must never be
    # presented to an Anima graph binder as an unknown node control.
    settings.pop("auto_mosaic_enabled", None)
    settings.pop("image_save", None)
    # FLUX3 Klein refinement is a worker-owned postprocess.  Keep the
    # immutable switches in Run/manifest provenance, but never hand them to
    # the official graph binder as unknown node controls.
    settings.pop("face_refine_enabled", None)
    settings.pop("hand_refine_enabled", None)
    if settings.get("seed") is None:
        settings.pop("seed", None)
    return settings


def _comfy_image_selection(selection: Mapping[str, Any]) -> dict[str, Any]:
    """Drop worker-owned postprocess controls from the binder selection envelope."""

    result = dict(selection)
    for key in ("settings", "generation_settings"):
        nested = result.get(key)
        if isinstance(nested, Mapping) and any(
            key in nested
            for key in (
                "auto_mosaic_enabled",
                "image_save",
                "face_refine_enabled",
                "hand_refine_enabled",
            )
        ):
            result[key] = {
                name: value
                for name, value in nested.items()
                if name
                not in {
                    "auto_mosaic_enabled",
                    "image_save",
                    "face_refine_enabled",
                    "hand_refine_enabled",
                }
                and not (name == "seed" and value is None)
            }
    return result


def _image_control(request_json: Mapping[str, Any], name: str, *, default: Any = None) -> Any:
    """Read one known image control from the nested or legacy request shape."""

    # These fields have canonical top-level representations in new Run
    # snapshots. Presence, including an explicit False/None value, must win
    # over nested compatibility settings. All ordinary provider controls
    # retain the historical nested-settings precedence below.
    if name in {
        "width",
        "height",
        "size_preset_id",
        "accept_metered_generation",
    } and name in request_json:
        return request_json.get(name)
    settings = _image_settings(request_json)
    if name in settings:
        return settings.get(name)
    return request_json.get(name, default)


def _strict_image_seed(request_json: Mapping[str, Any]) -> int | None:
    raw = _image_control(request_json, "seed")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0 or raw > 2**63 - 1:
        raise ValueError("image seed must be an integer")
    return raw


def _image_selection_payload(request_json: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the immutable selection envelope, if this is a catalog run."""

    for key in ("image_selection", "semantic_image_selection"):
        value = request_json.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def _image_semantics(request_json: Mapping[str, Any]) -> ImageGenerationSemantics:
    """Validate the immutable structured image envelope at worker ingress."""

    raw = request_json.get("image_semantics")
    if raw is None:
        return ImageGenerationSemantics()
    if not isinstance(raw, Mapping):
        raise ValueError("image_semantics must be an object")
    try:
        return ImageGenerationSemantics.model_validate(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("image_semantics is invalid") from exc


def _image_save_settings(request_json: Mapping[str, Any]) -> ImageSaveSettings | None:
    raw = request_json.get("image_save")
    if raw is None:
        return None
    try:
        return normalize_image_save_settings(raw)
    except GeneratedImageSaveError as exc:
        raise ValueError("image_save settings are invalid") from exc


def _manifest_image_save_settings(manifest: Any) -> ImageSaveSettings | None:
    raw = getattr(manifest, "image_save", None)
    if raw is None and isinstance(manifest, Mapping):
        raw = manifest.get("image_save")
    if raw is None:
        return None
    try:
        return normalize_image_save_settings(raw)
    except GeneratedImageSaveError as exc:
        raise ValueError("image_save manifest settings are invalid") from exc


def _local_inpaint_asset_pair(
    request_json: Mapping[str, Any],
) -> tuple[ImageGenerationSemantics, tuple[str, str] | None]:
    """Validate the narrow semantic subset executable by local SDXL.

    The standard local graph owns exactly one source image and one mask.  Any
    generic reference, image-to-image/vibe semantic, or disabled source
    preservation is rejected before graph binding; otherwise a future worker
    change could silently ignore an attached asset while reporting success.
    """

    raw_semantics = request_json.get("image_semantics")
    # Check the exact unsupported combination before the shared semantics
    # model so a future cross-field validator cannot change this worker error
    # into a generic invalid-envelope failure.
    if isinstance(raw_semantics, Mapping) and raw_semantics.get("characters") and raw_semantics.get("inpaint") is not None:
        raise ValueError(_LOCAL_REGIONAL_INPAINT_ERROR)
    semantics = _image_semantics(request_json)
    input_asset_ids = request_json.get("input_asset_ids", ())
    if not isinstance(input_asset_ids, (list, tuple)):
        raise ValueError("local image input assets must be an array")
    actual = tuple(input_asset_ids)

    if semantics.characters and semantics.inpaint is not None:
        raise ValueError(_LOCAL_REGIONAL_INPAINT_ERROR)
    if semantics.image_to_image is not None or semantics.vibes:
        raise ValueError("local image workflow does not support these image semantics")

    inpaint = semantics.inpaint
    if inpaint is None:
        if actual:
            raise ValueError("local image workflow accepts input assets only for inpainting")
        return semantics, None
    if inpaint.add_original_image is not True:
        raise ValueError("local inpainting must preserve the original image")

    expected = (inpaint.asset_id, inpaint.mask_asset_id)
    if actual != expected:
        raise ValueError("local inpaint input assets must be exactly source then mask")
    return semantics, expected


def _remote_provider_input_asset_ids(
    *,
    manifest: ExecutionManifest,
    run: RunSnapshot,
    request_json: Mapping[str, Any],
) -> tuple[str, ...]:
    """Select only the assets that may cross a remote provider boundary.

    ``RunSnapshot.input_asset_ids`` and the execution manifest intentionally
    retain the complete lineage union (generic references plus
    Creation/Assistant source assets).  NovelAI V4.5 Precise Reference is the
    one path where that union cannot be passed wholesale: the provider would
    interpret every non-semantic asset as a paid generic reference.  The API
    therefore records a server-owned subset in the private request key above.

    The subset is accepted only for the exact V4.5 model pair and must be a
    unique subset of the durable Run inputs.  A missing key retains the
    pre-bridge trusted-worker compatibility path unless a server-owned
    Creation/Assistant pin is present, in which case lineage is kept out of
    the provider rather than guessed as a generic reference.  V5 and
    non-NovelAI providers continue using the historical full input tuple;
    V4.5 typed semantics are narrowed to their own referenced IDs.
    """

    all_asset_ids = tuple(getattr(run, "input_asset_ids", ()) or ())
    if (
        manifest.provider_id != _NOVELAI_PROVIDER_ID
        or manifest.model_id != _NOVELAI_V4_5_MODEL_ID
    ):
        return all_asset_ids

    semantics = _image_semantics(request_json)
    typed_asset_ids = set(semantics.referenced_asset_ids())
    key_present = _NOVELAI_PRECISE_REFERENCE_ASSET_IDS_KEY in request_json
    if key_present and manifest.novelai_api_model_id != _NOVELAI_V4_5_API_MODEL_ID:
        raise ValueError("NovelAI Precise Reference requires the canonical V4.5 API model")
    if not key_present:
        # Old trusted snapshots had no bridge marker.  Keep their established
        # direct-generic behavior, but never reinterpret assets attached to a
        # server-owned Creation/Assistant pin as generic references.
        if request_json.get("prompt_pin") is not None or request_json.get("creation_artifact_pin") is not None:
            return tuple(asset_id for asset_id in semantics.referenced_asset_ids() if asset_id in all_asset_ids)
        return all_asset_ids

    raw_generic = request_json.get(_NOVELAI_PRECISE_REFERENCE_ASSET_IDS_KEY)
    if not isinstance(raw_generic, (list, tuple)):
        raise ValueError("NovelAI Precise Reference asset subset is invalid")
    generic_asset_ids = tuple(raw_generic)
    if len(generic_asset_ids) > _NOVELAI_PRECISE_REFERENCE_MAX_ASSETS:
        raise ValueError("NovelAI Precise Reference asset subset is too large")
    if any(not isinstance(asset_id, str) or not _ASSET_ID_PATTERN.fullmatch(asset_id) for asset_id in generic_asset_ids):
        raise ValueError("NovelAI Precise Reference asset subset contains an invalid asset")
    if len(generic_asset_ids) != len(set(generic_asset_ids)):
        raise ValueError("NovelAI Precise Reference asset subset contains duplicates")
    if any(asset_id not in all_asset_ids for asset_id in generic_asset_ids):
        raise ValueError("NovelAI Precise Reference asset subset is outside the Run inputs")
    if typed_asset_ids.intersection(generic_asset_ids):
        raise ValueError("NovelAI Precise Reference asset subset overlaps semantic inputs")

    # An empty server-owned subset means the remaining IDs are lineage or
    # typed semantic inputs.  Preserve only the latter for the established
    # V4.5 Img2Img/Inpaint/Vibe path; pure Creation/Assistant lineage must not
    # cross the provider boundary as an accidental generic reference.
    if not generic_asset_ids and typed_asset_ids:
        return tuple(asset_id for asset_id in semantics.referenced_asset_ids() if asset_id in all_asset_ids)
    return generic_asset_ids


def _looks_like_image_provider_registry(value: Any) -> bool:
    """Identify a provider registry without importing an optional class.

    A provider itself exposes ``generate``; registries expose a resolver or a
    provider mapping.  Keeping this duck-typed avoids a hard dependency on the
    catalog workstream while making the constructor compatible with both
    ``image_provider=legacy_provider`` and ``image_provider=registry`` calls.
    """

    if value is None or callable(getattr(value, "generate", None)):
        return False
    return any(callable(getattr(value, name, None)) for name in ("resolve", "get", "resolve_provider")) or isinstance(value, Mapping)


def _browser_failure_reason(exc: BaseException, *, browser_image: bool) -> str:
    """Project one browser failure onto the transport-owned safe vocabulary."""

    if not browser_image:
        # Local/API providers use a narrow set of static safe error codes.
        # Preserve those codes so a failed Run is diagnosable without exposing
        # prompt text, filesystem paths, credentials, or provider response bodies.
        if isinstance(exc, ImageGenerationProviderError):
            candidate = str(exc)
            if candidate.startswith("qwen_image21_") and len(candidate) <= 120:
                return candidate
            if candidate == "remote image lease heartbeat failed":
                return "remote_image_lease_heartbeat_failed"
            if candidate == "remote image lease loop stopped":
                return "remote_image_lease_loop_stopped"
        return type(exc).__name__
    candidate = getattr(exc, "safe_error_code", None)
    if not isinstance(candidate, str):
        candidate = getattr(exc, "failure_code", None)
    if isinstance(candidate, str) and candidate in _BROWSER_SAFE_ERROR_CODES:
        return candidate
    # Do not put raw provider exception names/text into Run events.  The
    # transport allowlist owns the fallback code and no API credential status
    # is inferred from a browser failure.
    return "unknown_failure"


_COMFY_WORKER_DIAGNOSTIC_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,159}$")
_COMFY_WORKER_DIAGNOSTIC_STAGES = frozenset(
    {"manifest", "registry", "bind", "submit", "poll", "output", "request"}
)
_COMFY_WORKER_SAFE_REASONS = frozenset(
    {"adapter_error", "node_error", "prompt_rejected", "http_status", "invalid_response", "transport_error", "worker_failure"}
)


def _comfy_worker_diagnostic(
    exc: BaseException,
    *,
    stage: str,
    requestor_run_id: str,
) -> dict[str, Any]:
    """Project one Comfy failure into the existing worker log vocabulary."""

    raw = getattr(exc, "diagnostic", None)
    as_dict = getattr(raw, "as_dict", None)
    value = as_dict() if callable(as_dict) else {}
    if not isinstance(value, Mapping):
        value = {}

    def token(raw_value: Any, fallback: str) -> str:
        return (
            raw_value
            if isinstance(raw_value, str)
            and len(raw_value) <= 160
            and _COMFY_WORKER_DIAGNOSTIC_TOKEN.fullmatch(raw_value)
            else fallback
        )

    diagnostic_stage = value.get("stage")
    diagnostic_stage = (
        diagnostic_stage
        if isinstance(diagnostic_stage, str) and diagnostic_stage in _COMFY_WORKER_DIAGNOSTIC_STAGES
        else stage if stage in _COMFY_WORKER_DIAGNOSTIC_STAGES else "request"
    )
    status = value.get("http_status", getattr(exc, "status_code", None))
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        status = None
    projected_reason = value.get("sanitized_reason")
    if projected_reason not in _COMFY_WORKER_SAFE_REASONS:
        projected_reason = "worker_failure"
    return {
        "stage": diagnostic_stage,
        "code": token(value.get("code", getattr(exc, "code", None)), "comfy_adapter_error"),
        "error_class": token(value.get("error_class", type(exc).__name__), "ComfyAdapterError"),
        "http_status": status,
        "node_class": token(value.get("node_class"), "") or None,
        "requestor_run_id": token(value.get("requestor_run_id"), requestor_run_id),
        "sanitized_reason": projected_reason,
    }


def _log_comfy_failure(exc: BaseException, *, stage: str, requestor_run_id: str) -> None:
    """Log only the bounded Comfy diagnostic; never log raw provider text."""

    payload = _comfy_worker_diagnostic(
        exc,
        stage=stage,
        requestor_run_id=requestor_run_id,
    )
    _LOG.warning(
        "Comfy実行失敗 診断=%s",
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
    )

try:
    from generation_studio.comfy import ComfyAdapter, ComfyAdapterError, ComfyModelPatchAttestation, OutputReference, SubmittedPrompt, apply_h3_unet_name, comfy_h3_unet_name_for_model, comfy_h3_lora_name_for_adapter, comfy_h3_ultimate_upscale_certified, comfy_model_patch_attestation, inject_h3_lora
    from generation_studio.h3_execution import H3ExecutionError, H3_UPSCALE_PROFILE_V2, bind_h3_execution_graph, inject_h3_ultimate_upscale
    from generation_studio.canvas import reconcile_canvas_bindings
    from generation_studio.image_provider import (
        IMAGE_INPUT_MAX_BYTES,
        IMAGE_INPUT_TOTAL_MAX_BYTES,
        VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES,
        IMAGE_OUTPUT_MAX_BYTES,
        ImageGenerationProvider,
        ImageGenerationProviderError,
        ImageGenerationProviderRequest,
        ImageInput,
    )
    from generation_studio.image_semantics import ImageGenerationSemantics
    from generation_studio.domain import IMAGE_RUN_PURPOSES, ExecutionManifest, FencingError, GalleryItem, ImageExecutionSelection, MembershipRole, RunSnapshot, RunStatus, ScopeContext, _validate_body_repair_image_contract, opaque_id
    from generation_studio.queue import (
        CANVAS_PROMPT_DEADLINE_SECONDS,
        InMemoryRunQueue,
        Lease,
        canvas_prompt_deadline,
        is_canvas_prompt_job,
        terminalize_canvas_prompt_timeout,
    )
    from generation_studio.storage import CasStorage
    from generation_studio.generated_output_projection import (
        GeneratedOutputProjectionConfig,
        emit_backup_event,
        project_generated_output,
    )
    from generation_studio.worker_health import WorkerHeartbeatStore
    from generation_studio.video_media import (
        VideoOutputReference,
        VideoMetadataError,
        VideoProbePolicy,
        build_video_lineage,
        ingest_video_output,
        probe_video_metadata,
        video_metadata_declaration,
        video_poster_entry,
    )
    from generation_studio.minimax_h3_v2 import (
        MINIMAX_H3_V2_MODEL_ID,
        MINIMAX_H3_V2_PROVIDER_ID,
        MiniMaxH3V2InputError,
        MiniMaxH3V2Request,
        MiniMaxH3V2TaskStatus,
        MiniMaxH3V2TransportError,
        build_video_v2_request,
    )
    from generation_studio.remote_video import (
        coerce_remote_video_download,
        MiniMaxH3V2ProviderProtocol,
        output_reference_from_query,
    )
except ModuleNotFoundError:
    from generation_studio.comfy import ComfyAdapter, ComfyAdapterError, ComfyModelPatchAttestation, OutputReference, SubmittedPrompt, apply_h3_unet_name, comfy_h3_unet_name_for_model, comfy_h3_lora_name_for_adapter, comfy_h3_ultimate_upscale_certified, comfy_model_patch_attestation, inject_h3_lora
    from generation_studio.h3_execution import H3ExecutionError, H3_UPSCALE_PROFILE_V2, bind_h3_execution_graph, inject_h3_ultimate_upscale
    from generation_studio.canvas import reconcile_canvas_bindings
    from generation_studio.image_provider import (
        IMAGE_INPUT_MAX_BYTES,
        IMAGE_INPUT_TOTAL_MAX_BYTES,
        VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES,
        IMAGE_OUTPUT_MAX_BYTES,
        ImageGenerationProvider,
        ImageGenerationProviderError,
        ImageGenerationProviderRequest,
        ImageInput,
    )
    from generation_studio.image_semantics import ImageGenerationSemantics
    from generation_studio.domain import IMAGE_RUN_PURPOSES, ExecutionManifest, FencingError, GalleryItem, ImageExecutionSelection, MembershipRole, RunSnapshot, RunStatus, ScopeContext, _validate_body_repair_image_contract, opaque_id
    from generation_studio.queue import (
        CANVAS_PROMPT_DEADLINE_SECONDS,
        InMemoryRunQueue,
        Lease,
        canvas_prompt_deadline,
        is_canvas_prompt_job,
        terminalize_canvas_prompt_timeout,
    )
    from generation_studio.storage import CasStorage
    from generation_studio.generated_output_projection import (
        GeneratedOutputProjectionConfig,
        emit_backup_event,
        project_generated_output,
    )
    from generation_studio.worker_health import WorkerHeartbeatStore
    from generation_studio.video_media import (
        VideoOutputReference,
        VideoMetadataError,
        VideoProbePolicy,
        build_video_lineage,
        ingest_video_output,
        probe_video_metadata,
        video_metadata_declaration,
        video_poster_entry,
    )
    from generation_studio.minimax_h3_v2 import (
        MINIMAX_H3_V2_MODEL_ID,
        MINIMAX_H3_V2_PROVIDER_ID,
        MiniMaxH3V2InputError,
        MiniMaxH3V2Request,
        MiniMaxH3V2TaskStatus,
        MiniMaxH3V2TransportError,
        build_video_v2_request,
    )
    from generation_studio.remote_video import (
        coerce_remote_video_download,
        MiniMaxH3V2ProviderProtocol,
        output_reference_from_query,
    )

try:
    from generation_studio.body_repair import (
        ANIMA_INPAINT_PATCH_FILENAME,
        BodyRepairRunLineage,
    )
    from generation_studio.body_repair_masks import (
        feather_mask,
        validate_manual_mask,
    )
except ModuleNotFoundError:
    from generation_studio.body_repair import (
        ANIMA_INPAINT_PATCH_FILENAME,
        BodyRepairRunLineage,
    )
    from generation_studio.body_repair_masks import (
        feather_mask,
        validate_manual_mask,
    )

try:
    # Reuse the browser transport's allowlist instead of duplicating its
    # failure vocabulary in the worker.  The optional import keeps older
    # installed wheels importable; such wheels fail closed to unknown_failure
    # for browser exceptions rather than accepting arbitrary exception text.
    from generation_studio.browser_image_provider import _SAFE_FAILURE_CODES as _BROWSER_SAFE_ERROR_CODES
except ModuleNotFoundError:
    try:
        from generation_studio.browser_image_provider import _SAFE_FAILURE_CODES as _BROWSER_SAFE_ERROR_CODES
    except ModuleNotFoundError:
        _BROWSER_SAFE_ERROR_CODES = frozenset()

try:
    from generation_studio.variation_program import PromptCharacterPlacement
except (ImportError, ModuleNotFoundError):  # pragma: no cover - legacy tree
    try:
        from generation_studio.variation_program import PromptCharacterPlacement
    except (ImportError, ModuleNotFoundError):
        PromptCharacterPlacement = None  # type: ignore[assignment,misc]

# The image workflow/catalog modules are deliberately optional at import time.
# Older source-tree fixtures (and compatibility deployments that only execute
# H3/video) may not have installed the formal catalog package yet.  Resolving
# the binder lazily keeps those workers importable while still failing closed
# when a normal Comfy image run requests a catalog-backed selection.
try:  # pragma: no cover - exercised by catalog integration tests
    from generation_studio.image_workflows import bind_anima_image_graph as _bind_anima_image_graph
    from generation_studio.image_workflows import bind_flux3_klein_image_graph as _bind_flux3_klein_image_graph
    from generation_studio.image_workflows import bind_moss_image_graph as _bind_moss_image_graph
    from generation_studio.image_workflows import bind_image_execution_graph as _bind_image_execution_graph
    from generation_studio.image_workflows import bind_anima_body_repair_graph as _bind_anima_body_repair_graph
except (ImportError, ModuleNotFoundError):  # pragma: no cover - legacy tree
    try:
        from generation_studio.image_workflows import bind_anima_image_graph as _bind_anima_image_graph
        from generation_studio.image_workflows import bind_flux3_klein_image_graph as _bind_flux3_klein_image_graph
        from generation_studio.image_workflows import bind_moss_image_graph as _bind_moss_image_graph
        from generation_studio.image_workflows import bind_image_execution_graph as _bind_image_execution_graph
        from generation_studio.image_workflows import bind_anima_body_repair_graph as _bind_anima_body_repair_graph
    except (ImportError, ModuleNotFoundError):
        _bind_anima_image_graph = None
        _bind_flux3_klein_image_graph = None
        _bind_moss_image_graph = None
        _bind_image_execution_graph = None
        _bind_anima_body_repair_graph = None
try:  # Some catalog implementations expose the binder from image_catalog.
    if _bind_image_execution_graph is None:
        from generation_studio.image_catalog import bind_image_execution_graph as _bind_image_execution_graph
except (ImportError, ModuleNotFoundError):
    try:
        if _bind_image_execution_graph is None:
            from generation_studio.image_catalog import bind_image_execution_graph as _bind_image_execution_graph
    except (ImportError, ModuleNotFoundError):
        pass
try:
    if _bind_flux3_klein_image_graph is None:
        from generation_studio.image_workflows import bind_flux3_klein_image_graph as _bind_flux3_klein_image_graph
except (ImportError, ModuleNotFoundError):
    try:
        if _bind_flux3_klein_image_graph is None:
            from generation_studio.image_catalog import bind_flux3_klein_image_graph as _bind_flux3_klein_image_graph
    except (ImportError, ModuleNotFoundError):
        pass
try:
    if _bind_moss_image_graph is None:
        from generation_studio.image_workflows import bind_moss_image_graph as _bind_moss_image_graph
except (ImportError, ModuleNotFoundError):
    try:
        if _bind_moss_image_graph is None:
            from generation_studio.image_workflows import bind_moss_image_graph as _bind_moss_image_graph
    except (ImportError, ModuleNotFoundError):
        pass
try:
    if _bind_anima_body_repair_graph is None:
        from generation_studio.image_workflows import bind_anima_body_repair_graph as _bind_anima_body_repair_graph
except (ImportError, ModuleNotFoundError):
    try:
        if _bind_anima_body_repair_graph is None:
            from generation_studio.image_workflows import bind_anima_body_repair_graph as _bind_anima_body_repair_graph
    except (ImportError, ModuleNotFoundError):
        pass
try:
    if _bind_anima_image_graph is None:
        from generation_studio.image_workflows import bind_anima_image_graph as _bind_anima_image_graph
except (ImportError, ModuleNotFoundError):
    try:
        if _bind_anima_image_graph is None:
            from generation_studio.image_workflows import bind_anima_image_graph as _bind_anima_image_graph
    except (ImportError, ModuleNotFoundError):
        pass


def _video_audio_probe_required(declared: Mapping[str, Any]) -> bool:
    """Return whether history leaves audio presence/facts unresolved.

    ``probe_video_metadata`` defaults an absent ``has_audio`` field to false.
    That default is safe only when the provider explicitly declared a
    video-only output.  A missing field or a positive claim without its typed
    audio object therefore requires an authoritative worker-side ffprobe.
    """

    if "has_audio" not in declared:
        return not isinstance(declared.get("audio"), Mapping)
    has_audio = declared.get("has_audio")
    if has_audio is True and not isinstance(declared.get("audio"), Mapping):
        return True
    return has_audio is not True and has_audio is not False


# ``remote_video`` is intentionally a closed worker-owned runtime.  These
# aliases are the only pair that may be resolved by the production worker;
# the wire request continues to use ``MiniMax-H3`` (see minimax_h3_v2.py).
_MINIMAX_REMOTE_VIDEO_RUNTIME = "minimax_api_v2"
_MINIMAX_REMOTE_VIDEO_PROVIDER = MINIMAX_H3_V2_PROVIDER_ID
_MINIMAX_REMOTE_VIDEO_MODEL = MINIMAX_H3_V2_MODEL_ID


def _remote_video_request_mapping(request_json: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the server-sanitized MiniMax request envelope, if present.

    The API may persist the envelope under either of the migration aliases
    below.  We never accept a raw provider response or arbitrary nested object
    here; callers validate it through ``MiniMaxH3V2Request`` immediately after
    selecting the envelope.
    """

    for key in ("minimax_v2_request", "minimax_h3_v2_request", "remote_video_request"):
        value = request_json.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def _remote_video_input_roles(request_json: Mapping[str, Any]) -> dict[str, str]:
    """Read the server-owned role map for scoped remote-video assets."""

    value: Any = None
    for key in ("remote_video_input_roles", "minimax_v2_input_roles", "video_input_roles", "input_roles"):
        if key in request_json:
            value = request_json.get(key)
            break
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("remote video input roles must be an object")
    result: dict[str, str] = {}
    for asset_id, role in value.items():
        if not isinstance(asset_id, str) or not isinstance(role, str):
            raise ValueError("remote video input role is invalid")
        if role not in {"first_frame", "last_frame", "reference_image", "reference_video", "reference_audio"}:
            raise ValueError("remote video input role is invalid")
        result[asset_id] = role
    return result


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    poll_seconds: float = 0.25
    # Real portable ComfyUI can spend several minutes loading a checkpoint or
    # running a high-resolution GPU graph before /history reports completion.
    # Keep a bounded but practical production window; tests can still inject a
    # shorter value explicitly.
    max_poll_seconds: float = 1800.0
    max_poll_attempts: int = 7200
    graph: dict[str, Any] | None = None
    output_kind: str = "image"
    max_output_bytes: int = 2 * 1024 * 1024 * 1024
    video_probe: Callable[[bytes, Mapping[str, Any], VideoOutputReference], Any | Awaitable[Any]] | None = None
    video_probe_policy: VideoProbePolicy = VideoProbePolicy()
    video_orphan_cleanup: Callable[[tuple[Any, ...]], Any | Awaitable[Any]] | None = None
    orphan_retention_seconds: float = 7 * 24 * 60 * 60
    storage_reconcile_seconds: float = 300.0
    worker_heartbeat_seconds: float = 15.0
    # Canvas Agent PromptJobs have one server-owned end-to-end budget.  It
    # includes managed runtime startup and provider wait; ordinary image/video
    # runs keep their existing independent bounds.
    canvas_prompt_deadline_seconds: float = CANVAS_PROMPT_DEADLINE_SECONDS
    # Optional non-canonical media export for IIB and the existing
    # BackupOrchestrator event adapter. CAS/Asset/OutputVersion remain
    # authoritative even when this projection is unavailable.
    generated_output_projection: GeneratedOutputProjectionConfig | None = None
    # Optional worker-owned detector/Edit bridge for Klein face/hand refine.
    # The switches stay in the immutable Run request; absent callbacks are a
    # bounded unavailable capability and never trigger a guessed detector.
    flux3_klein_detector: Flux3KleinDetector | None = None
    flux3_klein_edit_callback: Flux3KleinEditCallback | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id or len(self.worker_id) > 64:
            raise ValueError("worker_id must be a non-empty identifier of at most 64 characters")
        if self.output_kind not in {"image", "video"}:
            raise ValueError("worker output_kind must be image or video")
        if self.max_output_bytes <= 0:
            raise ValueError("worker output cap must be positive")
        if self.orphan_retention_seconds < 0 or self.storage_reconcile_seconds <= 0 or self.worker_heartbeat_seconds <= 0:
            raise ValueError("worker maintenance bounds are invalid")
        try:
            numeric_canvas_deadline = float(self.canvas_prompt_deadline_seconds)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Canvas PromptJob deadline must be within the server-owned budget") from exc
        if (
            isinstance(self.canvas_prompt_deadline_seconds, bool)
            or not isinstance(self.canvas_prompt_deadline_seconds, (int, float))
            or not math.isfinite(numeric_canvas_deadline)
            or numeric_canvas_deadline <= 0
            or numeric_canvas_deadline > CANVAS_PROMPT_DEADLINE_SECONDS
        ):
            raise ValueError("Canvas PromptJob deadline must be within the server-owned budget")


def _variation_lineage(
    request_json: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Validate and canonicalize the server-owned Variation lineage.

    Variation submit stores this projection in the immutable run request.  It
    is deliberately parsed at the worker boundary as well: a restart must not
    trust a hand-edited request row, and a malformed lineage must quarantine
    the run before any provider/Comfy work starts.  ``None`` denotes an
    ordinary non-Variation image run.
    """

    value = request_json.get("variation_lineage")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("variation lineage must be an object")
    if value.get("schema_version") != "2.0":
        raise ValueError("variation program lineage schema version is invalid")
    from generation_studio.variation_style import validate_style_execution

    lineage = _variation_program_lineage(value)
    # Styleの型だけでなく、保存済み実入力のSeed・checksum・memberも照合する。
    validate_style_execution(request_json, lineage)
    return lineage


def _v2_projection_model(raw: Any, model: Any, field: str) -> dict[str, Any]:
    """Validate one server-owned typed projection without preserving extras."""

    if model is None:
        raise ValueError(f"variation program lineage {field} validator is unavailable")
    try:
        return model.model_validate(raw).model_dump(mode="json")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"variation program lineage {field} is invalid") from exc


def _variation_program_lineage(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the server-owned V2 Prompt Program lineage envelope."""

    def opaque(value: Any, prefix: str, field: str) -> str:
        # The server-provisioned default Prompt Schema intentionally uses the
        # human-readable stable id ``vps_default`` (seven suffix characters),
        # while generated opaque IDs retain the historical 8-character lower
        # bound.  Admit that one canonical identity without widening the
        # general ID grammar.
        if not isinstance(value, str) or not ((prefix == "vps_" and value == "vps_default") or re.fullmatch(rf"{re.escape(prefix)}[A-Za-z0-9_-]{{8,160}}", value)):
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def checksum(value: Any, field: str, *, optional: bool = False) -> str | None:
        if value is None and optional:
            return None
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def identifier(value: Any, field: str, *, allow_empty: bool = False) -> str:
        """Validate one opaque domain identity without requiring a prefix."""

        if not isinstance(value, str) or len(value) > 176 or (not allow_empty and not value):
            raise ValueError(f"variation program lineage {field} is invalid")
        if value and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,175}", value):
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def namespace_path(value: Any, field: str, *, allow_empty: bool = False) -> str:
        if not isinstance(value, str) or len(value) > 512 or (not allow_empty and not value):
            raise ValueError(f"variation program lineage {field} is invalid")
        if value and (
            "\\" in value
            or value.startswith("/")
            or "//" in value
            or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*", value)
        ):
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def frame_id(value: Any, field: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,159}", value):
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def bounded_text(value: Any, field: str, *, maximum: int, allow_empty: bool = True) -> str:
        if not isinstance(value, str) or len(value) > maximum or any(ord(char) < 32 for char in value):
            raise ValueError(f"variation program lineage {field} is invalid")
        if not allow_empty and not value.strip():
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def bounded_int(value: Any, field: str, *, minimum: int, maximum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def bounded_float(value: Any, field: str, *, minimum: float, maximum: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"variation program lineage {field} is invalid")
        value = float(value)
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def renderer_target(value: Any, field: str) -> str:
        if value not in {"plain", "stable_diffusion", "novelai"}:
            raise ValueError(f"variation program lineage {field} is invalid")
        return str(value)

    def renderer_version(value: Any, field: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", value):
            raise ValueError(f"variation program lineage {field} is invalid")
        return value

    def safe_center(value: Any, field: str) -> dict[str, float]:
        if not isinstance(value, Mapping) or set(value) != {"x", "y"}:
            raise ValueError(f"variation program lineage {field} is invalid")
        return {
            "x": bounded_float(value.get("x"), f"{field}.x", minimum=0.0, maximum=1.0),
            "y": bounded_float(value.get("y"), f"{field}.y", minimum=0.0, maximum=1.0),
        }

    def safe_region(value: Any, field: str) -> dict[str, float] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {"x", "y", "width", "height"}:
            raise ValueError(f"variation program lineage {field} is invalid")
        result = {
            "x": bounded_float(value.get("x"), f"{field}.x", minimum=0.0, maximum=1.0),
            "y": bounded_float(value.get("y"), f"{field}.y", minimum=0.0, maximum=1.0),
            "width": bounded_float(value.get("width"), f"{field}.width", minimum=0.000001, maximum=1.0),
            "height": bounded_float(value.get("height"), f"{field}.height", minimum=0.000001, maximum=1.0),
        }
        if result["x"] + result["width"] > 1.0 or result["y"] + result["height"] > 1.0:
            raise ValueError(f"variation program lineage {field} is invalid")
        return result

    def safe_placement(value: Any, field: str) -> dict[str, Any] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {"center", "region"}:
            raise ValueError(f"variation program lineage {field} is invalid")
        region = safe_region(value.get("region"), f"{field}.region")
        return {"center": safe_center(value.get("center"), f"{field}.center"), "region": region}

    def safe_atom(value: Any, field: str) -> dict[str, Any]:
        allowed = {
            "atom_key", "text", "category", "weight", "channel", "component_id",
            "component_revision_id", "component_checksum", "stage_id", "slot_index",
            "frame_index", "rule_id", "labels", "suppressed", "literal_tag",
        }
        if not isinstance(value, Mapping) or set(value) - allowed:
            raise ValueError(f"variation program lineage {field} contains private data")
        atom_key = bounded_text(value.get("atom_key"), f"{field}.atom_key", maximum=256, allow_empty=False)
        text = bounded_text(value.get("text"), f"{field}.text", maximum=32_000, allow_empty=False)
        category = bounded_text(value.get("category"), f"{field}.category", maximum=80, allow_empty=False)
        weight = bounded_float(value.get("weight", 1.0), f"{field}.weight", minimum=-10.0, maximum=10.0)
        if weight == 0:
            raise ValueError(f"variation program lineage {field}.weight is invalid")
        channel = value.get("channel", "positive")
        if channel not in {"positive", "negative"}:
            raise ValueError(f"variation program lineage {field}.channel is invalid")
        component_id = value.get("component_id", "")
        if component_id and not re.fullmatch(r"vpc_[A-Za-z0-9_-]{8,160}", str(component_id)):
            raise ValueError(f"variation program lineage {field}.component_id is invalid")
        component_revision_id = value.get("component_revision_id", "")
        if component_revision_id and not re.fullmatch(r"vpcr_[A-Za-z0-9_-]{8,160}", str(component_revision_id)):
            raise ValueError(f"variation program lineage {field}.component_revision_id is invalid")
        component_checksum = value.get("component_checksum", "")
        if component_checksum:
            component_checksum = checksum(component_checksum, f"{field}.component_checksum")
        stage_id = bounded_text(value.get("stage_id", ""), f"{field}.stage_id", maximum=80)
        slot_index = value.get("slot_index")
        if slot_index is not None:
            slot_index = bounded_int(slot_index, f"{field}.slot_index", minimum=0, maximum=7)
        frame_index = value.get("frame_index")
        if frame_index is not None:
            frame_index = bounded_int(frame_index, f"{field}.frame_index", minimum=0, maximum=63)
        rule_id = bounded_text(value.get("rule_id", ""), f"{field}.rule_id", maximum=160)
        labels = value.get("labels", ())
        if not isinstance(labels, (list, tuple)) or len(labels) > 128:
            raise ValueError(f"variation program lineage {field}.labels is invalid")
        safe_labels = [bounded_text(item, f"{field}.labels", maximum=160, allow_empty=False) for item in labels]
        if len(safe_labels) != len(set(safe_labels)):
            raise ValueError(f"variation program lineage {field}.labels is invalid")
        suppressed = value.get("suppressed", False)
        if not isinstance(suppressed, bool):
            raise ValueError(f"variation program lineage {field}.suppressed is invalid")
        literal_tag = value.get("literal_tag")
        if "literal_tag" in value and not isinstance(literal_tag, bool):
            raise ValueError(f"variation program lineage {field}.literal_tag is invalid")
        return {
            "atom_key": atom_key,
            "text": text,
            "category": category,
            "weight": weight,
            **({"literal_tag": literal_tag} if "literal_tag" in value else {}),
            "channel": channel,
            "component_id": component_id,
            "component_revision_id": component_revision_id,
            "component_checksum": component_checksum,
            "stage_id": stage_id,
            "slot_index": slot_index,
            "frame_index": frame_index,
            "rule_id": rule_id,
            "labels": safe_labels,
            "suppressed": suppressed,
        }

    def safe_section(value: Any, field: str, *, scope: str, slot_index: int | None) -> dict[str, Any]:
        allowed = {
            "scope", "slot_index", "placement", "renderer_target", "renderer_version",
            "positive_atoms", "negative_atoms", "positive_prompt", "negative_prompt",
        }
        if not isinstance(value, Mapping) or set(value) - allowed:
            raise ValueError(f"variation program lineage {field} contains private data")
        if value.get("scope") != scope or value.get("slot_index") != slot_index:
            raise ValueError(f"variation program lineage {field} scope is invalid")
        placement = value.get("placement")
        if scope == "common" and placement is not None:
            raise ValueError(f"variation program lineage {field}.placement is invalid")
        positive_atoms = value.get("positive_atoms", ())
        negative_atoms = value.get("negative_atoms", ())
        if not isinstance(positive_atoms, (list, tuple)) or len(positive_atoms) > 4096:
            raise ValueError(f"variation program lineage {field}.positive_atoms is invalid")
        if not isinstance(negative_atoms, (list, tuple)) or len(negative_atoms) > 4096:
            raise ValueError(f"variation program lineage {field}.negative_atoms is invalid")
        positive_prompt = bounded_text(value.get("positive_prompt", ""), f"{field}.positive_prompt", maximum=32_000)
        negative_prompt = bounded_text(value.get("negative_prompt", ""), f"{field}.negative_prompt", maximum=32_000)
        return {
            "scope": scope,
            "slot_index": slot_index,
            "placement": safe_placement(placement, f"{field}.placement"),
            "renderer_target": renderer_target(value.get("renderer_target", "plain"), f"{field}.renderer_target"),
            "renderer_version": renderer_version(value.get("renderer_version", "typed-prompt-v1"), f"{field}.renderer_version"),
            "positive_atoms": [safe_atom(item, f"{field}.positive_atoms[{index}]") for index, item in enumerate(positive_atoms)],
            "negative_atoms": [safe_atom(item, f"{field}.negative_atoms[{index}]") for index, item in enumerate(negative_atoms)],
            **({"positive_prompt": positive_prompt} if "positive_prompt" in value else {}),
            **({"negative_prompt": negative_prompt} if "negative_prompt" in value else {}),
        }

    def safe_structured(value: Any, field: str) -> dict[str, Any]:
        allowed = {"common", "slots", "renderer_target", "renderer_version"}
            # Direct Compose combinations may intentionally carry no Character
            # sections; non-empty envelopes remain strictly typed below.
        if value in (None, {}):
            return {}
        if not isinstance(value, Mapping) or set(value) - allowed:
            raise ValueError(f"variation program lineage {field} contains private data")
        slots = value.get("slots", ())
        if not isinstance(slots, (list, tuple)) or len(slots) > 8:
            raise ValueError(f"variation program lineage {field}.slots is invalid")
        safe_slots: list[dict[str, Any]] = []
        for index, slot in enumerate(slots):
            safe_slots.append(safe_section(slot, f"{field}.slots[{index}]", scope="slot", slot_index=index))
        common = safe_section(value.get("common"), f"{field}.common", scope="common", slot_index=None)
        return {
            "common": common,
            "slots": safe_slots,
            "renderer_target": renderer_target(value.get("renderer_target", "plain"), f"{field}.renderer_target"),
            "renderer_version": renderer_version(value.get("renderer_version", "typed-prompt-v1"), f"{field}.renderer_version"),
        }

    def safe_rule_traces(value: Any, field: str) -> list[dict[str, Any]]:
        if not isinstance(value, (list, tuple)) or len(value) > 2048:
            raise ValueError(f"variation program lineage {field} is invalid")
        result: list[dict[str, Any]] = []
        allowed = {"rule_id", "scope", "reason", "priority", "slot_index", "action", "atom_keys", "condition_labels"}
        for index, raw in enumerate(value):
            if not isinstance(raw, Mapping) or set(raw) - allowed:
                raise ValueError(f"variation program lineage {field}[{index}] contains private data")
            slot_index = raw.get("slot_index")
            if slot_index is not None:
                slot_index = bounded_int(slot_index, f"{field}[{index}].slot_index", minimum=-1, maximum=7)
            action = raw.get("action", "match")
            if action not in {"add", "suppress", "add_and_suppress", "match"}:
                raise ValueError(f"variation program lineage {field}[{index}].action is invalid")
            atom_keys = raw.get("atom_keys", ())
            condition_labels = raw.get("condition_labels", ())
            if not isinstance(atom_keys, (list, tuple)) or len(atom_keys) > 512:
                raise ValueError(f"variation program lineage {field}[{index}].atom_keys is invalid")
            if not isinstance(condition_labels, (list, tuple)) or len(condition_labels) > 512:
                raise ValueError(f"variation program lineage {field}[{index}].condition_labels is invalid")
            result.append({
                "rule_id": bounded_text(raw.get("rule_id"), f"{field}[{index}].rule_id", maximum=160, allow_empty=False),
                "scope": bounded_text(raw.get("scope"), f"{field}[{index}].scope", maximum=32, allow_empty=False),
                "reason": bounded_text(raw.get("reason", ""), f"{field}[{index}].reason", maximum=500),
                "priority": bounded_int(raw.get("priority", 0), f"{field}[{index}].priority", minimum=-10000, maximum=10000),
                "slot_index": slot_index,
                "action": action,
                "atom_keys": [bounded_text(item, f"{field}[{index}].atom_keys", maximum=256, allow_empty=False) for item in atom_keys],
                "condition_labels": [bounded_text(item, f"{field}[{index}].condition_labels", maximum=160, allow_empty=False) for item in condition_labels],
            })
        return result

    def safe_visibility_traces(value: Any, field: str) -> list[dict[str, Any]]:
        if not isinstance(value, (list, tuple)) or len(value) > 4096:
            raise ValueError(f"variation program lineage {field} is invalid")
        allowed = {"slot_index", "atom_key", "suppressed", "reason", "rule_id", "priority"}
        result: list[dict[str, Any]] = []
        for index, raw in enumerate(value):
            if not isinstance(raw, Mapping) or set(raw) - allowed:
                raise ValueError(f"variation program lineage {field}[{index}] contains private data")
            suppressed = raw.get("suppressed")
            if not isinstance(suppressed, bool):
                raise ValueError(f"variation program lineage {field}[{index}].suppressed is invalid")
            result.append({
                "slot_index": bounded_int(raw.get("slot_index"), f"{field}[{index}].slot_index", minimum=-1, maximum=7),
                "atom_key": bounded_text(raw.get("atom_key"), f"{field}[{index}].atom_key", maximum=256, allow_empty=False),
                "suppressed": suppressed,
                "reason": bounded_text(raw.get("reason"), f"{field}[{index}].reason", maximum=500),
                "rule_id": bounded_text(raw.get("rule_id", ""), f"{field}[{index}].rule_id", maximum=160),
                "priority": bounded_int(raw.get("priority", 0), f"{field}[{index}].priority", minimum=-10000, maximum=10000),
            })
        return result

    def safe_backtracking_traces(value: Any, field: str) -> list[dict[str, Any]]:
        if not isinstance(value, (list, tuple)) or len(value) > 4096:
            raise ValueError(f"variation program lineage {field} is invalid")
        allowed = {"stage_id", "slot_index", "attempt", "component_revision_id", "reason", "locked"}
        result: list[dict[str, Any]] = []
        for index, raw in enumerate(value):
            if not isinstance(raw, Mapping) or set(raw) - allowed:
                raise ValueError(f"variation program lineage {field}[{index}] contains private data")
            slot_index = raw.get("slot_index")
            if slot_index is not None:
                slot_index = bounded_int(slot_index, f"{field}[{index}].slot_index", minimum=0, maximum=7)
            component_revision_id = raw.get("component_revision_id", "")
            if component_revision_id and not re.fullmatch(r"vpcr_[A-Za-z0-9_-]{8,160}", str(component_revision_id)):
                raise ValueError(f"variation program lineage {field}[{index}].component_revision_id is invalid")
            locked = raw.get("locked", False)
            if not isinstance(locked, bool):
                raise ValueError(f"variation program lineage {field}[{index}].locked is invalid")
            result.append({
                "stage_id": bounded_text(raw.get("stage_id"), f"{field}[{index}].stage_id", maximum=80, allow_empty=False),
                "slot_index": slot_index,
                "attempt": bounded_int(raw.get("attempt"), f"{field}[{index}].attempt", minimum=1, maximum=50000),
                "component_revision_id": component_revision_id,
                "reason": bounded_text(raw.get("reason"), f"{field}[{index}].reason", maximum=500),
                "locked": locked,
            })
        return result

    def safe_component_pins(value: Any, field: str) -> list[dict[str, Any]]:
        if not isinstance(value, (list, tuple)) or len(value) > 128:
            raise ValueError(f"variation program lineage {field} is invalid")
        # This is the exact JSON projection of PromptProgramMember used by
        # ``CompiledPromptProgramPlan.shared_revision_pins`` and
        # ``CompiledPromptFrame.shared_revision_pins``. Keep it closed so raw
        # template nodes, graph IDs, and filesystem paths cannot cross the
        # worker boundary.
        allowed = {
            "role_id", "slot_index", "component_id", "component_revision_id",
            "component_checksum", "namespace_path", "stage_id",
            "locked", "score", "selection_mode", "label",
        }
        result: list[dict[str, Any]] = []
        for index, raw in enumerate(value):
            if not isinstance(raw, Mapping) or set(raw) - allowed:
                raise ValueError(f"variation program lineage {field}[{index}] contains private data")
            slot_index = raw.get("slot_index")
            if slot_index is not None:
                slot_index = bounded_int(slot_index, f"{field}[{index}].slot_index", minimum=0, maximum=7)
            component_id = raw.get("component_id")
            component_revision_id = raw.get("component_revision_id")
            if not isinstance(component_id, str) or not re.fullmatch(r"vpc_[A-Za-z0-9_-]{8,160}", component_id):
                raise ValueError(f"variation program lineage {field}[{index}].component_id is invalid")
            if not isinstance(component_revision_id, str) or not re.fullmatch(r"vpcr_[A-Za-z0-9_-]{8,160}", component_revision_id):
                raise ValueError(f"variation program lineage {field}[{index}].component_revision_id is invalid")
            role_id = bounded_text(raw.get("role_id"), f"{field}[{index}].role_id", maximum=64, allow_empty=False)
            if not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", role_id):
                raise ValueError(f"variation program lineage {field}[{index}].role_id is invalid")
            stage_id = raw.get("stage_id")
            if stage_id is not None and (not isinstance(stage_id, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,79}", stage_id)):
                raise ValueError(f"variation program lineage {field}[{index}].stage_id is invalid")
            if "selection_mode" in raw and raw["selection_mode"] not in {"random", "fixed", "off"}:
                raise ValueError(f"variation program lineage {field}[{index}].selection_mode is invalid")
            if "label" in raw and (not isinstance(raw["label"], str) or not raw["label"].strip() or len(raw["label"]) > 160 or any(ord(char) < 32 for char in raw["label"])):
                raise ValueError(f"variation program lineage {field}[{index}].label is invalid")
            namespace_value = None
            if raw.get("namespace_path") is not None:
                namespace_value = namespace_path(raw.get("namespace_path"), f"{field}[{index}].namespace_path")
            locked = raw.get("locked", False)
            if not isinstance(locked, bool):
                raise ValueError(f"variation program lineage {field}[{index}].locked is invalid")
            score = bounded_float(raw.get("score", 0.0), f"{field}[{index}].score", minimum=-1_000_000_000.0, maximum=1_000_000_000.0)
            component_checksum = raw.get("component_checksum")
            if component_checksum is None:
                raise ValueError(f"variation program lineage {field}[{index}].component_checksum is invalid")
            resolved_checksum = checksum(component_checksum, f"{field}[{index}].component_checksum")
            result_item = {
                "role_id": role_id,
                "slot_index": slot_index,
                "component_id": component_id,
                "component_revision_id": component_revision_id,
                "component_checksum": resolved_checksum,
                "locked": locked,
                "score": score,
            }
            if stage_id is not None:
                result_item["stage_id"] = stage_id
            if namespace_value is not None:
                result_item["namespace_path"] = namespace_value
            if "label" in raw:
                result_item["label"] = raw["label"]
            if "selection_mode" in raw:
                result_item["selection_mode"] = raw["selection_mode"]
            result.append(result_item)
        return result

    allowed_top = {
        "schema_version", "preview_id", "combination_id", "parent_preview_id",
        "source_combination_id", "program_id", "program_revision_id", "program_checksum",
        "prompt_schema_id", "prompt_schema_revision_id", "prompt_schema_checksum", "compiler_version",
        "master_seed", "sample_seed", "party_size", "pose_frame_index",
        "pose_frame_id", "pose_frame_checksum", "placements", "renderer_target", "renderer_version",
        "structured_prompt", "rule_traces", "visibility_traces", "backtracking_traces",
        "pose_frame_count", "frames", "shared_revision_pins",
        "combination_checksum", "compiled_plan_checksum", "trace_checksum", "ordinal", "members", "pinned_fragments",
        "style_comparison",
    }
    if set(value) - allowed_top:
        raise ValueError("variation program lineage contains private or unknown fields")
    version = value.get("schema_version")
    if version != "2.0":
        raise ValueError("variation program lineage schema version is invalid")
    preview_id = opaque(value.get("preview_id"), "vpre_", "preview_id")
    combination_id = opaque(value.get("combination_id"), "vcom_", "combination_id")
    program_id = opaque(value.get("program_id"), "vpg_", "program_id")
    program_revision_id = opaque(value.get("program_revision_id"), "vpgr_", "program_revision_id")
    prompt_schema_id = opaque(value.get("prompt_schema_id"), "vps_", "prompt_schema_id")
    schema_revision_id = opaque(value.get("prompt_schema_revision_id"), "vpsr_", "prompt_schema_revision_id")
    parent_preview_id = value.get("parent_preview_id")
    if parent_preview_id is not None:
        parent_preview_id = opaque(parent_preview_id, "vpre_", "parent_preview_id")
    sample_seed = value.get("sample_seed")
    if isinstance(sample_seed, bool) or not isinstance(sample_seed, int) or sample_seed < 0 or sample_seed > 2**63 - 1:
        raise ValueError("variation program lineage sample_seed is invalid")
    master_seed = value.get("master_seed")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0 or master_seed > 2**63 - 1:
        raise ValueError("variation program lineage master_seed is invalid")
    party_size = value.get("party_size")
    if isinstance(party_size, bool) or not isinstance(party_size, int) or not 1 <= party_size <= 8:
        raise ValueError("variation program lineage party_size is invalid")
    pose_frame_index = value.get("pose_frame_index")
    if pose_frame_index is not None and (isinstance(pose_frame_index, bool) or not isinstance(pose_frame_index, int) or not 0 <= pose_frame_index <= 63):
        raise ValueError("variation program lineage pose_frame_index is invalid")
    pose_frame_id = value.get("pose_frame_id")
    if pose_frame_id is not None:
        pose_frame_id = frame_id(pose_frame_id, "pose_frame_id")
    pose_frame_checksum = value.get("pose_frame_checksum")
    if pose_frame_checksum is not None:
        pose_frame_checksum = checksum(pose_frame_checksum, "pose_frame_checksum")
    source_combination_id = value.get("source_combination_id")
    if source_combination_id is not None:
        source_combination_id = opaque(source_combination_id, "vcom_", "source_combination_id")
    if value.get("compiler_version") != "prompt-program-v2":
        raise ValueError("variation program lineage compiler_version is invalid")
    ordinal = value.get("ordinal")
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError("variation program lineage ordinal is invalid")
    members = value.get("members", ())
    if not isinstance(members, (list, tuple)) or len(members) > 128:
        raise ValueError("variation program lineage members are invalid")
    safe_members: list[dict[str, Any]] = []
    for member in members:
        if not isinstance(member, Mapping):
            raise ValueError("variation program lineage member is invalid")
        allowed = {"stage_id", "role_id", "slot_index", "component_id", "component_revision_id", "component_checksum", "namespace_path", "label", "selection_mode", "score"}
        if set(member) - allowed:
            raise ValueError("variation program lineage member contains private data")
        stage_id = member.get("stage_id")
        role_id = member.get("role_id")
        if not isinstance(stage_id, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,79}", stage_id):
            raise ValueError("variation program lineage member stage_id is invalid")
        if not isinstance(role_id, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", role_id):
            raise ValueError("variation program lineage member role_id is invalid")
        slot_index = member.get("slot_index")
        if slot_index is not None and (isinstance(slot_index, bool) or not isinstance(slot_index, int) or not 0 <= slot_index <= 7):
            raise ValueError("variation program lineage member slot_index is invalid")
        path = namespace_path(member.get("namespace_path"), "variation program lineage member namespace_path")
        label = member.get("label", "")
        if not isinstance(label, str) or not label.strip() or len(label) > 160 or any(ord(char) < 32 for char in label):
            raise ValueError("variation program lineage member label is invalid")
        selection_mode = member.get("selection_mode", "random")
        if selection_mode not in {"random", "fixed"}:
            raise ValueError("variation program lineage member selection_mode is invalid")
        score = member.get("score", {})
        if isinstance(score, Mapping):
            if set(score):
                raise ValueError("variation program lineage member score is invalid")
            safe_score: float | dict[str, Any] = {}
        else:
            safe_score = bounded_float(score, "variation program lineage member score", minimum=-1_000_000_000.0, maximum=1_000_000_000.0)
        safe_members.append(
            {
                "stage_id": stage_id,
                "role_id": role_id,
                "slot_index": slot_index,
                "component_id": opaque(member.get("component_id"), "vpc_", "component_id"),
                "component_revision_id": opaque(member.get("component_revision_id"), "vpcr_", "component_revision_id"),
                "component_checksum": checksum(member.get("component_checksum"), "component_checksum"),
                "namespace_path": path,
                "label": label,
                "selection_mode": selection_mode,
                "score": safe_score,
            }
        )
    pinned_fragments = value.get("pinned_fragments", ())
    if not isinstance(pinned_fragments, (list, tuple)) or len(pinned_fragments) > 256:
        raise ValueError("variation program lineage pinned fragments are invalid")
    safe_fragments: list[dict[str, Any]] = []
    for fragment in pinned_fragments:
        if not isinstance(fragment, Mapping) or set(fragment) - {"namespace_path", "component_id", "component_revision_id", "checksum", "revision", "selection_order"}:
            raise ValueError("variation program lineage pinned fragment is invalid")
        path = namespace_path(fragment.get("namespace_path"), "variation program lineage pinned fragment path")
        revision = fragment.get("revision")
        if revision is not None and (isinstance(revision, bool) or not isinstance(revision, int) or revision < 1):
            raise ValueError("variation program lineage pinned fragment revision is invalid")
        selection_order = fragment.get("selection_order")
        if selection_order is not None and (isinstance(selection_order, bool) or not isinstance(selection_order, int) or not 0 <= selection_order <= 255):
            raise ValueError("variation program lineage pinned fragment selection order is invalid")
        safe_fragments.append({
            "namespace_path": path,
            "component_id": opaque(fragment.get("component_id"), "vpc_", "fragment component_id"),
            "component_revision_id": opaque(fragment.get("component_revision_id"), "vpcr_", "fragment revision_id"),
            "checksum": checksum(fragment.get("checksum"), "fragment checksum"),
            **({"revision": revision} if revision is not None else {}),
            **({"selection_order": selection_order} if selection_order is not None else {}),
        })
    placements = value.get("placements", ())
    if not isinstance(placements, (list, tuple)) or len(placements) > 8:
        raise ValueError("variation program lineage placements are invalid")
    safe_placements = [safe_placement(item, f"placements[{index}]") for index, item in enumerate(placements)]
    structured_prompt = value.get("structured_prompt")
    safe_structured_prompt = safe_structured(structured_prompt, "structured_prompt") if structured_prompt is not None else None
    rule_traces = safe_rule_traces(value.get("rule_traces", ()), "rule_traces")
    visibility_traces = safe_visibility_traces(value.get("visibility_traces", ()), "visibility_traces")
    backtracking_traces = safe_backtracking_traces(value.get("backtracking_traces", ()), "backtracking_traces")
    shared_revision_pins = safe_component_pins(value.get("shared_revision_pins", ()), "shared_revision_pins")
    frames = value.get("frames", ())
    if not isinstance(frames, (list, tuple)) or len(frames) > 64:
        raise ValueError("variation program lineage frames are invalid")
    safe_frames: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise ValueError("variation program lineage frame is invalid")
        # The closed projection below validates the complete canonical
        # producer shape. Sequence/Storyboard compatibility projections are
        # intentionally kept inside the domain model and never cross this
        # worker boundary.
        allowed_frame = {
            "frame_index", "source_order", "frame_id", "pose_frame_checksum",
            "structured", "placements",
            "common_positive_atoms", "common_negative_atoms",
            "positive_atoms", "negative_atoms", "common_positive_prompt", "common_negative_prompt",
            "positive_prompt", "negative_prompt", "common_prompt", "slot_prompts",
            "slot_negative_prompts", "flat_positive_prompt", "flat_negative_prompt", "slot_overrides",
            "shared_revision_pins", "fired_rules", "visibility_traces", "backtracking_traces",
        }
        if set(frame) - allowed_frame:
            raise ValueError("variation program lineage frame contains private data")
        frame_index = bounded_int(frame.get("frame_index"), f"frames[{index}].frame_index", minimum=0, maximum=63)
        if frame_index != index:
            raise ValueError("variation program lineage frames must preserve source order")
        source_order = bounded_int(
            frame.get("source_order", index + 1),
            f"frames[{index}].source_order",
            minimum=1,
            maximum=64,
        )
        if source_order != index + 1:
            raise ValueError("variation program lineage frame source_order is invalid")
        frame_id = bounded_text(frame.get("frame_id"), f"frames[{index}].frame_id", maximum=160, allow_empty=False)
        if not re.fullmatch(r"[A-Za-z0-9_.:@-]{1,160}", frame_id):
            raise ValueError(f"variation program lineage frames[{index}].frame_id is invalid")
        pose_checksum = checksum(frame.get("pose_frame_checksum"), f"frames[{index}].pose_frame_checksum")
        structured_raw = frame.get("structured")
        frame_structured = safe_structured(structured_raw, f"frames[{index}].structured") if structured_raw is not None else None
        frame_placements = frame.get("placements", ())
        if not isinstance(frame_placements, (list, tuple)) or len(frame_placements) > 8:
            raise ValueError(f"variation program lineage frames[{index}].placements are invalid")
        frame_component_pins = safe_component_pins(frame.get("shared_revision_pins", ()), f"frames[{index}].shared_revision_pins")
        def frame_atoms(*names: str) -> list[dict[str, Any]]:
            raw_atoms: Any = frame.get(names[0], ())
            if not isinstance(raw_atoms, (list, tuple)) or len(raw_atoms) > 4096:
                raise ValueError(f"variation program lineage frames[{index}].{names[0]} is invalid")
            return [
                safe_atom(item, f"frames[{index}].{names[0]}[{atom_index}]")
                for atom_index, item in enumerate(raw_atoms)
            ]

        safe_slot_overrides: list[dict[str, Any]] = []
        raw_slot_overrides = frame.get("slot_overrides", ())
        if not isinstance(raw_slot_overrides, (list, tuple)) or len(raw_slot_overrides) > 64:
            raise ValueError(f"variation program lineage frames[{index}].slot_overrides is invalid")
        for slot_index, raw_slot in enumerate(raw_slot_overrides):
            if not isinstance(raw_slot, Mapping):
                raise ValueError(f"variation program lineage frames[{index}].slot_overrides[{slot_index}] is invalid")
            allowed_slot = {
                "slot_index", "placement", "positive_atoms", "negative_atoms",
                "positive_prompt", "negative_prompt", "provides_labels",
            }
            if set(raw_slot) - allowed_slot:
                raise ValueError(f"variation program lineage frames[{index}].slot_overrides[{slot_index}] contains private data")
            for atom_name in ("positive_atoms", "negative_atoms"):
                raw_atoms = raw_slot.get(atom_name, ())
                if not isinstance(raw_atoms, (list, tuple)) or len(raw_atoms) > 256:
                    raise ValueError(f"variation program lineage frames[{index}].slot_overrides[{slot_index}].{atom_name} is invalid")
            declared_slot = raw_slot.get("slot_index")
            if isinstance(declared_slot, bool) or not isinstance(declared_slot, int) or not 0 <= declared_slot <= 7:
                raise ValueError(f"variation program lineage frames[{index}].slot_overrides[{slot_index}].slot_index is invalid")
            labels = raw_slot.get("provides_labels", ())
            if not isinstance(labels, (list, tuple)) or len(labels) > 64 or any(not isinstance(label, str) or not label.strip() or len(label) > 160 for label in labels):
                raise ValueError(f"variation program lineage frames[{index}].slot_overrides[{slot_index}].provides_labels is invalid")
            slot_row: dict[str, Any] = {
                "slot_index": declared_slot,
                "placement": None if raw_slot.get("placement") is None else _v2_projection_model(raw_slot.get("placement"), PromptCharacterPlacement, f"frames[{index}].slot_overrides[{slot_index}].placement"),
                "positive_atoms": [
                    safe_atom(item, f"frames[{index}].slot_overrides[{slot_index}].positive_atoms[{atom_index}]")
                    for atom_index, item in enumerate(raw_slot.get("positive_atoms", ()))
                ],
                "negative_atoms": [
                    safe_atom(item, f"frames[{index}].slot_overrides[{slot_index}].negative_atoms[{atom_index}]")
                    for atom_index, item in enumerate(raw_slot.get("negative_atoms", ()))
                ],
                "provides_labels": list(labels),
            }
            for name in ("positive_prompt", "negative_prompt"):
                if name in raw_slot:
                    slot_row[name] = bounded_text(raw_slot.get(name), f"frames[{index}].slot_overrides[{slot_index}].{name}", maximum=32_000)
            safe_slot_overrides.append(slot_row)
        safe_frames.append({
            "frame_index": frame_index,
            "source_order": source_order,
            "frame_id": frame_id,
            "pose_frame_checksum": pose_checksum,
            **({"structured": frame_structured} if frame_structured is not None else {}),
            "placements": [
                None if item is None else _v2_projection_model(item, PromptCharacterPlacement, f"frames[{index}].placements[{placement_index}]")
                for placement_index, item in enumerate(frame_placements)
            ],
            "common_positive_atoms": frame_atoms("common_positive_atoms"),
            "common_negative_atoms": frame_atoms("common_negative_atoms"),
            "slot_overrides": safe_slot_overrides,
            "fired_rules": safe_rule_traces(frame.get("fired_rules", ()), f"frames[{index}].fired_rules"),
            "visibility_traces": safe_visibility_traces(frame.get("visibility_traces", ()), f"frames[{index}].visibility_traces"),
            "backtracking_traces": safe_backtracking_traces(frame.get("backtracking_traces", ()), f"frames[{index}].backtracking_traces"),
            **{
                name: [bounded_text(item, f"frames[{index}].{name}", maximum=32_000) for item in frame.get(name, ())]
                for name in ("slot_prompts", "slot_negative_prompts")
                if name in frame
            },
            **{
                name: bounded_text(frame.get(name), f"frames[{index}].{name}", maximum=32_000)
                for name in (
                    "common_positive_prompt", "common_negative_prompt", "common_prompt",
                    "positive_prompt", "negative_prompt", "flat_positive_prompt", "flat_negative_prompt",
                )
                if name in frame
            },
            "shared_revision_pins": frame_component_pins,
        })
    if [item["frame_index"] for item in safe_frames] != list(range(len(safe_frames))):
        raise ValueError("variation program lineage frames must be unique and source ordered")
    safe_lineage = {
        "schema_version": "2.0",
        "preview_id": preview_id,
        "combination_id": combination_id,
        "program_id": program_id,
        "parent_preview_id": parent_preview_id,
        "program_revision_id": program_revision_id,
        "source_combination_id": source_combination_id,
        "prompt_schema_id": prompt_schema_id,
        "prompt_schema_revision_id": schema_revision_id,
        "program_checksum": checksum(value.get("program_checksum"), "program_checksum"),
        "prompt_schema_checksum": checksum(value.get("prompt_schema_checksum"), "prompt_schema_checksum"),
        "combination_checksum": checksum(value.get("combination_checksum"), "combination_checksum"),
        "compiler_version": "prompt-program-v2",
        "master_seed": master_seed,
        "sample_seed": sample_seed,
        "party_size": party_size,
        "pose_frame_index": pose_frame_index,
        "pose_frame_id": pose_frame_id,
        "pose_frame_checksum": pose_frame_checksum,
        "placements": safe_placements,
        "renderer_target": renderer_target(value.get("renderer_target", "plain"), "renderer_target"),
        "renderer_version": renderer_version(value.get("renderer_version", "typed-prompt-v1"), "renderer_version"),
        "structured_prompt": safe_structured_prompt,
        "rule_traces": rule_traces,
        "visibility_traces": visibility_traces,
        "backtracking_traces": backtracking_traces,
        "frames": safe_frames,
        "shared_revision_pins": shared_revision_pins,
        "compiled_plan_checksum": checksum(value.get("compiled_plan_checksum"), "compiled_plan_checksum"),
        "ordinal": ordinal,
        "members": safe_members,
        "pinned_fragments": safe_fragments,
    }
    safe_lineage["trace_checksum"] = checksum(value.get("trace_checksum"), "trace_checksum")
    if "style_comparison" in value:
        from generation_studio.variation_style import StyleLineage

        safe_lineage["style_comparison"] = _v2_projection_model(
            value["style_comparison"], StyleLineage, "style_comparison",
        )
    return safe_lineage


def _preset_lineage(request_json: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the server-owned Generation Preset lineage projection.

    Preset IDs alone are not enough for an immutable manifest: a later edit
    must never make a historical Run appear to have used a different
    revision.  The API therefore pins each stack layer's revision/checksum;
    this worker-side validator rejects hand-edited rows before provider work
    and accepts legacy rows that predate per-layer metadata.
    """

    value = request_json.get("preset_lineage")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("preset lineage must be an object")
    allowed = {"preset_ids", "layers", "resolved_checksum", "layer_revisions"}
    if set(value) - allowed:
        raise ValueError("preset lineage contains private or unknown fields")

    def preset_id(raw: Any, field: str) -> str:
        if not isinstance(raw, str) or not re.fullmatch(r"pst_[A-Za-z0-9_-]{8,160}", raw):
            raise ValueError(f"preset lineage {field} is invalid")
        return raw

    def checksum(raw: Any, field: str) -> str:
        if not isinstance(raw, str) or not re.fullmatch(r"[0-9a-f]{64}", raw):
            raise ValueError(f"preset lineage {field} is invalid")
        return raw

    raw_ids = value.get("preset_ids", value.get("layers", ()))
    if not isinstance(raw_ids, (list, tuple)) or not raw_ids or len(raw_ids) > 64:
        raise ValueError("preset lineage preset_ids are invalid")
    preset_ids = [preset_id(raw, "preset_id") for raw in raw_ids]
    raw_layers = value.get("layers", preset_ids)
    if not isinstance(raw_layers, (list, tuple)) or len(raw_layers) != len(preset_ids):
        raise ValueError("preset lineage layers are invalid")
    layers = [preset_id(raw, "layer") for raw in raw_layers]
    if layers != preset_ids:
        raise ValueError("preset lineage stack order does not match preset_ids")
    resolved_checksum = checksum(value.get("resolved_checksum"), "resolved_checksum")

    raw_revisions = value.get("layer_revisions")
    layer_revisions: list[dict[str, Any]] = []
    if raw_revisions is not None:
        if not isinstance(raw_revisions, (list, tuple)) or len(raw_revisions) != len(preset_ids):
            raise ValueError("preset lineage layer_revisions are invalid")
        for index, raw in enumerate(raw_revisions):
            if not isinstance(raw, Mapping) or set(raw) - {"preset_id", "revision_id", "revision", "checksum", "stack_order"}:
                raise ValueError("preset lineage layer revision is invalid")
            layer_preset_id = preset_id(raw.get("preset_id"), "layer revision preset_id")
            if layer_preset_id != preset_ids[index]:
                raise ValueError("preset lineage layer revision order is invalid")
            revision_id = raw.get("revision_id")
            if not isinstance(revision_id, str) or not re.fullmatch(r"psr_[A-Za-z0-9_-]{8,160}", revision_id):
                raise ValueError("preset lineage revision_id is invalid")
            revision = raw.get("revision")
            stack_order = raw.get("stack_order")
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
                raise ValueError("preset lineage revision number is invalid")
            if isinstance(stack_order, bool) or not isinstance(stack_order, int) or stack_order != index:
                raise ValueError("preset lineage stack_order is invalid")
            layer_revisions.append({
                "preset_id": layer_preset_id,
                "revision_id": revision_id,
                "revision": revision,
                "checksum": checksum(raw.get("checksum"), "layer revision checksum"),
                "stack_order": stack_order,
            })

    result: dict[str, Any] = {
        "preset_ids": preset_ids,
        "layers": layers,
        "resolved_checksum": resolved_checksum,
    }
    if layer_revisions:
        result["layer_revisions"] = layer_revisions
    return result


def _prompt_fragment_provenance(request_json: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Validate server-resolved Prompt Library provenance for any image Run."""

    raw = request_json.get("prompt_fragment_provenance")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) > 64:
        raise ValueError("Prompt Library provenance is invalid")
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("Prompt Library provenance item is invalid")
        if set(item) - {"component_id", "component_revision_id", "revision", "checksum", "namespace", "namespace_path", "selection_order"}:
            raise ValueError("Prompt Library provenance contains private fields")
        component_id = item.get("component_id")
        revision_id = item.get("component_revision_id")
        if not isinstance(component_id, str) or not re.fullmatch(r"vpc_[A-Za-z0-9_-]{8,160}", component_id):
            raise ValueError("Prompt Library provenance component_id is invalid")
        if not isinstance(revision_id, str) or not re.fullmatch(r"vpcr_[A-Za-z0-9_-]{8,160}", revision_id):
            raise ValueError("Prompt Library provenance revision_id is invalid")
        revision = item.get("revision", 1)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("Prompt Library provenance revision is invalid")
        checksum = item.get("checksum")
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Prompt Library provenance checksum is invalid")
        namespace = item.get("namespace_path", item.get("namespace", ""))
        if not isinstance(namespace, str) or len(namespace) > 512 or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*", namespace):
            raise ValueError("Prompt Library provenance namespace is invalid")
        selection_order = item.get("selection_order")
        if isinstance(selection_order, bool) or not isinstance(selection_order, int) or not 0 <= selection_order <= 255:
            raise ValueError("Prompt Library provenance selection order is invalid")
        result.append({
            "component_id": component_id,
            "component_revision_id": revision_id,
            "revision": revision,
            "checksum": checksum,
            "namespace": namespace,
            "selection_order": selection_order,
        })
    return result


def _shared_character_provenance(request_json: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Validate the server-resolved adopted shared-character snapshot pins."""

    raw = request_json.get("shared_character_pins")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= 64:
        raise ValueError("shared character pins are invalid")
    result: list[dict[str, Any]] = []
    uuid_pattern = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    for item in raw:
        if not isinstance(item, Mapping) or set(item) != {"component_id", "connection_id", "shared_id", "revision_id", "revision", "canonical_checksum", "name"}:
            raise ValueError("shared character pin is invalid")
        revision = item["revision"]
        name = item["name"]
        if (
            not isinstance(item["component_id"], str) or not re.fullmatch(r"vpc_[A-Za-z0-9_-]{8,160}", item["component_id"])
            or not isinstance(item["connection_id"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["connection_id"])
            or not isinstance(item["shared_id"], str) or not re.fullmatch(uuid_pattern, item["shared_id"])
            or not isinstance(item["revision_id"], str) or not re.fullmatch(uuid_pattern, item["revision_id"])
            or isinstance(revision, bool) or not isinstance(revision, int) or revision < 1
            or not isinstance(item["canonical_checksum"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["canonical_checksum"])
            or not isinstance(name, str) or len(name) > 200 or any(ord(char) < 32 for char in name)
        ):
            raise ValueError("shared character pin is invalid")
        result.append({key: item[key] for key in ("component_id", "connection_id", "shared_id", "revision_id", "revision", "canonical_checksum", "name")})
    return result


def _with_variation_provenance(
    manifest: ExecutionManifest,
    request_json: Mapping[str, Any],
) -> ExecutionManifest:
    """Merge Variation lineage into the immutable manifest exactly once.

    A Variation lineage is meaningful only for an image-generation manifest.
    Rejecting it for video/H3/manual non-image runs prevents a forged request
    from smuggling candidate IDs into an unrelated execution's provenance.
    Existing provenance (including pinned Core fields) is preserved verbatim.
    """

    lineage = _variation_lineage(request_json)
    preset_lineage = _preset_lineage(request_json)
    fragment_provenance = _prompt_fragment_provenance(request_json)
    shared_characters = _shared_character_provenance(request_json)
    if lineage is None and preset_lineage is None and fragment_provenance is None and shared_characters is None:
        return manifest
    if getattr(manifest, "purpose", None) != "image_generation" or getattr(manifest, "executor_kind", None) not in {"comfy", "remote_image"}:
        raise ValueError("image lineage requires an image generation manifest")

    provenance = dict(getattr(manifest, "provenance", {}) or {})
    if lineage is not None:
        provenance["variation"] = lineage
    if preset_lineage is not None:
        provenance["presets"] = preset_lineage
    if fragment_provenance is not None:
        provenance["prompt_fragments"] = fragment_provenance
    if shared_characters is not None:
        provenance["shared_characters"] = shared_characters
    return manifest.model_copy(update={"provenance": provenance})


def _video_execution_provenance(manifest: ExecutionManifest, run: RunSnapshot, updates: Mapping[str, Any]) -> tuple[ExecutionManifest, dict[str, Any]]:
    """固定済みmanifestを維持し、実行時に検証した事実を出力へ渡す。"""
    facts = dict(updates)
    if getattr(run, "manifest_id", None):
        return manifest, facts
    return manifest.model_copy(update={"provenance": {**dict(manifest.provenance), **facts}}), facts


def _h3_turbo_run_contract(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the immutable normal-Video envelope before any Turbo work.

    Registry/runtime authorization is separate and cannot be asserted by request data.
    """
    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.h3_turbo import ALLOWED_STEPS, BASE_MODEL_FILENAME

    selection = request.get("workflow_selection")
    controls = request.get("workflow_controls") or {}
    envelopes = (request, selection, controls)
    wants_turbo = any(isinstance(item, Mapping) and
        (item.get("generation_method") == "h3_turbo" or item.get("h3_turbo_settings") is not None
         or item.get("h3_turbo") is not None)
        for item in envelopes)
    if not wants_turbo:
        return None
    settings = request.get("h3_turbo_settings")
    mode = request.get("h3_mode")
    roles = request.get("asset_bindings")
    if (request.get("purpose") not in {"video_prompt", "h3_turbo_proof"} or request.get("output_kind") != "video"
            or request.get("executor_kind") not in (None, "comfy")
            or request.get("generation_method") != "h3_turbo"
            or request.get("relay_hires") is not False
            or mode not in ("T2VA", "I2VA")
            or request.get("model_id") != comfy_unet_model_id(BASE_MODEL_FILENAME)
            or not isinstance(settings, Mapping) or set(settings) != {"steps", "strength", "low_vram"}
            or type(settings.get("steps")) is not int or settings["steps"] not in ALLOWED_STEPS
            or type(settings.get("strength")) not in (int, float) or settings["strength"] != 1
            or settings.get("low_vram") is not False
            or not isinstance(roles, (list, tuple))
            or any(not isinstance(item, Mapping) for item in roles)
            or sorted((item.get("role") for item in roles), key=str) != ([] if mode == "T2VA" else ["first_frame"])
            or not isinstance(controls, Mapping)
            or any(key not in {"adapter_id", "adapter_strength", "h3_loras"} for key in controls)
            or request.get("typed_local_video_adapter_id") is not None
            or any(request.get(key) is not None for key in ("h3_upscale_profile_id", "h3_upscale_base_dimensions", "h3_upscale_target_dimensions"))):
        raise ComfyAdapterError("invalid H3 Turbo immutable Run contract")
    named_inputs = request.get("named_inputs") or {}
    if not isinstance(named_inputs, Mapping) or ("steps" in named_inputs and
            (type(named_inputs["steps"]) is not int or named_inputs["steps"] != settings["steps"])):
        raise ComfyAdapterError("H3 Turbo steps do not match the immutable settings")
    if isinstance(selection, Mapping):
        if (selection.get("generation_method") != "h3_turbo"
                or selection.get("relay_hires") is not False
                or selection.get("h3_turbo_settings") != settings):
            raise ComfyAdapterError("H3 Turbo selection does not match Run")
    for key in ("workflow_version_id", "compiled_graph_hash"):
        if not isinstance(request.get(key), str) or not request[key]:
            raise ComfyAdapterError("H3 Turbo workflow pin is missing")
    return {"steps": settings["steps"], "mode": mode}


def _h3_turbo_check_registry_pin(request: Mapping[str, Any], record: Any, graph: Mapping[str, Any]) -> None:
    from generation_studio.h3_video_vae import native_graph_hash
    def value(key: str) -> Any:
        return record.get(key) if isinstance(record, Mapping) else getattr(record, key, None)
    graph_hash = request.get("compiled_graph_hash")
    versions = [value(key) for key in ("version_id", "workflow_version_id") if value(key) is not None]
    if (not versions or any(version != request.get("workflow_version_id") for version in versions)
            or value("compiled_graph_hash") != graph_hash
            or not isinstance(graph_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", graph_hash)
            or native_graph_hash(graph) != graph_hash):
        raise ComfyAdapterError("H3 Turbo Registry graph pin mismatch")


def _h3_turbo_receipt_provenance(run: Any, receipt: Any) -> dict[str, Any]:
    """Restore only the fenced receipt bound to this exact immutable Run."""
    from generation_studio.domain import body_digest
    request = run.request_json
    if (not isinstance(receipt, Mapping) or set(receipt) != {"runtime_receipt", "compiled_graph_hash"}
            or not isinstance(receipt.get("compiled_graph_hash"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", receipt["compiled_graph_hash"])):
        raise ComfyAdapterError("H3 Turbo durable execution receipt is unavailable", code="h3_turbo_execution_receipt_invalid")
    runtime = receipt.get("runtime_receipt")
    if (not isinstance(runtime, Mapping) or set(runtime) != {"request_digest", "source_graph_hash", "evidence"}
            or runtime.get("request_digest") != body_digest(request)
            or getattr(run, "request_digest", None) != body_digest(request)
            or runtime.get("source_graph_hash") != request.get("compiled_graph_hash")
            or not isinstance(runtime.get("evidence"), Mapping) or not runtime["evidence"]
            or (request.get("h3_turbo_registry") is not None
                and runtime["evidence"].get("registry") != request["h3_turbo_registry"])):
        raise ComfyAdapterError("H3 Turbo durable execution receipt does not match Run", code="h3_turbo_execution_receipt_invalid")
    return {**dict(runtime["evidence"]), "provider_graph_hash": receipt["compiled_graph_hash"]}


class StudioWorker:
    """Claims, fences, polls, ingests, and terminally reconciles durable runs.

    ``store`` is a production ``PostgresRunStore`` by default.  The
    ``InMemoryRunQueue`` is retained only as an explicit fake injected by
    tests/dev callers.
    """

    def __init__(
        self,
        store: Any,
        adapter: ComfyAdapter,
        storage: CasStorage,
        scope: ScopeContext,
        config: WorkerConfig | None = None,
        core_store: Any | None = None,
        llm_store: Any | None = None,
        h3_store: Any | None = None,
        pipeline_store: Any | None = None,
        heartbeat_store: WorkerHeartbeatStore | Any | None = None,
        video_store: Any | None = None,
        image_provider: ImageGenerationProvider | Any | None = None,
        workflow_registry: Any | None = None,
        image_provider_registry: Any | None = None,
        image_providers: Any | None = None,
        remote_video_provider: MiniMaxH3V2ProviderProtocol | Any | None = None,
        remote_video_provider_registry: Any | None = None,
        remote_video_providers: Any | None = None,
        body_repair_store: Any | None = None,
        body_repair_processor: Any | None = None,
        canvas_store: Any | None = None,
        previs_video_service: Any | None = None,
        previs_video_provider_registry: Any | None = None,
        previs_video_download_policies: Any | None = None,
        previs_depth_config: Any | None = None,
        previs_work_root: Any | None = None,
        previs_depth_runner: Any | None = None,
        moss_caption_processor: Any | None = None,
        storyboard_automation_completion_hook: Any | None = None,
        storyboard_automation_due_hook: Any | None = None,
        h3_turbo_verifier: Any | None = None,
    ):
        if scope.role not in {MembershipRole.WORKER, MembershipRole.OWNER, MembershipRole.ADMIN}:
            raise ValueError("worker scope must have worker/admin role")
        if scope.project_id is None:
            raise ValueError("worker scope must include a project")
        self.store = store
        self.core_store = core_store
        self.llm_store = llm_store
        self.h3_store = h3_store
        self.pipeline_store = pipeline_store
        self.heartbeat_store = heartbeat_store
        self.video_store = video_store
        self.body_repair_store = body_repair_store
        self.body_repair_processor = body_repair_processor
        # Canvas is a projection of the existing durable Run/OutputVersion
        # substrate.  The worker only receives the store so it can reconcile
        # completed outputs as candidates; it never owns a second queue.
        self.canvas_store = canvas_store
        self.previs_video_service = previs_video_service
        self.previs_video_provider_registry = previs_video_provider_registry
        self.previs_video_download_policies = previs_video_download_policies
        self.previs_depth_config = previs_depth_config
        self.previs_work_root = previs_work_root
        self.previs_depth_runner = previs_depth_runner
        self.moss_caption_processor = moss_caption_processor
        # Storyboard automationは既存Run/OutputVersion境界への任意投影である。
        # workerは別queueや常駐schedulerを構築せず、アプリ配線から注入された
        # hookだけを呼び、lane未接続時は何もしない。
        self.storyboard_automation_completion_hook = storyboard_automation_completion_hook
        self.storyboard_automation_due_hook = storyboard_automation_due_hook
        # ``image_provider`` was the original constructor contract and remains
        # supported for fakes/integrations.  New production workers inject a
        # registry containing every configured image backend and the immutable
        # run manifest selects one exact provider/model pair.  If callers pass
        # the registry through the legacy slot, detect it by its resolver
        # method rather than requiring a flag or breaking old deployments.
        self.image_provider_registry = image_provider_registry if image_provider_registry is not None else image_providers
        if self.image_provider_registry is None and _looks_like_image_provider_registry(image_provider):
            self.image_provider_registry = image_provider
            self.image_provider = None
        else:
            self.image_provider = image_provider
        # MiniMax H3 V2 is a separate remote-video boundary.  Keep its
        # registry/provider independent from the image registry so an image
        # adapter can never become a silent video fallback.  Direct provider
        # injection remains supported for fake lifecycle tests.
        self.remote_video_provider_registry = (
            remote_video_provider_registry
            if remote_video_provider_registry is not None
            else remote_video_providers
        )
        self.remote_video_provider = remote_video_provider
        # H3 graphs are resolved from the verified server-side workflow
        # registry immediately before submission.  The browser never sends a
        # graph and the worker remains compatible with existing fake workers
        # that do not configure the registry.
        self.workflow_registry = workflow_registry
        self.h3_turbo_verifier = h3_turbo_verifier
        self.adapter = adapter
        self.storage = storage
        self.scope = scope
        self.config = config or WorkerConfig(opaque_id("wrk"))
        if self.config.max_poll_seconds <= 0 or self.config.max_poll_attempts < 1:
            raise ValueError("worker poll bounds must be positive")
        self._stop = asyncio.Event()
        self._review_remote_task = None
        self._review_remote_enabled = False
        self._last_storage_reconcile = 0.0
        self._last_canvas_reconcile = 0.0
        self._canvas_reconcile_cursor = None
        self._canvas_reconcile_pending = []
        self._canvas_reconcile_next_cursor = None
        self._canvas_reconcile_retry = {}
        self._last_worker_heartbeat = 0.0
        self.worker_heartbeat_failures = 0

    async def _revalidate_saved_refmod(self, run):
        """Run作者の所有文書または有効な接続共有を送信直前に再照合する。"""
        request = run.request_json or {}
        snapshot = request.get("saved_refmod")
        if snapshot is None:
            return
        service = getattr(self, "saved_refmod_service", None)
        connection_resolver = getattr(self, "saved_refmod_connection", None)
        if service is None or not callable(connection_resolver) or not isinstance(snapshot, Mapping):
            raise ComfyAdapterError("保存済みRefModの検証サービスを利用できません。")
        try:
            if (run.workspace_id, run.project_id) != (self.scope.workspace_id, self.scope.project_id):
                raise ValueError("run scope mismatch")
            scope = self.scope.model_copy(update={"principal_id": run.principal_id})
            pin = {key: snapshot[key] for key in ("refmod_id", "revision", "sha256", "source_checksum")}
            connection = await connection_resolver(scope)
            external = request.get("external_video_submission")
            if connection:
                if not isinstance(external, Mapping) or external.get("connection_id") != connection:
                    raise ValueError("connection mismatch")
                current = await service.shared_video_refmod(scope, pin, connection)
                owner = await service.store.shared_owner(scope, pin["refmod_id"], connection, pin)
                source_scope = scope.model_copy(update={"principal_id": owner})
            else:
                if external is not None:
                    raise ValueError("connection unavailable")
                current = await service.saved_video_refmod(scope, pin)
                source_scope = scope
            if dict(snapshot) != current:
                raise ValueError("snapshot differs")
            ref = await service.store.get(source_scope, current["source_reference_id"])
            if (ref.get("kind") != "reference" or ref.get("revision") != current["source_reference_revision"]
                    or ref.get("asset_id") != current["source_asset_id"]
                    or ref.get("checksum") != current["source_checksum"]):
                raise ValueError("reference changed")
            asset = await self.store.resolve_h3_media_metadata(source_scope, source_type="asset",
                source_id=current["source_asset_id"], expected_checksum=current["source_checksum"])
            if (self._record_value(asset, "checksum") != current["source_checksum"]
                    or str(self._record_value(asset, "state")) != "ready"
                    or not str(self._record_value(asset, "mime_type") or "").startswith("image/")):
                raise ValueError("source unavailable")
        except Exception as exc:
            raise ComfyAdapterError("保存済みRefModの共有、元画像、または固定情報を確認できません。") from exc

    async def _resolve_h3_media_bytes(
        self,
        scope: ScopeContext,
        *,
        source_type: str,
        source_id: str,
        expected_checksum: str | None = None,
    ) -> tuple[bytes, str]:
        if source_type not in {"asset", "output_version"}:
            raise H3ExecutionError("H3 media source type is invalid")
        original_source_type = source_type
        original_source_id = source_id
        versions = getattr(self.store, "_output_versions", None)
        if source_type == "output_version" and isinstance(versions, Mapping) and source_id in versions:
            row = versions.get(source_id)
            if getattr(row, "workspace_id", None) != scope.workspace_id or getattr(row, "project_id", None) != scope.project_id:
                raise H3ExecutionError("H3 output version is outside scope")
            if expected_checksum and getattr(row, "checksum", None) and str(row.checksum) != expected_checksum:
                raise H3ExecutionError("H3 output checksum mismatch")
            source_id = str(getattr(row, "asset_id", ""))
        assets = getattr(self.store, "_assets", None)
        if isinstance(assets, Mapping):
            for metadata in assets.values():
                if getattr(metadata, "asset_id", None) == source_id:
                    if metadata.workspace_id != scope.workspace_id or metadata.project_id != scope.project_id:
                        raise H3ExecutionError("H3 media source is outside scope")
                    if expected_checksum and getattr(metadata, "checksum", None) and str(metadata.checksum) != expected_checksum:
                        raise H3ExecutionError("H3 asset checksum mismatch")
                    with self.storage.open(metadata.storage_key) as handle:
                        payload = handle.read(self.config.max_output_bytes + 1)
                    if len(payload) > self.config.max_output_bytes:
                        raise H3ExecutionError("H3 media payload is too large")
                    return payload, str(metadata.mime_type or "application/octet-stream")
        h3_resolver = getattr(self.store, "resolve_h3_media_metadata", None)
        if not callable(h3_resolver):
            raise H3ExecutionError("H3 media resolver is unavailable")
        metadata = await h3_resolver(
            scope,
            source_type=original_source_type,
            source_id=original_source_id,
            expected_checksum=expected_checksum,
        )
        if metadata.workspace_id != scope.workspace_id or metadata.project_id != scope.project_id:
            raise H3ExecutionError("H3 media source is outside scope")
        with self.storage.open(metadata.storage_key) as handle:
            payload = handle.read(self.config.max_output_bytes + 1)
        if len(payload) > self.config.max_output_bytes:
            raise H3ExecutionError("H3 media payload is too large")
        return payload, str(metadata.mime_type or "application/octet-stream")

    async def _apply_h3_generation_model(
        self,
        graph: dict[str, Any],
        controls: Any,
        runtime_bindings: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """workflow_controls の generation_model_id を UNETLoader.unet_name へ適用する。"""

        model_id = controls.get("generation_model_id") if isinstance(controls, Mapping) else None
        if not model_id:
            return graph
        capabilities = await self.adapter.capabilities()
        unet_name = comfy_h3_unet_name_for_model(str(model_id), capabilities, adapter=self.adapter)
        if unet_name is None:
            raise ComfyAdapterError("selected H3 generation model is not in the H3 inventory")
        return apply_h3_unet_name(graph, unet_name, runtime_bindings=runtime_bindings)

    async def _verified_video_modes(self, run: RunSnapshot, workflow_record: Any) -> tuple[str, ...]:
        """FL2VAの許可を、実行時のscoped Registryとimmutable graphから再解決する。"""
        from generation_studio.video_mode_evidence import verified_video_modes_from_registry

        request = run.request_json or {}
        if request.get("purpose") not in {"video_prompt", "h3_native_fl2va_proof"} or request.get("h3_mode") != "FL2VA":
            return ()
        if request.get("h3_native_fl2va_technical") is not None:
            receipt = self._record_value(workflow_record, "initial_runtime_proof")
            if not isinstance(receipt, Mapping) or (receipt.get("binding") or {}).get("kind") != "native_fl2va_technical":
                raise ComfyAdapterError("FL2VA technical proof reservation is invalid")
            return ("FL2VA",)
        registry = getattr(self.video_store, "workflow_registry", None)
        resolver = getattr(registry, "resolve_video_selector", None)
        if not callable(resolver):
            return ()
        scope = self.scope.model_copy(update={"principal_id": run.principal_id})
        selector = await resolver(
            scope, request.get("video_selector_id"),
            workflow_version_id=request.get("workflow_version_id"),
            model_id=request.get("model_id"), adapter_id=request.get("adapter_id"),
        )
        authority = {
            "id": self._record_value(workflow_record, "version_id")
                or self._record_value(workflow_record, "workflow_version_id"),
            "immutable": self._record_value(workflow_record, "immutable") is not False,
            "compiled_graph_hash": self._record_value(workflow_record, "compiled_graph_hash"),
        }
        return verified_video_modes_from_registry(selector=selector, workflow_version=authority)

    async def _probe_local_audio_with_ffprobe(self, payload: bytes, mime_type: str) -> dict[str, Any]:
        """Probe one scoped local-audio payload without trusting Asset metadata."""

        if not mime_type.casefold().startswith("audio/"):
            raise VideoMetadataError("local audio MIME type is invalid")
        from generation_studio.video_postprocess import resolve_ffprobe_path

        executable = (
            resolve_ffprobe_path()
            if os.environ.get("GENERATION_STUDIO_FFPROBE")
            else shutil.which("ffprobe")
        )
        if not executable:
            raise VideoMetadataError("ffprobe is unavailable")

        configured_root = self.previs_work_root
        if configured_root is None:
            configured_root = Path(__file__).resolve().parents[2] / "runtime" / "generation-studio" / "previs-video"
        try:
            work_root = Path(configured_root).resolve()
        except (TypeError, OSError) as exc:
            raise VideoMetadataError("local audio probe work root is invalid") from exc
        if ".runtime" not in work_root.parts:
            raise VideoMetadataError("local audio probe work root is invalid")
        try:
            work_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VideoMetadataError("local audio probe work root is unavailable") from exc

        temporary: tempfile.TemporaryDirectory[str] | None = None
        probe_error: BaseException | None = None
        try:
            temporary = tempfile.TemporaryDirectory(prefix="local-audio-probe-", dir=work_root)
            source = Path(temporary.name) / "input.audio"
            await asyncio.to_thread(source.write_bytes, payload)

            def run_probe() -> Mapping[str, Any]:
                try:
                    result = subprocess.run(
                        [executable, "-v", "error", "-of", "json", "-show_streams", "-show_format", str(source)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=30,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    raise VideoMetadataError("ffprobe execution failed") from exc
                if result.returncode != 0:
                    raise VideoMetadataError("ffprobe rejected audio bytes")
                try:
                    parsed = json.loads(result.stdout.decode("utf-8"))
                except (UnicodeDecodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise VideoMetadataError("ffprobe returned invalid audio metadata") from exc
                if not isinstance(parsed, Mapping):
                    raise VideoMetadataError("ffprobe audio metadata is invalid")
                return parsed

            parsed = await asyncio.to_thread(run_probe)
        except BaseException as exc:
            probe_error = exc
            raise
        finally:
            if temporary is not None:
                try:
                    temporary.cleanup()
                except OSError as exc:
                    if probe_error is None:
                        raise VideoMetadataError("local audio probe temporary cleanup failed") from exc

        streams = parsed.get("streams")
        if not isinstance(streams, list):
            raise VideoMetadataError("ffprobe returned no audio streams")
        audio = next(
            (item for item in streams if isinstance(item, Mapping) and item.get("codec_type") == "audio"),
            None,
        )
        if not isinstance(audio, Mapping):
            raise VideoMetadataError("ffprobe returned no audio stream")

        format_row = parsed.get("format") if isinstance(parsed.get("format"), Mapping) else {}

        def number(value: Any) -> float | None:
            try:
                parsed_value = float(value)
            except (TypeError, ValueError):
                return None
            return parsed_value if math.isfinite(parsed_value) and parsed_value > 0 else None

        def fraction(value: Any) -> float | None:
            if isinstance(value, str) and "/" in value:
                left, right = value.split("/", 1)
                numerator, denominator = number(left), number(right)
                if numerator is not None and denominator is not None:
                    return numerator / denominator
            return number(value)

        duration_seconds = number(audio.get("duration")) or number(format_row.get("duration"))
        if duration_seconds is None:
            duration_ts = number(audio.get("duration_ts"))
            time_base = fraction(audio.get("time_base"))
            if duration_ts is not None and time_base is not None:
                duration_seconds = duration_ts * time_base
        sample_rate = number(audio.get("sample_rate"))
        if duration_seconds is None:
            samples = number(audio.get("nb_samples"))
            if samples is not None and sample_rate is not None:
                duration_seconds = samples / sample_rate
        channels = audio.get("channels")
        channel_count = channels if isinstance(channels, int) and not isinstance(channels, bool) and channels > 0 else None
        if duration_seconds is None and mime_type.casefold() in {"audio/wav", "audio/x-wav"}:
            try:
                with wave.open(io.BytesIO(payload), "rb") as wav:
                    frame_rate = wav.getframerate()
                    frame_count = wav.getnframes()
                    if frame_rate > 0 and frame_count > 0:
                        duration_seconds = frame_count / frame_rate
                        sample_rate = sample_rate or float(frame_rate)
                    channel_count = channel_count or wav.getnchannels()
            except (EOFError, OSError, wave.Error):
                pass
        if (
            duration_seconds is None
            or sample_rate is None
            or channel_count is None
        ):
            raise VideoMetadataError("ffprobe audio duration or sample metadata is missing")
        duration_ms = int(round(duration_seconds * 1000))
        if duration_ms <= 0:
            raise VideoMetadataError("ffprobe audio duration is invalid")
        return {
            "duration_ms": duration_ms,
            "audio_codec": audio.get("codec_name"),
            "audio_sample_rate_hz": int(round(sample_rate)),
            "audio_channels": channel_count,
        }

    async def _bind_local_video_graph(
        self, graph: dict[str, Any], run: RunSnapshot, runtime_bindings: Mapping[str, Any],
    ) -> dict[str, Any]:
        """ローカル動画の入力を、Registryの宣言と現在のComfy enumだけへ結線する。"""
        from generation_studio.local_video_adapters import (
            LocalVideoAdapterError, bind_local_video_execution_graph,
        )

        live = copy.deepcopy(dict(runtime_bindings))
        capabilities = await self.adapter.capabilities()
        if not capabilities.available:
            raise ComfyAdapterError("ローカル動画のComfy inventoryを利用できません。")
        for field in ("model_inputs", "lora_inputs"):
            for item in live.get(field, ()):
                node = graph.get(item.get("node_id"), {})
                name = item.get("input_name", item.get("input"))
                item["allowed_values"] = list(
                    capabilities.node_input_enums.get(node.get("class_type"), {}).get(name, ()),
                )
        lora_enum = set(capabilities.node_input_enums.get("LoraLoaderModelOnly", {}).get("lora_name", ()))
        if isinstance(live.get("wan_lora_enum"), list):
            live["wan_lora_enum"] = [
                item for item in live["wan_lora_enum"]
                if isinstance(item, Mapping) and item.get("value", item.get("filename")) in lora_enum
            ]

        async def resolve(scope, binding):
            data, mime = await self._resolve_h3_media_bytes(
                scope, source_type=binding.source_type, source_id=binding.source_id,
                expected_checksum=binding.source_checksum,
            )
            facts = {}
            if binding.media_type == "image":
                with Image.open(io.BytesIO(data)) as image:
                    facts.update(width=image.width, height=image.height)
            elif binding.media_type == "video":
                probe = await self._probe_video_with_ffprobe(data, {"mime_type": mime})
                facts.update(width=probe.width, height=probe.height, duration_ms=probe.duration_ms)
            elif binding.media_type == "audio":
                facts.update(await self._probe_local_audio_with_ffprobe(data, mime))
            return {
                "workspace_id": scope.workspace_id, "project_id": scope.project_id,
                "state": "ready", "bytes": data, "mime_type": mime,
                "media_type": binding.media_type, "checksum": binding.source_checksum, **facts,
            }

        async def upload(data, *, file_name, mime_type, checksum):
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ComfyAdapterError("動画入力のchecksumが変わりました。")
            stage = (self.adapter.stage_image_input if mime_type.startswith("image/") else
                     self.adapter.stage_video_input if mime_type.startswith("video/") else
                     self.adapter.stage_audio_input)
            name = await stage(file_name, data, mime_type)
            return {"filename": name}

        try:
            bound = await bind_local_video_execution_graph(
                graph, run.request_json, scope=self.scope, runtime_bindings=live,
                resolve_asset_bytes=resolve, adapter=self.adapter, upload_media=upload,
            )
        except LocalVideoAdapterError as exc:
            raise ComfyAdapterError("ローカル動画の入力・モデル・LoRAの結線を確認してください。") from exc
        return bound.graph

    async def _apply_h3_lora(
        self,
        graph: dict[str, Any],
        controls: Any,
        runtime_bindings: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """選択順と個別強度を保ち、現在のH3 inventoryから実グラフへ適用する。"""

        adapter_id = controls.get("adapter_id") if isinstance(controls, Mapping) else None
        multi = controls.get("h3_loras") if isinstance(controls, Mapping) else None
        if multi is not None:
            from generation_studio.comfy import inject_h3_loras
            from generation_studio.video import VideoH3Lora

            if not isinstance(multi, (list, tuple)) or len(multi) > 8:
                raise ComfyAdapterError("H3 LoRAの選択は最大8本の配列で指定してください。")
            if multi and adapter_id is not None:
                raise ComfyAdapterError("単一LoRAと複数LoRAを同時には指定できません。")
            try:
                selections = [VideoH3Lora.model_validate(item) for item in multi]
            except ValueError as exc:
                raise ComfyAdapterError("H3 LoRAのIDまたは強度が不正です。") from exc
            if len({item.adapter_id for item in selections}) != len(selections):
                raise ComfyAdapterError("同じH3 LoRAを重複指定できません。")
            if selections:
                capabilities = await self.adapter.capabilities()
                resolved = []
                for selection in selections:
                    name = comfy_h3_lora_name_for_adapter(
                        selection.adapter_id, capabilities, adapter=self.adapter,
                    )
                    if name is None:
                        raise ComfyAdapterError("選択したH3 LoRAを現在のinventoryで利用できません。")
                    resolved.append((name, selection.strength))
                return inject_h3_loras(graph, resolved, runtime_bindings=runtime_bindings)
        # ``None`` is the only intentional no-LoRA state.  Other falsey
        # values (for example an empty/stale opaque ID) are selections that
        # must be rejected by the H3 resolver rather than silently bypassing
        # graph injection.
        if adapter_id is None:
            return graph
        capabilities = await self.adapter.capabilities()
        # Resolve against the H3-owned inventory at execution time, not the
        # global live LoRA enum captured during planning.  The dedicated
        # resolver rechecks the current folder, Comfy search-order winner, and
        # live enum, so a deletion/config change/restart between selection and
        # submission fails closed instead of silently running without LoRA.
        lora_name = comfy_h3_lora_name_for_adapter(
            str(adapter_id),
            capabilities,
            adapter=self.adapter,
        )
        if lora_name is None:
            raise ComfyAdapterError("selected H3 LoRA is not available in the current H3 LoRA inventory")
        adapter_strength = controls.get("adapter_strength") if isinstance(controls, Mapping) else None
        return inject_h3_lora(
            graph,
            lora_name,
            strength_model=float(adapter_strength) if adapter_strength is not None else 1.0,
            runtime_bindings=runtime_bindings,
        )

    async def _postprocess_video_with_lease(
        self, lease: Lease, run: RunSnapshot, payload: bytes, settings: Any,
        *, poster_enabled: bool,
    ) -> tuple[Any | None, Lease]:
        """CPU後処理中も既存leaseを更新し、取消・fence喪失で自分の子だけを止める。"""
        from generation_studio.video_postprocess import postprocess_video

        operation = asyncio.create_task(
            postprocess_video(payload, settings, poster_enabled=poster_enabled),
        )
        try:
            while True:
                await asyncio.wait({operation}, timeout=self._remote_heartbeat_interval())
                current = await self._get(run.run_id)
                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                    operation.cancel()
                    await asyncio.gather(operation, return_exceptions=True)
                    if current.status != RunStatus.CANCELLED:
                        await self._cancel(lease)
                    return None, lease
                lease = await self._heartbeat(lease)
                if operation.done():
                    return await operation, lease
        finally:
            if not operation.done():
                operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)

    async def _apply_h3_upscale(
        self,
        graph: dict[str, Any],
        controls: Any,
        runtime_bindings: Mapping[str, Any] | None = None,
        upscale_pin: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert the server-owned MMH3 latent upscale stage when requested.

        The client only carries the typed ``enabled`` intent.  Profile values,
        model names, dimensions, and tiling parameters are resolved by the
        graph transform.  Capabilities and the server-owned MMH3 attestation
        are deliberately fetched immediately before transformation rather than
        trusting the API/UI snapshot: a node or model removed after planning,
        or a profile without the exact pinned assets and quality marker, must
        stop the run instead of submitting a graph that the current ComfyUI
        cannot execute.
        """

        upscale = controls.get("h3_upscale") if isinstance(controls, Mapping) else None
        enabled = isinstance(upscale, Mapping) and upscale.get("enabled") is True
        if not enabled:
            # Preserve the normal H3 path byte-for-byte when the toggle is
            # absent (old persisted requests) or explicitly disabled.
            return graph

        base_width: int | None = None
        base_height: int | None = None
        if upscale_pin is not None:
            if not isinstance(upscale_pin, Mapping) or upscale_pin.get("profile_id") != H3_UPSCALE_PROFILE_V2:
                raise ComfyAdapterError("H3 upscale profile pin is invalid")
            base = upscale_pin.get("base_dimensions")
            target = upscale_pin.get("target_dimensions")
            if not isinstance(base, Mapping) or not isinstance(target, Mapping):
                raise ComfyAdapterError("H3 upscale dimension pin is missing")
            raw_base_width, raw_base_height = base.get("width"), base.get("height")
            raw_target_width, raw_target_height = target.get("width"), target.get("height")
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in (raw_base_width, raw_base_height, raw_target_width, raw_target_height)
            ):
                raise ComfyAdapterError("H3 upscale dimension pin is invalid")
            base_width, base_height = int(raw_base_width), int(raw_base_height)
            if (int(raw_target_width), int(raw_target_height)) != (base_width * 2, base_height * 2):
                raise ComfyAdapterError("H3 upscale dimension pin is inconsistent")

        try:
            capabilities = await self.adapter.capabilities()
            runtime_ready = comfy_h3_ultimate_upscale_certified(capabilities)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ComfyAdapterError("H3 latent upscale runtime capability is unavailable") from exc
        if not runtime_ready:
            raise ComfyAdapterError("H3 latent upscale runtime capability is unavailable")

        try:
            return inject_h3_ultimate_upscale(
                graph,
                enabled=True,
                profile=H3_UPSCALE_PROFILE_V2,
                base_width=base_width,
                base_height=base_height,
            )
        except H3ExecutionError as exc:
            raise ComfyAdapterError(str(exc)) from exc

    async def heartbeat_once(self) -> str | None:
        """Persist one process liveness marker on the configured interval."""

        recorder = getattr(self.heartbeat_store, "record_heartbeat", None)
        if recorder is None:
            return None
        now = time.monotonic()
        if self._last_worker_heartbeat and now - self._last_worker_heartbeat < self.config.worker_heartbeat_seconds:
            return None
        try:
            result = recorder(self.config.worker_id, datetime.now(timezone.utc))
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            # Heartbeat persistence is an observability signal, not a lease
            # transition.  A transient database error must not stop job
            # processing; the API naturally degrades when the pool-wide
            # latest durable heartbeat becomes stale.  Never log the
            # exception text because drivers can include connection details.
            self.worker_heartbeat_failures += 1
            self._last_worker_heartbeat = now
            _LOG.warning("worker heartbeat write failed; health will remain degraded until a later heartbeat succeeds")
            return None
        self._last_worker_heartbeat = now
        return self.config.worker_id

    async def run_prompt_once(self, *, _review_remote_only: bool = False) -> str | None:
        """Claim and process one durable Prompt Assistant job, if configured."""

        if self.llm_store is None:
            return None
        # Production PromptStores expose separate claim/process seams.  Claim
        # here (rather than delegating to ``process_next``) so Canvas Agent
        # work can be bounded from the persisted creation timestamp while all
        # other prompt purposes retain their historical processing path.
        claimer = getattr(self.llm_store, "claim_job", None)
        processor = getattr(self.llm_store, "process_job", None)
        if callable(claimer) and callable(processor):
            claim_options = {"_review_remote_only": True} if _review_remote_only else {}
            claimed = await claimer(self.scope, worker_id=self.config.worker_id, **claim_options)
            if claimed is None:
                return None
            process_options = {"_review_remote_only": True} if _review_remote_only else {}
            if not is_canvas_prompt_job(claimed):
                processed = await processor(self.scope, claimed.job_id, worker_id=self.config.worker_id, **process_options)
                return None if processed is None else processed.job_id

            recovery_requested_at = getattr(claimed, "history_recovery_requested_at", None)
            deadline_job = (
                claimed.model_copy(update={"created_at": recovery_requested_at})
                if recovery_requested_at is not None else claimed
            )
            deadline = canvas_prompt_deadline(
                deadline_job,
                timeout_seconds=self.config.canvas_prompt_deadline_seconds,
            )

            async def _terminalize_timeout() -> Any:
                terminal = await self._terminalize_canvas_prompt_failure(
                    claimed,
                    failure_code="provider_timeout",
                )
                # Provider/runtime teardown is intentionally ordered after the
                # durable CAS.  Even when the post-CAS hydration read times
                # out, the row update has already fenced the old provider
                # lease, so cleanup remains safe and best effort.
                if terminal is None or getattr(terminal, "error_code", None) == "provider_timeout":
                    try:
                        await self._await_prompt_cleanup(
                            self._cancel_prompt_provider_best_effort(claimed.job_id)
                        )
                    except TimeoutError:
                        pass
                return terminal

            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0:
                terminal = await _terminalize_timeout()
                return getattr(terminal, "job_id", claimed.job_id)

            provider_task = asyncio.create_task(
                processor(self.scope, claimed.job_id, worker_id=self.config.worker_id, **process_options)
            )
            try:
                done, _pending = await asyncio.wait({provider_task}, timeout=remaining)
                if provider_task in done:
                    # A provider task can become done at the same event-loop
                    # boundary as ``asyncio.wait``'s timeout.  Re-check the
                    # immutable, server-owned deadline before accepting even
                    # an already-completed result; a late result must take
                    # the same fenced timeout path as a pending task.
                    if datetime.now(timezone.utc) >= deadline:
                        terminal = await _terminalize_timeout()
                        # The task is already done, so drain its result only
                        # after the durable decision.  Never expose a late
                        # provider exception as the accepted job outcome.
                        self._consume_prompt_task_result(provider_task)
                        return getattr(terminal, "job_id", claimed.job_id)
                    try:
                        processed = provider_task.result()
                    except asyncio.CancelledError:
                        # A provider task can be cancelled independently (for
                        # example by a store-level DELETE).  Keep the same
                        # durable failure/fence contract as worker
                        # interruption, then swallow the late task outcome.
                        try:
                            await self._terminalize_canvas_prompt_failure(
                                claimed,
                                failure_code="worker_interrupted",
                            )
                        except Exception:
                            pass
                        self._consume_prompt_task_result(provider_task)
                        return claimed.job_id
                    except Exception:
                        # ``InMemoryPromptStore``/custom providers may raise a
                        # bare RuntimeError that the historical LLM seam did
                        # not classify.  Never leave the durable Canvas row
                        # running in that case; terminalize it through the
                        # same fenced CAS and suppress provider details.
                        try:
                            terminal = await self._terminalize_canvas_prompt_failure(
                                claimed,
                                failure_code="generation_failed",
                            )
                        except Exception:
                            terminal = None
                        self._consume_prompt_task_result(provider_task)
                        return getattr(terminal, "job_id", claimed.job_id)
                    # Result extraction itself is deliberately kept behind a
                    # second boundary check: custom stores may perform a
                    # synchronous finalization before returning the snapshot.
                    if datetime.now(timezone.utc) >= deadline:
                        terminal = await _terminalize_timeout()
                        return getattr(terminal, "job_id", claimed.job_id)
                    return None if processed is None else processed.job_id

                # Commit the terminal failure while the provider task is still
                # in flight.  Only after this CAS succeeds do we ask the
                # provider/runtime to tear down; a late response is fenced by
                # the incremented token and cannot create a draft/plan.
                try:
                    terminal = await _terminalize_timeout()
                except Exception:
                    # A database outage must not leave the provider coroutine
                    # orphaned.  The worker still propagates the timeout CAS
                    # error; this cancellation is only a best-effort cleanup
                    # because no terminal commit was confirmed.
                    provider_task.cancel()
                    try:
                        await asyncio.wait_for(asyncio.shield(provider_task), timeout=1.0)
                    except (asyncio.CancelledError, TimeoutError):
                        if not provider_task.done():
                            provider_task.add_done_callback(self._consume_prompt_task_result)
                    raise
                await self._drain_prompt_task(provider_task)
                return getattr(terminal, "job_id", claimed.job_id)
            except asyncio.CancelledError:
                try:
                    # The worker task may be cancelled while a provider is in
                    # flight.  Commit the durable failure first (bounded and
                    # shielded inside the helper), then ask the provider to
                    # cancel, and only then cancel/drain the local task.
                    await self._terminalize_canvas_prompt_failure(
                        claimed,
                        failure_code="worker_interrupted",
                    )
                except Exception:
                    # Preserve the caller's cancellation even if the durable
                    # store is temporarily unavailable; provider cleanup is
                    # still attempted below and the next recovery pass fences
                    # any stale lease.
                    pass
                try:
                    await self._await_prompt_cleanup(
                        self._cancel_prompt_provider_best_effort(claimed.job_id)
                    )
                except Exception:
                    pass
                await self._drain_prompt_task(provider_task)
                raise

        if _review_remote_only:
            return None

        # Compatibility path for injected stores that only expose the
        # historical combined ``process_next`` seam (typically tiny fakes).
        processor = getattr(self.llm_store, "process_next", None)
        if processor is None:
            return None
        # The durable LLM claim must use the configured worker identity.  A
        # process-local default would make lease ownership indistinguishable
        # after restart and would prevent fencing a stale worker.
        job = await processor(self.scope, worker_id=self.config.worker_id)
        return None if job is None else job.job_id

    @staticmethod
    def _consume_prompt_task_result(task: asyncio.Task[Any]) -> None:
        """Drain a detached timed-out provider task without exposing output."""

        try:
            if not task.cancelled():
                task.result()
        except BaseException:  # noqa: BLE001, S110 - detached provider result is intentionally opaque
            # The durable timeout row is already authoritative.  Provider
            # exceptions are intentionally not logged because they may carry
            # request/prompt details.
            pass

    async def _terminalize_canvas_prompt_failure(
        self,
        job: Any,
        *,
        failure_code: str,
        timeout: float = 1.0,
    ) -> Any | None:
        """Commit a bounded, fenced Canvas terminal failure.

        A worker shutdown/cancellation must not abandon the durable row while
        waiting on a slow database driver.  The terminalization coroutine is
        therefore run as a shielded task and detached after the one-second
        bound.  If the caller itself is cancelled, the second shielded wait
        gives the CAS one bounded opportunity to finish before the caller
        re-raises its original cancellation.
        """

        operation = asyncio.create_task(
            terminalize_canvas_prompt_timeout(
                self.llm_store,
                self.scope,
                job,
                failure_code=failure_code,
                worker_id=self.config.worker_id,
                fencing_token=getattr(job, "fencing_token", 0),
            )
        )
        try:
            try:
                return await asyncio.wait_for(asyncio.shield(operation), timeout=timeout)
            except asyncio.CancelledError:
                # Shield keeps the durable CAS alive after the outer worker
                # task receives cancellation.  Await it once more without
                # propagating that cancellation so provider teardown can be
                # ordered after the durable boundary.
                try:
                    return await asyncio.wait_for(asyncio.shield(operation), timeout=timeout)
                except (asyncio.CancelledError, TimeoutError):
                    return None
        except TimeoutError:
            return None
        finally:
            if operation.done():
                self._consume_prompt_task_result(operation)
            else:
                operation.add_done_callback(self._consume_prompt_task_result)

    async def _drain_prompt_task(self, task: asyncio.Task[Any], *, timeout: float = 1.0) -> None:
        """Cancel and drain a provider task without leaking late outcomes."""

        if task.done():
            self._consume_prompt_task_result(task)
            return
        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except BaseException:
            # A cancellation-resistant provider may finish with an ordinary
            # exception after the durable terminal CAS.  Its late outcome is
            # intentionally opaque and must never replace the worker's
            # lifecycle result or escape from this cleanup boundary.
            if not task.done():
                task.add_done_callback(self._consume_prompt_task_result)
            else:
                self._consume_prompt_task_result(task)

    async def _await_prompt_cleanup(self, awaitable: Any, *, timeout: float = 1.0) -> Any:
        """Bound timeout teardown even when its coroutine resists cancellation."""

        task = asyncio.ensure_future(awaitable)
        try:
            # Shield keeps a cancellation-resistant provider teardown from
            # delaying the worker past this bounded cleanup window.
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            if not task.done():
                task.cancel()
            task.add_done_callback(self._consume_prompt_task_result)
            raise
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
            task.add_done_callback(self._consume_prompt_task_result)
            raise

    async def _cancel_prompt_provider_best_effort(self, job_id: str) -> None:
        """Best-effort provider/runtime teardown after a durable timeout."""

        canceller = getattr(self.llm_store, "_cancel_provider_best_effort", None)
        getter = getattr(self.llm_store, "get_job", None)
        if not callable(canceller) or not callable(getter):
            return
        try:
            current = getter(self.scope, job_id)
            if inspect.isawaitable(current):
                current = await self._await_prompt_cleanup(current)
            result = canceller(self.scope, current)
            if inspect.isawaitable(result):
                # ``wait_for`` alone is not a hard bound when a provider
                # suppresses cancellation in its own teardown coroutine.  A
                # detached task plus ``asyncio.wait`` lets this worker return
                # after one second while still draining any eventual result.
                task = asyncio.ensure_future(result)
                try:
                    done, _pending = await asyncio.wait({task}, timeout=1.0)
                    if task in done:
                        task.result()
                    else:
                        task.cancel()
                        task.add_done_callback(self._consume_prompt_task_result)
                except asyncio.CancelledError:
                    if not task.done():
                        task.cancel()
                        task.add_done_callback(self._consume_prompt_task_result)
                    raise
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            # Teardown is best effort; the failed/fenced row remains the
            # source of truth even if provider cancellation is unavailable.
            return
        except Exception:
            return

    async def run_h3_once(self) -> str | None:
        """Process one durable H3 assistant job through the same worker lease."""

        if self.h3_store is None:
            return None
        processor = getattr(self.h3_store, "process_next", None)
        if processor is None:
            return None
        job = await processor(self.scope, worker_id=self.config.worker_id)
        return None if job is None else job.job_id

    async def run_moss_caption_once(self) -> bool:
        """Process one scoped MOSS caption item when a verified profile exists."""

        if self.moss_caption_processor is None:
            return False
        processor = getattr(self.moss_caption_processor, "process_next", None)
        if not callable(processor):
            return False
        result = processor(self.scope, worker_id=self.config.worker_id)
        if inspect.isawaitable(result):
            result = await result
        return bool(result)

    async def run_pipeline_once(self) -> str | None:
        """Claim/process one queued Pipeline stage with DB fencing."""
        if self.pipeline_store is None:
            return None
        processor = getattr(self.pipeline_store, "process_next", None)
        if processor is None:
            return None
        run = await processor(self.scope, worker_id=self.config.worker_id)
        return None if run is None else getattr(run, "pipeline_run_id", None)

    async def run_body_repair_once(self) -> str | None:
        """Process one durable Body Repair preprocessing stage."""

        if self.body_repair_processor is None:
            return None

        processor = getattr(self.body_repair_processor, "run_once", None)
        if not callable(processor):
            return None

        result = processor(self.config.worker_id)
        if inspect.isawaitable(result):
            result = await result

        return str(result) if result is not None else None

    async def _claim(self) -> Lease | None:
        # 受理済み有料taskの結果URLには期限がある。新規submitよりdueな
        # query-only復旧を先にclaimし、継続投入によるpoll/download飢餓を防ぐ。
        claimed = None
        reconciler = getattr(self.store, "claim_provider_reconcile_next", None)
        if callable(reconciler):
            claimed = reconciler(self.scope, self.config.worker_id)
            if inspect.isawaitable(claimed):
                claimed = await claimed
        if claimed is None:
            claimed = await self.store.claim_next(self.scope, self.config.worker_id)
        if claimed is None:
            return None
        if isinstance(claimed, Lease):
            return claimed
        run_id, worker_id, fencing_token, expires_at = claimed
        return Lease(run_id, worker_id, fencing_token, expires_at)

    async def _get(self, run_id: str):
        return await self.store.get_run(self.scope, run_id)

    async def _start(self, lease: Lease):
        # ``claim_provider_reconcile_next`` returns an already-running Run;
        # the worker must not attempt an illegal RUNNING -> RUNNING transition.
        current = await self._get(lease.run_id)
        current_status = getattr(current, "status", None)
        current_status = getattr(current_status, "value", current_status)
        # Provider reconciliation claims already-running remote-video rows;
        # an output-pending row is likewise a valid resume point after a
        # crash between provider completion and CAS/manifest publication.
        # Never issue a RUNNING -> RUNNING (or OUTPUT_PENDING -> RUNNING)
        # transition for those durable states.
        if current_status in {
            RunStatus.RUNNING,
            RunStatus.RUNNING.value,
            "running",
        } or (
            current_status == "output_pending"
            and (getattr(current, "executor_kind", None) == "remote_video" or (getattr(current, "provider_id", None), getattr(current, "model_id", None)) == ("bfl", "flux-3-image"))
        ):
            return current
        if isinstance(self.store, InMemoryRunQueue):
            return await self.store.start(self.scope, lease)
        return await self.store.transition(self.scope, lease.run_id, RunStatus.RUNNING, worker_id=lease.worker_id, fencing_token=lease.fencing_token)

    async def _heartbeat(self, lease: Lease):
        if isinstance(self.store, InMemoryRunQueue):
            return await self.store.heartbeat(self.scope, lease)
        expires = await self.store.heartbeat(self.scope, lease.run_id, lease.worker_id, lease.fencing_token)
        return Lease(lease.run_id, lease.worker_id, lease.fencing_token, expires)

    async def _set_progress(self, lease: Lease, progress: float):
        setter = getattr(self.store, "set_progress", None)
        if not callable(setter):
            return None
        if isinstance(self.store, InMemoryRunQueue):
            return await setter(self.scope, lease, progress)
        return await setter(
            self.scope,
            lease.run_id,
            lease.worker_id,
            lease.fencing_token,
            progress,
        )

    async def _set_prompt(self, lease: Lease, prompt_id: str):
        if isinstance(self.store, InMemoryRunQueue):
            return await self.store.set_prompt_id(self.scope, lease, prompt_id)
        return await self.store.set_prompt_id(self.scope, lease.run_id, lease.worker_id, lease.fencing_token, prompt_id)

    async def _mark_output_pending(self, lease: Lease):
        if isinstance(self.store, InMemoryRunQueue):
            return await self.store.mark_output_pending(self.scope, lease)
        return await self.store.mark_output_pending(self.scope, lease.run_id, lease.worker_id, lease.fencing_token)

    async def _complete(self, lease: Lease, output_version_id: str):
        if isinstance(self.store, InMemoryRunQueue):
            completed = await self.store.complete(self.scope, lease, output_version_id)
        else:
            completed = await self.store.complete(
                self.scope,
                lease.run_id,
                lease.worker_id,
                lease.fencing_token,
                output_version_id,
            )
        await self._notify_storyboard_completion(completed)
        return completed

    @staticmethod
    def _hook_method(hook: Any, names: tuple[str, ...]) -> Any | None:
        """注入されたcallbackまたは小さなhook objectから呼出しメソッドを解決する。"""

        if callable(hook):
            return hook
        for name in names:
            method = getattr(hook, name, None)
            if callable(method):
                return method
        return None

    @staticmethod
    def _hook_kwargs(method: Any, values: Mapping[str, Any]) -> dict[str, Any]:
        """狭いtest/production seamにもworker callbackを接続できるよう引数を絞る。"""

        try:
            parameters = inspect.signature(method).parameters.values()
        except (TypeError, ValueError):
            return dict(values)
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
            return dict(values)
        allowed = {parameter.name for parameter in parameters}
        return {key: value for key, value in values.items() if key in allowed}

    async def _notify_storyboard_completion(self, completed: Any) -> None:
        """既存Run完了をStoryboard automationへ一度だけ通知する。

        ``ingest_output``がCAS/OutputVersionとRunを確定した後に呼ばれる。
        hookの失敗はcanonicalな生成結果を巻き戻さず、次の既存worker tickで
        automation側がdurable stateから再開できるようにする。
        """

        method = self._hook_method(
            self.storyboard_automation_completion_hook,
            ("on_run_completed", "run_completed", "handle_completion"),
        )
        if method is None:
            return
        run_id = getattr(completed, "run_id", None)
        output_version_id = getattr(completed, "output_version_id", None)
        values = {
            "event_type": "run.completed",
            "scope": self.scope,
            "run": completed,
            "completed": completed,
            "run_id": run_id,
            "output_version_id": output_version_id,
        }
        try:
            result = method(**self._hook_kwargs(method, values))
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            # Run/OutputVersion/CASはすでに耐久化済み。provider/error本文をログへ
            # 出さず、bounded retryはautomation stateへ委ねる。
            _LOG.warning("Storyboard automation completion hook failed")

    async def run_storyboard_automation_due_once(self) -> None:
        """既存worker tickからdue設定を一度だけdispatchする。

        常駐schedulerや追加poll loopは作らず、callback未接続時は何もしない。
        dueのatomic claim・scope分離・冪等性は既存Sequence/store側の責務とする。
        """

        method = self._hook_method(
            self.storyboard_automation_due_hook,
            ("dispatch_due", "run_due", "on_schedule_due"),
        )
        if method is None:
            return
        values = {
            "event_type": "schedule.due",
            "scope": self.scope,
            "now": datetime.now(timezone.utc),
        }
        try:
            result = method(**self._hook_kwargs(method, values))
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            # due dispatch障害でimage/H3 queue処理を停止させない。
            _LOG.warning("Storyboard automation due hook failed")

    async def _ingest_output(self, lease: Lease, manifest: ExecutionManifest, asset_metadata: dict[str, Any]):
        """Bind CAS metadata and immutable lineage before completing the run."""

        identity = manifest.image_selection.reference_patch_identity if manifest.image_selection is not None else None
        if identity is not None:
            asset_metadata = {
                **asset_metadata,
                "metadata": {**dict(asset_metadata.get("metadata") or {}), "reference_patch_identity": identity.model_dump(mode="json")},
            }
        if isinstance(self.store, InMemoryRunQueue):
            completed = await self.store.ingest_output(self.scope, lease, manifest, asset_metadata)
        else:
            completed = await self.store.ingest_output(
                self.scope,
                lease.run_id,
                lease.worker_id,
                lease.fencing_token,
                manifest,
                asset_metadata,
            )
        # 通知は耐久完了後のみ。hookは失敗しても既存Runの成功を壊さない。
        await self._notify_storyboard_completion(completed)
        return completed

    async def _complete_runtime_artifact(self, lease: Lease, manifest: ExecutionManifest, artifact_receipt: dict[str, Any]):
        """RefModの検証済みreceiptを既存Runのfencing付き完了境界へ渡す。"""
        return await self.store.complete_runtime_artifact(
            self.scope, lease, manifest=manifest, artifact_receipt=artifact_receipt,
        )

    async def _project_generated_output(self, cas_object: Any) -> None:
        config = self.config.generated_output_projection
        if config is None:
            return
        try:
            output_path = await asyncio.to_thread(
                project_generated_output,
                self.storage,
                cas_object,
                config,
            )
        except Exception:
            # The Run/OutputVersion/CAS transaction is already durable.  This
            # projection is intentionally fail-soft and must never rewrite a
            # successful canonical output.
            _LOG.exception("Generated media projection failed after canonical completion")
            return
        if output_path is None or not config.backup_enabled:
            return
        try:
            await asyncio.to_thread(emit_backup_event, output_path, config)
        except Exception:
            # Do not log the local output path, inbox, repo, token or adapter
            # stderr.  BackupOrchestrator owns durable retry after an event is
            # accepted; a producer-side emission failure remains diagnosable
            # as a generic post-completion warning.
            _LOG.exception("Generated media backup event emission failed after canonical completion")

    async def _record_gallery_item_for_output(self, run: RunSnapshot, cas_object: Any, completed: Any) -> None:
        """Bind one durable output to external projections and Core Gallery idempotently."""

        from generation_studio.previs_video_worker import private_previs_output

        if private_previs_output(run):
            return
        await self._project_generated_output(cas_object)

        if self.core_store is None or not hasattr(self.core_store, "record_gallery_item"):
            return
        finder = getattr(self.core_store, "find_gallery_item_by_run", None)
        if callable(finder):
            existing = await finder(self.scope, run.run_id)
            if existing is not None:
                return
        batch_item = None
        resolver = getattr(self.core_store, "find_batch_item_by_run", None)
        if resolver is not None:
            batch_item = await resolver(self.scope, run.run_id)
        else:
            for batch in getattr(self.core_store, "batches", {}).values():
                batch_item = next((item for item in batch.items if item.run_id == run.run_id), None)
                if batch_item is not None:
                    break
        output_version_id = getattr(completed, "output_version_id", None) or getattr(run, "output_version_id", None)
        # CAS ingestion deduplicates by checksum and may return an existing
        # server Asset ID even though ``cas_object`` carries a fresh physical
        # object ID. Gallery foreign keys must use the canonical ID committed
        # by the Run/OutputVersion transaction, not the transient CAS ID.
        canonical_asset_id = next(iter(getattr(completed, "output_asset_ids", ()) or ()), None) or cas_object.asset_id
        gallery = GalleryItem(
            workspace_id=self.scope.workspace_id,
            project_id=self.scope.project_id,
            asset_id=canonical_asset_id,
            output_version_id=output_version_id,
            run_id=run.run_id,
            pattern_version_id=batch_item.pattern_version_id if batch_item else None,
            identity_version_id=batch_item.identity_version_id if batch_item else None,
            checksum=cas_object.checksum,
        )
        # Worker identities are trusted execution principals rather than
        # interactive editors; Core's public mutation guard intentionally
        # permits only owner/admin/editor roles.  Elevate only this narrowly
        # scoped, server-produced lineage write after the run lease has fenced
        # the output; no caller-controlled gallery payload crosses the seam.
        write_scope = self.scope if self.scope.can_write() else self.scope.model_copy(update={"role": MembershipRole.OWNER})
        await self.core_store.record_gallery_item(write_scope, gallery)

    async def _reconcile_canvas_completed(self, run: RunSnapshot, completed: Any) -> bool:
        """Project a durable completion into Canvas without changing Run state.

        Canvas is intentionally a recoverable projection over the canonical
        Run/OutputVersion rows.  The durable ingest has already committed by
        the time this hook runs; failures here are therefore logged and left
        for an idempotent retry rather than rolling back or quarantining the
        successful Run.  A missing/malformed output-version identity is not a
        safe reconciliation input and is ignored.
        """

        if self.canvas_store is None:
            return True
        output_version_id = getattr(completed, "output_version_id", None)
        # OutputVersion IDs are server-issued opaque IDs.  Keep this boundary
        # deliberately narrow so a malformed completion cannot cause the
        # Canvas resolver to inspect an arbitrary object.
        if not isinstance(output_version_id, str) or not re.fullmatch(
            r"outv_[A-Za-z0-9_-]{8,160}", output_version_id
        ):
            _LOG.warning("Canvas completion reconciliation skipped: output version identity is invalid")
            return False
        completed_status = getattr(completed, "status", None)
        completed_status_value = getattr(completed_status, "value", completed_status)
        if completed_status_value is not None and completed_status_value not in {
            RunStatus.SUCCEEDED,
            RunStatus.SUCCEEDED.value,
            "succeeded",
        }:
            _LOG.warning("Canvas completion reconciliation skipped: completion is not successful")
            return False
        run_id = getattr(run, "run_id", None)
        if not isinstance(run_id, str) or not run_id:
            _LOG.warning("Canvas completion reconciliation skipped: run identity is invalid")
            return False
        run_output_version_id = getattr(run, "output_version_id", None)
        if run_output_version_id is not None and run_output_version_id != output_version_id:
            _LOG.warning("Canvas completion reconciliation skipped: output version lineage is inconsistent")
            return False
        try:
            result = reconcile_canvas_bindings(
                self.scope,
                run_id=run_id,
                store=self.canvas_store,
            )
            if inspect.isawaitable(result):
                await result
            return True
        except asyncio.CancelledError:
            raise
        except Exception:
            # Canvas is a projection only.  Do not touch the already-successful
            # Run/OutputVersion/CAS/lease transaction when it is unavailable;
            # the same hook can safely run again after a worker restart.
            _LOG.exception("Canvas completion projection synchronization failed")
            return False

    async def reconcile_canvas_completed_runs(self) -> list[str]:
        """Retry Canvas projection for recently completed durable Runs.

        This is a bounded maintenance pass, not a new queue.  It intentionally
        uses the existing RunStore ``list_runs`` read API and the same
        idempotent completion hook as the immediate path.  A long interval
        prevents repeated ``pending`` notifications when the Canvas resolver
        is temporarily unavailable while still allowing a restarted worker to
        recover completions that committed immediately before its crash.
        """

        if self.canvas_store is None:
            return []
        lister = getattr(self.store, "list_runs", None)
        if not callable(lister):
            return []
        now = time.monotonic()
        budget = 4
        recovered: list[str] = []

        async def reconcile(run: Any) -> bool:
            status = getattr(run, "status", None)
            status_value = getattr(status, "value", status)
            if status_value not in {RunStatus.SUCCEEDED, RunStatus.SUCCEEDED.value, "succeeded"}:
                return True
            output_version_id = getattr(run, "output_version_id", None)
            if not isinstance(output_version_id, str) or not re.fullmatch(
                r"outv_[A-Za-z0-9_-]{8,160}", output_version_id
            ):
                return True
            if not await self._reconcile_canvas_completed(run, run):
                return False
            run_id = getattr(run, "run_id", None)
            if isinstance(run_id, str):
                recovered.append(run_id)
            return True

        # Retry one failed projection per tick without blocking forward paging.
        # Remove/rotate only after the await so cancellation keeps the item.
        attempted: set[str] = set()
        if self._canvas_reconcile_retry:
            run_id = next(iter(self._canvas_reconcile_retry))
            run = self._canvas_reconcile_retry[run_id]
            success = await reconcile(run)
            del self._canvas_reconcile_retry[run_id]
            if not success:
                self._canvas_reconcile_retry[run_id] = run
            attempted.add(run_id)
            budget -= 1

        if not self._canvas_reconcile_pending:
            if (self._canvas_reconcile_cursor is None and self._last_canvas_reconcile > 0
                    and now - self._last_canvas_reconcile < self.config.storage_reconcile_seconds):
                return recovered
            cursor = self._canvas_reconcile_cursor
            try:
                try:
                    result = lister(self.scope, limit=budget, cursor=cursor)
                except TypeError:
                    result = lister(self.scope)
                if inspect.isawaitable(result):
                    result = await result
                page, next_cursor = result if isinstance(result, tuple) else (result, None)
                self._canvas_reconcile_pending = list(page or ())
                self._canvas_reconcile_next_cursor = str(next_cursor) if next_cursor and next_cursor != cursor else None
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOG.exception("Canvas completion recovery read failed")
                return recovered

        while budget and self._canvas_reconcile_pending:
            run = self._canvas_reconcile_pending[0]
            run_id = getattr(run, "run_id", None)
            if not isinstance(run_id, str) or (run_id not in attempted and run_id not in self._canvas_reconcile_retry):
                if not await reconcile(run) and isinstance(run_id, str):
                    self._canvas_reconcile_retry[run_id] = run
            self._canvas_reconcile_pending.pop(0)
            budget -= 1

        if not self._canvas_reconcile_pending:
            self._canvas_reconcile_cursor = self._canvas_reconcile_next_cursor
            self._canvas_reconcile_next_cursor = None
            if self._canvas_reconcile_cursor is None:
                self._last_canvas_reconcile = time.monotonic()
        return recovered

    async def _sync_body_repair_completed(self, run: RunSnapshot, completed: Any) -> None:
        if run.purpose != "body_repair" or self.body_repair_store is None:
            return
        if getattr(completed, "status", None) == RunStatus.CANCELLED:
            await self._sync_body_repair_failed(run, "cancelled")
            return
        try:
            lineage = BodyRepairRunLineage.model_validate(
                run.request_json.get("body_repair_lineage")
            )
            output_version_id = getattr(completed, "output_version_id", None)
            if not isinstance(output_version_id, str):
                raise ValueError("completed repair has no output version")
            await self.body_repair_store.mark_completed(
                self.scope,
                plan_id=lineage.plan_id,
                run_id=run.run_id,
                output_version_id=output_version_id,
            )
        except Exception:
            # Projection sync must not retroactively invalidate a successfully
            # fenced Run/OutputVersion transaction.
            _LOG.exception("Body Repair completion projection synchronization failed")

    async def _sync_body_repair_failed(self, run: RunSnapshot, code: str) -> None:
        if run.purpose != "body_repair" or self.body_repair_store is None:
            return
        try:
            lineage = BodyRepairRunLineage.model_validate(
                run.request_json.get("body_repair_lineage")
            )
            await self.body_repair_store.mark_generation_failed(
                self.scope,
                plan_id=lineage.plan_id,
                run_id=run.run_id,
                code=code[:80],
                message=(
                    "Body Repair cancelled by user."
                    if code == "cancelled"
                    else "Body Repair generation failed."
                ),
            )
        except Exception:
            _LOG.exception("Body Repair failure projection synchronization failed")

    async def _fail(self, lease: Lease, reason: str, *, quarantine: bool = False):
        if isinstance(self.store, InMemoryRunQueue):
            return await self.store.fail(self.scope, lease, reason, quarantine=quarantine)
        return await self.store.fail(self.scope, lease.run_id, lease.worker_id, lease.fencing_token, reason, quarantine=quarantine)

    async def _cancel(self, lease: Lease):
        if isinstance(self.store, InMemoryRunQueue):
            cancelled = await self.store.cancel_with_lease(self.scope, lease)
        else:
            cancelled = await self.store.cancel_with_lease(
                self.scope, lease.run_id, lease.worker_id, lease.fencing_token,
            )
        if getattr(cancelled, "status", None) == RunStatus.CANCELLED:
            await self._sync_body_repair_failed(cancelled, "cancelled")
        return cancelled

    async def _prepare_h3_production_with_lease(
        self,
        run: Any,
        lease: Lease,
        graph: dict[str, Any],
        workflow_record: Any,
        manifest: ExecutionManifest,
    ) -> tuple[tuple[dict[str, Any], ExecutionManifest] | None, Lease]:
        """Keep the Run lease alive while H3 profile/input checks complete."""
        from generation_studio.h3_production_execution import prepare_execution

        return await self._comfy_call_with_lease(
            run.run_id,
            lease,
            lambda: prepare_execution(self, run, graph, workflow_record, manifest),
        )

    def _remote_heartbeat_interval(self) -> float:
        """Return a bounded interval that renews remote-generation leases.

        Remote providers can legitimately spend minutes awaiting a response,
        unlike Comfy polling where the normal progress loop renews the lease.
        Renew at most one third of the configured lease (and no less often
        than every five seconds) so a worker restart cannot reclaim a still
        running paid generation.  The in-memory fake and PostgreSQL store
        both expose ``lease_seconds``; malformed test doubles use the durable
        30-second default.
        """

        try:
            lease_seconds = float(getattr(self.store, "lease_seconds", 30.0))
        except (TypeError, ValueError):
            lease_seconds = 30.0
        if lease_seconds <= 0:
            lease_seconds = 30.0
        return max(0.05, min(lease_seconds / 3.0, 5.0))

    async def _comfy_call_with_lease(
        self,
        run_id: str,
        lease: Lease,
        operation: Callable[[], Any],
        *,
        prompt_id: str | None = None,
        operation_timeout: float | None = None,
    ) -> tuple[Any | None, Lease]:
        """Await one potentially slow Klein/Comfy operation under its lease.

        Comfy input upload, graph binding, and known-prompt query/output calls
        can each take longer than a short durable lease.  Submit is deliberately
        outside this monitor: after the POST starts, the caller must retain and
        persist any returned prompt handle before applying cancellation.  Keep
        this helper local to the Comfy execution path and reuse the existing
        heartbeat interval; it does not change queue lease configuration or
        introduce a second lease protocol.  ``None`` is returned after a
        durable cancellation so the caller stops before further work.
        """

        lease_ref = [lease]
        heartbeat_stop = asyncio.Event()
        cancellation_requested = asyncio.Event()
        fencing_lost = asyncio.Event()
        heartbeat_failed = asyncio.Event()

        current = await self._get(run_id)
        if current.cancel_requested or current.status == RunStatus.CANCELLED:
            if prompt_id:
                await self.adapter.cancel(prompt_id)
            if current.status != RunStatus.CANCELLED:
                await self._cancel(lease_ref[0])
            return None, lease_ref[0]
        # Fence and renew immediately before creating the operation task.  A
        # caller may have spent most of the lease in an earlier phase; waiting
        # for the sibling heartbeat's first interval would allow a stale
        # claimant to start a provider-side operation before the fence check.
        lease_ref[0] = await self._heartbeat(lease_ref[0])
        current = await self._get(run_id)
        if current.cancel_requested or current.status == RunStatus.CANCELLED:
            if prompt_id:
                await self.adapter.cancel(prompt_id)
            if current.status != RunStatus.CANCELLED:
                await self._cancel(lease_ref[0])
            return None, lease_ref[0]

        async def maintain_lease() -> None:
            interval = self._remote_heartbeat_interval()
            while not heartbeat_stop.is_set():
                try:
                    await asyncio.wait_for(heartbeat_stop.wait(), timeout=interval)
                    return
                except asyncio.TimeoutError:
                    pass
                if heartbeat_stop.is_set():
                    return
                try:
                    lease_ref[0] = await self._heartbeat(lease_ref[0])
                    current = await self._get(run_id)
                except FencingError:
                    fencing_lost.set()
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    heartbeat_failed.set()
                    return
                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                    cancellation_requested.set()
                    return

        async def run_operation() -> Any:
            if operation_timeout is None:
                return await operation()
            try:
                return await asyncio.wait_for(operation(), timeout=operation_timeout)
            except asyncio.TimeoutError as exc:
                # Preserve the existing server-owned failure code through the
                # Comfy diagnostic projection and Run failure boundary.  The
                # old direct poll path passed this code to ``_fail`` explicitly;
                # wrapping the call must not turn it into the generic exception
                # class name.
                raise ComfyAdapterError(
                    "comfy_progress_timeout",
                    code="comfy_progress_timeout",
                ) from exc

        operation_task = asyncio.create_task(run_operation())
        heartbeat_task = asyncio.create_task(maintain_lease())
        try:
            while True:
                done, _ = await asyncio.wait(
                    (operation_task, heartbeat_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if fencing_lost.is_set():
                    await self._stop_remote_task(operation_task)
                    raise FencingError("Comfy lease was fenced during operation")
                if cancellation_requested.is_set():
                    await self._stop_remote_task(operation_task)
                    try:
                        current = await self._get(run_id)
                        if prompt_id:
                            await self.adapter.cancel(prompt_id)
                        if current.status != RunStatus.CANCELLED:
                            await self._cancel(lease_ref[0])
                    except FencingError:
                        pass
                    return None, lease_ref[0]
                if heartbeat_failed.is_set():
                    await self._stop_remote_task(operation_task)
                    raise ComfyAdapterError("Comfy lease heartbeat failed")
                if operation_task in done:
                    try:
                        result = await operation_task
                    except ComfyAdapterError as exc:
                        # A transport error after the preflight renewal still
                        # carries the latest lease into a bounded query retry.
                        # Do not expose this internal lease detail to callers
                        # or logs; it is consumed only by the worker boundary.
                        setattr(exc, "lease", lease_ref[0])
                        raise
                    return result, lease_ref[0]
                await self._stop_remote_task(operation_task)
                raise ComfyAdapterError("Comfy lease loop stopped")
        finally:
            heartbeat_stop.set()
            await self._stop_remote_task(heartbeat_task)
            await self._stop_remote_task(operation_task)

    async def _submit_h3_turbo_with_lease(
        self, run_id: str, lease: Lease, graph: Mapping[str, Any], manifest: Any,
    ) -> tuple[Any, Lease]:
        """Keep the lease alive during POST without dropping an accepted handle.

        Expired Turbo runs without a durable prompt are quarantined by queue
        recovery. A failed or interrupted POST is therefore never replayed.
        """
        lease_ref = [lease]
        stop = asyncio.Event()
        lost = asyncio.Event()
        heartbeat_error = asyncio.Event()

        async def maintain() -> None:
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self._remote_heartbeat_interval())
                    return
                except asyncio.TimeoutError:
                    pass
                try:
                    lease_ref[0] = await self._heartbeat(lease_ref[0])
                except FencingError:
                    lost.set()
                    return
                except Exception:
                    heartbeat_error.set()
                    return

        task = asyncio.create_task(maintain())
        try:
            try:
                submission = await self.adapter.submit(graph, manifest)
            except Exception as exc:
                if lost.is_set():
                    raise FencingError("H3 Turbo submission lost its lease") from exc
                error = ComfyAdapterError("H3 Turbo submission outcome is unknown",
                                          code="h3_turbo_submission_uncertain")
                error.lease = lease_ref[0]
                raise error from exc
            if lost.is_set() or heartbeat_error.is_set():
                # The accepted handle cannot safely be written without its
                # fence; recovery quarantines the unbound Run rather than POST.
                raise FencingError("H3 Turbo submission lease could not be renewed")
            return submission, lease_ref[0]
        finally:
            stop.set()
            await self._stop_remote_task(task)

    async def _submit_saved_refmod(self, run, lease, graph, manifest):
        """保存済みRefModの実行IDをPOST前に固定する。"""
        from uuid import uuid4

        submit = getattr(self.adapter, "submit_reserved", None)
        if not callable(submit):
            raise ComfyAdapterError("Saved RefMod requires reserved Comfy prompt IDs")
        lease = await self._heartbeat(lease)
        current = await self._get(run.run_id)
        if current.cancel_requested or current.status == RunStatus.CANCELLED:
            if current.status != RunStatus.CANCELLED:
                await self._cancel(lease)
            return None, lease
        prompt_id = str(uuid4())
        await self._set_prompt(lease, prompt_id)
        try:
            submission, lease = await self._comfy_call_with_lease(
                run.run_id, lease, lambda: submit(graph, manifest, prompt_id=prompt_id),
                prompt_id=prompt_id,
            )
        except ComfyAdapterError as exc:
            if not exc.retryable:
                raise
            # 受付の有無が不明ならlease expiry後に保存したIDを照会する。
            _LOG.warning("Saved RefMod submission requires reconciliation for %s", run.run_id)
            return None, lease
        if submission is not None and submission.prompt_id != prompt_id:
            raise ComfyAdapterError("Saved RefMod reserved prompt ID mismatch")
        return submission, lease

    async def _retry_known_prompt_read(
        self,
        run_id: str,
        lease: Lease,
        operation: Callable[[], Any],
        *,
        prompt_id: str,
        started: float,
        retry_attempts_used: int,
        max_seconds: float | None = None,
    ) -> tuple[Any | None, Lease, int]:
        """Retry one known-prompt Comfy read within existing poll bounds."""

        retry_attempts = retry_attempts_used
        deadline_seconds = self.config.max_poll_seconds if max_seconds is None else max_seconds
        while True:
            if time.monotonic() - started >= deadline_seconds:
                raise ComfyAdapterError(
                    "comfy_progress_timeout",
                    code="comfy_progress_timeout",
                )
            try:
                result, lease = await self._comfy_call_with_lease(
                    run_id,
                    lease,
                    operation,
                    prompt_id=prompt_id,
                    operation_timeout=max(
                        0.0,
                        deadline_seconds - (time.monotonic() - started),
                    ),
                )
                return result, lease, retry_attempts
            except ComfyAdapterError as exc:
                lease = (getattr(exc, "lease", None) or lease)
                if not bool(getattr(exc, "retryable", False)):
                    raise
                retry_attempts += 1
                elapsed = time.monotonic() - started
                if elapsed >= deadline_seconds or retry_attempts >= self.config.max_poll_attempts:
                    raise
                remaining = deadline_seconds - elapsed
                delay = min(max(self.config.poll_seconds, 0.05), remaining)
                if delay <= 0:
                    raise

                async def wait_for_retry() -> bool:
                    await asyncio.sleep(delay)
                    return True

                active, lease = await self._comfy_call_with_lease(
                    run_id,
                    lease,
                    wait_for_retry,
                    prompt_id=prompt_id,
                )
                if active is None:
                    return None, lease, retry_attempts

    async def _resolve_image_provider(self, provider_id: str | None, model_id: str | None) -> Any | None:
        """Resolve exactly one worker-owned provider for an immutable pin.

        The registry interface intentionally stays tiny: production uses the
        formal ``ImageProviderRegistry.resolve`` method, while tests and older
        deployments may inject a mapping or a ``get``/``resolve_provider``
        method.  Every branch still validates the returned adapter's public
        ``provider_id`` and ``model_id`` against the manifest.  A provider
        with the right family but a different model can therefore never be an
        implicit fallback.
        """

        if not isinstance(provider_id, str) or not provider_id or not isinstance(model_id, str) or not model_id:
            return None
        registry = self.image_provider_registry
        candidate: Any | None = None
        if registry is not None:
            resolver = getattr(registry, "resolve", None)
            if not callable(resolver):
                resolver = getattr(registry, "resolve_provider", None)
            if callable(resolver):
                # Resolve the immutable pair only.  A provider-only lookup
                # would silently route a queued model to a deployment
                # default, so signature-compatible registry implementations
                # must still receive both IDs.
                try:
                    value = resolver(provider_id, model_id)
                except TypeError:
                    try:
                        value = resolver(provider_id=provider_id, model_id=model_id)
                    except TypeError:
                        value = None
                except Exception:
                    value = None
                if inspect.isawaitable(value):
                    try:
                        value = await value
                    except Exception:
                        value = None
                candidate = value
            if candidate is None:
                getter = getattr(registry, "get", None)
                if callable(getter):
                    for key in ((provider_id, model_id), f"{provider_id}:{model_id}"):
                        try:
                            value = getter(key)
                        except TypeError:
                            try:
                                value = getter(provider_id, model_id)
                            except (TypeError, KeyError, LookupError):
                                value = None
                        except (KeyError, LookupError):
                            value = None
                        except Exception:
                            value = None
                        if inspect.isawaitable(value):
                            try:
                                value = await value
                            except Exception:
                                value = None
                        if value is not None:
                            candidate = value
                            break
            if candidate is None and isinstance(registry, Mapping):
                candidate = registry.get((provider_id, model_id)) or registry.get(f"{provider_id}:{model_id}")
        else:
            # Legacy adapter: only the one injected provider is available.
            candidate = self.image_provider

        # A registry may return a small wrapper carrying the provider under a
        # ``provider``/``adapter`` field.  Unwrap only these server-owned
        # shapes; never accept a client-provided callable or arbitrary object.
        if candidate is not None and not callable(getattr(candidate, "generate", None)):
            for name in ("provider", "adapter", "image_provider"):
                wrapped = getattr(candidate, name, None)
                if callable(getattr(wrapped, "generate", None)):
                    candidate = wrapped
                    break
        if candidate is None or not callable(getattr(candidate, "generate", None)):
            return None
        configured_provider = getattr(candidate, "provider_id", None)
        configured_model = getattr(candidate, "model_id", None)
        if self.image_provider_registry is None and candidate is self.image_provider and configured_provider is None and configured_model is None:
            # Explicit legacy constructor adapters predating the provider
            # identity properties are still supported.  They are not exposed
            # through the production registry; the immutable manifest remains
            # the only routing pin for this compatibility boundary.
            return candidate
        if configured_provider != provider_id or configured_model != model_id:
            return None
        return candidate

    async def _resolve_remote_video_provider(self, provider_id: str | None, model_id: str | None) -> Any | None:
        """Resolve one exact worker-owned remote-video provider/model pair.

        The MiniMax registry is deliberately separate from image providers.
        Resolution accepts the small ``resolve``/``get`` seams used by fake
        tests and the production ``RemoteVideoProviderRegistry``.  No live
        environment default is consulted when a manifest carries a pin.
        """

        if provider_id != _MINIMAX_REMOTE_VIDEO_PROVIDER or model_id != _MINIMAX_REMOTE_VIDEO_MODEL:
            return None
        registry = self.remote_video_provider_registry
        candidate: Any | None = None
        if registry is not None:
            resolver = getattr(registry, "resolve", None) or getattr(registry, "resolve_provider", None)
            if callable(resolver):
                try:
                    candidate = resolver(provider_id, model_id)
                except TypeError:
                    try:
                        candidate = resolver(provider_id=provider_id, model_id=model_id)
                    except TypeError:
                        candidate = None
                except Exception:
                    candidate = None
                if inspect.isawaitable(candidate):
                    try:
                        candidate = await candidate
                    except Exception:
                        candidate = None
            if candidate is None:
                getter = getattr(registry, "get", None)
                if callable(getter):
                    for key in ((provider_id, model_id), f"{provider_id}:{model_id}", provider_id):
                        try:
                            candidate = getter(key)
                        except TypeError:
                            try:
                                candidate = getter(provider_id, model_id)
                            except Exception:
                                candidate = None
                        except Exception:
                            candidate = None
                        if inspect.isawaitable(candidate):
                            try:
                                candidate = await candidate
                            except Exception:
                                candidate = None
                        if candidate is not None:
                            break
            if candidate is None and isinstance(registry, Mapping):
                candidate = registry.get((provider_id, model_id)) or registry.get(f"{provider_id}:{model_id}")
        else:
            candidate = self.remote_video_provider

        # A deployment may wrap an adapter in a provider/adapter field.  Only
        # unwrap these server-owned names; never accept a client callable.
        if candidate is not None and not all(callable(getattr(candidate, name, None)) for name in ("submit", "query")):
            for name in ("provider", "adapter", "remote_video_provider"):
                wrapped = getattr(candidate, name, None)
                if wrapped is not None and all(callable(getattr(wrapped, method, None)) for method in ("submit", "query")):
                    candidate = wrapped
                    break
        if candidate is None or not all(callable(getattr(candidate, name, None)) for name in ("submit", "query")):
            return None
        # ``download`` is the canonical output transport.  A narrowly named
        # ``fetch_output`` compatibility seam is accepted for migration fakes;
        # arbitrary byte/file methods are intentionally not guessed.
        if not callable(getattr(candidate, "download", None)) and not callable(getattr(candidate, "fetch_output", None)):
            return None
        configured_provider = getattr(candidate, "provider_id", None)
        configured_model = getattr(candidate, "model_id", None)
        if self.remote_video_provider_registry is None and candidate is self.remote_video_provider and configured_provider is None and configured_model is None:
            # Explicit fake injection predating identity attributes remains a
            # valid test seam; production registry adapters must expose both
            # immutable identity fields below.
            return candidate
        if configured_provider != provider_id or configured_model != model_id:
            return None
        return candidate

    async def _provider_lifecycle_call(self, method_name: str, lease: Lease, *args: Any, **kwargs: Any) -> Any:
        """Invoke a fenced provider-state primitive on either queue store.

        The in-memory and PostgreSQL stores intentionally expose the same
        semantic operation with different lease argument shapes.  Keeping the
        adaptation here lets worker fake tests exercise the exact fenced CAS
        without bypassing the repository boundary.
        """

        method = getattr(self.store, method_name, None)
        if not callable(method):
            raise ComfyAdapterError(f"remote provider state primitive is unavailable: {method_name}")
        if isinstance(self.store, InMemoryRunQueue):
            result = method(self.scope, lease, *args, **kwargs)
        else:
            result = method(self.scope, lease.run_id, lease.worker_id, lease.fencing_token, *args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def _mark_provider_submitting(self, lease: Lease, *, next_reconcile_at: datetime | None = None) -> Any:
        return await self._provider_lifecycle_call(
            "mark_provider_submitting",
            lease,
            next_reconcile_at=next_reconcile_at,
        )

    async def _bind_provider_generation(
        self,
        lease: Lease,
        provider_generation_id: str,
        *,
        provider_generation_state: str = "submitted",
        next_reconcile_at: datetime | None = None,
    ) -> Any:
        return await self._provider_lifecycle_call(
            "bind_provider_generation",
            lease,
            provider_generation_id,
            provider_generation_state=provider_generation_state,
            next_reconcile_at=next_reconcile_at,
        )

    async def _record_provider_observation(
        self,
        lease: Lease,
        provider_generation_state: str,
        *,
        provider_generation_id: str | None = None,
        next_reconcile_at: datetime | None = None,
    ) -> Any:
        return await self._provider_lifecycle_call(
            "record_provider_observation",
            lease,
            provider_generation_state,
            provider_generation_id=provider_generation_id,
            next_reconcile_at=next_reconcile_at,
        )

    async def _defer_provider_reconcile(
        self,
        lease: Lease,
        next_reconcile_at: datetime,
        *,
        provider_generation_id: str | None = None,
    ) -> Any:
        return await self._provider_lifecycle_call(
            "defer_provider_reconcile",
            lease,
            next_reconcile_at,
            provider_generation_id=provider_generation_id,
        )

    async def _mark_provider_submit_uncertain(self, lease: Lease) -> Any:
        """Persist the POST/task-id uncertainty state before quarantine.

        Newer stores expose a dedicated primitive.  During the rolling
        migration, fall back to a state-aware ``mark_provider_submitting``
        only when that signature is available; never fabricate a task ID or
        issue a second provider POST when the state cannot be persisted.
        """

        dedicated = getattr(self.store, "mark_provider_submit_uncertain", None)
        if callable(dedicated):
            return await self._provider_lifecycle_call("mark_provider_submit_uncertain", lease)
        method = getattr(self.store, "mark_provider_submitting", None)
        if callable(method):
            try:
                return await self._provider_lifecycle_call(
                    "mark_provider_submitting",
                    lease,
                    next_reconcile_at=datetime.now(timezone.utc),
                    state="submit_uncertain",
                )
            except TypeError:
                # The current migration store does not yet accept ``state``;
                # leave its already-durable ``submitting`` marker intact and
                # let the quarantine reason carry the uncertainty.
                return None
        return None

    @staticmethod
    async def _stop_remote_task(task: asyncio.Task[Any]) -> None:
        """Cancel and drain a provider/heartbeat task without leaking it."""

        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            # The owning lifecycle reports provider errors through its normal
            # failure transition.  Cleanup must never replace that outcome.
            pass

    async def _cancel_remote_provider(self, generation_id: str | None = None, *, provider: Any | None = None) -> None:
        """Best-effort cancellation used while a lease cancellation is pending."""

        cancel = getattr(provider if provider is not None else self.image_provider, "cancel", None)
        if not callable(cancel):
            return
        try:
            value = cancel(generation_id)
            if inspect.isawaitable(value):
                await value
        except asyncio.CancelledError:
            raise
        except Exception:
            # Cancellation is terminal at the run boundary even when a
            # provider's optional process-level cancellation hook is absent or
            # transiently unavailable.
            return

    async def _generate_remote_with_lease(
        self,
        run_id: str,
        request: ImageGenerationProviderRequest,
        lease_ref: list[Lease],
        *,
        provider: Any | None = None,
    ):
        """Await a remote provider while renewing/fencing its durable lease.

        Comfy runs renew in their progress loop.  A remote provider has no
        progress callbacks, so a sibling task renews the lease and observes a
        persisted cancellation request.  Both tasks are always drained in the
        ``finally`` block; a stale worker therefore cannot continue writing
        output after recovery/fencing.
        """

        provider = provider if provider is not None else self.image_provider
        if provider is None:
            raise ImageGenerationProviderError("image provider is unconfigured")
        heartbeat_stop = asyncio.Event()
        cancellation_requested = asyncio.Event()
        fencing_lost = asyncio.Event()
        heartbeat_failed = asyncio.Event()

        async def report_progress(value: float) -> None:
            if fencing_lost.is_set() or cancellation_requested.is_set():
                return
            try:
                await self._set_progress(lease_ref[0], value)
            except FencingError:
                fencing_lost.set()
                raise
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- progress UI must not replace the execution result
                # Progress evidence is best-effort. The lease heartbeat remains
                # authoritative for execution/fencing and must not be replaced
                # by a cosmetic progress write failure.
                return

        generate_with_progress = getattr(provider, "generate_with_progress", None)
        provider_task = asyncio.create_task(
            generate_with_progress(request, report_progress)
            if callable(generate_with_progress)
            else provider.generate(request)
        )

        async def maintain_lease() -> None:
            interval = self._remote_heartbeat_interval()
            while not heartbeat_stop.is_set():
                try:
                    await asyncio.wait_for(heartbeat_stop.wait(), timeout=interval)
                    return
                except asyncio.TimeoutError:
                    pass
                if heartbeat_stop.is_set():
                    return
                try:
                    lease_ref[0] = await self._heartbeat(lease_ref[0])
                    current = await self._get(run_id)
                except FencingError:
                    fencing_lost.set()
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    heartbeat_failed.set()
                    return
                if current.cancel_requested:
                    cancellation_requested.set()
                    return

        heartbeat_task = asyncio.create_task(maintain_lease())
        try:
            while True:
                done, _ = await asyncio.wait(
                    (provider_task, heartbeat_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if provider_task in done:
                    # Re-raise provider exceptions through the existing
                    # failure/quarantine path in ``_run_remote_image_once``.
                    return await provider_task
                if cancellation_requested.is_set():
                    await self._cancel_remote_provider(None, provider=provider)
                    await self._stop_remote_task(provider_task)
                    await self._cancel(lease_ref[0])
                    return None
                if fencing_lost.is_set():
                    await self._stop_remote_task(provider_task)
                    raise FencingError("remote image lease was fenced during generation")
                # A heartbeat task that exits for any other reason is a
                # fail-closed lease error; do not accept a paid response.
                await self._stop_remote_task(provider_task)
                message = "remote image lease heartbeat failed" if heartbeat_failed.is_set() else "remote image lease loop stopped"
                raise ImageGenerationProviderError(message)
        finally:
            heartbeat_stop.set()
            await self._stop_remote_task(heartbeat_task)
            # On worker shutdown/caller cancellation, terminate the provider
            # task as well.  The provider adapter drains its child process.
            await self._stop_remote_task(provider_task)

    async def _remote_video_call_with_lease(
        self,
        run_id: str,
        lease_ref: list[Lease],
        operation: Callable[[], Any],
        *,
        provider: Any,
        generation_id: str | None = None,
    ) -> Any | None:
        """Run one MiniMax submit/query/download call under fenced heartbeat.

        Provider operations are isolated in a task while a sibling renews the
        durable lease and observes cancellation.  A stale fence never accepts
        a late provider result; cancellation is acknowledged through the
        normal Run CAS before the provider task is drained.
        """

        operation_task = asyncio.create_task(operation())
        heartbeat_stop = asyncio.Event()
        cancellation_requested = asyncio.Event()
        fencing_lost = asyncio.Event()
        heartbeat_failed = asyncio.Event()

        async def maintain_lease() -> None:
            interval = self._remote_heartbeat_interval()
            while not heartbeat_stop.is_set():
                try:
                    await asyncio.wait_for(heartbeat_stop.wait(), timeout=interval)
                    return
                except asyncio.TimeoutError:
                    pass
                try:
                    lease_ref[0] = await self._heartbeat(lease_ref[0])
                    current = await self._get(run_id)
                except FencingError:
                    fencing_lost.set()
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    heartbeat_failed.set()
                    return
                if current.cancel_requested:
                    cancellation_requested.set()
                    return

        heartbeat_task = asyncio.create_task(maintain_lease())
        try:
            while True:
                done, _ = await asyncio.wait(
                    (operation_task, heartbeat_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                # If the heartbeat reports cancellation/fencing in the same
                # event-loop turn that the provider completes, the durable
                # lease outcome wins.  Accepting the provider result first
                # would let a stale worker publish a paid output after a
                # replacement worker reclaimed the Run.
                if fencing_lost.is_set():
                    await self._stop_remote_task(operation_task)
                    raise FencingError("remote video lease was fenced during provider operation")
                if cancellation_requested.is_set():
                    await self._cancel_remote_provider(generation_id, provider=provider)
                    await self._stop_remote_task(operation_task)
                    await self._cancel(lease_ref[0])
                    return None
                if heartbeat_failed.is_set():
                    await self._stop_remote_task(operation_task)
                    raise ComfyAdapterError("remote video lease heartbeat failed")
                if operation_task in done:
                    return await operation_task
                await self._stop_remote_task(operation_task)
                message = "remote video lease heartbeat failed" if heartbeat_failed.is_set() else "remote video lease loop stopped"
                raise ComfyAdapterError(message)
        finally:
            heartbeat_stop.set()
            await self._stop_remote_task(heartbeat_task)
            await self._stop_remote_task(operation_task)

    async def _wait_remote_video_poll(
        self,
        run_id: str,
        lease_ref: list[Lease],
        delay: float,
        *,
        provider: Any,
        generation_id: str | None = None,
    ) -> bool:
        """Sleep between remote queries while retaining the lease fence.

        Poll delays are bounded but a test/deployment may use a very short
        lease.  Renew in small chunks and observe cancellation so a paid
        provider task is never left untracked merely because backoff elapsed.
        ``False`` means the Run was cancelled (and is already terminalized by
        this helper); a fencing/heartbeat error is propagated to the caller.
        """

        try:
            remaining = max(0.0, float(delay))
        except (TypeError, ValueError):
            remaining = 0.0
        interval = self._remote_heartbeat_interval()
        while remaining > 0:
            chunk = min(remaining, max(0.05, interval))
            await asyncio.sleep(chunk)
            remaining -= chunk
            if remaining <= 0:
                break
            lease_ref[0] = await self._heartbeat(lease_ref[0])
            current = await self._get(run_id)
            if current.cancel_requested:
                await self._cancel_remote_provider(generation_id, provider=provider)
                await self._cancel(lease_ref[0])
                return False
        # Refresh immediately before the next provider call when a delay was
        # long enough to consume the configured lease.  This is idempotent and
        # keeps the operation's fencing token unchanged.
        lease_ref[0] = await self._heartbeat(lease_ref[0])
        current = await self._get(run_id)
        if current.cancel_requested:
            await self._cancel_remote_provider(generation_id, provider=provider)
            await self._cancel(lease_ref[0])
            return False
        return True

    @staticmethod
    def _record_value(record: Any, name: str, default: Any = None) -> Any:
        if isinstance(record, Mapping):
            return record.get(name, default)
        return getattr(record, name, default)

    def _role_ref_kv_manifest_provenance(self, run: RunSnapshot, manifest: ExecutionManifest) -> dict[str, Any] | None:
        from generation_studio.anima_role_ref_kv import (
            CLKARA_REVISION, OFFICIAL_REVISION, ROLE_REF_KV_EXPECTED_SHA256, ROLE_REF_KV_MODES,
            ROLE_REF_KV_SDPOSE, ROLE_REF_KV_VARIANTS,
            SDPOSE_CHECKPOINT, SDPOSE_CHECKPOINT_REVISION, SDPOSE_CHECKPOINT_SHA256,
        )

        request = run.request_json if isinstance(run.request_json, Mapping) else {}
        mode = _image_settings(request).get("reference_mode")
        if not isinstance(mode, str) or mode not in ROLE_REF_KV_MODES:
            return None
        identity_id, pose_id = self._role_ref_kv_inputs(run, manifest)
        pins = request["input_asset_checksums"]
        facts: dict[str, Any] = {
            "variant": mode,
            "adapter": {
                "filename": ROLE_REF_KV_VARIANTS[mode],
                "revision": CLKARA_REVISION if mode == ROLE_REF_KV_SDPOSE else OFFICIAL_REVISION,
                "expected_sha256": ROLE_REF_KV_EXPECTED_SHA256[mode],
            },
            "identity": {"asset_id": identity_id, "sha256": pins[identity_id]},
            "pose_structure": ({"asset_id": pose_id, "sha256": pins[pose_id]} if pose_id else None),
        }
        if mode == ROLE_REF_KV_SDPOSE:
            facts["pose_preprocessor"] = {
                "filename": SDPOSE_CHECKPOINT,
                "revision": SDPOSE_CHECKPOINT_REVISION,
                "expected_sha256": SDPOSE_CHECKPOINT_SHA256,
            }
        return facts

    def _manifest_for_workflow(self, run: RunSnapshot, record: Any, current: ExecutionManifest | None = None) -> ExecutionManifest:
        """Build a Comfy manifest from the exact verified registry record.

        A direct image submit may not have a Core manifest row yet (the queue
        only persists the immutable run request).  Once the worker resolves
        the active registry version, it must pin that record's hashes before
        posting to Comfy.  If a Core manifest already exists, the record and
        manifest must agree byte-for-byte on workflow identity; this catches a
        stale catalog/runtime pair instead of silently recompiling another
        checkpoint.
        """

        definition_id = self._record_value(record, "definition_id") or self._record_value(record, "workflow_definition_id")
        version_id = self._record_value(record, "version_id") or self._record_value(record, "workflow_version_id")
        definition_hash = self._record_value(record, "definition_hash") or self._record_value(record, "workflow_definition_hash")
        compiled_hash = self._record_value(record, "compiled_graph_hash") or self._record_value(record, "workflow_hash")
        compiler_version = self._record_value(record, "compiler_version")
        if not all(isinstance(value, str) and value for value in (definition_id, version_id, definition_hash, compiled_hash, compiler_version)):
            raise ComfyAdapterError("verified workflow record is incomplete")
        if current is not None and getattr(run, "manifest_id", None):
            if current.executor_kind != "comfy":
                raise ComfyAdapterError("run manifest executor does not match Comfy")
            if (current.workflow_definition_id, current.workflow_version_id, current.workflow_hash, current.compiled_graph_hash, current.compiler_version) != (
                definition_id,
                version_id,
                definition_hash,
                compiled_hash,
                compiler_version,
            ):
                raise ComfyAdapterError("run manifest workflow pin does not match registry")
            if getattr(run, "purpose", None) in IMAGE_RUN_PURPOSES:
                request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
                selection_payload = _image_selection_payload(request_json)
                if selection_payload is None:
                    selection_payload = request_json.get("semantic_image_selection") if isinstance(request_json, Mapping) else None
                try:
                    expected_selection = ImageExecutionSelection.model_validate(selection_payload)
                except (TypeError, ValueError) as exc:
                    raise ComfyAdapterError("run image selection is invalid") from exc
                actual_selection = getattr(current, "image_selection", None)
                if actual_selection is None or actual_selection.model_dump(mode="json") != expected_selection.model_dump(mode="json"):
                    raise ComfyAdapterError("run manifest image selection does not match request")
                expected_input_checksums = request_json.get("input_asset_checksums", {})
                if not isinstance(expected_input_checksums, Mapping):
                    raise ComfyAdapterError("run input checksum pin is invalid")
                if dict(getattr(current, "input_asset_checksums", {}) or {}) != dict(expected_input_checksums):
                    raise ComfyAdapterError("run manifest input checksums do not match request")
            role_ref_facts = self._role_ref_kv_manifest_provenance(run, current)
            if role_ref_facts is not None and current.provenance.get("anima_role_ref_kv") != role_ref_facts:
                raise ComfyAdapterError("run manifest Role Ref KV provenance does not match request")
            return current
        # ``current`` may be the deterministic manifest assembled by
        # ``_manifest_for_run`` for a direct submit (there is no Core manifest
        # row yet).  Reuse it as the base so its already-merged Variation
        # provenance survives the workflow-registry pin below.
        base = current or self._manifest(run)
        values = base.model_dump(mode="python")
        values.update(
            {
                "executor_kind": "comfy",
                "workflow_definition_id": definition_id,
                "workflow_version_id": version_id,
                "workflow_hash": definition_hash,
                "compiled_graph_hash": compiled_hash,
                "compiler_version": compiler_version,
            }
        )
        if _is_flux3_klein_image_request(run.request_json if isinstance(run.request_json, Mapping) else {}):
            try:
                values["provenance"] = {
                    **dict(values.get("provenance") or {}),
                    "flux3_klein": flux3_klein_manifest_provenance(
                        run.request_json if isinstance(run.request_json, Mapping) else {},
                        manifest=values,
                        status="pending",
                    ),
                }
            except Flux3KleinPromptCaptureError as exc:
                error = ComfyAdapterError(str(exc))
                error.code = exc.code
                raise error from exc
        if _is_qwen_image21_comfy_image_request(run.request_json if isinstance(run.request_json, Mapping) else {}):
            from generation_studio.qwen_image21_comfy_execution import (
                QwenImage21ComfyExecutionError,
                qwen_image21_comfy_manifest_provenance,
            )

            try:
                values["provenance"] = {
                    **dict(values.get("provenance") or {}),
                    "qwen_image21_comfy": qwen_image21_comfy_manifest_provenance(
                        run.request_json if isinstance(run.request_json, Mapping) else {},
                        manifest=values,
                        status="pending",
                    ),
                }
            except QwenImage21ComfyExecutionError as exc:
                error = ComfyAdapterError(str(exc))
                error.code = exc.code
                raise error from exc
        manifest = ExecutionManifest(**values)
        role_ref_facts = self._role_ref_kv_manifest_provenance(run, manifest)
        if role_ref_facts is not None:
            values["provenance"] = {**dict(values.get("provenance") or {}), "anima_role_ref_kv": role_ref_facts}
            manifest = ExecutionManifest(**values)
        return manifest

    async def _bind_image_graph(
        self,
        graph: dict[str, Any],
        request_json: Mapping[str, Any],
        *,
        runtime_bindings: Mapping[str, Any] | None,
        reference_image_name: str | None = None,
        reference_image_names: Sequence[str] | None = None,
        pose_image_name: str | None = None,
        source_image_name: str | None = None,
        mask_image_name: str | None = None,
        source_dimensions: tuple[int, int] | None = None,
        mask_dimensions: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Bind immutable image settings to a verified Comfy graph.

        The formal binder owns node IDs and live enum/path validation.  This
        worker adapter intentionally passes only the resolved server selection
        envelope and typed settings; it never accepts a browser graph or a
        filesystem checkpoint name.  A missing binder is a hard failure for a
        catalog image run, while old fake workers without a selection retain
        their historical graph fixture.
        """

        # The same semantic image request can target the standard SDXL graph
        # or the local Anima graph.  The immutable workflow runtime bindings
        # identify Anima by its UNETLoader ``unet_name`` slot; never infer it
        # from a browser label or silently fall back to SDXL.
        checkpoint_binding = runtime_bindings.get("checkpoint") if isinstance(runtime_bindings, Mapping) else None
        is_moss = _is_moss_image_image_request(request_json, runtime_bindings, graph)
        moss_selection = _image_selection_payload(request_json)
        moss_profile = resolve_moss_image_profile(moss_selection) if isinstance(moss_selection, Mapping) else None
        is_kaloscope_reference = bool(is_moss and moss_profile is not None and moss_profile.is_kaloscope_reference)
        is_moss_snapref = bool(is_moss and moss_profile is not None and moss_profile.is_snapref)
        is_flux3_klein = _is_flux3_klein_image_request(request_json, runtime_bindings, graph)
        is_ph3 = _is_ph3_image_request(request_json, graph)
        is_qwen21 = _is_qwen_image21_comfy_image_request(request_json, runtime_bindings, graph)
        is_anima = (
            isinstance(checkpoint_binding, Mapping)
            and checkpoint_binding.get("input") == "unet_name"
            and not is_flux3_klein
            and not is_moss and not is_ph3 and not is_qwen21
        )
        raw_input_asset_ids = request_json.get("input_asset_ids", ())
        input_asset_ids = tuple(raw_input_asset_ids or ()) if isinstance(raw_input_asset_ids, (list, tuple)) else (raw_input_asset_ids,)
        image_settings = _image_settings(request_json)
        try:
            if is_moss:
                semantics = _image_semantics(request_json)
                inpaint_assets = None
                if semantics.inpaint is not None:
                    raise ValueError("MOSS-Image does not support inpaint")
            elif is_flux3_klein or is_ph3:
                semantics = _image_semantics(request_json)
                inpaint_assets = None
                if semantics.inpaint is not None:
                    raise ValueError("FLUX 3 Image Klein does not support inpaint")
            elif is_qwen21:
                semantics = _image_semantics(request_json)
                inpaint_assets = None
                if semantics.inpaint is not None:
                    raise ValueError("Qwen-Image-2.1 Comfy does not support inpaint")
            elif is_anima:
                semantics = _image_semantics(request_json)
                inpaint_assets = None
            elif reference_image_name is not None:
                # A staged pose-structure image is a ControlNet reference,
                # not the source image of the local inpaint lane.  The input
                # asset remains durably pinned and was validated by the pose
                # staging helper before this binder call.
                semantics = _image_semantics(request_json)
                inpaint_assets = None
            else:
                semantics, inpaint_assets = _local_inpaint_asset_pair(request_json)
        except (TypeError, ValueError) as exc:
            code = (
                _UNSUPPORTED_FEATURE_COMBINATION_CODE
                if str(exc) == _LOCAL_REGIONAL_INPAINT_ERROR
                else "unsupported_reference_mode"
            )
            error = self._image_reference_error(code, str(exc))
            raise error from exc
        reference_settings_present = any(
            key in image_settings
            for key in (
                "reference_mode",
                "reference_patch_id",
                "reference_strength",
                "reference_start_percent",
                "reference_end_percent",
                "reference_v2_strength",
                "reference_v2_guidance",
                "reference_v2_end",
                "reference_v2_correction",
                "snapref_mode", "snapref_fidelity", *(f"snapref_strength_{i}" for i in range(1, 9)),
            )
        )
        if is_moss and not (is_kaloscope_reference or is_moss_snapref) and (
            input_asset_ids
            or reference_image_name is not None
            or (reference_image_names is not None and tuple(reference_image_names))
            or reference_settings_present
        ):
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "MOSS-Image does not accept reference images",
            )
        if is_kaloscope_reference and (
            len(input_asset_ids) != 1
            or reference_image_name is None
            or tuple(reference_image_names or ()) != (reference_image_name,)
            or reference_settings_present
        ):
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "Kaloscope requires one staged style-only reference image",
            )
        if is_moss_snapref and (
            len(tuple(reference_image_names or ())) != len(input_asset_ids)
            or reference_settings_present
        ):
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "SnapRef Moss staged inputs must match the Run order and reference mode",
            )
        if (is_flux3_klein or is_ph3) and input_asset_ids and reference_image_names is None:
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "Image model staged inputs are missing",
            )
        if (is_flux3_klein or is_ph3 or is_qwen21) and reference_image_names is not None and len(tuple(reference_image_names)) != len(input_asset_ids):
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "Image model staged inputs do not match the Run order",
            )
        from generation_studio.anima_role_ref_kv import ROLE_REF_KV_MODES

        if is_anima and image_settings.get("reference_mode") == "anima_snapref_v2s":
            if not 1 <= len(input_asset_ids) <= 8 or len(tuple(reference_image_names or ())) != len(input_asset_ids):
                raise self._image_reference_error("unsupported_reference_mode", "SnapRef v2s requires 1 to 8 ordered staged images")
        elif is_anima and image_settings.get("reference_mode") not in ROLE_REF_KV_MODES and len(input_asset_ids) > 1:
            raise self._image_reference_error("unsupported_reference_mode", "Only SnapRef v2s supports multiple Anima references")
        if is_anima and semantics.characters:
            raise self._image_reference_error(
                _UNSUPPORTED_FEATURE_COMBINATION_CODE,
                "Anima local image workflow does not support regional character conditioning",
            )
        if is_anima and semantics.inpaint is not None:
            raise self._image_reference_error("unsupported_reference_mode", "Anima local inpainting is not available")
        if not is_anima and not is_flux3_klein and not is_moss and not is_ph3 and not is_qwen21 and (
            reference_settings_present
            or (input_asset_ids and inpaint_assets is None and reference_image_name is None)
        ):
            error = ComfyAdapterError("unsupported_reference_mode")
            setattr(error, "code", "unsupported_reference_mode")
            raise error
        if not is_anima and not is_flux3_klein and not is_moss and not is_ph3 and not is_qwen21 and inpaint_assets is not None and (
            source_image_name is None
            or mask_image_name is None
            or source_dimensions is None
            or mask_dimensions is None
        ):
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "local inpaint source, mask, and dimensions were not staged",
            )
        from generation_studio.ph3_image_workflows import bind_ph3_image_graph
        if is_qwen21:
            from generation_studio.qwen_image21_comfy_workflows import bind_qwen_image21_comfy_graph
        binder = (
            bind_qwen_image21_comfy_graph
            if is_qwen21
            else bind_ph3_image_graph
            if is_ph3
            else
            _bind_moss_image_graph
            if is_moss
            else _bind_flux3_klein_image_graph
            if is_flux3_klein
            else _bind_anima_image_graph
            if is_anima
            else _bind_image_execution_graph
        )
        if binder is None:
            raise ComfyAdapterError("image workflow binder is unavailable")
        try:
            capabilities = await self.adapter.capabilities()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ComfyAdapterError("Comfy image capability inventory is unavailable") from exc
        if is_flux3_klein:
            from generation_studio.flux3_klein_readiness import runtime_dependency_readiness

            dependency_report = runtime_dependency_readiness(capabilities)
            if dependency_report.get("ready") is not True:
                error = ComfyAdapterError(
                    "FLUX3 Klein prompt upsampler runtime dependencies are unavailable"
                )
                error.code = "runtime_dependency_unavailable"
                raise error
        selection = _image_selection_payload(request_json)
        if selection is None:
            selection_id = request_json.get("image_model_selection_id")
            if isinstance(selection_id, str) and selection_id:
                selection = {"image_model_selection_id": selection_id}
            else:
                raise ComfyAdapterError("image model selection is missing")
        else:
            selection = _comfy_image_selection(selection)
        if (is_anima or is_flux3_klein or is_moss or is_ph3 or is_qwen21) and isinstance(request_json.get("provider_model_id"), str):
            # ``provider_model_id`` is server-owned concrete runtime data.  It
            # stays outside the frozen semantic manifest envelope, but the
            # local UNET graph binders need it to map the opaque ``imd_*``
            # token to the exact live enum/profile.
            selection = {**dict(selection), "provider_model_id": request_json["provider_model_id"]}
        settings = _comfy_image_settings(request_json)
        from generation_studio.comfy import comfy_lora_name_for_adapter
        from generation_studio.image_workflows import IMAGE_LORA_MAX_COUNT

        if any(
            isinstance(settings.get(f"lora_{slot}_id"), str)
            and settings.get(f"lora_{slot}_enabled", True) is not False
            and comfy_lora_name_for_adapter(settings[f"lora_{slot}_id"], capabilities) is None
            for slot in range(1, IMAGE_LORA_MAX_COUNT + 1)
        ):
            invalidate = getattr(self.adapter, "invalidate_capabilities", None)
            if callable(invalidate):
                invalidate()
                capabilities = await self.adapter.capabilities()
        # New catalog requests pin canonical dimensions at the top level.
        # Preserve those values when a legacy/narrow nested settings envelope
        # does not carry them so local inpaint cannot silently ignore the
        # requested canvas size.
        for dimension_name in ("width", "height"):
            if dimension_name in request_json:
                settings[dimension_name] = request_json[dimension_name]
        uses_kawai_reference = is_anima and reference_image_name is not None and settings.get("reference_patch_id") == INPAINT_ID and settings.get("reference_mode") not in ({"anima_snapref_char", "anima_snapref_v2s", "anima_ref_adapter_v2"} | ROLE_REF_KV_MODES)
        if selection.get("reference_patch_identity") is not None and not uses_kawai_reference:
            raise self._image_reference_error("anima_inpaint_identity_mismatch", "The recorded reference identity does not match this execution.")
        if uses_kawai_reference:
            try:
                # Missing historical receipt is unknown; a new execution must
                # return through the API's current-file preflight first.
                AnimaReferencePatchIdentity.model_validate(selection.get("reference_patch_identity"))
            except (TypeError, ValueError) as exc:
                raise self._image_reference_error("anima_inpaint_identity_missing", "Select Kawai Inpaint and create a new Run to verify the current weights.") from exc
        kwargs = {
            "selection": selection,
            "settings": settings,
            "capabilities": capabilities,
            # ``None`` means use the binder's code-owned default bindings;
            # passing an empty mapping is a materially different (and invalid)
            # explicit override for the Klein runtime.
            "runtime_bindings": runtime_bindings,
        }
        if is_anima:
            kwargs["reference_image_name"] = reference_image_name
            if image_settings.get("reference_mode") == "anima_snapref_v2s":
                kwargs["reference_image_names"] = tuple(reference_image_names or ())
            if settings.get("reference_mode") in ROLE_REF_KV_MODES:
                kwargs["pose_image_name"] = pose_image_name
        elif is_moss:
            if is_kaloscope_reference or is_moss_snapref:
                kwargs["semantics"] = semantics
                if is_kaloscope_reference:
                    kwargs["reference_image_name"] = reference_image_name
                kwargs["reference_image_names"] = tuple(reference_image_names or ())
                kwargs["reference_asset_ids"] = tuple(input_asset_ids)
        elif is_qwen21:
            from generation_studio.qwen_image21_comfy_execution import (
                QwenImage21ComfyExecutionError,
                validate_qwen_image21_comfy_envelope,
            )

            try:
                qwen_envelope = validate_qwen_image21_comfy_envelope(
                    request_json, input_asset_ids
                )
            except QwenImage21ComfyExecutionError as exc:
                error = ComfyAdapterError(str(exc))
                error.code = exc.code
                raise error from exc
            kwargs["semantics"] = semantics
            kwargs["settings"] = dict(qwen_envelope.settings)
            kwargs["reference_image_names"] = tuple(reference_image_names or ())
            kwargs["reference_dimensions"] = (
                {
                    "width": qwen_envelope.facts[0]["width"],
                    "height": qwen_envelope.facts[0]["height"],
                }
                if qwen_envelope.facts
                else None
            )
        elif is_flux3_klein or is_ph3:
            kwargs["semantics"] = semantics
            kwargs["reference_image_names"] = tuple(reference_image_names or ())
            # Keep the immutable Run input order paired with staged names so
            # neutral region prompt generation can resolve source assets to
            # ``ref_image_N`` without sorting or set-based reordering.
            kwargs["reference_asset_ids"] = tuple(input_asset_ids)
        else:
            kwargs["semantics"] = semantics
            if reference_image_name is not None:
                kwargs["reference_image_name"] = reference_image_name
        if not is_anima and not is_moss and not is_ph3 and inpaint_assets is not None:
            kwargs.update(
                {
                    "source_image_name": source_image_name,
                    "mask_image_name": mask_image_name,
                    "source_dimensions": source_dimensions,
                    "mask_dimensions": mask_dimensions,
                }
            )
        # Keep a small compatibility shim for early catalog binders that used
        # ``resolved_selection`` or omitted runtime_bindings when empty.
        try:
            try:
                value = binder(graph, **kwargs)
            except TypeError as first_error:
                if is_qwen21:
                    # The native binder must receive the typed semantics,
                    # staged names, and immutable reference dimensions;
                    # never retry with a reduced compatibility call.
                    raise self._image_reference_error(
                        "unsupported_reference_mode",
                        "Qwen-Image-2.1 Comfy binder cannot bind staged inputs",
                    ) from first_error
                if (is_flux3_klein or is_ph3) and reference_image_names:
                    # A dedicated Klein binder that cannot accept the ordered
                    # staged inputs would silently drop references if we used
                    # the legacy compatibility fallback.
                    raise self._image_reference_error(
                        "unsupported_reference_mode",
                        "FLUX 3 Image Klein binder cannot bind staged inputs",
                    ) from first_error
                if inpaint_assets is not None or reference_image_name is not None or (is_anima and reference_image_names):
                    # A binder that cannot accept the server-owned source and
                    # mask/reference arguments must fail closed; falling back
                    # to the ordinary graph would silently ignore a staged
                    # user input.
                    raise self._image_reference_error(
                        "unsupported_reference_mode",
                        "image workflow binder cannot bind staged inputs",
                    ) from first_error
                try:
                    value = binder(
                        graph,
                        selection=selection,
                        settings=settings,
                        capabilities=capabilities,
                        runtime_bindings=runtime_bindings,
                    )
                except TypeError:
                    try:
                        value = binder(graph, selection=selection, settings=settings, capabilities=capabilities)
                    except TypeError:
                        raise first_error
        except Exception as exc:
            # Formal binders expose a typed ``code`` (for example
            # ``model_missing`` when a checkpoint disappears).  Preserve it
            # through the Comfy adapter boundary so the durable run reason is
            # actionable rather than the implementation class name.
            code = getattr(exc, "code", None)
            if isinstance(code, str) and code:
                error = ComfyAdapterError(code)
                setattr(error, "code", code)
                raise error from exc
            raise
        if inspect.isawaitable(value):
            value = await value
        if not isinstance(value, Mapping):
            raise ComfyAdapterError("image workflow binder returned an invalid graph")
        return copy.deepcopy(dict(value))

    @staticmethod
    def _image_reference_error(code: str, message: str | None = None) -> ComfyAdapterError:
        """Return a secret-free typed image-input failure for run quarantine."""

        error = ComfyAdapterError(message or code)
        setattr(error, "code", code)
        return error

    async def _stage_anima_reference_input(self, run: RunSnapshot, *, asset_id_override: str | None = None) -> str | None:
        """Resolve one scoped CAS image and stage it as a safe Comfy input.

        Anima reference graphs accept exactly one IMAGE input. Asset IDs are
        resolved through the scoped store and never become a Comfy filename;
        the staged basename is deterministic, opaque, and bounded.
        """

        asset_ids = tuple(getattr(run, "input_asset_ids", ()) or ())
        if not asset_ids:
            return None
        if asset_id_override is not None:
            if asset_id_override not in asset_ids:
                raise self._image_reference_error("image_input_scope_violation")
            asset_ids = (asset_id_override,)
        if len(asset_ids) != 1:
            raise self._image_reference_error("unsupported_reference_mode", "Anima accepts exactly one reference image")
        resolver = getattr(self.store, "resolve_asset_metadata", None)
        if not callable(resolver):
            raise self._image_reference_error("image_input_resolver_unconfigured")
        asset_id = str(asset_ids[0])
        try:
            metadata = resolver(self.scope, asset_id)
            if inspect.isawaitable(metadata):
                metadata = await metadata
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._image_reference_error("image_input_unavailable") from exc
        if metadata is None:
            raise self._image_reference_error("image_input_unavailable")
        workspace_id = getattr(metadata, "workspace_id", None)
        project_id = getattr(metadata, "project_id", None)
        if workspace_id != self.scope.workspace_id or project_id != self.scope.project_id:
            raise self._image_reference_error("image_input_scope_violation")
        state = getattr(getattr(metadata, "state", None), "value", getattr(metadata, "state", None))
        mime = str(getattr(metadata, "mime_type", "") or "").lower()
        if state != "ready" or not mime.startswith("image/"):
            raise self._image_reference_error("image_input_not_ready")
        storage_key = getattr(metadata, "storage_key", None)
        if not isinstance(storage_key, str) or not storage_key:
            raise self._image_reference_error("image_input_unavailable")
        try:
            with self.storage.open(storage_key) as handle:
                payload = handle.read(min(self.config.max_output_bytes, IMAGE_INPUT_MAX_BYTES) + 1)
        except Exception as exc:
            raise self._image_reference_error("image_input_unavailable") from exc
        if len(payload) > self.config.max_output_bytes or len(payload) > IMAGE_INPUT_MAX_BYTES:
            raise self._image_reference_error("image_input_too_large")
        checksum = str(getattr(metadata, "checksum", "") or "")
        digest = hashlib.sha256(f"{asset_id}:{checksum}".encode("utf-8")).hexdigest()[:24]
        suffix = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }.get(mime, ".img")
        filename = f"generation_studio_anima_reference_{digest}{suffix}"
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._image_reference_error("unsupported_reference_mode")
        try:
            staged_name = stage(filename, payload, mime)
            if inspect.isawaitable(staged_name):
                staged_name = await staged_name
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._image_reference_error("image_input_staging_failed") from exc
        if not isinstance(staged_name, str) or not staged_name or "\\" in staged_name or staged_name.startswith(("/", "\\")) or any(part in {"", ".", ".."} for part in staged_name.split("/")):
            raise self._image_reference_error("image_input_staging_failed")
        return staged_name

    def _role_ref_kv_inputs(self, run: RunSnapshot, manifest: ExecutionManifest) -> tuple[str, str | None]:
        request = run.request_json if isinstance(run.request_json, Mapping) else {}
        mode = _image_settings(request).get("reference_mode")
        ids = tuple(getattr(run, "input_asset_ids", ()) or ())
        roles = request.get("attachment_roles")
        pins = request.get("input_asset_checksums")
        if (not isinstance(roles, Mapping) or set(roles) != set(ids) or len(set(ids)) != len(ids)
                or not isinstance(pins, Mapping) or set(pins) != set(ids)
                or tuple(getattr(manifest, "input_asset_ids", ()) or ()) != ids
                or dict(getattr(manifest, "input_asset_checksums", {}) or {}) != dict(pins)
                or getattr(manifest, "run_id", None) != run.run_id):
            raise self._image_reference_error("unsupported_reference_mode", "Role Ref KV requires immutable role and checksum pins")
        identities = [asset_id for asset_id in ids if roles[asset_id] == "reference"]
        poses = [asset_id for asset_id in ids if roles[asset_id] == "pose_structure"]
        if (len(identities) != 1 or len(identities) + len(poses) != len(ids) or len(poses) > 1
                or (mode == "anima_role_ref_kv_v2" and poses)
                or (mode == "anima_role_ref_kv_sdpose" and len(poses) != 1)):
            raise self._image_reference_error("unsupported_reference_mode", "Role Ref KV input roles do not match the selected variant")
        if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in pins.values()):
            raise self._image_reference_error("image_input_checksum_invalid")
        return identities[0], poses[0] if poses else None

    async def _stage_role_ref_kv_inputs(self, run: RunSnapshot, manifest: ExecutionManifest) -> tuple[str, str | None]:
        from generation_studio.anima_role_ref_kv import ROLE_REF_KV_IMAGE_SUFFIXES

        identity_id, pose_id = self._role_ref_kv_inputs(run, manifest)
        pins = run.request_json["input_asset_checksums"]
        names = []
        for role, asset_id in (("reference", identity_id), ("pose_structure", pose_id)):
            if asset_id is None:
                names.append(None)
                continue
            payload, metadata = await self._read_image_asset(asset_id)
            checksum = pins[asset_id]
            if getattr(metadata, "checksum", None) != checksum or hashlib.sha256(payload).hexdigest() != checksum:
                raise self._image_reference_error("image_input_checksum_mismatch")
            mime = str(getattr(metadata, "mime_type", "") or "").lower()
            suffix = ROLE_REF_KV_IMAGE_SUFFIXES.get(mime)
            if suffix is None:
                raise self._image_reference_error("image_input_not_ready")
            stage = getattr(self.adapter, "stage_image_input", None)
            if not callable(stage):
                raise self._image_reference_error("image_input_staging_unavailable")
            digest = hashlib.sha256(f"{run.run_id}:{role}:{checksum}".encode()).hexdigest()[:24]
            try:
                staged = stage(f"generation_studio_{role}_{digest}{suffix}", payload, mime)
                if inspect.isawaitable(staged):
                    staged = await staged
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise self._image_reference_error("image_input_staging_failed") from exc
            if (not isinstance(staged, str) or not staged or "\\" in staged
                    or staged.startswith("/") or any(part in {"", ".", ".."} for part in staged.split("/"))):
                raise self._image_reference_error("image_input_staging_failed")
            names.append(staged)
        return names[0], names[1]

    def _validate_flux3_klein_inputs(self, run: RunSnapshot) -> tuple[str, ...]:
        """Validate the immutable Klein input envelope without touching Comfy.

        A recovery with a durable prompt handle must not re-upload its inputs,
        but it still has to re-check the Run-owned semantic envelope before it
        queries the provider.  This keeps the query-only path from becoming a
        way around the original input/semantic guards.
        """

        asset_ids = tuple(getattr(run, "input_asset_ids", ()) or ())
        if len(asset_ids) > 10:
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "FLUX 3 Image Klein accepts at most ten reference images",
            )
        semantics = _image_semantics(run.request_json or {})
        missing = [asset_id for asset_id in semantics.referenced_asset_ids() if asset_id not in asset_ids]
        if missing:
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "Klein semantic inputs are not pinned to the Run",
            )
        if semantics.inpaint is not None:
            raise self._image_reference_error(
                "unsupported_reference_mode",
                "FLUX 3 Image Klein does not support inpaint",
            )
        for asset_id in asset_ids:
            if not isinstance(asset_id, str) or not _ASSET_ID_PATTERN.fullmatch(asset_id):
                raise self._image_reference_error("image_input_unavailable")
        return asset_ids

    def _validate_ph3_image_inputs(self, run: RunSnapshot) -> tuple[str, ...]:
        assets = self._validate_flux3_klein_inputs(run)
        semantics = _image_semantics(run.request_json or {})
        if len(assets) > 8 or len(set(assets)) != len(assets) or any(getattr(semantics, key, None) for key in ("image_to_image", "inpaint", "vibes", "characters", "region_plan")):
            raise self._image_reference_error("unsupported_reference_mode", "P-H3-Image accepts up to eight ordered references only")
        return assets

    async def _stage_flux3_klein_inputs(self, run: RunSnapshot) -> tuple[str, ...]:
        """Stage the immutable Klein input list in Run order.

        Klein's ``ReferenceMultiLatent`` consumes an ordered list of IMAGE
        inputs.  Resolve every ID through the scoped Asset/CAS path, verify
        its checksum and encoded image bytes, then hand the adapter a safe
        relative basename.  Asset IDs never become filenames and no input is
        silently dropped when a typed I2I/region semantic is present.
        """

        is_ph3 = _is_ph3_image_request(run.request_json or {})
        asset_ids = self._validate_ph3_image_inputs(run) if is_ph3 else self._validate_flux3_klein_inputs(run)
        input_namespace = "ph3-image" if is_ph3 else "flux3-klein"
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._image_reference_error("image_input_staging_unavailable")
        names: list[str] = []
        for index, asset_id in enumerate(asset_ids):
            try:
                payload, metadata = await self._read_image_asset(asset_id)
            except ComfyAdapterError as exc:
                raise self._image_reference_error(str(getattr(exc, "code", "image_input_unavailable"))) from exc
            checksum = getattr(metadata, "checksum", None)
            if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise self._image_reference_error("image_input_checksum_invalid")
            if hashlib.sha256(payload).hexdigest() != checksum:
                raise self._image_reference_error("image_input_checksum_mismatch")
            mime = str(getattr(metadata, "mime_type", "") or "").lower()
            if not mime.startswith("image/"):
                raise self._image_reference_error("image_input_not_ready")
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    width, height = image.size
                    image.verify()
            except Exception as exc:
                raise self._image_reference_error("image_input_invalid") from exc
            if width <= 0 or height <= 0:
                raise self._image_reference_error("image_input_invalid")
            suffix = {
                "image/png": ".png",
                "image/jpeg": ".jpg",
                "image/webp": ".webp",
                "image/gif": ".gif",
            }.get(mime, ".img")
            digest = hashlib.sha256(f"{run.run_id}:{input_namespace}:{index}:{checksum}".encode("utf-8")).hexdigest()[:24]
            filename = f"generation_studio_{input_namespace.replace('-', '_')}_ref_{index:02d}_{digest}{suffix}"
            try:
                staged = stage(filename, payload, mime)
                if inspect.isawaitable(staged):
                    staged = await staged
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise self._image_reference_error("image_input_staging_failed") from exc
            if (
                not isinstance(staged, str)
                or not staged
                or "\\" in staged
                or staged.startswith(("/", "\\"))
                or any(part in {"", ".", ".."} for part in staged.split("/"))
            ):
                raise self._image_reference_error("image_input_staging_failed")
            names.append(staged)
        return tuple(names)

    def _validate_qwen_image21_comfy_workflow_record(
        self, record: Any, run: RunSnapshot
    ) -> None:
        """Strictly validate a fetched Qwen Registry workflow record.

        A fetched record is accepted only when its studio definition,
        definition hash, compiled graph template, and runtime bindings
        all match the formal profile x operation contract for the run.
        The validators are lazily imported so a test can neutralise
        the fetch-time gate in isolation and still exercise the
        stage/submit-boundary template gate.
        """

        from generation_studio.qwen_image21_comfy_execution import (
            QwenImage21ComfyExecutionError,
            qwen_image21_comfy_operation,
            validate_qwen_image21_comfy_workflow_record,
        )
        from generation_studio.qwen_image21_comfy_profiles import (
            resolve_qwen_image21_comfy_profile,
        )

        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        selection = _image_selection_payload(request_json)
        profile = resolve_qwen_image21_comfy_profile(selection)
        if profile is None:
            raise self._image_reference_error("workflow_unavailable")
        try:
            operation = qwen_image21_comfy_operation(
                request_json, tuple(getattr(run, "input_asset_ids", ()) or ())
            )
            validate_qwen_image21_comfy_workflow_record(record, profile, operation)
        except QwenImage21ComfyExecutionError as exc:
            raise self._image_reference_error(exc.code, str(exc)) from exc

    def _validate_qwen_image21_comfy_inputs(
        self, run: RunSnapshot, manifest: ExecutionManifest | None = None
    ):
        """Statically re-validate the immutable native envelope (no I/O)."""

        from generation_studio.qwen_image21_comfy_execution import (
            QwenImage21ComfyExecutionError,
            validate_qwen_image21_comfy_envelope,
        )

        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        manifest_payload = None
        if manifest is not None:
            dump = getattr(manifest, "model_dump", None)
            if callable(dump):
                manifest_payload = dump(mode="json")
        try:
            return validate_qwen_image21_comfy_envelope(
                request_json,
                tuple(getattr(run, "input_asset_ids", ()) or ()),
                manifest_payload,
            )
        except QwenImage21ComfyExecutionError as exc:
            raise self._image_reference_error(exc.code, str(exc)) from exc

    async def _stage_qwen_image21_comfy_inputs(
        self, run: RunSnapshot, manifest: ExecutionManifest | None = None
    ) -> tuple[str, ...]:
        """Validate every native input against CAS, then stage in Run order.

        Facts, asset metadata, and the real bytes must agree exactly
        (checksum, media type, post-EXIF dimensions) before anything is
        staged; staging uses the deterministic native filename and the
        adapter-returned name is re-validated.  A failure is a typed
        error and never falls back to another model.
        """

        from generation_studio.qwen_image21_comfy_execution import (
            QwenImage21ComfyExecutionError,
            qwen_image21_comfy_staged_filename,
            validate_qwen_image21_comfy_staged_name,
        )
        from generation_studio.qwen_image21_comfy_inputs import (
            QwenImage21ComfyInputError,
            inspect_qwen_image21_reference,
        )

        envelope = self._validate_qwen_image21_comfy_inputs(run, manifest)
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._image_reference_error("image_input_staging_unavailable")
        prepared: list[tuple[bytes, Any]] = []
        for fact in envelope.facts:
            asset_id = str(fact["asset_id"])
            try:
                payload, metadata = await self._read_image_asset(asset_id)
            except ComfyAdapterError as exc:
                raise self._image_reference_error(str(getattr(exc, "code", "image_input_unavailable"))) from exc
            if getattr(metadata, "checksum", None) != fact["checksum"]:
                raise self._image_reference_error(
                    "image_input_checksum_mismatch",
                    "Qwen-Image-2.1 reference checksum does not match the immutable fact",
                )
            if hashlib.sha256(payload).hexdigest() != fact["checksum"]:
                raise self._image_reference_error(
                    "image_input_checksum_mismatch",
                    "Qwen-Image-2.1 reference bytes do not match the immutable fact",
                )
            metadata_mime = str(getattr(metadata, "mime_type", "") or "").split(";", 1)[0].strip().lower()
            if metadata_mime == "image/jpg":
                metadata_mime = "image/jpeg"
            if metadata_mime != fact["mime_type"]:
                raise self._image_reference_error(
                    "image_input_media_mismatch",
                    "Qwen-Image-2.1 reference media type does not match the immutable fact",
                )
            try:
                inspected = inspect_qwen_image21_reference(payload, mime_type=str(fact["mime_type"]))
            except QwenImage21ComfyInputError as exc:
                raise self._image_reference_error(exc.code, str(exc)) from exc
            if (inspected.width, inspected.height) != (fact["width"], fact["height"]) or inspected.mime_type != fact["mime_type"]:
                raise self._image_reference_error(
                    "image_input_dimensions_mismatch",
                    "Qwen-Image-2.1 reference dimensions do not match the immutable fact",
                )
            prepared.append((payload, fact))
        names: list[str] = []
        for index, (payload, fact) in enumerate(prepared):
            filename = qwen_image21_comfy_staged_filename(
                run.run_id, index, str(fact["checksum"]), str(fact["mime_type"])
            )
            try:
                staged = stage(filename, payload, str(fact["mime_type"]))
                if inspect.isawaitable(staged):
                    staged = await staged
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise self._image_reference_error("image_input_staging_failed") from exc
            try:
                names.append(validate_qwen_image21_comfy_staged_name(staged, mime_type=str(fact["mime_type"])))
            except QwenImage21ComfyExecutionError as exc:
                raise self._image_reference_error(exc.code, str(exc)) from exc
        return tuple(names)

    def _refresh_qwen_image21_comfy_manifest(
        self,
        manifest: ExecutionManifest,
        request_json: Mapping[str, Any],
        bound_graph: Mapping[str, Any],
    ) -> ExecutionManifest:
        """Rebuild the native manifest provenance with the bound graph hash."""

        from generation_studio.qwen_image21_comfy_execution import (
            QwenImage21ComfyExecutionError,
            qwen_image21_comfy_manifest_provenance,
        )

        manifest_payload = manifest.model_dump(mode="json")
        try:
            provenance = qwen_image21_comfy_manifest_provenance(
                request_json,
                manifest=manifest_payload,
                bound_graph=bound_graph,
                status="pending",
            )
        except QwenImage21ComfyExecutionError as exc:
            error = ComfyAdapterError(str(exc))
            error.code = exc.code
            raise error from exc
        values = manifest.model_dump(mode="python")
        values["provenance"] = {
            **dict(values.get("provenance") or {}),
            "qwen_image21_comfy": provenance,
        }
        return ExecutionManifest(**values)

    async def _stage_kaloscope_reference_input(
        self,
        run: RunSnapshot,
        manifest: ExecutionManifest,
    ) -> tuple[str, ...]:
        return await self._stage_moss_reference_inputs(run, manifest, MOSS_KALOSCOPE_REFERENCE_PROFILE)

    async def _stage_moss_reference_inputs(
        self,
        run: RunSnapshot,
        manifest: ExecutionManifest,
        profile: MossImageProfile,
    ) -> tuple[str, ...]:
        """Stage ordered image references pinned by both the Run and its manifest."""

        purpose = "snapref_moss" if profile.is_snapref else "kaloscope_style"
        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        input_ids = tuple(getattr(run, "input_asset_ids", ()) or ())
        roles = request_json.get("attachment_roles")
        pins = request_json.get("input_asset_checksums")
        manifest_pins = getattr(manifest, "input_asset_checksums", {})
        if (
            getattr(manifest, "run_id", None) != getattr(run, "run_id", None)
            or tuple(getattr(manifest, "input_asset_ids", ()) or ()) != input_ids
            or getattr(getattr(manifest, "image_selection", None), "image_model_selection_id", None)
            != profile.selection_id
            or not 1 <= len(input_ids) <= profile.max_reference_assets
            or len(set(input_ids)) != len(input_ids)
            or not isinstance(roles, Mapping)
            or set(roles) != set(input_ids)
            or any(str(value).strip().casefold().replace("-", "_") != "reference" for value in roles.values())
            or not isinstance(pins, Mapping)
            or not isinstance(manifest_pins, Mapping)
            or dict(pins) != dict(manifest_pins)
            or set(pins) != set(input_ids)
        ):
            message = (
                "SnapRef Moss requires immutable character-reference pins"
                if profile.is_snapref
                else "Kaloscope requires one immutable style-reference pin"
            )
            raise self._image_reference_error("unsupported_reference_mode", message)
        if any(not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None for checksum in pins.values()):
            raise self._image_reference_error("image_input_checksum_invalid")
        semantics = _image_semantics(request_json)
        if (
            semantics.image_to_image is not None
            or semantics.inpaint is not None
            or semantics.vibes
            or semantics.characters
            or semantics.region_plan is not None
        ):
            raise self._image_reference_error(
                "unsupported_reference_mode",
                f"{profile.label} requires generic image references",
            )
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._image_reference_error("image_input_staging_unavailable")
        names = []
        for index, asset_id in enumerate(input_ids, start=1):
            expected_checksum = pins[asset_id]
            payload, metadata = await self._read_image_asset(asset_id)
            if getattr(metadata, "checksum", None) != expected_checksum or hashlib.sha256(payload).hexdigest() != expected_checksum:
                raise self._image_reference_error("image_input_checksum_mismatch")
            mime = str(getattr(metadata, "mime_type", "") or "").lower()
            suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(mime)
            if suffix is None:
                raise self._image_reference_error("image_input_not_ready")
            provenance = f"snapref-moss:{index}" if profile.is_snapref else "kaloscope-style"
            digest = hashlib.sha256(f"{run.run_id}:{provenance}:{expected_checksum}".encode("utf-8")).hexdigest()[:24]
            filename = f"generation_studio_{purpose}_{digest}{suffix}"
            try:
                staged = stage(filename, payload, mime)
                if inspect.isawaitable(staged):
                    staged = await staged
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise self._image_reference_error("image_input_staging_failed") from exc
            if (
                not isinstance(staged, str)
                or not staged
                or "\\" in staged
                or staged.startswith(("/", "\\"))
                or any(part in {"", ".", ".."} for part in staged.split("/"))
            ):
                raise self._image_reference_error("image_input_staging_failed")
            names.append(staged)
        return tuple(names)

    def _pose_structure_reference_asset_id(
        self,
        run: RunSnapshot,
        request_json: Mapping[str, Any],
    ) -> str | None:
        """Resolve the one SDXL pose/control reference allowed by quality settings."""

        raw_roles = request_json.get("attachment_roles")
        roles: dict[str, str] = {}
        if raw_roles is not None:
            if not isinstance(raw_roles, Mapping):
                raise self._image_reference_error("unsupported_reference_mode")
            for raw_asset_id, raw_role in raw_roles.items():
                if not isinstance(raw_asset_id, str) or not isinstance(raw_role, str):
                    raise self._image_reference_error("unsupported_reference_mode")
                role = raw_role.strip().casefold().replace("-", "_")
                if not role or len(role) > 64 or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", role):
                    raise self._image_reference_error("unsupported_reference_mode")
                roles[raw_asset_id] = role

        settings = _image_settings(request_json)
        controlnet_enabled = settings.get("controlnet_enabled") is True
        pose_ids = [
            asset_id
            for asset_id, role in roles.items()
            if role in {"pose", "pose_structure", "control"}
        ]
        if pose_ids and not controlnet_enabled:
            raise self._image_reference_error("unsupported_reference_mode")
        if not controlnet_enabled:
            return None
        if len(pose_ids) != 1:
            raise self._image_reference_error("unsupported_reference_mode")
        asset_id = pose_ids[0]
        if tuple(getattr(run, "input_asset_ids", ()) or ()) != (asset_id,) or set(roles) != {asset_id}:
            raise self._image_reference_error("unsupported_reference_mode")
        return asset_id

    async def _stage_pose_structure_reference_input(
        self,
        run: RunSnapshot,
        asset_id: str,
    ) -> str:
        """Stage one scoped pose reference for the standard SDXL ControlNet lane."""

        try:
            payload, metadata = await self._read_image_asset(asset_id)
        except ComfyAdapterError as exc:
            raise self._image_reference_error(str(getattr(exc, "code", "image_input_unavailable"))) from exc
        checksum = getattr(metadata, "checksum", None)
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise self._image_reference_error("image_input_checksum_invalid")
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise self._image_reference_error("image_input_checksum_mismatch")
        mime = str(getattr(metadata, "mime_type", "image/png") or "image/png").lower()
        suffix = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }.get(mime, ".img")
        digest = hashlib.sha256(f"{run.run_id}:pose_structure:{checksum}".encode("utf-8")).hexdigest()[:24]
        filename = f"generation_studio_pose_structure_{digest}{suffix}"
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._image_reference_error("image_input_staging_unavailable")
        try:
            staged_name = stage(filename, payload, mime)
            if inspect.isawaitable(staged_name):
                staged_name = await staged_name
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._image_reference_error("image_input_staging_failed") from exc
        if (
            not isinstance(staged_name, str)
            or not staged_name
            or "\\" in staged_name
            or staged_name.startswith(("/", "\\"))
            or any(part in {"", ".", ".."} for part in staged_name.split("/"))
        ):
            raise self._image_reference_error("image_input_staging_failed")
        return staged_name

    @staticmethod
    def _body_repair_error(code: str) -> ComfyAdapterError:
        error = ComfyAdapterError(code)
        setattr(error, "code", code)
        return error

    async def _read_image_asset(self, asset_id: str) -> tuple[bytes, Any]:
        resolver = getattr(self.store, "resolve_asset_metadata", None)
        if not callable(resolver):
            raise self._body_repair_error("image_input_resolver_unconfigured")

        try:
            metadata = resolver(self.scope, asset_id)
            if inspect.isawaitable(metadata):
                metadata = await metadata
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._body_repair_error("image_input_unavailable") from exc

        if metadata is None:
            raise self._body_repair_error("image_input_unavailable")
        if (
            getattr(metadata, "workspace_id", None) != self.scope.workspace_id
            or getattr(metadata, "project_id", None) != self.scope.project_id
        ):
            raise self._body_repair_error("image_input_scope_violation")

        state = getattr(
            getattr(metadata, "state", None),
            "value",
            getattr(metadata, "state", None),
        )
        mime = str(getattr(metadata, "mime_type", "") or "").lower()
        if state != "ready" or not mime.startswith("image/"):
            raise self._body_repair_error("image_input_not_ready")

        storage_key = getattr(metadata, "storage_key", None)
        if not isinstance(storage_key, str) or not storage_key:
            raise self._body_repair_error("image_input_unavailable")

        try:
            with self.storage.open(storage_key) as handle:
                payload = handle.read(
                    min(self.config.max_output_bytes, IMAGE_INPUT_MAX_BYTES) + 1
                )
        except Exception as exc:
            raise self._body_repair_error("image_input_unavailable") from exc

        if len(payload) > self.config.max_output_bytes or len(payload) > IMAGE_INPUT_MAX_BYTES:
            raise self._body_repair_error("image_input_too_large")
        return payload, metadata

    @staticmethod
    def _local_inpaint_error(code: str, message: str | None = None) -> ComfyAdapterError:
        """Return a secret-free, typed failure for the local inpaint boundary."""

        error = ComfyAdapterError(message or code)
        setattr(error, "code", code)
        return error

    async def _read_local_inpaint_image_asset(
        self,
        asset_id: str,
        *,
        role: str,
        expected_dimensions: tuple[int, int] | None = None,
    ) -> tuple[bytes, Any, int, int]:
        """Read, checksum, decode, and dimension-check a local inpaint asset.

        Asset metadata and CAS bytes are checked independently.  Stored width
        and height may be null for older rows, but when present they must agree
        with the encoded image.  The source and mask are never resized here;
        the graph binder requires the same dimensions and a VAE-compatible
        eight-pixel alignment before it can submit a prompt.
        """

        if role not in {"source", "mask"}:
            raise ValueError("local inpaint asset role is invalid")
        try:
            payload, metadata = await self._read_image_asset(asset_id)
        except ComfyAdapterError as exc:
            code = str(getattr(exc, "code", "image_input_unavailable"))
            suffix = code.removeprefix("image_input_")
            raise self._local_inpaint_error(f"inpaint_{role}_{suffix}") from exc

        checksum = getattr(metadata, "checksum", None)
        if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
            raise self._local_inpaint_error(f"inpaint_{role}_checksum_invalid")
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise self._local_inpaint_error(f"inpaint_{role}_checksum_mismatch")

        try:
            with Image.open(io.BytesIO(payload)) as image:
                actual_width, actual_height = image.size
                image.verify()
        except Exception:
            raise self._local_inpaint_error(f"inpaint_{role}_image_invalid") from None

        stored_width = getattr(metadata, "width", None)
        stored_height = getattr(metadata, "height", None)
        for stored in (stored_width, stored_height):
            if stored is not None and (
                isinstance(stored, bool)
                or not isinstance(stored, int)
                or stored <= 0
            ):
                raise self._local_inpaint_error(f"inpaint_{role}_dimension_invalid")
        if (
            stored_width is not None
            and stored_width != actual_width
        ) or (
            stored_height is not None
            and stored_height != actual_height
        ):
            raise self._local_inpaint_error(f"inpaint_{role}_dimension_mismatch")
        if expected_dimensions is not None and (
            not isinstance(expected_dimensions, tuple)
            or len(expected_dimensions) != 2
            or tuple(expected_dimensions) != (actual_width, actual_height)
        ):
            raise self._local_inpaint_error(f"inpaint_{role}_dimension_mismatch")

        if role == "mask":
            # Comfy's ImageToMask consumes the red channel.  Canonicalize the
            # manual mask to opaque black/white so grayscale/alpha input
            # cannot create an accidental partial source overwrite.  The
            # original Asset checksum remains the lineage authority above.
            try:
                original_payload = payload
                payload, _descriptor = validate_manual_mask(
                    payload,
                    expected_width=actual_width,
                    expected_height=actual_height,
                    max_area_ratio=1.0,
                )
                # immutableなサーバー認識Assetだけは、内向きfeatherの階調を
                # noise maskとcompositeへ同じまま渡す。手動maskは既存二値仕様。
                asset_metadata = getattr(metadata, "metadata", None) or {}
                provenance = getattr(metadata, "provenance", None) or {}
                if (
                    getattr(metadata, "source", None) == "image_tool"
                    and asset_metadata.get("operation") == "semantic_mask"
                    and provenance.get("operation") == "semantic_mask"
                    and provenance.get("source") == "image_tool"
                ):
                    from generation_studio.image_tools import normalize_mask_bytes
                    payload, _, _ = normalize_mask_bytes(original_payload)
            except (TypeError, ValueError) as exc:
                raise self._local_inpaint_error("inpaint_mask_invalid", str(exc)) from exc
        return payload, metadata, actual_width, actual_height

    @staticmethod
    def _local_inpaint_stage_filename(
        run_id: str,
        role: str,
        checksum: str,
        mime_type: str,
    ) -> str:
        digest = hashlib.sha256(f"{run_id}:{role}:{checksum}".encode("utf-8")).hexdigest()[:24]
        suffix = {
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }.get(mime_type.lower(), ".png")
        return f"generation_studio_inpaint_{role}_{digest}{suffix}"

    async def _stage_local_inpaint_image(
        self,
        *,
        run_id: str,
        role: str,
        payload: bytes,
        mime_type: str,
        dimensions: tuple[int, int] | None = None,
        checksum: str,
    ) -> str:
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._local_inpaint_error("inpaint_input_staging_unavailable")
        filename = self._local_inpaint_stage_filename(run_id, role, checksum, mime_type)
        try:
            result = stage(filename, payload, mime_type)
            if inspect.isawaitable(result):
                result = await result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._local_inpaint_error("inpaint_input_staging_failed") from exc
        if (
            not isinstance(result, str)
            or not result
            or "\\" in result
            or result.startswith(("/", "\\"))
            or any(part in {"", ".", ".."} for part in result.split("/"))
        ):
            raise self._local_inpaint_error("inpaint_input_staging_failed")
        return result

    async def _read_body_repair_image_asset(
        self,
        asset_id: str,
        *,
        role: str,
        expected_checksum: str | None = None,
        expected_dimensions: tuple[int, int] | None = None,
    ) -> tuple[bytes, Any, int, int]:
        """Read and verify one Body Repair image before graph binding."""

        if role not in {"source", "mask", "inferred"}:
            raise ValueError("body repair image asset role is invalid")

        payload, metadata = await self._read_image_asset(asset_id)
        checksum = getattr(metadata, "checksum", None)
        if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
            raise self._body_repair_error(f"body_repair_{role}_checksum_invalid")
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise self._body_repair_error(f"body_repair_{role}_checksum_mismatch")
        if expected_checksum is not None and checksum != expected_checksum:
            raise self._body_repair_error(f"body_repair_{role}_lineage_checksum_mismatch")

        try:
            with Image.open(io.BytesIO(payload)) as image:
                actual_width, actual_height = image.size
                image.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            raise self._body_repair_error(f"body_repair_{role}_image_invalid") from None

        stored_width = getattr(metadata, "width", None)
        stored_height = getattr(metadata, "height", None)
        for stored in (stored_width, stored_height):
            if stored is not None and (
                isinstance(stored, bool)
                or not isinstance(stored, int)
                or stored <= 0
            ):
                raise self._body_repair_error(f"body_repair_{role}_dimension_invalid")
        if (
            stored_width is not None
            and stored_width != actual_width
        ) or (
            stored_height is not None
            and stored_height != actual_height
        ):
            raise self._body_repair_error(f"body_repair_{role}_dimension_mismatch")
        if expected_dimensions is not None and (
            not isinstance(expected_dimensions, tuple)
            or len(expected_dimensions) != 2
            or tuple(expected_dimensions) != (actual_width, actual_height)
        ):
            raise self._body_repair_error(f"body_repair_{role}_dimension_mismatch")
        return payload, metadata, actual_width, actual_height

    @staticmethod
    def _body_repair_stage_filename(run_id: str, role: str, mime_type: str) -> str:
        digest = hashlib.sha256(f"{run_id}:{role}".encode("utf-8")).hexdigest()[:24]
        suffix = {
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }.get(mime_type.lower(), ".png")
        return f"generation_studio_body_repair_{role}_{digest}{suffix}"

    async def _stage_body_repair_image(
        self,
        *,
        run_id: str,
        role: str,
        payload: bytes,
        mime_type: str,
    ) -> str:
        stage = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage):
            raise self._body_repair_error("body_repair_input_staging_unavailable")

        filename = self._body_repair_stage_filename(run_id, role, mime_type)
        try:
            result = stage(filename, payload, mime_type)
            if inspect.isawaitable(result):
                result = await result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._body_repair_error("body_repair_input_staging_failed") from exc

        if (
            not isinstance(result, str)
            or not result
            or "\\" in result
            or result.startswith(("/", "\\"))
            or any(part in {"", ".", ".."} for part in result.split("/"))
        ):
            raise self._body_repair_error("body_repair_input_staging_failed")
        return result

    async def _bind_body_repair_graph(
        self,
        run: RunSnapshot,
        manifest: ExecutionManifest,
        graph: dict[str, Any],
        request_json: Mapping[str, Any],
        *,
        runtime_bindings: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Bind only the server-owned Body Repair graph."""

        if _bind_anima_body_repair_graph is None:
            raise self._body_repair_error("body_repair_workflow_binder_unavailable")
        if (
            run.purpose != "body_repair"
            or run.executor_kind != "comfy"
            or run.output_kind != "image"
        ):
            raise self._body_repair_error("body_repair_run_contract_invalid")
        if (
            manifest.purpose != "body_repair"
            or manifest.executor_kind != "comfy"
            or manifest.image_selection is None
        ):
            raise self._body_repair_error("body_repair_manifest_invalid")

        try:
            lineage = BodyRepairRunLineage.model_validate(
                request_json.get("body_repair_lineage")
            )
            lineage.require_current_patch()
            semantics = _image_semantics(request_json)
            _validate_body_repair_image_contract(
                semantics=semantics,
                input_asset_ids=tuple(run.input_asset_ids or ()),
            )
        except (TypeError, ValueError) as exc:
            raise self._body_repair_error("body_repair_request_invalid") from exc

        if manifest.image_semantics.model_dump(mode="json") != semantics.model_dump(mode="json"):
            raise self._body_repair_error("body_repair_manifest_request_mismatch")
        if set(manifest.input_asset_ids) != set(run.input_asset_ids):
            raise self._body_repair_error("body_repair_manifest_request_mismatch")

        selection_payload = _image_selection_payload(request_json)
        if not isinstance(selection_payload, Mapping):
            raise self._body_repair_error("body_repair_selection_missing")
        try:
            expected_selection = ImageExecutionSelection.model_validate(selection_payload)
        except (TypeError, ValueError) as exc:
            raise self._body_repair_error("body_repair_selection_invalid") from exc
        if manifest.image_selection.model_dump(mode="json") != expected_selection.model_dump(mode="json"):
            raise self._body_repair_error("body_repair_manifest_request_mismatch")

        inpaint = semantics.inpaint
        if inpaint is None:
            raise self._body_repair_error("body_repair_inpaint_missing")
        if (
            inpaint.asset_id != lineage.source_asset_id
            or inpaint.mask_asset_id != lineage.final_mask_asset_id
            or inpaint.add_original_image is not True
        ):
            raise self._body_repair_error("body_repair_lineage_mismatch")
        if (
            lineage.source_asset_id not in manifest.input_asset_ids
            or lineage.final_mask_asset_id not in manifest.input_asset_ids
        ):
            raise self._body_repair_error("body_repair_lineage_mismatch")

        source_data, source_meta, source_width, source_height = (
            await self._read_body_repair_image_asset(
                lineage.source_asset_id,
                role="source",
                expected_checksum=lineage.source_checksum,
            )
        )
        mask_data, _mask_meta, _mask_width, _mask_height = (
            await self._read_body_repair_image_asset(
                lineage.final_mask_asset_id,
                role="mask",
                expected_dimensions=(source_width, source_height),
            )
        )
        inferred_data, inferred_meta, _inferred_width, _inferred_height = (
            await self._read_body_repair_image_asset(
                lineage.inferred_mask_asset_id,
                role="inferred",
                expected_dimensions=(source_width, source_height),
            )
        )

        plan_settings = _image_settings(request_json)
        plan_width = plan_settings.get("width")
        plan_height = plan_settings.get("height")
        if (
            isinstance(plan_width, bool)
            or not isinstance(plan_width, int)
            or isinstance(plan_height, bool)
            or not isinstance(plan_height, int)
            or plan_width <= 0
            or plan_height <= 0
        ):
            raise self._body_repair_error("body_repair_plan_dimensions_invalid")
        if (plan_width, plan_height) != (source_width, source_height):
            raise self._body_repair_error("body_repair_source_dimension_mismatch")

        try:
            canonical_mask, _descriptor = validate_manual_mask(
                mask_data,
                expected_width=source_width,
                expected_height=source_height,
                max_area_ratio=lineage.cleanup.max_manual_area_ratio,
            )
            soft_mask = feather_mask(canonical_mask, lineage.generation.feather_px)
        except (TypeError, ValueError) as exc:
            raise self._body_repair_error("body_repair_mask_invalid") from exc

        try:
            capabilities = await self.adapter.capabilities()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._body_repair_error("body_repair_capability_unavailable") from exc

        attester = getattr(self.adapter, "model_patch_attestation", None)
        try:
            if callable(attester):
                attestation = attester(ANIMA_INPAINT_PATCH_FILENAME)
                if inspect.isawaitable(attestation):
                    attestation = await attestation
            else:
                attestation = await asyncio.to_thread(
                    comfy_model_patch_attestation,
                    capabilities,
                    ANIMA_INPAINT_PATCH_FILENAME,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._body_repair_error("body_repair_inpaint_attestation_failed") from exc
        if not isinstance(attestation, ComfyModelPatchAttestation):
            raise self._body_repair_error("body_repair_inpaint_patch_unverified")

        source_name = await self._stage_body_repair_image(
            run_id=run.run_id,
            role="source",
            payload=source_data,
            mime_type=str(source_meta.mime_type),
        )
        mask_name = await self._stage_body_repair_image(
            run_id=run.run_id,
            role="mask",
            payload=canonical_mask,
            mime_type="image/png",
        )
        soft_mask_name = await self._stage_body_repair_image(
            run_id=run.run_id,
            role="soft_mask",
            payload=soft_mask,
            mime_type="image/png",
        )

        structure_name: str | None = None
        if lineage.generation.structure_guide_enabled:
            structure_name = await self._stage_body_repair_image(
                run_id=run.run_id,
                role="structure",
                payload=inferred_data,
                mime_type=str(inferred_meta.mime_type),
            )

        trusted_selection = dict(selection_payload)
        provider_model_id = request_json.get("provider_model_id")
        if isinstance(provider_model_id, str):
            trusted_selection["provider_model_id"] = provider_model_id

        try:
            bound = _bind_anima_body_repair_graph(
                graph,
                selection=trusted_selection,
                settings=dict(_image_settings(request_json)),
                capabilities=capabilities,
                runtime_bindings=runtime_bindings,
                source_image_name=source_name,
                binary_mask_image_name=mask_name,
                soft_mask_image_name=soft_mask_name,
                inpaint_patch_attestation=attestation,
                repair_strength=lineage.generation.repair_strength,
                denoise=lineage.generation.denoise,
                structure_guide_enabled=lineage.generation.structure_guide_enabled,
                structure_image_name=structure_name,
                structure_strength=lineage.generation.structure_strength,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            code = getattr(exc, "code", None)
            if not isinstance(code, str) or not code:
                code = "body_repair_graph_binding_failed"
            raise self._body_repair_error(code) from exc
        if not isinstance(bound, Mapping):
            raise self._body_repair_error("body_repair_graph_binding_failed")
        return copy.deepcopy(dict(bound))

    async def _resolve_remote_video_asset(self, asset_id: str) -> tuple[bytes, str]:
        """Read one scoped ready asset and encode it for MiniMax V2 input."""

        metadata: Any | None = None
        assets = getattr(self.store, "_assets", None)
        if isinstance(assets, Mapping):
            for value in assets.values():
                if getattr(value, "asset_id", None) == asset_id:
                    metadata = value
                    break
        if metadata is None:
            # H3/remote-video input binding accepts image, video, and audio
            # assets.  Prefer the media-aware resolver when a PostgreSQL
            # store exposes it; the generic resolver historically accepted
            # image-only assets.
            resolver = getattr(self.store, "resolve_h3_media_metadata", None)
            if callable(resolver):
                metadata = resolver(self.scope, source_type="asset", source_id=asset_id)
            else:
                resolver = getattr(self.store, "resolve_asset_metadata", None)
                if callable(resolver):
                    metadata = resolver(self.scope, asset_id)
            if not callable(resolver):
                raise ComfyAdapterError("remote video asset resolver is unavailable")
            if inspect.isawaitable(metadata):
                metadata = await metadata
        if metadata is None:
            raise ComfyAdapterError("remote video input asset is unavailable")
        if getattr(metadata, "workspace_id", None) != self.scope.workspace_id or getattr(metadata, "project_id", None) != self.scope.project_id:
            raise ComfyAdapterError("remote video input asset is outside scope")
        state = getattr(metadata, "state", "ready")
        state = getattr(state, "value", state)
        if state != "ready":
            raise ComfyAdapterError("remote video input asset is not ready")
        mime = str(getattr(metadata, "mime_type", "") or "").split(";", 1)[0].strip().lower()
        if mime not in {"image/jpeg", "image/png", "image/webp", "video/mp4", "video/webm", "video/quicktime", "audio/mpeg", "audio/wav", "audio/wave", "audio/x-wav", "audio/ogg", "audio/mp4"}:
            raise ComfyAdapterError("remote video input MIME is not supported")
        storage_key = getattr(metadata, "storage_key", None)
        if not isinstance(storage_key, str) or not storage_key:
            raise ComfyAdapterError("remote video input storage key is invalid")
        with self.storage.open(storage_key) as handle:
            payload = handle.read(50 * 1024 * 1024 + 1)
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ComfyAdapterError("remote video input bytes are invalid")
        payload = bytes(payload)
        max_bytes = 50 * 1024 * 1024 if mime.startswith("video/") else 30 * 1024 * 1024 if mime.startswith("image/") else 15 * 1024 * 1024
        if len(payload) > max_bytes:
            raise ComfyAdapterError("remote video input exceeds provider limit")
        return payload, mime

    async def _build_remote_video_request(self, run: RunSnapshot, manifest: ExecutionManifest) -> MiniMaxH3V2Request:
        """Build the immutable MiniMax request from a server-owned Run pin."""

        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        runtime_kind = request_json.get("runtime_kind", _MINIMAX_REMOTE_VIDEO_RUNTIME)
        if runtime_kind != _MINIMAX_REMOTE_VIDEO_RUNTIME:
            raise ValueError("remote video runtime is not the MiniMax H3 V2 runtime")
        envelope = _remote_video_request_mapping(request_json)
        if envelope is not None:
            typed = MiniMaxH3V2Request.model_validate(envelope)
            if typed.callback_url is not None:
                raise ValueError("remote video callback URL is not supported")
            prompt = request_json.get("prompt")
            text_items = [item.text for item in typed.content if item.type == "text" and item.text]
            if isinstance(prompt, str) and text_items and prompt != text_items[0]:
                raise ValueError("remote video prompt does not match the immutable request")
            # URL inputs in a durable request must be HTTPS, data, or an
            # opaque MiniMax file URI.  HTTP/file/local paths are never sent
            # across the provider boundary.
            for item in typed.content:
                media_url = item.media_url
                if media_url is not None and not media_url.startswith(("https://", "mm_file://", "data:")):
                    raise ValueError("remote video input URL is not safe")
            return typed

        named_inputs_raw = request_json.get("named_inputs")
        named_inputs = named_inputs_raw if isinstance(named_inputs_raw, Mapping) else {}
        prompt_value = request_json.get("prompt")
        if prompt_value is None:
            prompt_value = (
                request_json.get("exact_output")
                or request_json.get("h3_prompt")
                or named_inputs.get("prompt")
                or named_inputs.get("positive")
                or named_inputs.get("positive_prompt")
            )
        if not isinstance(prompt_value, str) or not prompt_value.strip():
            raise ValueError("remote video prompt is missing")
        controls = request_json.get("workflow_controls")
        controls = controls if isinstance(controls, Mapping) else {}
        duration_value = request_json.get(
            "duration",
            request_json.get(
                "duration_seconds",
                controls.get("duration_seconds", named_inputs.get("duration_seconds", 5)),
            ),
        )
        if "duration_ms" in request_json and "duration" not in request_json and "duration_seconds" not in request_json:
            duration_ms = request_json.get("duration_ms")
            if isinstance(duration_ms, int) and duration_ms % 1000 == 0:
                duration_value = duration_ms // 1000
        elif (
            "duration_ms" in named_inputs
            and "duration" not in request_json
            and "duration_seconds" not in request_json
            and "duration_seconds" not in controls
        ):
            duration_ms = named_inputs.get("duration_ms")
            if isinstance(duration_ms, int) and duration_ms % 1000 == 0:
                duration_value = duration_ms // 1000
        if isinstance(duration_value, bool) or not isinstance(duration_value, (int, float)) or int(duration_value) != duration_value:
            raise ValueError("remote video duration must be an integer")
        duration = int(duration_value)
        ratio = request_json.get("ratio", request_json.get("aspect_ratio"))
        if ratio is None:
            ratio = controls.get("ratio", controls.get("aspect_ratio"))
        if ratio is None:
            ratio = named_inputs.get("ratio", named_inputs.get("aspect_ratio"))
        if ratio is not None and not isinstance(ratio, str):
            raise ValueError("remote video ratio is invalid")
        resolution = request_json.get("resolution", named_inputs.get("resolution", "2K"))
        if not isinstance(resolution, str):
            raise ValueError("remote video resolution is invalid")

        asset_ids = tuple(getattr(run, "input_asset_ids", ()) or ())
        roles = _remote_video_input_roles(request_json)
        if set(roles) - set(asset_ids):
            raise ValueError("remote video input role is outside Run inputs")
        if asset_ids and set(roles) != set(asset_ids):
            raise ValueError("remote video input roles must cover every Run input")
        images: list[dict[str, str]] = []
        reference_videos: list[str] = []
        reference_audios: list[str] = []
        for asset_id in asset_ids:
            payload, mime = await self._resolve_remote_video_asset(asset_id)
            uri = f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"
            role = roles[asset_id]
            if mime.startswith("image/"):
                if role not in {"first_frame", "last_frame", "reference_image"}:
                    raise ValueError("remote video image role does not match MIME")
                images.append({"url": uri, "role": role})
            elif mime.startswith("video/"):
                if role != "reference_video":
                    raise ValueError("remote video video role does not match MIME")
                reference_videos.append(uri)
            else:
                if role != "reference_audio":
                    raise ValueError("remote video audio role does not match MIME")
                reference_audios.append(uri)
        return build_video_v2_request(
            prompt=prompt_value,
            images=images,
            reference_videos=reference_videos,
            reference_audios=reference_audios,
            resolution=resolution,
            duration=duration,
            ratio=ratio,
        )

    async def _run_remote_video_once(self, lease: Lease, run: RunSnapshot, manifest: ExecutionManifest) -> str:
        """Execute one durable MiniMax H3 V2 Run and ingest its video output."""

        if manifest.executor_kind != "remote_video" or run.executor_kind != "remote_video":
            await self._fail(lease, "remote_manifest_invalid", quarantine=True)
            return run.run_id
        if manifest.provider_id != _MINIMAX_REMOTE_VIDEO_PROVIDER or manifest.model_id != _MINIMAX_REMOTE_VIDEO_MODEL:
            await self._fail(lease, "remote_provider_config_mismatch", quarantine=True)
            return run.run_id
        if run.provider_id != manifest.provider_id or run.model_id != manifest.model_id:
            await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
            return run.run_id
        provider = await self._resolve_remote_video_provider(manifest.provider_id, manifest.model_id)
        if provider is None:
            await self._fail(lease, "remote_provider_unavailable", quarantine=True)
            return run.run_id

        lease_ref = [lease]
        try:
            current = await self._get(run.run_id)
            if current.cancel_requested:
                await self._cancel(lease_ref[0])
                return run.run_id
            task_id = getattr(current, "provider_generation_id", None)
            provider_state = getattr(current, "provider_generation_state", None)
            if task_id is None:
                if provider_state == "submit_uncertain":
                    await self._fail(lease_ref[0], "remote_generation_uncertain", quarantine=True)
                    return run.run_id
                # Only a new provider task needs request reconstruction.  A
                # restart with a durable task ID is query-only and must not be
                # blocked by an unavailable/deleted input asset or a stale
                # request envelope.
                try:
                    request = await self._build_remote_video_request(run, manifest)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # Input binding/asset resolver failures are immutable
                    # request violations at this point.  Quarantine instead
                    # of allowing an OSError/ScopeViolation to become a
                    # retryable failed row or to reach the provider.
                    _LOG.warning("remote video request rejected: %s", type(exc).__name__)
                    await self._fail(lease_ref[0], "remote_request_invalid", quarantine=True)
                    return run.run_id
                # Persist before POST.  A process crash in this window is
                # recovered as submit_uncertain and never implicitly resubmits.
                await self._mark_provider_submitting(lease_ref[0], next_reconcile_at=datetime.now(timezone.utc))
                try:
                    submitted = await self._remote_video_call_with_lease(
                        run.run_id,
                        lease_ref,
                        lambda: provider.submit(request),
                        provider=provider,
                    )
                except FencingError:
                    return run.run_id
                if submitted is None:
                    # ``None`` is not a valid typed submit receipt.  The
                    # provider call may nevertheless have been accepted, so
                    # preserve exactly-once semantics by quarantining the
                    # pre-submit uncertainty window rather than leaving a
                    # RUNNING row that can be retried or silently stalled.
                    current_after_submit = await self._get(run.run_id)
                    current_after_status = getattr(
                        getattr(current_after_submit, "status", None),
                        "value",
                        getattr(current_after_submit, "status", None),
                    )
                    if current_after_status in {"cancelled", "failed", "quarantined", "succeeded"}:
                        return run.run_id
                    await self._mark_provider_submit_uncertain(lease_ref[0])
                    return run.run_id
                task_id = getattr(submitted, "task_id", None) or getattr(submitted, "id", None)
                if not isinstance(task_id, str) or not task_id or any(char in task_id for char in "\r\n"):
                    await self._mark_provider_submit_uncertain(lease_ref[0])
                    return run.run_id
                await self._bind_provider_generation(
                    lease_ref[0],
                    task_id,
                    provider_generation_state="submitted",
                    next_reconcile_at=datetime.now(timezone.utc),
                )
            else:
                # A bound provider task is always query-only on restart; the
                # request body is not POSTed again even if state is submitted.
                if provider_state == "submit_uncertain":
                    # A bound task and a submit-uncertain marker are
                    # contradictory durable facts.  Do not try to repair the
                    # state by rebinding/observing (which could hide a
                    # duplicate POST); quarantine the row explicitly.
                    await self._fail(lease_ref[0], "remote_generation_uncertain", quarantine=True)
                    return run.run_id

            started = time.monotonic()
            poll_attempt = 0
            while True:
                if time.monotonic() - started >= self.config.max_poll_seconds or poll_attempt >= self.config.max_poll_attempts:
                    await self._fail(lease_ref[0], "remote_provider_timeout", quarantine=True)
                    return run.run_id
                current = await self._get(run.run_id)
                if current.cancel_requested:
                    await self._cancel_remote_provider(task_id, provider=provider)
                    await self._cancel(lease_ref[0])
                    return run.run_id
                try:
                    response = await self._remote_video_call_with_lease(
                        run.run_id,
                        lease_ref,
                        lambda: provider.query(task_id),
                        provider=provider,
                        generation_id=task_id,
                    )
                except MiniMaxH3V2TransportError as exc:
                    # A transient provider/network failure must retain the
                    # bound task and return to reconcile with bounded backoff;
                    # it must never issue a second submit or become a fake
                    # terminal success.  Malformed/non-retryable responses
                    # fall through to the fail-closed quarantine boundary.
                    if not getattr(exc, "retryable", False):
                        raise
                    delay = min(max(self.config.poll_seconds, 0.05) * (2 ** min(poll_attempt, 5)), 5.0)
                    next_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
                    await self._defer_provider_reconcile(
                        lease_ref[0], next_at, provider_generation_id=task_id
                    )
                    poll_attempt += 1
                    if not await self._wait_remote_video_poll(
                        run.run_id,
                        lease_ref,
                        delay,
                        provider=provider,
                        generation_id=task_id,
                    ):
                        return run.run_id
                    continue
                except FencingError:
                    return run.run_id
                if response is None:
                    # ``None`` is not a provider query receipt.  The lease
                    # helper also uses ``None`` for an observed cancellation,
                    # so only preserve a terminal cancellation; otherwise
                    # quarantine the malformed response instead of leaving a
                    # submitted task permanently stuck without a reconcile
                    # deadline.
                    current_after_query = await self._get(run.run_id)
                    current_after_status = getattr(
                        getattr(current_after_query, "status", None),
                        "value",
                        getattr(current_after_query, "status", None),
                    )
                    if current_after_status in {"cancelled", "failed", "quarantined", "succeeded"}:
                        return run.run_id
                    raise ValueError("remote provider query returned no typed response")
                task = getattr(response, "task", None)
                response_task_id = getattr(task, "id", None)
                if not isinstance(response_task_id, str) or response_task_id != task_id:
                    # A query response for a different task must never be
                    # treated as an observation for the durably bound task;
                    # accepting it could publish another user's media under
                    # this Run's provenance.
                    raise ValueError("remote provider task identity does not match the bound task")
                status = getattr(task, "normalized_status", None)
                if callable(status):
                    status = status()
                status_value = getattr(status, "value", status)
                if status_value not in {item.value for item in MiniMaxH3V2TaskStatus}:
                    raise ValueError("remote provider returned an unknown status")
                if status_value in {"queued", "submitted", "processing"}:
                    delay = min(max(self.config.poll_seconds, 0.05) * (2 ** min(poll_attempt, 5)), 5.0)
                    next_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
                    await self._record_provider_observation(
                        lease_ref[0], status_value, provider_generation_id=task_id, next_reconcile_at=next_at
                    )
                    poll_attempt += 1
                    if not await self._wait_remote_video_poll(
                        run.run_id,
                        lease_ref,
                        delay,
                        provider=provider,
                        generation_id=task_id,
                    ):
                        return run.run_id
                    continue
                if status_value == "cancelled":
                    await self._record_provider_observation(lease_ref[0], "cancelled", provider_generation_id=task_id)
                    await self._cancel(lease_ref[0])
                    return run.run_id
                if status_value == "failed":
                    await self._record_provider_observation(lease_ref[0], "failed", provider_generation_id=task_id)
                    await self._fail(lease_ref[0], "remote_provider_failed")
                    return run.run_id
                if status_value != "succeeded":
                    raise ValueError("remote provider returned an unsupported status")

                # Terminal adoption is fenced to the one official MiniMax H3
                # V2 generation contract.  The provider task ID was checked
                # above; require the remaining wire identity fields before we
                # turn a terminal response into a downloadable output.  This
                # prevents a provider adapter (or a malformed response) from
                # publishing media from another model/task modality under the
                # durably bound Run.  In-flight responses may omit these
                # fields, but a success carrying output may not.
                if (
                    getattr(task, "model", None) != "MiniMax-H3"
                    or getattr(task, "task_type", None) != "generation"
                    or getattr(task, "modality", None) != "video"
                ):
                    raise ValueError("remote provider terminal task metadata does not match MiniMax H3 V2")

                output_reference = output_reference_from_query(
                    response,
                    provider_id=_MINIMAX_REMOTE_VIDEO_PROVIDER,
                    model_id=_MINIMAX_REMOTE_VIDEO_MODEL,
                )
                await self._record_provider_observation(
                    lease_ref[0], "succeeded", provider_generation_id=task_id
                )
                current = await self._get(run.run_id)
                if current.cancel_requested:
                    await self._cancel_remote_provider(task_id, provider=provider)
                    await self._cancel(lease_ref[0])
                    return run.run_id
                current_status = getattr(getattr(current, "status", None), "value", getattr(current, "status", None))
                if current_status != "output_pending":
                    await self._mark_output_pending(lease_ref[0])
                downloader = getattr(provider, "download", None) or getattr(provider, "fetch_output", None)
                if not callable(downloader):
                    raise ValueError("remote provider downloader is unavailable")
                downloaded = await self._remote_video_call_with_lease(
                    run.run_id,
                    lease_ref,
                    lambda: downloader(output_reference.locator),
                    provider=provider,
                    generation_id=task_id,
                )
                if downloaded is None:
                    return run.run_id
                downloaded = coerce_remote_video_download(downloaded, locator=output_reference.locator)
                payload = downloaded.data
                mime_type = downloaded.mime_type
                if len(payload) > self.config.max_output_bytes:
                    raise ValueError("remote provider video exceeds worker limit")
                declared: dict[str, Any] = {"mime_type": mime_type, "checksum": hashlib.sha256(payload).hexdigest(), "byte_size": len(payload)}
                duration = getattr(task, "duration", None)
                if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
                    declared["duration_ms"] = int(round(float(duration) * 1000))
                width = getattr(task, "width", None)
                height = getattr(task, "height", None)
                if isinstance(width, int) and width > 0:
                    declared["width"] = width
                if isinstance(height, int) and height > 0:
                    declared["height"] = height
                if self.config.video_probe is not None:
                    metadata = self.config.video_probe(payload, declared, output_reference)
                    if inspect.isawaitable(metadata):
                        metadata = await metadata
                    if isinstance(metadata, Mapping):
                        metadata = probe_video_metadata(payload, metadata, policy=self.config.video_probe_policy)
                    elif hasattr(metadata, "validate"):
                        metadata = metadata.validate(payload, policy=self.config.video_probe_policy)
                    else:
                        raise VideoMetadataError("remote video probe returned invalid metadata")
                    if str(getattr(metadata, "mime_type", "")).split(";", 1)[0].strip().lower() != mime_type:
                        raise VideoMetadataError("remote video probe MIME does not match provider output")
                else:
                    try:
                        metadata = probe_video_metadata(payload, declared, policy=self.config.video_probe_policy)
                    except VideoMetadataError as declared_error:
                        try:
                            metadata = await self._probe_video_with_ffprobe(payload, declared)
                        except VideoMetadataError:
                            raise declared_error
                cas_object = self.storage.ingest(
                    payload,
                    mime_type=metadata.mime_type,
                    width=metadata.width,
                    height=metadata.height,
                    duration_ms=metadata.duration_ms,
                    metadata={"media_kind": "video", "video_probe": metadata.to_storage_metadata(), "remote_video": output_reference.durable_projection()},
                    provenance={"source": "remote_video", "provider": _MINIMAX_REMOTE_VIDEO_PROVIDER, "model": _MINIMAX_REMOTE_VIDEO_MODEL, "provider_task_id": task_id},
                )
                completed = await self._ingest_output(
                    lease_ref[0],
                    manifest,
                    {
                        "asset_id": cas_object.asset_id,
                        "workspace_id": self.scope.workspace_id,
                        "project_id": self.scope.project_id,
                        "checksum": cas_object.checksum,
                        "mime_type": cas_object.mime_type,
                        "byte_size": cas_object.byte_size,
                        "width": cas_object.width,
                        "height": cas_object.height,
                        "duration_ms": cas_object.duration_ms,
                        "storage_key": cas_object.storage_key,
                        "state": cas_object.state.value,
                        "source": "remote_video",
                        "metadata": cas_object.metadata or {},
                        "provenance": cas_object.provenance or {},
                    },
                )
                await self._reconcile_canvas_completed(run, completed)
                if self.video_store is not None:
                    recorder = getattr(self.video_store, "record_output", None)
                    if callable(recorder):
                        result = recorder(self.scope.model_copy(update={"principal_id": run.principal_id}), completed)
                        if inspect.isawaitable(result):
                            await result
                await self._record_gallery_item_for_output(run, cas_object, completed)
                return run.run_id
        except FencingError:
            return run.run_id
        except Exception as exc:
            try:
                current = await self._get(run.run_id)
                if getattr(current, "provider_generation_id", None) is None and getattr(current, "provider_generation_state", None) == "submitting":
                    await self._mark_provider_submit_uncertain(lease_ref[0])
                    return run.run_id
                status = getattr(getattr(current, "status", None), "value", getattr(current, "status", None))
                if status in {"succeeded", "failed", "cancelled", "quarantined"}:
                    return run.run_id
                malformed = isinstance(exc, (ValueError, TypeError, MiniMaxH3V2TransportError))
                await self._fail(
                    lease_ref[0],
                    "remote_provider_malformed" if malformed else "remote_provider_failed",
                    quarantine=bool(getattr(current, "output_pending", False)) or malformed,
                )
            except FencingError:
                pass
            return run.run_id

    async def _resolve_image_transform_source(
        self,
        prepared: ImageTransformPreparedRequest,
    ) -> tuple[bytes, Any]:
        resolver = getattr(self.store, "resolve_asset_metadata", None)
        if not callable(resolver):
            raise ImageTransformError("image_transform_source_resolver_unavailable")
        metadata = resolver(self.scope, prepared.source.asset_id)
        if inspect.isawaitable(metadata):
            metadata = await metadata
        if (
            getattr(metadata, "asset_id", None) != prepared.source.asset_id
            or getattr(metadata, "checksum", None) != prepared.source.checksum
            or str(getattr(metadata, "mime_type", "")).lower() != prepared.source.mime_type
        ):
            raise ImageTransformError("image_transform_source_snapshot_mismatch")
        if prepared.source.width is not None and getattr(metadata, "width", None) not in {
            None,
            prepared.source.width,
        }:
            raise ImageTransformError("image_transform_source_dimensions_mismatch")
        if prepared.source.height is not None and getattr(metadata, "height", None) not in {
            None,
            prepared.source.height,
        }:
            raise ImageTransformError("image_transform_source_dimensions_mismatch")

        verifier = getattr(self.storage, "verify", None)
        if callable(verifier) and not verifier(metadata.storage_key, metadata.checksum):
            raise ImageTransformError("image_transform_source_checksum_mismatch")
        try:
            with self.storage.open(metadata.storage_key) as handle:
                payload = handle.read(self.config.max_output_bytes + 1)
        except Exception as exc:
            raise ImageTransformError("image_transform_source_unavailable") from exc
        if len(payload) > self.config.max_output_bytes:
            raise ImageTransformError("image_transform_source_too_large")
        if hashlib.sha256(payload).hexdigest() != prepared.source.checksum:
            raise ImageTransformError("image_transform_source_checksum_mismatch")
        return payload, metadata

    async def _run_local_media_once(
        self,
        lease: Lease,
        run: RunSnapshot,
        manifest: ExecutionManifest,
    ) -> str:
        if (
            run.executor_kind != "local_media"
            or run.purpose != "image_transform"
            or run.output_kind != "image"
            or manifest.executor_kind != "local_media"
            or manifest.purpose != "image_transform"
        ):
            await self._fail(lease, "image_transform_contract_invalid", quarantine=True)
            return run.run_id
        try:
            prepared = ImageTransformPreparedRequest.model_validate(run.request_json)
            if tuple(run.input_asset_ids or ()) != prepared.input_asset_ids:
                raise ImageTransformError("image_transform_run_inputs_mismatch")
            if tuple(manifest.input_asset_ids or ()) != prepared.input_asset_ids:
                raise ImageTransformError("image_transform_manifest_inputs_mismatch")

            current = await self._get(run.run_id)
            if current.cancel_requested:
                await self._cancel(lease)
                return run.run_id

            source_payload, _source_metadata = await self._resolve_image_transform_source(prepared)
            await self._set_progress(lease, 0.15)
            result = await asyncio.to_thread(
                transform_image_bytes,
                source_payload,
                expected_mime_type=prepared.source.mime_type,
                source_checksum=prepared.source.checksum,
                source_label=prepared.source.label,
                spec=prepared.spec,
            )
            if len(result.payload) > self.config.max_output_bytes:
                raise ImageTransformError("image_transform_output_too_large")

            current = await self._get(run.run_id)
            if current.cancel_requested:
                await self._cancel(lease)
                return run.run_id
            lease = await self._heartbeat(lease)
            await self._set_progress(lease, 0.70)

            asset_provenance = {
                "source": "image_transform",
                "operation": "parsed",
                "metadata": "parsed",
            }
            output_provenance = {
                "image_transform": {
                    "source_asset_id": prepared.source.asset_id,
                    "source_checksum": prepared.source.checksum,
                    "spec_digest": prepared.spec_digest,
                    "resolved_output_format": prepared.resolved_output_format,
                    "metadata_detected": list(result.detected_metadata),
                    "metadata_embedded": list(result.embedded_metadata),
                    "warnings": list(result.warnings),
                }
            }
            related_assets: list[dict[str, Any]] = []
            for index, sidecar in enumerate(result.sidecars):
                if len(sidecar.payload) > self.config.max_output_bytes:
                    raise ImageTransformError("image_transform_sidecar_too_large")
                sidecar_label = f"{result.label}{sidecar.label_suffix}"
                sidecar_obj = self.storage.ingest(
                    sidecar.payload,
                    mime_type=sidecar.mime_type,
                    metadata={
                        "label": sidecar_label,
                        "image_transform_role": sidecar.role,
                    },
                    provenance=asset_provenance,
                )
                related_assets.append(
                    {
                        "role": sidecar.role,
                        "asset_id": sidecar_obj.asset_id,
                        "workspace_id": self.scope.workspace_id,
                        "project_id": self.scope.project_id,
                        "checksum": sidecar_obj.checksum,
                        "mime_type": sidecar_obj.mime_type,
                        "byte_size": sidecar_obj.byte_size,
                        "width": sidecar_obj.width,
                        "height": sidecar_obj.height,
                        "duration_ms": sidecar_obj.duration_ms,
                        "storage_key": sidecar_obj.storage_key,
                        "state": sidecar_obj.state.value,
                        "source": "image_transform",
                        "label": sidecar_label,
                        "metadata": sidecar_obj.metadata or {},
                        "provenance": sidecar_obj.provenance or asset_provenance,
                        "ordinal": index,
                    }
                )

            cas_object = self.storage.ingest(
                result.payload,
                mime_type=result.mime_type,
                width=result.width,
                height=result.height,
                metadata={
                    "label": result.label,
                    "media_kind": "image",
                    "image_transform": {
                        "resolved_output_format": prepared.resolved_output_format,
                        "metadata_embedded": list(result.embedded_metadata),
                    },
                },
                provenance=asset_provenance,
            )
            await self._set_progress(lease, 0.90)
            await self._mark_output_pending(lease)
            completed = await self._ingest_output(
                lease,
                manifest,
                {
                    "asset_id": cas_object.asset_id,
                    "workspace_id": self.scope.workspace_id,
                    "project_id": self.scope.project_id,
                    "checksum": cas_object.checksum,
                    "mime_type": cas_object.mime_type,
                    "byte_size": cas_object.byte_size,
                    "width": cas_object.width,
                    "height": cas_object.height,
                    "duration_ms": cas_object.duration_ms,
                    "storage_key": cas_object.storage_key,
                    "state": cas_object.state.value,
                    "source": "image_transform",
                    "label": result.label,
                    "metadata": cas_object.metadata or {},
                    "provenance": cas_object.provenance or asset_provenance,
                    "related_assets": related_assets,
                    "output_provenance": output_provenance,
                },
            )
            await self._record_gallery_item_for_output(run, cas_object, completed)
            return run.run_id
        except FencingError:
            return run.run_id
        except ImageTransformError as exc:
            code = str(exc)[:120] or "image_transform_failed"
            quarantine = any(
                marker in code
                for marker in (
                    "snapshot_mismatch",
                    "checksum_mismatch",
                    "contract_invalid",
                    "inputs_mismatch",
                )
            )
            try:
                await self._fail(lease, code, quarantine=quarantine)
            except FencingError:
                pass
            return run.run_id
        except Exception:
            try:
                await self._fail(lease, "image_transform_failed", quarantine=True)
            except FencingError:
                pass
            return run.run_id

    @staticmethod
    def _image_postprocess_provenance(result: ImagePostprocessResult) -> dict[str, Any]:
        """Project only bounded postprocess facts into CAS/output metadata."""

        return {
            str(key): value
            for key, value in (result.provenance or {}).items()
            if isinstance(key, str)
        }

    def _flux3_klein_edit_callback(
        self,
        run: RunSnapshot,
        manifest: ExecutionManifest,
        *,
        child_prompt_ids: list[str] | None = None,
        child_receipts: list[dict[str, Any]] | None = None,
        parent_loop: asyncio.AbstractEventLoop | None = None,
        active_child_futures: list[Any] | None = None,
    ) -> Flux3KleinEditCallback:
        """Return the worker-owned official Klein image-edit bridge.

        The callback runs from the CPU refine thread, so it creates a small
        event loop for each crop.  The parent ``_postprocess_generated_image``
        heartbeat continues renewing the parent lease while this transient
        child prompt is submitted, polled, and fetched.  A child prompt is
        deliberately not retried independently: a worker restart re-fetches
        the durable parent output and reruns the crop sequence before the
        final CAS commit.
        """

        def callback(request: Flux3KleinEditRequest) -> bytes:
            coroutine = self._execute_flux3_klein_edit(
                run,
                manifest,
                request,
                child_prompt_ids=child_prompt_ids,
                child_receipts=child_receipts,
            )
            if parent_loop is None:
                return asyncio.run(coroutine)
            future = asyncio.run_coroutine_threadsafe(coroutine, parent_loop)
            if active_child_futures is not None:
                active_child_futures.append(future)
            try:
                return future.result(timeout=self.config.max_poll_seconds)
            except TimeoutError as exc:
                future.cancel()
                raise Flux3KleinRefineError(
                    "FLUX3 Klein official Edit callback timed out",
                    code="edit_timeout",
                ) from exc
            finally:
                if active_child_futures is not None:
                    try:
                        active_child_futures.remove(future)
                    except ValueError:
                        pass

        return callback

    async def _execute_flux3_klein_edit(
        self,
        run: RunSnapshot,
        manifest: ExecutionManifest,
        request: Flux3KleinEditRequest,
        *,
        child_prompt_ids: list[str] | None = None,
        child_receipts: list[dict[str, Any]] | None = None,
    ) -> bytes:
        """Run one official Klein image-edit crop through ComfyUI."""

        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        capabilities = await self.adapter.capabilities()
        dependency_report = None
        try:
            from generation_studio.flux3_klein_readiness import runtime_dependency_readiness

            dependency_report = runtime_dependency_readiness(capabilities)
        except Exception as exc:  # pragma: no cover - defensive adapter seam
            raise ComfyAdapterError("FLUX3 Klein edit runtime readiness is unavailable") from exc
        if dependency_report.get("ready") is not True:
            error = ComfyAdapterError("FLUX3 Klein edit runtime dependencies are unavailable")
            error.code = "runtime_dependency_unavailable"
            raise error

        selection_payload = _image_selection_payload(request_json)
        if not isinstance(selection_payload, Mapping):
            raise ComfyAdapterError("FLUX3 Klein edit selection is missing")
        selection = _comfy_image_selection(selection_payload)
        if isinstance(request_json.get("provider_model_id"), str):
            selection = {**dict(selection), "provider_model_id": request_json["provider_model_id"]}
        try:
            from generation_studio.flux3_klein_profiles import resolve_flux3_klein_profile
            from generation_studio.flux3_klein_workflows import (
                FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS,
                bind_flux3_klein_image_graph,
                build_flux3_klein_graph,
            )

            profile = resolve_flux3_klein_profile(selection)
            if profile is None:
                raise ValueError("FLUX3 Klein edit selection is invalid")
            graph = build_flux3_klein_graph(variant=profile.variant, mode="image_edit")
            settings = dict(_comfy_image_settings(request_json))
            settings.update(
                {
                    "positive_prompt": request.prompt,
                    "negative_prompt": "",
                    "prompt_upsampling_enabled": prompt_upsampling_enabled(
                        request_json,
                        graph=graph,
                    ),
                }
            )
            seed = _strict_image_seed(request_json)
            settings["seed"] = seed if seed is not None else 0
            crop_width = max(64, int(request.crop_box[2] - request.crop_box[0]))
            crop_height = max(64, int(request.crop_box[3] - request.crop_box[1]))
            settings["width"] = min(4096, ((crop_width + 15) // 16) * 16)
            settings["height"] = min(4096, ((crop_height + 15) // 16) * 16)
            filename = (
                f"generation_studio_flux3_klein_refine_{request.kind}_"
                f"{hashlib.sha256(request.crop_bytes).hexdigest()[:24]}.png"
            )
            staged_name = await self.adapter.stage_image_input(
                filename,
                request.crop_bytes,
                "image/png",
            )
            bound = bind_flux3_klein_image_graph(
                graph,
                selection=selection,
                settings=settings,
                capabilities=capabilities,
                runtime_bindings=FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS,
                reference_image_names=(staged_name,),
            )
        except ComfyAdapterError:
            raise
        except Exception as exc:
            raise ComfyAdapterError("FLUX3 Klein official image-edit binding failed") from exc

        submission = await self.adapter.submit(bound, manifest)
        if child_prompt_ids is not None:
            child_prompt_ids.append(submission.prompt_id)
        completed = False
        child_prompt_id = submission.prompt_id
        try:
            for _attempt in range(self.config.max_poll_attempts):
                current = await self._get(run.run_id)
                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                    raise ComfyAdapterError("FLUX3 Klein refine cancelled")
                progress = await self.adapter.progress(submission.prompt_id)
                if progress.state in {"failed", "error", "failure"}:
                    raise ComfyAdapterError("FLUX3 Klein official image-edit failed")
                if progress.state in {"succeeded", "completed", "done"}:
                    break
                await asyncio.sleep(self.config.poll_seconds)
            else:
                raise ComfyAdapterError("FLUX3 Klein official image-edit timed out")
            history = await self.adapter.history(submission.prompt_id)
            if child_receipts is not None:
                child_receipt: dict[str, Any] = {
                    "prompt_id": submission.prompt_id,
                    "workflow_key": "builtin_flux3_klein",
                    "workflow_mode": "image_edit",
                    "parent_workflow_version_id": manifest.workflow_version_id,
                    "compiled_graph_hash": hashlib.sha256(
                        json.dumps(bound, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                    ).hexdigest(),
                    "kind": request.kind,
                }
                try:
                    child_capture = capture_flux3_klein_prompt(
                        history,
                        original_prompt=request.prompt,
                        enabled=prompt_upsampling_enabled(request_json, graph=bound),
                        prompt_id=submission.prompt_id,
                        graph=bound,
                        model=prompt_upsampler_model(request_json),
                        require_capture=False,
                    )
                    child_receipt["prompt_capture"] = child_capture.as_dict()
                except Flux3KleinPromptCaptureError:
                    child_receipt["prompt_capture"] = {"status": "missing"}
                child_receipts.append(child_receipt)
            reference = self._first_output(submission.prompt_id, history)
            output = await self._fetch_image_payload(reference)
            completed = True
            return output
        finally:
            if completed:
                if child_prompt_ids is not None:
                    try:
                        child_prompt_ids.remove(child_prompt_id)
                    except ValueError:
                        pass
            else:
                try:
                    await self.adapter.cancel(child_prompt_id)
                except Exception:
                    pass

    async def _postprocess_generated_image(
        self,
        run: RunSnapshot,
        lease: Lease,
        payload: bytes,
        mime_type: str,
        dimensions: tuple[int, int] | None = None,
        generation_facts: Mapping[str, Any] | None = None,
        manifest: Any | None = None,
    ) -> tuple[Lease, ImagePostprocessResult | None]:
        """Run normal-image postprocessing while retaining the Run lease.

        The detector is a bounded external subprocess.  A sibling heartbeat
        keeps the existing lease/cancel/fence contract alive while it runs;
        cancellation prevents the worker from publishing either the source
        bytes or a partially processed result.
        """

        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        try:
            request_image_save = _image_save_settings(request_json)
            manifest_image_save = _manifest_image_save_settings(manifest)
            if manifest_image_save is not None and request_image_save is not None and manifest_image_save != request_image_save:
                raise GeneratedImageSaveError("image_save manifest does not match the request")
            image_save = manifest_image_save or request_image_save
            studio_projection = None
            if image_save is not None:
                studio_projection = build_generation_studio_projection(
                    request_json,
                    manifest=(manifest.model_dump(mode="json") if callable(getattr(manifest, "model_dump", None)) else manifest),
                    generation_facts=generation_facts,
                )
                # The expanded prompt is learned from Comfy history after
                # submit.  Include that exact capture in the existing Studio
                # metadata envelope so JPEG's final encoder retains it.
                facts = generation_facts if isinstance(generation_facts, Mapping) else {}
                prompt_capture = facts.get("flux3_klein") or facts.get("flux3_klein_prompt")
                if isinstance(prompt_capture, Mapping):
                    full_receipt = flux3_klein_manifest_provenance(
                        request_json,
                        manifest=(manifest.model_dump(mode="json") if callable(getattr(manifest, "model_dump", None)) else manifest),
                        status=prompt_capture.get("status") if isinstance(prompt_capture.get("status"), str) else "missing",
                    )
                    full_receipt.update(dict(prompt_capture))
                    studio_projection["flux3_klein"] = full_receipt
        except (TypeError, ValueError) as exc:
            raise GeneratedImageSaveError("image_save settings are invalid") from exc

        active_child_prompt_ids: list[str] = []
        active_child_futures: list[Any] = []
        child_receipts: list[dict[str, Any]] = []
        parent_loop = asyncio.get_running_loop()

        def process(settings: AutoMosaicSettings) -> ImagePostprocessResult:
            source_metadata = capture_image_metadata(payload) if image_save is not None else None
            refine_provenance: dict[str, Any] = {}
            refined_payload = payload
            if _is_flux3_klein_image_request(request_json) and _flux3_klein_refine_requested(request_json):
                refine_source_checksum = hashlib.sha256(payload).hexdigest()
                child_prompt_ids = active_child_prompt_ids
                edit_callback = self.config.flux3_klein_edit_callback
                if edit_callback is None:
                    if not isinstance(manifest, ExecutionManifest):
                        raise Flux3KleinRefineError(
                            "FLUX3 Klein official Edit requires an execution manifest",
                            code="manifest_unavailable",
                        )
                    edit_callback = self._flux3_klein_edit_callback(
                        run,
                        manifest,
                        child_prompt_ids=active_child_prompt_ids,
                        child_receipts=child_receipts,
                        parent_loop=parent_loop,
                        active_child_futures=active_child_futures,
                    )
                refine_settings = {
                    "face_enabled": request_json.get(
                        "face_refine_enabled",
                        _image_settings(request_json).get("face_refine_enabled", False),
                    ),
                    "hand_enabled": request_json.get(
                        "hand_refine_enabled",
                        _image_settings(request_json).get("hand_refine_enabled", False),
                    ),
                }
                refine_result = refine_flux3_klein_image(
                    payload,
                    settings=refine_settings,
                    detector=self.config.flux3_klein_detector,
                    edit_callback=edit_callback,
                )
                refined_payload = bytes(refine_result.content)
                refine_provenance["flux3_klein_refine"] = {
                    **refine_result.as_dict(),
                    "source_checksum": refine_source_checksum,
                    "output_checksum": hashlib.sha256(refined_payload).hexdigest(),
                    "original_source_retained": refine_result.applied_count == 0,
                    "child_prompt_ids": list(child_prompt_ids),
                    "child_receipts": list(child_receipts),
                    "retry_policy": "rerun_from_original_output",
                }
            process_kwargs: dict[str, Any] = {"mime_type": mime_type, "settings": settings}
            if dimensions is not None and not settings.enabled:
                process_kwargs["dimensions"] = dimensions
            result = process_generated_image(refined_payload, **process_kwargs)
            if image_save is None:
                return replace(
                    result,
                    provenance={**dict(result.provenance), **refine_provenance},
                )
            saved = save_generated_image(
                result.content,
                mime_type=result.mime_type,
                settings=image_save,
                source_metadata=source_metadata,
                studio_projection=studio_projection,
                source_checksum=result.original_checksum,
                source_content=refined_payload,
            )
            return replace(
                result,
                content=saved.content,
                mime_type=saved.mime_type,
                width=saved.width,
                height=saved.height,
                output_checksum=saved.output_checksum,
                step_order=(*result.step_order, "image_save"),
                provenance={
                    **dict(result.provenance),
                    **refine_provenance,
                    **dict(saved.provenance),
                },
            )

        if (
            getattr(run, "purpose", None) not in {None, "image_generation"}
            or getattr(run, "output_kind", None) not in {None, "image"}
        ):
            # Legacy/fake image runs and non-D02 image purposes still use the
            # common image ingest below; they receive a deterministic no-op
            # result and never inherit the auto-mosaic setting.
            return lease, await asyncio.to_thread(process, AutoMosaicSettings())
        try:
            settings: AutoMosaicSettings = resolve_auto_mosaic_settings(request_json)
        except (TypeError, ValueError) as exc:
            raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE) from exc

        refine_requested = (
            _is_flux3_klein_image_request(request_json)
            and _flux3_klein_refine_requested(request_json)
        )
        lease_ref = [lease]

        async def maintain_lease() -> None:
            while True:
                await asyncio.sleep(self._remote_heartbeat_interval())
                current = await self._get(run.run_id)
                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                    for child_prompt_id in tuple(active_child_prompt_ids):
                        try:
                            await self.adapter.cancel(child_prompt_id)
                        except Exception:
                            pass
                    await self._cancel(lease_ref[0])
                    return
                lease_ref[0] = await self._heartbeat(lease_ref[0])

        async def cleanup_active_children() -> None:
            for future in tuple(active_child_futures):
                try:
                    future.cancel()
                except Exception:
                    pass
            # Let run_coroutine_threadsafe cancellation callbacks run before
            # sending the adapter-level prompt cancellation.
            await asyncio.sleep(0)
            for child_prompt_id in tuple(active_child_prompt_ids):
                try:
                    await self.adapter.cancel(child_prompt_id)
                except Exception:
                    pass
                try:
                    active_child_prompt_ids.remove(child_prompt_id)
                except ValueError:
                    pass

        operation_task = asyncio.create_task(asyncio.to_thread(process, settings))
        # A face/hand refine can invoke a second Comfy prompt even when
        # auto-mosaic is OFF, so it still needs the same lease heartbeat.
        if not settings.enabled and not refine_requested:
            try:
                return lease_ref[0], await operation_task
            finally:
                await cleanup_active_children()
                await self._stop_remote_task(operation_task)

        heartbeat_task = asyncio.create_task(maintain_lease())
        try:
            done, _pending = await asyncio.wait(
                (operation_task, heartbeat_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if operation_task in done:
                try:
                    result = await operation_task
                except ImagePostprocessError as exc:
                    # InMemoryRunQueue fences against the Lease expiry value
                    # in addition to the worker/token pair.  Carry the most
                    # recent heartbeat lease into the failure boundary.
                    exc.lease = lease_ref[0]
                    raise
                current = await self._get(run.run_id)
                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                    await self._cancel(lease_ref[0])
                    return lease_ref[0], None
                return lease_ref[0], result
            # A heartbeat task only completes when cancellation has already
            # been durably acknowledged.  Never publish the detector result.
            await heartbeat_task
            return lease_ref[0], None
        finally:
            await cleanup_active_children()
            await self._stop_remote_task(operation_task)
            await self._stop_remote_task(heartbeat_task)

    async def run_once(self) -> str | None:
        lease = await self._claim()
        if lease is None:
            return None
        try:
            run = await self._start(lease)
        except FencingError:
            return lease.run_id
        try:
            reject_retired_inpaint_request(run.request_json or {})
        except AnimaReferenceError as exc:
            try:
                await self._fail(lease, exc.reason, quarantine=True)
            except FencingError:
                pass
            return lease.run_id
        # 外部Frame/Maskはsubmit時だけでなく実行直前にもimmutable CAS pinを照合。
        # 既存Presetのみの旧requestにはこの追加検証を適用しない。
        external = (run.request_json or {}).get("external_submission")
        operation = external.get("operation") if isinstance(external, Mapping) else None
        if operation is not None:
            from types import SimpleNamespace

            from generation_studio.canvas_media import resolve_canvas_image_source
            from generation_studio.domain import ScopeViolation
            from generation_studio.image_semantics import IMAGE_MAX_TOTAL_INPUT_ASSETS

            try:
                if not isinstance(operation, Mapping):
                    raise ValueError("external operation is invalid")
                references = operation.get("reference_frames", ())
                if (
                    not isinstance(references, (list, tuple))
                    or len(references) > IMAGE_MAX_TOTAL_INPUT_ASSETS
                ):
                    raise ValueError("external reference pins are invalid")
                dimensions = {}
                for reference in references:
                    asset_id = reference["input_asset_id"]
                    if asset_id not in run.input_asset_ids or asset_id in dimensions:
                        raise ValueError("external reference is outside the Run input envelope")
                    expected_checksum = reference["provenance"]["checksum"]
                    if not isinstance(expected_checksum, str) or not re.fullmatch(
                        r"[a-f0-9]{64}", expected_checksum
                    ):
                        raise ValueError("external reference checksum is invalid")
                    source = await resolve_canvas_image_source(
                        self.scope,
                        SimpleNamespace(
                            source_type="asset", source_id=asset_id, source_checksum=expected_checksum
                        ),
                        run_store=self.store,
                        storage=self.storage,
                        include_dimensions=True,
                    )
                    dimensions[asset_id] = (source["width"], source["height"])
                if set(dimensions) != set(operation.get("input_asset_ids", ())):
                    raise ValueError("external reference pins are incomplete")
                spatial = operation.get("spatial")
                expected_inputs = set(dimensions)
                if isinstance(spatial, Mapping) and spatial.get("kind") == "mask":
                    expected_inputs.add(spatial.get("mask_input_asset_id"))
                if expected_inputs != set(run.input_asset_ids):
                    raise ValueError("external Run inputs require exact immutable pins")
                if isinstance(spatial, Mapping) and spatial.get("kind") == "mask":
                    mask_id = spatial["mask_input_asset_id"]
                    if mask_id not in run.input_asset_ids or mask_id in dimensions:
                        raise ValueError("external mask is outside the Run input envelope")
                    mask_checksum = spatial["mask_checksum"]
                    if not isinstance(mask_checksum, str) or not re.fullmatch(
                        r"[a-f0-9]{64}", mask_checksum
                    ):
                        raise ValueError("external mask checksum is invalid")
                    mask = await resolve_canvas_image_source(
                        self.scope,
                        SimpleNamespace(
                            source_type="asset", source_id=mask_id, source_checksum=mask_checksum
                        ),
                        run_store=self.store,
                        storage=self.storage,
                        include_dimensions=True,
                    )
                    if (mask["width"], mask["height"]) != dimensions[
                        spatial["reference_input_asset_id"]
                    ]:
                        raise ValueError("external mask does not match the pinned frame")
            except (ValueError, KeyError, TypeError, ScopeViolation):
                try:
                    await self._fail(lease, "external_reference_stale", quarantine=True)
                except FencingError:
                    pass
                return lease.run_id
        try:
            manifest = await self._manifest_for_run(run)
        except (ValueError, TypeError):
            # A malformed immutable request/manifest must be terminally
            # quarantined while the worker still owns the lease.  In
            # particular, NovelAI dimensions may not silently fall back to a
            # configured 1024² canvas after a restart.
            failure_code = (
                "previs_manifest_invalid"
                if getattr(run, "purpose", None) == "video_previs"
                else "image_transform_manifest_invalid"
                if getattr(run, "executor_kind", None) == "local_media"
                else "remote_manifest_invalid"
            )
            try:
                await self._fail(lease, failure_code, quarantine=True)
            except FencingError:
                pass
            return lease.run_id
        video_runtime_provenance: dict[str, Any] = {}
        comfy_stage = "manifest"
        if (
            getattr(run, "purpose", None) == "body_repair"
            and (
                getattr(run, "executor_kind", None) != "comfy"
                or getattr(run, "output_kind", None) != "image"
            )
        ):
            try:
                await self._fail(
                    lease,
                    "body_repair_run_contract_invalid",
                    quarantine=True,
                )
            except FencingError:
                pass
            return run.run_id
        try:
            # Remote video must be dispatched before any Comfy graph
            # hydration.  There is intentionally no fallback to a local H3
            # graph when the MiniMax provider is unavailable.
            request_for_region = getattr(run, "request_json", {}) or {}
            turbo_contract = _h3_turbo_run_contract(request_for_region) if isinstance(request_for_region, Mapping) else None
            is_klein_region_run = _is_flux3_klein_image_request(request_for_region)
            if (
                getattr(manifest.image_semantics, "region_plan", None) is not None
                and (manifest.provider_id, manifest.model_id) != ("bfl", "flux-3-image")
                and not (
                    getattr(manifest, "executor_kind", None) == "comfy"
                    and is_klein_region_run
                )
            ):
                await self._fail(lease, "unsupported_image_region_plan", quarantine=True)
                return run.run_id
            if getattr(run, "purpose", None) == "video_previs":
                from generation_studio.previs_video_worker import run_previs_video_task

                return await run_previs_video_task(self, lease, run, manifest)
            if getattr(run, "executor_kind", None) == "local_media":
                return await self._run_local_media_once(lease, run, manifest)
            if getattr(run, "executor_kind", None) == "remote_video":
                return await self._run_remote_video_once(lease, run, manifest)
            if getattr(run, "executor_kind", None) == "remote_image":
                return await self._run_remote_image_once(lease, run, manifest)
            if getattr(run, "executor_kind", None) == "local_image_tool":
                return await self._run_local_image_tool_once(lease, run, manifest)
            is_refmod = getattr(run, "purpose", None) == "h3_refmod"
            is_video = not is_refmod and (getattr(run, "output_kind", None) or self.config.output_kind) == "video"
            is_h3 = getattr(run, "purpose", None) in {"h3_base", "h3_reference", "h3_native_fl2va_proof", "h3_native_vae_proof", "h3_official_alias_proof", "h3_turbo_proof"}
            is_comfy_image = (
                getattr(run, "purpose", None) in IMAGE_RUN_PURPOSES
                and getattr(run, "executor_kind", None) == "comfy"
                and not is_video
            )
            request_json = getattr(run, "request_json", {}) or {}
            existing_prompt_id = getattr(run, "prompt_id", None)
            query_only_prompt_recovery = (
                is_comfy_image
                and isinstance(existing_prompt_id, str)
                and bool(existing_prompt_id)
                and (_is_flux3_klein_image_request(request_json) or _is_ph3_image_request(request_json) or _is_qwen_image21_comfy_image_request(request_json))
            )
            is_klein_query_only_recovery = False
            is_known_prompt = False
            is_dasiwa_author_graph = False
            is_klein_graph = False
            is_ph3_graph = False
            is_moss_graph = False
            is_qwen21_graph = False
            qwen21_envelope = None
            is_query_only_recovery = False
            is_production = getattr(run, "purpose", None) == "h3_production"
            is_alias_proof = getattr(run, "purpose", None) == "h3_official_alias_proof"
            alias_output_recovery = None
            if is_alias_proof:
                alias_recovery_getter = getattr(self.store, "get_h3_official_alias_output_recovery", None)
                if not callable(alias_recovery_getter):
                    raise ComfyAdapterError("official alias recovery store is unavailable")
                alias_output_recovery = await alias_recovery_getter(self.scope, run.run_id, existing_prompt_id)
            recovery_check = getattr(self.store, "get_comfy_output_recovery_sha256", None)
            recovery_sha256 = None
            if is_production and isinstance(existing_prompt_id, str) and existing_prompt_id and callable(recovery_check):
                recovery_sha256 = await recovery_check(self.scope, run.run_id, existing_prompt_id)
            if alias_output_recovery is not None:
                if not isinstance(alias_output_recovery, Mapping) or not existing_prompt_id:
                    raise ComfyAdapterError("official alias recovery identity is invalid")
                recovery_sha256 = alias_output_recovery.get("expected_sha256")
                if recovery_sha256 is None:
                    raise ComfyAdapterError("official alias recovery checksum is unavailable")
            if recovery_sha256 is not None and (
                not isinstance(recovery_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", recovery_sha256)
            ):
                raise ValueError("invalid output recovery checksum")
            is_output_recovery = recovery_sha256 is not None
            initial_recovery_graph_hash = None
            if is_production != isinstance(request_json.get("h3_production"), Mapping):
                raise ComfyAdapterError("H3 Production Run purpose/input mismatch")
            if is_refmod != isinstance(request_json.get("h3_refmod"), Mapping):
                raise ComfyAdapterError("RefMod Runのpurposeとsnapshotが一致しません。")
            graph: dict[str, Any]
            registry_graph = False
            runtime_bindings = None
            workflow_record: Any | None = None
            nested_selection = request_json.get("image_selection") if isinstance(request_json, Mapping) else None
            workflow_version_id = request_json.get("workflow_version_id") if isinstance(request_json, Mapping) else None
            if not isinstance(workflow_version_id, str) and isinstance(nested_selection, Mapping):
                workflow_version_id = nested_selection.get("workflow_version_id")
            has_workflow_version = isinstance(workflow_version_id, str) and bool(workflow_version_id)
            # H3 and normal Comfy image runs both use the verified registry.
            # Generic VideoPlan runs may deliberately select a native H3
            # workflow too; they carry ``purpose=video_prompt`` but still have
            # an immutable workflow version and must not fall back to the
            # historical placeholder graph.
            # Legacy fake/video fixtures without a selector retain that narrow
            # compatibility path.
            needs_registry_graph = (
                (is_h3 and (has_workflow_version or self.workflow_registry is not None))
                or is_comfy_image
                or is_refmod
                or (is_video and has_workflow_version)
            )
            comfy_stage = "registry"
            technical_request = None
            alias_technical = request_json.get("h3_official_alias_technical")
            if (getattr(run, "purpose", None) == "h3_official_alias_proof") != (alias_technical is not None):
                raise ComfyAdapterError("official alias proof purpose mismatch")
            alias_recovery = alias_technical is not None and bool(existing_prompt_id)
            turbo_technical = request_json.get("h3_turbo_technical")
            if (getattr(run, "purpose", None) == "h3_turbo_proof") != (turbo_technical is not None):
                raise ComfyAdapterError("Turbo technical proof purpose mismatch")
            if needs_registry_graph:
                if self.workflow_registry is None:
                    raise ComfyAdapterError("Comfy image workflow registry is unavailable" if is_comfy_image else "H3 workflow registry is unavailable")
                if not isinstance(workflow_version_id, str) or not workflow_version_id:
                    raise ComfyAdapterError("Comfy image workflow version is invalid" if is_comfy_image else "H3 workflow version is invalid")
                initial_proof_binding = None
                if is_production:
                    from generation_studio.h3_production_submission import initial_runtime_proof_request
                    initial_proof_binding = initial_runtime_proof_request(run)
                try:
                    legacy_technical = request_json.get("h3_native_fl2va_technical")
                    native_technical = request_json.get("h3_native_technical")
                    technical_request = legacy_technical if legacy_technical is not None else native_technical
                    if ((getattr(run, "purpose", None) == "h3_native_fl2va_proof") != (legacy_technical is not None)
                            or (getattr(run, "purpose", None) == "h3_native_vae_proof") != (native_technical is not None)):
                        raise ComfyAdapterError("FL2VA technical proof purpose mismatch")
                    if turbo_technical is not None:
                        from generation_studio.h3_turbo_bootstrap import get_turbo_technical_proof
                        factory = getattr(self.workflow_registry, "session_factory", None)
                        if (not callable(factory) or not isinstance(turbo_technical, Mapping)
                                or set(turbo_technical) != {"proof_id", "run_key"} or technical_request is not None):
                            raise ComfyAdapterError("Turbo technical proof request is invalid")
                        resolved = await get_turbo_technical_proof(factory, self.scope, workflow_version_id,
                            run_id=run.run_id, run_key=turbo_technical["run_key"])
                        if resolved["initial_runtime_proof"]["proof_id"] != turbo_technical["proof_id"]:
                            raise ComfyAdapterError("Turbo technical proof identity mismatch")
                    elif technical_request is not None:
                        from generation_studio.h3_native_fl2va_bootstrap import get_native_fl2va_technical_proof, get_native_h3_technical_proof
                        factory = getattr(self.workflow_registry, "session_factory", None)
                        if (is_production or is_refmod or not callable(factory) or not isinstance(technical_request, Mapping)
                                or set(technical_request) != {"proof_id", "run_key"}):
                            raise ComfyAdapterError("FL2VA technical proof request is invalid")
                        getter = get_native_fl2va_technical_proof if legacy_technical is not None else get_native_h3_technical_proof
                        resolved = await getter(factory, self.scope, workflow_version_id,
                            run_id=run.run_id, run_key=technical_request["run_key"])
                    elif alias_technical is not None:
                        from generation_studio.h3_official_alias_proof import get_official_alias_technical_proof
                        factory = getattr(self.workflow_registry, "session_factory", None)
                        if (not callable(factory) or not isinstance(alias_technical, Mapping)
                                or set(alias_technical) != {"proof_id", "run_key"}
                                or alias_technical["run_key"] != run.idempotency_key):
                            raise ComfyAdapterError("official alias proof request is invalid")
                        resolved = await get_official_alias_technical_proof(factory, self.scope,
                            version_id=workflow_version_id, run_id=run.run_id, run_key=run.idempotency_key)
                        if resolved["initial_runtime_proof"]["proof_id"] != alias_technical["proof_id"]:
                            raise ComfyAdapterError("official alias proof identity mismatch")
                    elif is_production or is_refmod:
                        from generation_studio.h3_production_runtime import Profile, workflow_record as production_workflow_record
                        production_snapshot = request_json["h3_refmod" if is_refmod else "h3_production"]
                        production_profile = Profile.model_validate(production_snapshot["profile"])
                        production_pin = (production_profile.refmod_creation if is_refmod else
                            production_profile.assembly if production_snapshot["action"] == "assemble" else production_profile.generation)
                        if production_pin is None:
                            raise ComfyAdapterError("RefMod作成Profileを利用できません。" if is_refmod else "H3 Production assembly profile is unavailable")
                        if initial_proof_binding is not None:
                            if (
                                initial_proof_binding["version_id"] != workflow_version_id
                                or initial_proof_binding["compiled_graph_hash"] != production_pin.compiled_graph_hash
                            ):
                                raise ComfyAdapterError("H3 initial workflow proof does not match the pinned version")
                            getter_name = "get_initial_runtime_proof_for_recovery" if is_output_recovery else "get_initial_runtime_proof"
                            proof_getter = getattr(self.workflow_registry, getter_name, None)
                            if not callable(proof_getter):
                                raise ComfyAdapterError("H3 initial workflow proof Registry is unavailable")
                            else:
                                proof_args = dict(initial_proof_binding)
                                proof_id = proof_args.pop("proof_id")
                                proof_version_id = proof_args.pop("version_id")
                                expected_hash = proof_args.pop("compiled_graph_hash")
                                proof_args["expected_compiled_graph_hash"] = expected_hash
                                resolved = proof_getter(self.scope, proof_version_id, proof_id, **proof_args)
                                if inspect.isawaitable(resolved):
                                    resolved = await resolved
                                if is_output_recovery:
                                    from generation_studio.h3_production_submission import initial_proof_recovery_graph_hash
                                    initial_recovery_graph_hash = initial_proof_recovery_graph_hash(resolved, run)
                        else:
                            resolved = await production_workflow_record(self.workflow_registry, self.scope, production_pin)
                    elif request_json.get("ph3_image_technical") is not None:
                        from generation_studio.ph3_image_bootstrap import get_ph3_proof
                        technical = request_json["ph3_image_technical"]
                        factory = getattr(self.workflow_registry, "session_factory", None)
                        if (not is_comfy_image or not callable(factory) or not isinstance(technical, Mapping)
                                or set(technical) != {"proof_id", "run_key"} or technical.get("run_key") != run.idempotency_key):
                            raise ComfyAdapterError("P-H3 initial proof binding invalid")
                        resolved = await get_ph3_proof(factory, self.scope, workflow_version_id,
                            run_id=run.run_id, run_key=run.idempotency_key)
                        if resolved["initial_runtime_proof"]["proof_id"] != technical["proof_id"]:
                            raise ComfyAdapterError("P-H3 initial proof identity mismatch")
                    else:
                        resolved = self.workflow_registry.get(workflow_version_id, scope=self.scope)
                except TypeError:
                    # Small in-memory/test registries may not accept the
                    # production scope keyword; they still remain
                    # server-owned and are not client graph inputs.
                    if initial_proof_binding is not None or alias_technical is not None or turbo_technical is not None or technical_request is not None:
                        raise ComfyAdapterError("H3 initial workflow proof Registry binding is invalid")
                    resolved = self.workflow_registry.get(workflow_version_id)
                if inspect.isawaitable(resolved):
                    resolved = await resolved
                workflow_record = resolved
                compiled = resolved.get("compiled_graph") if isinstance(resolved, Mapping) else getattr(resolved, "compiled_graph", None)
                if not isinstance(compiled, Mapping) or not compiled:
                    raise ComfyAdapterError("verified image workflow has no compiled graph" if is_comfy_image else "verified H3 workflow has no compiled graph")
                if is_comfy_image and _is_qwen_image21_comfy_image_request(request_json):
                    # Strict record validation at fetch time: a record whose
                    # definition, hashes, template, or bindings disagree with
                    # the formal profile x operation contract is rejected
                    # before any stage or submit, in fresh and query-only
                    # runs alike.  Non-Qwen records keep their own shape.
                    self._validate_qwen_image21_comfy_workflow_record(workflow_record, run)
                resolved_version_id = self._record_value(resolved, "version_id") or self._record_value(resolved, "workflow_version_id")
                # Normal image runs require a complete immutable registry
                # record.  Older H3 test/fake registries historically returned
                # only a compiled graph; preserve that narrow compatibility
                # seam while still rejecting a conflicting version when one is
                # actually supplied.
                if is_comfy_image and resolved_version_id != workflow_version_id:
                    raise ComfyAdapterError("workflow registry returned a different version")
                if is_h3 and resolved_version_id is not None and resolved_version_id != workflow_version_id:
                    raise ComfyAdapterError("workflow registry returned a different version")
                requested_definition_id = request_json.get("workflow_definition_id") if isinstance(request_json, Mapping) else None
                resolved_definition_id = self._record_value(resolved, "definition_id") or self._record_value(resolved, "workflow_definition_id")
                if isinstance(requested_definition_id, str) and requested_definition_id and resolved_definition_id is not None and resolved_definition_id != requested_definition_id:
                    raise ComfyAdapterError("workflow registry returned a different definition")
                if isinstance(request_json, Mapping):
                    requested_hashes = {
                        "definition_hash": request_json.get("workflow_definition_hash"),
                        "compiled_graph_hash": request_json.get("compiled_graph_hash"),
                        "compiled_graph_hash_alias": request_json.get("workflow_hash"),
                    }
                    resolved_hashes = {
                        "definition_hash": self._record_value(resolved, "definition_hash") or self._record_value(resolved, "workflow_definition_hash"),
                        "compiled_graph_hash": self._record_value(resolved, "compiled_graph_hash") or self._record_value(resolved, "workflow_hash"),
                        "compiled_graph_hash_alias": self._record_value(resolved, "compiled_graph_hash") or self._record_value(resolved, "workflow_hash"),
                    }
                    for hash_name, requested_hash in requested_hashes.items():
                        if isinstance(requested_hash, str) and requested_hash and (
                            (is_comfy_image and requested_hash != resolved_hashes[hash_name])
                            or (is_h3 and resolved_hashes[hash_name] is not None and requested_hash != resolved_hashes[hash_name])
                        ):
                            raise ComfyAdapterError("workflow registry hash does not match request")
                    requested_compiler = request_json.get("compiler_version")
                    resolved_compiler = self._record_value(resolved, "compiler_version")
                    if isinstance(requested_compiler, str) and requested_compiler and (
                        (is_comfy_image and requested_compiler != resolved_compiler)
                        or (is_h3 and resolved_compiler is not None and requested_compiler != resolved_compiler)
                    ):
                        raise ComfyAdapterError("workflow registry compiler does not match request")
                graph = copy.deepcopy(dict(compiled))
                if turbo_contract is not None:
                    _h3_turbo_check_registry_pin(request_json, resolved, graph)
                # A generic video request opts into H3 binding only when the
                # selected server-owned graph actually contains a native H3
                # conditioning node.  Opaque selector IDs are never guessed.
                if is_video and not is_h3 and not is_production:
                    is_h3 = any(
                        isinstance(node, Mapping)
                        and str(node.get("class_type"))
                        in {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
                        for node in graph.values()
                    )
                registry_graph = True
                runtime_bindings = None
                if isinstance(resolved, Mapping):
                    definition = resolved.get("definition")
                    if isinstance(definition, Mapping):
                        runtime_bindings = definition.get("runtime_bindings")
                    elif hasattr(definition, "runtime_bindings"):
                        runtime_bindings = getattr(definition, "runtime_bindings", None)
                    if runtime_bindings is None:
                        semantic = resolved.get("studio_definition") or resolved.get("definition_json")
                        if isinstance(semantic, Mapping):
                            runtime_bindings = semantic.get("runtime_bindings")
                elif hasattr(resolved, "definition"):
                    runtime_bindings = getattr(resolved.definition, "runtime_bindings", None)
            else:
                # Explicit fake/video worker fixtures may omit a workflow
                # selector entirely.  Preserve their historical placeholder
                # behavior, but never use it for a production image/H3 run
                # that carries a workflow_version_id.
                graph = dict(self.config.graph or {"__studio_server_owned": True})

            # A dedicated Turbo Registry definition cannot be used as an
            # ordinary native workflow by omitting the Run method/settings.
            from generation_studio.h3_turbo_registry import TURBO_BINDING_KEYS
            turbo_binding_names = {str(key) for key in runtime_bindings or ()
                                   if str(key).startswith("turbo_") or str(key) == "h3_turbo"}
            if turbo_binding_names or turbo_contract is not None:
                if (turbo_contract is None or not isinstance(runtime_bindings, Mapping)
                        or set(runtime_bindings) != TURBO_BINDING_KEYS
                        or runtime_bindings.get("turbo_mode") != turbo_contract["mode"]
                        or runtime_bindings.get("turbo_source_graph_hash") != request_json.get("compiled_graph_hash")):
                    raise ComfyAdapterError("H3 Turbo Registry binding and Run do not match")
            if turbo_contract is not None and (not registry_graph or not is_h3 or is_production):
                raise ComfyAdapterError("H3 Turbo requires its registered native Video graph")
            # Existing durable prompts are query-only: do not upload media,
            # rebuild the graph, require a fresh receipt, or post a second prompt.
            turbo_recovery = turbo_contract is not None and isinstance(existing_prompt_id, str) and bool(existing_prompt_id)
            if turbo_recovery:
                getter = getattr(self.store, "get_h3_turbo_execution_receipt", None)
                if not callable(getter):
                    raise ComfyAdapterError("H3 Turbo durable execution receipt store is unavailable")
                stored_receipt = await getter(self.scope, run.run_id)
                recovered_turbo = _h3_turbo_receipt_provenance(run, stored_receipt)
                manifest, facts = _video_execution_provenance(manifest, run, {"h3_turbo": recovered_turbo})
                video_runtime_provenance.update(facts)
            comfy_stage = "bind"
            saved_refmod_requested = request_json.get("saved_refmod") is not None
            feihou_pin = isinstance(runtime_bindings, Mapping) and "feihou" in runtime_bindings
            if feihou_pin or request_json.get("feihou") is not None:
                if not registry_graph or not is_video or not feihou_pin or request_json.get("feihou") is not True:
                    raise ComfyAdapterError("FeiHou Run requires its verified Registry workflow")
                if not existing_prompt_id:
                    from generation_studio.feihou_video_execution import bind_feihou_video
                    if saved_refmod_requested:
                        async def bind_saved_refmod():
                            await self._revalidate_saved_refmod(run)
                            return await bind_feihou_video(self, run, graph, runtime_bindings)

                        graph, lease = await self._comfy_call_with_lease(run.run_id, lease, bind_saved_refmod)
                        if graph is None:
                            return run.run_id
                    else:
                        graph = await bind_feihou_video(self, run, graph, runtime_bindings)
                    feihou_provenance = {
                        "model_id": request_json.get("model_id"),
                        "settings": dict(request_json.get("named_inputs") or {}),
                        "references": list(request_json.get("asset_bindings") or ()),
                        "schema_hash": runtime_bindings["feihou"]["object_info_hash"],
                        "submitted_graph_hash": hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest(),
                    }
                    manifest, facts = _video_execution_provenance(manifest, run, {"feihou": feihou_provenance})
                    video_runtime_provenance.update(facts)
            if is_production:
                if not registry_graph:
                    raise ComfyAdapterError("H3 Production requires the pinned registry graph")
                prepared, lease = await self._prepare_h3_production_with_lease(
                    run,
                    lease,
                    graph,
                    workflow_record,
                    manifest,
                )
                if prepared is None:
                    return run.run_id
                graph, manifest = prepared
            if is_refmod:
                if not registry_graph:
                    raise ComfyAdapterError("RefModには固定したRegistry graphが必要です。")
                from generation_studio.h3_refmod_execution import prepare_execution
                graph, manifest = await prepare_execution(self, run, graph, workflow_record, manifest)
            if is_comfy_image and registry_graph:
                # A run may be queued before Core has persisted a manifest.  In
                # that case derive it from the exact registry record now; if a
                # durable manifest already exists, verify that no workflow
                # hashes or compiler version drifted between queue and worker.
                # Pass the manifest assembled above even for a direct submit
                # without a persisted Core row.  The workflow pin replaces
                # only registry fields and preserves its provenance (notably
                # Variation lineage) from the central manifest merge.
                manifest = self._manifest_for_workflow(run, workflow_record, manifest)
            # H3 graph binding is only valid for a verified registry graph.
            # Lightweight video fixtures intentionally use the historical
            # placeholder graph when no workflow selector/registry is
            # configured; sending that marker through the native H3 binder
            # would fail before the fake Comfy video lifecycle can exercise
            # output probing/quarantine.
            if is_h3 and registry_graph and not is_production and not turbo_recovery and not alias_recovery:
                from generation_studio.pika_h3_flex import (
                    pika_candidate_mode,
                    validate_bound_pika_candidate,
                    validate_pika_profile,
                    validate_pika_reference_video as validate_pika_reference_video_metadata,
                )
                from generation_studio.h3_execution import certified_video_vae_id, verify_certified_video_vae
                from generation_studio.h3_video_vae import video_vae_recognized
                try:
                    video_vae_id = certified_video_vae_id(request_json, runtime_bindings)
                except H3ExecutionError as exc:
                    raise ComfyAdapterError(str(exc)) from exc
                check_video_vae = "h3_video_vae" in request_json or (isinstance(runtime_bindings, Mapping) and "video_vae_id" in runtime_bindings)
                if check_video_vae:
                    fresh_capabilities = getattr(self.adapter, "fresh_capabilities", None)
                    if not callable(fresh_capabilities):
                        raise ComfyAdapterError("fresh H3 video VAE inventory is unavailable")
                    live_vae_capabilities = await fresh_capabilities()
                    if not video_vae_recognized(live_vae_capabilities, video_vae_id):
                        raise ComfyAdapterError("H3 video VAE is not available in the live Comfy loader")
                candidate = isinstance(runtime_bindings, Mapping) and any(str(k).startswith("candidate_") for k in runtime_bindings)
                from generation_studio.h3_pika_relay import RECIPE_ID as PIKA_RELAY_RECIPE_ID
                pika_relay = candidate and runtime_bindings.get("candidate_recipe_id") == PIKA_RELAY_RECIPE_ID
                pika_mode = None if pika_relay else pika_candidate_mode(graph)
                pika_provenance = None
                native_vae_source_verified = False
                if video_vae_id != "official" and pika_mode is None and not candidate:
                    from generation_studio.h3_video_vae import resolve_official_native_source, validate_native_vae_variant
                    keys = {"video_vae_id", "native_h3_mode", "native_h3_official_workflow_version_id", "native_h3_official_render_profile_id", "native_h3_official_graph_hash"}
                    factory = getattr(self.workflow_registry, "session_factory", None)
                    if not isinstance(runtime_bindings, Mapping) or set(runtime_bindings) != keys or not callable(factory) or runtime_bindings.get("native_h3_mode") != request_json.get("h3_mode"):
                        raise ComfyAdapterError("native H3 video VAE source metadata is invalid")
                    try:
                        async with factory() as session:
                            official = await resolve_official_native_source(session, self.scope,
                                workflow_version_id=runtime_bindings["native_h3_official_workflow_version_id"],
                                render_profile_id=runtime_bindings["native_h3_official_render_profile_id"],
                                expected_hash=runtime_bindings["native_h3_official_graph_hash"])
                            validate_native_vae_variant(graph, official.compiled_graph_json,
                                official_graph_hash=runtime_bindings["native_h3_official_graph_hash"],
                                mode=runtime_bindings["native_h3_mode"], video_vae_id=video_vae_id)
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ComfyAdapterError("native H3 video VAE source is not certified") from exc
                    native_vae_source_verified = True
                candidate_prefixes = None
                if candidate:
                    from generation_studio.comfy import comfy_unet_model_id
                    controls = request_json.get("workflow_controls") or {}
                    if not isinstance(controls, Mapping) or request_json.get("model_id") not in (None, comfy_unet_model_id(graph["1"]["inputs"]["unet_name"])):
                        raise ComfyAdapterError("candidate model override is forbidden")
                    token = hashlib.sha256(str(run.run_id).encode("utf-8")).hexdigest()[:24]
                    candidate_prefixes = {"14": f"studio/{token}/preview"}
                    if runtime_bindings.get("candidate_recipe_id") in ("h3-relay-candidate-v1", "h3-relay-lanczos-candidate-v1", PIKA_RELAY_RECIPE_ID):
                        candidate_prefixes["21"] = f"studio/{token}/final"
                if isinstance(runtime_bindings, Mapping) and runtime_bindings.get("pika_h3_mode") is not None and pika_mode is None:
                    raise ComfyAdapterError("Pika registered workflow does not match its fixed graph")
                if pika_mode is not None:
                    if not isinstance(runtime_bindings, Mapping) or runtime_bindings.get("pika_h3_mode") != request_json.get("h3_mode"):
                        raise ComfyAdapterError("Pika mode does not match the registered workflow")
                    try:
                        pika_provenance = validate_pika_profile(
                            graph, str(request_json.get("h3_mode") or ""),
                            [str(item.get("role") or "") for item in request_json.get("asset_bindings", ()) if isinstance(item, Mapping)],
                            str(request_json.get("model_id") or ""),
                            profile=False, video_vae_id=video_vae_id,
                        )
                    except (TypeError, ValueError, KeyError) as exc:
                        raise ComfyAdapterError(str(exc)) from exc
                    live_capabilities = await self.adapter.capabilities()
                    live_loras = live_capabilities.node_input_enums.get("LoraLoaderModelOnly", {}).get("lora_name", ())
                    if not live_capabilities.available or pika_provenance["lora"] not in live_loras:
                        raise ComfyAdapterError("Pika LoRA is not available in the live Comfy loader")
                try:
                    fl2va_observed = {}
                    fl2va_inputs = None
                    if (native_vae_source_verified and technical_request is not None) or turbo_technical is not None:
                        from generation_studio.h3_native_fl2va_proof import resolve_native_technical_assets
                        fl2va_inputs = await resolve_native_technical_assets(store=self.store, storage=self.storage,
                            scope=self.scope, asset_bindings=request_json.get("asset_bindings"), mode=request_json.get("h3_mode"))

                    async def observe_frame(*, role, source_type, source_id, expected_checksum, data, mime, staged_name):
                        expected = fl2va_inputs.get(role) if fl2va_inputs else None
                        if (not expected or role in fl2va_observed or source_type != "asset"
                                or source_id != expected["asset_id"] or data != expected["bytes"]
                                or mime != expected["mime_type"]
                                or staged_name != f"{role}_{expected['checksum'][:24]}.png"):
                            raise H3ExecutionError("FL2VA staged input does not match scoped CAS")
                        fl2va_observed[role] = {k: v for k, v in expected.items() if k != "bytes"}
                        fl2va_observed[role]["staged_name"] = staged_name

                    async def validate_pika_reference_video(payload: bytes, mime: str) -> None:
                        if not mime.startswith("video/"):
                            raise H3ExecutionError("Pika reference video MIME is invalid")
                        probe = await self._probe_video_with_ffprobe(payload, {"mime_type": mime})
                        try:
                            validate_pika_reference_video_metadata(probe.frame_rate, probe.duration_ms)
                        except ValueError as exc:
                            raise H3ExecutionError(str(exc)) from exc
                    bind_request = request_json
                    if turbo_contract is not None:
                        bind_request = copy.deepcopy(dict(request_json))
                        if isinstance(bind_request.get("named_inputs"), Mapping):
                            bind_request["named_inputs"] = dict(bind_request["named_inputs"])
                            bind_request["named_inputs"].pop("steps", None)
                    from generation_studio.h3_dasiwa_cmmh333 import I2VA_RECIPE, RECIPE as DASIWA_CMMH333_RECIPE, author_graph_recipe, bind_author_graph
                    if isinstance(runtime_bindings, Mapping) and runtime_bindings.get("dasiwa_cmmh333") in {DASIWA_CMMH333_RECIPE, I2VA_RECIPE}:
                        if set(runtime_bindings) != {"dasiwa_cmmh333"} or author_graph_recipe(graph) != runtime_bindings["dasiwa_cmmh333"]:
                            raise H3ExecutionError("invalid DaSiWa C-MMH3 registry metadata")
                        is_dasiwa_author_graph = True
                        graph = await bind_author_graph(graph, request_json, scope=self.scope,
                                                        adapter=self.adapter, resolve_asset_bytes=self._resolve_h3_media_bytes,
                                                        run_id=run.run_id)
                    else:
                        graph = await bind_h3_execution_graph(
                            graph,
                            bind_request,
                            scope=self.scope,
                            adapter=self.adapter,
                            resolve_asset_bytes=self._resolve_h3_media_bytes,
                            runtime_bindings=runtime_bindings if registry_graph else None,
                            verified_video_modes=await self._verified_video_modes(run, workflow_record),
                            validate_reference_video=validate_pika_reference_video,
                            candidate_output_prefixes=candidate_prefixes,
                            native_vae_source_verified=native_vae_source_verified,
                            staged_frame_observer=observe_frame if fl2va_inputs is not None else None,
                        )
                except H3ExecutionError as exc:
                    raise ComfyAdapterError(str(exc)) from exc
                controls = request_json.get("workflow_controls")
                # Generic VideoPlan runs pin the verified generation model at
                # the top level, while H3 Director carries the same choice in
                # workflow_controls.  Feed both shapes through the identical
                # live H3 inventory resolver so a registry graph never keeps a
                # stale baked-in UNET filename after its profile selects a
                # different verified model.
                generation_controls = dict(controls) if isinstance(controls, Mapping) else {}
                if not generation_controls.get("generation_model_id"):
                    selected_generation_model = request_json.get("model_id")
                    if isinstance(selected_generation_model, str) and selected_generation_model:
                        generation_controls["generation_model_id"] = selected_generation_model
                if not candidate:
                    graph = await self._apply_h3_generation_model(
                        graph,
                        generation_controls,
                        runtime_bindings if registry_graph else None,
                    )
                    graph = await self._apply_h3_lora(
                        graph,
                        controls,
                        runtime_bindings if registry_graph else None,
                    )
                    # DaSiWa's encoder can reuse its numbered filename after
                    # restart. Give this validation workflow a run-owned
                    # prefix so separate Studio runs cannot overwrite it.
                    for output_node in graph.values():
                        if (isinstance(output_node, dict)
                            and output_node.get("class_type") == "DaSiWa_EnhancedVideoCombine"
                            and isinstance(output_node.get("inputs"), dict)
                            and output_node["inputs"].get("filename_prefix") == "codex_validation/dasiwa_gxsv5_ref2va"):
                            output_node["inputs"]["filename_prefix"] = f"codex_validation/dasiwa_gxsv5_{run.run_id}"
                    if turbo_contract is None:
                        graph = await self._apply_h3_upscale(
                            graph,
                            controls,
                            runtime_bindings if registry_graph else None,
                            {
                                "profile_id": request_json.get("h3_upscale_profile_id"),
                                "base_dimensions": request_json.get("h3_upscale_base_dimensions"),
                                "target_dimensions": request_json.get("h3_upscale_target_dimensions"),
                            },
                        )
                    else:
                        from generation_studio.h3_turbo import build_h3_turbo_graph, validate_h3_turbo_graph
                        from generation_studio.h3_native_fl2va_proof import canonicalize_native_provider_fps
                        if turbo_technical is not None:
                            outputs = [node for node in graph.values() if isinstance(node, Mapping)
                                       and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
                            if len(outputs) != 1 or not isinstance(outputs[0].get("inputs"), dict):
                                raise ComfyAdapterError("Turbo proof output is ambiguous")
                            outputs[0]["inputs"]["filename_prefix"] = "codex_validation/turbo_" + hashlib.sha256(run.run_id.encode("utf-8")).hexdigest()[:24]
                        canonicalize_native_provider_fps(graph)
                        turbo_source_graph = copy.deepcopy(graph)
                        turbo_graph_args = dict(h3_mode=turbo_contract["mode"], generation_method="h3_turbo",
                            relay_hires=False, runtime_bindings=runtime_bindings, steps=turbo_contract["steps"])
                        graph = build_h3_turbo_graph(turbo_source_graph, **turbo_graph_args)
                        validate_h3_turbo_graph(graph, turbo_source_graph, **turbo_graph_args)
                else:
                    from generation_studio.h3_relay import validate_bound_relay_candidate
                    try:
                        if pika_relay:
                            from generation_studio.h3_execution import _bind_certified_pika_relay
                            from generation_studio.h3_pika_relay import build_pika_relay_candidate
                            expected = _bind_certified_pika_relay(build_pika_relay_candidate(), request_json,
                                                                  runtime_bindings, candidate_prefixes)
                            if json.dumps(graph, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
                                raise ValueError("Pika Relay bound graph mismatch")
                        else:
                            validate_bound_relay_candidate(graph, recipe_id=runtime_bindings["candidate_recipe_id"], method=runtime_bindings["candidate_generation_method"], output_prefixes=candidate_prefixes, video_vae_id=video_vae_id)
                    except (ValueError, H3ExecutionError) as exc:
                        raise ComfyAdapterError(str(exc)) from exc
                    canvas = runtime_bindings["candidate_canvas"]
                    candidate_provenance = {
                        "recipe_id": runtime_bindings["candidate_recipe_id"], "generation_method": runtime_bindings["candidate_generation_method"],
                        "source_canvas": {"width": 960, "height": 544, "length": 124, "fps": 24},
                        "primary_canvas": {"width": 960 * canvas["scale"], "height": 544 * canvas["scale"]},
                        "output_slots": dict(runtime_bindings["candidate_outputs"]),
                    }
                    manifest, facts = _video_execution_provenance(manifest, run, {"h3_candidate": candidate_provenance})
                    video_runtime_provenance.update(facts)
                if pika_mode is not None:
                    try:
                        validate_bound_pika_candidate(graph, pika_mode, video_vae_id=video_vae_id)
                    except ValueError as exc:
                        raise ComfyAdapterError(str(exc)) from exc
                    manifest, facts = _video_execution_provenance(manifest, run, {"pika_h3": pika_provenance})
                    video_runtime_provenance.update(facts)
                if check_video_vae:
                    try:
                        verify_certified_video_vae(graph, "relay" if candidate else "pika" if pika_mode else "native", video_vae_id)
                    except H3ExecutionError as exc:
                        raise ComfyAdapterError(str(exc)) from exc
                    manifest, facts = _video_execution_provenance(manifest, run, {"h3_video_vae": video_vae_id})
                    video_runtime_provenance.update(facts)
            if is_comfy_image and registry_graph:
                if run.purpose == "body_repair":
                    graph = await self._bind_body_repair_graph(
                        run,
                        manifest,
                        graph,
                        request_json,
                        runtime_bindings=runtime_bindings,
                    )
                else:
                    reference_image_name = None
                    pose_image_name = None
                    reference_image_names: tuple[str, ...] | None = None
                    checkpoint_binding = runtime_bindings.get("checkpoint") if isinstance(runtime_bindings, Mapping) else None
                    is_moss_graph = _is_moss_image_image_request(request_json, runtime_bindings, graph)
                    is_ph3_graph = _is_ph3_image_request(request_json, graph)
                    if _is_ph3_image_request(request_json) and not is_ph3_graph:
                        raise self._image_reference_error("workflow_unavailable", "P-H3-Image immutable graph mismatch")
                    is_klein_graph = _is_flux3_klein_image_request(request_json, runtime_bindings, graph)
                    is_qwen21_graph = _is_qwen_image21_comfy_image_request(request_json, runtime_bindings, graph)
                    is_klein_query_only_recovery = (is_klein_graph or is_ph3_graph) and query_only_prompt_recovery
                    is_qwen21_query_only_recovery = is_qwen21_graph and query_only_prompt_recovery
                    is_query_only_recovery = is_klein_query_only_recovery or is_qwen21_query_only_recovery or (
                        is_moss_graph
                        and isinstance(existing_prompt_id, str)
                        and bool(existing_prompt_id)
                    )
                    is_known_prompt = is_query_only_recovery
                    is_anima_graph = (
                        isinstance(checkpoint_binding, Mapping)
                        and checkpoint_binding.get("input") == "unet_name"
                        and not is_klein_graph
                        and not is_moss_graph
                        and not is_qwen21_graph
                    )
                    source_image_name = None
                    mask_image_name = None
                    source_dimensions = None
                    mask_dimensions = None
                    if is_klein_graph or is_ph3_graph:
                        # A durable Comfy prompt is the provider execution
                        # fence.  Revalidate the immutable Run envelope, but
                        # never upload/bind inputs again during query-only
                        # recovery.
                        if is_ph3_graph:
                            self._validate_ph3_image_inputs(run)
                        else:
                            self._validate_flux3_klein_inputs(run)
                        if not is_query_only_recovery:
                            reference_image_names, lease = await self._comfy_call_with_lease(
                                run.run_id,
                                lease,
                                lambda: self._stage_flux3_klein_inputs(run),
                            )
                            if reference_image_names is None:
                                return run.run_id
                        else:
                            reference_image_names = ()
                        if len(reference_image_names) == 1:
                            reference_image_name = reference_image_names[0]
                    elif is_qwen21_graph:
                        # Statically revalidate the immutable envelope in
                        # both paths; only a fresh submit stages inputs
                        # through CAS.  A durable prompt is queried, never
                        # re-staged, re-bound, or re-posted.
                        qwen21_envelope = self._validate_qwen_image21_comfy_inputs(run, manifest)
                        # The graph is still the pristine Registry graph
                        # here (bound later); reject a template mismatch
                        # before any new stage or submit, in fresh and
                        # query-only runs alike.
                        from generation_studio.qwen_image21_comfy_execution import (
                            qwen_image21_comfy_registry_template_matches,
                        )

                        if not qwen_image21_comfy_registry_template_matches(
                            qwen21_envelope.profile, qwen21_envelope.operation, graph
                        ):
                            raise self._image_reference_error(
                                "workflow_unavailable",
                                "Qwen-Image-2.1 Comfy workflow graph does not match the native template",
                            )
                        if not is_query_only_recovery:
                            reference_image_names, lease = await self._comfy_call_with_lease(
                                run.run_id,
                                lease,
                                lambda: self._stage_qwen_image21_comfy_inputs(run, manifest),
                            )
                            if reference_image_names is None:
                                return run.run_id
                        else:
                            reference_image_names = ()
                        if len(reference_image_names) == 1:
                            reference_image_name = reference_image_names[0]
                    elif is_moss_graph:
                        moss_selection = _image_selection_payload(request_json)
                        moss_profile = resolve_moss_image_profile(moss_selection) if isinstance(moss_selection, Mapping) else None
                        if moss_profile is not None and moss_profile.max_reference_assets:
                            if not is_query_only_recovery:
                                reference_image_names, lease = await self._comfy_call_with_lease(
                                    run.run_id,
                                    lease,
                                    lambda: self._stage_moss_reference_inputs(run, manifest, moss_profile),
                                )
                                if reference_image_names is None:
                                    return run.run_id
                            else:
                                reference_image_names = ()
                            reference_image_name = reference_image_names[0] if len(reference_image_names) == 1 else None
                        else:
                            reference_image_name = None
                            reference_image_names = None
                    elif is_anima_graph:
                        mode = _image_settings(request_json).get("reference_mode")
                        if mode in {"anima_role_ref_kv_v2", "anima_role_ref_kv_v3", "anima_role_ref_kv_sdpose"}:
                            reference_image_name, pose_image_name = await self._stage_role_ref_kv_inputs(run, manifest)
                        elif mode == "anima_snapref_v2s":
                            ids = tuple(run.input_asset_ids or ())
                            if not 1 <= len(ids) <= 8:
                                raise self._image_reference_error("unsupported_reference_mode", "SnapRef v2s requires 1 to 8 reference images")
                            staged = []
                            for asset_id in ids:
                                name = await self._stage_anima_reference_input(run, asset_id_override=str(asset_id))
                                if not name:
                                    raise self._image_reference_error("image_input_staging_failed")
                                staged.append(name)
                            reference_image_names = tuple(staged)
                            reference_image_name = staged[0]
                        else:
                            roles = request_json.get("attachment_roles")
                            if isinstance(roles, Mapping) and any(value in {"pose", "pose_structure", "control"} for value in roles.values() if isinstance(value, str)):
                                raise self._image_reference_error("unsupported_reference_mode")
                            reference_image_name = await self._stage_anima_reference_input(run)
                    else:
                        pose_reference_asset_id = self._pose_structure_reference_asset_id(run, request_json)
                        if pose_reference_asset_id is not None:
                            reference_image_name = await self._stage_pose_structure_reference_input(
                                run,
                                pose_reference_asset_id,
                            )
                        else:
                            try:
                                _semantics, inpaint_assets = _local_inpaint_asset_pair(request_json)
                            except (TypeError, ValueError) as exc:
                                raise self._image_reference_error("unsupported_reference_mode", str(exc)) from exc
                            if inpaint_assets is not None:
                                if tuple(getattr(run, "input_asset_ids", ()) or ()) != inpaint_assets:
                                    raise self._image_reference_error(
                                        "unsupported_reference_mode",
                                        "local inpaint Run inputs do not match its semantic source and mask",
                                    )
                                source_id, mask_id = inpaint_assets
                                source_data, source_meta, source_width, source_height = (
                                    await self._read_local_inpaint_image_asset(
                                        source_id,
                                        role="source",
                                    )
                                )
                                mask_data, mask_meta, mask_width, mask_height = (
                                    await self._read_local_inpaint_image_asset(
                                        mask_id,
                                        role="mask",
                                        expected_dimensions=(source_width, source_height),
                                    )
                                )
                                source_image_name = await self._stage_local_inpaint_image(
                                    run_id=run.run_id,
                                    role="source",
                                    payload=source_data,
                                    mime_type=str(source_meta.mime_type),
                                    checksum=str(source_meta.checksum),
                                )
                                mask_image_name = await self._stage_local_inpaint_image(
                                    run_id=run.run_id,
                                    role="mask",
                                    payload=mask_data,
                                    mime_type="image/png",
                                    checksum=str(mask_meta.checksum),
                                )
                                source_dimensions = (source_width, source_height)
                                mask_dimensions = (mask_width, mask_height)
                            elif tuple(getattr(run, "input_asset_ids", ()) or ()):
                                # Keep the durable Run input list authoritative as
                                # a second fence.  A hand-edited request cannot
                                # cause the worker to ignore an attached asset.
                                raise self._image_reference_error("unsupported_reference_mode")
                    if not is_query_only_recovery:
                        bind_operation = lambda: self._bind_image_graph(
                            graph,
                            request_json,
                            runtime_bindings=runtime_bindings,
                            reference_image_name=reference_image_name,
                            reference_image_names=reference_image_names,
                            pose_image_name=pose_image_name,
                            source_image_name=source_image_name,
                            mask_image_name=mask_image_name,
                            source_dimensions=source_dimensions,
                            mask_dimensions=mask_dimensions,
                        )
                        if is_klein_graph or is_ph3_graph or is_qwen21_graph:
                            graph, lease = await self._comfy_call_with_lease(
                                run.run_id,
                                lease,
                                bind_operation,
                            )
                            if graph is None:
                                return run.run_id
                        else:
                            graph = await bind_operation()
                        if is_qwen21_graph:
                            manifest = self._refresh_qwen_image21_comfy_manifest(manifest, request_json, graph)
            local_video_adapter = runtime_bindings.get("video_adapter_id") if isinstance(runtime_bindings, Mapping) else None
            if is_video and registry_graph and local_video_adapter:
                if request_json.get("typed_local_video_adapter_id") != local_video_adapter:
                    raise ComfyAdapterError("ローカル動画のRegistry adapterが実行要求と一致しません。")
                graph = await self._bind_local_video_graph(graph, run, runtime_bindings)
            if is_video and not is_production and (not is_h3 or not registry_graph) and not local_video_adapter:
                # The workflow selector owns the graph; this media hint is a
                # typed capability only and never lets a caller submit a raw
                # arbitrary Comfy graph.
                graph.setdefault("media", "video")
            # A worker may die after the provider accepted a Comfy graph but
            # before output ingest committed.  ``recover_expired`` preserves
            # the durable prompt ID and requeues that Run as a query-only
            # recovery.  Reusing the ID here prevents a second provider POST
            # (and duplicate GPU/output side effect); only rows without a
            # prompt handle submit a fresh graph.
            if isinstance(existing_prompt_id, str) and existing_prompt_id:
                if request_json.get("ph3_image_technical") is not None:
                    receipt = workflow_record["initial_runtime_proof"]
                    if receipt["state"] in {"submitting", "uncertain"}:
                        from generation_studio.comfy import _history_provider_graph_hash
                        recovered = await self.adapter.history(existing_prompt_id)
                        if _history_provider_graph_hash(recovered) != receipt.get("graph_hash"):
                            raise ComfyAdapterError("P-H3 proof submission uncertain; query only")
                        await self.workflow_registry.record_initial_proof_transport(self.scope, workflow_version_id,
                            receipt["proof_id"], run_key=run.idempotency_key, run_id=run.run_id,
                            graph_hash=receipt["graph_hash"], state="submitted", prompt_id=existing_prompt_id)
                    elif receipt["state"] not in {"submitted", "verified"} or receipt.get("prompt_id") != existing_prompt_id:
                        raise ComfyAdapterError("P-H3 proof recovery binding mismatch")
                submission = SubmittedPrompt(existing_prompt_id, datetime.now(timezone.utc))
                if alias_technical is not None and alias_output_recovery is None:
                    from generation_studio.h3_official_alias_proof import record_official_alias_submitted
                    await record_official_alias_submitted(self.store, self.workflow_registry, self.scope, lease,
                        version_id=workflow_version_id, run_key=run.idempotency_key, prompt_id=existing_prompt_id)
                    is_known_prompt = True
                elif alias_output_recovery is not None:
                    is_known_prompt = True
                if technical_request is not None or turbo_technical is not None:
                    receipt = self._record_value(workflow_record, "initial_runtime_proof")
                    if not isinstance(receipt, Mapping) or not isinstance(receipt.get("graph_hash"), str):
                        raise ComfyAdapterError("FL2VA recovery evidence is unavailable")
                    await self.workflow_registry.record_initial_proof_transport(self.scope, workflow_version_id,
                        receipt["proof_id"], run_key=run.idempotency_key, run_id=run.run_id,
                        graph_hash=receipt["graph_hash"], state="submitted", prompt_id=existing_prompt_id)
                if (is_klein_graph or is_ph3_graph or is_moss_graph or is_qwen21_graph
                        or turbo_contract is not None or is_dasiwa_author_graph
                        or saved_refmod_requested):
                    is_known_prompt = True
            else:
                comfy_stage = "submit"
                fl2va_graph_hash = None
                if technical_request is not None or turbo_technical is not None:
                    from generation_studio.comfy import reconstruct_diffusion_models_search_roots, resolve_comfy_diffusion_enum_file
                    from generation_studio.h3_video_vae import native_graph_hash
                    proof_roles = {"T2VA": set(), "I2VA": {"first_frame"}, "FL2VA": {"first_frame", "last_frame"}}
                    mode_roles = proof_roles.get(request_json.get("h3_mode"))
                    if (not native_vae_source_verified and turbo_technical is None) or mode_roles is None or set(fl2va_observed) != mode_roles:
                        raise ComfyAdapterError("FL2VA submit evidence is incomplete")
                    receipt = self._record_value(workflow_record, "initial_runtime_proof")
                    binding = receipt.get("binding") if isinstance(receipt, Mapping) else None
                    unets = [node.get("inputs", {}).get("unet_name") for node in graph.values()
                             if isinstance(node, Mapping) and node.get("class_type") == "UNETLoader"]
                    outputs = [node.get("inputs", {}).get("filename_prefix") for node in graph.values()
                               if isinstance(node, Mapping) and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
                    if not isinstance(binding, Mapping) or len(unets) != 1 or not isinstance(unets[0], str):
                        raise ComfyAdapterError("FL2VA model evidence is invalid")
                    if len(outputs) != 1 or not isinstance(outputs[0], str) or not outputs[0].startswith("codex_validation/"):
                        raise ComfyAdapterError("FL2VA proof output prefix is invalid")
                    winner = resolve_comfy_diffusion_enum_file(unets[0], reconstruct_diffusion_models_search_roots())
                    if winner is None:
                        raise ComfyAdapterError("FL2VA model search-order winner is missing")
                    def digest_model():
                        before = winner.stat()
                        with winner.open("rb") as stream:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        after = winner.stat()
                        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                            raise ComfyAdapterError("FL2VA model changed while hashing")
                        return digest
                    model_sha, lease = await self._comfy_call_with_lease(run.run_id, lease,
                        lambda: asyncio.to_thread(digest_model))
                    if model_sha is None:
                        return run.run_id
                    from generation_studio.h3_native_fl2va_proof import canonicalize_native_provider_fps
                    canonicalize_native_provider_fps(graph)
                    fl2va_graph_hash = native_graph_hash(graph)
                    from generation_studio.h3_native_fl2va_proof import capture_observed_comfy_config
                    gpu_observation = await capture_observed_comfy_config(self.adapter)
                    evidence = {"workflow_version_id": workflow_version_id,
                        "render_profile_id": binding["render_profile_id"],
                        "source_graph_hash": self._record_value(workflow_record, "compiled_graph_hash"),
                        "provider_graph_hash": fl2va_graph_hash, "model_id": request_json["model_id"],
                        "model_sha256": model_sha, "inputs": fl2va_observed, "gpu_observation": gpu_observation}
                    if turbo_technical is None:
                        writer = getattr(self.store, "record_fl2va_pre_submit", None)
                        if not callable(writer):
                            raise ComfyAdapterError("FL2VA fenced submit evidence is unavailable")
                        await writer(self.scope, lease.run_id, lease.worker_id, lease.fencing_token, evidence)
                        await self.workflow_registry.record_initial_proof_transport(self.scope, workflow_version_id,
                            receipt["proof_id"], run_key=run.idempotency_key, run_id=run.run_id,
                            graph_hash=fl2va_graph_hash, state="submitting")
                if turbo_contract is not None:
                    verify = getattr(self.h3_turbo_verifier, "verify_h3_turbo_technical_execution" if turbo_technical is not None else "verify_h3_turbo_execution", None)
                    if not callable(verify):
                        raise ComfyAdapterError("H3 Turbo verified runtime receipt is unavailable")
                    async def verify_turbo():
                        return await verify(self.scope, run=run, workflow_record=workflow_record, adapter=self.adapter)
                    turbo_receipt, lease = await self._comfy_call_with_lease(run.run_id, lease, verify_turbo, operation_timeout=600.0)
                    if turbo_receipt is None:
                        return run.run_id
                    if not isinstance(turbo_receipt, Mapping) or not turbo_receipt:
                        raise ComfyAdapterError("H3 Turbo verified runtime receipt is invalid")
                    # Revalidate the exact transformation after all graph operations.
                    validate_h3_turbo_graph(graph, turbo_source_graph, **turbo_graph_args)
                    from generation_studio.h3_video_vae import native_graph_hash
                    from generation_studio.domain import body_digest
                    durable_receipt = {"runtime_receipt": {"request_digest": body_digest(request_json),
                        "source_graph_hash": request_json["compiled_graph_hash"], "evidence": dict(turbo_receipt)},
                        "compiled_graph_hash": native_graph_hash(graph)}
                    turbo_provenance = _h3_turbo_receipt_provenance(run, durable_receipt)
                    writer = getattr(self.store, "record_h3_turbo_execution_receipt", None)
                    if not callable(writer):
                        raise ComfyAdapterError("H3 Turbo durable execution receipt store is unavailable")
                    if turbo_technical is None:
                        if isinstance(self.store, InMemoryRunQueue):
                            await writer(self.scope, lease, durable_receipt)
                        else:
                            await writer(self.scope, lease.run_id, lease.worker_id, lease.fencing_token, durable_receipt)
                    manifest, facts = _video_execution_provenance(manifest, run, {"h3_turbo": turbo_provenance})
                    video_runtime_provenance.update(facts)
                if alias_technical is not None:
                    from generation_studio.h3_official_alias_runtime import verify_official_alias_runtime, confirm_official_alias_runtime
                    from generation_studio.h3_official_alias_proof import reserve_official_alias_submission, record_official_alias_submitted
                    from generation_studio.h3_native_fl2va_proof import canonicalize_native_provider_fps
                    from generation_studio.h3_video_vae import native_graph_hash
                    from uuid import uuid4
                    # Comfy の FLOAT 変換に合わせ、予約 hash と POST の両方より前に正規化する。
                    canonicalize_native_provider_fps(graph)
                    alias_runtime, lease = await self._comfy_call_with_lease(run.run_id, lease,
                        lambda: verify_official_alias_runtime(self.adapter), operation_timeout=600.0)
                    if alias_runtime is None:
                        return run.run_id
                    submit_reserved = getattr(self.adapter, "submit_reserved", None)
                    if not callable(submit_reserved):
                        raise ComfyAdapterError("official alias durable submit is unavailable")
                    lease = await self._heartbeat(lease)
                    reserved_id = str(uuid4())
                    confirmed, lease = await self._comfy_call_with_lease(run.run_id, lease,
                        lambda: confirm_official_alias_runtime(self.adapter, alias_runtime), operation_timeout=600.0)
                    if confirmed is None:
                        return run.run_id
                    try:
                        await reserve_official_alias_submission(self.store, self.workflow_registry, self.scope, lease,
                            version_id=workflow_version_id, proof_id=alias_technical["proof_id"],
                            run_key=run.idempotency_key, graph_hash=native_graph_hash(graph), prompt_id=reserved_id,
                            provider_graph=graph, runtime_receipt=alias_runtime)
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ComfyAdapterError("official alias reservation contract is invalid") from exc
                    except Exception:
                        # Commit outcome may be unknown. Recovery reads the durable UUID only.
                        _LOG.warning("official alias atomic reservation requires recovery for %s", run.run_id)
                        return run.run_id
                    try:
                        lease = await self._heartbeat(lease)
                        current = await self._get(run.run_id)
                        if current.cancel_requested or current.status == RunStatus.CANCELLED:
                            if current.status != RunStatus.CANCELLED:
                                await self._cancel(lease)
                            return run.run_id
                        submission = await submit_reserved(graph, manifest, prompt_id=reserved_id)
                        if submission.prompt_id != reserved_id:
                            raise ComfyAdapterError("official alias reserved UUID mismatch")
                        await record_official_alias_submitted(self.store, self.workflow_registry, self.scope, lease,
                            version_id=workflow_version_id, run_key=run.idempotency_key, prompt_id=reserved_id)
                    except Exception:
                        _LOG.warning("official alias submit outcome requires query-only recovery for %s", run.run_id)
                        return run.run_id
                    is_known_prompt = True
                elif is_production or is_refmod:
                    from generation_studio.h3_production_submission import submit_once
                    submission = await submit_once(self, run, graph, manifest)
                elif saved_refmod_requested:
                    submission, lease = await self._submit_saved_refmod(run, lease, graph, manifest)
                    if submission is None:
                        return run.run_id
                else:
                    try:
                        reject_retired_inpaint_request(run.request_json or {})
                        reject_retired_inpaint_graph(graph)
                    except AnimaReferenceError as exc:
                        raise self._image_reference_error(exc.reason, exc.message) from exc
                    if is_klein_graph or is_ph3_graph or is_qwen21_graph or turbo_contract is not None:
                        # Submit is the provider side-effect boundary.  Do a
                        # final fenced renewal, then await the adapter POST
                        # directly so a cancellation/fence signal cannot
                        # discard an accepted prompt handle before _set_prompt.
                        current = await self._get(run.run_id)
                        if current.cancel_requested or current.status == RunStatus.CANCELLED:
                            if current.status != RunStatus.CANCELLED:
                                await self._cancel(lease)
                            return run.run_id
                        lease = await self._heartbeat(lease)
                        current = await self._get(run.run_id)
                        if current.cancel_requested or current.status == RunStatus.CANCELLED:
                            if current.status != RunStatus.CANCELLED:
                                await self._cancel(lease)
                            return run.run_id
                        if is_ph3_graph:
                            from generation_studio.ph3_image_runtime import verify_ph3_image_adapter_runtime
                            fresh_caps = getattr(self.adapter, "fresh_capabilities", self.adapter.capabilities)
                            ph3_caps, lease = await self._comfy_call_with_lease(run.run_id, lease, fresh_caps)
                            if ph3_caps is None:
                                return run.run_id
                            ph3_runtime_proof, lease = await self._comfy_call_with_lease(run.run_id, lease,
                                lambda: verify_ph3_image_adapter_runtime(self.adapter, ph3_caps))
                            if ph3_runtime_proof is None:
                                return run.run_id
                            if ph3_runtime_proof.get("ready") is not True:
                                raise ComfyAdapterError("P-H3-Image model files are unverified", code="ph3_runtime_unverified")
                            current = await self._get(run.run_id)
                            if current.cancel_requested or current.status == RunStatus.CANCELLED:
                                if current.status != RunStatus.CANCELLED:
                                    await self._cancel(lease)
                                return run.run_id
                            from uuid import uuid4
                            submit_reserved = getattr(self.adapter, "submit_reserved", None)
                            if not callable(submit_reserved):
                                raise ComfyAdapterError("P-H3-Image durable submit is unavailable")
                            reserved_id = str(uuid4())
                            ph3_proof = request_json.get("ph3_image_technical")
                            if ph3_proof is not None:
                                from generation_studio.comfy import _history_provider_graph_hash
                                proof_receipt = workflow_record["initial_runtime_proof"]
                                if proof_receipt["state"] != "reserved":
                                    raise ComfyAdapterError("P-H3 proof submit state uncertain; no repost")
                                ph3_graph_hash = _history_provider_graph_hash({"prompt_graph": graph})
                                if not ph3_graph_hash:
                                    raise ComfyAdapterError("P-H3 proof graph invalid")
                                from generation_studio.ph3_image_bootstrap import reserve_ph3_submission
                                try:
                                    await reserve_ph3_submission(self.store, self.workflow_registry, self.scope, lease,
                                        version_id=workflow_version_id, proof_id=proof_receipt["proof_id"],
                                        run_key=run.idempotency_key, graph_hash=ph3_graph_hash, prompt_id=reserved_id)
                                except Exception:
                                    # commit 成否が不明でも再 POST しない。lease 回収後に durable state を再読込する。
                                    import logging
                                    logging.getLogger(__name__).warning("P-H3 reservation interrupted; awaiting lease recovery")
                                    return run.run_id
                            else:
                                await self._set_prompt(lease, reserved_id)
                            # UUID と Registry の commit 後は停止時も再 POST しない。
                            if ph3_proof is not None:
                                lease = await self._heartbeat(lease)
                                current = await self._get(run.run_id)
                                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                                    if current.status != RunStatus.CANCELLED:
                                        await self._cancel(lease)
                                    return run.run_id
                            submission = await submit_reserved(graph, manifest, prompt_id=reserved_id)
                            if submission.prompt_id != reserved_id:
                                raise ComfyAdapterError("P-H3-Image prompt reservation mismatch", code="ph3_submission_uncertain")
                            if ph3_proof is not None:
                                await self.workflow_registry.record_initial_proof_transport(self.scope, workflow_version_id,
                                    proof_receipt["proof_id"], run_key=run.idempotency_key, run_id=run.run_id,
                                    graph_hash=ph3_graph_hash, state="submitted", prompt_id=reserved_id)
                        elif is_qwen21_graph:
                            from generation_studio.qwen_image21_comfy_runtime import (
                                verify_qwen_image21_comfy_adapter_runtime,
                            )
                            fresh_caps = getattr(self.adapter, "fresh_capabilities", self.adapter.capabilities)
                            qwen_caps, lease = await self._comfy_call_with_lease(run.run_id, lease, fresh_caps)
                            if qwen_caps is None:
                                return run.run_id
                            if qwen21_envelope is None:
                                raise ComfyAdapterError("Qwen-Image-2.1 Comfy envelope is unavailable", code="workflow_unavailable")
                            qwen_receipt, lease = await self._comfy_call_with_lease(run.run_id, lease,
                                lambda: verify_qwen_image21_comfy_adapter_runtime(self.adapter, qwen_caps, profile=qwen21_envelope.profile))
                            if qwen_receipt is None:
                                return run.run_id
                            if qwen_receipt.get("ready") is not True or qwen_receipt.get("runtime_roots_attested") is not True:
                                raise ComfyAdapterError("Qwen-Image-2.1 Comfy runtime is unverified", code="qwen_image21_runtime_unverified")
                            current = await self._get(run.run_id)
                            if current.cancel_requested or current.status == RunStatus.CANCELLED:
                                if current.status != RunStatus.CANCELLED:
                                    await self._cancel(lease)
                                return run.run_id
                            submission = await self.adapter.submit(graph, manifest)
                        elif turbo_contract is not None:
                            if turbo_receipt.get("runtime_issuer") == "local-comfy-observer-v1":
                                # Reinspect after the durable receipt write and compare
                                # process and dependencies with that immutable evidence.
                                final_receipt, lease = await self._comfy_call_with_lease(
                                    run.run_id, lease, verify_turbo, operation_timeout=600.0)
                                if final_receipt is None:
                                    return run.run_id
                                if (not isinstance(final_receipt, Mapping)
                                        or final_receipt.get("runtime_issuer") != turbo_receipt.get("runtime_issuer")
                                        or final_receipt.get("dependency_hashes") != turbo_receipt.get("dependency_hashes")
                                        or final_receipt.get("registry") != turbo_receipt.get("registry")):
                                    raise ComfyAdapterError("H3 Turbo runtime changed before submission")
                                current = await self._get(run.run_id)
                                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                                    if current.status != RunStatus.CANCELLED:
                                        await self._cancel(lease)
                                    return run.run_id
                                lease = await self._heartbeat(lease)
                                current = await self._get(run.run_id)
                                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                                    if current.status != RunStatus.CANCELLED:
                                        await self._cancel(lease)
                                    return run.run_id
                                runtime = getattr(self.h3_turbo_verifier, "_runtime", None)
                                confirm = getattr(runtime, "confirm_submission", None)
                                if not callable(confirm):
                                    raise ComfyAdapterError("H3 Turbo submission confirmation is unavailable")
                                await confirm(final_receipt)
                            if turbo_technical is not None:
                                from uuid import uuid4
                                from generation_studio.h3_turbo_bootstrap import reserve_turbo_submission
                                submit_reserved = getattr(self.adapter, "submit_reserved", None)
                                if not callable(submit_reserved):
                                    raise ComfyAdapterError("Turbo durable submission is unavailable")
                                reserved_id = str(uuid4())
                                try:
                                    await reserve_turbo_submission(self.store, self.workflow_registry, self.scope, lease,
                                        version_id=workflow_version_id, proof_id=turbo_technical["proof_id"],
                                        run_key=run.idempotency_key, graph_hash=fl2va_graph_hash, prompt_id=reserved_id,
                                        pre_submit_evidence=evidence, turbo_execution_receipt=durable_receipt)
                                    # UUID 確定後の取消と fence を POST の直前に再確認する。
                                    lease = await self._heartbeat(lease)
                                    current = await self._get(run.run_id)
                                    if current.cancel_requested or current.status == RunStatus.CANCELLED:
                                        if current.status != RunStatus.CANCELLED:
                                            await self._cancel(lease)
                                        return run.run_id
                                    submission = await submit_reserved(graph, manifest, prompt_id=reserved_id)
                                    if submission.prompt_id != reserved_id:
                                        raise ComfyAdapterError("Turbo prompt reservation mismatch")
                                except Exception:
                                    # Commit or provider acceptance may have succeeded. Let the lease
                                    # expire; a durable UUID permits query-only recovery, never a re-POST.
                                    _LOG.warning("Turbo proof submission reconciliation deferred for run %s", run.run_id)
                                    return run.run_id
                            else:
                                submission, lease = await self._submit_h3_turbo_with_lease(run.run_id, lease, graph, manifest)
                        else:
                            submission = await self.adapter.submit(graph, manifest)
                    else:
                        submission = await self.adapter.submit(graph, manifest)
                if turbo_technical is not None:
                    try:
                        await self.workflow_registry.record_initial_proof_transport(self.scope, workflow_version_id,
                            turbo_technical["proof_id"], run_key=run.idempotency_key, run_id=run.run_id,
                            graph_hash=fl2va_graph_hash, state="submitted", prompt_id=submission.prompt_id)
                    except Exception:
                        _LOG.warning("Turbo proof transport reconciliation deferred for run %s", run.run_id)
                        return run.run_id
                elif fl2va_graph_hash is not None:
                    await self.store.set_fl2va_prompt_id(self.scope, lease.run_id, lease.worker_id,
                        lease.fencing_token, submission.prompt_id, fl2va_graph_hash)
                    try:
                        await self.workflow_registry.record_initial_proof_transport(self.scope, workflow_version_id,
                            receipt["proof_id"], run_key=run.idempotency_key, run_id=run.run_id,
                            graph_hash=fl2va_graph_hash, state="submitted", prompt_id=submission.prompt_id)
                    except Exception:
                        # The prompt is durable. Leave the lease to expire so
                        # the normal query-only recovery can reconcile it;
                        # never issue a second provider POST.
                        _LOG.warning("FL2VA proof transport reconciliation deferred for run %s", run.run_id)
                        return run.run_id
                elif alias_technical is None and not saved_refmod_requested:
                    await self._set_prompt(lease, submission.prompt_id)
                if (is_klein_graph or is_ph3_graph or is_moss_graph or is_qwen21_graph
                        or turbo_contract is not None or is_dasiwa_author_graph or saved_refmod_requested):
                    # The prompt handle becomes durable at this boundary even
                    # for a fresh submit; subsequent reads are query-only and
                    # may use the bounded transient transport retry.
                    is_known_prompt = True
            recovery_history = None
            poll_budget = max(self.config.max_poll_seconds, 5400.0) if request_json.get("feihou") is True else self.config.max_poll_seconds
            started = time.monotonic()
            read_retry_attempts = 0
            if is_output_recovery:
                # An explicitly resumed output is read-only: never poll/cancel an
                # unknown or still-running provider job, and never resubmit it.
                comfy_stage = "poll"
                recovery_history, lease = await self._comfy_call_with_lease(
                    run.run_id, lease, lambda: self.adapter.history(submission.prompt_id),
                )
                if recovery_history is None:
                    return run.run_id
                status = recovery_history.get("status") if isinstance(recovery_history, Mapping) else None
                if not (isinstance(status, Mapping) and status.get("completed") is True
                        and status.get("status_str") in {"success", "succeeded", "completed"}):
                    await self._fail(lease, "comfy_output_recovery_not_succeeded", quarantine=True)
                    return run.run_id
                if initial_recovery_graph_hash is not None:
                    from generation_studio.comfy import _history_provider_graph_hash
                    if _history_provider_graph_hash(recovery_history) != initial_recovery_graph_hash:
                        await self._fail(lease, "h3_initial_proof_recovery_graph_mismatch", quarantine=True)
                        return run.run_id
            elif is_production:
                comfy_stage = "poll"
                from generation_studio.h3_production_execution import poll_production
                lease, terminal_progress = await poll_production(self, lease, run, submission)
                if terminal_progress is None:
                    return run.run_id
            else:
                comfy_stage = "poll"
                terminal_progress = None
                poll_attempts = max(self.config.max_poll_attempts, int(poll_budget / max(self.config.poll_seconds, 0.05)) + 1) if request_json.get("feihou") is True else self.config.max_poll_attempts
                for _attempt in range(poll_attempts):
                    current = await self._get(run.run_id)
                    if current.cancel_requested:
                        await self.adapter.cancel(submission.prompt_id)
                        await self._cancel(lease)
                        return run.run_id
                    if is_known_prompt:
                        progress, lease, read_retry_attempts = await self._retry_known_prompt_read(
                            run.run_id,
                            lease,
                            lambda: self.adapter.progress(submission.prompt_id),
                            prompt_id=submission.prompt_id,
                            started=started,
                            retry_attempts_used=read_retry_attempts,
                            max_seconds=poll_budget,
                        )
                        if progress is None:
                            return run.run_id
                    elif is_klein_graph:
                        progress, lease = await self._comfy_call_with_lease(
                            run.run_id,
                            lease,
                            lambda: self.adapter.progress(submission.prompt_id),
                            prompt_id=submission.prompt_id,
                        )
                        if progress is None:
                            return run.run_id
                    else:
                        progress, lease = await self._comfy_call_with_lease(
                            run.run_id,
                            lease,
                            lambda: self.adapter.progress(submission.prompt_id),
                            prompt_id=submission.prompt_id,
                            operation_timeout=max(
                                0.0,
                                poll_budget - (time.monotonic() - started),
                            ),
                        )
                        if progress is None:
                            return run.run_id
                    terminal_progress = progress
                    if progress.state in {"cancelled", "canceled", "cancel_requested"}:
                        await self._cancel(lease)
                        return run.run_id
                    if progress.state in {"failed", "error", "failure"}:
                        await self._fail(lease, progress.message or "comfy_failed")
                        return run.run_id
                    if progress.state in {"succeeded", "completed", "done"}:
                        break
                    if time.monotonic() - started >= poll_budget:
                        await self._fail(lease, "comfy_progress_timeout")
                        return run.run_id
                    lease = await self._heartbeat(lease)
                    await asyncio.sleep(self.config.poll_seconds)
                else:
                    await self._fail(lease, "comfy_poll_attempt_limit")
                    return run.run_id
            if is_output_recovery:
                history = recovery_history
            elif is_known_prompt:
                history, lease, read_retry_attempts = await self._retry_known_prompt_read(
                    run.run_id,
                    lease,
                    lambda: self.adapter.history(submission.prompt_id),
                    prompt_id=submission.prompt_id,
                    started=started,
                    retry_attempts_used=read_retry_attempts,
                    max_seconds=poll_budget,
                )
                if history is None:
                    return run.run_id
            elif is_klein_graph:
                history, lease = await self._comfy_call_with_lease(
                    run.run_id,
                    lease,
                    lambda: self.adapter.history(submission.prompt_id),
                    prompt_id=submission.prompt_id,
                )
                if history is None:
                    return run.run_id
            else:
                history, lease = await self._comfy_call_with_lease(
                    run.run_id,
                    lease,
                    lambda: self.adapter.history(submission.prompt_id),
                    prompt_id=submission.prompt_id,
                )
                if history is None:
                    return run.run_id
            comfy_stage = "output"
            if is_production:
                from generation_studio.h3_production_execution import select_output_history
                history = select_output_history(history, request_json["h3_production"])
            ph3_output = None
            if is_ph3_graph:
                from generation_studio.ph3_image_provenance import capture_ph3_image_provenance, Ph3ImageCaptureError
                try:
                    ph3_output = capture_ph3_image_provenance(history, request_json, prompt_id=submission.prompt_id)
                    if not query_only_prompt_recovery:
                        ph3_output["runtime_model_files"] = ph3_runtime_proof
                except Ph3ImageCaptureError as exc:
                    error = ComfyAdapterError(str(exc))
                    error.code = exc.code
                    raise error from exc
            flux3_prompt_capture: Flux3KleinPromptCapture | None = None
            if is_klein_graph:
                try:
                    upsampling_enabled = prompt_upsampling_enabled(request_json, graph=graph)
                    upsampler_model = prompt_upsampler_model(request_json)
                    flux3_prompt_capture = capture_flux3_klein_prompt(
                        history,
                        original_prompt=str(request_json.get("prompt") or ""),
                        enabled=upsampling_enabled,
                        prompt_id=submission.prompt_id,
                        graph=graph,
                        model=upsampler_model,
                        # An explicitly enabled new Run must prove the text
                        # output.  Disabled/legacy direct Runs remain
                        # distinguishable and never inherit original_prompt.
                        require_capture=upsampling_enabled,
                    )
                except Flux3KleinPromptCaptureError as exc:
                    error = ComfyAdapterError(str(exc))
                    error.code = exc.code
                    raise error from exc
            video_execution_result = None
            if is_video:
                from generation_studio.video_execution_facts import build_video_execution_facts

                # historyに実際のsubmit graphがある場合はそれを優先する。
                # 回復時に再構築したgraphを、実submitの証拠と取り違えない。
                facts_graph = graph
                graph_source = "reconstructed" if existing_prompt_id else "worker_bound"
                history_row = history.get(submission.prompt_id, history) if isinstance(history, Mapping) else {}
                history_prompt = history_row.get("prompt") if isinstance(history_row, Mapping) else None
                if isinstance(history_prompt, (tuple, list)) and len(history_prompt) > 2 and isinstance(history_prompt[2], Mapping):
                    facts_graph = history_prompt[2]
                    graph_source = "comfy_history"
                if turbo_contract is not None and graph_source == "comfy_history":
                    from generation_studio.h3_video_vae import native_graph_hash
                    expected_hash = video_runtime_provenance.get("h3_turbo", {}).get("provider_graph_hash")
                    if native_graph_hash(facts_graph) != expected_hash:
                        raise ComfyAdapterError("H3 Turbo history graph differs from durable receipt",
                                                code="h3_turbo_execution_receipt_invalid")
                video_execution_result = build_video_execution_facts(
                    request_json, facts_graph, runtime_bindings,
                )
                video_execution_result["graph_source"] = graph_source
                if video_runtime_provenance:
                    video_execution_result["runtime_validation"] = {
                        "graph_source": "reconstructed" if existing_prompt_id else "worker_bound",
                        "facts": video_runtime_provenance,
                    }
                if graph_source != "reconstructed":
                    video_execution_result["execution_graph_hash"] = hashlib.sha256(
                        json.dumps(facts_graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
                    ).hexdigest()
            if alias_technical is not None:
                from generation_studio.h3_official_alias_proof import (
                    check_official_alias_history,
                    record_official_alias_recovery_history,
                )
                if alias_output_recovery is not None:
                    recovery_evidence, lease = await self._comfy_call_with_lease(
                        run.run_id, lease,
                        lambda: record_official_alias_recovery_history(
                            self.store, self.workflow_registry, self.scope, lease,
                            version_id=workflow_version_id, run_key=run.idempotency_key,
                            history=history, adapter=self.adapter,
                        ),
                        operation_timeout=600.0,
                    )
                    if recovery_evidence is None:
                        return run.run_id
                await check_official_alias_history(self.store.session_factory, self.scope,
                    version_id=workflow_version_id, run_id=run.run_id, run_key=run.idempotency_key, history=history)
            current_before_output = await self._get(run.run_id)
            current_before_output_status = getattr(
                getattr(current_before_output, "status", None),
                "value",
                getattr(current_before_output, "status", None),
            )
            if current_before_output_status != "output_pending":
                await self._mark_output_pending(lease)
            if is_refmod:
                from generation_studio.h3_refmod_execution import complete_artifact
                await complete_artifact(self, lease, run, history, manifest)
                return run.run_id
            # The common CAS ingest envelope is also used by image runs; keep
            # the optional poster transport field initialized outside the
            # video-only branch so a non-video run cannot raise
            # ``UnboundLocalError`` while constructing that envelope.
            poster_asset_metadata = None
            output_generation_result = video_execution_result
            video_postprocess_result = None
            image_postprocess = {}
            flux3_output: dict[str, Any] | None = None
            original_source_cas = None
            related_assets: list[dict[str, Any]] = []
            if is_video:
                reference, preview_reference = self._video_output_slots(submission.prompt_id, history, runtime_bindings if registry_graph else None)
                if alias_output_recovery is not None:
                    references = VideoOutputReference.from_history(
                        submission.prompt_id, history, node_id=recovery_evidence["node_id"])
                    if len(references) != 1 or reference != references[0]:
                        raise ComfyAdapterError("official alias recovery output reference mismatch")
                payload = None
                if is_output_recovery:
                    payload = await self._fetch_video_payload(reference)
                    if hashlib.sha256(payload).hexdigest() != recovery_sha256:
                        await self._fail(lease, "comfy_output_recovery_checksum_mismatch", quarantine=True)
                        return run.run_id
                if preview_reference is not None:
                    from dataclasses import replace
                    preview_payload = await self._fetch_video_payload(preview_reference)
                    preview_declared = video_metadata_declaration(submission.prompt_id, history, preview_reference)
                    if self.config.video_probe is not None:
                        preview_metadata = self.config.video_probe(preview_payload, preview_declared, preview_reference)
                        if inspect.isawaitable(preview_metadata):
                            preview_metadata = await preview_metadata
                    else:
                        preview_policy = replace(self.config.video_probe_policy, require_poster=False)
                        try:
                            if _video_audio_probe_required(preview_declared):
                                raise VideoMetadataError("video audio probe is required")
                            preview_metadata = probe_video_metadata(preview_payload, preview_declared, policy=preview_policy)
                        except VideoMetadataError:
                            preview_metadata = await self._probe_video_with_ffprobe(preview_payload, preview_declared, policy=preview_policy)
                    preview_receipt = ingest_video_output(
                        self.storage, preview_payload, preview_reference, preview_metadata,
                        policy=replace(self.config.video_probe_policy, require_poster=False),
                        lineage=build_video_lineage(run_id=run.run_id, manifest_id=manifest.manifest_id, prompt_id=submission.prompt_id, source_asset_ids=manifest.input_asset_ids, workflow_definition_id=manifest.workflow_definition_id, workflow_version_id=manifest.workflow_version_id, attempt=run.attempt),
                        orphan_cleanup=self.config.video_orphan_cleanup,
                    )
                    preview = preview_receipt.video
                    related_assets.append({"role": "video_preview", "asset_id": preview.asset_id, "workspace_id": self.scope.workspace_id, "project_id": self.scope.project_id, "checksum": preview.checksum, "mime_type": preview.mime_type, "byte_size": preview.byte_size, "width": preview.width, "height": preview.height, "duration_ms": preview.duration_ms, "storage_key": preview.storage_key, "state": preview.state.value, "source": "comfy", "metadata": {**(preview.metadata or {}), "media_kind": "video", "video_reference": preview_reference.query_params(), "video_probe": preview_metadata.to_storage_metadata(), "role": "video_preview"}, "provenance": {str(k): v if isinstance(v, str) else json.dumps(v, sort_keys=True, separators=(",", ":")) for k, v in (preview.provenance or {}).items()}})
                if payload is None:
                    payload = await self._fetch_video_payload(reference)
                declared = video_metadata_declaration(submission.prompt_id, history, reference)
                # Fetch the optional poster before probing.  Provider history
                # commonly includes poster checksum/size metadata; passing the
                # bytes to the trusted probe lets it validate that declaration
                # rather than treating it as an unbound claim.
                poster_payload = await self._fetch_video_poster(reference, history)
                poster_origin = "provider_history" if poster_payload is not None else None
                requested_poster = (request_json.get("media_settings") or {}).get("poster") or {}
                poster_first_frame_requested = requested_poster.get("mode") in {None, "first_frame"}
                poster_probe_policy = self.config.video_probe_policy
                if poster_payload is None and (
                    requested_poster.get("enabled") is not True or poster_first_frame_requested
                ):
                    from dataclasses import replace

                    poster_probe_policy = replace(poster_probe_policy, require_poster=False)
                if self.config.video_probe is None:
                    # Comfy's video nodes often omit audio facts entirely.
                    # ``probe_video_metadata`` treats an absent ``has_audio``
                    # key as false, so accepting it first would silently
                    # persist an AAC stream as a video-only asset.  Make the
                    # server-owned ffprobe authoritative whenever the history
                    # cannot conclusively describe audio; explicit
                    # ``has_audio=False`` remains a valid video-only claim.
                    if _video_audio_probe_required(declared) or request_json.get("feihou") is True:
                        try:
                            metadata = await self._probe_video_with_ffprobe(
                                payload,
                                declared,
                                poster_bytes=poster_payload,
                                policy=poster_probe_policy,
                            )
                        except VideoMetadataError as probe_error:
                            raise VideoMetadataError("video stream probe is required" if request_json.get("feihou") is True else "video audio probe is required") from probe_error
                    else:
                        try:
                            metadata = probe_video_metadata(
                                payload,
                                declared,
                                policy=poster_probe_policy,
                                poster_bytes=poster_payload,
                            )
                        except VideoMetadataError as declared_error:
                            try:
                                metadata = await self._probe_video_with_ffprobe(
                                    payload,
                                    declared,
                                    poster_bytes=poster_payload,
                                    policy=poster_probe_policy,
                                )
                            except VideoMetadataError:
                                # Preserve the original strict failure when
                                # ffprobe cannot validate an explicitly
                                # declared video-only/provider payload.
                                raise declared_error
                else:
                    metadata = self.config.video_probe(payload, declared, reference)
                    if inspect.isawaitable(metadata):
                        metadata = await metadata
                if request_json.get("feihou") is True:
                    from generation_studio.feihou_video_execution import feihou_expected_output
                    named = request_json.get("named_inputs") or {}
                    media = request_json.get("media_settings") or {}
                    expected = feihou_expected_output(named.get("width", media.get("width")), named.get("height", media.get("height")), media.get("duration_ms", 12000) / 1000, named.get("upscale_by", 2))
                    if (metadata.width != expected["width"] or metadata.height != expected["height"]
                            or metadata.frame_rate is None or abs(metadata.frame_rate - 24) > 0.01
                            or metadata.duration_ms is None or abs(metadata.duration_ms - expected["duration_ms"]) > 42):
                        raise VideoMetadataError("FeiHou output does not match its generated geometry or duration")
                    video_execution_result["feihou_output"] = {"expected": expected, "actual": {
                        "width": metadata.width, "height": metadata.height,
                        "fps": metadata.frame_rate, "duration_ms": metadata.duration_ms}}
                postprocess = (request_json.get("media_settings") or {}).get("postprocess")
                if postprocess is not None:
                    from generation_studio.video_postprocess import VideoPostProcessSettings

                    # 保存された設定もworker境界で検証し、不正なON/OFFを黙って無視しない。
                    postprocess = VideoPostProcessSettings.model_validate(postprocess).model_dump(mode="json")
                postprocess_requested = bool(
                    postprocess and (postprocess["frame_interpolation"] or postprocess["upscale"])
                )
                poster_generation_requested = requested_poster.get("enabled") is True and (
                    poster_first_frame_requested and (poster_payload is None or postprocess_requested)
                )
                if postprocess_requested or poster_generation_requested:
                    from dataclasses import replace

                    postprocess = postprocess or {}
                    video_postprocess_result, lease = await self._postprocess_video_with_lease(
                        lease, run, payload, postprocess,
                        poster_enabled=poster_generation_requested,
                    )
                    if video_postprocess_result is None:
                        return run.run_id
                    payload = video_postprocess_result.output_bytes
                    if video_postprocess_result.poster_bytes is not None:
                        poster_payload = video_postprocess_result.poster_bytes
                        poster_origin = "local_video_postprocess"
                    # Filters produce MP4/H.264; poster-only processing keeps the
                    # original video bytes/MIME and only derives a local poster.
                    probe_mime = "video/mp4" if video_postprocess_result.processing_history else reference.mime_type
                    if video_postprocess_result.processing_history:
                        reference = replace(reference, mime_type=probe_mime)
                    metadata = await self._probe_video_with_ffprobe(
                        payload, {"mime_type": probe_mime}, poster_bytes=poster_payload,
                    )
                receipt = ingest_video_output(
                    self.storage,
                    payload,
                    reference,
                    metadata,
                    poster_bytes=poster_payload,
                    policy=self.config.video_probe_policy,
                    lineage=build_video_lineage(
                        run_id=run.run_id,
                        manifest_id=manifest.manifest_id,
                        prompt_id=submission.prompt_id,
                        source_asset_ids=manifest.input_asset_ids,
                        workflow_definition_id=manifest.workflow_definition_id,
                        workflow_version_id=manifest.workflow_version_id,
                        attempt=run.attempt,
                    ),
                    orphan_cleanup=self.config.video_orphan_cleanup,
                )
                cas_object = receipt.video
                output_metadata = {
                    "media_kind": "video",
                    "video_reference": reference.query_params(),
                    "video_probe": metadata.to_storage_metadata(),
                    "poster_asset_id": receipt.poster.asset_id if receipt.poster else None,
                    "poster_storage_key": receipt.poster.storage_key if receipt.poster else None,
                    # Structured lineage belongs in metadata (which is an
                    # arbitrary JSON object); the narrow provenance column is
                    # normalised to strings below for AssetMetadata safety.
                    "lineage": receipt.lineage,
                    "video_execution": video_execution_result,
                }
                if video_postprocess_result is not None:
                    output_metadata["video_postprocess"] = {
                        "settings": dict(postprocess),
                        "input_checksum": video_postprocess_result.input_checksum,
                        "output_checksum": video_postprocess_result.output_checksum,
                        "input_metadata": video_postprocess_result.input_metadata.model_dump(mode="json"),
                        "output_metadata": video_postprocess_result.output_metadata.model_dump(mode="json"),
                        "processing_history": list(video_postprocess_result.processing_history),
                    }
                    if video_postprocess_result.poster_metadata is not None:
                        output_metadata["video_postprocess"]["poster"] = {
                            **video_postprocess_result.poster_metadata,
                            "source": "local_video_postprocess",
                            "mode": "first_frame",
                        }
                if poster_origin is not None:
                    output_metadata["poster_source"] = poster_origin
                if receipt.poster is not None:
                    # Persist the independently published poster as a scoped
                    # Asset alongside the video.  ``VideoOutput.poster`` is a
                    # canonical Asset reference, not merely a transient CAS
                    # object ID; without this row a fresh API reload would
                    # return 404 for the poster content route.
                    poster_source = poster_origin or "provider_history"
                    poster_asset_metadata = {
                        "asset_id": receipt.poster.asset_id,
                        "workspace_id": self.scope.workspace_id,
                        "project_id": self.scope.project_id,
                        "checksum": receipt.poster.checksum,
                        "mime_type": receipt.poster.mime_type,
                        "byte_size": receipt.poster.byte_size,
                        "width": receipt.poster.width,
                        "height": receipt.poster.height,
                        "duration_ms": receipt.poster.duration_ms,
                        "storage_key": receipt.poster.storage_key,
                        "state": receipt.poster.state.value,
                        "source": poster_source,
                        "metadata": {"media_kind": "poster", "parent_asset_id": cas_object.asset_id, "poster_source": poster_source},
                        "provenance": {"source": poster_source, "parent_asset_id": cas_object.asset_id},
                    }
                provenance = {
                    str(key): value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(",", ":"))
                    for key, value in (cas_object.provenance or {}).items()
                }
                provenance.update(
                    {
                        "source": "comfy",
                        "lineage": json.dumps(receipt.lineage, sort_keys=True, separators=(",", ":")),
                    }
                )
            else:
                reference = self._first_output(submission.prompt_id, history)
                if is_known_prompt:
                    payload, lease, read_retry_attempts = await self._retry_known_prompt_read(
                        run.run_id,
                        lease,
                        lambda: self._fetch_image_payload(reference),
                        prompt_id=submission.prompt_id,
                        started=started,
                        retry_attempts_used=read_retry_attempts,
                    )
                    if payload is None:
                        return run.run_id
                elif is_klein_graph:
                    payload, lease = await self._comfy_call_with_lease(
                        run.run_id,
                        lease,
                        lambda: self._fetch_image_payload(reference),
                        prompt_id=submission.prompt_id,
                    )
                    if payload is None:
                        return run.run_id
                else:
                    payload, lease = await self._comfy_call_with_lease(
                        run.run_id,
                        lease,
                        lambda: self._fetch_image_payload(reference),
                        prompt_id=submission.prompt_id,
                    )
                    if payload is None:
                        return run.run_id
                from generation_studio.output_facts import comfy_png_facts
                output_generation_result = comfy_png_facts(payload, output_node_id=reference.node_id)
                if ph3_output is not None:
                    output_generation_result = {**output_generation_result, "ph3_image": ph3_output}
                if flux3_prompt_capture is not None:
                    output_generation_result = {
                        **output_generation_result,
                        "flux3_klein": flux3_prompt_capture.as_dict(),
                    }
                if is_klein_graph and _flux3_klein_refine_requested(request_json):
                    original_source_cas = self.storage.ingest(
                        payload,
                        mime_type="image/png",
                        width=output_generation_result.get("width"),
                        height=output_generation_result.get("height"),
                        metadata={
                            "source": "comfy",
                            "visibility": "private",
                            "role": "flux3_klein_original",
                            "run_id": run.run_id,
                        },
                        provenance={
                            "source": "comfy",
                            "role": "flux3_klein_original",
                            "run_id": run.run_id,
                        },
                    )
                lease, postprocessed = await self._postprocess_generated_image(
                    run,
                    lease,
                    payload,
                    "image/png",
                    (output_generation_result["width"], output_generation_result["height"]),
                    output_generation_result,
                    manifest=manifest,
                )
                if postprocessed is None:
                    return run.run_id
                payload = postprocessed.content
                image_postprocess = self._image_postprocess_provenance(postprocessed)
                image_postprocess_scalars = {
                    **public_scalar_provenance(postprocessed),
                    **public_image_save_provenance(postprocessed),
                }
                cas_object = self.storage.ingest(
                    payload,
                    mime_type=postprocessed.mime_type,
                    width=postprocessed.width,
                    height=postprocessed.height,
                    metadata={"source": "comfy", **image_postprocess_scalars},
                    provenance={"checksum": "exact", **image_postprocess_scalars},
                )
                output_metadata = image_postprocess_scalars
                provenance = cas_object.provenance or {}
                if ph3_output is not None:
                    output_metadata = {**output_metadata, "ph3_image": ph3_output}
                    provenance = {**dict(provenance), "ph3_image": json.dumps(ph3_output, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}
                if is_klein_graph:
                    try:
                        flux3_output = flux3_klein_manifest_provenance(
                            request_json,
                            manifest=manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else manifest,
                            capture=flux3_prompt_capture,
                            status=(flux3_prompt_capture.status if flux3_prompt_capture is not None else "missing"),
                        )
                    except Flux3KleinPromptCaptureError as exc:
                        error = ComfyAdapterError(str(exc))
                        error.code = exc.code
                        raise error from exc
                    refine_receipt = image_postprocess.get("flux3_klein_refine")
                    if isinstance(refine_receipt, Mapping):
                        flux3_output["refine"] = dict(refine_receipt)
                    if original_source_cas is not None:
                        flux3_output["original_asset_id"] = original_source_cas.asset_id
                        flux3_output["original_checksum"] = original_source_cas.checksum
                        related_assets.append(
                            {
                                "role": "flux3_klein_original",
                                "asset_id": original_source_cas.asset_id,
                                "workspace_id": self.scope.workspace_id,
                                "project_id": self.scope.project_id,
                                "checksum": original_source_cas.checksum,
                                "mime_type": original_source_cas.mime_type,
                                "byte_size": original_source_cas.byte_size,
                                "width": original_source_cas.width,
                                "height": original_source_cas.height,
                                "duration_ms": original_source_cas.duration_ms,
                                "storage_key": original_source_cas.storage_key,
                                "state": original_source_cas.state.value,
                                "source": "comfy_private",
                                "metadata": {
                                    **(original_source_cas.metadata or {}),
                                    "visibility": "private",
                                    "role": "flux3_klein_original",
                                },
                                "provenance": original_source_cas.provenance or {},
                            }
                        )
                    output_metadata = {
                        **output_metadata,
                        "flux3_klein": flux3_output,
                    }
                    provenance = {
                        **dict(provenance),
                        "flux3_klein": json.dumps(flux3_output, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    }
                    if (
                        original_source_cas is not None
                        and original_source_cas.checksum == cas_object.checksum
                    ):
                        # Zero detections keep the provider bytes as the
                        # public result.  Do not attach the same checksum as a
                        # private related Asset: CAS deduplication would make
                        # the gallery row inherit private source metadata.
                        related_assets.clear()
                        flux3_output["original_asset_id"] = cas_object.asset_id
                        output_metadata["visibility"] = "public"
                        output_metadata["role"] = "generated"
                        provenance = {
                            "checksum": "exact",
                            **image_postprocess_scalars,
                            "flux3_klein": json.dumps(
                                flux3_output,
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        }
            # 同一内容なら primary Asset の metadata を優先する。
            related_assets = [item for item in related_assets if item.get("role") != "video_preview" or item.get("checksum") != cas_object.checksum]
            # The physical CAS rename is followed by one durable transaction:
            # Asset metadata -> immutable ExecutionManifest -> OutputVersion
            # -> Run.succeeded(output_version_id).  If this transaction fails,
            # the outer handler quarantines the output_pending run and a retry
            # safely reuses the content-addressed object.
            completed = await self._ingest_output(
                lease,
                manifest,
                {
                    "asset_id": cas_object.asset_id,
                    "workspace_id": self.scope.workspace_id,
                    "project_id": self.scope.project_id,
                    "checksum": cas_object.checksum,
                    "mime_type": cas_object.mime_type,
                    "byte_size": cas_object.byte_size,
                    "width": cas_object.width,
                    "height": cas_object.height,
                    "duration_ms": cas_object.duration_ms,
                    "storage_key": cas_object.storage_key,
                    "state": cas_object.state.value,
                    "source": "comfy",
                    "metadata": {**(cas_object.metadata or {}), **output_metadata},
                    "provenance": provenance,
                    **({"related_assets": related_assets} if related_assets else {}),
                    **(
                        {
                            "output_provenance": {
                                "generation_result": output_generation_result,
                                **image_postprocess,
                                **({"flux3_klein": flux3_output} if is_klein_graph else {}),
                                **({"ph3_image": ph3_output} if ph3_output is not None else {}),
                                **(
                                    {"video_postprocess": output_metadata["video_postprocess"]}
                                    if video_postprocess_result is not None
                                    else {}
                                ),
                            }
                        }
                        if output_generation_result is not None
                        else {}
                    ),
                    **({"poster_asset": poster_asset_metadata} if poster_asset_metadata is not None and not isinstance(self.store, InMemoryRunQueue) else {}),
                },
            )
            # The Run/OutputVersion transaction above is the source of truth;
            # Canvas reconciliation is a recoverable projection and must not
            # be allowed to alter the successful terminal state.
            await self._reconcile_canvas_completed(run, completed)
            if is_video and self.video_store is not None:
                recorder = getattr(self.video_store, "record_output", None)
                if callable(recorder):
                    result = recorder(self.scope.model_copy(update={"principal_id": run.principal_id}), completed)
                    if inspect.isawaitable(result):
                        await result
            # Bind the durable output to the shared public Gallery.  The
            # helper checks an existing run binding before inserting so a
            # recovery/retry never creates a second Gallery row.
            await self._record_gallery_item_for_output(run, cas_object, completed)
            await self._sync_body_repair_completed(run, completed)
            return run.run_id
        except FencingError:
            # A newer claimant owns the run.  Do not attempt a second write
            # with a stale fence; reconciliation will observe the durable row.
            return run.run_id
        except ImagePostprocessError as exc:
            failure_code = exc.code
            failure_persisted = False
            _log_worker_failure_location("image_postprocess", exc)
            try:
                failure_lease = (getattr(exc, "lease", None) or lease)
                await self._fail(failure_lease, failure_code, quarantine=True)
                failure_persisted = True
            except FencingError:
                pass
            if failure_persisted:
                await self._sync_body_repair_failed(run, failure_code)
            return run.run_id
        except Flux3KleinRefineError as exc:
            failure_code = (
                str(getattr(exc, "code", ""))
                if re.fullmatch(r"[a-z][a-z0-9_.-]{1,79}", str(getattr(exc, "code", "")))
                else "flux3_klein_refine_failed"
            )
            failure_persisted = False
            try:
                await self._fail(lease, failure_code, quarantine=True)
                failure_persisted = True
            except FencingError:
                pass
            if failure_persisted:
                await self._sync_body_repair_failed(run, failure_code)
            return run.run_id
        except ComfyAdapterError as exc:
            exc.with_context(stage=comfy_stage, requestor_run_id=run.run_id)
            _log_comfy_failure(exc, stage=comfy_stage, requestor_run_id=run.run_id)
            failure_code = str(getattr(exc, "code", "")) or type(exc).__name__
            failure_persisted = False
            try:
                current = await self._get(run.run_id)
                # Provider transport/progress errors are retryable failures;
                # an output-boundary rejection after OUTPUT_PENDING (response
                # cap, invalid MIME/reference, etc.) must be quarantined so a
                # stale or unsafe object cannot be treated as a normal retry.
                await self._fail(
                    (getattr(exc, "lease", None) or lease),
                    failure_code,
                    quarantine=(bool(getattr(current, "output_pending", False))
                                or failure_code in {"h3_turbo_submission_uncertain", "h3_turbo_execution_receipt_invalid"}),
                )
                failure_persisted = True
            except FencingError:
                pass
            if failure_persisted:
                await self._sync_body_repair_failed(run, failure_code)
            return run.run_id
        except Exception as exc:
            if getattr(manifest, "executor_kind", None) == "comfy":
                _log_comfy_failure(exc, stage=comfy_stage, requestor_run_id=run.run_id)
            failure_code = type(exc).__name__
            failure_persisted = False
            try:
                await self._fail(lease, failure_code, quarantine=True)
                failure_persisted = True
            except FencingError:
                pass
            if failure_persisted:
                await self._sync_body_repair_failed(run, failure_code)
            return run.run_id

    async def _run_local_image_tool_once(
        self,
        lease: Lease,
        run: RunSnapshot,
        manifest: ExecutionManifest,
    ) -> str:
        """画像ツールの読込み・計算・公開を同じ lease で保護する。"""

        from generation_studio.image_tools import (
            IMAGE_TOOL_MAX_MASK_BYTES,
            IMAGE_TOOL_MAX_SOURCE_BYTES,
            ImageToolSnapshot,
            apply_image_tool,
        )

        if run.purpose != "image_tool" or run.executor_kind != "local_image_tool":
            await self._fail(lease, "image_tool_contract_invalid", quarantine=True)
            return run.run_id
        if manifest.purpose != "image_tool" or manifest.executor_kind != "local_image_tool":
            await self._fail(lease, "image_tool_manifest_invalid", quarantine=True)
            return run.run_id
        raw = run.request_json.get("image_tool") if isinstance(run.request_json, Mapping) else None
        lease_ref = [lease]

        class ImageToolCancelled(Exception):
            pass

        async def check_active() -> None:
            current = await self._get(run.run_id)
            if current.cancel_requested or current.status == RunStatus.CANCELLED:
                raise ImageToolCancelled()
            lease_ref[0] = await self._heartbeat(lease_ref[0])

        def read_bytes(storage_key: str, limit: int) -> bytes:
            with self.storage.open(storage_key) as handle:
                return handle.read(limit + 1)

        async def maintain_lease() -> None:
            while True:
                await asyncio.sleep(self._remote_heartbeat_interval())
                try:
                    await check_active()
                except Exception:
                    current = await self._get(run.run_id)
                    if current.status == RunStatus.SUCCEEDED:
                        # commit 後に応答だけが遅れる場合がある。確定済み成果物の
                        # 後処理を取り消さず、呼出元の finally で停止する。
                        await asyncio.Future()
                    raise

        async def execute():
            await check_active()
            snapshot = ImageToolSnapshot.model_validate(raw)
            source = await self.store.resolve_asset_metadata(self.scope, snapshot.source_asset_id)
            if source.checksum != snapshot.source_checksum:
                raise ValueError("source checksum changed")
            if source.byte_size > IMAGE_TOOL_MAX_SOURCE_BYTES:
                raise ValueError("source exceeds the image tool byte limit")
            source_bytes = await asyncio.to_thread(
                read_bytes, source.storage_key, IMAGE_TOOL_MAX_SOURCE_BYTES,
            )
            if len(source_bytes) > IMAGE_TOOL_MAX_SOURCE_BYTES:
                raise ValueError("source exceeds the image tool byte limit")

            mask_bytes = None
            if snapshot.mask_asset_id:
                mask = await self.store.resolve_asset_metadata(self.scope, snapshot.mask_asset_id)
                if mask.checksum != snapshot.mask_checksum:
                    raise ValueError("mask checksum changed")
                if mask.byte_size > IMAGE_TOOL_MAX_MASK_BYTES:
                    raise ValueError("mask exceeds the image tool byte limit")
                mask_bytes = await asyncio.to_thread(
                    read_bytes, mask.storage_key, IMAGE_TOOL_MAX_MASK_BYTES,
                )
                if len(mask_bytes) > IMAGE_TOOL_MAX_MASK_BYTES:
                    raise ValueError("mask exceeds the image tool byte limit")

            parent_bytes = None
            if snapshot.parent_asset_id:
                parent = await self.store.resolve_asset_metadata(self.scope, snapshot.parent_asset_id)
                if parent.checksum != snapshot.parent_checksum:
                    raise ValueError("parent checksum changed")
                if parent.byte_size > IMAGE_TOOL_MAX_SOURCE_BYTES:
                    raise ValueError("parent exceeds the image tool byte limit")
                parent_bytes = await asyncio.to_thread(
                    read_bytes, parent.storage_key, IMAGE_TOOL_MAX_SOURCE_BYTES,
                )
                if len(parent_bytes) > IMAGE_TOOL_MAX_SOURCE_BYTES:
                    raise ValueError("parent exceeds the image tool byte limit")

            overlay_bytes = None
            if snapshot.overlay_asset_id:
                overlay = await self.store.resolve_asset_metadata(self.scope, snapshot.overlay_asset_id)
                if overlay.checksum != snapshot.overlay_checksum:
                    raise ValueError("overlay checksum changed")
                if overlay.byte_size > IMAGE_TOOL_MAX_SOURCE_BYTES:
                    raise ValueError("overlay exceeds the image tool byte limit")
                overlay_bytes = await asyncio.to_thread(
                    read_bytes, overlay.storage_key, IMAGE_TOOL_MAX_SOURCE_BYTES,
                )
                if len(overlay_bytes) > IMAGE_TOOL_MAX_SOURCE_BYTES:
                    raise ValueError("overlay exceeds the image tool byte limit")

            await check_active()
            if snapshot.operation == "sdpose_extract":
                if hashlib.sha256(source_bytes).hexdigest() != snapshot.source_checksum:
                    raise ValueError("source checksum changed")
                from generation_studio.sdpose_image_tool import extract_sdpose_image
                result = await extract_sdpose_image(self.adapter, source_bytes, check_active, self.scope.principal_id)
            elif snapshot.operation == "semantic_mask":
                from generation_studio.semantic_mask import detect_semantic_mask
                result = await detect_semantic_mask(self.adapter, source_bytes, snapshot.parameters["target"], check_active, self.scope.principal_id)
            else:
                result = await asyncio.to_thread(
                    apply_image_tool, source_bytes, snapshot, mask_bytes=mask_bytes,
                    parent_bytes=parent_bytes, overlay_bytes=overlay_bytes,
                    operator_profiles_json=os.environ.get("GENERATION_STUDIO_IMAGE_TOOL_PROFILES_JSON"),
                )
            if len(result.content) > min(self.config.max_output_bytes, IMAGE_TOOL_MAX_SOURCE_BYTES):
                raise ValueError("image tool output exceeds the byte limit")
            await check_active()
            await self._mark_output_pending(lease_ref[0])
            await check_active()
            cas_object = await asyncio.to_thread(
                self.storage.ingest,
                result.content,
                mime_type=result.mime_type,
                width=result.width,
                height=result.height,
                metadata={
                    "media_kind": "image",
                    "source": "image_tool",
                    "operation": snapshot.operation,
                    "profile_id": snapshot.parameters.get("profile_id") if isinstance(snapshot.parameters.get("profile_id"), str) else None,
                },
                provenance={
                    "source": "image_tool",
                    "operation": snapshot.operation,
                    "source_checksum": snapshot.source_checksum,
                },
            )
            await check_active()
            completed = await self._ingest_output(
                lease_ref[0],
                manifest,
                {
                    "asset_id": cas_object.asset_id,
                    "workspace_id": self.scope.workspace_id,
                    "project_id": self.scope.project_id,
                    "checksum": cas_object.checksum,
                    "mime_type": cas_object.mime_type,
                    "byte_size": cas_object.byte_size,
                    "width": cas_object.width,
                    "height": cas_object.height,
                    "storage_key": cas_object.storage_key,
                    "state": cas_object.state.value,
                    "source": "image_tool",
                    "metadata": cas_object.metadata or {},
                    "provenance": cas_object.provenance or {},
                },
            )
            return cas_object, completed

        operation_task = None
        heartbeat_task = None
        try:
            # claim/start 後のキャンセルを処理開始前にも検出する。
            await check_active()
            heartbeat_task = asyncio.create_task(maintain_lease())
            operation_task = asyncio.create_task(execute())
            try:
                done, _ = await asyncio.wait(
                    (operation_task, heartbeat_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if operation_task in done:
                    # 公開 transaction が確定済みならその結果を正本にする。
                    # terminal 後の heartbeat 失敗で Gallery を取り残さない。
                    cas_object, completed = await operation_task
                else:
                    # 公開前のキャンセル・lease 喪失は処理の継続を止める。
                    await heartbeat_task
                    raise FencingError("image tool lease loop stopped")
            finally:
                # to_thread の同期処理自体は強制終了できない。待機タスクを
                # 終了して公開への継続を止め、遅れて返る結果は破棄する。
                await self._stop_remote_task(operation_task)
                await self._stop_remote_task(heartbeat_task)
            if completed.status != RunStatus.SUCCEEDED:
                return run.run_id
            await self._reconcile_canvas_completed(run, completed)
            await self._record_gallery_item_for_output(run, cas_object, completed)
            return run.run_id
        except ImageToolCancelled:
            try:
                await self._cancel(lease_ref[0])
            except FencingError:
                pass
            return run.run_id
        except FencingError:
            return run.run_id
        except Exception:
            try:
                current = await self._get(run.run_id)
                if current.cancel_requested or current.status == RunStatus.CANCELLED:
                    await self._cancel(lease_ref[0])
                else:
                    await self._fail(lease_ref[0], "image_tool_failed", quarantine=False)
            except FencingError:
                pass
            return run.run_id

    async def _run_remote_image_once(self, lease: Lease, run: RunSnapshot, manifest: ExecutionManifest) -> str:
        """Execute a provider-backed image run through the common lifecycle."""

        from apps.worker.bfl_image_execution import run_bfl_image_task


        if manifest.executor_kind != "remote_image":
            await self._fail(lease, "remote_manifest_invalid", quarantine=True)
            return run.run_id
        if getattr(run, "provider_id", None) != manifest.provider_id or getattr(run, "model_id", None) != manifest.model_id:
            await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
            return run.run_id
        bfl_image = (manifest.provider_id, manifest.model_id) == ("bfl", "flux-3-image")
        raw_snapshot = getattr(run, "request_json", {}) or {}
        snapshot_pair = (raw_snapshot.get("provider_id"), raw_snapshot.get("model_id")) if isinstance(raw_snapshot, Mapping) else (None, None)
        if bfl_image or snapshot_pair == ("bfl", "flux-3-image"):
            if not bfl_image or not isinstance(raw_snapshot, Mapping) or raw_snapshot.get("executor_kind") != "remote_image" or snapshot_pair != (manifest.provider_id, manifest.model_id):
                await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
                return run.run_id
        provider = await self._resolve_image_provider(manifest.provider_id, manifest.model_id)
        if provider is None:
            await self._fail(lease, "remote_provider_config_mismatch", quarantine=True)
            return run.run_id
        configured_provider = getattr(provider, "provider_id", None)
        configured_model = getattr(provider, "model_id", None)
        if configured_provider != manifest.provider_id or configured_model != manifest.model_id:
            await self._fail(lease, "remote_provider_config_mismatch", quarantine=True)
            return run.run_id
        if manifest.provider_id == "novelai":
            configured_external_model = getattr(provider, "api_model_id", None)
            if not configured_external_model or manifest.novelai_api_model_id != configured_external_model:
                # The public manifest alias is not sufficient to pin the
                # concrete NovelAI request.  Refuse HTTP when a worker was
                # restarted with a different external model configuration.
                await self._fail(lease, "remote_provider_config_mismatch", quarantine=True)
                return run.run_id
        if bfl_image and (run.provider_generation_id is not None or run.provider_generation_state in {"submitting", "submit_uncertain"}):
            return await run_bfl_image_task(self, lease, run, manifest, provider)
        request_json = getattr(run, "request_json", {}) or {}
        if not isinstance(request_json, Mapping):
            await self._fail(lease, "remote_request_invalid", quarantine=True)
            return run.run_id
        request_selection = _image_selection_payload(request_json)
        if request_selection is None:
            request_selection = request_json.get("semantic_image_selection") if isinstance(request_json, Mapping) else None
        selection_transport = str(request_selection.get("transport") or "").strip().lower() if isinstance(request_selection, Mapping) else ""
        browser_image = (manifest.provider_id, manifest.model_id) in _BROWSER_IMAGE_PAIRS or selection_transport == "browser"
        if browser_image and (manifest.provider_id, manifest.model_id) not in _BROWSER_IMAGE_PAIRS:
            await self._fail(lease, "remote_provider_config_mismatch", quarantine=True)
            return run.run_id
        try:
            provider_input_asset_ids = _remote_provider_input_asset_ids(
                manifest=manifest,
                run=run,
                request_json=request_json,
            )
        except (TypeError, ValueError):
            await self._fail(lease, "remote_request_invalid", quarantine=True)
            return run.run_id
        provider_input_asset_id_set = set(provider_input_asset_ids)
        resolver = getattr(self.store, "resolve_asset_metadata", None)
        resolved_inputs: dict[str, ImageInput] = {}
        total_input_bytes = 0
        input_total_limit = (
            VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES
            if manifest.provider_id == "vercel_ai_gateway"
            else IMAGE_INPUT_TOTAL_MAX_BYTES
        )
        for asset_id in tuple(getattr(run, "input_asset_ids", ()) or ()):
            if not callable(resolver):
                await self._fail(lease, "image_input_resolver_unconfigured", quarantine=True)
                return run.run_id
            metadata = await resolver(self.scope, asset_id)
            if metadata.workspace_id != self.scope.workspace_id or metadata.project_id != self.scope.project_id:
                await self._fail(lease, "image_input_scope_violation", quarantine=True)
                return run.run_id
            if metadata.state.value != "ready" or not metadata.mime_type.lower().startswith("image/"):
                await self._fail(lease, "image_input_not_ready", quarantine=True)
                return run.run_id
            # Creation/Assistant lineage remains in ``run.input_asset_ids``
            # and the manifest, but only the selected provider subset should
            # be materialized into the paid remote request.  Still resolve
            # every durable ID above so scope/readiness checks cover the full
            # lineage union.
            if asset_id not in provider_input_asset_id_set:
                continue
            try:
                with self.storage.open(metadata.storage_key) as handle:
                    # Bound the read itself before touching an untrusted CAS
                    # object; do not pull a multi-gigabyte object into memory
                    # only to reject it against the provider's 8 MiB input
                    # protocol limit afterwards.
                    input_read_cap = min(self.config.max_output_bytes, IMAGE_INPUT_MAX_BYTES) + 1
                    image_bytes = handle.read(input_read_cap)
            except Exception:
                await self._fail(lease, "image_input_unavailable", quarantine=True)
                return run.run_id
            if len(image_bytes) > self.config.max_output_bytes:
                await self._fail(lease, "image_input_too_large", quarantine=True)
                return run.run_id
            if len(image_bytes) > IMAGE_INPUT_MAX_BYTES:
                await self._fail(lease, "image_input_too_large", quarantine=True)
                return run.run_id
            total_input_bytes += len(image_bytes)
            if total_input_bytes > input_total_limit:
                await self._fail(lease, "image_input_too_large", quarantine=True)
                return run.run_id
            resolved_inputs[asset_id] = ImageInput(
                asset_id=metadata.asset_id,
                checksum=metadata.checksum,
                mime_type=metadata.mime_type,
                data=image_bytes,
            )
        # Reassemble in the server-owned subset order rather than the durable
        # union order.  This keeps Precise Reference array alignment stable
        # even when lineage assets were appended after the generic inputs.
        inputs = [resolved_inputs[asset_id] for asset_id in provider_input_asset_ids]
        try:
            request_width, request_height, request_metered = _immutable_image_controls(request_json)
        except (TypeError, ValueError):
            await self._fail(lease, "remote_request_invalid", quarantine=True)
            return run.run_id
        if browser_image and (
            request_width is not None
            or request_height is not None
            or request_metered is True
        ):
            # Browser quota is independent from the paid native API lane.  A
            # stale/tampered API snapshot must not reach the browser driver
            # carrying dimensions or metered consent.
            await self._fail(lease, "remote_request_invalid", quarantine=True)
            return run.run_id
        # The pinned manifest is the worker's restart-safe source of provider
        # controls.  Compare it with the immutable run snapshot before any
        # paid request; a mismatch indicates tampering or a stale manifest.
        manifest_width = getattr(manifest, "image_width", None)
        manifest_height = getattr(manifest, "image_height", None)
        manifest_metered = getattr(manifest, "metered", None)
        if manifest_width != request_width or manifest_height != request_height:
            await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
            return run.run_id
        if manifest_metered is not None and request_metered is not None and manifest_metered != request_metered:
            await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
            return run.run_id
        if isinstance(request_selection, Mapping):
            try:
                expected_selection = ImageExecutionSelection.model_validate(request_selection)
            except (TypeError, ValueError):
                await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
                return run.run_id
            actual_selection = getattr(manifest, "image_selection", None)
            if actual_selection is None or actual_selection.model_dump(mode="json") != expected_selection.model_dump(mode="json"):
                await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
                return run.run_id
        # A missing acknowledgement is equivalent to no paid consent.  The
        # NovelAI provider applies the custom-size policy again at its final
        # HTTP boundary; this mapping keeps generic/Vercel providers backward
        # compatible while preserving the manifest value for NovelAI.
        provider_metered = bool(manifest_metered if manifest_metered is not None else request_metered)
        native_cloud = (manifest.provider_id, manifest.model_id) in _NATIVE_CLOUD_IMAGE_PAIRS
        if native_cloud and (request_metered is not True or manifest_metered is not True):
            # Native cloud image calls are always metered.  The API writes
            # both the acknowledgement and the worker-facing bit before a
            # Run is created; a hand-built/tampered snapshot must not reach a
            # paid POST with a false or missing value.
            await self._fail(lease, "remote_request_invalid", quarantine=True)
            return run.run_id
        try:
            semantics = _image_semantics(request_json)
            manifest_semantics = getattr(manifest, "image_semantics", ImageGenerationSemantics())
            if manifest_semantics.model_dump(mode="json") != semantics.model_dump(mode="json"):
                await self._fail(lease, "remote_manifest_request_mismatch", quarantine=True)
                return run.run_id
            raw_negative_prompt = _image_control(request_json, "negative_prompt", default="")
            if raw_negative_prompt is None:
                raw_negative_prompt = ""
            if not isinstance(raw_negative_prompt, str):
                raise ValueError("negative_prompt must be a string")
            seed = _strict_image_seed(request_json)
            if browser_image and (raw_negative_prompt.strip() or seed is not None):
                raise ValueError("browser image provider does not support seed or negative_prompt")
            if native_cloud and (raw_negative_prompt != "" or seed is not None):
                raise ValueError("native cloud image provider does not support seed or negative_prompt")
            raw_aspect = _image_control(request_json, "aspect_ratio")
            if raw_aspect is not None and not isinstance(raw_aspect, str):
                raise ValueError("aspect_ratio must be a string")
            image_settings = _image_settings(request_json)
            provider_settings = {
                key: image_settings[key]
                for key in (
                    "resolution",
                    "grounding",
                    "safety_tolerance",
                    "version",
                    "quality",
                    "size",
                    "image_size",
                    "output_format",
                    "steps",
                    "scale",
                    "sampler",
                    "noise_schedule",
                    "quality_toggle",
                    "cfg_rescale",
                    "alpha_output",
                    "decrisper",
                    "smea",
                )
                if key in image_settings
            }
            if browser_image:
                unsupported_settings = set(provider_settings)
                if unsupported_settings:
                    raise ValueError("browser image provider received unsupported controls")
            request = ImageGenerationProviderRequest(
                prompt=str(request_json.get("prompt") or ""),
                run_id=run.run_id,
                negative_prompt=raw_negative_prompt,
                seed=seed,
                input_images=tuple(inputs),
                image_semantics=semantics,
                generation_settings=provider_settings,
                aspect_ratio=raw_aspect,
                width=manifest_width,
                height=manifest_height,
                metered=provider_metered,
            )
        except (TypeError, ValueError):
            await self._fail(lease, "remote_request_invalid", quarantine=True)
            return run.run_id
        if bfl_image:
            return await run_bfl_image_task(self, lease, run, manifest, provider, request)
        lease_ref = [lease]
        try:
            # Provider cancellation is targeted when a cancellation request was
            # persisted before invocation.  A provider response is never
            # accepted for a cancelled run.
            current = await self._get(run.run_id)
            if current.cancel_requested:
                await self._cancel(lease)
                return run.run_id
            # Unlike Comfy polling, provider generation has no progress
            # callbacks.  Renew the durable lease in a sibling task while the
            # remote request is in flight and update the fencing token used by
            # every subsequent lifecycle write.
            result = await self._generate_remote_with_lease(run.run_id, request, lease_ref, provider=provider)
            lease = lease_ref[0]
            if result is None:
                # The heartbeat observed a persisted cancellation and already
                # acknowledged it with the current fence.
                return run.run_id
            current = await self._get(run.run_id)
            if current.cancel_requested:
                await self._cancel_remote_provider(result.provider_generation_id, provider=provider)
                await self._cancel(lease)
                return run.run_id
            await self._mark_output_pending(lease)
            if not result.mime_type.lower().startswith("image/"):
                raise ImageGenerationProviderError("provider returned non-image MIME")
            if len(result.image_bytes) > min(self.config.max_output_bytes, IMAGE_OUTPUT_MAX_BYTES):
                raise ImageGenerationProviderError("provider output exceeds the byte limit")
            remote_dimensions = (
                (result.width, result.height)
                if isinstance(result.width, int)
                and not isinstance(result.width, bool)
                and isinstance(result.height, int)
                and not isinstance(result.height, bool)
                else None
            )
            lease, postprocessed = await self._postprocess_generated_image(
                run,
                lease,
                result.image_bytes,
                result.mime_type,
                remote_dimensions,
                {
                    "actual_seed": result.actual_seed,
                    "seed_provenance": "provider_reported" if result.actual_seed is not None else "unreported",
                },
                manifest=manifest,
            )
            if postprocessed is None:
                return run.run_id
            image_postprocess = self._image_postprocess_provenance(postprocessed)
            image_postprocess_scalars = {
                **public_scalar_provenance(postprocessed),
                **public_image_save_provenance(postprocessed),
            }
            cas_object = self.storage.ingest(
                postprocessed.content,
                mime_type=postprocessed.mime_type,
                width=postprocessed.width,
                height=postprocessed.height,
                metadata={
                    "source": "remote_image",
                    "aspect_ratio": request.aspect_ratio,
                    "requested_width": request.width,
                    "requested_height": request.height,
                    "metered": request.metered,
                    **image_postprocess_scalars,
                },
                provenance={
                    "source": "remote_image",
                    "provider": manifest.provider_id or "configured",
                    **image_postprocess_scalars,
                },
            )
            completed = await self._ingest_output(
                lease,
                manifest,
                {
                    "asset_id": cas_object.asset_id,
                    "workspace_id": self.scope.workspace_id,
                    "project_id": self.scope.project_id,
                    "checksum": cas_object.checksum,
                    "mime_type": cas_object.mime_type,
                    "byte_size": cas_object.byte_size,
                    "width": cas_object.width,
                    "height": cas_object.height,
                    "storage_key": cas_object.storage_key,
                    "state": cas_object.state.value,
                    "source": "remote_image",
                    "metadata": cas_object.metadata or {},
                    "provenance": cas_object.provenance or {},
                    # OutputVersion provenance is Run-bound and survives Asset
                    # checksum dedup, including a pre-existing uploaded image.
                    "output_provenance": {
                        "generation_result": {
                            "actual_seed": result.actual_seed,
                            "seed_provenance": "provider_reported" if result.actual_seed is not None else "unreported",
                        },
                        **image_postprocess,
                    },
                },
            )
            # See the Comfy path above: reconcile only after durable ingest and
            # keep this projection failure-independent from Run success.
            await self._reconcile_canvas_completed(run, completed)
            await self._record_gallery_item_for_output(run, cas_object, completed)
            return run.run_id
        except FencingError:
            return run.run_id
        except ImagePostprocessError as exc:
            try:
                failure_lease = getattr(exc, "lease", lease_ref[0])
                await self._fail(failure_lease, exc.code, quarantine=True)
            except FencingError:
                pass
            return run.run_id
        except ImageGenerationProviderError as exc:
            try:
                lease = lease_ref[0]
                current = await self._get(run.run_id)
                # Browser journal states such as submit/poll/download mean the
                # external UI outcome may be unknown.  Keep those runs
                # quarantined so an operator cannot accidentally replay the
                # same browser action; the provider's Run-id journal remains
                # the idempotency fence for reconciliation.
                browser_uncertain = browser_image and type(exc).__name__ in {
                    "BrowserGenerationNeedsAttention",
                    "BrowserGenerationReconciliationRequired",
                    "BrowserGenerationAlreadyCompleted",
                }
                browser_uncertain = browser_uncertain or (
                    browser_image
                    and getattr(exc, "failure_phase", None) in {"submit", "polling", "downloading"}
                )
                browser_uncertain = browser_uncertain or (
                    browser_image
                    and (
                        getattr(exc, "failure_cause", None) == "journal"
                        or getattr(exc, "safe_error_code", None) == "journal_invalid"
                    )
                )
                failure_reason = _browser_failure_reason(exc, browser_image=browser_image)
                await self._fail(
                    lease,
                    failure_reason,
                    quarantine=bool(getattr(current, "output_pending", False)) or browser_uncertain,
                )
            except FencingError:
                pass
            return run.run_id
        except Exception as exc:
            try:
                lease = lease_ref[0]
                await self._fail(lease, type(exc).__name__, quarantine=True)
            except FencingError:
                pass
            return run.run_id

    async def _snapshot_prompt_jobs(self) -> tuple[Any, ...]:
        """Read the local/authoritative PromptJob projection for recovery.

        ``PostgresPromptStore`` keeps a disposable in-process cache, but a
        worker restart can begin with that map empty.  In that case use the
        store's scoped list seam so an expired, exhausted Canvas row is still
        visible to the worker's terminal CAS.  Snapshot failures are handled
        by the caller as best effort; ``recover_jobs`` remains the primary
        durable recovery seam.
        """

        if self.llm_store is None:
            return ()
        jobs = getattr(self.llm_store, "jobs", None)
        local_jobs = tuple(jobs.values()) if isinstance(jobs, Mapping) else ()
        lister = getattr(self.llm_store, "list_jobs", None)
        # A Postgres-backed store may have a non-empty disposable cache that
        # predates a worker restart; query its authoritative list seam as well
        # rather than assuming the cache is complete.  Plain in-memory fakes
        # keep the cheap local path.
        if not callable(lister):
            return local_jobs
        if local_jobs and not callable(getattr(self.llm_store, "session_factory", None)):
            return local_jobs
        try:
            try:
                page = await lister(self.scope, limit=100, include_canvas=True)
            except TypeError:
                # Small compatibility fakes often expose only ``list_jobs``
                # with the scope positional argument.
                page = await lister(self.scope)
        except Exception:
            return ()
        if isinstance(page, tuple) and len(page) == 2 and isinstance(page[0], (list, tuple)):
            page = page[0]
        if not isinstance(page, (list, tuple)):
            return ()
        # Prefer the authoritative page when both projections contain a row;
        # keep local rows that a narrow/paginated list seam omitted.  The
        # caller still prefers the pre-recovery snapshot for the stale CAS.
        merged: dict[str, Any] = {}
        for item in (*page, *local_jobs):
            job_id = getattr(item, "job_id", None)
            if isinstance(job_id, str):
                merged.setdefault(job_id, item)
        return tuple(merged.values())

    async def _recover_prompt_jobs(self) -> list[str]:
        """Recover PromptJobs and fence an exhausted Canvas lease.

        The LLM store owns ordinary PromptJob retry/recovery policy.  Canvas
        PromptJobs intentionally have one server-owned attempt; an expired
        row at that boundary must therefore be terminalized rather than left
        ``running`` forever.  Capture the stale owner/fence before invoking
        ``recover_jobs`` and use the shared CAS afterwards so a concurrent
        recovery winner remains authoritative.
        """

        if self.llm_store is None:
            return []
        try:
            before = await self._snapshot_prompt_jobs()
        except Exception:
            before = ()
        recoverer = getattr(self.llm_store, "recover_jobs", None)
        recovered: list[str] = []
        if callable(recoverer):
            # Keep this call explicit: worker identity is part of the durable
            # recovery audit and must not silently fall back to a process-local
            # default.
            result = await recoverer(self.scope, worker_id=self.config.worker_id)
            if isinstance(result, (list, tuple, set)):
                for item in result:
                    job_id = getattr(item, "job_id", item)
                    if isinstance(job_id, str) and job_id not in recovered:
                        recovered.append(job_id)

        try:
            after = await self._snapshot_prompt_jobs()
        except Exception:
            after = ()
        # Prefer the pre-recovery snapshot for rows that were expired: it
        # carries the exact lease owner/fencing token required by the CAS.
        snapshots: dict[str, Any] = {}
        for item in (*before, *after):
            job_id = getattr(item, "job_id", None)
            if isinstance(job_id, str):
                snapshots.setdefault(job_id, item)

        now = datetime.now(timezone.utc)
        for job in snapshots.values():
            if not is_canvas_prompt_job(job) or getattr(job, "status", None) != "running":
                continue
            expires_at = getattr(job, "lease_expires_at", None)
            if not isinstance(expires_at, datetime):
                continue
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at > now:
                continue
            # Canvas PromptJobs have exactly one server-owned attempt.  Do not
            # infer a generic retry budget from a stale legacy row.
            try:
                attempt = int(getattr(job, "attempt", 0) or 0)
            except (TypeError, ValueError):
                attempt = 0
            if attempt < 1:
                continue
            try:
                terminal = await terminalize_canvas_prompt_timeout(
                    self.llm_store,
                    self.scope,
                    job,
                    failure_code="worker_lease_expired",
                    worker_id=getattr(job, "lease_owner", None),
                    fencing_token=getattr(job, "fencing_token", 0),
                )
            except Exception:
                # Keep the recovery tick alive; the next pass retries the same
                # scoped CAS without pretending the row was terminalized.
                continue
            terminal_id = getattr(terminal, "job_id", getattr(job, "job_id", None))
            if isinstance(terminal_id, str) and terminal_id not in recovered:
                recovered.append(terminal_id)
        return recovered

    async def recover(self) -> list[str]:
        recovered: list[str] = []
        self._recovery_observed_failure = False

        async def observe(phase: str, operation: Any) -> Any:
            started_at, started_monotonic = datetime.now(timezone.utc), time.monotonic()
            _write_worker_loop_phase(self.config.worker_id, phase, "start", started_at, started_monotonic)
            try:
                result = await operation
            except asyncio.CancelledError:
                _write_worker_loop_phase(self.config.worker_id, phase, "cancelled", started_at, started_monotonic)
                self._recovery_observed_failure = True
                raise
            except Exception:
                _write_worker_loop_phase(self.config.worker_id, phase, "failed", started_at, started_monotonic)
                self._recovery_observed_failure = True
                raise
            _write_worker_loop_phase(self.config.worker_id, phase, "done", started_at, started_monotonic)
            return result

        # PromptJob recovery is a distinct durable queue family.  Run it even
        # when the Core Run queue is empty so a crashed Canvas provider cannot
        # leave a running row indefinitely.
        recovered.extend(await observe("recover_prompt_jobs", self._recover_prompt_jobs()))
        if isinstance(self.store, InMemoryRunQueue):
            recovered.extend(await observe("recover_runs", self.store.recover_expired()))
        else:
            recovered.extend(await observe("recover_runs", self.store.recover_expired(self.scope)))
        # Pipeline leases are a separate durable queue family.  Recover them
        # during the same bounded worker tick so a crashed process cannot
        # leave stage rows permanently claimed.
        if self.pipeline_store is not None:
            recover_pipeline = getattr(self.pipeline_store, "recover_expired_leases", None)
            if callable(recover_pipeline):
                recovered.extend(str(item) for item in await observe("recover_pipeline_leases", recover_pipeline(self.scope, max_attempts=self.config.max_poll_attempts)))
        # A worker can crash after the durable Run/OutputVersion commit but
        # before the immediate Canvas hook.  Re-run that projection from the
        # existing RunStore during the bounded recovery slot; no queue family
        # or new execution state is introduced here.
        recovered.extend(await observe("reconcile_canvas_completed_runs", self.reconcile_canvas_completed_runs()))
        return recovered

    async def reconcile_storage(self) -> dict[str, int] | None:
        """Reconcile CAS orphan receipts from an authoritative DB snapshot."""

        if isinstance(self.store, InMemoryRunQueue):
            return None
        now = time.monotonic()
        if now - self._last_storage_reconcile < self.config.storage_reconcile_seconds:
            return None
        lister = getattr(self.store, "list_asset_checksums", None)
        if not callable(lister):
            return None
        try:
            # The internal Postgres maintenance method supports an all-
            # scope query so a shared CAS root is not pruned because this
            # worker happens to be scoped to one project.  An all-scope
            # call must stay all-scope: falling back to the worker's
            # current scope on TypeError would delete another scope's
            # objects from a partial snapshot, so any failure here stops
            # this tick instead (fail closed).  A None or invalid response
            # is likewise an incomplete snapshot, never an empty set.
            checksums = await lister(None)
            referenced = validate_reference_checksums(checksums, source="asset")
            # Drawing-plan payloads are CAS objects whose only durable
            # reference is Sequence provenance, never an Asset row.  Union
            # their checksums into the same authoritative snapshot so the
            # orphan reconciler keeps every current/past manuscript and
            # snapshot pin.  A missing provider means the reference set is
            # incomplete: skip this tick instead of deleting on a partial
            # snapshot (fail closed).  A provider failure raises out of
            # this block before any deletion, as with the Asset snapshot.
            drawing_plan_lister = getattr(self.store, "list_drawing_plan_checksums", None)
            if not callable(drawing_plan_lister):
                return None
            drawing_plan_checksums = await drawing_plan_lister(None)
            referenced |= validate_reference_checksums(
                drawing_plan_checksums, source="drawing_plan"
            )
            result = self.storage.reconcile_orphans(
                referenced_checksums=referenced,
                delete_unreferenced=True,
                retention_seconds=self.config.orphan_retention_seconds,
            )
        except Exception:
            # A failed reference snapshot must not trigger deletion; retry at
            # the next maintenance tick with the journal untouched.
            raise
        self._last_storage_reconcile = now
        return result

    def _review_remote_tick(self) -> None:
        """Review中のみnative Museを一件ずつ別leaseで進める。"""
        task = getattr(self, "_review_remote_task", None)
        if task is not None and not task.done():
            return
        if task is not None:
            self._consume_prompt_task_result(task)
        if (getattr(self, "_review_remote_enabled", False) and not self._stop.is_set()
                and getattr(self, "llm_store", None) is not None):
            self._review_remote_task = asyncio.create_task(self.run_prompt_once(_review_remote_only=True))

    async def stop(self) -> None:
        self._stop.set()

    async def run_forever(self) -> None:
        if self._stop.is_set():
            return
        # This marker reports process liveness, not job progress or success.
        # Keep the first write before queue processing, as in the serial loop.
        initial_heartbeat_error = False
        try:
            await self.heartbeat_once()
        except asyncio.CancelledError:
            raise
        except Exception:
            initial_heartbeat_error = True

        async def publish_liveness() -> None:
            while True:
                await asyncio.sleep(self.config.worker_heartbeat_seconds)
                try:
                    await self.heartbeat_once()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # Match the main loop's existing best-effort policy.
                    pass

        publisher = asyncio.create_task(publish_liveness())
        self._review_remote_enabled = True
        try:
            consecutive_errors = 0
            while not self._stop.is_set():
                had_error = initial_heartbeat_error
                initial_heartbeat_error = False
                # A transient provider/database error must not terminate the
                # worker process.  Each operation owns its durable fencing and
                # recovery boundary; the loop only records the bounded retry and
                # proceeds to the next queue family.
                operations = (
                    self.reconcile_storage,
                    self.recover,
                    self.run_storyboard_automation_due_once,
                    self.run_prompt_once,
                    self.run_moss_caption_once,
                    self.run_h3_once,
                    self.run_pipeline_once,
                    self.run_body_repair_once,
                    self.run_once,
                )
                for phase, operation in zip(_WORKER_LOOP_PHASES, operations):
                    if self._stop.is_set():
                        break
                    if operation == self.run_prompt_once:
                        task = getattr(self, "_review_remote_task", None)
                        if task is not None:
                            if not task.done():
                                continue
                            self._consume_prompt_task_result(task)
                            self._review_remote_task = None
                    started_at = datetime.now(timezone.utc)
                    started_monotonic = time.monotonic()
                    _write_worker_loop_phase(self.config.worker_id, phase, "start", started_at, started_monotonic)
                    try:
                        await operation()
                    except asyncio.CancelledError:
                        if phase != "recover" or not getattr(self, "_recovery_observed_failure", False):
                            _write_worker_loop_phase(self.config.worker_id, phase, "cancelled", started_at, started_monotonic)
                        if self._stop.is_set():
                            break
                        raise
                    except Exception as exc:
                        if phase != "recover" or not getattr(self, "_recovery_observed_failure", False):
                            _write_worker_loop_phase(self.config.worker_id, phase, "failed", started_at, started_monotonic)
                        _log_worker_failure_location(phase, exc)
                        had_error = True
                    else:
                        _write_worker_loop_phase(self.config.worker_id, phase, "done", started_at, started_monotonic)
                if had_error:
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0
                delay = self.config.poll_seconds
                if had_error:
                    delay = min(
                        self.config.max_poll_seconds,
                        self.config.poll_seconds * (2 ** min(consecutive_errors, 6)),
                    )
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=delay)
                except TimeoutError:
                    pass

        finally:
            self._review_remote_enabled = False
            if getattr(self, "_review_remote_task", None) is not None:
                await self._drain_prompt_task(self._review_remote_task)
                self._review_remote_task = None
            publisher.cancel()
            await asyncio.gather(publisher, return_exceptions=True)

    async def _collect_stream(self, stream: Any) -> bytes:
        """Collect an adapter stream under the worker's hard response cap."""

        output = bytearray()
        if hasattr(stream, "__aiter__"):
            async for chunk in stream:
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise ComfyAdapterError("Comfy output stream yielded invalid bytes")
                output.extend(bytes(chunk))
                if len(output) > self.config.max_output_bytes:
                    raise ComfyAdapterError("Comfy output exceeded worker response cap")
            return bytes(output)
        value = await stream if inspect.isawaitable(stream) else stream
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise ComfyAdapterError("Comfy output response is not bytes")
        if len(value) > self.config.max_output_bytes:
            raise ComfyAdapterError("Comfy output exceeded worker response cap")
        return bytes(value)

    async def _fetch_video_payload(self, reference: VideoOutputReference) -> bytes:
        streamer = getattr(self.adapter, "stream_video_output", None)
        if callable(streamer):
            return await self._collect_stream(streamer(reference, max_bytes=self.config.max_output_bytes))
        fetcher = getattr(self.adapter, "fetch_video_output", None)
        if callable(fetcher):
            return await self._collect_stream(fetcher(reference, max_bytes=self.config.max_output_bytes))
        # Compatibility fallback for an adapter that has not yet adopted the
        # typed method.  The generic adapter still binds filename/node/prompt
        # to provider history before returning bytes.
        generic = OutputReference(reference.prompt_id, reference.node_id, reference.filename, reference.subfolder, reference.file_type)
        return await self._collect_stream(self.adapter.fetch_output(generic))

    async def _probe_video_with_ffprobe(
        self,
        payload: bytes,
        declared: Mapping[str, Any],
        *,
        poster_bytes: bytes | None = None,
        policy: VideoProbePolicy | None = None,
    ) -> Any:
        """Fill missing Comfy history metadata from a bounded ffprobe pass.

        Comfy video nodes commonly return dimensions/codecs but omit duration
        and audio stream facts.  The worker already owns the downloaded bytes,
        so probing stdin keeps this fallback independent of provider paths and
        avoids trusting client/history declarations for the missing fields.
        """

        from generation_studio.video_postprocess import resolve_ffprobe_path

        executable = (
            resolve_ffprobe_path()
            if os.environ.get("GENERATION_STUDIO_FFPROBE")
            else shutil.which("ffprobe")
        )
        if not executable:
            raise VideoMetadataError("ffprobe is unavailable")

        def run_probe() -> Mapping[str, Any]:
            try:
                result = subprocess.run(
                    [
                        executable,
                        "-v",
                        "error",
                        "-of",
                        "json",
                        "-show_streams",
                        "-show_format",
                        "pipe:0",
                    ],
                    input=payload,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=30,
                    check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise VideoMetadataError("ffprobe execution failed") from exc
            if result.returncode != 0:
                raise VideoMetadataError("ffprobe rejected video bytes")
            try:
                parsed = json.loads(result.stdout.decode("utf-8"))
            except (UnicodeDecodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise VideoMetadataError("ffprobe returned invalid metadata") from exc
            if not isinstance(parsed, Mapping):
                raise VideoMetadataError("ffprobe metadata is invalid")
            return parsed

        parsed = await asyncio.to_thread(run_probe)
        streams = parsed.get("streams")
        if not isinstance(streams, list):
            raise VideoMetadataError("ffprobe returned no streams")
        video = next((item for item in streams if isinstance(item, Mapping) and item.get("codec_type") == "video"), None)
        if not isinstance(video, Mapping):
            raise VideoMetadataError("ffprobe returned no video stream")
        audio = next((item for item in streams if isinstance(item, Mapping) and item.get("codec_type") == "audio"), None)
        format_row = parsed.get("format") if isinstance(parsed.get("format"), Mapping) else {}

        def number(value: Any) -> float | None:
            try:
                parsed_value = float(value)
            except (TypeError, ValueError):
                return None
            return parsed_value if parsed_value > 0 else None

        def fraction(value: Any) -> float | None:
            if isinstance(value, str) and "/" in value:
                left, right = value.split("/", 1)
                try:
                    denominator = float(right)
                    numerator = float(left)
                    return numerator / denominator if denominator > 0 and numerator > 0 else None
                except (TypeError, ValueError, ZeroDivisionError):
                    return None
            return number(value)

        duration_seconds = number(format_row.get("duration")) or number(video.get("duration"))
        if duration_seconds is None:
            raise VideoMetadataError("ffprobe video duration is missing")
        enriched = dict(declared)
        enriched.update(
            {
                "width": video.get("width"),
                "height": video.get("height"),
                "duration_ms": int(round(duration_seconds * 1000)),
                "frame_rate": fraction(video.get("avg_frame_rate") or video.get("r_frame_rate")),
                "video_codec": video.get("codec_name"),
                "has_audio": isinstance(audio, Mapping),
            }
        )
        if poster_bytes is not None:
            # Comfy's native video combine node emits first/last frame PNGs as
            # sibling output entries and often omits poster checksum metadata
            # from the MP4 entry.  The bytes were fetched through the trusted
            # typed output reference above; bind their locally computed
            # identity before the strict media probe rather than rejecting a
            # valid requested poster for lack of provider-side decoration.
            poster = enriched.get("poster")
            poster_data = dict(poster) if isinstance(poster, Mapping) else {}
            poster_data.setdefault("checksum", hashlib.sha256(poster_bytes).hexdigest())
            poster_data.setdefault("byte_size", len(poster_bytes))
            poster_data.setdefault("mime_type", "image/png")
            enriched["poster"] = poster_data
        if isinstance(audio, Mapping):
            audio_duration = number(audio.get("duration"))
            enriched["audio"] = {
                "codec": audio.get("codec_name"),
                "channels": audio.get("channels"),
                "sample_rate_hz": int(audio["sample_rate"]) if str(audio.get("sample_rate", "")).isdigit() else None,
                "duration_ms": int(round(audio_duration * 1000)) if audio_duration is not None else None,
            }
        return probe_video_metadata(
            payload,
            enriched,
            policy=policy or self.config.video_probe_policy,
            poster_bytes=poster_bytes,
            probe_source="ffprobe",
        )

    async def _fetch_image_payload(self, reference: OutputReference) -> bytes:
        """Stream image bytes under the same hard cap as video bytes."""

        streamer = getattr(self.adapter, "stream_output", None)
        if callable(streamer):
            return await self._collect_stream(streamer(reference, max_bytes=self.config.max_output_bytes))
        # Explicit fake adapters may expose only the legacy byte method.  The
        # collector still rejects an oversized result before CAS publication;
        # production HttpComfyAdapter always takes the bounded stream branch.
        return await self._collect_stream(self.adapter.fetch_output(reference))

    async def _fetch_video_poster(self, reference: VideoOutputReference, history: Mapping[str, Any]) -> bytes | None:
        entry = video_poster_entry(reference.prompt_id, history, reference)
        if entry is None:
            return None
        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ComfyAdapterError("video poster reference is invalid")
        generic = OutputReference(
            reference.prompt_id,
            reference.node_id,
            filename,
            str(entry.get("subfolder") or ""),
            str(entry.get("type") or "output"),
        )
        streamer = getattr(self.adapter, "stream_output", None)
        if callable(streamer):
            return await self._collect_stream(streamer(generic, max_bytes=self.config.max_output_bytes))
        return await self._collect_stream(self.adapter.fetch_output(generic))

    @staticmethod
    def _stable_id(prefix: str, run_id: str) -> str:
        digest = hashlib.sha256(f"{prefix}:{run_id}".encode("utf-8")).digest()[:18]
        return f"{prefix}_{base64.urlsafe_b64encode(digest).decode('ascii').rstrip('=')}"

    def _manifest(self, run: RunSnapshot | str) -> ExecutionManifest:
        if isinstance(run, RunSnapshot) and getattr(run, "purpose", None) == "video_previs":
            from generation_studio.previs_video_worker import previs_manifest

            return previs_manifest(run, self.scope, self._stable_id("man", run.run_id))
        zero = hashlib.sha256(b"foundation-placeholder").hexdigest()
        run_id = run.run_id if isinstance(run, RunSnapshot) else run
        values: dict[str, Any] = {
            "run_id": run_id,
            "scope": self.scope,
            "manifest_id": self._stable_id("man", run_id),
            "workflow_definition_id": self._stable_id("wfd", run_id),
            "workflow_version_id": self._stable_id("wfv", run_id),
            "workflow_hash": zero,
            "compiled_graph_hash": zero,
            "compiler_version": "foundation-placeholder/1",
        }
        if isinstance(run, RunSnapshot):
            values["created_at"] = run.created_at
            if getattr(run, "executor_kind", None) == "local_media":
                request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
                prepared = ImageTransformPreparedRequest.model_validate(request_json)
                values.update(
                    {
                        "executor_kind": "local_media",
                        "workflow_definition_id": None,
                        "workflow_version_id": None,
                        "workflow_hash": None,
                        "compiled_graph_hash": None,
                        "compiler_version": None,
                        "provider_id": None,
                        "model_id": None,
                        "input_asset_ids": prepared.input_asset_ids,
                        "purpose": "image_transform",
                        "provenance": {
                            "image_transform": {
                                "source_asset_id": prepared.source.asset_id,
                                "source_checksum": prepared.source.checksum,
                                "spec_digest": prepared.spec_digest,
                                "resolved_output_format": prepared.resolved_output_format,
                            }
                        },
                    }
                )
            elif getattr(run, "executor_kind", None) == "remote_video":
                request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
                prompt = request_json.get("prompt")
                envelope = _remote_video_request_mapping(request_json)
                if prompt is None and isinstance(envelope, Mapping):
                    content = envelope.get("content") or envelope.get("contents")
                    if isinstance(content, (list, tuple)):
                        prompt = next(
                            (
                                item.get("text")
                                for item in content
                                if isinstance(item, Mapping)
                                and item.get("type") == "text"
                                and isinstance(item.get("text"), str)
                            ),
                            "",
                        )
                values.update(
                    {
                        "executor_kind": "remote_video",
                        "workflow_definition_id": None,
                        "workflow_version_id": None,
                        "workflow_hash": None,
                        "compiled_graph_hash": None,
                        "compiler_version": None,
                        "provider_id": run.provider_id,
                        "model_id": run.model_id,
                        "prompt": str(prompt or ""),
                        "input_asset_ids": tuple(getattr(run, "input_asset_ids", ()) or ()),
                        "purpose": run.purpose,
                        "prompt_pin": request_json.get("prompt_pin") if isinstance(request_json.get("prompt_pin"), Mapping) else None,
                        "provenance": {"runtime_kind": _MINIMAX_REMOTE_VIDEO_RUNTIME},
                    }
                )
            elif getattr(run, "executor_kind", None) == "local_image_tool":
                values.update(
                    {
                        "executor_kind": "local_image_tool",
                        "workflow_definition_id": None,
                        "workflow_version_id": None,
                        "workflow_hash": None,
                        "compiled_graph_hash": None,
                        "compiler_version": None,
                        "provider_id": None,
                        "model_id": None,
                        "input_asset_ids": tuple(getattr(run, "input_asset_ids", ()) or ()),
                        "purpose": run.purpose,
                        "provenance": {"runtime_kind": "local_image_tool"},
                    }
                )
            elif getattr(run, "executor_kind", None) == "remote_image":
                request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
                image_width, image_height, metered = _immutable_image_controls(request_json)
                image_semantics = _image_semantics(request_json)
                selection_payload = _image_selection_payload(request_json)
                if selection_payload is None:
                    selection_payload = request_json.get("semantic_image_selection") if isinstance(request_json, Mapping) else None
                if isinstance(selection_payload, Mapping):
                    try:
                        image_selection = ImageExecutionSelection.model_validate(selection_payload)
                    except (TypeError, ValueError):
                        # A malformed server snapshot is rejected by the
                        # manifest constructor below; do not guess a model or
                        # provider from the live worker environment.
                        image_selection = None
                else:
                    # Explicit legacy worker fixtures predate the catalog and
                    # omit image_selection.  Derive a deterministic opaque
                    # compatibility envelope from the already pinned
                    # provider/model pair; this is not a provider fallback and
                    # cannot be supplied by the browser in production.
                    provider_raw = str(getattr(run, "provider_id", "legacy") or "legacy")
                    model_raw = str(getattr(run, "model_id", "legacy") or "legacy")
                    digest = hashlib.sha256(f"legacy-image:{provider_raw}:{model_raw}".encode("utf-8")).hexdigest()[:24]
                    image_selection = ImageExecutionSelection(
                        image_model_selection_id=f"ims_legacy_{digest}",
                        engine_id=f"ien_legacy_{hashlib.sha256(provider_raw.encode('utf-8')).hexdigest()[:24]}",
                        family_id=f"ifm_legacy_{hashlib.sha256(provider_raw.encode('utf-8')).hexdigest()[:24]}",
                        model_id=f"imd_legacy_{hashlib.sha256(model_raw.encode('utf-8')).hexdigest()[:24]}",
                        settings={},
                    )
                # Provider/model are copied from the immutable server-owned
                # request snapshot; clients cannot supply these fields.
                values.update(
                    {
                        "executor_kind": "remote_image",
                        "workflow_definition_id": None,
                        "workflow_version_id": None,
                        "workflow_hash": None,
                        "compiled_graph_hash": None,
                        "compiler_version": None,
                        "provider_id": run.provider_id,
                        "model_id": run.model_id,
                        "novelai_api_model_id": (
                            request_json.get("novelai_api_model_id")
                            if isinstance(request_json.get("novelai_api_model_id"), str)
                            else (
                                request_json.get("image_selection", {}).get("external_model_id")
                                if isinstance(request_json.get("image_selection"), Mapping)
                                and isinstance(request_json.get("image_selection", {}).get("external_model_id"), str)
                                else None
                            )
                        ),
                        "prompt": str((run.request_json or {}).get("prompt") or ""),
                        "input_asset_ids": tuple(getattr(run, "input_asset_ids", ()) or ()),
                        "input_asset_checksums": dict(request_json.get("input_asset_checksums", {})) if isinstance(request_json.get("input_asset_checksums", {}), Mapping) else {},
                        "image_width": image_width,
                        "image_height": image_height,
                        "metered": metered,
                        "purpose": run.purpose,
                        "seed": _strict_image_seed(request_json),
                        "image_selection": image_selection,
                        "image_semantics": image_semantics,
                        "image_save": _image_save_settings(request_json),
                        "prompt_pin": request_json.get("prompt_pin") if isinstance(request_json.get("prompt_pin"), Mapping) else None,
                    }
                )
            elif getattr(run, "purpose", None) in IMAGE_RUN_PURPOSES:
                # Normal Comfy image runs carry the same immutable catalog
                # selection as remote runs.  The workflow graph is pinned
                # separately below, but the semantic choice still belongs in
                # the manifest for retry/review provenance.
                request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
                image_semantics = _image_semantics(request_json)
                selection_payload = _image_selection_payload(request_json)
                if selection_payload is None:
                    selection_payload = request_json.get("semantic_image_selection") if isinstance(request_json, Mapping) else None
                if not isinstance(selection_payload, Mapping):
                    raise ValueError("image generation selection is missing")
                values["image_selection"] = ImageExecutionSelection.model_validate(selection_payload)
                values.update(
                    {
                        "purpose": run.purpose,
                        "prompt": str((request_json or {}).get("prompt") or ""),
                        "input_asset_ids": tuple(getattr(run, "input_asset_ids", ()) or ()),
                        "input_asset_checksums": dict(request_json.get("input_asset_checksums", {})) if isinstance(request_json.get("input_asset_checksums", {}), Mapping) else {},
                        "seed": _strict_image_seed(request_json),
                        "image_semantics": image_semantics,
                        "image_save": _image_save_settings(request_json),
                        "prompt_pin": request_json.get("prompt_pin") if isinstance(request_json.get("prompt_pin"), Mapping) else None,
                    }
                )
                if _is_flux3_klein_image_request(request_json):
                    try:
                        values["provenance"] = {
                            **dict(values.get("provenance") or {}),
                            "flux3_klein": flux3_klein_manifest_provenance(
                                request_json,
                                manifest=values,
                                status="pending",
                            ),
                        }
                    except Flux3KleinPromptCaptureError as exc:
                        error = ComfyAdapterError(str(exc))
                        error.code = exc.code
                        raise error from exc
        if isinstance(run, RunSnapshot) and run.purpose in IMAGE_RUN_PURPOSES:
            profile_provenance = run.request_json.get("prompt_profile_provenance")
            if isinstance(profile_provenance, Mapping):
                values["provenance"] = {**dict(values.get("provenance") or {}), "prompt_profile": dict(profile_provenance)}
        return ExecutionManifest(**values)

    async def _manifest_for_run(self, run: RunSnapshot) -> ExecutionManifest:
        """Use the Core-pinned manifest when a batch run already has one.

        Reconstructing a fresh placeholder for every retry would violate the
        immutable-manifest CAS check in PostgreSQL.  The Core store is queried
        after worker restarts; only runs without a pinned manifest use the
        deterministic Foundation placeholder.
        """

        manifest_id = getattr(run, "manifest_id", None)
        manifest: ExecutionManifest | None = None
        if manifest_id and self.core_store is not None:
            resolver = getattr(self.core_store, "get_manifest", None)
            if resolver is not None:
                pinned = await resolver(self.scope, manifest_id)
                if pinned is not None:
                    manifest = pinned
            # A production PostgreSQL Core store must have a verified,
            # immutable manifest pinned to every run.  The deterministic
            # Foundation fallback below is retained only for the explicit
            # in-memory/fake worker boundary; never synthesize lineage in the
            # production worker.
            if manifest is None and self.core_store.__class__.__name__ == "PostgresCoreStore":
                raise ComfyAdapterError("run has no verified execution manifest")
        if manifest is None:
            manifest = self._manifest(run)

        # Apply Variation provenance after either source (including a pinned
        # Core manifest) has been selected.  Keeping this as one terminal
        # merge point prevents Comfy/remote branches and retries from adding
        # duplicate or divergent lineage projections.
        request_json = run.request_json if isinstance(run.request_json, Mapping) else {}
        return _with_variation_provenance(manifest, request_json)

    @staticmethod
    def _first_output(prompt_id: str, history: Mapping[str, Any]) -> OutputReference:
        outputs = history.get("outputs", {}) if isinstance(history, Mapping) else {}
        if isinstance(outputs, Mapping):
            for node_id, node_output in outputs.items():
                if isinstance(node_output, Mapping):
                    images = node_output.get("images", [])
                    if isinstance(images, list) and images and isinstance(images[0], Mapping):
                        image = images[0]
                        reference = OutputReference(prompt_id=prompt_id, node_id=str(node_id), filename=str(image.get("filename", "")), subfolder=str(image.get("subfolder", "")), file_type=str(image.get("type", "output")))
                        reference.relative_query()
                        return reference
        raise ComfyAdapterError("Comfy history did not contain a typed output")

    @staticmethod
    def _video_output_slots(prompt_id: str, history: Mapping[str, Any], runtime_bindings: Any) -> tuple[VideoOutputReference, VideoOutputReference | None]:
        bindings = runtime_bindings if isinstance(runtime_bindings, Mapping) else {}
        if "feihou" in bindings:
            try:
                outputs = VideoOutputReference.from_history(prompt_id, history, node_id="output")
            except Exception as exc:
                raise ComfyAdapterError("invalid FeiHou output history") from exc
            if len(outputs) != 1:
                raise ComfyAdapterError("FeiHou output is missing or ambiguous")
            return outputs[0], None
        candidates = bindings.get("candidate_outputs")
        if candidates is None:
            return StudioWorker._first_video_output(prompt_id, history), None
        if (not isinstance(candidates, Mapping) or set(candidates) != {"preview", "final"}
                or not isinstance(candidates.get("final"), str) or not candidates["final"]
                or (candidates.get("preview") is not None
                    and (not isinstance(candidates["preview"], str) or not candidates["preview"]))):
            raise ComfyAdapterError("invalid registry video output bindings")
        try:
            final = VideoOutputReference.from_history(prompt_id, history, node_id=candidates["final"])
            preview = (() if candidates["preview"] is None else
                VideoOutputReference.from_history(prompt_id, history, node_id=candidates["preview"]))
        except Exception as exc:
            raise ComfyAdapterError("invalid registry video output history") from exc
        if len(final) != 1 or (candidates["preview"] is not None and len(preview) != 1):
            raise ComfyAdapterError("registry video output is missing or ambiguous")
        return final[0], (None if candidates["preview"] in (None, candidates["final"]) else preview[0])

    @staticmethod
    def _first_video_output(prompt_id: str, history: Mapping[str, Any]) -> VideoOutputReference:
        try:
            references = VideoOutputReference.from_history(prompt_id, history)
        except Exception as exc:
            raise ComfyAdapterError("Comfy history did not contain a typed video output") from exc
        if not references:
            raise ComfyAdapterError("Comfy history did not contain a typed video output")
        return references[0]


__all__ = ["StudioWorker", "WorkerConfig"]

