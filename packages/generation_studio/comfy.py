"""Dependency-injected ComfyUI adapter and deterministic fake."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import inspect
import json
import math
import os
import re
import secrets
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
import yaml

from .domain import ExecutionManifest, utc_now
from .security import reject_secret_or_path



def comfy_combo_values(spec: Any) -> tuple[str, ...]:
    """Extract exact string choices from a Comfy combo spec.

    Comfy usually encodes a combo as ``[[...choices...], metadata]``;
    a few compatible nodes expose a bare list of strings instead.
    Type markers such as ``INT``/``STRING`` are not enum values.
    """

    if not isinstance(spec, (list, tuple)) or not spec:
        return ()
    candidate = spec[0]
    explicit_choices = True
    if isinstance(candidate, (list, tuple, set)):
        values = candidate
    elif (
        isinstance(candidate, str)
        and candidate.upper() == "COMBO"
        and len(spec) > 1
        and isinstance(spec[1], Mapping)
    ):
        # New-style Comfy schemas encode a combo as
        # ``["COMBO", {"options": [...]}]``.  Keep the metadata
        # bounded to the options list; arbitrary metadata must never
        # become an enum value or model path.
        values = spec[1].get("options")
        if not isinstance(values, (list, tuple, set)):
            return ()
    elif all(isinstance(item, str) for item in spec):
        values = spec
        explicit_choices = False
    else:
        return ()
    markers = {"MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "MASK", "INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
    result = {
        str(item)
        for item in values
        if isinstance(item, str) and item and (explicit_choices or item.upper() not in markers)
    }
    return tuple(sorted(result))


_COMFY_DIAGNOSTIC_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,95}$")
_COMFY_DIAGNOSTIC_STAGES = frozenset(
    {
        "manifest",
        "registry",
        "bind",
        "submit",
        "poll",
        "output",
        "request",
    }
)
_COMFY_SAFE_DIAGNOSTIC_REASONS = frozenset(
    {"adapter_error", "node_error", "prompt_rejected", "http_status", "invalid_response", "transport_error"}
)
_COMFY_ERROR_TYPE_ALLOWLIST = frozenset(
    {
        "custom_node_error",
        "execution_error",
        "exception",
        "invalid_prompt",
        "invalid_workflow",
        "missing_input",
        "node_errors",
        "prompt_no_outputs",
        "prompt_outputs_failed",
        "required_input_missing",
        "return_type_mismatch",
        "type_error",
        "validation_error",
        "value_not_in_list",
    }
)


def _safe_comfy_diagnostic_token(value: Any, *, fallback: str, maximum: int = 96) -> str:
    """Keep only bounded protocol identifiers in a Comfy diagnostic."""

    if isinstance(value, str):
        candidate = value.strip()
        if len(candidate) <= maximum and _COMFY_DIAGNOSTIC_TOKEN.fullmatch(candidate):
            return candidate
    return fallback


@dataclass(frozen=True)
class ComfyErrorDiagnostic:
    """Secret-free, bounded facts about one Comfy adapter failure.

    Comfy's rejection body is inspected only while the HTTP response is in
    memory.  This DTO intentionally contains protocol identifiers only; raw
    messages, details, input values, URLs, paths, and prompt graphs never
    cross the adapter boundary.
    """

    stage: str
    code: str
    error_class: str
    http_status: int | None = None
    node_class: str | None = None
    requestor_run_id: str | None = None
    sanitized_reason: str = "adapter_error"

    def __post_init__(self) -> None:
        if self.stage not in _COMFY_DIAGNOSTIC_STAGES:
            raise ValueError("invalid Comfy diagnostic stage")
        for field_name in ("code", "error_class"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value or len(value) > 160:
                raise ValueError("invalid Comfy diagnostic field")
            if _COMFY_DIAGNOSTIC_TOKEN.fullmatch(value) is None:
                raise ValueError("invalid Comfy diagnostic token")
        if self.sanitized_reason not in _COMFY_SAFE_DIAGNOSTIC_REASONS:
            raise ValueError("invalid Comfy diagnostic reason")
        if self.node_class is not None and _COMFY_DIAGNOSTIC_TOKEN.fullmatch(self.node_class) is None:
            raise ValueError("invalid Comfy diagnostic node class")
        if self.requestor_run_id is not None and _COMFY_DIAGNOSTIC_TOKEN.fullmatch(self.requestor_run_id) is None:
            raise ValueError("invalid Comfy diagnostic requestor run ID")
        if self.http_status is not None and (
            isinstance(self.http_status, bool)
            or not isinstance(self.http_status, int)
            or not 100 <= self.http_status <= 599
        ):
            raise ValueError("invalid Comfy diagnostic HTTP status")

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "code": self.code,
            "error_class": self.error_class,
            "http_status": self.http_status,
            "node_class": self.node_class,
            "requestor_run_id": self.requestor_run_id,
            "sanitized_reason": self.sanitized_reason,
        }


class ComfyAdapterError(Exception):
    """Adapter/network/protocol failure."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        transport_kind: str | None = None,
        code: str | None = None,
        diagnostic: ComfyErrorDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        # Retry classification is server-owned and opt-in.  Protocol,
        # validation, node, and malformed-response failures remain terminal
        # unless an adapter explicitly marks a transport failure retryable.
        self.retryable = bool(retryable)
        self.status_code = status_code
        self.transport_kind = transport_kind
        if code is not None:
            self.code = code
        self.diagnostic = diagnostic

    def with_context(
        self,
        *,
        stage: str,
        requestor_run_id: str | None = None,
    ) -> ComfyAdapterError:
        """Fill missing diagnostic context without retaining exception text."""

        safe_stage = stage if stage in _COMFY_DIAGNOSTIC_STAGES else "request"
        safe_requestor = (
            _safe_comfy_diagnostic_token(requestor_run_id, fallback="")
            if requestor_run_id and _COMFY_DIAGNOSTIC_TOKEN.fullmatch(requestor_run_id)
            else None
        )
        safe_status = (
            self.status_code
            if isinstance(self.status_code, int) and not isinstance(self.status_code, bool) and 100 <= self.status_code <= 599
            else None
        )
        current = self.diagnostic
        if current is None:
            self.diagnostic = ComfyErrorDiagnostic(
                stage=safe_stage,
                code=_safe_comfy_diagnostic_token(getattr(self, "code", None), fallback="comfy_adapter_error"),
                error_class=_safe_comfy_diagnostic_token(type(self).__name__, fallback="ComfyAdapterError"),
                http_status=safe_status,
                requestor_run_id=safe_requestor,
                sanitized_reason="adapter_error",
            )
            return self
        if current.stage != safe_stage or (
            current.requestor_run_id is None and requestor_run_id
        ):
            self.diagnostic = ComfyErrorDiagnostic(
                stage=safe_stage,
                code=current.code,
                error_class=current.error_class,
                http_status=current.http_status,
                node_class=current.node_class,
                requestor_run_id=current.requestor_run_id or safe_requestor,
                sanitized_reason=current.sanitized_reason,
            )
        return self


@dataclass(frozen=True)
class MMH3UpscaleAttestation:
    """Server-owned evidence for enabling the certified MMH3 profile.

    Object-info only proves that a node schema is present.  A production
    profile also needs the exact ComfyUI core/custom-node revisions, the exact
    learned-model digest, and an explicit operator quality acceptance marker
    bound to the profile ID.
    The model path is deliberately not represented here, so this object can be
    attached to capabilities without leaking filesystem information.
    """

    node_git_commit: str | None = None
    comfy_core_git_commit: str | None = None
    model_sha256: str | None = None
    model_size: int | None = None
    quality_certified: bool = False
    quality_profile: str | None = None

    @property
    def exact_assets(self) -> bool:
        return (
            isinstance(self.node_git_commit, str)
            and self.node_git_commit.casefold() == MMH3_UPSCALE_NODE_GIT_COMMIT
            and isinstance(self.comfy_core_git_commit, str)
            and self.comfy_core_git_commit.casefold() == MMH3_COMFY_CORE_GIT_COMMIT
            and isinstance(self.model_sha256, str)
            and self.model_sha256.casefold() == MMH3_UPSCALE_MODEL_SHA256
            and isinstance(self.model_size, int)
            and not isinstance(self.model_size, bool)
            and self.model_size == MMH3_UPSCALE_MODEL_SIZE
        )

    @property
    def certified(self) -> bool:
        return (
            self.exact_assets
            and self.quality_certified is True
            and self.quality_profile == MMH3_UPSCALE_CERTIFIED_PROFILE
        )


@dataclass(frozen=True)
class ComfyModelPatchAttestation:
    """Server-only immutable facts about one live ModelPatchLoader winner."""

    model_patch_name: str
    sha256: str
    cond_in_channels: int | None
    inpaint_masked_input: bool | None


@dataclass(frozen=True)
class ComfyCapabilities:
    server_version: str
    object_info_hash: str
    node_classes: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    available: bool = True
    node_inputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Canonical combo/enumeration values from Comfy's /object_info.  The
    # outer key is the node class and the inner key is the input name; values
    # are the exact provider strings accepted for that input.
    node_input_enums: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)
    # Populated by the server-owned adapter capability cache.  It is never
    # accepted from an HTTP request and is intentionally absent from public
    # capability projections.
    mmh3_attestation: MMH3UpscaleAttestation | None = None
    # Read-only versions returned by Comfy's /system_stats.  These fields are
    # deliberately server-side facts; callers must not accept their values
    # from a browser request or infer them from /object_info alone.
    frontend_version: str | None = None
    frontend_required_version: str | None = None
    workflow_templates_version: str | None = None
    workflow_templates_required_version: str | None = None
    runtime_metadata_source: str | None = None
    runtime_metadata_hash: str | None = None


# MMH3 capability evidence is intentionally kept server-side.  The browser
# can request only the typed ``enabled`` intent; it must never choose this
# model filename or any of the fixed profile's parameters.
MMH3_UPSCALE_MODEL_NAME = "minimax_h3_latent_upscaler_3d_fp16.safetensors"
# The certified profile is deliberately blocked until both immutable assets
# and the runtime visual-quality acceptance marker are present.  These values
# are operator-side constants, not client-selectable request fields.
MMH3_UPSCALE_NODE_GIT_COMMIT = "713edcbdf1f26dcc4d2ae09db04ba031d0c38c17"
MMH3_COMFY_CORE_GIT_COMMIT = "2a68ce33b4c9ea6ee4283e618a74560cefb32694"
MMH3_UPSCALE_MODEL_SHA256 = "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2"
# Short aliases keep the server-side evidence vocabulary explicit for callers
# that refer to the pinned node revision/model digest directly.
MMH3_UPSCALE_NODE_COMMIT = MMH3_UPSCALE_NODE_GIT_COMMIT
MMH3_UPSCALE_MODEL_HASH = MMH3_UPSCALE_MODEL_SHA256
MMH3_UPSCALE_MODEL_SIZE = 690_592_672
MMH3_UPSCALE_CERTIFIED_ENV = "GENERATION_STUDIO_MMH3_UPSCALE_PROFILE_CERTIFIED"
MMH3_UPSCALE_CERTIFIED_PROFILE = "mmh3_2x_whole_frame_v2"
MMH3_UPSCALE_NODE_ROOT_ENV = "GENERATION_STUDIO_MMH3_NODE_ROOT"
MMH3_UPSCALE_MODEL_PATH_ENV = "GENERATION_STUDIO_MMH3_MODEL_PATH"
MMH3_UPSCALE_MODEL_ROOT_ENV = "GENERATION_STUDIO_MMH3_MODEL_ROOT"
MMH3_UPSCALE_REQUIRED_INPUTS: Mapping[str, frozenset[str]] = {
    "MMH3UltimateUpscale": frozenset({
        "model",
        "conditioning",
        "latent",
        "noise",
        "sampler",
        "sigmas",
        "cfg",
        "latent_upscale_param",
        "temporal_split_param",
        "spatial_split_param",
    }),
    "MMH3LatentUpscaleWithModelParams": frozenset({
        "model_name",
        "width",
        "height",
        "device",
        "precision",
    }),
    "MMH3TemporalSplitParams": frozenset({
        "chunk_length",
        "temporal_overlap",
        "anchor_strength",
    }),
    "MMH3SpatialSplitParams": frozenset({
        "tile_width",
        "tile_height",
        "spatial_w_overlap",
        "spatial_h_overlap",
        "fade_width",
        "fade_height",
        "min_tile_size",
        "overlap_mode",
        "overlap_blend",
    }),
}


@dataclass(frozen=True)
class ComfyLoraOption:
    """One LoRA enum value exposed by the connected ComfyUI instance.

    ``adapter_id`` is deterministic and opaque so the browser never needs to
    send a provider path.  ``label`` is the exact relative enum value from
    ComfyUI and is only used for display/server-side resolution.
    """

    adapter_id: str
    label: str


@dataclass(frozen=True)
class ComfyUnetOption:
    """One UNETLoader enum value exposed by the connected ComfyUI instance.

    ``model_id`` is deterministic and opaque so the browser never needs to
    send a provider path.  ``label`` is the exact relative enum value from
    ComfyUI and is only used for display/server-side resolution.
    """

    model_id: str
    label: str


@dataclass(frozen=True)
class ComfyCheckpointOption:
    """One ``CheckpointLoaderSimple.ckpt_name`` value from live ComfyUI.

    ``model_id`` is a deterministic opaque catalog ID. ``label`` is a
    basename-only display label; the relative provider enum is retained only
    in the server-side resolver and is never returned to the browser.
    """

    model_id: str
    label: str

    @property
    def checkpoint_id(self) -> str:
        """Compatibility alias used by older catalog callers."""

        return self.model_id

    @property
    def id(self) -> str:
        return self.model_id


@dataclass(frozen=True)
class ComfySamplerOption:
    """Opaque projection of one live ``KSampler.sampler_name`` option."""

    option_id: str
    label: str

    @property
    def value(self) -> str:
        return self.label

    @property
    def sampler_id(self) -> str:
        return self.option_id

    @property
    def name(self) -> str:
        return self.label


@dataclass(frozen=True)
class ComfySchedulerOption:
    """Opaque projection of one live ``KSampler.scheduler`` option."""

    option_id: str
    label: str

    @property
    def value(self) -> str:
        return self.label

    @property
    def scheduler_id(self) -> str:
        return self.option_id

    @property
    def name(self) -> str:
        return self.label


_COMFY_ENUM_MAX_LENGTH = 256
_LORA_NAME_MAX_LENGTH = _COMFY_ENUM_MAX_LENGTH


def _normalize_comfy_relative_enum(value: Any) -> str | None:
    """Canonicalize a Comfy relative enum to POSIX slashes, then reject unsafe values.

    Windows live enums may use ``custom\\foo.safetensors``.  The canonical form
    is ``custom/foo.safetensors``.  Absolute, drive, UNC, traversal, empty,
    and current-dir segments stay rejected.
    """

    if not isinstance(value, str) or not value or len(value) > _COMFY_ENUM_MAX_LENGTH or "\x00" in value:
        return None
    if value.startswith(("//", "\\\\")) or re.match(r"^[A-Za-z]:", value) or value.startswith(("/", "\\")):
        return None
    canonical = value.replace("\\", "/")
    if canonical.startswith("/") or re.match(r"^[A-Za-z]:", canonical) or "\\" in canonical:
        return None
    if any(part in {"", ".", ".."} for part in canonical.split("/")):
        return None
    return canonical


def _safe_comfy_enum(value: Any) -> str | None:
    """Accept only safe relative Comfy model enum values."""

    return _normalize_comfy_relative_enum(value)


def _comfy_enum_contains(values: Any, expected: str) -> bool:
    """Return whether an object-info enum contains one safe exact value."""

    expected_safe = _safe_comfy_enum(expected)
    if expected_safe is None:
        return False
    if isinstance(values, str):
        values = (values,)
    try:
        iterator = iter(values)
    except TypeError:
        return False
    return any(_safe_comfy_enum(value) == expected_safe for value in iterator)


def comfy_h3_ultimate_upscale_available(capabilities: ComfyCapabilities) -> bool:
    """Check the complete MMH3 learned-upscale runtime contract.

    A class-name-only check is intentionally insufficient: Comfy's
    ``/object_info`` schema can expose a stale or incompatible custom node.
    Every required input is checked against the live node schema, and the
    learned model is accepted only when the exact safe ``model_name`` enum is
    present.  Any malformed or unavailable inventory fails closed.
    """

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        return False
    if not isinstance(capabilities.node_classes, (tuple, list, set, frozenset)):
        return False
    if not isinstance(capabilities.node_inputs, Mapping) or not isinstance(capabilities.node_input_enums, Mapping):
        return False
    classes = {str(value) for value in capabilities.node_classes}
    for class_name, expected_inputs in MMH3_UPSCALE_REQUIRED_INPUTS.items():
        if class_name not in classes:
            return False
        actual_inputs = capabilities.node_inputs.get(class_name)
        if actual_inputs is None:
            return False
        if isinstance(actual_inputs, (str, bytes)):
            return False
        try:
            actual_input_names = {str(value) for value in actual_inputs}
        except TypeError:
            return False
        if not expected_inputs.issubset(actual_input_names):
            return False

    model_inputs = capabilities.node_input_enums.get("MMH3LatentUpscaleWithModelParams", {})
    if not isinstance(model_inputs, Mapping):
        return False
    return _comfy_enum_contains(model_inputs.get("model_name"), MMH3_UPSCALE_MODEL_NAME)


def _sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Hash one MMH3 model with bounded memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


_MMH3_MODEL_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_MMH3_MODEL_HASH_CACHE_LOCK = threading.Lock()


def _cached_mmh3_model_sha256(path: Path, *, hash_reader: Callable[..., Any] | None = None) -> str:
    """Hash once per immutable ``(path, size, mtime_ns)`` identity.

    The 690 MB model must not be re-read for every queue request.  A replaced
    file gets a different cache key and is re-attested; a mutation during the
    read is rejected instead of being cached as valid evidence.
    """

    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    with _MMH3_MODEL_HASH_CACHE_LOCK:
        cached = _MMH3_MODEL_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    reader = hash_reader or _sha256_file
    try:
        value = reader(path)
    except TypeError:
        with path.open("rb") as handle:
            value = reader(handle)
    if inspect.isawaitable(value):
        raise TypeError("MMH3 model hash reader must be synchronous")
    digest = str(value).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("MMH3 model hash reader returned an invalid digest")
    after = path.stat()
    after_key = (str(path.resolve()), int(after.st_size), int(after.st_mtime_ns))
    if after_key != key:
        raise OSError("MMH3 model changed during hash")
    with _MMH3_MODEL_HASH_CACHE_LOCK:
        _MMH3_MODEL_HASH_CACHE[key] = digest
    return digest


def _resolve_mmh3_node_root(environ: Mapping[str, str] | None = None) -> Path | None:
    """Resolve the pinned MMH3 custom-node checkout without exposing its path."""

    env = os.environ if environ is None else environ
    discovered: Path | None = None
    for name in _H3_COMFY_ROOT_ENVS:
        raw = str(env.get(name) or "").strip()
        if not raw:
            continue
        root = _existing_directory(raw)
        if root is None:
            continue
        ui = _resolve_comfy_ui_dir(root)
        if ui is None:
            continue
        candidate = ui / "custom_nodes" / "Comfyui-MMH3-UltimateUpscale"
        if candidate.is_dir():
            discovered = candidate.resolve()
            break
    explicit = str(env.get(MMH3_UPSCALE_NODE_ROOT_ENV) or "").strip()
    if explicit:
        override = _existing_directory(explicit)
        # An override is accepted only when it is the same checkout ComfyUI
        # would load; a separately hashed copy must not certify another node.
        return override if override is not None and discovered == override else None
    return discovered


def _resolve_mmh3_core_root(environ: Mapping[str, str] | None = None) -> Path | None:
    """Resolve the ComfyUI checkout whose ``folder_paths`` loads MMH3."""

    env = os.environ if environ is None else environ
    for name in _H3_COMFY_ROOT_ENVS:
        raw = str(env.get(name) or "").strip()
        if not raw:
            continue
        root = _existing_directory(raw)
        if root is None:
            continue
        ui = _resolve_comfy_ui_dir(root)
        if ui is not None:
            return ui
    return None


def _resolve_mmh3_model_path(environ: Mapping[str, str] | None = None) -> Path | None:
    """Resolve the server-owned latent-upscale model from Comfy mappings."""

    env = os.environ if environ is None else environ
    candidate_roots: list[Path] = []
    explicit_root = str(env.get(MMH3_UPSCALE_MODEL_ROOT_ENV) or "").strip()
    for name in _H3_COMFY_ROOT_ENVS:
        raw = str(env.get(name) or "").strip()
        if not raw:
            continue
        comfy_root = _existing_directory(raw)
        if comfy_root is None:
            continue
        ui = _resolve_comfy_ui_dir(comfy_root)
        if ui is not None:
            # ``folder_paths`` starts with the portable default, then applies
            # every extra-model section in YAML order; ``is_default: true``
            # prepends that section.  Mirror that order so the hash target is
            # the same file MMH3's ``folder_paths.get_full_path`` can win.
            _add_comfy_folder_path(
                candidate_roots,
                ui / "models" / "latent_upscale_models",
                is_default=False,
            )
        yaml_path = _known_extra_model_paths_file(comfy_root)
        if yaml_path is None:
            continue
        text = _read_extra_model_paths_text(yaml_path)
        if text is None:
            continue
        yaml_dir = yaml_path.parent
        sections = _parse_extra_model_path_sections(text)
        if sections is None:
            return None
        for section in sections:
            folders = section.get("folders") if isinstance(section.get("folders"), Mapping) else {}
            raw_values = folders.get("latent_upscale_models", ())
            base_path = str(section.get("base_path") or "")
            for raw_value in raw_values if isinstance(raw_values, (list, tuple)) else ():
                resolved = _expand_extra_model_path(str(raw_value), base_path=base_path, yaml_dir=yaml_dir)
                if resolved is not None:
                    _add_comfy_folder_path(
                        candidate_roots,
                        resolved,
                        is_default=bool(section.get("is_default")),
                    )

    discovered: Path | None = None
    seen: set[str] = set()
    for root in candidate_roots:
        try:
            resolved_root = root.resolve()
            key = str(resolved_root).casefold()
            if key in seen or not resolved_root.is_dir():
                continue
            seen.add(key)
            candidate = resolved_root / MMH3_UPSCALE_MODEL_NAME
            if candidate.is_file():
                discovered = candidate.resolve()
                break
        except OSError:
            continue
    explicit_path = str(env.get(MMH3_UPSCALE_MODEL_PATH_ENV) or "").strip()
    explicit_candidate: Path | None = None
    if explicit_path:
        try:
            path = Path(os.path.expandvars(os.path.expanduser(explicit_path)))
            explicit_candidate = path.resolve() if path.is_file() else None
        except OSError:
            explicit_candidate = None
    if explicit_root:
        root = _existing_directory(explicit_root)
        if root is not None:
            candidate = (root / MMH3_UPSCALE_MODEL_NAME).resolve()
            if candidate.is_file() and discovered != candidate:
                return None
    if explicit_path:
        return explicit_candidate if explicit_candidate is not None and explicit_candidate == discovered else None
    return discovered


def _read_mmh3_git_commit(root: Path | None) -> str | None:
    if root is None:
        return None
    try:
        clean = subprocess.run(
            ["git", "-C", str(root), "diff-index", "--quiet", "HEAD", "--"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if clean.returncode != 0:
            return None
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = (completed.stdout or "").strip().lower()
    return value if completed.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value) else None


class MMH3CertificationCache:
    """Bounded capability cache for startup/controlled MMH3 attestation."""

    def __init__(
        self,
        *,
        environ: Mapping[str, str] | None = None,
        ttl_seconds: float = 300.0,
        node_root: Path | None = None,
        model_path: Path | None = None,
        hash_reader: Callable[..., Any] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("MMH3 certification cache TTL must be positive")
        self._environ = environ
        self._ttl_seconds = float(ttl_seconds)
        self._node_root = node_root
        self._model_path = model_path
        self._hash_reader = hash_reader
        self._snapshot: MMH3UpscaleAttestation | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def snapshot(self) -> MMH3UpscaleAttestation:
        now = time.monotonic()
        with self._lock:
            if self._snapshot is not None and now < self._expires_at:
                return self._snapshot
            environ = self._environ
            node_root = self._node_root or _resolve_mmh3_node_root(environ)
            model_path = self._model_path or _resolve_mmh3_model_path(environ)
            commit = _read_mmh3_git_commit(node_root)
            core_commit = _read_mmh3_git_commit(_resolve_mmh3_core_root(environ))
            model_sha: str | None = None
            model_size: int | None = None
            if model_path is not None:
                try:
                    stat = model_path.stat()
                    model_size = int(stat.st_size)
                    model_sha = _cached_mmh3_model_sha256(model_path, hash_reader=self._hash_reader)
                except (OSError, TypeError, ValueError):
                    model_sha = None
                    model_size = None
            marker_env = os.environ if environ is None else environ
            marker_value = str(marker_env.get(MMH3_UPSCALE_CERTIFIED_ENV) or "").strip()
            quality_profile = (
                marker_value
                if marker_value == MMH3_UPSCALE_CERTIFIED_PROFILE
                else None
            )
            self._snapshot = MMH3UpscaleAttestation(
                node_git_commit=commit,
                comfy_core_git_commit=core_commit,
                model_sha256=model_sha,
                model_size=model_size,
                quality_certified=quality_profile is not None,
                quality_profile=quality_profile,
            )
            self._expires_at = now + self._ttl_seconds
            return self._snapshot


def comfy_h3_ultimate_upscale_certified(capabilities: ComfyCapabilities) -> bool:
    """Require schema, exact assets, and explicit quality certification."""

    if not comfy_h3_ultimate_upscale_available(capabilities):
        return False
    attestation = capabilities.mmh3_attestation
    return isinstance(attestation, MMH3UpscaleAttestation) and attestation.certified


def _safe_lora_enum(value: Any) -> str | None:
    """Accept only safe relative Comfy LoRA enum values."""

    return _safe_comfy_enum(value)


def comfy_lora_adapter_id(lora_name: str) -> str:
    """Map one provider enum value to a stable, non-path browser ID."""

    safe = _safe_lora_enum(lora_name)
    if safe is None:
        raise ValueError("invalid Comfy LoRA enum value")
    digest = hashlib.sha256(f"comfy-lora:{safe}".encode("utf-8")).hexdigest()[:32]
    return f"wad_{digest}"


_H3_AGE_SLIDER_FILENAME = "MM-H3 - Age Slider v4.safetensors"

# These distilled adapters require their own verified six-forward graph.  They
# must not be exposed through the generic H3/image LoRA injection path, which
# retains the selected workflow's unrelated scheduler and conditioning.
_PIKA_H3_FLEX_LORA_FILENAMES = frozenset({
    "pika_h3_flex_ref2va_v1_bf16.safetensors",
    "pika_h3_flex_fl2va_v1_bf16.safetensors",
})


def _is_pika_h3_flex_lora(value: str) -> bool:
    return value.replace("\\", "/").rsplit("/", 1)[-1].casefold() in _PIKA_H3_FLEX_LORA_FILENAMES


@dataclass(frozen=True)
class ComfyH3LoraCandidate:
    """配布元の未確認事項とファイル可用性。作者推奨presetとは別の表示情報。"""

    adapter_id: str
    label: str
    availability: str
    compatibility_status: str = "unverified"
    publisher_strength: float | None = None
    default_strength: float = 1.0
    default_strength_source: str = "application_default"
    variant_note: str = "FL2VA/Ref2VA and full/pruned compatibility unverified"


def _is_h3_age_slider(value: str) -> bool:
    return value.replace("\\", "/").rsplit("/", 1)[-1] == _H3_AGE_SLIDER_FILENAME


def _comfy_lora_inventory_options(capabilities: ComfyCapabilities) -> tuple[ComfyLoraOption, ...]:
    """Project the live ``LoraLoaderModelOnly`` enum into UI-safe options."""

    values = capabilities.node_input_enums.get("LoraLoaderModelOnly", {}).get("lora_name", ())
    options: list[ComfyLoraOption] = []
    for raw in values:
        safe = _safe_lora_enum(raw)
        if safe is None:
            continue
        options.append(ComfyLoraOption(comfy_lora_adapter_id(safe), safe))
    return tuple(sorted(options, key=lambda item: item.label.casefold()))


def comfy_lora_options(capabilities: ComfyCapabilities) -> tuple[ComfyLoraOption, ...]:
    """画像用候補。明示H3 LoRAをAnima/SDXLへ誤適用しない。"""
    from .anima_reference import V2_FILENAME
    from .anima_role_ref_kv import ROLE_REF_KV_VARIANTS
    from .snapref import ADAPTERS
    reference_names = {item[0] for item in ADAPTERS.values()} | {V2_FILENAME, *ROLE_REF_KV_VARIANTS.values()}
    return tuple(item for item in _comfy_lora_inventory_options(capabilities)
                 if not _is_h3_age_slider(item.label)
                 and not _is_pika_h3_flex_lora(item.label)
                 and item.label.replace("\\", "/").rsplit("/", 1)[-1] not in reference_names)


def comfy_lora_name_for_adapter(adapter_id: str, capabilities: ComfyCapabilities) -> str | None:
    """Resolve an opaque adapter ID against the *latest* live enum."""

    return next((item.label for item in comfy_lora_options(capabilities) if item.adapter_id == adapter_id), None)


def comfy_unet_model_id(unet_name: str) -> str:
    """Map one UNETLoader enum value to a stable, non-path browser ID."""

    safe = _safe_comfy_enum(unet_name)
    if safe is None:
        raise ValueError("invalid Comfy UNET enum value")
    digest = hashlib.sha256(f"comfy-unet:{safe}".encode("utf-8")).hexdigest()[:32]
    return f"gmd_{digest}"


def comfy_unet_options(capabilities: ComfyCapabilities) -> tuple[ComfyUnetOption, ...]:
    """Project the live ``UNETLoader.unet_name`` enum into UI-safe options."""

    values = capabilities.node_input_enums.get("UNETLoader", {}).get("unet_name", ())
    options: list[ComfyUnetOption] = []
    for raw in values:
        safe = _safe_comfy_enum(raw)
        if safe is None:
            continue
        options.append(ComfyUnetOption(comfy_unet_model_id(safe), safe))
    return tuple(sorted(options, key=lambda item: item.label.casefold()))


def comfy_unet_name_for_model(model_id: str, capabilities: ComfyCapabilities) -> str | None:
    """Resolve an opaque generation-model ID against the *latest* live enum."""

    return next((item.label for item in comfy_unet_options(capabilities) if item.model_id == model_id), None)


def comfy_checkpoint_model_id(checkpoint_name: str) -> str:
    """Map one live checkpoint enum to a deterministic opaque model ID.

    The full canonical relative enum is hashed, rather than exposed.  This
    means two checkpoints with the same basename remain distinct while the
    browser cannot reconstruct a Comfy path from the ID.
    """

    safe = _safe_comfy_enum(checkpoint_name)
    if safe is None:
        raise ValueError("invalid Comfy checkpoint enum value")
    digest = hashlib.sha256(f"comfy-checkpoint:{safe}".encode("utf-8")).hexdigest()[:32]
    return f"imd_{digest}"


# A few callers used the shorter name while the catalog contract was being
# introduced. Keep aliases deterministic and server-only; no second mapping
# is maintained.
comfy_checkpoint_id = comfy_checkpoint_model_id
comfy_checkpoint_opaque_id = comfy_checkpoint_model_id


def _comfy_enum_values(
    capabilities: ComfyCapabilities,
    class_name: str,
    input_name: str,
) -> tuple[str, ...]:
    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        return ()
    enums = capabilities.node_input_enums
    if not isinstance(enums, Mapping):
        return ()
    fields = enums.get(class_name, {})
    if not isinstance(fields, Mapping):
        return ()
    values = fields.get(input_name, ())
    if isinstance(values, str) or not isinstance(values, (tuple, list, set, frozenset)):
        return ()
    safe_values = {_safe_comfy_enum(value) for value in values}
    return tuple(sorted((value for value in safe_values if value is not None), key=str.casefold))


def _basename_label(value: str) -> str:
    # ``_safe_comfy_enum`` has already rejected absolute/traversal values.
    # Replace backslashes defensively in case this helper is called directly.
    basename = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    return basename[:_COMFY_ENUM_MAX_LENGTH]


def comfy_checkpoint_options(capabilities: ComfyCapabilities) -> tuple[ComfyCheckpointOption, ...]:
    """Project the live ``CheckpointLoaderSimple.ckpt_name`` enum.

    Only safe relative enum values are considered. Labels intentionally use a
    basename; duplicate basenames receive a short opaque suffix so no folder
    path is leaked while the UI can still distinguish choices.
    """

    values = _comfy_enum_values(capabilities, "CheckpointLoaderSimple", "ckpt_name")
    if not values:
        return ()
    labels: dict[str, list[str]] = {}
    for value in values:
        labels.setdefault(_basename_label(value).casefold(), []).append(value)
    options: list[ComfyCheckpointOption] = []
    for value in values:
        model_id = comfy_checkpoint_model_id(value)
        label = _basename_label(value)
        if len(labels.get(label.casefold(), ())) > 1:
            label = f"{label} · {model_id[-8:]}"
        options.append(ComfyCheckpointOption(model_id=model_id, label=label))
    return tuple(sorted(options, key=lambda item: (item.label.casefold(), item.model_id)))


def comfy_checkpoint_name_for_model(model_id: str, capabilities: ComfyCapabilities) -> str | None:
    """Resolve a public checkpoint ID against the latest live inventory.

    A disappeared checkpoint returns ``None``; callers must surface a typed
    ``model_missing`` issue and never silently select another checkpoint.
    """

    if not isinstance(model_id, str) or not model_id:
        return None
    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        return None
    # ``_comfy_enum_values`` intentionally normalizes Windows separators for
    # opaque IDs and display metadata.  The provider, however, validates the
    # exact enum string it returned (including ``\\`` on Windows), so resolve
    # the ID against the raw-but-safety-checked values and return that exact
    # spelling to the graph binder.
    node_input_enums = capabilities.node_input_enums
    if not isinstance(node_input_enums, Mapping):
        return None
    fields = node_input_enums.get("CheckpointLoaderSimple", {})
    if not isinstance(fields, Mapping):
        return None
    raw_values = fields.get("ckpt_name", ())
    if isinstance(raw_values, str) or not isinstance(raw_values, (tuple, list, set, frozenset)):
        return None
    for raw_value in raw_values:
        if _safe_comfy_enum(raw_value) is None:
            continue
        if comfy_checkpoint_model_id(str(raw_value)) == model_id:
            return str(raw_value)
    return None


def comfy_sampler_option_id(value: str) -> str:
    safe = _safe_comfy_enum(value)
    if safe is None:
        raise ValueError("invalid Comfy sampler enum value")
    digest = hashlib.sha256(f"comfy-sampler:{safe}".encode("utf-8")).hexdigest()[:24]
    return f"sam_{digest}"


def comfy_scheduler_option_id(value: str) -> str:
    safe = _safe_comfy_enum(value)
    if safe is None:
        raise ValueError("invalid Comfy scheduler enum value")
    digest = hashlib.sha256(f"comfy-scheduler:{safe}".encode("utf-8")).hexdigest()[:24]
    return f"sch_{digest}"


def comfy_sampler_options(capabilities: ComfyCapabilities) -> tuple[ComfySamplerOption, ...]:
    values = _comfy_enum_values(capabilities, "KSampler", "sampler_name")
    return tuple(ComfySamplerOption(comfy_sampler_option_id(value), value) for value in values)


def comfy_scheduler_options(capabilities: ComfyCapabilities) -> tuple[ComfySchedulerOption, ...]:
    values = _comfy_enum_values(capabilities, "KSampler", "scheduler")
    return tuple(ComfySchedulerOption(comfy_scheduler_option_id(value), value) for value in values)


def comfy_sampler_name_for_option(option_id: str, capabilities: ComfyCapabilities) -> str | None:
    return next((item.label for item in comfy_sampler_options(capabilities) if item.option_id == option_id), None)


def comfy_scheduler_name_for_option(option_id: str, capabilities: ComfyCapabilities) -> str | None:
    return next((item.label for item in comfy_scheduler_options(capabilities) if item.option_id == option_id), None)


_H3_DIFFUSION_ROOT_ENV = "GENERATION_STUDIO_H3_DIFFUSION_MODEL_ROOT"
_H3_LORA_ROOT_ENV = "GENERATION_STUDIO_H3_LORA_MODEL_ROOT"
_H3_COMFY_ROOT_ENVS = ("GENERATION_STUDIO_COMFY_ROOT", "COMFYUI_PORTABLE_ROOT")
_H3_EXTRA_MODEL_PATHS_NAMES = ("extra_model_paths.yaml",)
_H3_EXTRA_MODEL_PATHS_MAX_BYTES = 256 * 1024
_H3_YAML_SECTION = "minimax_h3"
_H3_MODEL_SUFFIXES = {".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}
_H3_DIFFUSION_YAML_KEYS = ("diffusion_models", "unet")
_H3_LORA_YAML_KEYS = ("loras",)


def _safe_h3_relative(value: Any) -> str | None:
    """Normalize a folder-relative name with the shared Comfy enum rules."""

    return _normalize_comfy_relative_enum(value)


def _existing_directory(value: str | Path) -> Path | None:
    try:
        path = Path(value)
        if not path.is_dir():
            return None
        return path.resolve()
    except OSError:
        return None


def _path_contained(path: Path, root: Path) -> bool:
    """True when ``path`` resolves inside ``root``. Follows symlink/junction."""

    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _known_extra_model_paths_file(comfy_root: Path) -> Path | None:
    """Return the known extra_model_paths.yaml under a configured Comfy root."""

    candidates = (
        comfy_root / "extra_model_paths.yaml",
        comfy_root / "ComfyUI" / "extra_model_paths.yaml",
    )
    for candidate in candidates:
        try:
            if candidate.is_file() and candidate.name in _H3_EXTRA_MODEL_PATHS_NAMES:
                return candidate
        except OSError:
            continue
    return None


def _read_extra_model_paths_text(yaml_path: Path) -> str | None:
    try:
        size = yaml_path.stat().st_size
        if size <= 0 or size > _H3_EXTRA_MODEL_PATHS_MAX_BYTES:
            return None
        return yaml_path.read_text(encoding="utf-8-sig")
    except OSError:
        return None


def _parse_extra_model_path_sections(text: str) -> list[dict[str, Any]] | None:
    """Comfyと同じYAML mappingを読み、不明な形は検索順ごとfail-closedにする。

    section名はH3以外も完全に読む。hyphen/引用付きのWAN sectionを無視すると、
    H3への所属誤認や、実Comfyと異なる同名ファイルwinnerが発生する。
    """

    try:
        document = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, RecursionError):
        return None
    if document is None:
        return []
    if not isinstance(document, dict):
        return None
    sections: list[dict[str, Any]] = []
    for name, config in document.items():
        if not isinstance(name, str):
            return None
        if config is None:
            continue
        if not isinstance(config, dict):
            return None
        base_path = config.get("base_path", "")
        is_default = config.get("is_default", False)
        if not isinstance(base_path, str) or not isinstance(is_default, bool):
            return None
        folders: dict[str, list[str]] = {}
        for key, value in config.items():
            if key in {"base_path", "is_default"}:
                continue
            if not isinstance(key, str) or not isinstance(value, str):
                return None
            folders[key] = [line.strip() for line in value.splitlines() if line.strip()]
        sections.append({"name": name, "is_default": is_default, "base_path": base_path, "folders": folders})
    return sections


def _expand_extra_model_path(raw: str, *, base_path: str, yaml_dir: Path) -> Path | None:
    text = os.path.expandvars(os.path.expanduser(str(raw or "").strip()))
    if not text:
        return None
    if base_path:
        base = os.path.expandvars(os.path.expanduser(base_path.strip()))
        if not os.path.isabs(base):
            base = os.path.abspath(str(yaml_dir / base))
        joined = os.path.normpath(os.path.join(base, text))
    elif os.path.isabs(text):
        joined = os.path.normpath(text)
    else:
        joined = os.path.normpath(str(yaml_dir / text))
    try:
        return Path(joined)
    except OSError:
        return None


def _add_comfy_folder_path(paths: list[Path], new_path: Path, *, is_default: bool) -> None:
    """Mirror ``folder_paths.add_model_folder_path`` membership and order."""

    key = os.path.normpath(str(new_path))
    existing = [os.path.normpath(str(item)) for item in paths]
    if key in existing:
        if is_default and existing[0] != key:
            paths.pop(existing.index(key))
            paths.insert(0, Path(key))
        return
    if is_default:
        paths.insert(0, Path(key))
    else:
        paths.append(Path(key))


def _resolve_comfy_ui_dir(comfy_root: Path) -> Path | None:
    try:
        if (comfy_root / "folder_paths.py").is_file():
            return comfy_root.resolve()
        nested = comfy_root / "ComfyUI"
        if (nested / "folder_paths.py").is_file() or nested.is_dir():
            return nested.resolve()
    except OSError:
        return None
    return None


def _configured_comfy_models_dir(comfy_ui: Path, env: Mapping[str, str]) -> Path | None:
    """Use the launcher-owned --models-directory when explicitly configured."""
    raw = str(env.get("GENERATION_STUDIO_COMFY_MODELS_DIRECTORY") or "").strip()
    if not raw:
        return comfy_ui / "models"
    if not Path(raw).is_absolute():
        return None
    return _existing_directory(raw)


def reconstruct_diffusion_models_search_roots(*, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Rebuild Comfy ``diffusion_models`` search order without importing ComfyUI.

    Matches portable ``folder_paths`` defaults plus ``extra_model_paths.yaml``
    ``add_model_folder_path`` (``is_default`` prepends; otherwise append).
    ``unet`` is the same category as ``diffusion_models``.
    """

    env = os.environ if environ is None else environ
    comfy_root_raw = ""
    for name in _H3_COMFY_ROOT_ENVS:
        comfy_root_raw = str(env.get(name) or "").strip()
        if comfy_root_raw:
            break
    if not comfy_root_raw:
        return ()
    comfy_root = _existing_directory(comfy_root_raw)
    if comfy_root is None:
        return ()
    comfy_ui = _resolve_comfy_ui_dir(comfy_root)
    if comfy_ui is None:
        return ()
    models_dir = _configured_comfy_models_dir(comfy_ui, env)
    if models_dir is None:
        return ()
    paths: list[Path] = [models_dir / "unet", models_dir / "diffusion_models"]
    yaml_path = _known_extra_model_paths_file(comfy_root)
    if yaml_path is None:
        return tuple(paths)
    text = _read_extra_model_paths_text(yaml_path)
    if text is None:
        return ()
    try:
        yaml_dir = yaml_path.parent.resolve()
    except OSError:
        return ()
    sections = _parse_extra_model_path_sections(text)
    if sections is None:
        return ()
    for section in sections:
        is_default = bool(section.get("is_default"))
        base_path = str(section.get("base_path") or "")
        folders = section.get("folders") if isinstance(section.get("folders"), Mapping) else {}
        for key in folders:
            if str(key) not in _H3_DIFFUSION_YAML_KEYS:
                continue
            for raw in folders.get(key) or ():
                resolved = _expand_extra_model_path(str(raw), base_path=base_path, yaml_dir=yaml_dir)
                if resolved is None:
                    continue
                _add_comfy_folder_path(paths, resolved, is_default=is_default)
    return tuple(paths)


def _h3_roots_from_extra_model_paths(
    yaml_path: Path,
    *,
    folder_key: str = "diffusion_models",
) -> tuple[Path, ...]:
    """明示されたH3 section/categoryだけを設定順で解決する。"""

    text = _read_extra_model_paths_text(yaml_path)
    if text is None:
        return ()
    roots: list[Path] = []
    seen: set[str] = set()
    folder_keys = _H3_DIFFUSION_YAML_KEYS if folder_key == "diffusion_models" else (folder_key,)
    sections = _parse_extra_model_path_sections(text)
    if sections is None:
        return ()
    for section in sections:
        section_name = str(section.get("name") or "").strip().casefold()
        if section_name != _H3_YAML_SECTION and not section_name.endswith(f"_{_H3_YAML_SECTION}"):
            continue
        folders = section.get("folders") if isinstance(section.get("folders"), Mapping) else {}
        base_raw = str(section.get("base_path") or "").strip()
        if not base_raw:
            continue
        for key, items in folders.items():
            if key not in folder_keys:
                continue
            for item in items or ():
                # 末尾slashだけを正規化し、絶対path・traversalは従来どおり拒否する。
                relative_raw = str(item).strip().replace("\\", "/").rstrip("/")
                relative = _safe_h3_relative(relative_raw)
                if relative is None:
                    continue
                try:
                    yaml_dir = yaml_path.parent.resolve()
                    expanded = _expand_extra_model_path(relative, base_path=base_raw, yaml_dir=yaml_dir)
                    if expanded is None:
                        continue
                    base = Path(os.path.expandvars(os.path.expanduser(base_raw)))
                    if not base.is_absolute():
                        base = yaml_dir / base
                    root = expanded.resolve()
                    root.relative_to(base.resolve())
                    if not root.is_dir():
                        continue
                except (OSError, ValueError):
                    continue
                identity = os.path.normcase(str(root))
                if identity not in seen:
                    seen.add(identity)
                    roots.append(root)
    return tuple(roots)


def _resolve_h3_model_roots(
    folder_key: str, root_env: str, *, environ: Mapping[str, str] | None,
) -> tuple[Path, ...]:
    """単一環境変数overrideは排他的に維持し、不正時にYAMLへfallbackしない。"""
    env = os.environ if environ is None else environ
    explicit = str(env.get(root_env) or "").strip()
    if explicit:
        root = _existing_directory(explicit)
        return (root,) if root is not None else ()
    comfy_root_raw = ""
    for name in _H3_COMFY_ROOT_ENVS:
        comfy_root_raw = str(env.get(name) or "").strip()
        if comfy_root_raw:
            break
    if not comfy_root_raw:
        return ()
    comfy_root = _existing_directory(comfy_root_raw)
    if comfy_root is None:
        return ()
    yaml_path = _known_extra_model_paths_file(comfy_root)
    if yaml_path is None:
        return ()
    return _h3_roots_from_extra_model_paths(yaml_path, folder_key=folder_key)


def resolve_h3_diffusion_model_roots(*, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """H3専用diffusion root群。絶対pathはprocess外へ公開しない。"""

    return _resolve_h3_model_roots("diffusion_models", _H3_DIFFUSION_ROOT_ENV, environ=environ)


def resolve_h3_lora_model_roots(*, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """H3専用LoRA root群。汎用LoRA directoryへfallbackしない。"""

    return _resolve_h3_model_roots("loras", _H3_LORA_ROOT_ENV, environ=environ)


def resolve_h3_diffusion_model_root(*, environ: Mapping[str, str] | None = None) -> Path | None:
    """既存の単一root呼出しには設定順の先頭を返す互換API。"""

    return next(iter(resolve_h3_diffusion_model_roots(environ=environ)), None)


def resolve_h3_lora_model_root(*, environ: Mapping[str, str] | None = None) -> Path | None:
    """既存の単一root呼出しには設定順の先頭を返す互換API。"""

    return next(iter(resolve_h3_lora_model_roots(environ=environ)), None)


def reconstruct_lora_search_roots(*, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Rebuild Comfy's ``loras`` search order without importing ComfyUI.

    The built-in ``<ComfyUI>/models/loras`` root is followed by every
    ``loras`` mapping in ``extra_model_paths.yaml``.  As in Comfy's
    ``add_model_folder_path``, ``is_default: true`` prepends a mapping and
    other mappings append it.  This order is used only for server-side winner
    checks; absolute paths never leave this module's process boundary.
    """

    env = os.environ if environ is None else environ
    comfy_root_raw = ""
    for name in _H3_COMFY_ROOT_ENVS:
        comfy_root_raw = str(env.get(name) or "").strip()
        if comfy_root_raw:
            break
    if not comfy_root_raw:
        return ()
    comfy_root = _existing_directory(comfy_root_raw)
    if comfy_root is None:
        return ()
    comfy_ui = _resolve_comfy_ui_dir(comfy_root)
    if comfy_ui is None:
        return ()
    models_dir = _configured_comfy_models_dir(comfy_ui, env)
    if models_dir is None:
        return ()
    paths: list[Path] = [models_dir / "loras"]
    yaml_path = _known_extra_model_paths_file(comfy_root)
    if yaml_path is None:
        return tuple(paths)
    text = _read_extra_model_paths_text(yaml_path)
    if text is None:
        return ()
    try:
        yaml_dir = yaml_path.parent.resolve()
    except OSError:
        return ()
    sections = _parse_extra_model_path_sections(text)
    if sections is None:
        return ()
    for section in sections:
        is_default = bool(section.get("is_default"))
        base_path = str(section.get("base_path") or "")
        folders = section.get("folders") if isinstance(section.get("folders"), Mapping) else {}
        for key in _H3_LORA_YAML_KEYS:
            raw_values = folders.get(key) or ()
            if isinstance(raw_values, str):
                raw_values = (raw_values,)
            if not isinstance(raw_values, (list, tuple)):
                continue
            for raw in raw_values:
                # Search roots are provider-owned paths, not API values.  Do
                # not reject an absolute operator path here; the dedicated H3
                # resolver below performs the stricter ownership check.
                resolved = _expand_extra_model_path(str(raw), base_path=base_path, yaml_dir=yaml_dir)
                if resolved is None:
                    continue
                _add_comfy_folder_path(paths, resolved, is_default=is_default)
    return tuple(paths)


def reconstruct_vae_search_roots(*, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Comfy の標準 VAE root と extra_model_paths の優先順を再現する。"""
    env = os.environ if environ is None else environ
    raw = next((str(env.get(name) or "").strip() for name in _H3_COMFY_ROOT_ENVS if str(env.get(name) or "").strip()), "")
    root = _existing_directory(raw) if raw else None
    comfy_ui = _resolve_comfy_ui_dir(root) if root is not None else None
    if comfy_ui is None or root is None:
        return ()
    models_dir = _configured_comfy_models_dir(comfy_ui, env)
    if models_dir is None:
        return ()
    paths = [models_dir / "vae"]
    yaml_path = _known_extra_model_paths_file(root)
    if yaml_path is None:
        return tuple(paths)
    content = _read_extra_model_paths_text(yaml_path)
    if content is None:
        return ()
    sections = _parse_extra_model_path_sections(content)
    if sections is None:
        return ()
    try:
        yaml_dir = yaml_path.parent.resolve()
    except OSError:
        return ()
    for section in sections:
        folders = section.get("folders") if isinstance(section.get("folders"), Mapping) else {}
        for raw_path in folders.get("vae", ()):
            resolved = _expand_extra_model_path(str(raw_path), base_path=str(section.get("base_path") or ""), yaml_dir=yaml_dir)
            if resolved is None:
                return ()
            _add_comfy_folder_path(paths, resolved, is_default=bool(section.get("is_default")))
    return tuple(paths)


def resolve_comfy_diffusion_enum_file(
    unet_name: str,
    search_roots: Sequence[Path],
) -> Path | None:
    """Return the first existing file Comfy would load for ``unet_name``."""

    safe = _normalize_comfy_relative_enum(unet_name)
    if safe is None:
        return None
    parts = safe.split("/")
    for root in search_roots:
        try:
            candidate = Path(root).joinpath(*parts)
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def resolve_comfy_lora_enum_file(
    lora_name: str,
    search_roots: Sequence[Path],
) -> Path | None:
    """Return the first existing file Comfy would load for one LoRA enum."""

    # Comfy resolves model enums by the same relative-path walk for every
    # category.  Keep a dedicated symbol for callers/tests so a future
    # category-specific rule cannot accidentally weaken the H3 contract.
    return resolve_comfy_diffusion_enum_file(lora_name, search_roots)


def resolve_comfy_vae_enum_file(vae_name: str, search_roots: Sequence[Path]) -> Path | None:
    """登録済み VAE root の探索順で実際に選ばれるファイルを返す。"""
    return resolve_comfy_diffusion_enum_file(vae_name, search_roots)


def reconstruct_model_patch_search_roots(
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Rebuild Comfy's ``model_patches`` search order without importing ComfyUI."""

    env = os.environ if environ is None else environ

    comfy_root_raw = ""
    for name in _H3_COMFY_ROOT_ENVS:
        comfy_root_raw = str(env.get(name) or "").strip()
        if comfy_root_raw:
            break

    if not comfy_root_raw:
        return ()

    comfy_root = _existing_directory(comfy_root_raw)
    if comfy_root is None:
        return ()

    comfy_ui = _resolve_comfy_ui_dir(comfy_root)
    if comfy_ui is None:
        return ()

    models_dir = _configured_comfy_models_dir(comfy_ui, env)
    if models_dir is None:
        return ()
    paths: list[Path] = [models_dir / "model_patches"]

    yaml_path = _known_extra_model_paths_file(comfy_root)
    if yaml_path is None:
        return tuple(paths)

    yaml_text = _read_extra_model_paths_text(yaml_path)
    if yaml_text is None:
        return ()

    try:
        yaml_dir = yaml_path.parent.resolve()
    except OSError:
        return ()

    sections = _parse_extra_model_path_sections(yaml_text)
    if sections is None:
        return ()
    for section in sections:
        is_default = bool(section.get("is_default"))
        base_path = str(section.get("base_path") or "")
        folders = (
            section.get("folders")
            if isinstance(section.get("folders"), Mapping)
            else {}
        )

        raw_values = folders.get("model_patches", ())
        if isinstance(raw_values, str):
            raw_values = (raw_values,)
        if not isinstance(raw_values, (list, tuple)):
            continue

        for raw_value in raw_values:
            resolved = _expand_extra_model_path(
                str(raw_value),
                base_path=base_path,
                yaml_dir=yaml_dir,
            )
            if resolved is None:
                continue

            _add_comfy_folder_path(
                paths,
                resolved,
                is_default=is_default,
            )

    return tuple(paths)


def resolve_comfy_model_patch_enum_file(
    model_patch_name: str,
    search_roots: Sequence[Path],
) -> Path | None:
    """Resolve exactly as the existing relative enum walker does."""

    return resolve_comfy_diffusion_enum_file(
        model_patch_name,
        search_roots,
    )


def _read_safetensors_metadata(path: Path) -> Mapping[str, Any]:
    """Read only the bounded safetensors JSON header (without tensor payload)."""

    with path.open("rb") as handle:
        length_raw = handle.read(8)
        if len(length_raw) != 8:
            raise ValueError("invalid safetensors header")

        header_length = int.from_bytes(
            length_raw,
            byteorder="little",
            signed=False,
        )
        if header_length < 2 or header_length > 16 * 1024 * 1024:
            raise ValueError("invalid safetensors header length")

        header_raw = handle.read(header_length)
        if len(header_raw) != header_length:
            raise ValueError("truncated safetensors header")

    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, Mapping):
        raise ValueError("invalid safetensors metadata")

    metadata = header.get("__metadata__", {})
    return metadata if isinstance(metadata, Mapping) else {}


def _model_patch_metadata_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"[0-9]+", stripped):
            return int(stripped)
    return None


def _model_patch_metadata_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def _model_patch_metadata_value(
    metadata: Mapping[str, Any],
    key: str,
) -> Any | None:
    """Resolve namespaced LLLite metadata while retaining legacy keys.

    Current LLLite patch metadata is namespaced as ``lllite.<key>``.  Older
    files used the unprefixed key, so that spelling remains accepted when the
    namespaced value is absent.  If both spellings are present they must
    normalize to the same scalar value; otherwise the patch is untrusted.
    """

    namespaced_key = f"lllite.{key}"
    has_namespaced = namespaced_key in metadata
    has_legacy = key in metadata
    if not has_namespaced:
        return metadata.get(key) if has_legacy else None
    if not has_legacy:
        return metadata.get(namespaced_key)

    normalizer: Callable[[Any], Any] = {
        "cond_in_channels": _model_patch_metadata_int,
        "inpaint_masked_input": _model_patch_metadata_bool,
    }.get(key, lambda value: value)
    namespaced_value = normalizer(metadata.get(namespaced_key))
    legacy_value = normalizer(metadata.get(key))
    if namespaced_value != legacy_value:
        return None
    return metadata.get(namespaced_key)


_MODEL_PATCH_ATTESTATION_CACHE: dict[
    tuple[str, int, int],
    ComfyModelPatchAttestation,
] = {}
_MODEL_PATCH_ATTESTATION_LOCK = threading.Lock()


def comfy_model_patch_attestation(
    capabilities: ComfyCapabilities,
    model_patch_name: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> ComfyModelPatchAttestation | None:
    """Attest the exact search-order winner exposed by ModelPatchLoader."""

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        return None

    safe_name = _safe_comfy_enum(model_patch_name)
    if safe_name is None:
        return None

    live_values = {
        safe
        for raw in (
            capabilities.node_input_enums.get("ModelPatchLoader", {}).get("name", ())
        )
        if (safe := _safe_comfy_enum(raw)) is not None
    }
    if safe_name not in live_values:
        return None

    roots = reconstruct_model_patch_search_roots(environ=environ)
    if not roots:
        return None
    winner = resolve_comfy_model_patch_enum_file(safe_name, roots)
    if winner is None:
        return None

    try:
        stat = winner.stat()
        cache_key = (
            str(winner.resolve()),
            int(stat.st_size),
            int(stat.st_mtime_ns),
        )
    except OSError:
        return None

    with _MODEL_PATCH_ATTESTATION_LOCK:
        cached = _MODEL_PATCH_ATTESTATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        digest = _sha256_file(winner)
        metadata = _read_safetensors_metadata(winner)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ):
        return None

    for key, normalizer in (
        ("cond_in_channels", _model_patch_metadata_int),
        ("inpaint_masked_input", _model_patch_metadata_bool),
    ):
        namespaced_key = f"lllite.{key}"
        if (
            namespaced_key in metadata
            and key in metadata
            and normalizer(metadata.get(namespaced_key))
            != normalizer(metadata.get(key))
        ):
            return None

    attestation = ComfyModelPatchAttestation(
        model_patch_name=safe_name,
        sha256=digest,
        cond_in_channels=_model_patch_metadata_int(
            _model_patch_metadata_value(
                metadata,
                "cond_in_channels",
            )
        ),
        inpaint_masked_input=_model_patch_metadata_bool(
            _model_patch_metadata_value(
                metadata,
                "inpaint_masked_input",
            )
        ),
    )

    try:
        after = winner.stat()
        after_key = (
            str(winner.resolve()),
            int(after.st_size),
            int(after.st_mtime_ns),
        )
    except OSError:
        return None
    if after_key != cache_key:
        return None

    with _MODEL_PATCH_ATTESTATION_LOCK:
        _MODEL_PATCH_ATTESTATION_CACHE[cache_key] = attestation
    return attestation


def diffusion_enum_resolves_under_h3(
    unet_name: str,
    *,
    search_roots: Sequence[Path],
    h3_root: Path,
) -> bool:
    """True when Comfy's search-order winner is inside the H3 dedicated root."""

    winner = resolve_comfy_diffusion_enum_file(unet_name, search_roots)
    if winner is None:
        return False
    return _path_contained(winner, h3_root)


def lora_enum_resolves_under_h3(
    lora_name: str,
    *,
    search_roots: Sequence[Path],
    h3_root: Path,
) -> bool:
    """True when Comfy's LoRA search-order winner is inside H3 root."""

    winner = resolve_comfy_lora_enum_file(lora_name, search_roots)
    if winner is None:
        return False
    return _path_contained(winner, h3_root)


def list_h3_diffusion_model_relatives(
    root: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """List H3-root-relative model names. Empty when the root cannot be resolved."""

    if root is None:
        names = {
            name
            for directory in resolve_h3_diffusion_model_roots(environ=environ)
            for name in list_h3_diffusion_model_relatives(directory)
        }
        return tuple(sorted(names, key=str.casefold))
    directory = Path(root)
    try:
        resolved = directory.resolve()
        if not resolved.is_dir():
            return ()
    except OSError:
        return ()
    found: list[str] = []
    try:
        for path in resolved.rglob("*"):
            try:
                if not path.is_file():
                    continue
                relative = path.resolve().relative_to(resolved)
            except (OSError, ValueError):
                continue
            if path.suffix.lower() not in _H3_MODEL_SUFFIXES:
                continue
            safe = _safe_h3_relative(relative.as_posix())
            if safe is None:
                continue
            found.append(safe)
    except OSError:
        return ()
    return tuple(sorted(set(found), key=str.casefold))


def list_h3_lora_relatives(
    root: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """List safe, H3-root-relative LoRA names.

    Files are enumerated from the dedicated H3 ``loras`` root only.  Symlinked
    files that resolve outside that root, unsafe relative names, and unknown
    extensions are ignored.  An unresolved root yields an empty inventory.
    """

    if root is None:
        names = {
            name
            for directory in resolve_h3_lora_model_roots(environ=environ)
            for name in list_h3_lora_relatives(directory)
        }
        return tuple(sorted(names, key=str.casefold))
    directory = Path(root)
    try:
        resolved = directory.resolve()
        if not resolved.is_dir():
            return ()
    except OSError:
        return ()
    found: list[str] = []
    try:
        for path in resolved.rglob("*"):
            try:
                if not path.is_file():
                    continue
                real_path = path.resolve()
                relative = real_path.relative_to(resolved)
            except (OSError, ValueError):
                continue
            if path.suffix.lower() not in _H3_MODEL_SUFFIXES:
                continue
            safe = _safe_h3_relative(relative.as_posix())
            if safe is None:
                continue
            found.append(safe)
    except OSError:
        return ()
    return tuple(sorted(set(found), key=str.casefold))


def h3_folder_relatives_for_adapter(
    adapter: Any | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Prefer an adapter-injected inventory so tests never scan a real model tree."""

    getter = getattr(adapter, "h3_folder_relatives", None) if adapter is not None else None
    if callable(getter):
        return tuple(getter())
    return list_h3_diffusion_model_relatives(environ=environ)


def h3_lora_relatives_for_adapter(
    adapter: Any | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Prefer adapter-injected H3 LoRA inventory; never scan real paths then."""

    getter = getattr(adapter, "h3_lora_folder_relatives", None) if adapter is not None else None
    if not callable(getter) and adapter is not None:
        getter = getattr(adapter, "h3_lora_relatives", None)
    if callable(getter):
        return tuple(getter())
    return list_h3_lora_relatives(environ=environ)


def _adapter_search_roots(adapter: Any | None) -> tuple[Path, ...] | None:
    getter = getattr(adapter, "diffusion_models_search_roots", None) if adapter is not None else None
    if not callable(getter):
        return None
    injected = getter()
    if injected is None:
        return None
    return tuple(Path(item) for item in injected)


def _adapter_lora_search_roots(adapter: Any | None) -> tuple[Path, ...] | None:
    """Read injected LoRA search order without consulting machine settings."""

    getter = getattr(adapter, "lora_search_roots", None) if adapter is not None else None
    if not callable(getter) and adapter is not None:
        getter = getattr(adapter, "h3_lora_search_roots", None)
    if not callable(getter):
        return None
    injected = getter()
    if injected is None:
        return None
    return tuple(Path(item) for item in injected)


def _adapter_h3_root(adapter: Any | None) -> Path | None:
    value = getattr(adapter, "h3_diffusion_model_root", None) if adapter is not None else None
    if value is None:
        return None
    return Path(value)


def _adapter_h3_lora_root(adapter: Any | None) -> Path | None:
    value = None
    if adapter is not None:
        value = getattr(adapter, "h3_lora_model_root", None)
        if value is None:
            value = getattr(adapter, "h3_lora_root", None)
    if value is None:
        return None
    return Path(value)


def _h3_resolution_context(
    adapter: Any | None,
    *,
    environ: Mapping[str, str] | None,
    search_roots: Sequence[Path] | None,
    h3_root: Path | None,
    folder_relatives_explicit: bool,
) -> tuple[tuple[Path, ...] | None, Path | None, bool]:
    """Return (roots, h3_root, verify_search_order).

    Injected folder names without search roots stay name-only so Fake tests
    do not scan a real tree. Production (no injection) is fail-closed.
    """

    adapter_roots = _adapter_search_roots(adapter)
    adapter_root = _adapter_h3_root(adapter)
    injected_names = folder_relatives_explicit or (
        adapter is not None and getattr(adapter, "h3_folder_names", None) is not None
    )
    # LoRAと同様、名前だけのFake注入は環境変数や実機YAMLへ一切触れない。
    if injected_names and search_roots is None and adapter_roots is None and h3_root is None and adapter_root is None:
        return None, None, False
    roots: tuple[Path, ...] | None = tuple(Path(item) for item in search_roots) if search_roots is not None else adapter_roots
    dedicated = Path(h3_root) if h3_root is not None else adapter_root
    if roots is None and h3_root is None and adapter_root is not None:
        roots = (adapter_root,)
    elif roots is None:
        reconstructed = reconstruct_diffusion_models_search_roots(environ=environ)
        roots = reconstructed or None
    if dedicated is None and not injected_names:
        dedicated = resolve_h3_diffusion_model_root(environ=environ)
    if roots and dedicated is not None:
        return roots, dedicated, True
    injected_root = dedicated is not None and search_roots is None and _adapter_search_roots(adapter) is None
    if injected_root and (injected_names or adapter is not None):
        return (Path(dedicated),), Path(dedicated), True
    if injected_names and search_roots is None and h3_root is None and _adapter_search_roots(adapter) is None:
        return None, None, False
    return roots or (), dedicated, True


def _h3_lora_resolution_context(
    adapter: Any | None,
    *,
    environ: Mapping[str, str] | None,
    search_roots: Sequence[Path] | None,
    h3_root: Path | None,
    folder_relatives_explicit: bool,
) -> tuple[tuple[Path, ...] | None, Path | None, bool]:
    """Return ``(roots, h3_lora_root, verify_search_order)``.

    This mirrors :func:`_h3_resolution_context`, while giving fake adapters a
    strict injection boundary: an injected H3 LoRA folder inventory without
    any injected root/search order is treated as name-only and never causes a
    scan of the host machine's Comfy model directories.  An injected root is
    used as its own search root unless the test supplies an explicit order.
    """

    adapter_root = _adapter_h3_lora_root(adapter)
    adapter_roots = _adapter_lora_search_roots(adapter)
    adapter_names = adapter is not None and getattr(adapter, "h3_lora_folder_names", None) is not None
    names_injected = folder_relatives_explicit or adapter_names
    root_injected = h3_root is None and adapter_root is not None

    # Explicit folder names are a deliberate unit-test injection.  Do not
    # resolve process environment roots in this mode, even if the developer's
    # workstation happens to have H3 settings configured.
    if names_injected and search_roots is None and adapter_roots is None and h3_root is None and adapter_root is None:
        return None, None, False

    roots: tuple[Path, ...] | None
    if search_roots is not None:
        roots = tuple(Path(item) for item in search_roots)
    elif adapter_roots is not None:
        roots = adapter_roots
    elif root_injected:
        roots = (Path(adapter_root),)
    else:
        reconstructed = reconstruct_lora_search_roots(environ=environ)
        roots = reconstructed or None

    dedicated = Path(h3_root) if h3_root is not None else adapter_root
    if dedicated is None and not names_injected:
        dedicated = resolve_h3_lora_model_root(environ=environ)

    if roots and dedicated is not None:
        return roots, dedicated, True
    if names_injected and search_roots is None and h3_root is None and adapter_roots is None and adapter_root is None:
        return None, None, False
    # With injected names plus explicit search roots but no dedicated root, the
    # caller has intentionally supplied a name-only test inventory.  Preserve
    # the established H3 UNET behavior and skip filesystem winner checks.
    if names_injected and dedicated is None:
        return roots, None, False
    return roots or (), dedicated, True


def comfy_h3_lora_options(
    capabilities: ComfyCapabilities,
    folder_relatives: tuple[str, ...] | None = None,
    *,
    adapter: Any | None = None,
    environ: Mapping[str, str] | None = None,
    search_roots: Sequence[Path] | None = None,
    h3_root: Path | None = None,
) -> tuple[ComfyLoraOption, ...]:
    """Project the dedicated H3 LoRA inventory.

    Candidates are the intersection of H3-root files, the live
    ``LoraLoaderModelOnly.lora_name`` enum, and the file selected by Comfy's
    reconstructed search order.  If the production root or search order is
    unavailable, the result is empty rather than the generic global LoRA
    inventory.  Only opaque IDs and safe relative labels are returned.
    """

    if not isinstance(capabilities, ComfyCapabilities):
        return ()
    if (
        folder_relatives is None and h3_root is None
        and _adapter_h3_lora_root(adapter) is None
        and getattr(adapter, "h3_lora_folder_names", None) is None
        and not callable(getattr(adapter, "h3_lora_folder_relatives", None))
        and not callable(getattr(adapter, "h3_lora_relatives", None))
    ):
        # 本番のみ複数rootを集約する。各候補を元rootと照合してから重複排除し、
        # Fake/明示注入の既存非走査境界とComfyの検索順を変更しない。
        runtime_roots = tuple(search_roots) if search_roots is not None else _adapter_lora_search_roots(adapter)
        if runtime_roots is None:
            runtime_roots = reconstruct_lora_search_roots(environ=environ)
        if not runtime_roots:
            return ()
        combined: dict[str, ComfyLoraOption] = {}
        for directory in resolve_h3_lora_model_roots(environ=environ):
            for item in comfy_h3_lora_options(
                capabilities, list_h3_lora_relatives(directory), adapter=adapter,
                environ=environ, search_roots=runtime_roots, h3_root=directory,
            ):
                combined[item.label] = item
        return tuple(sorted(combined.values(), key=lambda item: item.label.casefold()))
    relatives = folder_relatives if folder_relatives is not None else h3_lora_relatives_for_adapter(adapter, environ=environ)
    live = {item.label: item for item in _comfy_lora_inventory_options(capabilities)}
    roots, dedicated, verify = _h3_lora_resolution_context(
        adapter,
        environ=environ,
        search_roots=search_roots,
        h3_root=h3_root,
        folder_relatives_explicit=(folder_relatives is not None
            or callable(getattr(adapter, "h3_lora_folder_relatives", None))
            or callable(getattr(adapter, "h3_lora_relatives", None))),
    )
    if verify and (not roots or dedicated is None):
        return ()
    options: list[ComfyLoraOption] = []
    seen: set[str] = set()
    for raw in relatives:
        safe = _safe_h3_relative(raw)
        if safe is None or safe in seen or _is_pika_h3_flex_lora(safe):
            continue
        item = live.get(safe)
        if item is None:
            continue
        if verify and dedicated is not None and roots is not None:
            if not lora_enum_resolves_under_h3(safe, search_roots=roots, h3_root=dedicated):
                continue
        seen.add(safe)
        options.append(item)
    return tuple(sorted(options, key=lambda item: item.label.casefold()))


def comfy_h3_lora_candidates(
    capabilities: ComfyCapabilities,
    *,
    adapter: Any | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[ComfyH3LoraCandidate, ...]:
    """通常H3 inventoryで使える候補と未取得を区別する。実互換性は未確認。"""
    installed = tuple(
        ComfyH3LoraCandidate(item.adapter_id, item.label, "available")
        for item in comfy_h3_lora_options(capabilities, adapter=adapter, environ=environ)
        if _is_h3_age_slider(item.label)
    )
    if installed:
        return installed
    return (ComfyH3LoraCandidate(
        comfy_lora_adapter_id(_H3_AGE_SLIDER_FILENAME), _H3_AGE_SLIDER_FILENAME,
        "model_missing" if capabilities.available else "comfy_unavailable",
    ),)


def comfy_h3_lora_name_for_adapter(
    adapter_id: str,
    capabilities: ComfyCapabilities,
    folder_relatives: tuple[str, ...] | None = None,
    *,
    adapter: Any | None = None,
    environ: Mapping[str, str] | None = None,
    search_roots: Sequence[Path] | None = None,
    h3_root: Path | None = None,
) -> str | None:
    """Resolve an opaque adapter ID against the current H3-only inventory."""

    return next(
        (
            item.label
            for item in comfy_h3_lora_options(
                capabilities,
                folder_relatives,
                adapter=adapter,
                environ=environ,
                search_roots=search_roots,
                h3_root=h3_root,
            )
            if item.adapter_id == adapter_id
        ),
        None,
    )


def comfy_h3_unet_options(
    capabilities: ComfyCapabilities,
    folder_relatives: tuple[str, ...] | None = None,
    *,
    adapter: Any | None = None,
    environ: Mapping[str, str] | None = None,
    search_roots: Sequence[Path] | None = None,
    h3_root: Path | None = None,
) -> tuple[ComfyUnetOption, ...]:
    """Project H3-folder ∩ live UNET ∩ Comfy search-order winner under H3 root."""

    if (
        folder_relatives is None and h3_root is None
        and _adapter_h3_root(adapter) is None
        and getattr(adapter, "h3_folder_names", None) is None
        and not callable(getattr(adapter, "h3_folder_relatives", None))
    ):
        # 同じrelative enumが複数rootにあっても、Comfy winnerだけを一度返す。
        runtime_roots = tuple(search_roots) if search_roots is not None else _adapter_search_roots(adapter)
        if runtime_roots is None:
            runtime_roots = reconstruct_diffusion_models_search_roots(environ=environ)
        if not runtime_roots:
            return ()
        combined: dict[str, ComfyUnetOption] = {}
        for directory in resolve_h3_diffusion_model_roots(environ=environ):
            for item in comfy_h3_unet_options(
                capabilities, list_h3_diffusion_model_relatives(directory), adapter=adapter,
                environ=environ, search_roots=runtime_roots, h3_root=directory,
            ):
                combined[item.label] = item
        return tuple(sorted(combined.values(), key=lambda item: item.label.casefold()))
    relatives = folder_relatives if folder_relatives is not None else h3_folder_relatives_for_adapter(adapter, environ=environ)
    live = {item.label: item for item in comfy_unet_options(capabilities)}
    roots, dedicated, verify = _h3_resolution_context(
        adapter,
        environ=environ,
        search_roots=search_roots,
        h3_root=h3_root,
        folder_relatives_explicit=(folder_relatives is not None
            or callable(getattr(adapter, "h3_folder_relatives", None))),
    )
    if verify and (not roots or dedicated is None):
        return ()
    options: list[ComfyUnetOption] = []
    seen: set[str] = set()
    for raw in relatives:
        safe = _safe_h3_relative(raw)
        if safe is None or safe in seen:
            continue
        item = live.get(safe)
        if item is None:
            continue
        if verify and dedicated is not None and roots is not None:
            if not diffusion_enum_resolves_under_h3(safe, search_roots=roots, h3_root=dedicated):
                continue
        seen.add(safe)
        options.append(item)
    return tuple(sorted(options, key=lambda item: item.label.casefold()))


def comfy_h3_unet_name_for_model(
    model_id: str,
    capabilities: ComfyCapabilities,
    folder_relatives: tuple[str, ...] | None = None,
    *,
    adapter: Any | None = None,
    environ: Mapping[str, str] | None = None,
    search_roots: Sequence[Path] | None = None,
    h3_root: Path | None = None,
) -> str | None:
    """Resolve an opaque ID against the H3 inventory, not the unfiltered UNET enum."""

    return next(
        (
            item.label
            for item in comfy_h3_unet_options(
                capabilities,
                folder_relatives,
                adapter=adapter,
                environ=environ,
                search_roots=search_roots,
                h3_root=h3_root,
            )
            if item.model_id == model_id
        ),
        None,
    )


def _link_source(value: Any) -> str | None:
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], str):
        return str(value[0])
    return None


def _h3_unet_loader_ids(graph: Mapping[str, Any]) -> list[str]:
    return [
        str(node_id)
        for node_id, node in graph.items()
        if isinstance(node, Mapping) and node.get("class_type") == "UNETLoader"
    ]


def _h3_unet_loader_id(graph: Mapping[str, Any], runtime_bindings: Mapping[str, Any] | None = None) -> str:
    """Resolve the unique H3 UNETLoader. Fail closed when the target is ambiguous."""

    binding = (runtime_bindings or {}).get("unet") if isinstance(runtime_bindings, Mapping) else None
    if isinstance(binding, Mapping):
        node_id = binding.get("node_id")
        if isinstance(node_id, str) and node_id in graph:
            node = graph[node_id]
            if isinstance(node, Mapping) and node.get("class_type") == "UNETLoader":
                return node_id
        raise ComfyAdapterError("H3 UNETLoader runtime binding is invalid")
    unet_ids = _h3_unet_loader_ids(graph)
    if len(unet_ids) == 1:
        return unet_ids[0]
    if not unet_ids:
        raise ComfyAdapterError("H3 workflow graph has no UNETLoader")
    consumed = [
        unet_id
        for unet_id in unet_ids
        if any(
            str(node_id) != unet_id
            and isinstance(node, Mapping)
            and isinstance(node.get("inputs"), Mapping)
            and any(_link_source(value) == unet_id for value in node["inputs"].values())
            for node_id, node in graph.items()
        )
    ]
    if len(consumed) == 1:
        return consumed[0]
    raise ComfyAdapterError("H3 workflow UNETLoader target is ambiguous")


SULPHUR3_MODEL_FILENAME = "s3.safetensors"


def sulphur3_native_sampling_targets(graph: Any) -> tuple[str, str, str] | None:
    """Return the native FL2VA sampler/scheduler/shift nodes, or fail closed.

    Sulphur-3's public checkpoint is the FL2VA variant. Its normal-H3
    baseline is distinct from Eros Max's distilled LCM/8-step recipe.
    """
    from .h3_execution import validate_native_h3_graph_contract

    if validate_native_h3_graph_contract(graph):
        return None
    def ids(class_name: str) -> list[str]:
        return [key for key, node in graph.items() if node["class_type"] == class_name]

    if len(ids("MiniMaxH3ImageToVideo")) != 1 or ids("MiniMaxH3ReferenceToVideo"):
        return None
    kinds = ("KSamplerSelect", "BasicScheduler", "MiniMaxH3SigmaShift", "SamplerCustomAdvanced")
    targets = [ids(kind) for kind in kinds]
    if any(len(items) != 1 for items in targets):
        return None
    sampler, scheduler, shift, advanced = (items[0] for items in targets)
    inputs = graph[advanced]["inputs"]
    if inputs.get("sampler") != [sampler, 0] or inputs.get("sigmas") != [scheduler, 0]:
        return None
    if graph[scheduler]["inputs"].get("model") != [shift, 0]:
        return None
    return sampler, scheduler, shift


def apply_h3_unet_name(
    graph: Mapping[str, Any],
    unet_name: str,
    *,
    runtime_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Override the unique H3 UNETLoader ``unet_name`` with a live enum value."""

    safe = _safe_comfy_enum(unet_name)
    if safe is None:
        raise ComfyAdapterError("invalid Comfy UNET enum value")
    copied = json.loads(json.dumps(dict(graph), ensure_ascii=False))
    if not copied or not all(isinstance(node, Mapping) and isinstance(node.get("class_type"), str) and isinstance(node.get("inputs"), Mapping) for node in copied.values()):
        raise ComfyAdapterError("H3 workflow graph is not an API-format graph")
    unet_id = _h3_unet_loader_id(copied, runtime_bindings)
    node = copied[unet_id]
    patched = dict(node["inputs"])
    patched["unet_name"] = safe
    copied[unet_id] = {**dict(node), "inputs": patched}
    if safe == SULPHUR3_MODEL_FILENAME:
        targets = sulphur3_native_sampling_targets(copied)
        if targets is None:
            raise ComfyAdapterError("Sulphur-3 requires a native H3 Base workflow with BasicScheduler")
        sampler, scheduler, shift = targets
        patched["weight_dtype"] = "default"
        copied[sampler]["inputs"]["sampler_name"] = "res_multistep"
        copied[scheduler]["inputs"].update(scheduler="simple", steps=20, denoise=1.0)
        copied[shift]["inputs"].update(shift_video=12.0, shift_audio=3.0)
    return copied


def inject_h3_loras(
    graph: Mapping[str, Any],
    loras: Sequence[Any],
    *,
    runtime_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Insert an ordered model-only H3 LoRA chain for every original consumer.

    ``loras`` accepts ``(lora_name, strength)`` pairs or mappings with
    ``lora_name``/``strength_model`` (``name``/``strength`` are accepted as
    compatibility aliases).  The graph is copied before the original
    ``UNETLoader`` consumers are rewired, so a missing inventory entry or an
    invalid strength cannot leave a partially patched graph behind.
    """

    if isinstance(loras, (str, bytes)) or not isinstance(loras, Sequence):
        raise ComfyAdapterError("H3 LoRA chain must be a sequence")
    if len(loras) > 8:
        raise ComfyAdapterError("H3 LoRA chain has too many selections")
    normalized: list[tuple[str, float]] = []
    seen: set[str] = set()
    for item in loras:
        if isinstance(item, Mapping):
            raw_name = item.get("lora_name", item.get("name"))
            raw_strength = item.get("strength_model", item.get("strength", 1.0))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            raw_name, raw_strength = item
        else:
            raise ComfyAdapterError("H3 LoRA chain item is invalid")
        if not isinstance(raw_name, str):
            raise ComfyAdapterError("invalid Comfy LoRA enum value")
        safe = _safe_lora_enum(raw_name)
        if safe is None:
            raise ComfyAdapterError("invalid Comfy LoRA enum value")
        if safe in seen:
            raise ComfyAdapterError("H3 LoRA chain contains duplicate selections")
        if isinstance(raw_strength, bool) or not isinstance(raw_strength, (int, float)):
            raise ComfyAdapterError("invalid LoRA strength_model")
        strength = float(raw_strength)
        if not math.isfinite(strength) or strength < 0 or strength > 2:
            raise ComfyAdapterError("invalid LoRA strength_model")
        seen.add(safe)
        normalized.append((safe, strength))

    copied = json.loads(json.dumps(dict(graph), ensure_ascii=False))
    if not copied or not all(
        isinstance(node, Mapping)
        and isinstance(node.get("class_type"), str)
        and isinstance(node.get("inputs"), Mapping)
        for node in copied.values()
    ):
        raise ComfyAdapterError("H3 workflow graph is not an API-format graph")
    if not normalized:
        return copied
    unet_id = _h3_unet_loader_id(copied, runtime_bindings)
    consumers = [
        node
        for node_id, node in copied.items()
        if str(node_id) != unet_id
        and isinstance(node.get("inputs"), Mapping)
        and node["inputs"].get("model") == [unet_id, 0]
    ]
    if not consumers:
        raise ComfyAdapterError("H3 workflow graph has no model consumer after UNETLoader")
    previous_model: list[Any] = [unet_id, 0]
    for index, (safe_name, strength) in enumerate(normalized, start=1):
        lora_id = "__studio_h3_lora" if index == 1 else f"__studio_h3_lora_{index}"
        while lora_id in copied:
            lora_id = f"_{lora_id}"
        copied[lora_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": previous_model, "lora_name": safe_name, "strength_model": strength},
        }
        previous_model = [lora_id, 0]
    for node in consumers:
        node["inputs"]["model"] = previous_model
    return copied


def inject_h3_lora(
    graph: Mapping[str, Any],
    lora_name: str,
    *,
    strength_model: float = 1.0,
    runtime_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Insert one model-only LoRA between the H3 UNET and model pipeline.

    The graph is copied and remains server-owned.  The target UNETLoader must
    be unique (or named by ``runtime_bindings.unet``); the first downstream
    ``model`` consumer is normally ``EasyCache``.
    """

    if isinstance(strength_model, bool) or not isinstance(strength_model, (int, float)):
        raise ComfyAdapterError("invalid LoRA strength_model")
    strength = float(strength_model)
    if not math.isfinite(strength) or strength < 0 or strength > 2:
        raise ComfyAdapterError("invalid LoRA strength_model")
    safe = _safe_lora_enum(lora_name)
    if safe is None:
        raise ComfyAdapterError("invalid Comfy LoRA enum value")
    copied = json.loads(json.dumps(dict(graph), ensure_ascii=False))
    if not copied or not all(isinstance(node, Mapping) and isinstance(node.get("class_type"), str) and isinstance(node.get("inputs"), Mapping) for node in copied.values()):
        raise ComfyAdapterError("H3 workflow graph is not an API-format graph")
    unet_id = _h3_unet_loader_id(copied, runtime_bindings)
    consumers = [
        (str(node_id), node)
        for node_id, node in copied.items()
        if str(node_id) != unet_id and isinstance(node.get("inputs"), Mapping) and node["inputs"].get("model") == [unet_id, 0]
    ]
    if not consumers:
        raise ComfyAdapterError("H3 workflow graph has no model consumer after UNETLoader")
    lora_id = "__studio_h3_lora"
    while lora_id in copied:
        lora_id = f"_{lora_id}"
    copied[lora_id] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": [unet_id, 0], "lora_name": safe, "strength_model": strength},
    }
    consumers[0][1]["inputs"]["model"] = [lora_id, 0]
    return copied


@dataclass(frozen=True)
class SubmittedPrompt:
    prompt_id: str
    submitted_at: Any


@dataclass(frozen=True)
class Progress:
    prompt_id: str
    state: str
    value: float = 0.0
    message: str | None = None


@dataclass(frozen=True)
class OutputReference:
    prompt_id: str
    node_id: str
    filename: str
    subfolder: str = ""
    file_type: str = "output"

    def relative_query(self) -> str:
        # The worker passes this typed reference back to /view; it never lets
        # a user provide an arbitrary filesystem path.
        if not self.filename or re.match(r"^[A-Za-z]:", self.filename) or self.filename.startswith(("/", "\\")) or "\\" in self.filename or any(part in {"", ".", ".."} for part in self.filename.split("/")):
            raise ComfyAdapterError("unsafe Comfy output filename")
        if self.subfolder and (self.subfolder.startswith(("/", "\\")) or any(part in {"", ".", ".."} for part in self.subfolder.replace("\\", "/").split("/"))):
            raise ComfyAdapterError("unsafe Comfy output subfolder")
        return self.filename

    def query_params(self) -> dict[str, str]:
        """Return the provider-owned query tuple without exposing a path."""

        self.relative_query()
        return {"filename": self.filename, "subfolder": self.subfolder, "type": self.file_type}


def _validate_prompt_id(prompt_id: str) -> str:
    if not prompt_id or len(prompt_id) > 160 or not re.fullmatch(r"[A-Za-z0-9._:-]+", prompt_id) or ".." in prompt_id:
        raise ComfyAdapterError("invalid Comfy prompt_id")
    return prompt_id


def _normalise_history_subfolder(value: Any) -> str:
    """Translate only a provider history subfolder into a safe POSIX key.

    Comfy uses the host's separator in history on Windows.  Do not resolve a
    path, decode URL escapes, or repair traversal: the adapter only translates
    separators in an otherwise safe relative key.  Internal references and
    caller-supplied paths do not pass through this compatibility boundary.
    """

    if value is None:
        return ""
    if not isinstance(value, str):
        raise ComfyAdapterError("invalid Comfy history subfolder")
    if not value:
        return ""
    normalised = value.replace("\\", "/")
    if (
        normalised.startswith("/")
        or ":" in normalised
        or "%" in normalised
        or any(ord(char) < 32 or ord(char) == 127 for char in normalised)
        or any(part in {"", ".", ".."} or part.endswith((".", " ")) for part in normalised.split("/"))
    ):
        raise ComfyAdapterError("unsafe Comfy history subfolder")
    return normalised


def _normalise_history_outputs(history: Mapping[str, Any]) -> dict[str, Any]:
    """Copy known media entries; leave prompt graphs and other metadata intact."""

    def media_entry(entry: Any, *, with_posters: bool = True) -> Any:
        if not isinstance(entry, Mapping):
            return entry
        result = dict(entry)
        if "subfolder" in result:
            result["subfolder"] = _normalise_history_subfolder(result["subfolder"])
        if with_posters:
            for key in ("poster", "posters"):
                if key in result:
                    result[key] = media_entries(result[key], with_posters=False)
        return result

    def media_entries(value: Any, *, with_posters: bool = True) -> Any:
        if isinstance(value, list):
            return [media_entry(entry, with_posters=with_posters) for entry in value]
        return media_entry(value, with_posters=with_posters)

    result = dict(history)
    outputs = result.get("outputs")
    if isinstance(outputs, Mapping):
        result["outputs"] = {
            node_id: {
                key: media_entries(value) if key in {"images", "gifs", "videos", "video", "poster", "posters"} else value
                for key, value in node.items()
            } if isinstance(node, Mapping) else node
            for node_id, node in outputs.items()
        }
    return result


@runtime_checkable
class ComfyAdapter(Protocol):
    async def capabilities(self) -> ComfyCapabilities: ...
    async def submit(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest) -> SubmittedPrompt: ...
    async def submit_utility(self, compiled_graph: Mapping[str, Any], *, client_id: str) -> SubmittedPrompt: ...
    async def queue(self) -> Mapping[str, Any]: ...
    async def progress(self, prompt_id: str) -> Progress: ...
    async def cancel(self, prompt_id: str) -> None: ...
    async def history(self, prompt_id: str) -> Mapping[str, Any]: ...
    async def fetch_output(self, reference: OutputReference) -> bytes: ...
    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str: ...
    async def stage_video_input(self, filename: str, data: bytes, mime: str) -> str: ...
    async def stage_audio_input(self, filename: str, data: bytes, mime: str) -> str: ...


@runtime_checkable
class VideoComfyAdapter(Protocol):
    """Optional typed video boundary implemented by Comfy adapters."""

    async def stream_video_output(self, reference: Any, *, max_bytes: int | None = None) -> AsyncIterator[bytes]: ...

    async def fetch_video_output(self, reference: Any, *, max_bytes: int | None = None) -> bytes: ...


def _safe_graph(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Reject caller-supplied transport/path/credential fields."""

    reject_secret_or_path(graph, "compiled_graph")
    text = json.dumps(graph, ensure_ascii=False)
    lowered = text.lower()
    for marker in ("access_token", "authorization", "cookie", "api_key", "password", "secret"):
        if marker in lowered:
            raise ComfyAdapterError("compiled graph contains secret-like data")
    # Graph is generated by server-owned compiler; this also prevents absolute
    # model/path values from crossing the adapter boundary.
    for key, value in graph.items():
        if key in {"path", "model_path", "filename_prefix", "storage_path"}:
            if isinstance(value, str) and (value.startswith(("/", "\\")) or ":\\" in value or ".." in value):
                raise ComfyAdapterError("compiled graph contains an absolute/traversal path")
    return dict(graph)


def _history_provider_graph_hash(history: Mapping[str, Any]) -> str | None:
    """Hash the API-format prompt graph returned by Comfy history."""

    prompt = history.get("prompt") if isinstance(history, Mapping) else None
    graph: Mapping[str, Any] | None = None
    if isinstance(prompt, Mapping):
        graph = prompt
    elif isinstance(prompt, (list, tuple)) and len(prompt) >= 3 and isinstance(prompt[2], Mapping):
        graph = prompt[2]
    elif isinstance(history.get("prompt_graph"), Mapping):
        graph = history["prompt_graph"]
    if graph is None:
        return None
    encoded = json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _literal_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(value.strip("[]"))
    except ValueError:
        return None


def _safe_upload_basename(filename: str) -> str:
    text = str(filename or "").strip().replace("\\", "/")
    if not text or "/" in text or text.startswith(".") or any(part in {"", ".", ".."} for part in text.split("/")):
        raise ComfyAdapterError("unsafe Comfy upload filename")
    if re.match(r"^[A-Za-z]:", text) or text.startswith(("ast_", "outv_")):
        raise ComfyAdapterError("unsafe Comfy upload filename")
    return text.rsplit("/", 1)[-1][:200]


_COMFY_DIAGNOSTIC_BODY_MAX_BYTES = 64 * 1024


def _safe_response_payload(response: httpx.Response) -> Mapping[str, Any] | None:
    """Read at most a small response prefix and discard it after parsing."""

    try:
        content = response.content
        if len(content) > _COMFY_DIAGNOSTIC_BODY_MAX_BYTES:
            return None
        value = json.loads(content.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, TypeError, ValueError):
        return None
    return value if isinstance(value, Mapping) else None


def _safe_error_type(value: Any, *, allowed: frozenset[str] | None = None) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if _COMFY_DIAGNOSTIC_TOKEN.fullmatch(candidate) is None:
        return None
    return candidate if allowed is None or candidate in allowed else None


def _response_error_facts(
    response: httpx.Response,
    *,
    known_node_classes: frozenset[str] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Extract only ``error.type``/node class/type from a bounded body."""

    payload = _safe_response_payload(response)
    if payload is None:
        return None, None, None
    top_error = payload.get("error")
    top_type = _safe_error_type(
        top_error.get("type") if isinstance(top_error, Mapping) else top_error,
        allowed=_COMFY_ERROR_TYPE_ALLOWLIST,
    )
    node_class: str | None = None
    node_type: str | None = None
    node_errors = payload.get("node_errors")
    if isinstance(node_errors, Mapping):
        for raw_node_id in sorted(node_errors, key=lambda value: str(value)):
            node_error = node_errors.get(raw_node_id)
            if not isinstance(node_error, Mapping):
                continue
            candidate_class = _safe_error_type(node_error.get("class_type"), allowed=known_node_classes)
            errors = node_error.get("errors")
            first_error = errors[0] if isinstance(errors, list) and errors else None
            candidate_type = _safe_error_type(
                first_error.get("type") if isinstance(first_error, Mapping) else None,
                allowed=_COMFY_ERROR_TYPE_ALLOWLIST,
            )
            if candidate_class or candidate_type:
                node_class, node_type = candidate_class, candidate_type
                break
    return top_type, node_class, node_type


def _http_response_diagnostic(
    response: httpx.Response,
    *,
    stage: str,
    requestor_run_id: str | None,
    error_class: str,
    known_node_classes: frozenset[str] | None = None,
) -> ComfyErrorDiagnostic:
    """Build a bounded diagnostic while the raw response is still in RAM."""

    top_type, node_class, node_type = _response_error_facts(
        response,
        known_node_classes=known_node_classes,
    )
    status = response.status_code if 100 <= response.status_code <= 599 else None
    if node_type:
        code = f"comfy_node_{node_type}"[:96]
        reason = "node_error"
    elif top_type:
        code = f"comfy_{top_type}"[:96]
        reason = "prompt_rejected"
    elif status is not None:
        code = f"comfy_http_{status}"
        reason = "http_status"
    else:
        code = "comfy_http_error"
        reason = "transport_error"
    return ComfyErrorDiagnostic(
        stage=stage if stage in _COMFY_DIAGNOSTIC_STAGES else "request",
        code=_safe_comfy_diagnostic_token(code, fallback="comfy_http_error"),
        error_class=_safe_comfy_diagnostic_token(error_class, fallback="HTTPError"),
        http_status=status,
        node_class=node_class,
        requestor_run_id=(
            _safe_comfy_diagnostic_token(requestor_run_id, fallback="")
            if requestor_run_id and _COMFY_DIAGNOSTIC_TOKEN.fullmatch(requestor_run_id)
            else None
        ),
        sanitized_reason=reason,
    )


def _invalid_response_diagnostic(
    response: httpx.Response,
    *,
    stage: str,
    requestor_run_id: str | None,
    error_class: str,
) -> ComfyErrorDiagnostic:
    return ComfyErrorDiagnostic(
        stage=stage if stage in _COMFY_DIAGNOSTIC_STAGES else "request",
        code="comfy_invalid_response",
        error_class=_safe_comfy_diagnostic_token(error_class, fallback="ResponseError"),
        http_status=response.status_code if 100 <= response.status_code <= 599 else None,
        requestor_run_id=(
            _safe_comfy_diagnostic_token(requestor_run_id, fallback="")
            if requestor_run_id and _COMFY_DIAGNOSTIC_TOKEN.fullmatch(requestor_run_id)
            else None
        ),
        sanitized_reason="invalid_response",
    )


def _decode_comfy_json(
    response: httpx.Response,
    endpoint: str,
    *,
    stage: str = "request",
    requestor_run_id: str | None = None,
) -> Any:
    """Decode one provider response without reflecting parser details.

    ``httpx.Response.json`` delegates to the standard JSON decoder, but its
    concrete exception type can vary with the response encoding and injected
    test transports.  Keep every malformed payload inside the adapter error
    boundary so FastAPI's global handler can project a typed, secret-free
    ``503`` rather than leaking a parser traceback as a ``500``.
    """

    try:
        return response.json()
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise ComfyAdapterError(
            f"invalid {endpoint} response",
            code="comfy_invalid_response" if stage == "submit" else None,
            diagnostic=_invalid_response_diagnostic(
                response,
                stage=stage,
                requestor_run_id=requestor_run_id,
                error_class=type(exc).__name__,
            ) if stage == "submit" else None,
        ) from None


def _decode_comfy_mapping(
    response: httpx.Response,
    endpoint: str,
    *,
    stage: str = "request",
    requestor_run_id: str | None = None,
) -> Mapping[str, Any]:
    payload = _decode_comfy_json(
        response,
        endpoint,
        stage=stage,
        requestor_run_id=requestor_run_id,
    )
    if not isinstance(payload, Mapping):
        raise ComfyAdapterError(
            f"invalid {endpoint} response",
            code="comfy_invalid_response" if stage == "submit" else None,
            diagnostic=_invalid_response_diagnostic(
                response,
                stage=stage,
                requestor_run_id=requestor_run_id,
                error_class="NonMappingResponse",
            ) if stage == "submit" else None,
        )
    return payload


_RUNTIME_METADATA_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}$")


def _runtime_metadata_version(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    return candidate if _RUNTIME_METADATA_TOKEN.fullmatch(candidate) else None


def _runtime_metadata_from_system_stats(payload: Mapping[str, Any]) -> dict[str, str | None]:
    """Project only version facts from Comfy's read-only ``/system_stats``.

    The endpoint also reports devices, argv, and memory values.  Those facts
    are intentionally discarded here; readiness only needs package/version
    identity and must not retain paths or runtime details.
    """

    system = payload.get("system")
    if not isinstance(system, Mapping):
        return {}
    core_version = _runtime_metadata_version(system.get("comfyui_version"))
    frontend_required = _runtime_metadata_version(system.get("required_frontend_version"))
    templates_version = _runtime_metadata_version(system.get("installed_templates_version"))
    templates_required = _runtime_metadata_version(system.get("required_templates_version"))
    frontend_version: str | None = None
    package_versions = system.get("comfy_package_versions")
    if isinstance(package_versions, (list, tuple)):
        for item in package_versions:
            if not isinstance(item, Mapping):
                continue
            if item.get("name") == "comfyui-frontend-package":
                frontend_version = _runtime_metadata_version(item.get("installed"))
                if frontend_required is None:
                    frontend_required = _runtime_metadata_version(item.get("required"))
                break
    values: dict[str, str | None] = {
        "server_version": core_version,
        "frontend_version": frontend_version,
        "frontend_required_version": frontend_required,
        "workflow_templates_version": templates_version,
        "workflow_templates_required_version": templates_required,
    }
    facts = {key: value for key, value in values.items() if value is not None}
    if not facts:
        return {}
    digest = hashlib.sha256(
        json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {**values, "runtime_metadata_source": "system_stats", "runtime_metadata_hash": digest}


_COMFY_RETRYABLE_STATUS_CODES = frozenset({500, 502, 503, 504})


def _comfy_http_error(
    exc: httpx.HTTPError,
    *,
    stage: str = "request",
    requestor_run_id: str | None = None,
    known_node_classes: frozenset[str] | None = None,
) -> ComfyAdapterError:
    """Normalize HTTP failures without retaining URL/body/provider details."""

    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        diagnostic = (
            _http_response_diagnostic(
                exc.response,
                stage=stage,
                requestor_run_id=requestor_run_id,
                error_class=type(exc).__name__,
                known_node_classes=known_node_classes,
            )
            if stage == "submit"
            else None
        )
        return ComfyAdapterError(
            f"ComfyUI request failed: HTTP {status_code}",
            retryable=status_code in _COMFY_RETRYABLE_STATUS_CODES,
            status_code=status_code,
            transport_kind="http_status",
            code=diagnostic.code if diagnostic is not None else None,
            diagnostic=diagnostic,
        )
    if isinstance(exc, httpx.TimeoutException):
        return ComfyAdapterError(
            "ComfyUI request failed: timeout",
            retryable=True,
            transport_kind="timeout",
        )
    if isinstance(exc, httpx.ConnectError):
        return ComfyAdapterError(
            "ComfyUI request failed: connect_error",
            retryable=True,
            transport_kind="connect",
        )
    if isinstance(exc, httpx.ReadError):
        return ComfyAdapterError(
            "ComfyUI request failed: read_error",
            retryable=True,
            transport_kind="read",
        )
    if isinstance(exc, httpx.RemoteProtocolError):
        return ComfyAdapterError(
            "ComfyUI request failed: remote_protocol_error",
            retryable=True,
            transport_kind="network",
        )
    if isinstance(exc, httpx.NetworkError):
        return ComfyAdapterError(
            "ComfyUI request failed: network_error",
            retryable=True,
            transport_kind="network",
        )
    return ComfyAdapterError(
        "ComfyUI request failed: transport_error",
        transport_kind="http",
    )


_COMFY_CAPABILITIES_TTL_SECONDS = 300.0
_COMFY_CAPABILITIES_FAILURE_COOLDOWN_SECONDS = 5.0


def _comfy_closed_client_error() -> ComfyAdapterError:
    """Return a bounded retryable error for a closed injected HTTP client."""

    return ComfyAdapterError(
        "ComfyUI HTTP client is closed",
        retryable=True,
        transport_kind="client_closed",
    )


def _is_closed_client_runtime_error(client: Any, error: RuntimeError) -> bool:
    """Recognize only the standard closed-client RuntimeError shape."""

    if not bool(getattr(client, "is_closed", False)):
        return False
    message = str(error).casefold()
    return "client" in message and "closed" in message


def _copy_comfy_adapter_error(error: ComfyAdapterError) -> ComfyAdapterError:
    """Copy a capability refresh error without sharing its traceback state."""

    return ComfyAdapterError(
        str(error),
        retryable=error.retryable,
        status_code=error.status_code,
        transport_kind=error.transport_kind,
        code=getattr(error, "code", None),
        diagnostic=error.diagnostic,
    )


def _copy_comfy_capabilities(capabilities: ComfyCapabilities) -> ComfyCapabilities:
    """Return a caller-owned capability projection.

    ``ComfyCapabilities`` is frozen, but its mapping fields intentionally use
    ordinary dictionaries for compatibility with existing consumers.  A
    cached snapshot therefore needs a fresh outer and inner mapping on every
    return so a caller cannot mutate the shared inventory for later callers.
    """

    return ComfyCapabilities(
        server_version=capabilities.server_version,
        object_info_hash=capabilities.object_info_hash,
        node_classes=tuple(capabilities.node_classes),
        models=tuple(capabilities.models),
        available=capabilities.available,
        node_inputs={
            class_name: tuple(input_names)
            for class_name, input_names in capabilities.node_inputs.items()
        },
        node_input_enums={
            class_name: {
                input_name: tuple(values)
                for input_name, values in inputs.items()
            }
            for class_name, inputs in capabilities.node_input_enums.items()
        },
        mmh3_attestation=capabilities.mmh3_attestation,
        frontend_version=capabilities.frontend_version,
        frontend_required_version=capabilities.frontend_required_version,
        workflow_templates_version=capabilities.workflow_templates_version,
        workflow_templates_required_version=capabilities.workflow_templates_required_version,
        runtime_metadata_source=capabilities.runtime_metadata_source,
        runtime_metadata_hash=capabilities.runtime_metadata_hash,
    )


class HttpComfyAdapter:
    """Minimal async HTTP adapter for ComfyUI's server-owned endpoints."""

    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None, timeout: float = 30.0, allowed_hosts: set[str] | None = None, max_output_bytes: int = 2 * 1024 * 1024 * 1024, mmh3_certification_cache: MMH3CertificationCache | None = None):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("Comfy base URL must be an HTTP(S) origin without query/fragment")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("Comfy base URL has an invalid port") from exc
        host = (parsed.hostname or "").lower().rstrip(".")
        configured = {value.lower().rstrip(".") for value in (allowed_hosts or set())}
        if not self._host_allowed(host, configured):
            raise ValueError("Comfy base URL must be loopback or explicitly allow-listed")
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.timeout = timeout
        if max_output_bytes <= 0:
            raise ValueError("Comfy output cap must be positive")
        self.max_output_bytes = max_output_bytes
        # The cache performs the expensive model hash only on startup/expiry,
        # never once per queued generation.  Tests may inject a deterministic
        # cache; production uses the server-owned environment/path resolver.
        self._mmh3_certification_cache = mmh3_certification_cache or MMH3CertificationCache()
        # Capability inventory is immutable for a short window at the adapter
        # boundary.  Keep one in-flight refresh per event loop: API and worker
        # instances are intentionally independent, and tasks from another
        # loop must never be awaited here.
        self._capabilities_cache: tuple[float, ComfyCapabilities] | None = None
        self._capabilities_failure: tuple[float, ComfyAdapterError] | None = None
        self._capabilities_inflight: dict[asyncio.AbstractEventLoop, asyncio.Task[ComfyCapabilities]] = {}
        self._capabilities_generation = 0
        self._capabilities_state_lock = threading.Lock()

    @staticmethod
    def _host_allowed(host: str, configured: set[str]) -> bool:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            # DNS hostnames are never resolved or accepted.  This prevents a
            # rebinding between validation and the request itself.
            return False
        return str(address) in {"127.0.0.1", "::1"} or any(
            (parsed := _literal_ip(candidate)) is not None and parsed == address
            for candidate in configured
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        diagnostic_stage: str | None = None,
        requestor_run_id: str | None = None,
        known_node_classes: frozenset[str] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        client = self._client or httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout, follow_redirects=False, trust_env=False)
        stage = diagnostic_stage or "request"
        try:
            if bool(getattr(client, "is_closed", False)):
                raise _comfy_closed_client_error()
            # Override an injected client's redirect preference per request;
            # a custom client cannot turn a provider redirect into a success.
            kwargs["follow_redirects"] = False
            response = await client.request(method, path, **kwargs)
            if response.is_redirect or response.history or response.status_code in {301, 302, 303, 307, 308}:
                error = ComfyAdapterError(
                    "ComfyUI redirect is not permitted",
                )
                raise error
            response.raise_for_status()
            return response
        except RuntimeError as exc:
            if _is_closed_client_runtime_error(client, exc):
                raise _comfy_closed_client_error() from None
            raise
        except httpx.HTTPError as exc:
            raise _comfy_http_error(
                exc,
                stage=stage,
                requestor_run_id=requestor_run_id,
                known_node_classes=known_node_classes,
            ) from None
        finally:
            if self._client is None:
                await client.aclose()

    def _discard_finished_capability_tasks(self) -> None:
        """Drop completed tasks, including tasks owned by closed event loops."""

        for loop, task in tuple(self._capabilities_inflight.items()):
            if task.done():
                self._capabilities_inflight.pop(loop, None)

    def _capability_refresh_done(
        self,
        loop: asyncio.AbstractEventLoop,
        task: asyncio.Task[ComfyCapabilities],
    ) -> None:
        """Remove one refresh and consume an unobserved task exception."""

        with self._capabilities_state_lock:
            if self._capabilities_inflight.get(loop) is task:
                self._capabilities_inflight.pop(loop, None)
        if not task.cancelled():
            # ``Task.exception()`` marks a failed task as observed without
            # changing the exception delivered to an active public waiter.
            # This prevents an orphaned task warning when all callers cancel
            # before the shielded refresh completes.
            task.exception()

    async def _refresh_capabilities(self, generation: int) -> ComfyCapabilities:
        """Refresh and cache one full inventory without stale fallback."""

        try:
            capabilities = await self._fetch_capabilities()
        except asyncio.CancelledError:
            # Caller cancellation is deliberately not a provider failure.
            raise
        except ComfyAdapterError as error:
            with self._capabilities_state_lock:
                if generation == self._capabilities_generation:
                    self._capabilities_cache = None
                    self._capabilities_failure = (
                        time.monotonic() + _COMFY_CAPABILITIES_FAILURE_COOLDOWN_SECONDS,
                        _copy_comfy_adapter_error(error),
                    )
            raise
        with self._capabilities_state_lock:
            if generation == self._capabilities_generation:
                self._capabilities_cache = (
                    time.monotonic() + _COMFY_CAPABILITIES_TTL_SECONDS,
                    _copy_comfy_capabilities(capabilities),
                )
                self._capabilities_failure = None
        return capabilities

    def invalidate_capabilities(self) -> None:
        """進行中の取得も含めてキャッシュを無効化する。"""
        with self._capabilities_state_lock:
            self._capabilities_cache = None
            self._capabilities_failure = None
            self._capabilities_generation += 1
            self._capabilities_inflight.clear()

    async def capabilities(self) -> ComfyCapabilities:
        """Return a short-lived full inventory with per-loop singleflight."""

        now = time.monotonic()
        loop = asyncio.get_running_loop()
        cached_capabilities: ComfyCapabilities | None = None
        cached_failure: ComfyAdapterError | None = None
        task: asyncio.Task[ComfyCapabilities] | None = None
        with self._capabilities_state_lock:
            cached = self._capabilities_cache
            if cached is not None:
                expires_at, capabilities = cached
                if now < expires_at:
                    cached_capabilities = capabilities
                else:
                    # An expired success must not be used as a readiness
                    # fallback.
                    self._capabilities_cache = None

            if cached_capabilities is None:
                failure = self._capabilities_failure
                if failure is not None:
                    retry_at, error = failure
                    if now < retry_at:
                        cached_failure = error
                    else:
                        self._capabilities_failure = None

            if cached_capabilities is None and cached_failure is None:
                self._discard_finished_capability_tasks()
                task = self._capabilities_inflight.get(loop)
                if task is None:
                    self._capabilities_generation += 1
                    generation = self._capabilities_generation
                    task = asyncio.create_task(self._refresh_capabilities(generation))
                    self._capabilities_inflight[loop] = task

                    def refresh_done(completed: asyncio.Task[ComfyCapabilities]) -> None:
                        self._capability_refresh_done(loop, completed)

                    task.add_done_callback(refresh_done)

        if cached_capabilities is not None:
            return _copy_comfy_capabilities(cached_capabilities)
        if cached_failure is not None:
            raise _copy_comfy_adapter_error(cached_failure)
        assert task is not None
        # A caller can leave without cancelling the shared HTTP task.  This
        # keeps Comfy's synchronous /object_info work bounded to one request
        # instead of letting a cancelled waiter trigger a second request.
        capabilities = await asyncio.shield(task)
        return _copy_comfy_capabilities(capabilities)

    async def fresh_capabilities(self) -> ComfyCapabilities:
        """実行直前の検証用にキャッシュを使わず inventory を取得する。"""
        return await self._fetch_capabilities()

    async def _fetch_capabilities(self) -> ComfyCapabilities:
        response = await self._request("GET", "/object_info")
        payload = _decode_comfy_mapping(response, "/object_info")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        runtime_metadata: dict[str, str | None] = {}
        try:
            stats_response = await self._request("GET", "/system_stats")
            stats_payload = _decode_comfy_mapping(stats_response, "/system_stats")
            runtime_metadata = _runtime_metadata_from_system_stats(stats_payload)
        except ComfyAdapterError as error:
            if error.transport_kind == "client_closed":
                raise
            # Older/custom servers may not expose system_stats.  Object-info
            # remains useful for node/model capability checks, but readiness
            # must keep the version facts unknown instead of guessing them.
            runtime_metadata = {}
        # Comfy's object-info metadata carries the server-owned model enum
        # values under node input definitions.  Keep this inventory separate
        # from node class names: a node class is not evidence that a model
        # selector is installed.
        model_values: set[str] = set()
        node_inputs: dict[str, tuple[str, ...]] = {}
        node_input_enums: dict[str, dict[str, tuple[str, ...]]] = {}
        model_key = re.compile(r"(?:^|_)(?:model|ckpt|checkpoint|lora|vae|embedding|clip|unet|controlnet|upscale)(?:$|_)", re.I)

        def dynamic_combo_input_names(field_name: str, spec: Any) -> set[str]:
            """Flatten Comfy API dynamic-combo sub-inputs (``parent.child``)."""

            names: set[str] = set()
            if not (
                isinstance(spec, (list, tuple))
                and len(spec) > 1
                and spec[0] == "COMFY_DYNAMICCOMBO_V3"
                and isinstance(spec[1], Mapping)
            ):
                return names
            options = spec[1].get("options")
            if not isinstance(options, list):
                return names
            for option in options:
                if not isinstance(option, Mapping):
                    continue
                nested = option.get("inputs")
                if not isinstance(nested, Mapping):
                    continue
                for section in ("required", "optional"):
                    section_fields = nested.get(section)
                    if not isinstance(section_fields, Mapping):
                        continue
                    for sub_name, sub_spec in section_fields.items():
                        flattened = f"{field_name}.{sub_name}"
                        names.add(flattened)
                        names.update(dynamic_combo_input_names(flattened, sub_spec))
            return names

        combo_values = comfy_combo_values

        for _class_name, raw_info in payload.items():
            if not isinstance(raw_info, Mapping):
                raise ComfyAdapterError("invalid /object_info response")
            raw_inputs = raw_info.get("input")
            if raw_inputs is None:
                continue
            if not isinstance(raw_inputs, Mapping):
                raise ComfyAdapterError("invalid /object_info response")
            input_names: set[str] = set()
            for section in ("required", "optional"):
                fields = raw_inputs.get(section)
                if fields is None:
                    continue
                if not isinstance(fields, Mapping):
                    raise ComfyAdapterError("invalid /object_info response")
                for field_name, spec in fields.items():
                    input_names.add(str(field_name))
                    # V3 AutogrowのAPI入力は親名.prefix_Nへflattenされる。
                    # 実schemaの上限内だけを列挙し、raw object_info/hashは変更しない。
                    if (isinstance(spec, (list, tuple)) and len(spec) > 1
                            and spec[0] == "COMFY_AUTOGROW_V3" and isinstance(spec[1], Mapping)):
                        template = spec[1].get("template")
                        if isinstance(template, Mapping):
                            names = template.get("names")
                            if (isinstance(names, (tuple, list)) and 0 <= len(names) <= 256
                                    and all(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names)
                                    and len(set(names)) == len(names)):
                                input_names.update(f"{field_name}.{name}" for name in names)
                            prefix, maximum = template.get("prefix"), template.get("max")
                            if (isinstance(prefix, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix)
                                    and isinstance(maximum, int) and not isinstance(maximum, bool)
                                    and 0 <= maximum <= 256):
                                input_names.update(f"{field_name}.{prefix}{index}" for index in range(maximum))
                    input_names.update(dynamic_combo_input_names(str(field_name), spec))
                    enum_values = combo_values(spec)
                    if model_key.search(str(field_name)):
                        for value in enum_values:
                            if "/" not in value and "\\" not in value and ".." not in value:
                                model_values.add(value)
                    if enum_values:
                        node_input_enums.setdefault(str(_class_name), {})[str(field_name)] = enum_values
            node_inputs[str(_class_name)] = tuple(sorted(input_names))
        capabilities = ComfyCapabilities(
            server_version=(
                runtime_metadata.get("server_version")
                or str(payload.get("comfyui_version", "unknown"))
            ),
            object_info_hash=hashlib.sha256(encoded).hexdigest(),
            node_classes=tuple(sorted(str(key) for key in payload)),
            models=tuple(sorted(model_values)),
            node_inputs=node_inputs,
            node_input_enums={class_name: dict(fields) for class_name, fields in node_input_enums.items()},
            frontend_version=runtime_metadata.get("frontend_version"),
            frontend_required_version=runtime_metadata.get("frontend_required_version"),
            workflow_templates_version=runtime_metadata.get("workflow_templates_version"),
            workflow_templates_required_version=runtime_metadata.get("workflow_templates_required_version"),
            runtime_metadata_source=runtime_metadata.get("runtime_metadata_source"),
            runtime_metadata_hash=runtime_metadata.get("runtime_metadata_hash"),
        )
        # Do not touch the 690 MB model on runtimes that do not even expose
        # the complete MMH3 node contract.  Once the cheap schema gate passes,
        # the expensive asset check is offloaded and cached by identity.
        if comfy_h3_ultimate_upscale_available(capabilities):
            attestation = await asyncio.to_thread(self._mmh3_certification_cache.snapshot)
            capabilities = ComfyCapabilities(
                server_version=capabilities.server_version,
                object_info_hash=capabilities.object_info_hash,
                node_classes=capabilities.node_classes,
                models=capabilities.models,
                available=capabilities.available,
                node_inputs=capabilities.node_inputs,
                node_input_enums=capabilities.node_input_enums,
                mmh3_attestation=attestation,
                frontend_version=capabilities.frontend_version,
                frontend_required_version=capabilities.frontend_required_version,
                workflow_templates_version=capabilities.workflow_templates_version,
                workflow_templates_required_version=capabilities.workflow_templates_required_version,
                runtime_metadata_source=capabilities.runtime_metadata_source,
                runtime_metadata_hash=capabilities.runtime_metadata_hash,
            )
        return capabilities

    async def submit(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest) -> SubmittedPrompt:
        return await self._submit_reserved_or_new(compiled_graph, manifest, None)

    async def submit_reserved(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest, *, prompt_id: str) -> SubmittedPrompt:
        """永続化済みUUIDで一度だけPOSTする。自動再送は呼出元が禁止する。"""
        from uuid import UUID
        try:
            valid = isinstance(prompt_id, str) and str(UUID(prompt_id)) == prompt_id
        except (ValueError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise ComfyAdapterError("invalid reserved prompt id")
        return await self._submit_reserved_or_new(compiled_graph, manifest, prompt_id)

    async def _submit_reserved_or_new(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest, reserved_prompt_id: str | None) -> SubmittedPrompt:
        graph = _safe_graph(compiled_graph)
        known_node_classes = frozenset(
            str(node.get("class_type"))
            for node in graph.values()
            if isinstance(node, Mapping) and isinstance(node.get("class_type"), str)
        )
        response = await self._request(
            "POST",
            "/prompt",
            diagnostic_stage="submit",
            requestor_run_id=manifest.run_id,
            known_node_classes=known_node_classes,
            json={"prompt": graph, "client_id": manifest.scope.principal_id, **({"prompt_id": reserved_prompt_id} if reserved_prompt_id else {})},
        )
        payload = _decode_comfy_mapping(
            response,
            "/prompt",
            stage="submit",
            requestor_run_id=manifest.run_id,
        )
        prompt_id = payload.get("prompt_id")
        if not isinstance(prompt_id, str):
            raise ComfyAdapterError(
                "ComfyUI did not return a valid prompt_id",
                code="comfy_invalid_response",
                diagnostic=_invalid_response_diagnostic(
                    response,
                    stage="submit",
                    requestor_run_id=manifest.run_id,
                    error_class="MissingPromptId",
                ),
            )
        _validate_prompt_id(prompt_id)
        if reserved_prompt_id is not None and prompt_id != reserved_prompt_id:
            raise ComfyAdapterError("ComfyUI did not preserve the reserved prompt id", code="ph3_submission_uncertain")
        return SubmittedPrompt(prompt_id, utc_now())

    async def submit_utility(
        self,
        compiled_graph: Mapping[str, Any],
        *,
        client_id: str,
    ) -> SubmittedPrompt:
        """Submit a server-owned utility graph without an execution manifest."""

        graph = _safe_graph(compiled_graph)
        known_node_classes = frozenset(
            str(node.get("class_type"))
            for node in graph.values()
            if isinstance(node, Mapping) and isinstance(node.get("class_type"), str)
        )
        if not isinstance(client_id, str) or not re.fullmatch(
            r"prn_[A-Za-z0-9_-]{8,160}",
            client_id,
        ):
            raise ComfyAdapterError("invalid utility prompt client id")
        response = await self._request(
            "POST",
            "/prompt",
            diagnostic_stage="submit",
            known_node_classes=known_node_classes,
            json={"prompt": graph, "client_id": client_id},
        )
        payload = _decode_comfy_mapping(response, "/prompt", stage="submit")
        prompt_id = payload.get("prompt_id")
        if not isinstance(prompt_id, str):
            raise ComfyAdapterError(
                "ComfyUI did not return a valid prompt_id",
                code="comfy_invalid_response",
                diagnostic=_invalid_response_diagnostic(
                    response,
                    stage="submit",
                    requestor_run_id=None,
                    error_class="MissingPromptId",
                ),
            )
        _validate_prompt_id(prompt_id)
        return SubmittedPrompt(prompt_id, utc_now())

    async def progress(self, prompt_id: str) -> Progress:
        _validate_prompt_id(prompt_id)
        history = await self.history(prompt_id)
        if not history:
            return Progress(prompt_id, "queued", 0.0)
        status = history.get("status", {}) if isinstance(history, Mapping) else {}
        if isinstance(status, Mapping):
            provider_state = str(status.get("status_str", ""))
            completed = bool(status.get("completed"))
        else:
            provider_state = str(status)
            completed = provider_state in {"completed", "success", "succeeded"}
        if provider_state in {"canceled", "cancelled", "cancel_requested"}:
            return Progress(prompt_id, "cancelled", 0.0)
        if provider_state in {"error", "failed", "failure"}:
            return Progress(prompt_id, "failed", 0.0)
        return Progress(prompt_id, "succeeded" if completed else "running", 1.0 if completed else 0.0)

    async def queue(self) -> Mapping[str, Any]:
        endpoint = "/api/queue"
        response = await self._request("GET", endpoint)
        payload = _decode_comfy_mapping(response, endpoint)
        for key in ("queue_pending", "queue_running"):
            if key in payload and not isinstance(payload[key], list):
                raise ComfyAdapterError(f"invalid {endpoint} response")
        return payload

    async def cancel(self, prompt_id: str) -> None:
        prompt_id = _validate_prompt_id(prompt_id)
        # Comfy's pinned jobs endpoint performs a prompt-scoped cancellation.
        # Never use the process-global interrupt endpoint or queue-global
        # DELETE fallbacks: another Studio run must remain untouched.
        endpoint = f"/api/jobs/{prompt_id}/cancel"
        response = await self._request("POST", endpoint)
        payload = _decode_comfy_mapping(response, endpoint)
        # ``cancelled=false`` is the provider's idempotent response when the
        # prompt is already terminal; it is still a valid acknowledgement.
        if not isinstance(payload.get("cancelled"), bool):
            raise ComfyAdapterError(f"invalid {endpoint} response")

    @staticmethod
    def _queue_prompt_ids(payload: Mapping[str, Any], key: str) -> set[str]:
        values = payload.get(key, [])
        result: set[str] = set()
        if not isinstance(values, list):
            return result
        for value in values:
            candidate = value
            if isinstance(value, (list, tuple)) and len(value) > 1:
                candidate = value[1]
            if isinstance(candidate, str):
                try:
                    result.add(_validate_prompt_id(candidate))
                except ComfyAdapterError:
                    continue
        return result

    async def history(self, prompt_id: str) -> Mapping[str, Any]:
        endpoint = f"/api/history/{_validate_prompt_id(prompt_id)}"
        response = await self._request("GET", endpoint)
        payload = _decode_comfy_mapping(response, "/api/history")
        value = payload.get(prompt_id, payload)
        if not isinstance(value, Mapping):
            raise ComfyAdapterError("invalid /api/history response")
        result = _normalise_history_outputs(value)
        provider_hash = _history_provider_graph_hash(result)
        if provider_hash is not None:
            result["provider_graph_hash"] = provider_hash
        return result

    async def fetch_history(self, prompt_id: str) -> Mapping[str, Any]:
        """Fetch a history entry with its server-observed prompt graph hash."""

        return await self.history(prompt_id)

    async def fetch_output(self, reference: OutputReference) -> bytes:
        payload = bytearray()
        async for chunk in self.stream_output(reference):
            payload.extend(chunk)
        return bytes(payload)

    @staticmethod
    def _history_output_matches(history: Mapping[str, Any], reference: OutputReference) -> bool:
        outputs = history.get("outputs", {}) if isinstance(history, Mapping) else {}
        if not isinstance(outputs, Mapping):
            return False
        for raw_node_id, node in outputs.items():
            if str(raw_node_id) != reference.node_id or not isinstance(node, Mapping):
                continue
            for key in ("images", "gifs", "videos", "video"):
                values = node.get(key, [])
                if isinstance(values, Mapping):
                    values = [values]
                if not isinstance(values, list):
                    continue
                for item in values:
                    if not isinstance(item, Mapping):
                        continue
                    if (
                        str(item.get("filename", "")) == reference.filename
                        and str(item.get("subfolder", "")) == reference.subfolder
                        and str(item.get("type", "output")) == reference.file_type
                    ):
                        return True
                    poster = item.get("poster")
                    if isinstance(poster, Mapping) and (
                        str(poster.get("filename", "")) == reference.filename
                        and str(poster.get("subfolder", "")) == reference.subfolder
                        and str(poster.get("type", "output")) == reference.file_type
                    ):
                        return True
        return False

    async def stream_output(self, reference: OutputReference, *, max_bytes: int | None = None) -> AsyncIterator[bytes]:
        """Stream a history-bound output while enforcing a hard response cap."""

        _validate_prompt_id(reference.prompt_id)
        reference.relative_query()
        # Bind the opaque /view reference to the history of the same prompt.
        # A filename alone is not an output identity and must never be usable
        # to fetch another prompt's object.
        history = await self.history(reference.prompt_id)
        outputs = history.get("outputs", {}) if isinstance(history, Mapping) else {}
        if not self._history_output_matches(history, reference):
            raise ComfyAdapterError("output reference is not bound to prompt history")
        limit = self.max_output_bytes if max_bytes is None else max_bytes
        if limit <= 0:
            raise ValueError("Comfy output cap must be positive")
        client = self._client or httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout, follow_redirects=False, trust_env=False)
        try:
            async with client.stream("GET", "/api/view", params=reference.query_params(), follow_redirects=False) as response:
                if response.is_redirect or response.history or response.status_code in {301, 302, 303, 307, 308}:
                    raise ComfyAdapterError("ComfyUI redirect is not permitted")
                response.raise_for_status()
                total = 0
                async for chunk in response.aiter_bytes(1024 * 1024):
                    total += len(chunk)
                    if total > limit:
                        raise ComfyAdapterError("Comfy output exceeded configured response cap")
                    yield chunk
        except ComfyAdapterError:
            raise
        except httpx.HTTPError as exc:
            raise _comfy_http_error(exc) from None
        finally:
            if self._client is None:
                await client.aclose()

    async def stream_video_output(self, reference: Any, *, max_bytes: int | None = None) -> AsyncIterator[bytes]:
        """Fetch one typed ``VideoOutputReference`` through the same boundary."""

        from .video_media import VideoOutputReference

        if not isinstance(reference, VideoOutputReference):
            raise ComfyAdapterError("typed video output reference is required")
        history = await self.history(reference.prompt_id)
        try:
            references = VideoOutputReference.from_history(reference.prompt_id, history, node_id=reference.node_id)
        except Exception as exc:
            raise ComfyAdapterError("invalid video output history") from exc
        if reference not in references:
            raise ComfyAdapterError("video output reference is not bound to prompt history")
        generic = OutputReference(reference.prompt_id, reference.node_id, reference.filename, reference.subfolder, reference.file_type)
        async for chunk in self.stream_output(generic, max_bytes=max_bytes):
            yield chunk

    async def fetch_video_output(self, reference: Any, *, max_bytes: int | None = None) -> bytes:
        payload = bytearray()
        async for chunk in self.stream_video_output(reference, max_bytes=max_bytes):
            payload.extend(chunk)
        return bytes(payload)

    async def _stage_input(self, filename: str, data: bytes, mime: str) -> str:
        safe_name = _safe_upload_basename(filename)
        if not data:
            raise ComfyAdapterError("empty Comfy upload payload")
        response = await self._request(
            "POST",
            "/upload/image",
            files={"image": (safe_name, data, mime or "application/octet-stream")},
            data={"type": "input", "overwrite": "true"},
        )
        payload = _decode_comfy_mapping(response, "/upload/image")
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise ComfyAdapterError("ComfyUI did not return an upload name")
        return _safe_upload_basename(name)

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._stage_input(filename, data, mime or "image/png")

    async def stage_video_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._stage_input(filename, data, mime or "video/mp4")

    async def stage_audio_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._stage_input(filename, data, mime or "audio/wav")


@dataclass
class _FakePrompt:
    graph: dict[str, Any]
    status: str = "queued"
    canceled: bool = False
    outputs: dict[str, bytes] = field(default_factory=dict)


class FakeComfyAdapter:
    """Deterministic adapter for fake queue and state-transition evidence."""

    def __init__(
        self,
        *,
        auto_complete: bool = True,
        output: bytes = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154789c636060f80f00010301000889c2ec0000000049454e44ae426082"),
        lora_names: tuple[str, ...] = (),
        unet_names: tuple[str, ...] = (),
        checkpoint_names: tuple[str, ...] = (),
        sampler_names: tuple[str, ...] = (),
        scheduler_names: tuple[str, ...] = (),
        checkpoints: tuple[str, ...] | None = None,
        samplers: tuple[str, ...] | None = None,
        schedulers: tuple[str, ...] | None = None,
        h3_folder_names: tuple[str, ...] | None = None,
        h3_diffusion_model_root: str | Path | None = None,
        diffusion_search_roots: Sequence[str | Path] | None = None,
        h3_lora_folder_names: tuple[str, ...] | None = None,
        h3_lora_model_root: str | Path | None = None,
        lora_search_roots: Sequence[str | Path] | None = None,
        mmh3_attestation: MMH3UpscaleAttestation | None = None,
        frontend_version: str | None = None,
        frontend_required_version: str | None = None,
        workflow_templates_version: str | None = None,
        workflow_templates_required_version: str | None = None,
        runtime_metadata_source: str | None = None,
        runtime_metadata_hash: str | None = None,
        extra_node_classes: Sequence[str] = (),
        extra_node_input_enums: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
        model_patch_attestations: Mapping[str, ComfyModelPatchAttestation] | None = None,
    ):
        self.auto_complete = auto_complete
        self.output = output
        self.lora_names = lora_names
        self.unet_names = unet_names
        self.checkpoint_names = checkpoints if checkpoints is not None else checkpoint_names
        self.sampler_names = samplers if samplers is not None else sampler_names
        self.scheduler_names = schedulers if schedulers is not None else scheduler_names
        self.h3_folder_names = h3_folder_names
        self.h3_diffusion_model_root = Path(h3_diffusion_model_root) if h3_diffusion_model_root is not None else None
        self._diffusion_search_roots = tuple(Path(item) for item in diffusion_search_roots) if diffusion_search_roots is not None else None
        self.h3_lora_folder_names = h3_lora_folder_names
        self.h3_lora_model_root = Path(h3_lora_model_root) if h3_lora_model_root is not None else None
        self._lora_search_roots = tuple(Path(item) for item in lora_search_roots) if lora_search_roots is not None else None
        self.mmh3_attestation = mmh3_attestation
        self.frontend_version = frontend_version
        self.frontend_required_version = frontend_required_version
        self.workflow_templates_version = workflow_templates_version
        self.workflow_templates_required_version = workflow_templates_required_version
        self.runtime_metadata_source = runtime_metadata_source
        self.runtime_metadata_hash = runtime_metadata_hash
        self.extra_node_classes = tuple(str(value) for value in extra_node_classes)
        self.extra_node_input_enums = {
            str(class_name): {
                str(input_name): tuple(str(item) for item in values)
                for input_name, values in inputs.items()
            }
            for class_name, inputs in (extra_node_input_enums or {}).items()
        }
        self.model_patch_attestations = dict(model_patch_attestations or {})
        self.prompts: dict[str, _FakePrompt] = {}
        self.submit_count = 0
        self.cancel_count = 0
        self.staged_inputs: dict[str, bytes] = {}

    def h3_folder_relatives(self) -> tuple[str, ...]:
        """Injected H3 folder inventory. Never scans a real machine model tree."""

        if self.h3_folder_names is not None:
            found = [safe for raw in self.h3_folder_names if (safe := _safe_h3_relative(raw))]
            return tuple(sorted(set(found), key=str.casefold))
        if self.h3_diffusion_model_root is not None:
            return list_h3_diffusion_model_relatives(self.h3_diffusion_model_root)
        return ()

    def diffusion_models_search_roots(self) -> tuple[Path, ...] | None:
        """Injected Comfy search order. None means the caller should reconstruct."""

        return self._diffusion_search_roots

    def h3_lora_folder_relatives(self) -> tuple[str, ...]:
        """Injected H3 LoRA inventory. Never scans a real machine model tree."""

        if self.h3_lora_folder_names is not None:
            found = [safe for raw in self.h3_lora_folder_names if (safe := _safe_h3_relative(raw))]
            return tuple(sorted(set(found), key=str.casefold))
        if self.h3_lora_model_root is not None:
            return list_h3_lora_relatives(self.h3_lora_model_root)
        return ()

    def h3_lora_relatives(self) -> tuple[str, ...]:
        """Compatibility alias for H3 LoRA inventory injection."""

        return self.h3_lora_folder_relatives()

    def lora_search_roots(self) -> tuple[Path, ...] | None:
        """Injected Comfy LoRA search order. None means reconstruct it."""

        return self._lora_search_roots

    async def capabilities(self) -> ComfyCapabilities:
        enums: dict[str, dict[str, tuple[str, ...]]] = {
            class_name: dict(inputs)
            for class_name, inputs in self.extra_node_input_enums.items()
        }
        classes = ["FakeSampler", *self.extra_node_classes]
        if self.model_patch_attestations:
            enums.setdefault("ModelPatchLoader", {})["name"] = tuple(
                self.model_patch_attestations
            )
            if "ModelPatchLoader" not in classes:
                classes.append("ModelPatchLoader")
        if self.lora_names:
            enums["LoraLoaderModelOnly"] = {"lora_name": tuple(self.lora_names)}
            classes.append("LoraLoaderModelOnly")
        if self.unet_names:
            enums["UNETLoader"] = {"unet_name": tuple(self.unet_names)}
            classes.append("UNETLoader")
        if self.checkpoint_names:
            enums["CheckpointLoaderSimple"] = {"ckpt_name": tuple(self.checkpoint_names)}
            classes.append("CheckpointLoaderSimple")
            # A checkpoint-enabled fake models the standard still-image
            # runtime as well as its live inventory, so binder tests do not
            # need to hand-author six unrelated node classes.
            for class_name in ("CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"):
                if class_name not in classes:
                    classes.append(class_name)
        if self.sampler_names or self.scheduler_names:
            sampler_fields: dict[str, tuple[str, ...]] = {}
            if self.sampler_names:
                sampler_fields["sampler_name"] = tuple(self.sampler_names)
            if self.scheduler_names:
                sampler_fields["scheduler"] = tuple(self.scheduler_names)
            enums["KSampler"] = sampler_fields
            classes.append("KSampler")
        return ComfyCapabilities(
            "fake",
            hashlib.sha256(b"fake-object-info").hexdigest(),
            tuple(dict.fromkeys(classes)),
            available=bool(self.lora_names or self.unet_names or self.checkpoint_names or self.sampler_names or self.scheduler_names),
            node_input_enums=enums,
            mmh3_attestation=self.mmh3_attestation,
            frontend_version=self.frontend_version,
            frontend_required_version=self.frontend_required_version,
            workflow_templates_version=self.workflow_templates_version,
            workflow_templates_required_version=self.workflow_templates_required_version,
            runtime_metadata_source=self.runtime_metadata_source,
            runtime_metadata_hash=self.runtime_metadata_hash,
        )

    def model_patch_attestation(
        self,
        model_patch_name: str,
    ) -> ComfyModelPatchAttestation | None:
        return self.model_patch_attestations.get(model_patch_name)

    async def _submit_graph(self, compiled_graph: Mapping[str, Any]) -> SubmittedPrompt:
        graph = _safe_graph(compiled_graph)
        prompt_id = f"fake-{secrets.token_urlsafe(12)}"
        prompt = _FakePrompt(graph)
        if str(graph.get("media") or graph.get("media_kind", "")).lower() == "video":
            from .video_media import FAKE_VIDEO_BYTES

            prompt.outputs["0"] = FAKE_VIDEO_BYTES
        else:
            prompt.outputs["0"] = self.output
        self.prompts[prompt_id] = prompt
        self.submit_count += 1
        if self.auto_complete:
            await asyncio.sleep(0)
            prompt.status = "succeeded"
        return SubmittedPrompt(prompt_id, utc_now())

    async def submit(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest) -> SubmittedPrompt:
        del manifest
        return await self._submit_graph(compiled_graph)

    async def submit_reserved(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest, *, prompt_id: str) -> SubmittedPrompt:
        from uuid import UUID
        try:
            valid = isinstance(prompt_id, str) and str(UUID(prompt_id)) == prompt_id and prompt_id not in self.prompts
        except (ValueError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise ComfyAdapterError("invalid or reused reserved prompt id")
        submitted = await self.submit(compiled_graph, manifest)
        self.prompts[prompt_id] = self.prompts.pop(submitted.prompt_id)
        return SubmittedPrompt(prompt_id, submitted.submitted_at)

    async def submit_utility(
        self,
        compiled_graph: Mapping[str, Any],
        *,
        client_id: str,
    ) -> SubmittedPrompt:
        if not isinstance(client_id, str) or not re.fullmatch(
            r"prn_[A-Za-z0-9_-]{8,160}",
            client_id,
        ):
            raise ComfyAdapterError("invalid utility prompt client id")
        graph = _safe_graph(compiled_graph)
        prompt_id = f"fake-{secrets.token_urlsafe(12)}"
        prompt = _FakePrompt(graph)
        save_nodes = [
            str(node_id)
            for node_id, node in graph.items()
            if isinstance(node, Mapping) and node.get("class_type") == "SaveImage"
        ]
        if save_nodes:
            for node_id in save_nodes:
                prompt.outputs[node_id] = self.output
        else:
            prompt.outputs["0"] = self.output
        self.prompts[prompt_id] = prompt
        self.submit_count += 1
        if self.auto_complete:
            await asyncio.sleep(0)
            prompt.status = "succeeded"
        return SubmittedPrompt(prompt_id, utc_now())

    async def progress(self, prompt_id: str) -> Progress:
        prompt = self.prompts.get(prompt_id)
        if prompt is None:
            raise ComfyAdapterError("unknown fake prompt")
        # Provider adapters may use the US spelling internally, but the Studio
        # contract exposes one canonical status value.
        return Progress(prompt_id, "cancelled" if prompt.canceled else prompt.status, 1.0 if prompt.status == "succeeded" else 0.0)

    async def queue(self) -> Mapping[str, Any]:
        queued = [prompt_id for prompt_id, prompt in self.prompts.items() if prompt.status == "queued"]
        running = [prompt_id for prompt_id, prompt in self.prompts.items() if prompt.status == "running"]
        return {"queue_pending": queued, "queue_running": running}

    async def cancel(self, prompt_id: str) -> None:
        prompt = self.prompts.get(prompt_id)
        if prompt is None:
            return
        active = [key for key, value in self.prompts.items() if value.status in {"queued", "running"}]
        if prompt.status == "queued":
            prompt.canceled = True
            prompt.status = "cancelled"
            self.cancel_count += 1
            return
        if prompt.status == "running":
            if len([key for key in active if self.prompts[key].status == "running"]) != 1:
                raise ComfyAdapterError("refusing fake global interrupt while another prompt is running")
            prompt.canceled = True
            prompt.status = "cancelled"
            self.cancel_count += 1

    async def history(self, prompt_id: str) -> Mapping[str, Any]:
        prompt = self.prompts.get(prompt_id)
        if prompt is None:
            return {}
        is_video = str(prompt.graph.get("media") or prompt.graph.get("media_kind", "")).lower() == "video"
        if is_video:
            filename = f"fake-{prompt_id}.mp4"
            entry = {
                "filename": filename,
                "subfolder": f"fake/{prompt_id}",
                "type": "output",
                "format": "video/mp4",
                "mime_type": "video/mp4",
                "width": 640,
                "height": 360,
                "duration_ms": 1500,
                "has_audio": False,
            }
            outputs = {node_id: {"gifs": [entry], "videos": [entry], "images": [entry]} for node_id in prompt.outputs}
        else:
            outputs = {node_id: {"images": [{"filename": f"fake-{prompt_id}.png", "subfolder": "", "type": "output"}]}
                       for node_id in prompt.outputs}
        return {
            "status": {"completed": prompt.status == "succeeded", "status_str": prompt.status},
            "outputs": outputs,
            "provider_graph_hash": hashlib.sha256(json.dumps(prompt.graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        }

    async def fetch_output(self, reference: OutputReference) -> bytes:
        reference.relative_query()
        prompt = self.prompts.get(reference.prompt_id)
        expected_filename = f"fake-{reference.prompt_id}.png"
        if (
            prompt is not None
            and reference.node_id in prompt.outputs
            and reference.filename == expected_filename
            and reference.subfolder == ""
            and reference.file_type == "output"
        ):
            return prompt.outputs[reference.node_id]
        raise ComfyAdapterError("unknown fake output")

    async def stream_video_output(self, reference: Any, *, max_bytes: int | None = None) -> AsyncIterator[bytes]:
        from .video_media import VideoOutputReference

        if not isinstance(reference, VideoOutputReference):
            raise ComfyAdapterError("typed video output reference is required")
        history = await self.history(reference.prompt_id)
        refs = VideoOutputReference.from_history(reference.prompt_id, history, node_id=reference.node_id)
        if reference not in refs:
            raise ComfyAdapterError("unknown fake video output")
        prompt = self.prompts.get(reference.prompt_id)
        if prompt is None:
            raise ComfyAdapterError("unknown fake prompt")
        payload = prompt.outputs.get(reference.node_id)
        if payload is None:
            raise ComfyAdapterError("unknown fake video output")
        limit = max_bytes if max_bytes is not None else len(payload)
        if len(payload) > limit:
            raise ComfyAdapterError("fake output exceeded configured response cap")
        yield payload

    async def fetch_video_output(self, reference: Any, *, max_bytes: int | None = None) -> bytes:
        payload = bytearray()
        async for chunk in self.stream_video_output(reference, max_bytes=max_bytes):
            payload.extend(chunk)
        return bytes(payload)

    async def _stage_input(self, filename: str, data: bytes, mime: str) -> str:
        safe_name = _safe_upload_basename(filename)
        self.staged_inputs[safe_name] = bytes(data)
        return safe_name

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._stage_input(filename, data, mime)

    async def stage_video_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._stage_input(filename, data, mime)

    async def stage_audio_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._stage_input(filename, data, mime)


class UnavailableComfyAdapter:
    """Fail-closed production adapter when no Comfy endpoint is configured.

    ``FakeComfyAdapter`` remains available only to explicit fake/dev fixtures.
    The production ``create_app`` path uses this adapter rather than silently
    fabricating queue/output state when ``GENERATION_STUDIO_COMFY_URL`` is
    missing.
    """

    async def capabilities(self) -> ComfyCapabilities:
        return ComfyCapabilities(
            server_version="unconfigured",
            object_info_hash="",
            available=False,
        )

    async def _raise(self) -> Any:
        raise ComfyAdapterError("ComfyUI runtime is not configured")

    async def submit(self, compiled_graph: Mapping[str, Any], manifest: ExecutionManifest) -> SubmittedPrompt:
        return await self._raise()

    async def submit_utility(
        self,
        compiled_graph: Mapping[str, Any],
        *,
        client_id: str,
    ) -> SubmittedPrompt:
        del compiled_graph, client_id
        return await self._raise()

    async def progress(self, prompt_id: str) -> Progress:
        return await self._raise()

    async def queue(self) -> Mapping[str, Any]:
        return await self._raise()

    async def cancel(self, prompt_id: str) -> None:
        await self._raise()

    async def history(self, prompt_id: str) -> Mapping[str, Any]:
        return await self._raise()

    async def fetch_output(self, reference: OutputReference) -> bytes:
        return await self._raise()

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._raise()

    async def stage_video_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._raise()

    async def stage_audio_input(self, filename: str, data: bytes, mime: str) -> str:
        return await self._raise()


__all__ = [
    "ComfyAdapter",
    "ComfyAdapterError",
    "ComfyCapabilities",
    "ComfyErrorDiagnostic",
    "ComfyModelPatchAttestation",
    "MMH3CertificationCache",
    "MMH3UpscaleAttestation",
    "MMH3_COMFY_CORE_GIT_COMMIT",
    "MMH3_UPSCALE_CERTIFIED_ENV",
    "MMH3_UPSCALE_CERTIFIED_PROFILE",
    "MMH3_UPSCALE_MODEL_NAME",
    "MMH3_UPSCALE_MODEL_SHA256",
    "MMH3_UPSCALE_MODEL_HASH",
    "MMH3_UPSCALE_MODEL_SIZE",
    "MMH3_UPSCALE_NODE_GIT_COMMIT",
    "MMH3_UPSCALE_NODE_COMMIT",
    "MMH3_UPSCALE_NODE_ROOT_ENV",
    "MMH3_UPSCALE_MODEL_PATH_ENV",
    "MMH3_UPSCALE_MODEL_ROOT_ENV",
    "MMH3_UPSCALE_REQUIRED_INPUTS",
    "ComfyCheckpointOption",
    "ComfyLoraOption",
    "ComfySamplerOption",
    "ComfySchedulerOption",
    "ComfyUnetOption",
    "FakeComfyAdapter",
    "HttpComfyAdapter",
    "UnavailableComfyAdapter",
    "OutputReference",
    "Progress",
    "SubmittedPrompt",
    "VideoComfyAdapter",
    "apply_h3_unet_name",
    "comfy_h3_ultimate_upscale_certified",
    "comfy_h3_ultimate_upscale_available",
    "comfy_h3_lora_name_for_adapter",
    "comfy_h3_lora_options",
    "comfy_h3_lora_candidates",
    "ComfyH3LoraCandidate",
    "comfy_h3_unet_name_for_model",
    "comfy_h3_unet_options",
    "comfy_lora_adapter_id",
    "comfy_lora_name_for_adapter",
    "comfy_lora_options",
    "comfy_checkpoint_id",
    "comfy_checkpoint_model_id",
    "comfy_checkpoint_name_for_model",
    "comfy_checkpoint_opaque_id",
    "comfy_checkpoint_options",
    "comfy_sampler_name_for_option",
    "comfy_sampler_option_id",
    "comfy_sampler_options",
    "comfy_scheduler_name_for_option",
    "comfy_scheduler_option_id",
    "comfy_scheduler_options",
    "comfy_unet_model_id",
    "comfy_unet_name_for_model",
    "comfy_unet_options",
    "diffusion_enum_resolves_under_h3",
    "h3_lora_relatives_for_adapter",
    "h3_folder_relatives_for_adapter",
    "inject_h3_lora",
    "inject_h3_loras",
    "list_h3_diffusion_model_relatives",
    "list_h3_lora_relatives",
    "lora_enum_resolves_under_h3",
    "reconstruct_diffusion_models_search_roots",
    "reconstruct_lora_search_roots",
    "reconstruct_model_patch_search_roots",
    "resolve_comfy_diffusion_enum_file",
    "resolve_comfy_lora_enum_file",
    "resolve_comfy_model_patch_enum_file",
    "comfy_model_patch_attestation",
    "resolve_h3_diffusion_model_root",
    "resolve_h3_diffusion_model_roots",
    "resolve_h3_lora_model_root",
    "resolve_h3_lora_model_roots",
]

