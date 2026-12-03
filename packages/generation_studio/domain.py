"""Pure domain contracts and invariants for the Studio Foundation.

The domain module is intentionally persistence-agnostic.  It is used by the
HTTP process and the worker so that scope and state-transition rules cannot
drift between the two processes.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import re
import secrets
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Literal, Mapping
from urllib.parse import parse_qsl, urlparse

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from .anima_reference import AnimaReferencePatchIdentity
from .creative_prompt import GenerationPromptPin
from .flux3_klein_profiles import is_flux3_klein_selection
from .image_save_settings import ImageSaveSettings
from .image_semantics import (
    IMAGE_MAX_GENERIC_REFERENCES,
    IMAGE_MAX_TOTAL_INPUT_ASSETS,
    ImageGenerationSemantics,
)

IMAGE_RUN_PURPOSES = frozenset(
    {
        "image_generation",
        "body_repair",
    }
)

# Server-owned lifecycle states for provider-backed media generation.  These
# values are persisted on the shared Run row so a worker restart can decide
# whether it is allowed to submit a request or must only reconcile an existing
# provider task.  ``submit_uncertain`` is deliberately explicit: it records
# the POST/task-id crash window and is never an instruction to retry the POST.
PROVIDER_GENERATION_STATES = frozenset(
    {
        "submitting",
        "submit_uncertain",
        "queued",
        "submitted",
        "processing",
        "succeeded",
        "failed",
        "cancelled",
    }
)

_CREATION_ARTIFACT_PIN_ID = re.compile(r"^(?:art|pdr|vpl)_[A-Za-z0-9_-]{8,160}$")
_CREATION_ARTIFACT_REVISION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{7,175}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


class H3GenerationMethod(StrEnum):
    """Persisted H3 sampling method; Relay remains a separate profile flag."""

    STANDARD = "h3"
    TURBO = "h3_turbo"
    PIKA_FLEX = "pika_h3_flex"
    FAST_TAIL = "h3_fast_tail"


class H3TurboSettings(BaseModel):
    """The fixed Turbo recipe, independent of runtime availability."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    steps: Literal[4, 6, 8] = 6
    strength: Literal[1.0] = 1.0
    low_vram: Literal[False] = False

    @model_validator(mode="before")
    @classmethod
    def strict_recipe(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            if "steps" in value and (type(value["steps"]) is not int or value["steps"] not in (4, 6, 8)):
                raise ValueError("Turbo steps must be 4, 6 or 8")
            if "strength" in value and (type(value["strength"]) not in (int, float) or value["strength"] != 1):
                raise ValueError("Turbo strength must be 1")
            if "low_vram" in value and value["low_vram"] is not False:
                raise ValueError("Turbo low_vram must be false")
        return value


def _is_independent_h3_prompt_pin(prompt_pin: GenerationPromptPin | None) -> bool:
    """Return whether a prompt pin belongs to the independent H3 lineage.

    H3 prompt pins identify an ``h3p_`` revision, while the optional creation
    pin identifies the linked PromptDraft (normally a ``pdr_`` video).  The
    two envelopes intentionally coexist in one run and must not be compared
    as if they identified the same artifact.  The H3 prompt-pin model owns
    the complete shape validation; this additional check requires the H3
    artifact/revision prefixes before selecting that ownership exception.
    """

    return (
        prompt_pin is not None
        and prompt_pin.source == "h3_revision"
        and prompt_pin.media == "h3"
        and isinstance(prompt_pin.artifact_id, str)
        and prompt_pin.artifact_id.startswith("h3p_")
        and prompt_pin.revision_id.startswith("h3r_")
        and isinstance(prompt_pin.canonical_prompt, Mapping)
        and prompt_pin.canonical_prompt.get("kind") in {"h3_base", "h3_reference"}
    )


def _is_independent_video_prompt_pin(prompt_pin: GenerationPromptPin | None) -> bool:
    """通常VideoPlanの実行revisionとProjectの所有revisionを別々に保持する。"""
    return (
        prompt_pin is not None
        and prompt_pin.source == "assistant_revision"
        and prompt_pin.media == "video"
        and isinstance(prompt_pin.artifact_id, str)
        and prompt_pin.artifact_id.startswith("vpl_")
        and prompt_pin.revision_id.startswith("prv_")
    )


def normalize_creation_artifact_pin(
    value: Any,
    *,
    prompt_pin: Mapping[str, Any] | GenerationPromptPin | None = None,
    default_media: str | None = None,
) -> dict[str, str] | None:
    """Validate and normalize a Generate-time Project Creation identity.

    The helper is deliberately persistence-agnostic: API paths resolve the
    identity against Assistant/PromptDraft first, while Run repositories use
    this structural gate to ensure only an opaque, checksum-pinned envelope
    can enter durable ``request_json``.  A legacy ``prompt_pin`` carries the
    same identity and is accepted as a compatibility fallback.
    """

    validated_prompt_pin: GenerationPromptPin | None = None
    if prompt_pin is not None:
        try:
            validated_prompt_pin = GenerationPromptPin.model_validate(prompt_pin)
        except (TypeError, ValueError) as exc:
            raise ValueError("prompt_pin is invalid") from exc

    raw: Mapping[str, Any] | None
    if value is None:
        raw = None
        if validated_prompt_pin is not None:
            candidate = {
                "artifact_id": validated_prompt_pin.artifact_id,
                "revision_id": validated_prompt_pin.revision_id,
                "revision_checksum": validated_prompt_pin.revision_checksum,
                "media": validated_prompt_pin.media or default_media,
            }
            if all(item is not None for item in candidate.values()) and candidate.get("media") in {"image", "video"}:
                raw = candidate
    elif isinstance(value, Mapping):
        raw = value
    else:
        raise ValueError("creation_artifact_pin must be an object")
    if raw is None:
        return None
    artifact_id = raw.get("artifact_id")
    revision_id = raw.get("revision_id")
    checksum = raw.get("revision_checksum")
    media = raw.get("media")
    if not isinstance(artifact_id, str) or not _CREATION_ARTIFACT_PIN_ID.fullmatch(artifact_id):
        raise ValueError("creation_artifact_pin artifact_id is invalid")
    if not isinstance(revision_id, str) or not _CREATION_ARTIFACT_REVISION_ID.fullmatch(revision_id):
        raise ValueError("creation_artifact_pin revision_id is invalid")
    if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
        raise ValueError("creation_artifact_pin revision_checksum is invalid")
    if media is not None and media not in {"image", "video"}:
        raise ValueError("creation_artifact_pin media is invalid")
    independent_video = (
        artifact_id.startswith("pdr_")
        and media == "video"
        and _is_independent_video_prompt_pin(validated_prompt_pin)
    )
    if validated_prompt_pin is not None and not (_is_independent_h3_prompt_pin(validated_prompt_pin) or independent_video):
        for key, expected in (("artifact_id", artifact_id), ("revision_id", revision_id), ("revision_checksum", checksum), ("media", media)):
            observed = getattr(validated_prompt_pin, key)
            if observed is not None and observed != expected:
                raise ValueError("creation_artifact_pin does not match prompt_pin")
    normalized = {
        "artifact_id": artifact_id,
        "revision_id": revision_id,
        "revision_checksum": checksum,
    }
    if media is not None:
        normalized["media"] = media
    return normalized


def _validate_body_repair_image_contract(
    *,
    semantics: ImageGenerationSemantics,
    input_asset_ids: tuple[str, ...],
) -> None:
    """Validate the strict semantic subset executable by Body Repair."""

    if semantics.image_to_image is not None:
        raise ValueError("body_repair must not carry image_to_image semantics")
    if semantics.characters:
        raise ValueError("body_repair must not carry character semantics")
    if semantics.vibes:
        raise ValueError("body_repair must not carry vibe semantics")

    inpaint = semantics.inpaint
    if inpaint is None:
        raise ValueError("body_repair requires canonical inpaint semantics")
    if inpaint.add_original_image is not True:
        raise ValueError("body_repair must preserve the original image")

    required = {
        inpaint.asset_id,
        inpaint.mask_asset_id,
    }
    actual = set(input_asset_ids)
    if actual != required:
        raise ValueError(
            "body_repair input assets must be exactly the canonical "
            "inpaint source and mask"
        )


class DomainError(Exception):
    """Base class for expected domain failures."""


class ScopeViolation(DomainError):
    """Raised when an object is outside the caller's resolved scope."""


class AssetMediaMismatch(DomainError, ValueError):
    """Raised when an image-only asset resolver receives a non-image asset."""


class InvalidTransition(DomainError):
    """Raised for a run transition that is not legal."""


class FencingError(DomainError):
    """Raised when a stale worker attempts to mutate a run."""


class IdempotencyConflict(DomainError):
    """The same idempotency key was reused with a different request body."""


# The worker can still query the bound Comfy execution after either limit.
COMFY_POLL_LIMIT_REASONS = frozenset({"comfy_progress_timeout", "comfy_poll_attempt_limit"})


class RunStatus(StrEnum):
    DRAFT = "draft"
    QUEUED = "queued"
    CLAIMED = "claimed"
    RUNNING = "running"
    OUTPUT_PENDING = "output_pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    QUARANTINED = "quarantined"


class AttemptStatus(StrEnum):
    CLAIMED = "claimed"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STALE = "stale"


class MembershipRole(StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"
    WORKER = "worker"


class AssetState(StrEnum):
    UPLOADING = "uploading"
    READY = "ready"
    QUARANTINED = "quarantined"
    TRASHED = "trashed"


class OutputDecision(StrEnum):
    GOOD = "Good"
    MAYBE = "Maybe"
    NEEDS_REVISION = "Needs Revision"
    REJECT = "Reject"
    FAVORITE = "Favorite"
    WINNER = "Winner"


class ProvenanceKind(StrEnum):
    EXACT = "exact"
    PARSED = "parsed"
    INFERRED = "inferred"
    USER_SPECIFIED = "user-specified"


class SourceRefType(StrEnum):
    ASSET = "asset"
    OUTPUT_VERSION = "output_version"
    IDENTITY_VERSION = "identity_version"
    PATTERN_VERSION = "pattern_version"


class ReturnMode(StrEnum):
    JSON = "json"
    REDIRECT = "redirect"
    SSE = "sse"
    # Backward-compatible names are aliases of the canonical wire values.
    POLL = "json"
    WEBHOOK = "redirect"
    DEEP_LINK = "sse"


_OPAQUE_ID = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_IDEMPOTENCY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_EVENT_CURSOR = re.compile(r"^cur_[0-9]{20}$")
_SECRET_KEYS = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:access[_-]?token|token|secret|password|cookie|authorization|api[_-]?key|credential)(?:$|[^A-Za-z0-9])",
    re.I,
)
_RECOMMENDATION_REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_RECOMMENDATION_QUERY_SECRET = re.compile(
    r"(?:token|secret|password|cookie|authorization|api[_-]?key|access[_-]?token|private[_-]?key|session|(?:^|[_-])key$|(?:^|[_-])auth(?:entication)?$)",
    re.I,
)
_ABSOLUTE_PATH = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$))")


class _FrozenSettings(dict[str, Any]):
    """A JSON-shaped mapping that cannot be mutated after validation.

    Pydantic's ``frozen=True`` protects model attributes, but it intentionally
    does not deep-freeze dictionaries/lists held by those attributes.  Image
    generation settings are part of the execution pin, so keeping a normal
    mutable dict here would allow a caller to change a completed run's
    semantic selection in-place.  This small dict subclass remains JSON
    serializable while rejecting all mutating operations; list values are
    normalized to tuples by :func:`_freeze_image_setting` below.
    """

    __slots__ = ()

    def _immutable(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise TypeError("image execution settings are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable

    def __deepcopy__(self, memo: dict[int, Any]) -> "_FrozenSettings":
        cloned = type(self)()
        memo[id(self)] = cloned
        for key, value in self.items():
            dict.__setitem__(cloned, key, deepcopy(value, memo))
        return cloned


def _freeze_image_setting(value: Any, *, path: str) -> Any:
    """Validate and freeze one JSON-safe image setting value.

    Catalog controls are intentionally shallow: values are scalar controls or
    lists of scalar options.  Nested arbitrary objects are rejected so a
    browser cannot smuggle provider payloads, credentials, graphs, or paths
    through the immutable manifest selection.
    """

    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str):
            _validate_safe_string(value)
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"image setting {path} must be finite")
        return value
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise ValueError(f"image setting {path} has too many values")
        return tuple(_freeze_image_setting(item, path=f"{path}/{index}") for index, item in enumerate(value))
    raise ValueError(f"image setting {path} must be a JSON scalar or scalar list")


def _freeze_image_settings(value: Mapping[str, Any] | None) -> _FrozenSettings:
    if value is None:
        return _FrozenSettings()
    if not isinstance(value, Mapping):
        raise ValueError("image execution settings must be an object")
    if len(value) > 128:
        raise ValueError("image execution settings contain too many controls")
    frozen: dict[str, Any] = {}
    for key, child in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,79}", key):
            raise ValueError("image execution setting names are invalid")
        if _SECRET_KEYS.search(key) or re.search(r"(?:provider|external[_-]?model|api[_-]?model|workflow|graph|(?:absolute|filesystem)[_-]?path|checkpoint[_-]?path)", key, re.I):
            raise ValueError(f"secret-like field is not accepted: /settings/{key}")
        frozen[key] = _freeze_image_setting(child, path=f"/settings/{key}")
    # Build the dict before exposing it as ``_FrozenSettings``.  Calling the
    # dict constructor bypasses the subclass's mutator overrides.
    return _FrozenSettings(frozen)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def opaque_id(prefix: str) -> str:
    """Issue an opaque public identifier; raw UUIDs are never API identifiers."""

    if not re.fullmatch(r"[a-z][a-z0-9]{1,15}", prefix):
        raise ValueError("invalid opaque id prefix")
    return f"{prefix}_{secrets.token_urlsafe(18)}"


def request_id() -> str:
    return opaque_id("req")


def event_cursor(sequence: int) -> str:
    """Encode a monotonic database/fake event sequence for public SSE replay."""

    if sequence < 0 or sequence >= 10**20:
        raise ValueError("event sequence is outside cursor range")
    return f"cur_{sequence:020d}"


def parse_event_cursor(cursor: str | None) -> int | None:
    if cursor is None:
        return None
    if not _EVENT_CURSOR.fullmatch(cursor):
        raise ValueError("invalid event cursor")
    return int(cursor[4:])


def hash_token(token: str, pepper: str) -> str:
    """Return a non-reversible token digest suitable for database storage."""

    if not token or len(token) < 20:
        raise ValueError("token is too short")
    return hmac.new(pepper.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


def body_digest(body: Any) -> str:
    """Stable request digest for idempotency conflict detection."""

    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_previs_video_request(
    request: Mapping[str, Any], *, input_asset_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """プレビズ工程の immutable 入力・承認を Run/manifest 共通で検査する。

    scope と CAS の実在性、送信時の見積有効期限は service/worker が再確認する。
    保存済み結果の回収を妨げないよう、ここでは時刻に依存しない整合性を守る。
    """
    from .previs_video import (
        FACELESS_PRESET,
        AssetPin,
        CostQuote,
        FinalSettings,
        PrevisSettings,
        canonical_depth_settings,
        digest,
    )
    from .provider_lifecycle import PREVIS_VIDEO_PAIRS

    def require(condition: Any, message: str) -> None:
        if not condition:
            raise ValueError("video_previs " + message)

    require(isinstance(request, Mapping) and request.get("purpose") == "video_previs", "purpose is required")
    allowed_request = {
        "purpose", "output_kind", "executor_kind", "provider_id", "model_id",
        "input_asset_ids", "prompt", "previs_video", "output_asset_ids",
        "output_version_ids", "related_asset_ids",
    }
    required_request = {"purpose", "output_kind", "executor_kind", "input_asset_ids", "prompt", "previs_video"}
    require(required_request <= set(request) <= allowed_request, "request contains missing or unsupported fields")
    require(request.get("output_kind") == "video", "requires video output")
    envelope = request.get("previs_video")
    required_envelope = {
        "schema_version", "session_id", "stage_id", "stage", "request_digest",
        "dependency_digest", "request_snapshot", "output_policy",
    }
    require(isinstance(envelope, Mapping), "envelope is required")
    require(required_envelope <= set(envelope) <= required_envelope | {"approval"}, "envelope fields are invalid")
    require(type(envelope["schema_version"]) is int and envelope["schema_version"] == 1, "schema is unsupported")
    for key, prefix in (("session_id", "pvp"), ("stage_id", "pvs")):
        require(isinstance(envelope[key], str) and re.fullmatch(rf"{prefix}_[A-Za-z0-9_-]{{8,160}}", envelope[key]), "identity is invalid")
    stage = envelope["stage"]
    require(isinstance(stage, str) and stage in {"previs", "depth", "final"}, "stage is invalid")
    require(envelope["output_policy"] == ("generated_output" if stage == "final" else "private_intermediate"), "output policy does not match stage")
    snapshot = envelope["request_snapshot"]
    snapshot_keys = {
        "previs": {"direction_prompt", "actual_prompt", "previs_settings"},
        "depth": {"source", "depth_settings"},
        "final": {"source", "character", "depth", "depth_settings", "finish_prompt", "actual_prompt", "final_settings"},
    }
    require(isinstance(snapshot, Mapping) and set(snapshot) == snapshot_keys[stage], "snapshot fields are invalid")
    _scan_untrusted_values(snapshot)
    require(envelope["request_digest"] == digest(snapshot), "request digest mismatch")
    dependency = {"source": snapshot["source"], "depth_settings": snapshot["depth_settings"]} if stage == "depth" else snapshot
    require(envelope["dependency_digest"] == digest(dependency), "dependency digest mismatch")
    pins: dict[str, dict[str, Any]] = {}
    for role in ({"source"} if stage == "depth" else {"source", "character", "depth"} if stage == "final" else set()):
        pin = AssetPin.model_validate(snapshot[role])
        media = "image" if role == "character" else "video"
        require(pin.asset_id and isinstance(pin.mime_type, str) and pin.mime_type.startswith(media + "/"), "canonical input pin is invalid")
        pins[role] = pin.model_dump(mode="json")
    if stage in {"depth", "final"}:
        settings = snapshot["depth_settings"]
        require(isinstance(settings, Mapping), "depth settings are invalid")
        pin_fields = {"model_id", "source_revision", "weights_revision", "weights_sha256", "runner_contract_version", "execution_identity"}
        canonical = canonical_depth_settings({key: value for key, value in settings.items() if key not in pin_fields})
        require({key: value for key, value in settings.items() if key != "execution_identity"} == canonical, "depth settings must pin the supported model and runner")
        identity = settings.get("execution_identity")
        identity_fields = {"upstream_commit", "source_sha256", "runner_sha256", "python_sha256", "runtime", "device", "weights_sha256", "weights_revision"}
        require(isinstance(identity, Mapping) and set(identity) == identity_fields, "depth execution identity is missing or invalid")
        for key in ("source_sha256", "runner_sha256", "python_sha256"):
            require(isinstance(identity[key], str) and _SHA256.fullmatch(identity[key]), "depth execution checksum is invalid")
        require(identity["upstream_commit"] == canonical["source_revision"] and identity["weights_revision"] == canonical["weights_revision"] and identity["weights_sha256"] == canonical["weights_sha256"], "depth execution pins mismatch")
        require(isinstance(identity["device"], str) and identity["device"] in {"cpu", "cuda"}, "depth execution device is invalid")
        runtime = identity["runtime"]
        runtime_fields = {"python", "torch", "torchvision", "numpy", "opencv-python", "einops", "xformers", "tqdm", "easydict"}
        require(isinstance(runtime, Mapping) and set(runtime) == runtime_fields, "depth runtime versions are incomplete")
        for key, value in runtime.items():
            require(isinstance(value, str) and ((key == "xformers" and value == "not_installed") or re.fullmatch(r"[0-9][0-9A-Za-z.+_-]{0,79}", value)), "depth runtime version is invalid")
    if stage == "previs":
        settings = PrevisSettings.model_validate(snapshot["previs_settings"])
        require(isinstance(snapshot["direction_prompt"], str) and snapshot["direction_prompt"].strip(), "direction prompt is required")
        expected_prompt = (FACELESS_PRESET + "\n" if settings.faceless_preset else "") + snapshot["direction_prompt"]
        require(snapshot["actual_prompt"] == expected_prompt and len(expected_prompt) <= 50000, "actual prompt mismatch")
        expected_inputs: list[str] = []
        external_inputs: list[str] = []
    elif stage == "depth":
        expected_prompt = ""
        expected_inputs = [pins["source"]["asset_id"]]
        external_inputs = []
    else:
        settings = FinalSettings.model_validate(snapshot["final_settings"])
        require(isinstance(snapshot["finish_prompt"], str) and snapshot["finish_prompt"].strip(), "finish prompt is required")
        expected_prompt = snapshot["finish_prompt"]
        require(snapshot["actual_prompt"] == expected_prompt and len(expected_prompt) <= 20000, "actual prompt mismatch")
        external_inputs = [pins["depth"]["asset_id"], pins["character"]["asset_id"]]
        expected_inputs = external_inputs + ([pins["source"]["asset_id"]] if settings.audio_policy == "source" else [])
    expected_inputs = list(dict.fromkeys(expected_inputs))
    require(request.get("prompt", "") == expected_prompt, "Run prompt mismatch")
    supplied_inputs = request.get("input_asset_ids")
    require(isinstance(supplied_inputs, (list, tuple)) and list(supplied_inputs) == expected_inputs, "Run input assets do not match stage pins")
    if input_asset_ids is not None:
        require(list(input_asset_ids) == expected_inputs, "projected input assets do not match stage pins")
    if stage == "depth":
        require(request.get("executor_kind") == "local_media", "depth requires local_media")
        require(request.get("provider_id") is None and request.get("model_id") is None, "depth must not carry provider/model")
        require("approval" not in envelope, "depth must not carry paid approval")
    else:
        pair = PREVIS_VIDEO_PAIRS[stage]
        require(request.get("executor_kind") == "remote_video", "paid stage requires remote_video")
        require((request.get("provider_id"), request.get("model_id")) == pair, "provider/model does not match stage")
        approval = envelope.get("approval")
        approval_fields = {
            "provider_id", "model_id", "stage", "stage_id", "request_digest", "external_asset_ids",
            "external_egress_approved", "billing_approved", "max_cost_micros", "currency",
            "quote_id", "quote", "approved_at", "principal_id", "approval_digest",
        }
        require(isinstance(approval, Mapping) and set(approval) == approval_fields, "paid stage approval is required")
        require(approval["approval_digest"] == digest({key: value for key, value in approval.items() if key != "approval_digest"}), "approval digest mismatch")
        require((approval["provider_id"], approval["model_id"]) == pair and approval["stage"] == stage and approval["stage_id"] == envelope["stage_id"], "approval target mismatch")
        require(approval["request_digest"] == envelope["request_digest"] and approval["external_asset_ids"] == external_inputs, "approval input mismatch")
        require(approval["external_egress_approved"] is True and approval["billing_approved"] is True, "external and billing approval are required")
        require(type(approval["max_cost_micros"]) is int and approval["max_cost_micros"] > 0, "approval budget is invalid")
        require(isinstance(approval["principal_id"], str) and bool(approval["principal_id"]), "approval principal is missing")
        quote = CostQuote.model_validate(approval["quote"])
        require((quote.provider_id, quote.model_id) == pair and quote.quote_id == approval["quote_id"] and quote.currency == approval["currency"], "approval quote identity mismatch")
        require(quote.estimated_cost_micros is not None and quote.maximum_cost_micros is not None and quote.actual_cost_micros is None, "approval quote cost is unknown")
        require(approval["max_cost_micros"] >= quote.maximum_cost_micros, "approval budget is insufficient")
        require(isinstance(approval["approved_at"], str), "approval timestamp is invalid")
        approved_at = datetime.fromisoformat(approval["approved_at"])
        require(approved_at.tzinfo is not None and datetime.fromisoformat(quote.quoted_at) <= approved_at < datetime.fromisoformat(quote.expires_at), "approval quote was not valid when approved")
        _scan_untrusted_values(approval)
    return deepcopy(dict(envelope))


def validate_previs_video_manifest(run: Any, manifest: Any) -> None:
    """別候補の正しい manifest でも、元 Run と異なれば成果物に結び付けない。"""
    request = getattr(run, "request_json", {}) or {}
    if request.get("purpose") != "video_previs" and manifest.purpose != "video_previs":
        return
    envelope = validate_previs_video_request(request)
    if (manifest.purpose != "video_previs" or manifest.provenance.get("previs_video") != envelope
            or tuple(request["input_asset_ids"]) != manifest.input_asset_ids
            or any(request.get(key) != getattr(manifest, key)
                   for key in ("executor_kind", "provider_id", "model_id", "prompt"))):
        raise ValueError("video_previs manifest does not match the immutable Run")


def _validate_safe_string(value: str) -> str:
    if "\x00" in value:
        raise ValueError("NUL is not allowed")
    if _ABSOLUTE_PATH.search(value):
        raise ValueError("absolute or traversal path is not allowed")
    return value


def _validate_recommendation_revision(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("recommendation revision is invalid")
    text = str(value).strip()
    if not text or not _RECOMMENDATION_REVISION.fullmatch(text) or _ABSOLUTE_PATH.search(text) or _SECRET_KEYS.search(text):
        raise ValueError("recommendation revision is unsafe")
    return text


class ScopeContext(BaseModel):
    """Resolved principal/session/workspace/project scope passed across boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal_id: str
    session_id: str
    workspace_id: str
    project_id: str | None = None
    role: MembershipRole
    policy_version: int = Field(default=1, ge=1)

    @field_validator("principal_id", "session_id", "workspace_id", "project_id")
    @classmethod
    def opaque_ids_only(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("scope identifiers must be opaque server-issued IDs")
        return value

    @model_validator(mode="after")
    def validate_scope_id_types(self) -> "ScopeContext":
        expected = {"principal_id": "prn_", "session_id": "ses_", "workspace_id": "wsp_"}
        if self.project_id is not None:
            expected["project_id"] = "prj_"
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        return self

    def require_project(self, project_id: str) -> None:
        if self.project_id != project_id:
            raise ScopeViolation("project is outside the current scope")

    def can_write(self) -> bool:
        return self.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.EDITOR}

    def can_admin(self) -> bool:
        return self.role in {MembershipRole.OWNER, MembershipRole.ADMIN}


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: SourceRefType = Field(validation_alias=AliasChoices("source_type", "ref_type"), serialization_alias="source_type")
    source_ref_version_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: str | None = Field(default=None, min_length=1, max_length=80)

    @field_validator("source_ref_version_id")
    @classmethod
    def safe_id(cls, value: str) -> str:
        if not _OPAQUE_ID.fullmatch(value):
            raise ValueError("source reference must be an opaque server-issued ID")
        return value

    @field_validator("role")
    @classmethod
    def role_safe(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_safe_string(value)
        return value

    @property
    def ref_type(self) -> SourceRefType:
        """Compatibility accessor; ``source_type`` is canonical on the wire."""

        return self.source_type


def _scan_untrusted_values(value: Any, path: str = "") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            if _SECRET_KEYS.search(key_text):
                raise ValueError(f"secret-like field is not accepted: {path}/{key_text}")
            _scan_untrusted_values(child, f"{path}/{key_text}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _scan_untrusted_values(child, f"{path}/{index}")
    elif isinstance(value, str):
        _validate_safe_string(value)


class StructuredCommandConstraints(BaseModel):
    """Canonical, secret-free constraint shape shared with JSON Schema/TS."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    keep: tuple[str, ...] = Field(default=())
    change: tuple[str, ...] = Field(default=())
    weights: dict[str, float] = Field(default_factory=dict)

    @field_validator("keep", "change")
    @classmethod
    def validate_constraint_labels(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("constraint labels must be unique")
        for value in values:
            if not value or len(value) > 80:
                raise ValueError("constraint labels must be 1..80 characters")
            _validate_safe_string(value)
        return values

    @field_validator("weights")
    @classmethod
    def validate_constraint_weights(cls, values: dict[str, float]) -> dict[str, float]:
        for key, value in values.items():
            if not key or len(key) > 80 or not 0 <= value <= 1:
                raise ValueError("constraint weights must use labels and values in [0,1]")
            _validate_safe_string(key)
        return values


class StructuredCommand(BaseModel):
    """Version-pinned, scope-bound command used by UI and external handoff."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    command_id: str = Field(default_factory=lambda: opaque_id("cmd"))
    workspace_id: str
    project_id: str
    principal_id: str
    command_type: Literal["generate", "reroll", "repair", "import_asset", "handoff"]
    source_refs: tuple[SourceRef, ...] = Field(min_length=1, max_length=64)
    constraints: StructuredCommandConstraints = Field(default_factory=StructuredCommandConstraints)
    idempotency_key: str = Field(pattern=_IDEMPOTENCY.pattern)
    return_mode: ReturnMode = ReturnMode.JSON
    schema_version: Literal["1.0"] = "1.0"
    input_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["draft", "accepted", "rejected", "executing", "completed", "expired"] = "draft"
    expires_at: datetime | None = None
    receipt_id: str | None = None

    @field_validator("workspace_id", "project_id", "principal_id", "command_id", "receipt_id")
    @classmethod
    def validate_ids(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("identifier must be opaque and server-issued")
        return value

    @model_validator(mode="after")
    def validate_command_id_types(self) -> "StructuredCommand":
        expected = {
            "command_id": "cmd_",
            "workspace_id": "wsp_",
            "project_id": "prj_",
            "principal_id": "prn_",
        }
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        return self

    @model_validator(mode="after")
    def validate_refs_and_constraints(self) -> "StructuredCommand":
        keys = [(ref.source_type, ref.source_ref_version_id) for ref in self.source_refs]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate source reference")
        expected_prefix = {SourceRefType.ASSET: "ast_", SourceRefType.OUTPUT_VERSION: "outv_"}
        for ref in self.source_refs:
            prefix = expected_prefix.get(ref.source_type)
            if prefix is not None and not ref.source_ref_version_id.startswith(prefix):
                raise ValueError(f"{ref.source_type.value} source reference has the wrong identifier type")
        if self.expires_at is not None and self.expires_at.tzinfo is None:
            raise ValueError("expires_at must include timezone")
        return self

    def ensure_executable(self, now: datetime | None = None) -> None:
        now = now or utc_now()
        if self.status not in {"draft", "accepted"}:
            raise DomainError(f"command cannot execute from {self.status}")
        if self.expires_at and self.expires_at <= now:
            raise DomainError("structured command has expired")


class ImageLoraSelectionSnapshot(BaseModel):
    """Opaque LoRA selection pinned alongside an image execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_id: str = Field(pattern=r"^wad_[A-Za-z0-9_-]{8,160}$")
    strength: float | None = Field(default=None, ge=-2, le=2)
    # The adapter application state is separate from recommendation switches.
    # Omitted historical rows retain the enabled default for compatibility.
    enabled: bool = Field(default=True, strict=True)
    settings_enabled: bool | None = None
    prompt_enabled: bool | None = None

    @field_validator("strength", mode="before")
    @classmethod
    def strength_safe(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("LoRA strength must be numeric")
        return value

    @model_serializer(mode="wrap")
    def omit_default_enabled(self, handler):
        """Keep historical snapshots compact while retaining explicit disablement."""

        data = handler(self)
        if isinstance(data, dict) and data.get("enabled") is True:
            data.pop("enabled", None)
        return data


class ImageRecommendationTraceSnapshot(BaseModel):
    """Execution-safe recommendation trace.

    ``source_ref`` is accepted for trusted server adapters but excluded from
    manifest serialization because public catalog URLs do not belong in the
    worker execution payload.  The resource and revision remain pinned for
    restart/replay auditing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_kind: Literal["model", "lora"]
    resource_id: str = Field(min_length=1, max_length=200)
    revision: str | None = Field(default=None, max_length=200)
    settings_enabled: bool | None = None
    prompt_enabled: bool | None = None
    effective_settings_enabled: bool = False
    effective_prompt_enabled: bool = False
    settings_applied: dict[str, Any] = Field(default_factory=dict)
    ignored_reasons: tuple[str, ...] = ()
    source_ref: str | None = Field(default=None, exclude=True, max_length=1000)

    @field_validator("resource_id")
    @classmethod
    def resource_id_safe(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}", value) or ".." in value:
            raise ValueError("recommendation resource ID is invalid")
        _validate_safe_string(value)
        return value

    @field_validator("revision", mode="before")
    @classmethod
    def revision_safe(cls, value: Any) -> str | None:
        return _validate_recommendation_revision(value)

    @field_validator("source_ref")
    @classmethod
    def source_ref_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value or len(value) > 1000:
            raise ValueError("recommendation source reference is invalid")
        parsed = urlparse(value)
        if parsed.scheme.casefold() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("recommendation source reference must be a public URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("recommendation source reference must not contain credentials")
        hostname = parsed.hostname
        if not hostname or hostname.casefold() in {"localhost", "localhost.localdomain"}:
            raise ValueError("recommendation source reference host is not public")
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            address = None
        if address is not None and (address.is_private or address.is_loopback or address.is_link_local or address.is_reserved or address.is_multicast):
            raise ValueError("recommendation source reference host is not public")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("recommendation source reference URL is invalid") from exc
        if any(_RECOMMENDATION_QUERY_SECRET.search(key) for key, _ in parse_qsl(parsed.query, keep_blank_values=True)) or any(_RECOMMENDATION_QUERY_SECRET.search(key) for key, _ in parse_qsl(parsed.fragment, keep_blank_values=True)):
            raise ValueError("recommendation source reference query contains a credential")
        _validate_safe_string(value)
        return value

    @field_validator("settings_applied")
    @classmethod
    def settings_safe(cls, value: dict[str, Any]) -> _FrozenSettings:
        return _freeze_image_settings(value)

    @field_validator("ignored_reasons")
    @classmethod
    def reasons_safe(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item or len(item) > 240 for item in value):
            raise ValueError("recommendation trace reason is invalid")
        for item in value:
            _validate_safe_string(item)
        return value


class ImageRecommendationPresetSnapshot(BaseModel):
    """Immutable revision pin for a recommendation-only Preset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: str = Field(pattern=r"^pst_[A-Za-z0-9_-]{8,160}$")
    revision: int = Field(ge=1)
    revision_id: str = Field(pattern=r"^psr_[A-Za-z0-9_-]{8,160}$")
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")


class ImageExecutionSelection(BaseModel):
    """Immutable, secret-free semantic image selection pinned to a Run.

    The IDs are server-issued catalog identifiers, not provider model strings
    or Comfy checkpoint paths.  Concrete provider/model and workflow refs stay
    in their dedicated manifest fields; this nested value records what the
    user selected in the catalog so retries cannot drift to another model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # ``image_model_selection_id`` is the canonical catalog selection token
    # used by API/UI contracts.  ``selection_id`` and ``image_selection_id``
    # are accepted only as migration aliases and always serialize to the
    # canonical name.
    image_model_selection_id: str | None = Field(
        validation_alias=AliasChoices("image_model_selection_id", "selection_id", "image_selection_id"),
        serialization_alias="image_model_selection_id",
        default=None,
    )
    engine_id: str
    family_id: str
    model_id: str | None = None
    # ``max_input_assets`` is the worker/manifest ceiling for the complete
    # unique asset union (generic references plus structured semantic inputs).
    max_input_assets: int = Field(
        default=IMAGE_MAX_GENERIC_REFERENCES,
        strict=True,
        ge=0,
        le=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    # Generic Reference Images picker capacity is intentionally separate from
    # the complete worker input ceiling.  NovelAI exposes zero generic refs
    # while still accepting Img2Img/Inpaint/Vibe assets through semantics.
    max_reference_assets: int = Field(
        default=IMAGE_MAX_GENERIC_REFERENCES,
        strict=True,
        ge=0,
        le=IMAGE_MAX_GENERIC_REFERENCES,
    )
    # Optional server-owned fixed recipe pin (for example AnyAngle).  Absent on
    # ordinary selections and omitted from historical JSON without breaking parse.
    recipe_id: str | None = Field(default=None, max_length=64)
    reference_patch_identity: AnimaReferencePatchIdentity | None = None
    settings: dict[str, Any] = Field(default_factory=dict, validate_default=True)
    lora_selections: tuple[ImageLoraSelectionSnapshot, ...] = Field(default=(), max_length=4)
    recommendation_trace: tuple[ImageRecommendationTraceSnapshot, ...] = Field(default=(), max_length=64)
    recommendation_preset_refs: tuple[ImageRecommendationPresetSnapshot, ...] = Field(default=(), max_length=64)

    @field_validator("image_model_selection_id", "model_id")
    @classmethod
    def selection_ids_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # Public catalog IDs are opaque and deliberately exclude slash/path
        # syntax.  We do not hard-code a prefix here so future catalog entry
        # kinds can be added without changing the manifest contract; the
        # catalog remains the authority for which IDs are issued.
        if not _OPAQUE_ID.fullmatch(value):
            raise ValueError("image selection identifiers must be opaque")
        return value

    @field_validator("recipe_id")
    @classmethod
    def recipe_id_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value):
            raise ValueError("recipe_id must be a lowercase identifier")
        _validate_safe_string(value)
        return value

    @model_serializer(mode="wrap")
    def omit_empty_recipe_id(self, handler):
        """Keep historical snapshots unchanged when no fixed recipe is pinned."""

        data = handler(self)
        if isinstance(data, dict):
            for key in (
                "recipe_id",
                "reference_patch_identity",
                "lora_selections",
                "recommendation_trace",
                "recommendation_preset_refs",
            ):
                if data.get(key) is None or data.get(key) in ((), []):
                    data.pop(key, None)
        return data

    @field_validator("engine_id", "family_id")
    @classmethod
    def resolved_catalog_keys_safe(cls, value: str) -> str:
        # These two fields are server-resolved semantic keys.  During the
        # bounded migration window existing registries may use canonical keys
        # such as ``novelai``/``sdxl_illustrious`` rather than public opaque
        # IDs; they are still constrained to path-free identifier syntax and
        # are never exposed as browser selection authority.
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{1,159}", value) or ".." in value:
            raise ValueError("resolved image engine/family identifier is invalid")
        return value

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: Any) -> _FrozenSettings:
        return _freeze_image_settings(value)

    @model_validator(mode="after")
    def derive_selection_id(self) -> "ImageExecutionSelection":
        """Derive a deterministic opaque ID for legacy callers.

        New catalog requests always provide ``image_model_selection_id``.  A
        deterministic value keeps older trusted server call sites compatible
        without allowing a random/default ID to change across retries.
        """

        if self.reference_patch_identity is not None and self.settings.get("reference_patch_id") != self.reference_patch_identity.patch_id:
            raise ValueError("reference patch identity does not match selection settings")
        if self.image_model_selection_id is None:
            canonical = json.dumps(
                {
                    "engine_id": self.engine_id,
                    "family_id": self.family_id,
                    "model_id": self.model_id,
                    "settings": self.settings,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            object.__setattr__(self, "image_model_selection_id", f"ims_{hashlib.sha256(canonical).hexdigest()[:24]}")
        return self

    @property
    def selection_id(self) -> str:
        """Compatibility spelling for the canonical catalog selection ID."""

        assert self.image_model_selection_id is not None
        return self.image_model_selection_id

    @property
    def image_selection_id(self) -> str:
        """Compatibility spelling used by early catalog callers."""

        return self.selection_id


class ImageExecutionBinding(BaseModel):
    """Durable server-owned image model/workflow crosswalk.

    Render Profiles and Compose Plans pin this object before any Run is
    queued.  The browser may choose only the opaque ``ims_`` selection; the
    concrete Comfy enum and registry hashes are resolved by the server and
    carried here for restart-safe worker verification.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1"] = "1"
    image_selection: ImageExecutionSelection
    image_model_descriptor_id: str = Field(
        min_length=10,
        max_length=176,
        pattern=r"^imd_[A-Za-z0-9_-]{8,160}$",
    )
    provider_model_id: str = Field(min_length=1, max_length=240)
    # Optional server-attested digest of the concrete local model bytes.  Old
    # bindings may omit it; new bindings include it whenever the configured
    # Comfy model root can be resolved without exposing a path.
    model_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workflow_definition_id: str = Field(
        min_length=12,
        max_length=164,
        pattern=r"^wfd_[A-Za-z0-9_-]{8,160}$",
    )
    workflow_version_id: str = Field(
        min_length=12,
        max_length=164,
        pattern=r"^wfv_[A-Za-z0-9_-]{8,160}$",
    )
    workflow_definition_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    compiled_graph_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    compiler_version: str = Field(min_length=1, max_length=80)
    executor_kind: Literal["comfy"] = "comfy"
    selection_capability_ids: tuple[str, ...] = ()
    required_capability_ids: tuple[str, ...] = ()
    required_model_ids: tuple[str, ...] = ()
    required_custom_nodes: tuple[str, ...] = ()
    binding_checksum: str = Field(default="", pattern=r"^[0-9a-f]{64}$")

    @field_validator("provider_model_id", "compiler_version")
    @classmethod
    def binding_strings_safe(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("image execution binding contains an unsafe value")
        _validate_safe_string(value)
        return value

    @model_validator(mode="after")
    def binding_is_immutable_and_typed(self) -> "ImageExecutionBinding":
        if not self.image_selection.model_id:
            raise ValueError("image execution binding requires a model selection")
        if not self.image_selection.image_model_selection_id.startswith("ims_"):
            raise ValueError("image execution binding requires an ims_ catalog selection")
        if not self.image_model_descriptor_id.startswith("imd_"):
            raise ValueError("image execution binding requires an imd_ model descriptor")
        if self.image_selection.model_id != self.image_model_descriptor_id:
            raise ValueError("image selection and descriptor IDs must match")
        if not self.workflow_definition_id.startswith("wfd_") or not self.workflow_version_id.startswith("wfv_"):
            raise ValueError("image execution binding workflow IDs are malformed")
        # Optional attestations were added after the first durable bindings;
        # omitting absent values preserves their historical checksum while
        # still pinning a newly supplied model digest.
        canonical = self.model_dump(mode="json", exclude={"binding_checksum"}, exclude_none=True)
        expected = body_digest(canonical)
        if not self.binding_checksum:
            object.__setattr__(self, "binding_checksum", expected)
        elif self.binding_checksum != expected:
            raise ValueError("image execution binding checksum does not match its content")
        return self

    @property
    def workflow_hash(self) -> str:
        """Registry definition hash under the public execution terminology."""

        return self.workflow_definition_hash


class ExecutionManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_id: str = Field(default_factory=lambda: opaque_id("man"))
    run_id: str
    scope: ScopeContext
    # ``comfy`` is the historical execution boundary.  Provider-backed image
    # and video executions intentionally have no workflow graph references.
    # The discriminator is persisted in the immutable manifest so a worker
    # restart cannot accidentally route a run to the wrong executor.
    executor_kind: Literal["comfy", "remote_image", "remote_video", "local_media", "local_image_tool"] = "comfy"
    workflow_definition_id: str | None = None
    workflow_version_id: str | None = None
    workflow_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    compiled_graph_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    compiler_version: str | None = Field(default=None, min_length=1, max_length=80)
    provider_id: str | None = Field(default=None, min_length=1, max_length=80)
    model_id: str | None = Field(default=None, min_length=1, max_length=160)
    # Server-resolved semantic catalog selection.  It is nested and frozen so
    # retries preserve engine/family/model/checkpoint/settings even when
    # worker environment defaults change.  The compatibility aliases are
    # accepted on input but the canonical persisted key is ``image_selection``.
    image_selection: ImageExecutionSelection | None = Field(
        default=None,
        validation_alias=AliasChoices("image_selection", "semantic_image_selection", "image_execution_selection"),
        serialization_alias="image_selection",
    )
    # NovelAI's public manifest alias is intentionally separate from the
    # concrete non-secret model string sent to the external API.  Pinning the
    # latter prevents a worker restart with changed environment from sending
    # an immutable Run to a different model.
    novelai_api_model_id: str | None = Field(default=None, min_length=1, max_length=160)
    # Optional remote-image canvas/billing metadata.  These fields were added
    # after the original manifest schema; ``None`` keeps old Comfy/video
    # manifests byte-compatible while new NovelAI manifests pin the exact
    # dimensions and paid-generation acknowledgement used by the worker.
    image_width: int | None = Field(default=None, ge=1, le=16_384)
    image_height: int | None = Field(default=None, ge=1, le=16_384)
    metered: bool | None = None
    prompt: str = Field(default="", max_length=100_000)
    seed: int | None = None
    input_asset_ids: tuple[str, ...] = ()
    # Server-resolved CAS SHA-256 pins for image inputs. Historical manifests
    # omit this field; new reference-image runs pin every input before queueing.
    input_asset_checksums: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )
    image_semantics: ImageGenerationSemantics = Field(
        default_factory=ImageGenerationSemantics
    )
    image_save: ImageSaveSettings | None = None
    model_checksums: tuple[str, ...] = ()
    custom_nodes: tuple[str, ...] = ()
    # Optional purpose-specific provenance retained in the immutable JSON
    # snapshot.  Core Image callers leave this empty; H3/video callers use it
    # to pin the typed prompt, selector bindings and operation without ever
    # persisting a raw graph or filesystem path.
    purpose: str | None = Field(default=None, max_length=64)
    provenance: dict[str, Any] = Field(default_factory=dict)
    # Optional Generate-time assistant pin.  Existing Comfy/H3/video
    # manifests may omit it; when present the immutable revision checksum,
    # references, settings, and compiled provider prompt travel with the Run.
    prompt_pin: GenerationPromptPin | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_serializer(mode="wrap")
    def omit_absent_image_save(self, handler):
        data = handler(self)
        if data.get("image_save") is None:
            data.pop("image_save", None)
        return data

    @property
    def semantic_image_selection(self) -> ImageExecutionSelection | None:
        """Compatibility accessor for pre-canonical manifest consumers."""

        return self.image_selection

    @property
    def image_execution_selection(self) -> ImageExecutionSelection | None:
        """Compatibility accessor matching the domain type name."""

        return self.image_selection

    @property
    def image_model_selection_id(self) -> str | None:
        """Expose the canonical catalog token without flattening the model."""

        return self.image_selection.image_model_selection_id if self.image_selection is not None else None

    @field_validator("manifest_id", "run_id")
    @classmethod
    def validate_opaque(cls, value: str) -> str:
        if not _OPAQUE_ID.fullmatch(value):
            raise ValueError("manifest IDs must be opaque")
        return value

    @model_validator(mode="after")
    def validate_manifest_id_types(self) -> "ExecutionManifest":
        expected = {
            "manifest_id": "man_",
            "run_id": "run_",
        }
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        return self

    @field_validator("workflow_definition_id", "workflow_version_id")
    @classmethod
    def workflow_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("workflow identifiers must be opaque")
        return value

    @field_validator("provider_id", "model_id")
    @classmethod
    def provider_ids_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # Provider model IDs may be namespaced (for example
        # ``xai/grok-imagine-image-2.0-preview``); a slash is allowed only as
        # an internal namespace separator, never as an absolute/path escape.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", value) or ".." in value or "//" in value or value.endswith("/"):
            raise ValueError("provider/model identifiers are invalid")
        return value

    @field_validator("novelai_api_model_id")
    @classmethod
    def novelai_api_model_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", value) or ".." in value or "//" in value or value.endswith("/"):
            raise ValueError("NovelAI API model identifier is invalid")
        return value

    @field_validator("image_width", "image_height", mode="before")
    @classmethod
    def image_dimensions_safe(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("image dimensions must be integers")
        return value

    @field_validator("metered", mode="before")
    @classmethod
    def metered_safe(cls, value: bool | None) -> bool | None:
        if value is not None and not isinstance(value, bool):
            raise ValueError("metered must be a boolean")
        return value

    @field_validator("input_asset_ids")
    @classmethod
    def input_assets_opaque(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not _OPAQUE_ID.fullmatch(value) or not value.startswith("ast_") for value in values):
            raise ValueError("manifest asset references must be opaque")
        return values

    @field_validator("input_asset_checksums")
    @classmethod
    def input_asset_checksums_safe(cls, value: dict[str, str]) -> dict[str, str]:
        if any(
            not isinstance(asset_id, str)
            or not _OPAQUE_ID.fullmatch(asset_id)
            or not asset_id.startswith("ast_")
            or not isinstance(checksum, str)
            or not _HEX64.fullmatch(checksum)
            for asset_id, checksum in value.items()
        ):
            raise ValueError("input asset checksums must map opaque Asset IDs to SHA-256")
        return dict(value)

    @field_validator("model_checksums")
    @classmethod
    def model_checksums_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not _HEX64.fullmatch(value) for value in values):
            raise ValueError("model checksums must be SHA-256")
        return values

    @field_validator("custom_nodes")
    @classmethod
    def custom_nodes_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value or value.startswith(("/", "\\")) or ".." in value or ":\\" in value for value in values):
            raise ValueError("custom node identifiers must not contain paths")
        return values

    @model_validator(mode="after")
    def safe_manifest_payload(self) -> "ExecutionManifest":
        if self.image_save is not None and self.purpose not in IMAGE_RUN_PURPOSES:
            raise ValueError("image_save is only valid for image generation manifests")
        if self.purpose == "video_previs" or "previs_video" in self.provenance:
            validate_previs_video_request({
                "purpose": self.purpose, "output_kind": "video", "executor_kind": self.executor_kind,
                "provider_id": self.provider_id, "model_id": self.model_id,
                "input_asset_ids": list(self.input_asset_ids), "prompt": self.prompt,
                "previs_video": self.provenance.get("previs_video"),
            }, input_asset_ids=self.input_asset_ids)
            if (self.prompt_pin is not None or self.image_semantics != ImageGenerationSemantics()
                    or self.image_selection is not None or self.model_checksums or self.custom_nodes
                    or any(value is not None for value in (self.image_width, self.image_height, self.metered))):
                raise ValueError("video_previs manifest must not carry unrelated execution fields")
        if self.image_semantics.region_plan is not None:
            is_bfl_region = (
                self.executor_kind == "remote_image"
                and (self.provider_id, self.model_id) == ("bfl", "flux-3-image")
            )
            is_flux3_klein_region = (
                self.executor_kind == "comfy"
                and self.image_selection is not None
                and is_flux3_klein_selection(self.image_selection)
            )
            if not (is_bfl_region or is_flux3_klein_region):
                raise ValueError("selected executor does not support image regions")
        if self.image_selection is not None and len(self.input_asset_ids) > self.image_selection.max_input_assets:
            raise ValueError(
                f"up to {self.image_selection.max_input_assets} image inputs are supported"
            )
        if self.input_asset_checksums and set(self.input_asset_checksums) != set(self.input_asset_ids):
            raise ValueError("input asset checksum pins must cover the complete manifest input set")
        workflow_values = (
            self.workflow_definition_id,
            self.workflow_version_id,
            self.workflow_hash,
            self.compiled_graph_hash,
            self.compiler_version,
        )
        if self.executor_kind == "comfy":
            if not all(value is not None for value in workflow_values):
                raise ValueError("comfy execution requires workflow refs and hashes")
            if self.provider_id is not None or self.model_id is not None:
                raise ValueError("comfy execution must not carry provider/model")
            if not self.workflow_definition_id.startswith("wfd_") or not self.workflow_version_id.startswith("wfv_"):
                raise ValueError("comfy workflow refs have invalid opaque prefixes")
            if self.novelai_api_model_id is not None:
                raise ValueError("comfy execution must not carry a NovelAI API model pin")
            if self.purpose in {"image_generation", "body_repair"} and self.image_selection is None:
                raise ValueError(
                    "image generation/repair Comfy execution requires image selection"
                )
            if self.purpose == "body_repair":
                if self.executor_kind != "comfy":
                    raise ValueError(
                        "body_repair manifests require comfy execution"
                    )
                if self.image_selection is None:
                    raise ValueError(
                        "body_repair manifests require image selection"
                    )
                if self.provider_id is not None or self.model_id is not None:
                    raise ValueError(
                        "body_repair manifests must not carry provider/model"
                    )

                _validate_body_repair_image_contract(
                    semantics=self.image_semantics,
                    input_asset_ids=self.input_asset_ids,
                )
        elif self.executor_kind == "local_image_tool":
            if any(value is not None for value in workflow_values):
                raise ValueError("local image tools must not carry workflow refs")
            if self.provider_id is not None or self.model_id is not None:
                raise ValueError("local image tools must not carry provider/model")
            if self.purpose != "image_tool":
                raise ValueError("local image-tool execution requires image_tool purpose")
            if self.image_selection is not None:
                raise ValueError("local image tools must not carry image selection")
            if not 1 <= len(self.input_asset_ids) <= 3:
                raise ValueError("local image tools require one to three pinned assets")
        elif self.executor_kind in {"remote_image", "remote_video"}:
            if any(value is not None for value in workflow_values):
                raise ValueError(f"{self.executor_kind} execution must not carry workflow refs")
            if not self.provider_id or not self.model_id:
                raise ValueError(f"{self.executor_kind} execution requires provider_id/model_id")
            if self.executor_kind == "remote_image":
                if self.purpose != "image_generation":
                    raise ValueError("remote_image execution requires image_generation purpose")
                if self.image_selection is None:
                    raise ValueError("remote_image execution requires image selection")
            elif self.image_selection is not None:
                raise ValueError("remote_video execution must not carry image selection")
            if self.executor_kind == "remote_image" and self.provider_id == "novelai":
                # NovelAI's worker adapter must never silently fall back to
                # its configured 1024² canvas when an immutable manifest is
                # missing dimensions.  Enforce the same server-side bounds
                # here before a manifest can be persisted or handed to a
                # worker.
                if self.image_width is None or self.image_height is None:
                    raise ValueError("NovelAI execution requires image dimensions")
                if self.image_width < 64 or self.image_height < 64 or self.image_width > 2048 or self.image_height > 2048 or self.image_width % 64 or self.image_height % 64:
                    raise ValueError("NovelAI image dimensions are invalid")
                if self.image_width * self.image_height > 4_000_000:
                    raise ValueError("NovelAI image dimensions exceed the pixel limit")
                free_sizes = {(1024, 1024), (1216, 832), (832, 1216)}
                if (self.image_width, self.image_height) not in free_sizes and self.metered is not True:
                    raise ValueError("NovelAI custom dimensions require metered confirmation")
                if self.novelai_api_model_id is None:
                    raise ValueError("NovelAI execution requires an external API model pin")
            elif self.novelai_api_model_id is not None:
                raise ValueError("non-NovelAI execution must not carry a NovelAI API model pin")
            # MiniMax H3 V2 accepts one first frame, one last frame, and up to
            # nine/three/three generic references.  The H3 validator remains
            # authoritative for role-specific limits; this manifest guard only
            # rejects obviously unbounded provider input.
            if self.executor_kind == "remote_video" and len(self.input_asset_ids) > 17:
                raise ValueError("remote_video accepts at most seventeen input assets")
        elif self.executor_kind == "local_media":
            if any(value is not None for value in workflow_values):
                raise ValueError("local_media execution must not carry workflow refs")
            if self.provider_id is not None or self.model_id is not None:
                raise ValueError("local_media execution must not carry provider/model")
            if self.novelai_api_model_id is not None:
                raise ValueError("local_media execution must not carry a NovelAI API model pin")
            if self.image_selection is not None:
                raise ValueError("local_media execution must not carry image selection")
            if self.purpose not in {"image_transform", "video_previs"}:
                raise ValueError("local_media execution requires image_transform or video_previs depth purpose")
            if len(self.input_asset_ids) != 1:
                raise ValueError("image_transform local_media execution requires exactly one input asset")
            if self.prompt or self.prompt_pin is not None:
                raise ValueError("image_transform local_media execution must not carry prompt data")
            if self.model_checksums or self.custom_nodes:
                raise ValueError("local_media execution must not carry model/custom-node pins")
            if any(value is not None for value in (self.image_width, self.image_height, self.metered)):
                raise ValueError("local_media execution must not carry provider image billing fields")
            if self.image_semantics != ImageGenerationSemantics():
                raise ValueError("local_media execution must not carry image generation semantics")
        elif self.image_selection is not None:
            raise ValueError("unsupported executor cannot carry image selection")
        if (
            self.purpose not in IMAGE_RUN_PURPOSES
            and self.image_selection is not None
        ):
            raise ValueError(
                "image selection is only valid for image generation/repair manifests"
            )
        _scan_untrusted_values({"prompt": self.prompt, "compiler_version": self.compiler_version, "purpose": self.purpose, "provenance": self.provenance})
        if self.prompt_pin is not None:
            if self.prompt_pin.media == "image" and self.executor_kind == "remote_video":
                raise ValueError("image prompt pin cannot be used for remote video execution")
            if self.prompt_pin.media == "video" and self.executor_kind == "remote_image":
                raise ValueError("video prompt pin cannot be used for remote image execution")
            if self.prompt and self.prompt != self.prompt_pin.compiled_prompt:
                raise ValueError("execution prompt does not match the immutable prompt pin")
        return self


class OutputVersion(BaseModel):
    """Immutable production output version pinned by handoff commands."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    output_version_id: str = Field(default_factory=lambda: opaque_id("outv"))
    output_id: str
    workspace_id: str
    project_id: str
    asset_id: str
    run_id: str
    manifest_id: str
    version: int = Field(ge=1)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: OutputDecision | None = None
    winner: bool = False
    notes: str | None = Field(default=None, max_length=10_000)
    provenance_json: dict[str, Any] = Field(default_factory=dict)
    immutable: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime | None = None

    @field_validator("output_version_id", "output_id", "workspace_id", "project_id", "asset_id", "run_id", "manifest_id")
    @classmethod
    def output_ids_opaque(cls, value: str) -> str:
        if not _OPAQUE_ID.fullmatch(value):
            raise ValueError("output identifiers must be opaque")
        return value

    @model_validator(mode="after")
    def validate_output_id_types(self) -> "OutputVersion":
        expected = {
            "output_version_id": "outv_",
            "output_id": "out_",
            "workspace_id": "wsp_",
            "project_id": "prj_",
            "asset_id": "ast_",
            "run_id": "run_",
            "manifest_id": "man_",
        }
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        return self

    @model_validator(mode="after")
    def immutable_contract(self) -> "OutputVersion":
        _scan_untrusted_values(self.provenance_json)
        if self.notes is not None:
            _validate_safe_string(self.notes)
        if not self.immutable:
            raise ValueError("Output Version must be immutable")
        return self


class CropRect(BaseModel):
    """Normalized crop rectangle; coordinates are never filesystem paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def inside_frame(self) -> "CropRect":
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("crop rectangle must stay inside the source frame")
        return self


class IdentityReferenceRole(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    FACE = "face"
    BODY = "body"
    OUTFIT = "outfit"
    REFERENCE = "reference"
    STYLE = "style"
    POSE = "pose"
    CONTROL = "control"
    MASK = "mask"


class IdentityCalibrationStatus(StrEnum):
    """Calibration gate for an identity strategy profile.

    ``verified`` is intentionally the only state that can be used for a
    published character.  A model/provider being present in a registry is not
    evidence that the identity strategy is compatible with it.
    """

    UNVERIFIED = "unverified"
    PENDING = "pending"
    VERIFIED = "verified"
    FAILED = "failed"
    BLOCKED = "blocked"


class IdentityCompatibilityStatus(StrEnum):
    """Server-owned compatibility decision for an identity strategy."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    INCOMPATIBLE = "incompatible"
    BLOCKED = "blocked"


class CalibrationEvidenceStatus(StrEnum):
    """Provenance level for a calibration/compatibility matrix entry.

    ``measured`` is backed by a durable Run/output receipt, ``estimated`` is
    an explicit server-side estimate, and ``unmeasured`` records a known
    matrix cell that has not been exercised yet.  The last state is useful for
    warning/disabled selectors but can never make an identity publishable.
    """

    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNMEASURED = "unmeasured"


class CalibrationEvidence(BaseModel):
    """Typed, immutable evidence for one calibration matrix combination.

    The matrix deliberately stores opaque catalog/workflow references and
    checksums rather than provider paths or model names.  A measured entry is
    tied to a Run and (when successful) its immutable Output Version; an
    estimated entry has no runtime receipt; an unmeasured entry carries no
    outcome and is therefore safe to expose as a disabled/warning cell.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1"] = "1"
    calibration_id: str = Field(
        default_factory=lambda: opaque_id("cal"),
        validation_alias=AliasChoices("calibration_id", "evidence_id", "matrix_entry_id", "id"),
        serialization_alias="calibration_id",
    )
    workspace_id: str
    project_id: str
    strategy_profile_id: str
    # Immutable checksum of the strategy revision that produced this cell.
    # The server resolves it from the scoped profile/Run; clients cannot
    # select an arbitrary strategy revision for measured evidence.
    strategy_profile_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    identity_version_id: str
    identity_version_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("identity_version_checksum", "identity_checksum"),
        serialization_alias="identity_version_checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    pattern_version_id: str
    pattern_version_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("pattern_version_checksum", "pattern_checksum"),
        serialization_alias="pattern_version_checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    render_profile_id: str
    render_profile_binding_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("render_profile_binding_checksum", "execution_binding_checksum", "binding_checksum"),
        serialization_alias="render_profile_binding_checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    image_model_selection_id: str = Field(
        validation_alias=AliasChoices("image_model_selection_id", "selection_id", "image_selection_id"),
        serialization_alias="image_model_selection_id",
    )
    image_model_descriptor_id: str
    workflow_definition_id: str
    workflow_version_id: str
    workflow_definition_hash: str = Field(
        validation_alias=AliasChoices("workflow_definition_hash", "workflow_hash"),
        serialization_alias="workflow_definition_hash",
        pattern=r"^[0-9a-f]{64}$",
    )
    compiled_graph_hash: str = Field(
        validation_alias=AliasChoices("compiled_graph_hash", "graph_hash"),
        serialization_alias="compiled_graph_hash",
        pattern=r"^[0-9a-f]{64}$",
    )
    workflow_key: str = Field(min_length=1, max_length=160)
    model_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("model_checksum", "model_hash"),
        serialization_alias="model_checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    reference_mode: str = Field(min_length=1, max_length=80)
    status: CalibrationEvidenceStatus = Field(
        validation_alias=AliasChoices("status", "measurement_status", "evidence_status", "provenance"),
        serialization_alias="status",
    )
    success: bool | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    dimensions: dict[str, float] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("dimensions", "dimension", "dimension_scores"),
        serialization_alias="dimensions",
    )
    seed: int | None = None
    output_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("output_checksum", "output_asset_checksum"),
        serialization_alias="output_checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    run_id: str | None = None
    manifest_id: str | None = None
    output_version_id: str | None = None
    output_asset_id: str | None = None
    principal_id: str | None = None
    idempotency_key: str = Field(pattern=_IDEMPOTENCY.pattern)
    request_digest: str = Field(default="", pattern=r"^[0-9a-f]{64}$")
    evidence_checksum: str = Field(default="", pattern=r"^[0-9a-f]{64}$")
    immutable: bool = True
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator(
        "calibration_id",
        "workspace_id",
        "project_id",
        "strategy_profile_id",
        "identity_version_id",
        "pattern_version_id",
        "render_profile_id",
        "image_model_selection_id",
        "image_model_descriptor_id",
        "workflow_definition_id",
        "workflow_version_id",
        "run_id",
        "manifest_id",
        "output_version_id",
        "output_asset_id",
        "principal_id",
    )
    @classmethod
    def evidence_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("calibration evidence identifiers must be opaque")
        return value

    @field_validator("reference_mode")
    @classmethod
    def reference_mode_safe(cls, value: str) -> str:
        _validate_safe_string(value)
        value = value.strip()
        if not value:
            raise ValueError("reference_mode must not be blank")
        return value

    @field_validator("workflow_key")
    @classmethod
    def workflow_key_safe(cls, value: str) -> str:
        _validate_safe_string(value)
        value = value.strip()
        if not value:
            raise ValueError("workflow_key must not be blank")
        return value

    @field_validator("dimensions")
    @classmethod
    def dimensions_safe(cls, value: Mapping[str, float]) -> dict[str, float]:
        normalized = {str(key): float(item) for key, item in value.items()}
        if any(not key or len(key) > 120 for key in normalized):
            raise ValueError("calibration dimensions must have bounded names")
        if any(not math.isfinite(item) or item < 0 or item > 1 for item in normalized.values()):
            raise ValueError("calibration dimension scores must be between 0 and 1")
        _scan_untrusted_values(normalized)
        return normalized

    @model_validator(mode="after")
    def evidence_contract(self) -> "CalibrationEvidence":
        expected = {
            "calibration_id": "cal_",
            "workspace_id": "wsp_",
            "project_id": "prj_",
            "strategy_profile_id": "isp_",
            "identity_version_id": "idv_",
            "pattern_version_id": "ptv_",
            "render_profile_id": "rpf_",
            "image_model_selection_id": "ims_",
            "image_model_descriptor_id": "imd_",
            "workflow_definition_id": "wfd_",
            "workflow_version_id": "wfv_",
        }
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.principal_id is not None and not self.principal_id.startswith("prn_"):
            raise ValueError("principal_id has the wrong identifier type")
        if self.run_id is not None and not self.run_id.startswith("run_"):
            raise ValueError("run_id has the wrong identifier type")
        if self.manifest_id is not None and not self.manifest_id.startswith("man_"):
            raise ValueError("manifest_id has the wrong identifier type")
        if self.output_version_id is not None and not self.output_version_id.startswith("outv_"):
            raise ValueError("output_version_id has the wrong identifier type")
        if self.output_asset_id is not None and not self.output_asset_id.startswith("ast_"):
            raise ValueError("output_asset_id has the wrong identifier type")
        if not self.immutable:
            raise ValueError("calibration evidence must be immutable")

        # Provenance semantics are explicit and fail closed.  ``unmeasured``
        # intentionally has no outcome/receipt fields; ``measured`` requires
        # a durable Run, and a successful measured result requires an output
        # checksum plus an output reference.
        if self.status is CalibrationEvidenceStatus.UNMEASURED:
            if any(value is not None for value in (self.success, self.score, self.seed, self.output_checksum, self.run_id, self.manifest_id, self.output_version_id, self.output_asset_id)):
                raise ValueError("unmeasured calibration evidence cannot contain runtime outcome")
            if self.dimensions:
                raise ValueError("unmeasured calibration evidence cannot contain scores")
        elif self.status is CalibrationEvidenceStatus.MEASURED:
            if self.run_id is None:
                raise ValueError("measured calibration evidence requires a run_id")
            if self.success is None:
                raise ValueError("measured calibration evidence requires success/failure")
            if self.seed is None:
                raise ValueError("measured calibration evidence requires seed")
            if self.model_checksum is None:
                raise ValueError("measured calibration evidence requires model checksum")
            if self.identity_version_checksum is None or self.pattern_version_checksum is None or self.render_profile_binding_checksum is None:
                raise ValueError("measured calibration evidence requires source checksums")
            if self.success and (self.output_checksum is None or (self.output_version_id is None and self.output_asset_id is None)):
                raise ValueError("successful measured calibration evidence requires output reference/checksum")
        elif self.status is CalibrationEvidenceStatus.ESTIMATED:
            if self.success is None:
                raise ValueError("estimated calibration evidence requires success/failure")
            if self.run_id is not None or self.manifest_id is not None or self.output_version_id is not None or self.output_asset_id is not None or self.output_checksum is not None:
                raise ValueError("estimated calibration evidence cannot claim a runtime receipt")
        if self.output_checksum is not None and not _HEX64.fullmatch(self.output_checksum):
            raise ValueError("calibration output checksum must be SHA-256")
        if self.output_checksum is not None and self.output_version_id is None and self.output_asset_id is None:
            raise ValueError("calibration output checksum requires an output reference")

        # ``request_digest`` is the principal/scope/idempotency-bound request
        # fingerprint.  The evidence checksum additionally covers that
        # fingerprint, while both omit server-assigned id/time fields.
        request_canonical = self.model_dump(
            mode="json",
            # Strategy checksum is resolved by the server and may advance
            # when the profile embeds a newly appended evidence row.  It is
            # provenance, not client idempotency input, so exclude it from
            # the replay digest while retaining it in the evidence checksum.
            exclude={"calibration_id", "strategy_profile_checksum", "request_digest", "evidence_checksum", "created_at"},
        )
        expected_request = body_digest(request_canonical)
        if not self.request_digest:
            object.__setattr__(self, "request_digest", expected_request)
        elif self.request_digest != expected_request:
            raise ValueError("calibration request digest does not match its content")
        evidence_canonical = self.model_dump(mode="json", exclude={"calibration_id", "evidence_checksum", "created_at"})
        expected_evidence = body_digest(evidence_canonical)
        if not self.evidence_checksum:
            object.__setattr__(self, "evidence_checksum", expected_evidence)
        elif self.evidence_checksum != expected_evidence:
            raise ValueError("calibration evidence checksum does not match its content")
        return self

    @property
    def measured(self) -> bool:
        return self.status is CalibrationEvidenceStatus.MEASURED

    @property
    def measurement_status(self) -> CalibrationEvidenceStatus:
        """Canonical compatibility alias used by matrix API clients."""

        return self.status

    @property
    def workflow_hash(self) -> str:
        """Legacy manifest spelling for the workflow definition hash."""

        return self.workflow_definition_hash

    @property
    def publishable(self) -> bool:
        """Whether this entry may contribute to an identity publish gate."""

        return self.status is CalibrationEvidenceStatus.MEASURED and self.success is True


# Compatibility names used by matrix-oriented callers.  Keeping aliases here
# avoids forcing API clients to choose between ``evidence`` and ``entry``
# terminology while retaining one canonical wire model.
CalibrationMatrixEntry = CalibrationEvidence
CompatibilityMatrixEntry = CalibrationEvidence


class IdentitySlotAssignment(BaseModel):
    """Immutable mapping from a composition slot to identity references.

    Slot assignment is semantic Studio data.  It is never a raw Comfy graph
    node/input mapping; the workflow compiler resolves the named slot later.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    assignment_id: str = Field(default_factory=lambda: opaque_id("isa"))
    slot: str = Field(min_length=1, max_length=120)
    reference_ids: tuple[str, ...] = Field(min_length=1, max_length=32)
    weight: float = Field(default=1, ge=0, le=1)
    required: bool = True

    @field_validator("assignment_id")
    @classmethod
    def assignment_id_safe(cls, value: str) -> str:
        if not _OPAQUE_ID.fullmatch(value) or not value.startswith("isa_"):
            raise ValueError("identity slot assignment identifier is malformed")
        return value

    @field_validator("slot")
    @classmethod
    def slot_safe(cls, value: str) -> str:
        _validate_safe_string(value)
        return value.strip()

    @field_validator("reference_ids")
    @classmethod
    def references_opaque(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("identity slot references must be unique")
        for value in values:
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith("ref_"):
                raise ValueError("identity slot references must be ref_ IDs")
        return values


class IdentityReference(BaseModel):
    """An approved/rejected reference bound to an immutable Asset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_id: str = Field(default_factory=lambda: opaque_id("ref"))
    asset_id: str
    role: IdentityReferenceRole = IdentityReferenceRole.PRIMARY
    slot: str | None = Field(default=None, min_length=1, max_length=120)
    crop: CropRect | None = None
    mask_asset_id: str | None = None
    weight: float = Field(default=1, ge=0, le=1)
    # Traits are attached to the reference itself (not only to the pack
    # version) so a face/body/style asset can carry distinct evidence.
    traits: tuple[str, ...] = Field(default=(), max_length=64)
    approved: bool = True
    rejected: bool = False
    note: str | None = Field(default=None, max_length=500)

    @field_validator("reference_id", "asset_id", "mask_asset_id")
    @classmethod
    def ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("identity reference identifiers must be opaque")
        return value

    @model_validator(mode="after")
    def canonical_asset_types(self) -> "IdentityReference":
        if not self.asset_id.startswith("ast_"):
            raise ValueError("identity references must point to an Asset")
        if self.mask_asset_id is not None and not self.mask_asset_id.startswith("ast_"):
            raise ValueError("identity masks must point to an Asset")
        if self.approved and self.rejected:
            raise ValueError("reference cannot be both approved and rejected")
        if self.note is not None:
            _validate_safe_string(self.note)
        if self.slot is not None:
            _validate_safe_string(self.slot)
        return self

    @field_validator("traits")
    @classmethod
    def traits_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("identity reference traits must be unique")
        for value in values:
            if not value or len(value) > 160:
                raise ValueError("identity reference traits must be 1..160 characters")
            _validate_safe_string(value)
        return values


class IdentityStrategyProfile(BaseModel):
    """Versioned adapter/model/workflow strategy for a Character Identity.

    The profile stores only semantic selectors and calibration evidence.  The
    adapter/model/workflow IDs are allowlisted registry identifiers; arbitrary
    paths, commands, graph JSON, and credentials cannot enter this model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy_profile_id: str = Field(default_factory=lambda: opaque_id("isp"))
    identity_version_id: str
    workspace_id: str
    project_id: str
    version: int = Field(default=1, ge=1)
    adapter_id: str = Field(min_length=1, max_length=120)
    model_id: str = Field(min_length=1, max_length=160)
    workflow_version_id: str
    compatibility_status: IdentityCompatibilityStatus = IdentityCompatibilityStatus.UNVERIFIED
    compatibility: dict[str, Any] = Field(default_factory=dict)
    reference_strength: float = Field(default=1, ge=0, le=1)
    slot_assignments: tuple[IdentitySlotAssignment, ...] = Field(default=(), max_length=64)
    calibration_status: IdentityCalibrationStatus = IdentityCalibrationStatus.UNVERIFIED
    calibration_results: dict[str, Any] = Field(default_factory=dict)
    # New calibration/compatibility matrix rows are immutable typed evidence.
    # ``calibration_results`` remains as a legacy compatibility projection for
    # existing clients and historical rows.
    calibration_evidence: tuple[CalibrationEvidence, ...] = Field(
        default=(),
        max_length=256,
        validation_alias=AliasChoices("calibration_evidence", "calibration_matrix", "matrix_entries"),
        serialization_alias="calibration_evidence",
    )
    prompt: str = Field(default="", max_length=100_000)
    negative_prompt: str = Field(default="", max_length=100_000)
    lora_asset_id: str | None = None
    checksum: str = ""
    immutable: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    calibrated_at: datetime | None = None

    @field_validator("strategy_profile_id", "identity_version_id", "workspace_id", "project_id", "workflow_version_id", "lora_asset_id")
    @classmethod
    def strategy_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("identity strategy identifiers must be opaque")
        return value

    @field_validator("model_id")
    @classmethod
    def generation_model_id(cls, value: str) -> str:
        # Identity adapters consume image-generation model registry entries;
        # LLM assistant models (lmd_) are a distinct contract and must never
        # be pinned into a Character Identity strategy.
        if not _OPAQUE_ID.fullmatch(value) or not value.startswith("gmd_"):
            raise ValueError("identity strategy model_id must reference a generation model (gmd_)")
        return value

    @model_validator(mode="after")
    def strategy_types_and_checksum(self) -> "IdentityStrategyProfile":
        expected = {
            "strategy_profile_id": "isp_",
            "identity_version_id": "idv_",
            "workspace_id": "wsp_",
            "project_id": "prj_",
            "workflow_version_id": "wfv_",
        }
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.lora_asset_id is not None and not self.lora_asset_id.startswith("ast_"):
            raise ValueError("identity strategy LoRA must reference an Asset")
        evidence_ids: set[str] = set()
        evidence_cells: set[tuple[Any, ...]] = set()
        for evidence in self.calibration_evidence:
            if evidence.workspace_id != self.workspace_id or evidence.project_id != self.project_id:
                raise ValueError("calibration evidence is outside identity strategy scope")
            if evidence.strategy_profile_id != self.strategy_profile_id:
                raise ValueError("calibration evidence does not belong to identity strategy profile")
            if evidence.identity_version_id != self.identity_version_id:
                raise ValueError("calibration evidence identity version does not match strategy")
            if evidence.workflow_version_id != self.workflow_version_id:
                raise ValueError("calibration evidence workflow does not match identity strategy")
            if evidence.calibration_id in evidence_ids:
                raise ValueError("calibration evidence identifiers must be unique")
            evidence_ids.add(evidence.calibration_id)
            cell = (
                evidence.strategy_profile_id,
                evidence.identity_version_id,
                evidence.pattern_version_id,
                evidence.render_profile_id,
                evidence.image_model_selection_id,
                evidence.image_model_descriptor_id,
                evidence.workflow_definition_id,
                evidence.workflow_version_id,
                evidence.workflow_key,
                evidence.workflow_definition_hash,
                evidence.compiled_graph_hash,
                evidence.model_checksum,
                evidence.reference_mode,
                evidence.seed,
            )
            if cell in evidence_cells:
                raise ValueError("duplicate calibration matrix cell")
            evidence_cells.add(cell)
        _scan_untrusted_values({
            "adapter_id": self.adapter_id,
            "model_id": self.model_id,
            "compatibility": self.compatibility,
            "calibration_results": self.calibration_results,
            "calibration_evidence": [item.model_dump(mode="json") for item in self.calibration_evidence],
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
        })
        if not self.immutable:
            raise ValueError("identity strategy profiles are immutable")
        if self.calibration_status == IdentityCalibrationStatus.VERIFIED and self.calibrated_at is None:
            raise ValueError("verified identity strategy requires calibrated_at")
        canonical = self.model_dump(mode="json", exclude={"checksum", "created_at", "calibrated_at"})
        # Rows created before the typed evidence extension must retain their
        # historical checksum.  Once evidence is supplied it becomes part of
        # the immutable strategy checksum.
        if not self.calibration_evidence:
            canonical.pop("calibration_evidence", None)
        expected_checksum = hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if self.checksum and not _HEX64.fullmatch(self.checksum):
            raise ValueError("identity strategy checksum must be SHA-256")
        if not self.checksum:
            object.__setattr__(self, "checksum", expected_checksum)
        elif self.checksum != expected_checksum:
            raise ValueError("identity strategy checksum does not match its scoped content")
        return self

    @property
    def publishable(self) -> bool:
        if self.calibration_status != IdentityCalibrationStatus.VERIFIED or self.compatibility_status != IdentityCompatibilityStatus.VERIFIED:
            return False
        if self.calibration_evidence:
            # A typed matrix is a publish certificate only when every supplied
            # cell is backed by a successful measured receipt.  Estimates and
            # unmeasured cells remain useful for warning/disabled selectors but
            # must never leak into a published identity.
            return all(item.publishable for item in self.calibration_evidence)
        # Legacy API callers have only ``calibration_results``.  Preserve
        # their historical behavior until they migrate to typed evidence.
        return True

    def verify(
        self,
        *,
        calibration_results: Mapping[str, Any],
        compatibility: Mapping[str, Any] | None = None,
        calibration_evidence: tuple[CalibrationEvidence, ...] | None = None,
        calibrated_at: datetime | None = None,
    ) -> "IdentityStrategyProfile":
        """Return a new immutable verified profile after evidence is supplied."""

        if not calibration_results:
            raise DomainError("calibration evidence is required")
        if compatibility is not None and not compatibility:
            raise DomainError("compatibility evidence is required")
        payload = self.model_dump(mode="json")
        payload.update({
            "calibration_status": IdentityCalibrationStatus.VERIFIED,
            "compatibility_status": IdentityCompatibilityStatus.VERIFIED,
            "calibration_results": dict(calibration_results),
            "compatibility": dict(compatibility or self.compatibility),
            "calibrated_at": calibrated_at or utc_now(),
            "calibration_evidence": tuple(calibration_evidence) if calibration_evidence is not None else self.calibration_evidence,
            "checksum": "",
        })
        return type(self).model_validate(payload)

    @property
    def calibration_matrix(self) -> tuple[CalibrationEvidence, ...]:
        """Compatibility alias for matrix-oriented API consumers."""

        return self.calibration_evidence


class CharacterIdentityVersion(BaseModel):
    """Versioned character identity definition; prompt text is optional."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version_id: str = Field(default_factory=lambda: opaque_id("idv"))
    pack_id: str
    workspace_id: str
    project_id: str
    version: int = Field(ge=1)
    references: tuple[IdentityReference, ...] = ()
    traits: tuple[str, ...] = ()
    must_preserve: tuple[str, ...] = ()
    may_vary: tuple[str, ...] = ()
    avoid: tuple[str, ...] = ()
    prompt: str = Field(default="", max_length=100_000)
    negative_prompt: str = Field(default="", max_length=100_000)
    lora_asset_id: str | None = None
    strategy_profile_id: str | None = None
    checksum: str = ""
    status: Literal["draft", "published", "rejected"] = "draft"
    successor_version_id: str | None = None
    immutable: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    published_at: datetime | None = None

    @field_validator("version_id", "pack_id", "workspace_id", "project_id", "lora_asset_id", "successor_version_id", "strategy_profile_id")
    @classmethod
    def version_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("identity version identifiers must be opaque")
        return value

    @field_validator("traits", "must_preserve", "may_vary", "avoid")
    @classmethod
    def safe_labels(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)) or any(not value or len(value) > 160 for value in values):
            raise ValueError("identity labels must be unique and bounded")
        for value in values:
            _validate_safe_string(value)
        return values

    @model_validator(mode="after")
    def identity_types(self) -> "CharacterIdentityVersion":
        expected = {"version_id": "idv_", "pack_id": "idp_", "workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.lora_asset_id is not None and not self.lora_asset_id.startswith("ast_"):
            raise ValueError("identity LoRA must be an Asset reference")
        if self.strategy_profile_id is not None and not self.strategy_profile_id.startswith("isp_"):
            raise ValueError("strategy_profile_id must reference an Identity Strategy Profile")
        _scan_untrusted_values({"prompt": self.prompt, "negative_prompt": self.negative_prompt})
        if not self.immutable:
            raise ValueError("identity versions are immutable")
        canonical = self.model_dump(mode="json", exclude={"checksum", "created_at", "published_at", "status"})
        expected_checksum = hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if self.checksum and not _HEX64.fullmatch(self.checksum):
            raise ValueError("identity version checksum must be SHA-256")
        if not self.checksum:
            object.__setattr__(self, "checksum", expected_checksum)
        elif self.checksum != expected_checksum:
            raise ValueError("identity version checksum does not match its scoped content")
        return self

    def publish(self, *, strategy: IdentityStrategyProfile | None = None, published_at: datetime | None = None) -> "CharacterIdentityVersion":
        approved = [reference for reference in self.references if reference.approved and not reference.rejected]
        if len(approved) < 2:
            raise DomainError("an identity version requires at least two approved references")
        if strategy is None:
            raise DomainError("a verified identity strategy profile is required before publish")
        if strategy.identity_version_id != self.version_id or strategy.workspace_id != self.workspace_id or strategy.project_id != self.project_id:
            raise DomainError("identity strategy profile is outside the identity scope")
        if not strategy.publishable:
            raise DomainError("identity strategy calibration and compatibility must both be verified")
        payload = self.model_dump(mode="json")
        payload.update({
            "status": "published",
            "published_at": published_at or utc_now(),
            "strategy_profile_id": strategy.strategy_profile_id,
            "checksum": "",
        })
        return type(self).model_validate(payload)


class CharacterIdentityPack(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str = Field(default_factory=lambda: opaque_id("idp"))
    workspace_id: str
    project_id: str
    name: str = Field(min_length=1, max_length=160)
    status: Literal["draft", "published", "archived"] = "draft"
    latest_version_id: str | None = None
    successor_pack_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("pack_id", "workspace_id", "project_id", "latest_version_id", "successor_pack_id")
    @classmethod
    def pack_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("identity pack identifiers must be opaque")
        return value

    @model_validator(mode="after")
    def pack_id_types(self) -> "CharacterIdentityPack":
        expected = {"pack_id": "idp_", "workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        return self


class PatternSourceType(StrEnum):
    ASSET = "asset"
    OUTPUT_VERSION = "output_version"


class PatternVersion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version_id: str = Field(default_factory=lambda: opaque_id("ptv"))
    pattern_id: str
    workspace_id: str
    project_id: str
    version: int = Field(ge=1)
    pose: str = ""
    composition: str = ""
    camera: str = ""
    framing: str = ""
    crop: CropRect | None = None
    gaze: str = ""
    background_layout: str = ""
    character_slots: tuple[str, ...] = ()
    take: tuple[str, ...] = ()
    do_not_take: tuple[str, ...] = ()
    source_type: PatternSourceType | None = None
    source_asset_id: str | None = None
    source_output_id: str | None = None
    control_asset_ids: tuple[str, ...] = ()
    variation: dict[str, Any] = Field(default_factory=dict)
    compatibility: dict[str, Any] = Field(default_factory=dict)
    status: Literal["draft", "published", "rejected"] = "draft"
    immutable: bool = True
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("version_id", "pattern_id", "workspace_id", "project_id", "source_asset_id", "source_output_id")
    @classmethod
    def pattern_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("pattern identifiers must be opaque")
        return value

    @field_validator("control_asset_ids")
    @classmethod
    def control_assets_opaque(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.startswith("ast_") or not _OPAQUE_ID.fullmatch(value) for value in values):
            raise ValueError("pattern controls must reference Assets")
        return values

    @model_validator(mode="after")
    def pattern_types_and_sources(self) -> "PatternVersion":
        expected = {"version_id": "ptv_", "pattern_id": "pat_", "workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.source_type is None and (self.source_asset_id is not None or self.source_output_id is not None):
            raise ValueError("pattern source_type is required when a source is provided")
        if self.source_type == PatternSourceType.ASSET and (self.source_asset_id is None or self.source_output_id is not None):
            raise ValueError("asset pattern source is malformed")
        if self.source_type == PatternSourceType.OUTPUT_VERSION and (self.source_output_id is None or self.source_asset_id is not None):
            raise ValueError("output pattern source is malformed")
        if self.source_asset_id is not None and not self.source_asset_id.startswith("ast_"):
            raise ValueError("pattern source asset must reference an Asset")
        if self.source_output_id is not None and not self.source_output_id.startswith("outv_"):
            raise ValueError("pattern source output must reference an Output Version")
        _scan_untrusted_values({"pose": self.pose, "composition": self.composition, "camera": self.camera, "framing": self.framing, "gaze": self.gaze, "background_layout": self.background_layout, "variation": self.variation, "compatibility": self.compatibility})
        if not self.immutable:
            raise ValueError("pattern versions are immutable")
        return self


def pattern_version_reference_payload(version: PatternVersion) -> dict[str, Any]:
    """Return the immutable semantic projection used by public references.

    A PatternVersion row contains persistence metadata (status, timestamps,
    and the database checksum) that must not change the checksum pinned by a
    pipeline.  Keep this projection in the persistence-agnostic domain module
    so the API and worker cannot drift into hashing different payloads.
    """

    definition: dict[str, Any] = {
        "pose": version.pose,
        "composition": version.composition,
        "camera": version.camera,
        "framing": version.framing,
        "crop": version.crop.model_dump(mode="json") if version.crop else None,
        "gaze": version.gaze,
        "background_layout": version.background_layout,
        "character_slots": list(version.character_slots),
        "take": list(version.take),
        "do_not_take": list(version.do_not_take),
        "source_output_version_id": version.source_output_id,
        "source_asset_id": version.source_asset_id,
        "control_asset_ids": list(version.control_asset_ids),
        # Variation keys are part of the public semantic definition.  This
        # preserves the existing API contract where they are flattened into
        # the definition projection (including its key override semantics).
        **version.variation,
    }
    return definition


def pattern_version_reference_checksum(version: PatternVersion) -> str:
    """Compute the canonical checksum pinned by Pipeline Pattern refs."""

    canonical = pattern_version_reference_payload(version)
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Pattern(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_id: str = Field(default_factory=lambda: opaque_id("pat"))
    workspace_id: str
    project_id: str
    name: str = Field(min_length=1, max_length=160)
    latest_version_id: str | None = None
    status: Literal["draft", "published", "archived"] = "draft"
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def pattern_header_types(self) -> "Pattern":
        expected = {"pattern_id": "pat_", "workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.latest_version_id is not None and (not _OPAQUE_ID.fullmatch(self.latest_version_id) or not self.latest_version_id.startswith("ptv_")):
            raise ValueError("pattern latest version is malformed")
        return self


class PatternSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    set_id: str = Field(default_factory=lambda: opaque_id("pts"))
    workspace_id: str
    project_id: str
    name: str = Field(min_length=1, max_length=160)
    pattern_version_ids: tuple[str, ...] = Field(min_length=1, max_length=128)
    ordering: tuple[str, ...] = ()
    keep_preview: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    change_preview: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def set_types(self) -> "PatternSet":
        expected = {"set_id": "pts_", "workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if any(not _OPAQUE_ID.fullmatch(value) or not value.startswith("ptv_") for value in self.pattern_version_ids):
            raise ValueError("pattern set entries must be pattern versions")
        if self.ordering and (len(self.ordering) != len(self.pattern_version_ids) or set(self.ordering) != set(self.pattern_version_ids)):
            raise ValueError("pattern set ordering must match entries")
        return self


class RenderProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(default_factory=lambda: opaque_id("rpf"))
    workspace_id: str
    project_id: str
    name: str = Field(min_length=1, max_length=160)
    workflow_version_id: str
    required_models: tuple[str, ...] = ()
    required_custom_nodes: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    enabled: bool = False
    verification: Literal["unverified", "verified", "blocked"] = "unverified"
    evidence: dict[str, Any] = Field(default_factory=dict)
    # Server-owned Comfy image selection and workflow hash crosswalk.  Legacy
    # profiles may omit this until the image registry is provisioned; Core
    # Image production batches fail closed when it is absent.
    image_execution_binding: ImageExecutionBinding | None = None
    is_default: bool = False
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def profile_types(self) -> "RenderProfile":
        expected = {"profile_id": "rpf_", "workspace_id": "wsp_", "project_id": "prj_", "workflow_version_id": "wfv_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.enabled and self.verification != "verified":
            raise ValueError("only verified render profiles may be enabled")
        _scan_untrusted_values(self.evidence)
        if self.image_execution_binding is not None and self.image_execution_binding.workflow_version_id != self.workflow_version_id:
            raise ValueError("render profile image binding workflow does not match profile")
        return self


class WorkflowSelector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    selector_id: str = Field(default_factory=lambda: opaque_id("wsl"))
    profile_id: str
    workflow_version_id: str
    enabled: bool
    verification: Literal["unverified", "verified", "blocked"]
    reason: str | None = None

    @model_validator(mode="after")
    def selector_types(self) -> "WorkflowSelector":
        if not self.selector_id.startswith("wsl_") or not self.profile_id.startswith("rpf_") or not self.workflow_version_id.startswith("wfv_"):
            raise ValueError("workflow selector identifiers are malformed")
        if self.enabled and self.verification != "verified":
            raise ValueError("unverified selector cannot be enabled")
        return self


class ComposePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    compose_id: str = Field(default_factory=lambda: opaque_id("cmp"))
    workspace_id: str
    project_id: str
    identity_version_id: str
    pattern_version_ids: tuple[str, ...] = Field(min_length=1, max_length=32)
    render_profile_id: str
    seeds: tuple[int, ...] = Field(min_length=1, max_length=128)
    prompt: str = Field(default="", max_length=100_000)
    negative_prompt: str = Field(default="", max_length=100_000)
    immutable: bool = True
    plan_checksum: str = ""
    # Resolved server-owned image binding copied from the selected Render
    # Profile.  Its checksum is included in plan_checksum so a retry cannot
    # drift to another model/workflow after preview.
    image_execution_binding: ImageExecutionBinding | None = None
    identity_version_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    strategy_profile_id: str | None = None
    strategy_profile_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    pattern_version_checksums: dict[str, str] = Field(default_factory=dict)
    execution_binding_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    principal_id: str | None = None
    idempotency_key: str | None = None
    request_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def compose_types(self) -> "ComposePlan":
        expected = {"compose_id": "cmp_", "workspace_id": "wsp_", "project_id": "prj_", "identity_version_id": "idv_", "render_profile_id": "rpf_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if any(not value.startswith("ptv_") for value in self.pattern_version_ids):
            raise ValueError("compose plans must reference pattern versions")
        _scan_untrusted_values({"prompt": self.prompt, "negative_prompt": self.negative_prompt})
        if not self.immutable:
            raise ValueError("compose plan is immutable")
        if self.image_execution_binding is not None:
            if self.image_execution_binding.workflow_version_id == "":
                raise ValueError("compose plan image binding is invalid")
            if self.execution_binding_checksum is not None and self.execution_binding_checksum != self.image_execution_binding.binding_checksum:
                raise ValueError("compose plan binding checksum does not match its binding")
            if self.execution_binding_checksum is None:
                object.__setattr__(self, "execution_binding_checksum", self.image_execution_binding.binding_checksum)
        if any(not _HEX64.fullmatch(value) for value in self.pattern_version_checksums.values()):
            raise ValueError("pattern version checksums must be SHA-256")
        if self.strategy_profile_id is not None and not self.strategy_profile_id.startswith("isp_"):
            raise ValueError("strategy_profile_id must reference an Identity Strategy Profile")
        return self


class BatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str = Field(default_factory=lambda: opaque_id("bti"))
    batch_id: str
    workspace_id: str
    project_id: str
    identity_version_id: str
    pattern_version_id: str
    render_profile_id: str
    seed: int
    stable_prompt_id: str = Field(default_factory=lambda: opaque_id("prm"))
    run_id: str
    manifest_id: str
    output_version_id: str | None = None
    status: RunStatus = RunStatus.QUEUED
    output_asset_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def batch_item_types(self) -> "BatchItem":
        expected = {"item_id": "bti_", "batch_id": "bat_", "workspace_id": "wsp_", "project_id": "prj_", "identity_version_id": "idv_", "pattern_version_id": "ptv_", "render_profile_id": "rpf_", "stable_prompt_id": "prm_", "run_id": "run_", "manifest_id": "man_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.output_version_id is not None and (not _OPAQUE_ID.fullmatch(self.output_version_id) or not self.output_version_id.startswith("outv_")):
            raise ValueError("output_version_id has the wrong identifier type")
        if any(not value.startswith("ast_") for value in self.output_asset_ids):
            raise ValueError("batch outputs must reference Assets")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str = Field(default_factory=lambda: opaque_id("bat"))
    workspace_id: str
    project_id: str
    compose_id: str
    identity_version_id: str
    pattern_version_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    items: tuple[BatchItem, ...] = ()
    status: Literal["draft", "queued", "running", "partial", "completed", "failed", "cancelled"] = "draft"
    idempotency_key: str
    plan_checksum: str
    request_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("idempotency_key")
    @classmethod
    def idempotency_safe(cls, value: str) -> str:
        if not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid batch idempotency key")
        return value

    @model_validator(mode="after")
    def batch_types_and_matrix(self) -> "Batch":
        expected = {"batch_id": "bat_", "workspace_id": "wsp_", "project_id": "prj_", "compose_id": "cmp_", "identity_version_id": "idv_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if any(not value.startswith("ptv_") for value in self.pattern_version_ids):
            raise ValueError("batch patterns must be pattern versions")
        if len(self.items) and len(self.items) != len(self.pattern_version_ids) * len(self.seeds):
            raise ValueError("batch item matrix does not match patterns and seeds")
        return self


class EvaluationSourceType(StrEnum):
    ASSET = "asset"
    OUTPUT_VERSION = "output_version"
    STAGE = "stage"
    PATTERN_VERSION = "pattern_version"


class SourceSnapshot(BaseModel):
    """Immutable, scope-bound source lineage used by Compare/Evaluation.

    A gallery card is only a projection.  Compare and Evaluation therefore
    persist the canonical source id/checksum together with the optional
    backing lineage needed to reconstruct the source after a restart.  The
    model intentionally contains no URLs, paths, provider payloads, or
    mutable display state.  ``workspace_id``/``project_id`` are the durable
    scope (a full :class:`ScopeContext` is not appropriate for an immutable
    historical record because it contains a live session and role).

    ``source_checksum`` and ``backing_checksum`` are accepted as input aliases
    for older callers; ``checksum`` and ``backing_asset_checksum`` are the
    canonical serialized names.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: EvaluationSourceType
    source_id: str
    checksum: str = Field(
        validation_alias=AliasChoices("checksum", "source_checksum"),
        serialization_alias="checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    workspace_id: str
    project_id: str
    # Gallery is a projection handle, never the canonical source authority;
    # keeping it optional lets a Compare response preserve the user's ordered
    # card mapping without weakening source_id typing.
    gallery_id: str | None = None
    backing_asset_id: str | None = None
    backing_asset_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("backing_asset_checksum", "backing_checksum"),
        serialization_alias="backing_asset_checksum",
        pattern=r"^[0-9a-f]{64}$",
    )
    output_version_id: str | None = None
    pipeline_output_id: str | None = None
    run_id: str | None = None
    stage_id: str | None = None
    stage_index: int | None = Field(default=None, ge=1, le=3)
    manifest_id: str | None = None
    pattern_version_id: str | None = None
    stage: str | None = Field(default=None, min_length=1, max_length=80)
    state: Literal["ready", "quarantined", "trashed", "archived"] | None = None
    label: str | None = Field(default=None, min_length=1, max_length=512)
    media_type: Literal["picture", "video", "audio"] | None = None
    mime_type: str | None = Field(default=None, min_length=1, max_length=127)
    thumbnail_url: str | None = None
    poster_url: str | None = None
    content_url: str | None = None
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)
    duration_ms: int | None = Field(default=None, ge=0)
    immutable: bool = True

    @field_validator(
        "source_id",
        "workspace_id",
        "project_id",
        "gallery_id",
        "backing_asset_id",
        "output_version_id",
        "pipeline_output_id",
        "run_id",
        "stage_id",
        "manifest_id",
        "pattern_version_id",
    )
    @classmethod
    def snapshot_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("source snapshot identifiers must be opaque server-issued IDs")
        return value

    @model_validator(mode="after")
    def validate_snapshot_lineage(self) -> SourceSnapshot:
        expected_scope = {"workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected_scope.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")

        expected_source_prefix = {
            EvaluationSourceType.ASSET: "ast_",
            EvaluationSourceType.OUTPUT_VERSION: "outv_",
            EvaluationSourceType.PATTERN_VERSION: "ptv_",
        }.get(self.source_type)
        source_prefix_ok = (
            self.source_id.startswith(expected_source_prefix)
            if expected_source_prefix is not None
            else self.source_id.startswith(("stg_", "sgr_"))
        )
        if not source_prefix_ok:
            raise ValueError("source_id does not match source_type")
        if self.source_type == EvaluationSourceType.STAGE and not self.source_id.startswith(("stg_", "sgr_")):
            raise ValueError("stage source_id must reference a stage or stage-run")

        optional_prefixes = {
            "gallery_id": "gal_",
            "backing_asset_id": "ast_",
            "output_version_id": "outv_",
            "pipeline_output_id": "out_",
            "run_id": "run_",
            "stage_id": ("stg_", "sgr_"),
            "manifest_id": "man_",
            "pattern_version_id": "ptv_",
        }
        for field_name, prefix in optional_prefixes.items():
            value = getattr(self, field_name)
            if value is not None and not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")

        if (self.backing_asset_id is None) != (self.backing_asset_checksum is None):
            raise ValueError("backing asset id and checksum must be supplied together")
        if self.source_type == EvaluationSourceType.ASSET and self.backing_asset_id is not None and (
            self.backing_asset_id != self.source_id or self.backing_asset_checksum != self.checksum
        ):
            raise ValueError("asset source snapshot backing asset must match its canonical source")
        if self.source_type == EvaluationSourceType.OUTPUT_VERSION and self.output_version_id is not None and self.output_version_id != self.source_id:
            raise ValueError("output_version source snapshot must pin the canonical output version")
        if self.source_type == EvaluationSourceType.STAGE and self.stage_id is not None and self.stage_id != self.source_id:
            raise ValueError("stage source snapshot must pin the canonical stage id")
        if self.source_type == EvaluationSourceType.PATTERN_VERSION and self.pattern_version_id is not None and self.pattern_version_id != self.source_id:
            raise ValueError("pattern source snapshot must pin the canonical pattern version")
        if self.stage is not None:
            _validate_safe_string(self.stage)
        if self.label is not None:
            _validate_safe_string(self.label)
        if self.mime_type is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]*/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]*",
            self.mime_type,
        ):
            raise ValueError("source snapshot mime_type is invalid")
        for field_name, route in (
            ("thumbnail_url", "thumbnail"),
            ("poster_url", "poster"),
            ("content_url", "content"),
        ):
            value = getattr(self, field_name)
            if value is not None and not re.fullmatch(
                r"/api/v1/assets/ast_[A-Za-z0-9_-]{8,160}/(?:content|thumbnail|poster)",
                value,
            ):
                raise ValueError(f"{field_name} must be a canonical asset route")
            if value is not None and self.backing_asset_id is not None:
                expected_route = f"/api/v1/assets/{self.backing_asset_id}/{route}"
                if value != expected_route:
                    raise ValueError(f"{field_name} does not match backing_asset_id")
        if not self.immutable:
            raise ValueError("source snapshots are immutable")
        return self

    @property
    def source_checksum(self) -> str:
        """Compatibility accessor for pre-canonical callers."""

        return self.checksum

    @property
    def backing_checksum(self) -> str | None:
        """Compatibility accessor for the shorter backing checksum name."""

        return self.backing_asset_checksum


class ComparisonSourceIntent(BaseModel):
    """Browser-owned input for a comparison; all facts are server-resolved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["gallery", "output_version", "pipeline_output", "stage", "asset", "pattern_version"]
    source_id: str

    @field_validator("source_id")
    @classmethod
    def intent_id_opaque(cls, value: str) -> str:
        if not _OPAQUE_ID.fullmatch(value):
            raise ValueError("comparison source intent must use an opaque ID")
        return value

    @model_validator(mode="after")
    def intent_prefix(self) -> "ComparisonSourceIntent":
        prefixes = {
            "gallery": ("gal_",),
            "output_version": ("outv_",),
            "pipeline_output": ("out_",),
            "stage": ("stg_", "sgr_", "run_"),
            "asset": ("ast_",),
            "pattern_version": ("ptv_",),
        }
        if not self.source_id.startswith(prefixes[self.source_type]):
            raise ValueError("comparison source intent ID does not match source_type")
        return self


class ComparisonSet(BaseModel):
    """Ordered, immutable set of Gallery sources selected for Compare."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    compare_id: str = Field(
        default_factory=lambda: opaque_id("cmpr"),
        validation_alias=AliasChoices("compare_id", "comparison_id"),
        serialization_alias="compare_id",
    )
    workspace_id: str
    project_id: str
    gallery_ids: tuple[str, ...] = Field(
        validation_alias="gallery_ids",
        serialization_alias="gallery_ids",
        min_length=2,
        max_length=1000,
    )
    source_snapshots: tuple[SourceSnapshot, ...] = Field(
        validation_alias=AliasChoices("source_snapshots", "sources"),
        serialization_alias="source_snapshots",
        min_length=2,
        max_length=1000,
    )
    group_by: Literal["pattern", "seed", "stage"] = "pattern"
    # Empty means "derive from the ordered set"; a supplied value is checked
    # in the model validator so old callers can omit it without weakening the
    # checksum invariant.
    comparison_checksum: str = ""
    winner_gallery_id: str | None = None
    winner_source_snapshot: SourceSnapshot | None = Field(
        default=None,
        validation_alias=AliasChoices("winner_source_snapshot", "winner", "winner_snapshot"),
        serialization_alias="winner_source_snapshot",
    )
    evaluation_id: str | None = None
    receipt_id: str | None = None
    decision_sequence: int | None = Field(default=None, ge=1)
    idempotency_key: str | None = None
    request_digest: str | None = None
    status: Literal["open", "winner_saved"] = "open"
    updated_at: datetime | None = None
    immutable: bool = True
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("compare_id", "workspace_id", "project_id", "winner_gallery_id", "evaluation_id", "receipt_id")
    @classmethod
    def comparison_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("comparison identifiers must be opaque server-issued IDs")
        return value

    @field_validator("idempotency_key")
    @classmethod
    def comparison_idempotency_safe(cls, value: str | None) -> str | None:
        if value is not None and not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid comparison idempotency key")
        return value

    @field_validator("request_digest")
    @classmethod
    def comparison_request_digest_safe(cls, value: str | None) -> str | None:
        if value is not None and not _HEX64.fullmatch(value):
            raise ValueError("comparison request_digest must be SHA-256")
        return value

    @field_validator("gallery_ids")
    @classmethod
    def gallery_ids_valid(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("comparison gallery ids must be unique and ordered")
        if any(not _OPAQUE_ID.fullmatch(value) or not value.startswith("gal_") for value in values):
            raise ValueError("comparison gallery ids must be Gallery identifiers")
        return values

    @staticmethod
    def checksum_for(
        *,
        workspace_id: str,
        project_id: str,
        gallery_ids: tuple[str, ...],
        source_snapshots: tuple[SourceSnapshot, ...],
        group_by: str,
    ) -> str:
        """Compute the deterministic checksum for one ordered comparison."""

        payload = {
            "workspace_id": workspace_id,
            "project_id": project_id,
            "gallery_ids": list(gallery_ids),
            "source_snapshots": [item.model_dump(mode="json") for item in source_snapshots],
            "group_by": group_by,
        }
        return body_digest(payload)

    @model_validator(mode="after")
    def validate_comparison(self) -> ComparisonSet:
        for field_name, prefixes in (("compare_id", ("cmpr_", "cpr_")), ("workspace_id", ("wsp_",)), ("project_id", ("prj_",))):
            if not getattr(self, field_name).startswith(prefixes):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.evaluation_id is not None and not self.evaluation_id.startswith("eva_"):
            raise ValueError("evaluation_id must reference an Evaluation")
        if self.receipt_id is not None and not self.receipt_id.startswith("cwr_"):
            raise ValueError("receipt_id must reference a Compare winner receipt")
        if self.request_digest is not None and not _HEX64.fullmatch(self.request_digest):
            raise ValueError("comparison request_digest must be SHA-256")
        if self.decision_sequence is not None and self.decision_sequence < 1:
            raise ValueError("comparison decision_sequence must be positive")
        if self.winner_gallery_id is not None and self.winner_gallery_id not in self.gallery_ids:
            raise ValueError("comparison winner must be one of the selected gallery ids")
        if len(self.source_snapshots) != len(self.gallery_ids):
            raise ValueError("comparison gallery ids and source snapshots must have the same cardinality")
        source_keys = [(item.source_type, item.source_id, item.checksum) for item in self.source_snapshots]
        if len(source_keys) != len(set(source_keys)):
            raise ValueError("comparison source snapshots must be unique")
        for snapshot in self.source_snapshots:
            if snapshot.workspace_id != self.workspace_id or snapshot.project_id != self.project_id:
                raise ValueError("comparison source snapshot is outside the comparison scope")
        if self.winner_source_snapshot is not None:
            if self.winner_source_snapshot not in self.source_snapshots:
                raise ValueError("comparison winner source snapshot must be one of the selected sources")
            if self.winner_gallery_id is None:
                raise ValueError("winner_gallery_id is required with winner_source_snapshot")
            winner_index = self.gallery_ids.index(self.winner_gallery_id)
            if self.winner_source_snapshot != self.source_snapshots[winner_index]:
                raise ValueError("winner source snapshot does not match its ordered gallery member")
            if self.winner_source_snapshot.workspace_id != self.workspace_id or self.winner_source_snapshot.project_id != self.project_id:
                raise ValueError("comparison winner source snapshot is outside the comparison scope")
        if not self.immutable:
            raise ValueError("comparison sets are immutable")
        if self.winner_source_snapshot is not None:
            object.__setattr__(self, "status", "winner_saved")
        expected = self.checksum_for(
            workspace_id=self.workspace_id,
            project_id=self.project_id,
            gallery_ids=self.gallery_ids,
            source_snapshots=self.source_snapshots,
            group_by=self.group_by,
        )
        if not self.comparison_checksum:
            object.__setattr__(self, "comparison_checksum", expected)
        elif not _HEX64.fullmatch(self.comparison_checksum):
            raise ValueError("comparison checksum must be SHA-256")
        elif self.comparison_checksum != expected:
            raise ValueError("comparison checksum does not match its ordered source set")
        return self

    @property
    def comparison_id(self) -> str:
        """Compatibility accessor for the verbose comparison id spelling."""

        return self.compare_id

class CompareWinnerReceipt(BaseModel):
    """Append-only, idempotent receipt for a Compare winner selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str = Field(default_factory=lambda: opaque_id("cwr"))
    compare_id: str = Field(validation_alias=AliasChoices("compare_id", "comparison_id"), serialization_alias="compare_id")
    workspace_id: str
    project_id: str
    evaluator_principal_id: str = Field(validation_alias=AliasChoices("evaluator_principal_id", "evaluator"), serialization_alias="evaluator_principal_id")
    gallery_ids: tuple[str, ...] = Field(
        validation_alias="gallery_ids",
        serialization_alias="gallery_ids",
        min_length=2,
        max_length=1000,
    )
    source_snapshots: tuple[SourceSnapshot, ...] = Field(
        validation_alias=AliasChoices("source_snapshots", "sources"),
        serialization_alias="source_snapshots",
        min_length=2,
        max_length=1000,
    )
    comparison_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_comparison_checksum: str = Field(validation_alias=AliasChoices("expected_comparison_checksum", "expected_checksum"), serialization_alias="expected_comparison_checksum", pattern=r"^[a-f0-9]{64}$")
    winner_gallery_id: str
    winner_source_snapshot: SourceSnapshot = Field(validation_alias=AliasChoices("winner_source_snapshot", "winner_source"), serialization_alias="winner_source_snapshot")
    winner_checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    evaluation_id: str | None = None
    idempotency_key: str
    request_digest: str
    decision_sequence: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=utc_now)
    immutable: bool = True

    @field_validator("receipt_id", "compare_id", "workspace_id", "project_id", "evaluator_principal_id", "winner_gallery_id", "evaluation_id")
    @classmethod
    def receipt_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("compare receipt identifiers must be opaque server-issued IDs")
        return value

    @field_validator("gallery_ids")
    @classmethod
    def receipt_gallery_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if values and (len(values) != len(set(values)) or any(not value.startswith("gal_") for value in values)):
            raise ValueError("receipt gallery ids must be unique Gallery identifiers")
        return values

    @field_validator("idempotency_key")
    @classmethod
    def receipt_idempotency_safe(cls, value: str) -> str:
        if not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid compare receipt idempotency key")
        return value

    @field_validator("request_digest")
    @classmethod
    def receipt_digest_safe(cls, value: str) -> str:
        if not _HEX64.fullmatch(value):
            raise ValueError("compare receipt request_digest must be SHA-256")
        return value

    @model_validator(mode="after")
    def validate_receipt(self) -> CompareWinnerReceipt:
        for field_name, prefixes in (("receipt_id", ("cwr_",)), ("compare_id", ("cmpr_", "cpr_")), ("workspace_id", ("wsp_",)), ("project_id", ("prj_",)), ("evaluator_principal_id", ("prn_",)), ("winner_gallery_id", ("gal_",))):
            if not getattr(self, field_name).startswith(prefixes):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.evaluation_id is not None and not self.evaluation_id.startswith("eva_"):
            raise ValueError("evaluation_id must reference an Evaluation")
        if self.gallery_ids and self.winner_gallery_id not in self.gallery_ids:
            raise ValueError("winner_gallery_id must be one of the comparison gallery ids")
        if self.winner_source_snapshot not in self.source_snapshots:
            raise ValueError("winner source snapshot must be one of the ordered comparison sources")
        winner_index = self.gallery_ids.index(self.winner_gallery_id)
        if self.winner_source_snapshot != self.source_snapshots[winner_index]:
            raise ValueError("winner source snapshot does not match its ordered gallery member")
        if self.decision_sequence < 1:
            raise ValueError("decision_sequence must be positive")
        for snapshot in self.source_snapshots:
            if snapshot.workspace_id != self.workspace_id or snapshot.project_id != self.project_id:
                raise ValueError("receipt source snapshot is outside the receipt scope")
        if self.winner_source_snapshot.workspace_id != self.workspace_id or self.winner_source_snapshot.project_id != self.project_id:
            raise ValueError("receipt winner source snapshot is outside the receipt scope")
        if self.winner_checksum is not None and self.winner_checksum != self.winner_source_snapshot.checksum:
            raise ValueError("winner checksum does not match the selected source snapshot")
        if self.expected_comparison_checksum != self.comparison_checksum:
            raise ValueError("expected comparison checksum does not match the durable comparison")
        if not self.immutable:
            raise ValueError("compare winner receipts are append-only")
        return self


# Compatibility names used by early Compare/Evaluation design notes.
EvaluationSourceSnapshot = SourceSnapshot
Compare = ComparisonSet
Comparison = ComparisonSet
ComparisonWinnerReceipt = CompareWinnerReceipt


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evaluation_id: str = Field(default_factory=lambda: opaque_id("eva"))
    workspace_id: str
    project_id: str
    # ``source_type``/``source_id`` are retained as the legacy flattened
    # source contract.  New Compare callers may provide only
    # ``source_snapshot``; the post-validator derives these values so old
    # repositories and serializers continue to see the same fields.
    source_type: EvaluationSourceType | None = None
    source_id: str | None = None
    source_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("source_checksum", "checksum"),
        serialization_alias="source_checksum",
    )
    # Flattened source aliases used by the public Gallery/Evaluation DTO.
    # They are projections of ``source_snapshot`` when supplied and remain
    # nullable for historical source_type/source_id-only rows.
    output_version_id: str | None = None
    asset_id: str | None = None
    stage: str | None = None
    pattern_version_id: str | None = None
    source_output_version_id: str | None = None
    decision: OutputDecision
    score: float | None = Field(default=None, ge=0, le=1)
    # Evaluation contract and durable column allow the full 2000-character
    # rationale; keep the domain bound aligned with API/OpenAPI and schema
    # validators so valid Compare metadata is not rejected after transport.
    reason: str = Field(min_length=1, max_length=2000)
    dimensions: dict[str, float] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("dimensions", "dimension"),
        serialization_alias="dimensions",
    )
    tags: tuple[str, ...] = ()
    notes: str = Field(min_length=1, max_length=10_000)
    winner: bool = False
    evaluator_principal_id: str = Field(
        validation_alias=AliasChoices("evaluator_principal_id", "evaluator"),
        serialization_alias="evaluator_principal_id",
    )
    # Compare/Evaluation durable source lineage.  All fields are optional so
    # rows written by pre-0034 clients remain valid; when present they are
    # immutable typed snapshots and are checked against the flattened legacy
    # fields and the same workspace/project scope.
    source_snapshot: SourceSnapshot | None = None
    source_snapshots: tuple[SourceSnapshot, ...] = ()
    winner_source_snapshot: SourceSnapshot | None = None
    compare_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("compare_id", "comparison_id"),
        serialization_alias="compare_id",
    )
    winner_gallery_id: str | None = None
    comparison_checksum: str | None = None
    expected_comparison_checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("expected_comparison_checksum", "expected_checksum"),
        serialization_alias="expected_comparison_checksum",
    )
    receipt_id: str | None = None
    idempotency_key: str | None = None
    request_digest: str | None = None
    stage_id: str | None = None
    immutable: bool = True
    updated_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("evaluation_id", "workspace_id", "project_id", "compare_id", "winner_gallery_id", "receipt_id", "output_version_id", "asset_id", "stage", "pattern_version_id", "source_output_version_id")
    @classmethod
    def evaluation_ids_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("evaluation identifiers must be opaque server-issued IDs")
        return value

    @field_validator("source_id", "stage_id")
    @classmethod
    def evaluation_source_id_opaque(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("evaluation source must be opaque")
        return value

    @field_validator("source_checksum")
    @classmethod
    def evaluation_source_checksum_safe(cls, value: str | None) -> str | None:
        if value is not None and not _HEX64.fullmatch(value):
            raise ValueError("evaluation source_checksum must be SHA-256")
        return value

    @field_validator("source_snapshots")
    @classmethod
    def evaluation_snapshots_unique(cls, values: tuple[SourceSnapshot, ...]) -> tuple[SourceSnapshot, ...]:
        keys = [(item.source_type, item.source_id, item.checksum) for item in values]
        if len(keys) != len(set(keys)):
            raise ValueError("evaluation source snapshots must be unique")
        return values

    @field_validator("comparison_checksum", "expected_comparison_checksum")
    @classmethod
    def evaluation_checksum_safe(cls, value: str | None) -> str | None:
        if value is not None and not _HEX64.fullmatch(value):
            raise ValueError("evaluation comparison checksum must be SHA-256")
        return value

    @field_validator("idempotency_key")
    @classmethod
    def evaluation_idempotency_safe(cls, value: str | None) -> str | None:
        if value is not None and not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid evaluation idempotency key")
        return value

    @field_validator("request_digest")
    @classmethod
    def evaluation_request_digest_safe(cls, value: str | None) -> str | None:
        if value is not None and not _HEX64.fullmatch(value):
            raise ValueError("evaluation request_digest must be SHA-256")
        return value

    @model_validator(mode="after")
    def evaluation_types(self) -> Evaluation:
        expected = {"evaluation_id": "eva_", "workspace_id": "wsp_", "project_id": "prj_", "evaluator_principal_id": "prn_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.source_snapshot is None and self.source_snapshots and (self.source_type is None or self.source_id is None):
            first_snapshot = self.source_snapshots[0]
            object.__setattr__(self, "source_snapshot", first_snapshot)
            object.__setattr__(self, "source_type", first_snapshot.source_type)
            object.__setattr__(self, "source_id", first_snapshot.source_id)
        if self.source_snapshot is not None:
            if self.source_snapshot.workspace_id != self.workspace_id or self.source_snapshot.project_id != self.project_id:
                raise ValueError("evaluation source snapshot is outside the evaluation scope")
            if self.source_type is None:
                object.__setattr__(self, "source_type", self.source_snapshot.source_type)
            elif self.source_type != self.source_snapshot.source_type:
                raise ValueError("evaluation source_type does not match source_snapshot")
            if self.source_id is None:
                object.__setattr__(self, "source_id", self.source_snapshot.source_id)
            elif self.source_id != self.source_snapshot.source_id:
                raise ValueError("evaluation source_id does not match source_snapshot")
            if not self.source_snapshots:
                object.__setattr__(self, "source_snapshots", (self.source_snapshot,))
            if self.source_checksum is None:
                object.__setattr__(self, "source_checksum", self.source_snapshot.checksum)
            elif self.source_checksum != self.source_snapshot.checksum:
                raise ValueError("evaluation source_checksum does not match source_snapshot")
        if self.source_type is None or self.source_id is None:
            raise ValueError("evaluation requires a source or source_snapshot")
        if not _OPAQUE_ID.fullmatch(self.source_id):
            raise ValueError("evaluation source must be opaque")
        expected_source_prefix = {
            EvaluationSourceType.ASSET: "ast_",
            EvaluationSourceType.OUTPUT_VERSION: "outv_",
            EvaluationSourceType.PATTERN_VERSION: "ptv_",
        }.get(self.source_type)
        if expected_source_prefix is not None and not self.source_id.startswith(expected_source_prefix):
            raise ValueError("evaluation source_id does not match source_type")
        if self.source_type == EvaluationSourceType.STAGE and not self.source_id.startswith(("stg_", "sgr_")):
            raise ValueError("stage evaluation source must reference a stage or stage-run")
        flattened_sources = {
            "output_version_id": (self.output_version_id, "outv_"),
            "asset_id": (self.asset_id, "ast_"),
            "stage": (self.stage, ("stg_", "sgr_")),
            "pattern_version_id": (self.pattern_version_id, "ptv_"),
            "source_output_version_id": (self.source_output_version_id, "outv_"),
        }
        for field_name, (value, prefix) in flattened_sources.items():
            if value is not None and not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        canonical_flattened = {
            EvaluationSourceType.OUTPUT_VERSION: ("output_version_id", "source_output_version_id"),
            EvaluationSourceType.ASSET: ("asset_id",),
            EvaluationSourceType.STAGE: ("stage",),
            EvaluationSourceType.PATTERN_VERSION: ("pattern_version_id",),
        }.get(self.source_type, ())
        for field_name in canonical_flattened:
            value = getattr(self, field_name)
            if value is not None and value != self.source_id:
                raise ValueError(f"{field_name} does not match the canonical evaluation source")
        if self.source_snapshot is not None:
            # Fill the flattened projection only when the caller omitted it;
            # an explicitly supplied mismatch was rejected above.
            projection = {
                EvaluationSourceType.OUTPUT_VERSION: {"output_version_id": self.source_snapshot.output_version_id or self.source_snapshot.source_id, "source_output_version_id": self.source_snapshot.output_version_id or self.source_snapshot.source_id},
                EvaluationSourceType.ASSET: {"asset_id": self.source_snapshot.backing_asset_id or (self.source_snapshot.source_id if self.source_snapshot.source_id.startswith("ast_") else None)},
                EvaluationSourceType.STAGE: {"stage": self.source_snapshot.stage_id or self.source_snapshot.source_id},
                EvaluationSourceType.PATTERN_VERSION: {"pattern_version_id": self.source_snapshot.pattern_version_id or self.source_snapshot.source_id},
            }.get(self.source_type, {})
            for field_name, value in projection.items():
                if value is not None and getattr(self, field_name) is None:
                    object.__setattr__(self, field_name, value)
        for snapshot in self.source_snapshots:
            if snapshot.workspace_id != self.workspace_id or snapshot.project_id != self.project_id:
                raise ValueError("evaluation source snapshot is outside the evaluation scope")
        if self.source_snapshot is not None and self.source_snapshot not in self.source_snapshots:
            raise ValueError("evaluation source_snapshot must be one of source_snapshots")
        if self.winner_source_snapshot is not None:
            if self.winner_source_snapshot not in self.source_snapshots:
                raise ValueError("winner_source_snapshot must be one of source_snapshots")
            if self.winner_gallery_id is None and self.compare_id is not None:
                raise ValueError("compare-linked winner_source_snapshot requires winner_gallery_id")
            if self.winner_source_snapshot.workspace_id != self.workspace_id or self.winner_source_snapshot.project_id != self.project_id:
                raise ValueError("winner_source_snapshot is outside the evaluation scope")
        for field_name, prefixes in (("compare_id", ("cmpr_", "cpr_")), ("winner_gallery_id", ("gal_",)), ("receipt_id", ("cwr_",))):
            value = getattr(self, field_name)
            if value is not None and not value.startswith(prefixes):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.stage_id is not None and not self.stage_id.startswith(("stg_", "sgr_")):
            raise ValueError("stage_id has the wrong identifier type")
        if self.source_type == EvaluationSourceType.STAGE and self.stage_id is not None and self.stage_id != self.source_id:
            raise ValueError("stage_id does not match the canonical evaluation source")
        if self.source_snapshot is not None and self.source_checksum is None:
            object.__setattr__(self, "source_checksum", self.source_snapshot.checksum)
        if not self.immutable:
            raise ValueError("evaluations are immutable")
        if self.comparison_checksum is not None and self.expected_comparison_checksum is not None and self.comparison_checksum != self.expected_comparison_checksum:
            raise ValueError("evaluation comparison checksum does not match expected checksum")
        if self.compare_id is not None and not self.source_snapshots:
            raise ValueError("compare-linked evaluation requires source_snapshots")
        if any(not 0 <= value <= 1 for value in self.dimensions.values()):
            raise ValueError("evaluation dimensions must be in [0,1]")
        _scan_untrusted_values({"reason": self.reason, "notes": self.notes, "dimensions": self.dimensions, "tags": self.tags})
        return self


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    revision_id: str = Field(default_factory=lambda: opaque_id("rev"))
    workspace_id: str
    project_id: str
    parent_run_id: str
    child_run_id: str
    change_type: Literal["seed_only", "prompt", "profile", "pattern", "character", "stage", "branch"]
    diff: dict[str, Any] = Field(default_factory=dict)
    preserved_manifest_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def revision_types(self) -> "Revision":
        expected = {"revision_id": "rev_", "workspace_id": "wsp_", "project_id": "prj_", "parent_run_id": "run_", "child_run_id": "run_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if self.preserved_manifest_id is not None and not self.preserved_manifest_id.startswith("man_"):
            raise ValueError("preserved manifest must be opaque")
        _scan_untrusted_values(self.diff)
        return self


class GalleryItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gallery_id: str = Field(default_factory=lambda: opaque_id("gal"))
    workspace_id: str
    project_id: str
    asset_id: str
    output_version_id: str | None = None
    run_id: str | None = None
    pattern_version_id: str | None = None
    identity_version_id: str | None = None
    kind: Literal["final", "draft", "character_replaced", "repair", "input", "intermediate", "trash"] = "final"
    checksum: str
    decision: OutputDecision | None = None
    winner: bool = False
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def gallery_types(self) -> "GalleryItem":
        expected = {"gallery_id": "gal_", "workspace_id": "wsp_", "project_id": "prj_", "asset_id": "ast_"}
        for field_name, prefix in expected.items():
            value = getattr(self, field_name)
            if not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        for field_name, prefix in (("output_version_id", "outv_"), ("run_id", "run_"), ("pattern_version_id", "ptv_"), ("identity_version_id", "idv_")):
            value = getattr(self, field_name)
            if value is not None and (not _OPAQUE_ID.fullmatch(value) or not value.startswith(prefix)):
                raise ValueError(f"{field_name} has the wrong identifier type")
        if not _HEX64.fullmatch(self.checksum):
            raise ValueError("gallery checksum must be SHA-256")
        return self


class AssetMetadata(BaseModel):
    """DB-safe CAS metadata; absolute paths are deliberately absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str = Field(default_factory=lambda: opaque_id("ast"))
    workspace_id: str
    project_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: str
    byte_size: int = Field(ge=0)
    # Public API serializers enrich this with the canonical content route;
    # internal queue rows may omit it until the asset is persisted.
    content_url: str | None = None
    # Human-facing Library name.  This is deliberately metadata only: the
    # label identifies the source asset in the picker and is never part of a
    # generation prompt or provider payload.  Persistence adapters store it
    # in the existing ``metadata_json`` object rather than introducing a
    # second caption/annotation system.
    label: str | None = Field(default=None, min_length=1, max_length=160)
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)
    duration_ms: int | None = Field(default=None, ge=0)
    storage_key: str
    state: AssetState = AssetState.READY
    source: str = "upload"
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, ProvenanceKind | str] = Field(default_factory=dict)

    @field_validator("label")
    @classmethod
    def asset_label_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        _validate_safe_string(value)
        if not value or any(ord(char) < 0x20 for char in value):
            raise ValueError("asset label must be a non-empty safe string")
        return value

    @field_validator("asset_id", "workspace_id", "project_id")
    @classmethod
    def asset_ids_opaque(cls, value: str) -> str:
        if not _OPAQUE_ID.fullmatch(value):
            raise ValueError("asset identifiers must be opaque")
        return value

    @model_validator(mode="after")
    def validate_asset_id_types(self) -> "AssetMetadata":
        expected = {"asset_id": "ast_", "workspace_id": "wsp_", "project_id": "prj_"}
        for field_name, prefix in expected.items():
            if not getattr(self, field_name).startswith(prefix):
                raise ValueError(f"{field_name} has the wrong identifier type")
        return self

    @field_validator("storage_key")
    @classmethod
    def relative_storage_key(cls, value: str) -> str:
        _validate_safe_string(value)
        if value.startswith(("/", "\\")) or ".." in value.split("/"):
            raise ValueError("storage key must be relative")
        return value

    @model_validator(mode="after")
    def safe_metadata(self) -> "AssetMetadata":
        _scan_untrusted_values(self.metadata)
        _scan_untrusted_values(self.provenance)
        return self


class RunSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)

    run_id: str = Field(default_factory=lambda: opaque_id("run"))
    principal_id: str
    workspace_id: str
    project_id: str
    idempotency_key: str
    request_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    # Immutable, server-sanitized request snapshot.  It is the restart-safe
    # source for executor routing and provider input; credentials are never
    # accepted by the HTTP boundary and therefore cannot enter this object.
    request_json: dict[str, Any] = Field(default_factory=dict)
    status: RunStatus = RunStatus.DRAFT
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    attempt: int = Field(default=0, ge=0)
    fencing_token: int = Field(default=0, ge=0)
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    prompt_id: str | None = None
    cancel_requested: bool = False
    # Remote provider execution receipt.  ``provider_generation_id`` is the
    # provider task handle, while ``provider_generation_state`` captures the
    # last server-observed state.  They are kept on the shared Run snapshot so
    # fresh workers can reconcile the same task without issuing another POST.
    provider_generation_id: str | None = None
    provider_generation_state: str | None = None
    # BFLの返却照会先はworker再開用。public serializationでは常に除外する。
    provider_execution_receipt: dict[str, Any] | None = Field(default=None, exclude=True, repr=False)
    # Canonical persisted name is ``provider_next_reconcile_at``.  The
    # ``next_reconcile_at`` input alias/property keeps the shorter semantic
    # name available to queue/worker callers without duplicating storage.
    provider_next_reconcile_at: datetime | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "provider_next_reconcile_at", "next_reconcile_at"
        ),
        serialization_alias="provider_next_reconcile_at",
    )
    output_pending: bool = False
    quarantine_reason: str | None = None
    manifest_id: str | None = None
    output_version_id: str | None = None
    # Content-addressed assets are exposed only after the durable output
    # version has been ingested.  Keeping the list on the immutable run
    # snapshot lets queue/gallery hydration survive an API restart without
    # consulting process-local maps.
    output_asset_ids: tuple[str, ...] = ()
    input_asset_ids: tuple[str, ...] = ()
    # Optional H3 lineage is carried by shared Queue/Gallery responses.  The
    # fields are nullable for ordinary Image/Core runs and are populated from
    # the immutable run request snapshot for H3 video runs.
    # ``video_prompt`` is the standalone non-H3 Video Studio purpose.  H3
    # purposes retain their separate lineage discriminator below.
    purpose: Literal["image_generation", "body_repair", "image_transform", "image_tool", "video_prompt", "video_previs", "h3_base", "h3_reference", "h3_production", "h3_refmod", "h3_native_fl2va_proof", "h3_native_vae_proof", "h3_official_alias_proof", "h3_turbo_proof"] | None = None
    executor_kind: Literal["comfy", "remote_image", "remote_video", "local_media", "local_image_tool"] = "comfy"
    provider_id: str | None = None
    model_id: str | None = None
    aspect_ratio: str | None = Field(default=None, pattern=r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$")
    video_plan_id: str | None = None
    video_application_id: str | None = None
    video_job_id: str | None = None
    output_kind: Literal["image", "video", "audio"] | None = None
    h3_application_id: str | None = None
    h3_revision_id: str | None = None
    h3_plan_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("run_id", "workspace_id", "project_id", "lease_owner", "manifest_id", "output_version_id", "h3_application_id", "h3_revision_id", "h3_plan_id", "video_plan_id", "video_application_id", "video_job_id")
    @classmethod
    def validate_ids(cls, value: str | None) -> str | None:
        if value is not None and not _OPAQUE_ID.fullmatch(value):
            raise ValueError("run identifiers must be opaque")
        return value

    @field_validator("output_asset_ids", "input_asset_ids")
    @classmethod
    def output_assets_opaque(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if not _OPAQUE_ID.fullmatch(item) or not item.startswith("ast_"):
                raise ValueError("output asset identifiers must be opaque ast_ IDs")
        return tuple(dict.fromkeys(value))

    @field_validator("provider_id", "model_id")
    @classmethod
    def provider_ids_safe(cls, value: str | None) -> str | None:
        if value is not None and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", value) or ".." in value or "//" in value or value.endswith("/")):
            raise ValueError("provider/model identifiers are invalid")
        return value

    @field_validator("provider_generation_id")
    @classmethod
    def provider_generation_id_safe(cls, value: str | None) -> str | None:
        if value is not None and (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", value)
            or ".." in value
        ):
            raise ValueError("provider generation identifiers are invalid")
        return value

    @field_validator("provider_generation_state")
    @classmethod
    def provider_generation_state_safe(cls, value: str | None) -> str | None:
        if value is not None and value not in PROVIDER_GENERATION_STATES:
            raise ValueError("provider generation state is invalid")
        return value

    @property
    def next_reconcile_at(self) -> datetime | None:
        """Short compatibility accessor for the persisted reconcile deadline."""

        return self.provider_next_reconcile_at

    @next_reconcile_at.setter
    def next_reconcile_at(self, value: datetime | None) -> None:
        self.provider_next_reconcile_at = value

    @field_validator("idempotency_key")
    @classmethod
    def idempotency_safe(cls, value: str) -> str:
        if not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("invalid idempotency key")
        return value

    @field_validator("prompt_id")
    @classmethod
    def prompt_id_safe(cls, value: str | None) -> str | None:
        if value is not None and (not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", value) or ".." in value):
            raise ValueError("invalid prompt id")
        return value

    @model_validator(mode="after")
    def safe_run_payload(self) -> "RunSnapshot":
        if self.quarantine_reason is not None:
            _scan_untrusted_values({"reason": self.quarantine_reason})
        if self.purpose == "video_previs" or "previs_video" in self.request_json:
            envelope = validate_previs_video_request(self.request_json, input_asset_ids=self.input_asset_ids)
            for key in ("purpose", "output_kind", "executor_kind", "provider_id", "model_id"):
                if self.request_json.get(key) != getattr(self, key):
                    raise ValueError("video_previs projected execution identity mismatch")
            if envelope.get("approval") is not None and envelope["approval"]["principal_id"] != self.principal_id:
                raise ValueError("video_previs approval principal mismatch")
        h3_present = self.purpose in {"h3_base", "h3_reference"} or any(value is not None for value in (self.h3_application_id, self.h3_revision_id, self.h3_plan_id))
        h3_values = (
            self.purpose if h3_present else None,
            self.output_kind if h3_present else None,
            self.h3_application_id,
            self.h3_revision_id,
            self.h3_plan_id,
        )
        if any(value is not None for value in h3_values) and not all(value is not None for value in h3_values):
            raise ValueError("H3 run lineage fields must be supplied together")
        if self.purpose in {"h3_base", "h3_reference"} and self.output_kind != "video":
            raise ValueError("H3 runs must use video output_kind")
        if self.h3_application_id is not None and not self.h3_application_id.startswith("h3a_"):
            raise ValueError("h3_application_id has an invalid prefix")
        if self.h3_revision_id is not None and not self.h3_revision_id.startswith("h3r_"):
            raise ValueError("h3_revision_id has an invalid prefix")
        if self.h3_plan_id is not None and not self.h3_plan_id.startswith("h3p_"):
            raise ValueError("h3_plan_id has an invalid prefix")
        if self.executor_kind == "remote_image":
            if self.purpose != "image_generation" or self.output_kind != "image":
                raise ValueError("remote_image runs require image_generation/image output")
            if not self.provider_id or not self.model_id:
                raise ValueError("remote_image runs require provider/model")
            if len(self.input_asset_ids) > IMAGE_MAX_TOTAL_INPUT_ASSETS:
                raise ValueError(
                    f"image generation accepts at most {IMAGE_MAX_TOTAL_INPUT_ASSETS} input assets"
                )
        elif self.executor_kind == "remote_video":
            if self.output_kind != "video" or self.purpose not in {"video_prompt", "video_previs", "h3_base", "h3_reference"}:
                raise ValueError("remote_video runs require a video purpose/output")
            if not self.provider_id or not self.model_id:
                raise ValueError("remote_video runs require provider/model")
            if len(self.input_asset_ids) > 17:
                raise ValueError("remote_video accepts at most seventeen input assets")
        elif self.purpose == "image_tool":
            if self.executor_kind != "local_image_tool" or self.output_kind != "image":
                raise ValueError("image_tool runs require local_image_tool/image output")
            if self.provider_id is not None or self.model_id is not None:
                raise ValueError("image_tool runs must not carry provider/model")
            snapshot = self.request_json.get("image_tool") if isinstance(self.request_json, Mapping) else None
            if not isinstance(snapshot, Mapping):
                raise ValueError("image_tool snapshot is missing")
            source_asset_id = snapshot.get("source_asset_id")
            source_checksum = snapshot.get("source_checksum")
            operation = snapshot.get("operation")
            if (
                not isinstance(source_asset_id, str)
                or source_asset_id not in self.input_asset_ids
                or not isinstance(source_checksum, str)
                or not re.fullmatch(r"[0-9a-f]{64}", source_checksum)
                or operation not in {
                    "mosaic", "blur", "blackout", "restore_parent", "crop", "rotate", "flip", "resize",
                    "background_remove", "adjust", "auto_color", "denoise", "deblur", "jpeg_artifact",
                    "upscale", "convert", "metadata_strip", "watermark_text", "watermark_image",
                    "focus_composite",
                    "semantic_mask", "sdpose_extract",
                }
            ):
                raise ValueError("image_tool snapshot is invalid")
        elif self.purpose == "image_generation":
            # Normal image generation may execute either through a remote
            # provider or the server-owned Comfy workflow.  Comfy selection
            # is persisted inside the immutable request snapshot; validate it
            # here before the run can enter the queue.  Remote runs retain a
            # bounded legacy path for selector-less requests while old API
            # clients migrate; the worker/manifest boundary is strict.
            if self.output_kind != "image":
                raise ValueError("image_generation runs require image output")
            if not isinstance(self.request_json, Mapping):
                raise ValueError("image_generation request snapshot is invalid")
            selection_payload = self.request_json.get("image_selection")
            if selection_payload is None:
                selection_payload = self.request_json.get("semantic_image_selection")
            if self.executor_kind == "comfy":
                if isinstance(selection_payload, ImageExecutionSelection):
                    pass
                elif not isinstance(selection_payload, Mapping):
                    raise ValueError("image_generation Comfy runs require image selection")
                else:
                    ImageExecutionSelection.model_validate(selection_payload)
            elif self.executor_kind != "remote_image":
                raise ValueError("image_generation runs require comfy or remote_image executor")
        elif self.purpose == "body_repair":
            if self.executor_kind != "comfy":
                raise ValueError(
                    "body_repair runs require the comfy executor"
                )
            if self.output_kind != "image":
                raise ValueError(
                    "body_repair runs require image output"
                )
            if self.provider_id is not None or self.model_id is not None:
                raise ValueError(
                    "body_repair Comfy runs must not carry provider/model"
                )
            if not isinstance(self.request_json, Mapping):
                raise ValueError(
                    "body_repair request snapshot is invalid"
                )

            selection_payload = self.request_json.get(
                "image_selection"
            )
            if selection_payload is None:
                selection_payload = self.request_json.get(
                    "semantic_image_selection"
                )

            if isinstance(
                selection_payload,
                ImageExecutionSelection,
            ):
                selection = selection_payload
            elif isinstance(selection_payload, Mapping):
                selection = ImageExecutionSelection.model_validate(
                    selection_payload
                )
            else:
                raise ValueError(
                    "body_repair requires image selection"
                )

            if selection.max_input_assets < 2:
                raise ValueError(
                    "body_repair selection does not permit "
                    "the canonical source and mask inputs"
                )

            raw_semantics = self.request_json.get(
                "image_semantics"
            )
            if not isinstance(raw_semantics, Mapping):
                raise ValueError(
                    "body_repair image semantics are missing"
                )

            semantics = ImageGenerationSemantics.model_validate(
                raw_semantics
            )
            _validate_body_repair_image_contract(
                semantics=semantics,
                input_asset_ids=self.input_asset_ids,
            )

            if not isinstance(
                self.request_json.get("body_repair_lineage"),
                Mapping,
            ):
                raise ValueError(
                    "body_repair lineage is missing"
                )
        if self.purpose == "h3_production":
            if self.executor_kind != "comfy" or self.output_kind != "video":
                raise ValueError("h3_production requires the external Comfy video executor")
            snapshot = self.request_json.get("h3_production")
            if not isinstance(snapshot, Mapping) or not re.fullmatch(r"h3prod_[a-f0-9]{32}", str(snapshot.get("production_id", ""))):
                raise ValueError("h3_production requires its scoped production snapshot")
            if isinstance(snapshot.get("revision"), bool) or not isinstance(snapshot.get("revision"), int) or snapshot["revision"] < 1:
                raise ValueError("h3_production revision is invalid")
            profile = snapshot.get("profile", {})
            if not isinstance(profile, Mapping) or (profile.get("workspace_id"), profile.get("project_id")) != (self.workspace_id, self.project_id):
                raise ValueError("h3_production profile must belong to the Run scope")
        if self.purpose == "h3_refmod":
            if self.executor_kind != "comfy" or self.output_kind is not None or self.request_json.get("output_kind") is not None:
                raise ValueError("RefMod RunはComfy専用でmedia outputを持ちません。")
            snapshot = self.request_json.get("h3_refmod")
            if not isinstance(snapshot, Mapping) or not re.fullmatch(r"h3mod_[a-f0-9]{32}", str(snapshot.get("refmod_id", ""))):
                raise ValueError("RefMod Runの作成snapshotが不正です。")
            if type(snapshot.get("revision")) is not int or snapshot["revision"] < 1:
                raise ValueError("RefMod revisionが不正です。")
            profile = snapshot.get("profile", {})
            if not isinstance(profile, Mapping) or (profile.get("workspace_id"), profile.get("project_id")) != (self.workspace_id, self.project_id):
                raise ValueError("RefMod ProfileがRun scopeと一致しません。")
            reference = snapshot.get("reference", {})
            if (not isinstance(reference, Mapping)
                    or not str(reference.get("mime_type", "")).startswith("image/")
                    or not re.fullmatch(r"h3ref_[a-f0-9]{32}", str(reference.get("reference_id", "")))
                    or type(reference.get("revision")) is not int or reference["revision"] < 1
                    or not re.fullmatch(r"[a-f0-9]{64}", str(reference.get("checksum", "")))
                    or self.input_asset_ids != (reference.get("asset_id"),)):
                raise ValueError("RefModには固定した画像Referenceを1件指定してください。")
            if snapshot.get("variant") not in {"full", "compressed"}:
                raise ValueError("RefMod variantが不正です。")
            if not isinstance(snapshot.get("settings"), Mapping) or snapshot.get("profile_checksum") != body_digest(profile):
                raise ValueError("RefMod作成設定またはProfile checksumが不正です。")
            for name in ("runtime_file_name", "runtime_logical_name"):
                logical_name = snapshot.get(name)
                if (not isinstance(logical_name, str) or len(logical_name) > 240
                        or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", logical_name)
                        or any(part in {".", ".."} for part in logical_name.split("/"))):
                    raise ValueError("RefMod runtime名は安全な相対名が必要です。")
            if not snapshot["runtime_file_name"].endswith(".safetensors"):
                raise ValueError("RefMod成果物はsafetensors形式が必要です。")
            if self.output_version_id is not None or self.output_asset_ids:
                raise ValueError("RefMod RunはGallery成果物を持ちません。")
        video_values = (self.video_plan_id, self.video_application_id, self.video_job_id)
        if any(value is not None for value in video_values) and not all(value is not None for value in video_values):
            raise ValueError("video run lineage fields must be supplied together")
        if any(value is not None for value in video_values):
            if self.purpose != "video_prompt" or self.output_kind != "video":
                raise ValueError("standalone video runs require video_prompt/video output")
            if not self.video_plan_id.startswith("vpl_") or not self.video_application_id.startswith("vapp_") or not self.video_job_id.startswith("vjob_"):
                raise ValueError("video lineage IDs have invalid prefixes")
        elif self.purpose == "h3_official_alias_proof":
            technical = self.request_json.get("h3_official_alias_technical")
            if not (self.output_kind == "video" and self.request_json.get("purpose") == self.purpose
                    and self.request_json.get("h3_mode") == "T2VA" and self.request_json.get("h3_video_vae") == "official"
                    and isinstance(technical, Mapping) and set(technical) == {"proof_id", "run_key"}
                    and all(isinstance(technical.get(k), str) and _IDEMPOTENCY.fullmatch(technical[k]) for k in ("proof_id", "run_key"))
                    and technical["run_key"] == self.idempotency_key):
                raise ValueError("invalid official alias proof Run")
        elif self.purpose == "h3_turbo_proof":
            technical = self.request_json.get("h3_turbo_technical")
            if not (self.output_kind == "video" and self.request_json.get("purpose") == self.purpose
                    and self.request_json.get("h3_mode") in {"T2VA", "I2VA"}
                    and self.request_json.get("generation_method") == "h3_turbo"
                    and isinstance(technical, Mapping) and set(technical) == {"proof_id", "run_key"}
                    and all(isinstance(technical.get(k), str) and _IDEMPOTENCY.fullmatch(technical[k])
                            for k in ("proof_id", "run_key"))
                    and technical["run_key"] == self.idempotency_key):
                raise ValueError("invalid Turbo technical proof Run")
        elif self.purpose in {"h3_native_fl2va_proof", "h3_native_vae_proof"}:
            # Worker が scoped Registry と実 Run の予約一致を再検証する。
            legacy = self.purpose == "h3_native_fl2va_proof"
            technical = self.request_json.get("h3_native_fl2va_technical" if legacy else "h3_native_technical")
            if not (self.output_kind == "video" and self.request_json.get("purpose") == self.purpose
                    and self.request_json.get("h3_mode") in ({"FL2VA"} if legacy else {"T2VA", "I2VA"})
                    and self.request_json.get("h3_native_technical" if legacy else "h3_native_fl2va_technical") is None
                    and self.request_json.get("h3_video_vae") == "seamless_anime"
                    and isinstance(technical, Mapping) and set(technical) == {"proof_id", "run_key"}
                    and all(isinstance(technical.get(k), str) and _IDEMPOTENCY.fullmatch(technical[k])
                            for k in ("proof_id", "run_key"))
                    and technical["run_key"] == self.idempotency_key):
                raise ValueError("invalid native FL2VA technical proof Run")
        elif self.purpose == "video_prompt" or (self.output_kind == "video" and not h3_present and self.purpose not in {"h3_production", "video_previs"}):
            raise ValueError("standalone video runs require video lineage IDs")
        return self

    def transition(self, target: RunStatus) -> None:
        allowed: dict[RunStatus, set[RunStatus]] = {
            RunStatus.DRAFT: {RunStatus.QUEUED, RunStatus.CANCELLED},
            RunStatus.QUEUED: {RunStatus.CLAIMED, RunStatus.CANCELLED},
            RunStatus.CLAIMED: {RunStatus.RUNNING, RunStatus.QUEUED, RunStatus.CANCELLED, RunStatus.FAILED},
            # A lease timeout is a recovery transition, not a successful GPU
            # completion.  It is the only path that returns active work to the
            # queue without accepting output from a stale worker.
            RunStatus.RUNNING: {RunStatus.OUTPUT_PENDING, RunStatus.CANCELLED, RunStatus.FAILED, RunStatus.QUEUED, RunStatus.QUARANTINED},
            RunStatus.OUTPUT_PENDING: {RunStatus.SUCCEEDED, RunStatus.QUARANTINED, RunStatus.FAILED, RunStatus.CANCELLED},
            # Media validation may discover a missing required derivative
            # (for example a Video poster) after the provider marked the run
            # successful.  This is an explicit compensating terminal event,
            # not an in-place status overwrite, so the audit stream records
            # the quarantine transition.
            RunStatus.SUCCEEDED: {RunStatus.QUARANTINED},
            RunStatus.FAILED: {RunStatus.QUEUED, RunStatus.CANCELLED},
            RunStatus.CANCELLED: {RunStatus.QUEUED},
            RunStatus.QUARANTINED: {RunStatus.QUEUED},
        }
        if target not in allowed[self.status]:
            raise InvalidTransition(f"{self.status} -> {target} is not allowed")
        self.status = target
        self.updated_at = utc_now()
        self.output_pending = target == RunStatus.OUTPUT_PENDING

    def assert_fence(self, worker_id: str, fencing_token: int) -> None:
        if self.lease_owner != worker_id or self.fencing_token != fencing_token:
            raise FencingError("stale worker lease/fencing token")


def lease_expired(run: RunSnapshot, now: datetime | None = None) -> bool:
    return bool(run.lease_expires_at and run.lease_expires_at <= (now or utc_now()))


def runtime_artifact_document(
    run: RunSnapshot,
    manifest: ExecutionManifest,
    document: Mapping[str, Any],
    operations: list[dict[str, Any]],
    artifact_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """RefMod限定の成果物確定契約。呼出元がRunとdocumentを同時にlockする。"""
    if run.purpose != "h3_refmod" or manifest.purpose != "h3_refmod" or manifest.executor_kind != "comfy":
        raise InvalidTransition("runtime artifact完了はRefMod Run専用です。")
    if (manifest.run_id != run.run_id
            or (manifest.scope.workspace_id, manifest.scope.project_id) != (run.workspace_id, run.project_id)):
        raise ScopeViolation("RefMod manifestがRun scopeと一致しません。")
    snapshot = run.request_json["h3_refmod"]
    reference = snapshot["reference"]
    if document.get("kind") != "refmod" or document.get("id") != snapshot["refmod_id"]:
        raise ScopeViolation("RefMod documentがRunと一致しません。")
    for field, source in (("source_reference_id", "reference_id"), ("source_reference_revision", "revision"),
                          ("source_asset_id", "asset_id"), ("source_checksum", "checksum")):
        if document.get(field) != reference[source]:
            raise IdempotencyConflict("RefModの作成元Referenceが変更されています。")
    if document.get("variant") != snapshot["variant"]:
        raise IdempotencyConflict("RefMod variantが作成要求と一致しません。")
    operation = next((op for op in operations if op.get("kind") == "command"
                      and op.get("run_key") == run.idempotency_key), None)
    if (operation is None or operation.get("request") != run.request_json
            or operation.get("run_id") not in (None, run.run_id)):
        raise IdempotencyConflict("RefModのserver発行intentとRunが一致しません。")
    transport = operation.get("transport") or {}
    if not run.prompt_id or transport.get("prompt_id") != run.prompt_id:
        raise IdempotencyConflict("RefModのComfy受付receiptを確認できません。")
    if manifest.input_asset_ids != (reference["asset_id"],):
        raise IdempotencyConflict("RefMod manifestの元Assetが一致しません。")
    lineage = manifest.provenance.get("h3_refmod")
    if not isinstance(lineage, Mapping) or lineage.get("refmod_id") != snapshot["refmod_id"]:
        raise IdempotencyConflict("RefMod manifestのprovenanceが一致しません。")
    if not isinstance(artifact_receipt, Mapping):
        raise ValueError("RefMod成果物receiptが不正です。")
    receipt = deepcopy(dict(artifact_receipt))
    _scan_untrusted_values(receipt)
    json.dumps(receipt, allow_nan=False)
    for field in ("runtime_file_name", "runtime_logical_name"):
        if receipt.get(field) != snapshot[field]:
            raise IdempotencyConflict("RefMod成果物名が固定した作成要求と一致しません。")
    if (not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get("sha256", "")))
            or type(receipt.get("byte_size")) is not int or receipt["byte_size"] <= 0):
        raise ValueError("RefMod成果物のchecksumまたはsizeが不正です。")
    completed = deepcopy(dict(document))
    if document.get("artifact") is not None:
        if (document["artifact"] != receipt or document.get("run_id") != run.run_id
                or document.get("manifest_id") != manifest.manifest_id):
            raise IdempotencyConflict("RefMod成果物receiptは確定後に変更できません。")
        return completed
    if document.get("revision") != snapshot["revision"]:
        raise IdempotencyConflict("RefMod document revisionが作成要求と一致しません。")
    completed.update(artifact=receipt, status="completed", run_id=run.run_id,
                     manifest_id=manifest.manifest_id, revision=snapshot["revision"] + 1,
                     updated_at=utc_now().isoformat())
    return completed


def lease_deadline(seconds: int = 30) -> datetime:
    if seconds < 1 or seconds > 3600:
        raise ValueError("lease duration must be between one second and one hour")
    return utc_now() + timedelta(seconds=seconds)


__all__ = [
    "AssetState",
    "AssetMetadata",
    "AssetMediaMismatch",
    "AttemptStatus",
    "Batch",
    "BatchItem",
    "CharacterIdentityPack",
    "CharacterIdentityVersion",
    "CalibrationEvidence",
    "CalibrationEvidenceStatus",
    "CalibrationMatrixEntry",
    "CompatibilityMatrixEntry",
    "Compare",
    "CompareWinnerReceipt",
    "Comparison",
    "ComparisonSourceIntent",
    "ComparisonSet",
    "ComparisonWinnerReceipt",
    "ComposePlan",
    "CropRect",
    "DomainError",
    "Evaluation",
    "EvaluationSourceSnapshot",
    "EvaluationSourceType",
    "ExecutionManifest",
    "GenerationPromptPin",
    "FencingError",
    "GalleryItem",
    "IdentityCalibrationStatus",
    "IdentityCompatibilityStatus",
    "IdentityReference",
    "IdentityReferenceRole",
    "IdentitySlotAssignment",
    "IdentityStrategyProfile",
    "ImageExecutionBinding",
    "ImageExecutionSelection",
    "ImageLoraSelectionSnapshot",
    "ImageRecommendationPresetSnapshot",
    "ImageRecommendationTraceSnapshot",
    "IdempotencyConflict",
    "InvalidTransition",
    "MembershipRole",
    "OutputDecision",
    "OutputVersion",
    "Pattern",
    "PatternSet",
    "PatternSourceType",
    "PatternVersion",
    "pattern_version_reference_checksum",
    "pattern_version_reference_payload",
    "ProvenanceKind",
    "PROVIDER_GENERATION_STATES",
    "RenderProfile",
    "Revision",
    "ReturnMode",
    "RunSnapshot",
    "RunStatus",
    "ScopeContext",
    "ScopeViolation",
    "SourceSnapshot",
    "SourceRef",
    "SourceRefType",
    "StructuredCommand",
    "StructuredCommandConstraints",
    "WorkflowSelector",
    "body_digest",
    "event_cursor",
    "hash_token",
    "lease_deadline",
    "lease_expired",
    "opaque_id",
    "parse_event_cursor",
    "request_id",
    "utc_now",
]
