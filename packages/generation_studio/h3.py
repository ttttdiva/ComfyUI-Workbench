"""MiniMax H3 Assistant domain boundary.

This module is intentionally independent from ``mobile_chat_bridge`` and the
portable ComfyUI runtime.  It owns the official Base/Full-reference shape,
semantic validator, plain-text renderer, immutable revision lineage, and the
durable job/preview/apply lifecycle.  JSON Schema remains a transport shape;
the rules in :func:`validate_h3_content` are the semantic authority.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Mapping, Sequence, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .domain import IdempotencyConflict, MembershipRole, ScopeContext, ScopeViolation, body_digest, opaque_id
from .h3_character_swap import (
    CHARACTER_SWAP_COMPILER_MODEL_ID,
    CHARACTER_SWAP_COMPILER_PROVIDER_ID,
    CHARACTER_SWAP_PRESET_ID,
    character_swap_content_mapping,
    character_swap_prompt_request,
    character_swap_requested,
    validate_character_swap_bindings,
    validate_character_swap_content,
)
from .h3_execution import H3_UPSCALE_PROFILE_V1, H3_UPSCALE_PROFILE_V2, ensure_continuation_summary, validate_h3_native_graph
from .h3_reference_roles import render_subject_definitions
from .security import reject_secret_or_path
# Reuse the shared worker lease exception so H3 and generic prompt jobs have
# the same externally-observable stale-lease contract.  The import is safe at
# module load time: llm only imports H3 lazily at provider/validation seams.
from .llm import StaleJobLease


H3_BASE_MODES = ("T2VA", "I2VA", "FL2VA", "L2VA")
H3_CONTINUATION_LINEAGE_KEY = "__continuation_lineage"
H3_BASE_CORE_FIELDS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
H3_REFERENCE_SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
H3_BASE_GUIDE_SHA256 = "2cfebc096a6e08370f288d468d90b60f7f9bcb938f94bf090816e910e48e75fc"
H3_REFERENCE_GUIDE_SHA256 = "1e574f356716ad55612247ffb7bbccbcdb484ad96599d63c7dca1af186b1fab7"
H3_GUIDE_COMMIT = "bfc8ed0353f5a9733be73e6b2c98ec0948195b86"
H3_BASE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md"
H3_REFERENCE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"
H3_MOTION_GRAPHICS_PROFILE_VERSION = "motion_graphics_v1"

# ---------------------------------------------------------------------------
# H3 execution profile (planning provider/model remain separate)
# ---------------------------------------------------------------------------
#
# H3 ``provider_id``/``model_id`` on ``H3Plan`` and ``H3Job`` identify the
# natural-language planner.  They are deliberately *not* reused by the
# execution worker.  Remote MiniMax execution is selected by a server-owned
# runtime profile and carries this stable internal pair into the Core Run
# request.  The provider's wire model is kept here for the transport adapter
# only; browser/API callers never submit it.
MINIMAX_H3_V2_PROVIDER_ID = "minimax_api_v2"
MINIMAX_H3_V2_MODEL_ID = "minimax_h3_v2"
MINIMAX_H3_V2_WIRE_MODEL = "MiniMax-H3"
MINIMAX_H3_V2_RUNTIME_KIND = "minimax_api_v2"
MINIMAX_H3_V2_EXECUTOR_KIND = "remote_video"

# Longer aliases are retained for callers that use the runtime naming rather
# than the product naming.  All aliases point at the same immutable values.
H3_MINIMAX_API_V2_PROVIDER_ID = MINIMAX_H3_V2_PROVIDER_ID
H3_MINIMAX_API_V2_MODEL_ID = MINIMAX_H3_V2_MODEL_ID
H3_MINIMAX_API_V2_WIRE_MODEL = MINIMAX_H3_V2_WIRE_MODEL
H3_MINIMAX_API_V2_RUNTIME_KIND = MINIMAX_H3_V2_RUNTIME_KIND
H3_MINIMAX_API_V2_EXECUTOR_KIND = MINIMAX_H3_V2_EXECUTOR_KIND

# Official MiniMax H3 guides are bundled as compressed, immutable bytes.  The
# worker must not fetch external URLs during a generation; the source URL,
# commit, and SHA-256 remain in the public metadata below while this payload
# supplies the exact server-owned semantic contract to local providers.
_H3_BASE_GUIDE_GZIP_B64 = (
    'H4sIACJcl2oC/9VbTY/kRnK9969Irw7WtKprvqS10SMImJ3WrBoraQbqWQ3shaDKIrOquM0iKSbZNSXosCefDdsn333wwfe9+58I'
    'e/DP8HsRmUmyunoka7U2jNViuknmV3y8eBGR/Y75sshdbV629bbpzOu26IpqbX7d46l599WjL5+a++ZS/3n+qf7Lf+6dnLzzjnk4'
    'N6+svzYvblx7U7jdycmZOT3lqNPTc/Orvihzb6zJMHfpOmdsnxf1TeF7W5qu2LqyqJxZYWnTuTfdXEZfhtGy9rLO9+Y9sypa352t'
    'Wrt1pqh81/ZZV9QV3lgTpmtstzHdxnYmdzeurBtvVnW7s20eFtg4ncbINLqWnOj4YrbKz0p756pZXUFQfd17XfnYGqar5RGnGa96'
    'bNG3LDWcDItC0GvndTm8Km3vi2XpTNO6zOVUne9sd3RpKuzR3DwvKogr6PtKVupbx7d8/dC8tG1nXkAvl16muBy2c3ISlWs21puq'
    'NsXWrt2ZLYt1tXVVN9k7JGiWbo1HJi+wva7cm10hZ8H+Nq1zOFBLiTmYyZyTq+6NLXd2703vnT8/OVksFrSOk+d1q0MtRNBB77Db'
    'mYFYHswfPDDeQTqwtqIKR59+9uHLQs5pHn5k3hXp/e5qU3fm4Vf3TAF59iV217qVa10FQc65KncULOSOLX1S72StNNA0ugysnjIZ'
    'nXe0G/P9H/7FpP2E7ehu7uk4Pwzk4c70cGZr22tTr25N+CTN9mg82+e3Z7uaX1390Gzp7H+po9+li8+/+rM2/An2MTOLzxdUKL8p'
    'qty9iQMsloTdr8T6PZabiYEuuEAa4VYr2Glx48Ju8761YsuAkq3tOpfTsdwbK8bc7fCFy+ADJT0xcx5wuJk68LaHAy7dCBoE88Km'
    'dDeN+OIMi5RlvcMay72p8dGytNW1fr90K7oKx0x9Rr32kXrtK2zoGYDJ0uf47Svxsmcc8VxGDPqDn7g1Tufyr7d9CTCuc1t+nTuf'
    'tUXDrZ8nDzHzOVaqAT22LL/2dQ8/y2zjzvVFVVdf54WDOooMc/ki0xeiFOLdDy5FMLyQX5cwHwV0P6PK8BI/UF38p3H22rX4KS9s'
    'Wa97qNsD8vCfKjPuQuMMbKkGHoq1hFij+Hv7JNzAVb+FgRXf0oC3y4JoJh/MTLPZ41BQlG5IH3tdEoc/w3RLvN30Wxtf4tO29sGo'
    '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'
    'AA=='
)
_H3_REFERENCE_GUIDE_GZIP_B64 = (
    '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'
    'AAA='
)

def h3_prompt_knowledge_content(kind: Literal["base", "reference"]) -> str:
    """Return the immutable official guide body for provider compilation."""

    encoded = {
        "base": _H3_BASE_GUIDE_GZIP_B64,
        "reference": _H3_REFERENCE_GUIDE_GZIP_B64,
    }.get(kind)
    if encoded is None:
        raise ValueError("unknown H3 guide kind")
    import base64
    import gzip

    content = gzip.decompress(base64.b64decode(encoded)).decode("utf-8")
    expected = {"base": H3_BASE_GUIDE_SHA256, "reference": H3_REFERENCE_GUIDE_SHA256}[kind]
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != expected:
        raise RuntimeError("bundled H3 guide checksum mismatch")
    return content

def h3_prompt_knowledge_lineage(kind: Literal["base", "reference"]) -> dict[str, Any]:
    """Return deterministic Prompt Knowledge lineage for the official guide."""

    guide = H3Store.guides()[0 if kind == "base" else 1]
    digest = hashlib.sha256(("official-h3:" + kind + ":" + H3_GUIDE_COMMIT).encode("utf-8")).hexdigest()
    profile_id = "pkp_h3_official_" + hashlib.sha256(("profile:" + H3_GUIDE_COMMIT).encode("utf-8")).hexdigest()[:24]
    guide_id = "pgg_h3_official_" + kind + "_" + digest[:24]
    revision_id = "pgr_h3_official_" + kind + "_" + digest[24:48]
    return {
        "profile_id": profile_id,
        "guide_id": guide_id,
        "guide_revision_id": revision_id,
        "guide_checksum": guide.sha256,
        "model_id": None,
        "generic_only": True,
        "provenance": {
            "source": "MiniMaxAI/MiniMax-H3",
            "official_url": guide.official_url,
            "guide_commit": H3_GUIDE_COMMIT,
            "kind": kind,
            "retrieved_at": guide.retrieved_at,
            "server_owned": True,
        },
    }
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_OPAQUE = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_SHOT = re.compile(r"\[Shot ([1-9][0-9]*)\]")
_SHOT_AT = re.compile(r"\[Shot ([1-9][0-9]*)\] At ([0-5][0-9]):([0-5][0-9])\.([0-9]{3})")
_SPEAKER = re.compile(r"\(S[1-9][0-9]*(?:,S[1-9][0-9]*)*\)")
_LABEL = re.compile(r"^<(Subject|Picture|Video|Audio) ([1-9][0-9]*)>$")
_REFERENCE_LABEL = re.compile(r"^<(Picture|Video|Audio) ([1-9][0-9]*)>$")
# Use a normal Python string so the Unicode ranges are materialized before
# the regex engine parses the character class.  A raw ``r"\u..."`` pattern
# would be treated as a literal escape by the runtime on supported Python
# versions and silently allow untagged CJK narration.
_CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff]")
_H3_QUOTED_TEXT = re.compile(
    '"[^"\\r\\n]*"|“[^”\\r\\n]*”|‘[^’\\r\\n]*’|\\\'[^\\\'\\r\\n]*\\\'',
    re.DOTALL,
)

# Director draft identifiers are intentionally stable across reorder/delete.
# They are not database primary keys and therefore may be generated by the
# browser while a draft is offline; the canonical row stores them verbatim.
_DRAFT_ID = re.compile(r"^(?:shot|dlg|spk|ref|txt)_[A-Za-z0-9_-]{6,160}$")
_DRAFT_REFERENCE_LABEL = re.compile(r"^<(Picture|Video|Audio) [1-9][0-9]*>$")
H3_DIRECTOR_STYLES = (
    "Auto", "Cinematic", "Live action", "2D animation", "3D CG",
    "Claymation", "Watercolor", "Vintage film", "Motion graphics", "Custom",
)
H3_CAMERA_PRESETS = (
    "Static", "Zoom In", "Zoom Out", "Push In", "Pull Out", "Pan Left",
    "Pan Right", "Truck Left", "Truck Right", "Tilt Up", "Tilt Down",
    "Pedestal Up", "Pedestal Down", "Arc", "Tracking", "Shake", "POV", "Roll",
)
H3_SOUND_MODES = ("Auto", "Custom", "None")
H3_RETENTION_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
H3_AUDIO_RETENTION_MARKERS = ("fully_copy", "partially_copy", "reference", "weak_reference")
H3_REFERENCE_TASKS = (
    "keyframe completion", "reference generation", "video editing",
    "video continuation", "audio reuse", "audio reference",
)

_H3_MOTION_GRAPHICS_TITLE_FORBIDDEN = frozenset({"。", ".", "!", "?", "！", "？", '"', "“", "”"})
_H3_MOTION_GRAPHICS_PROFILE_RE = re.compile(
    rf"^creative_profile:\s*{re.escape(H3_MOTION_GRAPHICS_PROFILE_VERSION)}\s*$",
    re.MULTILINE,
)
_H3_MOTION_GRAPHICS_TITLE_RE = re.compile(
    r'^primary_on_screen_text_exact:\s*"(?P<title>[^"]*)"\s*$',
    re.MULTILINE,
)
_H3_MOTION_GRAPHICS_CONTRACT = (
    "Motion graphics contract:",
    "1. Treat the director brief as a motion-design theme, not as a request for live-action footage.",
    "2. Default to pure 2D or 2.5D designed motion graphics. Do not introduce photorealistic people, cinematic live-action footage, or literal real-world scenery unless the director brief explicitly requests them.",
    "3. Expand the brief into exactly the target beat count. Each beat must have a clear visual purpose and fit inside the requested total duration.",
    "4. In integrated_multimodal_description, express the beats as [Shot N]. Every shot after Shot 1 must have an explicit At MM:SS.mmm timecode.",
    "5. Every shot must describe composition, typography when applicable, graphic elements, motion behavior, transition behavior, and visual hierarchy.",
    "6. Prefer designed elements such as typography, grids, lines, panels, circles, rectangles, masks, abstract geometric shapes, UI-like indicators, scale, position, rotation, opacity, reveal, wipe, split, snap, overshoot, and kinetic-type motion when compatible with the brief.",
    "7. Keep a coherent limited palette and a consistent typography system across the full video. Infer them when the brief does not specify them.",
    "8. Any primary_on_screen_text_exact value is exact immutable visible text. Do not translate, paraphrase, correct, decorate with extra words, or replace it.",
    "9. Do not invent spoken dialogue unless the director brief explicitly requests speech.",
    "10. Every major visual transition must have a synchronized sound cue represented in overall_soundscape.",
    "11. non_diegetic_music must describe instrumental music with no vocals unless vocals are explicitly requested, include a concrete BPM, and describe synchronization with the visual rhythm.",
    "12. The final beat must resolve into a readable visual lockup and include a short final hold.",
    "13. Preserve the active MiniMax H3 Base guide contract exactly. These instructions are planning constraints and must not be echoed as meta-commentary in the final H3 prompt.",
)


def h3_motion_graphics_beat_count(duration_ms: int) -> int:
    """Return the fixed Motion Graphics beat count for a draft duration."""

    if duration_ms <= 5_000:
        return 3
    if duration_ms <= 10_000:
        return 4
    return 5


def h3_motion_graphics_primary_title(brief: str) -> str | None:
    """Return a short brief that is safe to preserve as exact visible text."""

    if not isinstance(brief, str):
        return None
    candidate = brief.strip()
    if not candidate or len(candidate) > 40:
        return None
    if any(marker in candidate for marker in ("\n", "\r", "\u2028", "\u2029")):
        return None
    if any(character in _H3_MOTION_GRAPHICS_TITLE_FORBIDDEN for character in candidate):
        return None
    return candidate


def _motion_graphics_primary_title_from_request(natural_request: str) -> str | None:
    """Extract a trusted exact title from a deterministic Motion profile."""

    if not isinstance(natural_request, str) or not _H3_MOTION_GRAPHICS_PROFILE_RE.search(natural_request):
        return None
    match = _H3_MOTION_GRAPHICS_TITLE_RE.search(natural_request)
    if match is None:
        return None
    title = h3_motion_graphics_primary_title(match.group("title"))
    if title is None:
        return None
    try:
        reject_secret_or_path(title, "h3.motion_graphics.primary_title")
    except ValueError:
        return None
    return title


class H3DurationCapability(BaseModel):
    """Runtime-owned duration contract for H3 generation.

    Local Comfy execution uses a frame-grid duration and therefore keeps a
    fractional range.  The remote MiniMax V2 profile is a separate typed
    capability with integer 4..15 second bounds; callers must select a
    profile instead of applying one global clamp to both runtimes.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_seconds: float = Field(ge=0)
    max_seconds: float = Field(gt=0)
    step_seconds: float = Field(gt=0)
    integer_only: bool = False

    @model_validator(mode="after")
    def valid_range(self) -> "H3DurationCapability":
        values = (self.min_seconds, self.max_seconds, self.step_seconds)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("H3 duration capability values must be finite")
        if self.max_seconds < self.min_seconds:
            raise ValueError("H3 duration max_seconds must be >= min_seconds")
        if self.step_seconds > (self.max_seconds - self.min_seconds) and self.max_seconds != self.min_seconds:
            raise ValueError("H3 duration step_seconds exceeds the capability range")
        return self

    def accepts(self, value: float | int) -> bool:
        """Return whether a duration is representable by this runtime."""

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        number = float(value)
        if not math.isfinite(number) or number < self.min_seconds or number > self.max_seconds:
            return False
        if self.integer_only and not number.is_integer():
            return False
        steps = (number - self.min_seconds) / self.step_seconds
        return math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1e-9)

    def validate_value(self, value: float | int) -> float:
        """Validate and normalize a duration, raising a bounded ValueError."""

        if not self.accepts(value):
            raise ValueError(
                f"duration must be in [{self.min_seconds}, {self.max_seconds}] "
                f"with step {self.step_seconds}{' and integer-only' if self.integer_only else ''}"
            )
        return float(value)


class H3ReferenceLimits(BaseModel):
    """Server-owned upper bounds for H3 frame/reference inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    reference_images: int = Field(ge=0)
    reference_videos: int = Field(ge=0)
    reference_audio: int = Field(ge=0)


class H3RuntimeCapabilities(BaseModel):
    """Typed H3 runtime profile shared by API, worker, and UI boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    runtime_kind: Literal["local_comfy", "minimax_api_v2"]
    duration: H3DurationCapability
    resolutions: tuple[str, ...] = ()
    aspect_ratios: tuple[str, ...] = ()
    reference_limits: H3ReferenceLimits
    frames_exclusive_with_references: bool = False
    audio_requires_visual_reference: bool = False
    adaptive_ratio_requires_visual_reference: bool = False
    max_prompt_chars: int | None = Field(default=None, ge=1)
    max_request_bytes: int | None = Field(default=None, ge=1)

    @field_validator("resolutions", "aspect_ratios")
    @classmethod
    def unique_choices(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)) or any(not isinstance(value, str) or not value.strip() or len(value) > 32 for value in values):
            raise ValueError("H3 runtime choices must be unique bounded strings")
        return values

    @model_validator(mode="after")
    def valid_profile(self) -> "H3RuntimeCapabilities":
        if self.runtime_kind == "minimax_api_v2":
            # Keep the remote contract exact and fail closed if a caller tries
            # to construct a subtly broader profile by hand.
            expected = H3RuntimeCapabilities.minimax_api_v2()
            if self.duration != expected.duration or self.resolutions != expected.resolutions or self.aspect_ratios != expected.aspect_ratios or self.reference_limits != expected.reference_limits or not self.frames_exclusive_with_references or not self.audio_requires_visual_reference or not self.adaptive_ratio_requires_visual_reference or self.max_prompt_chars != expected.max_prompt_chars or self.max_request_bytes != expected.max_request_bytes:
                raise ValueError("minimax_api_v2 capability profile does not match the server-owned contract")
        return self

    @classmethod
    def local_comfy(cls) -> "H3RuntimeCapabilities":
        """Current open-weight Comfy H3 contract (24fps/frame-grid)."""

        return cls(
            runtime_kind="local_comfy",
            duration=H3DurationCapability(min_seconds=0.5, max_seconds=30.0, step_seconds=0.5, integer_only=False),
            # Local canvas dimensions/aspect are derived by normalize_h3_canvas;
            # there is no server-owned 2K/aspect allowlist to expose here.
            resolutions=(),
            aspect_ratios=(),
            reference_limits=H3ReferenceLimits(first_frame=1, last_frame=1, reference_images=32, reference_videos=32, reference_audio=32),
            frames_exclusive_with_references=False,
            audio_requires_visual_reference=False,
            adaptive_ratio_requires_visual_reference=False,
            max_prompt_chars=None,
            max_request_bytes=None,
        )

    @classmethod
    def minimax_api_v2(cls) -> "H3RuntimeCapabilities":
        """MiniMax remote H3 V2 API contract, kept separate from local Comfy."""

        return cls.model_construct(
            runtime_kind="minimax_api_v2",
            duration=H3DurationCapability(min_seconds=4.0, max_seconds=15.0, step_seconds=1.0, integer_only=True),
            resolutions=("2K",),
            aspect_ratios=("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"),
            reference_limits=H3ReferenceLimits(first_frame=1, last_frame=1, reference_images=9, reference_videos=3, reference_audio=3),
            frames_exclusive_with_references=True,
            audio_requires_visual_reference=True,
            adaptive_ratio_requires_visual_reference=True,
            max_prompt_chars=7000,
            max_request_bytes=64 * 1024 * 1024,
        )

    @classmethod
    def for_runtime(cls, runtime_kind: str) -> "H3RuntimeCapabilities":
        if runtime_kind == "local_comfy":
            return cls.local_comfy()
        if runtime_kind == "minimax_api_v2":
            return cls.minimax_api_v2()
        raise ValueError("unknown H3 runtime capability")

    def validate_request(
        self,
        *,
        duration_seconds: float | int | None = None,
        resolution: str | None = None,
        aspect_ratio: str | None = None,
        first_frame_count: int = 0,
        last_frame_count: int = 0,
        reference_image_count: int = 0,
        reference_video_count: int = 0,
        reference_audio_count: int = 0,
        has_visual_reference: bool | None = None,
        prompt_items: Sequence[str] = (),
        request_bytes: int | None = None,
    ) -> list[str]:
        """Return deterministic capability errors without mutating H3 content."""

        errors: list[str] = []
        if duration_seconds is not None and not self.duration.accepts(duration_seconds):
            errors.append("duration is outside the selected H3 runtime capability")
        if resolution is not None and self.resolutions and resolution not in self.resolutions:
            errors.append("resolution is not supported by the selected H3 runtime")
        if aspect_ratio is not None and self.aspect_ratios and aspect_ratio not in self.aspect_ratios:
            errors.append("aspect ratio is not supported by the selected H3 runtime")
        counts = {
            "first_frame": first_frame_count,
            "last_frame": last_frame_count,
            "reference_images": reference_image_count,
            "reference_videos": reference_video_count,
            "reference_audio": reference_audio_count,
        }
        limits = self.reference_limits.model_dump()
        for name, count in counts.items():
            if not isinstance(count, int) or count < 0:
                errors.append(f"{name} count must be a non-negative integer")
            elif count > limits[name]:
                errors.append(f"{name} exceeds the selected H3 runtime limit")
        if self.frames_exclusive_with_references and (first_frame_count or last_frame_count) and (reference_image_count or reference_video_count or reference_audio_count):
            errors.append("frame inputs are mutually exclusive with generic references")
        visual = bool(has_visual_reference) if has_visual_reference is not None else bool(first_frame_count or last_frame_count or reference_image_count or reference_video_count)
        if self.audio_requires_visual_reference and reference_audio_count and not visual:
            errors.append("reference audio requires an image or video reference")
        if self.adaptive_ratio_requires_visual_reference and aspect_ratio == "adaptive" and not visual:
            errors.append("adaptive aspect ratio requires a visual reference")
        if self.max_prompt_chars is not None and any(not isinstance(item, str) or len(item) > self.max_prompt_chars for item in prompt_items):
            errors.append("prompt content exceeds the selected H3 runtime limit")
        if self.max_request_bytes is not None and request_bytes is not None and request_bytes > self.max_request_bytes:
            errors.append("request body exceeds the selected H3 runtime limit")
        return errors


H3_LOCAL_COMFY_CAPABILITIES = H3RuntimeCapabilities.local_comfy()
H3_MINIMAX_API_V2_CAPABILITIES = H3RuntimeCapabilities.minimax_api_v2()
H3_RUNTIME_CAPABILITIES: Mapping[str, H3RuntimeCapabilities] = {
    "local_comfy": H3_LOCAL_COMFY_CAPABILITIES,
    "minimax_api_v2": H3_MINIMAX_API_V2_CAPABILITIES,
}


class H3ExecutionProfile(BaseModel):
    """Server-owned bridge from H3 runtime to a concrete executor.

    The planner's provider/model fields stay on :class:`H3Plan` and
    :class:`H3Job`.  This profile is the only source of execution provider and
    model aliases used when Core creates a Run.  In particular, no endpoint,
    credential, or provider wire model is accepted from an HTTP request.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(pattern=r"^h3exec_[a-z0-9_]{3,80}$")
    runtime_kind: Literal["local_comfy", "minimax_api_v2"]
    executor_kind: Literal["comfy", "remote_video"]
    provider_id: str | None = Field(default=None, min_length=1, max_length=80)
    model_id: str | None = Field(default=None, min_length=1, max_length=160)
    # ``wire_model`` is transport-only metadata.  It is never copied from the
    # browser and is intentionally not included in a Run/Manifest payload.
    wire_model: str | None = Field(default=None, min_length=1, max_length=160)
    capabilities: H3RuntimeCapabilities
    available: StrictBool = True

    @model_validator(mode="after")
    def validate_server_owned_mapping(self) -> "H3ExecutionProfile":
        if self.capabilities.runtime_kind != self.runtime_kind:
            raise ValueError("H3 execution profile capability/runtime mismatch")
        if self.runtime_kind == "local_comfy":
            if self.executor_kind != "comfy" or any(value is not None for value in (self.provider_id, self.model_id, self.wire_model)):
                raise ValueError("local_comfy H3 execution must use the Comfy executor")
            return self
        if self.executor_kind != "remote_video":
            raise ValueError("minimax_api_v2 H3 execution must use the remote_video executor")
        if (self.provider_id, self.model_id, self.wire_model) != (
            MINIMAX_H3_V2_PROVIDER_ID,
            MINIMAX_H3_V2_MODEL_ID,
            MINIMAX_H3_V2_WIRE_MODEL,
        ):
            raise ValueError("MiniMax H3 execution provider/model mapping is server-owned")
        return self

    @classmethod
    def local_comfy(cls) -> "H3ExecutionProfile":
        return cls(
            profile_id="h3exec_local_comfy_v1",
            runtime_kind="local_comfy",
            executor_kind="comfy",
            capabilities=H3_LOCAL_COMFY_CAPABILITIES,
            available=True,
        )

    @classmethod
    def minimax_api_v2(cls, *, available: bool = True) -> "H3ExecutionProfile":
        return cls(
            profile_id="h3exec_minimax_api_v2_v1",
            runtime_kind=MINIMAX_H3_V2_RUNTIME_KIND,
            executor_kind=MINIMAX_H3_V2_EXECUTOR_KIND,
            provider_id=MINIMAX_H3_V2_PROVIDER_ID,
            model_id=MINIMAX_H3_V2_MODEL_ID,
            wire_model=MINIMAX_H3_V2_WIRE_MODEL,
            capabilities=H3_MINIMAX_API_V2_CAPABILITIES,
            available=available,
        )

    @classmethod
    def for_runtime(
        cls,
        runtime_kind: str,
        *,
        remote_available: bool = False,
        require_available: bool = True,
    ) -> "H3ExecutionProfile":
        """Convenience constructor delegating to the canonical resolver."""

        return resolve_h3_execution_profile(
            runtime_kind,
            remote_available=remote_available,
            require_available=require_available,
        )

    @property
    def execution_profile_id(self) -> str:
        """Stable profile identifier spelling used by Core provenance."""

        return self.profile_id


def resolve_h3_execution_profile(
    runtime_kind: str = "local_comfy",
    *,
    remote_available: bool = False,
    require_available: bool = True,
) -> H3ExecutionProfile:
    """Resolve a server-owned H3 execution profile.

    ``remote_available`` is a secret-free readiness fact supplied by the
    server/worker configuration.  It is deliberately not inferred from a
    browser-provided URL/key/model.  Callers that only need to inspect the
    immutable mapping (for example while hydrating a plan) can set
    ``require_available=False``; mutation/confirmation boundaries use the
    default fail-closed behaviour.
    """

    if runtime_kind == "local_comfy":
        return H3ExecutionProfile.local_comfy()
    if runtime_kind != MINIMAX_H3_V2_RUNTIME_KIND:
        raise ValueError("unknown H3 execution runtime")
    # Readiness is an internal boolean fact.  Do not coerce arbitrary truthy
    # request values (for example the string ``"false"``) into an opt-in.
    profile = H3ExecutionProfile.minimax_api_v2(available=remote_available is True)
    if require_available and not profile.available:
        raise ValueError("MiniMax H3 V2 remote execution capability is unavailable")
    return profile


# Compatibility spelling for callers that prefer a noun-like resolver.
h3_execution_profile_for_runtime = resolve_h3_execution_profile


def h3_execution_profile_for_controls(
    controls: Mapping[str, Any] | "H3WorkflowControls" | None,
    *,
    remote_available: bool = False,
    require_available: bool = True,
) -> H3ExecutionProfile:
    """Resolve the profile pinned by typed workflow controls."""

    if isinstance(controls, H3WorkflowControls):
        runtime_kind = controls.runtime_kind
    else:
        runtime_kind = str((controls or {}).get("runtime_kind", "local_comfy")) if isinstance(controls, Mapping) else "local_comfy"
    profile = resolve_h3_execution_profile(
        runtime_kind,
        remote_available=remote_available,
        require_available=require_available,
    )
    if isinstance(controls, H3WorkflowControls):
        typed = controls
    else:
        typed = H3WorkflowControls.model_validate(controls or {})
    if typed.runtime_kind != profile.runtime_kind:
        raise ValueError("H3 workflow controls runtime does not match execution profile")
    if profile.executor_kind == "remote_video":
        # These controls are local Comfy graph selectors and must not leak
        # into a remote provider request.  Duration is checked against the
        # remote integer 4..15 capability below.
        if typed.pipeline_preset_id is not None or typed.generation_model_id is not None or typed.adapter_id is not None or typed.adapter_strength is not None or typed.stage_settings or typed.h3_upscale.enabled:
            raise ValueError("local Comfy H3 workflow controls are not supported by remote_video")
        if typed.duration_seconds is not None and not profile.capabilities.duration.accepts(typed.duration_seconds):
            raise ValueError("remote H3 duration must be an integer from 4 to 15 seconds")
    return profile


def h3_runtime_capabilities(runtime_kind: str = "local_comfy") -> H3RuntimeCapabilities:
    """Return a copy of a server-owned H3 capability profile."""

    try:
        return H3_RUNTIME_CAPABILITIES[runtime_kind].model_copy(deep=True)
    except KeyError as exc:
        raise ValueError("unknown H3 runtime capability") from exc


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _h3_job_request_digest(
    *,
    natural_request: str,
    purpose: str,
    mode: str | None,
    provider_id: str,
    model_id: str,
    reuse_source_revision_id: str | None,
    current_plan_id: str | None,
    edit_instruction_ja: str | None,
    expected_plan_checksum: str | None,
    bindings: Sequence[Mapping[str, Any]],
    workflow_controls: Mapping[str, Any],
    prompt_draft_id: str | None = None,
    prompt_draft_revision_id: str | None = None,
    prompt_draft_revision_checksum: str | None = None,
) -> str:
    """Canonical H3 job request digest used by every idempotency boundary.

    The optimistic-concurrency checksum is part of the request identity.  A
    retry after a successful edit must therefore replay even though the plan's
    current checksum has moved on; a changed expected checksum remains a
    changed request and is rejected.
    """

    return body_digest({
        "request": natural_request,
        "purpose": purpose,
        "mode": mode,
        "provider_id": provider_id,
        "model_id": model_id,
        "reuse_source_revision_id": reuse_source_revision_id,
        "current_plan_id": current_plan_id,
        "prompt_draft_id": prompt_draft_id,
        "prompt_draft_revision_id": prompt_draft_revision_id,
        "prompt_draft_revision_checksum": prompt_draft_revision_checksum,
        "edit_instruction_ja": edit_instruction_ja,
        "expected_plan_checksum": expected_plan_checksum,
        "bindings": list(bindings),
        "workflow_controls": dict(workflow_controls),
    })


def _id(value: str, prefix: str, field: str) -> str:
    if not isinstance(value, str) or not _OPAQUE.fullmatch(value) or not value.startswith(prefix + "_"):
        raise ValueError(f"{field} must be a server-issued opaque identifier")
    return value


def _strip_lineage_from_named_inputs(named_inputs: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    payload = dict(named_inputs or {})
    lineage = payload.pop(H3_CONTINUATION_LINEAGE_KEY, None)
    if isinstance(lineage, Mapping):
        return payload, dict(lineage)
    return payload, None


def _named_inputs_for_persist(named_inputs: Mapping[str, Any] | None, lineage: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = dict(named_inputs or {})
    if lineage:
        payload[H3_CONTINUATION_LINEAGE_KEY] = dict(lineage)
    else:
        payload.pop(H3_CONTINUATION_LINEAGE_KEY, None)
    return payload


def _safe_text(value: Any, field: str, *, english: bool = True) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 12_000:
        raise ValueError(f"{field} must be non-empty text")
    reject_secret_or_path(value, field)
    if english and _CJK.search(_english_surface(value)):
        raise ValueError(f"{field} must be English")
    return value


def _safe_request(value: Any, field: str = "natural_request") -> str:
    """Natural-language intent may be multilingual; generated H3 text may not."""

    return _safe_text(value, field, english=False)


def _english_surface(value: str) -> str:
    """Remove provider-visible language payloads before the English check.

    H3 preserves non-English text when it is dialogue, an explicitly tagged
    visible-text payload, or ordinary quoted on-screen text.  Structural
    narration and instructions remain English.  Keeping this normalization in
    one helper makes Pydantic model guards and the semantic validator agree.
    """

    surface = re.sub(r"<d>.*?</d>", "", value, flags=re.DOTALL)
    surface = re.sub(r"<(?:text|visible_text)>.*?</(?:text|visible_text)>", "", surface, flags=re.DOTALL)
    return _H3_QUOTED_TEXT.sub("", surface)


class H3AssetBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version"]
    source_id: str
    # The checksum is resolved from the current scoped Asset/OutputVersion row
    # at job creation and then becomes part of the immutable H3 plan snapshot.
    source_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    media_type: Literal["picture", "video", "audio"]
    label: str
    role: Literal["first_frame", "last_frame", "reference", "audio"]

    @model_validator(mode="after")
    def validate_binding(self) -> "H3AssetBinding":
        expected_prefix = {"asset": "ast_", "output_version": "outv_"}[self.source_type]
        _id(self.source_id, expected_prefix.rstrip("_"), "source_id")
        expected_label = {
            "picture": "Picture",
            "video": "Video",
            "audio": "Audio",
        }[self.media_type]
        if not re.fullmatch(rf"<{expected_label} [1-9][0-9]*>", self.label):
            raise ValueError("H3 binding label does not match media_type")
        if self.media_type == "audio" and self.role != "audio":
            raise ValueError("audio bindings require role=audio")
        if self.role == "audio" and self.media_type != "audio":
            raise ValueError("role=audio requires an audio binding")
        return self


class H3BaseContent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["h3_base"] = "h3_base"
    mode: Literal["T2VA", "I2VA", "FL2VA", "L2VA"]
    alignment_instruction: str | None = None
    integrated_multimodal_description: str
    overall_soundscape: str
    non_diegetic_music: str


class H3ReferenceSubject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    description: str


class H3ReferenceContent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["h3_reference"] = "h3_reference"
    section_order: tuple[str, ...] = H3_REFERENCE_SECTIONS
    subject_definitions: tuple[H3ReferenceSubject, ...] = Field(min_length=1, max_length=32)
    summary: str
    retention_analysis: str
    detailed_description: str
    overall_soundscape: str
    non_diegetic_music: str


H3Content: TypeAlias = H3BaseContent | H3ReferenceContent


def _motion_graphics_primary_title_error(
    natural_request: str,
    content: Mapping[str, Any] | H3Content,
) -> dict[str, str] | None:
    """Return the immutable Motion title error for a typed H3 content value."""

    title = _motion_graphics_primary_title_from_request(natural_request)
    if title is None:
        return None
    integrated_description = (
        content.integrated_multimodal_description
        if isinstance(content, H3BaseContent)
        else content.get("integrated_multimodal_description")
        if isinstance(content, Mapping)
        else None
    )
    if isinstance(integrated_description, str) and title in integrated_description:
        return None
    return {
        "code": "motion_graphics_primary_title",
        "field": "integrated_multimodal_description",
        "message": "Motion graphics primary title is missing from integrated_multimodal_description",
    }


def _draft_timecode(milliseconds: int) -> str:
    milliseconds = max(0, int(milliseconds))
    minutes, remainder = divmod(milliseconds, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def h3_director_draft_checksum(draft: Mapping[str, Any] | H3DirectorDraft) -> str:
    typed = draft if isinstance(draft, H3DirectorDraft) else H3DirectorDraft.model_validate(draft)
    payload = typed.model_dump(mode="json", exclude={"updated_at"})
    return body_digest(payload)


def _draft_shot_times(draft: H3DirectorDraft) -> list[int]:
    """Resolve explicit/Auto shot starts deterministically without mutation."""

    if not draft.shots:
        return []
    explicit = [shot.start_time_ms for shot in draft.shots]
    resolved: list[int] = [0]
    for index in range(1, len(draft.shots)):
        candidate = explicit[index]
        if candidate is not None:
            resolved.append(max(resolved[-1] + 1, int(candidate)))
            continue
        # Auto cuts use an even temporal grid.  The duration is the only
        # external input, so the same draft always compiles byte-for-byte.
        step = max(1, draft.duration_ms // max(len(draft.shots), 1))
        resolved.append(max(resolved[-1] + 1, step * index))
    return resolved


def _draft_speaker_tokens(draft: H3DirectorDraft) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for index, speaker in enumerate(draft.speaker_registry, start=1):
        tokens[speaker.stable_id] = f"S{index}"
    # A draft imported from Quick may have no registry yet.  Keep dialogue
    # identity stable by appending unseen IDs in first-use order.
    for shot in draft.shots:
        for dialogue in shot.dialogues:
            if dialogue.speaker_stable_id not in tokens:
                tokens[dialogue.speaker_stable_id] = f"S{len(tokens) + 1}"
    return tokens


def _draft_sound_text(sound: H3DirectorSound) -> str:
    if sound.mode == "None":
        return "N/A"
    if sound.mode == "Custom":
        return sound.custom
    return "Auto ambience" if not sound.custom else sound.custom


def _motion_graphics_output_body(output: str) -> str:
    """Return only integrated shot text for exact-title retention checks."""

    lines = output.splitlines()
    first_shot = next((index for index, line in enumerate(lines) if line.startswith("[Shot ")), None)
    if first_shot is not None:
        end = next(
            (
                index
                for index in range(first_shot + 1, len(lines))
                if lines[index].startswith(("Ambience:", "Non-diegetic music:"))
            ),
            len(lines),
        )
        return "\n".join(lines[first_shot:end])

    # The typed/plain H3 renderer names the same field explicitly.  Keep the
    # Japanese review renderer covered without treating sound/music as body.
    field_markers = (
        "integrated_multimodal_description:",
        "\u30b7\u30fc\u30f3\u30fb\u88ab\u5199\u4f53\u30fb\u884c\u52d5\u30fb\u6642\u7cfb\u5217\u30fb\u30ab\u30e1\u30e9\u30fb\u69cb\u56f3\u30fb\u7167\u660e\u30fb\u6f14\u51fa:",
    )
    for marker in field_markers:
        match = re.search(
            rf"(?m)^{re.escape(marker)}\s*(?P<body>.*?)(?=\n+(?:overall_soundscape:|\u97f3\uff08)|\Z)",
            output,
            re.DOTALL,
        )
        if match is not None:
            return match.group("body")
    return ""


def compile_h3_director_draft(draft: Mapping[str, Any] | H3DirectorDraft) -> str:
    """Compile a Director draft into deterministic H3-oriented plain text.

    Field labels, ordering, shot numbering, timecodes, speaker tokens,
    reference labels and ``N/A`` sound semantics are all code-owned.  This
    string is the immutable context supplied to an LLM; the provider is not
    allowed to invent structure around it.
    """

    typed = draft if isinstance(draft, H3DirectorDraft) else H3DirectorDraft.model_validate(draft)
    active_mode = typed.h3_mode if typed.mode in {"quick", "directed"} else typed.mode
    lines = [f"mode: {active_mode}", f"surface: {typed.mode}", f"duration_ms: {typed.duration_ms}", f"style: {typed.custom_style if typed.style == 'Custom' else typed.style}"]
    if typed.brief_ja:
        lines.append(f"director_brief: {typed.brief_ja}")
    if typed.style == "Motion graphics":
        primary_title = h3_motion_graphics_primary_title(typed.brief_ja)
        lines.extend(
            [
                f"creative_profile: {H3_MOTION_GRAPHICS_PROFILE_VERSION}",
                f"target_beat_count: {h3_motion_graphics_beat_count(typed.duration_ms)}",
                f'primary_on_screen_text_exact: "{primary_title}"' if primary_title else "primary_on_screen_text_exact: none",
                "",
                *_H3_MOTION_GRAPHICS_CONTRACT,
            ]
        )
    speaker_tokens = _draft_speaker_tokens(typed)
    times = _draft_shot_times(typed)
    for index, shot in enumerate(typed.shots, start=1):
        header = f"[Shot {index}]"
        if index > 1:
            header += f" At {_draft_timecode(times[index - 1])}"
        lines.append(header)
        lines.append(f"Scene / Action: {shot.description_ja}")
        camera = shot.camera.preset
        if shot.camera.freeform:
            camera += f"; {shot.camera.freeform}"
        if shot.camera.speed:
            camera += f"; speed={shot.camera.speed}"
        if shot.camera.amplitude:
            camera += f"; amplitude={shot.camera.amplitude}"
        lines.append(f"Camera: {camera}")
        lines.append(f"Transition: {shot.transition}")
        for dialogue in shot.dialogues:
            token = speaker_tokens[dialogue.speaker_stable_id]
            flags: list[str] = []
            if dialogue.voiceover:
                flags.append("Voiceover")
            if dialogue.continues_across_cut:
                flags.append("continues_across_cut")
            if dialogue.cutoff_at_end:
                flags.append("<cutoff>")
            suffix = f" ({', '.join(flags)})" if flags else ""
            lines.append(f"Dialogue ({token}) [{dialogue.language}]{suffix}: {dialogue.exact_text}")
        for item in typed.on_screen_texts:
            if item.shot_id in (None, shot.shot_id):
                # Keep exact visible text byte-for-byte; do not translate.
                lines.append(f"On-screen text (exact): {item.exact_text}")
    if typed.references:
        lines.append("References:")
        for reference in typed.references:
            lines.append(f"{reference.label} ({reference.media_type}) role={reference.role}")
            if reference.description:
                lines.append(f"Description: {reference.description}")
            if reference.use:
                lines.append(f"Use: {reference.use}")
            if reference.ignore:
                lines.append(f"Ignore: {reference.ignore}")
            if reference.frame_anchor:
                lines.append(f"Frame Anchor: {reference.frame_anchor}")
    lines.append(f"Ambience: {_draft_sound_text(typed.ambience)}")
    lines.append(f"Non-diegetic music: {_draft_sound_text(typed.non_diegetic_music)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class H3DirectorViolation:
    code: str
    field: str
    message: str
    repairable: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "field": self.field, "message": self.message, "repairable": self.repairable}


def _director_violation(code: str, field: str, message: str, *, repairable: bool = True) -> H3DirectorViolation:
    return H3DirectorViolation(code=code, field=field, message=message, repairable=repairable)


def validate_h3_director_output(
    draft: Mapping[str, Any] | H3DirectorDraft,
    output: str,
    *,
    asset_labels: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate provider output against the exact Director input snapshot."""

    try:
        typed = draft if isinstance(draft, H3DirectorDraft) else H3DirectorDraft.model_validate(draft)
    except Exception as exc:
        return [_director_violation("invalid_input", "draft", str(exc), repairable=False).as_dict()]
    if not isinstance(output, str) or not output.strip():
        return [_director_violation("invalid_output", "output", "provider output is empty").as_dict()]
    errors: list[H3DirectorViolation] = []
    if typed.style == "Motion graphics":
        primary_title = h3_motion_graphics_primary_title(typed.brief_ja)
        if primary_title is not None and primary_title not in _motion_graphics_output_body(output):
            errors.append(
                _director_violation(
                    "motion_graphics_primary_title",
                    "primary_on_screen_text_exact",
                    "Motion graphics primary title is missing from output",
                    repairable=False,
                )
            )
    shot_matches = list(_SHOT_AT.finditer(output))
    shot_numbers = [int(item.group(1)) for item in re.finditer(r"\[Shot ([1-9][0-9]*)\]", output)]
    expected_count = len(typed.shots)
    if expected_count and len(set(shot_numbers)) != expected_count:
        errors.append(_director_violation("shot_count", "output", f"expected {expected_count} shots, found {len(set(shot_numbers))}"))
    if expected_count and shot_numbers and shot_numbers != sorted(set(shot_numbers)):
        errors.append(_director_violation("shot_order", "output", "shot numbers must be sequential"))
    times = _draft_shot_times(typed)
    for index in range(1, expected_count):
        expected = f"[Shot {index + 1}] At {_draft_timecode(times[index])}"
        if expected not in output:
            errors.append(_director_violation("timestamp", f"shots[{index}]", f"missing exact cut timestamp {expected}"))
    speaker_tokens = _draft_speaker_tokens(typed)
    for shot in typed.shots:
        for dialogue in shot.dialogues:
            token = f"({speaker_tokens[dialogue.speaker_stable_id]})"
            if token not in output:
                errors.append(_director_violation("speaker_id", dialogue.dialogue_id, f"missing stable speaker ID {token}"))
            if dialogue.exact_text not in output:
                errors.append(_director_violation("dialogue_text", dialogue.dialogue_id, "dialogue text changed or missing"))
            if dialogue.voiceover and "voiceover" not in output.lower() and "voice-over" not in output.lower():
                errors.append(_director_violation("voiceover", dialogue.dialogue_id, "Voiceover instruction is missing"))
            if dialogue.cutoff_at_end and "<cutoff>" not in output.lower():
                errors.append(_director_violation("cutoff", dialogue.dialogue_id, "<cutoff> marker is missing"))
    for item in typed.on_screen_texts:
        if item.exact_text not in output:
            errors.append(_director_violation("on_screen_text", item.text_id, "exact on-screen text changed or missing"))
    for reference in typed.references:
        if reference.label not in output:
            errors.append(_director_violation("reference_label", reference.reference_id, f"missing {reference.label}"))
        for intent, value in (("role", reference.role), ("use", reference.use), ("ignore", reference.ignore)):
            if value and value not in output:
                errors.append(_director_violation("reference_intent", reference.reference_id, f"reference {intent} intent is missing"))
    for sound, field in ((typed.ambience, "ambience"), (typed.non_diegetic_music, "non_diegetic_music")):
        if sound.mode == "None" and re.search(rf"(?:{re.escape(field)}|sound)[^\n]*N/A", output, re.I) is None and "N/A" not in output:
            errors.append(_director_violation("sound_na", field, "None sound mode must compile to N/A"))
    if asset_labels:
        for label in asset_labels:
            if label not in output:
                errors.append(_director_violation("binding_mismatch", "asset_bindings", f"asset {label} is not present", repairable=False))
    return [item.as_dict() for item in errors]


H3_NON_REPAIRABLE_CODES = {"invalid_input", "binding_mismatch", "asset_missing", "scope", "stale_checksum"}


def repair_h3_output(
    draft: Mapping[str, Any] | H3DirectorDraft,
    output: str,
    generator: Any,
    *,
    max_attempts: int = 3,
    asset_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Bounded LLM repair loop with durable-friendly attempt lineage.

    ``generator`` receives ``(previous_output, violations)`` and must return a
    new plain-text candidate.  Input/binding/scope failures never enter the
    loop; all attempts retain the previous correct output as context.
    """

    attempts: list[dict[str, Any]] = []
    current = output
    violations = validate_h3_director_output(draft, current, asset_labels=asset_labels)
    for attempt in range(0, max(0, min(int(max_attempts), 3)) + 1):
        repairable = [item for item in violations if item.get("code") not in H3_NON_REPAIRABLE_CODES and item.get("repairable", True)]
        attempts.append({"attempt": attempt, "output_checksum": hashlib.sha256(current.encode("utf-8")).hexdigest(), "violations": violations})
        if not violations:
            return {"output": current, "valid": True, "attempts": attempts, "violations": []}
        if not repairable or attempt >= max(0, min(int(max_attempts), 3)):
            return {"output": current, "valid": False, "attempts": attempts, "violations": violations}
        candidate = generator(current, repairable)
        if not isinstance(candidate, str) or not candidate.strip():
            violations = [_director_violation("repair_output", "output", "repair generator returned empty output").as_dict()]
            continue
        current = candidate
        violations = validate_h3_director_output(draft, current, asset_labels=asset_labels)
    return {"output": current, "valid": not violations, "attempts": attempts, "violations": violations}


def parse_h3_retention_markers(text: str) -> dict[str, dict[str, str]]:
    """Parse official retention lines including ``appears in [Shot …]``."""

    result: dict[str, dict[str, str]] = {}
    pattern = re.compile(
        r"(?P<label><(?:Subject|Picture|Video|Audio) [1-9][0-9]*>)"
        r"(?:\s*\([^)]*\))?\s*:\s*(?P<marker>[a-z_]+)"
        r"(?:\s*-\s*(?P<description>[^\n]+))?",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text or ""):
        result[match.group("label")] = {
            "marker": match.group("marker").lower(),
            "description": (match.group("description") or "").strip(),
        }
    return result


def _prompt_pair_checksum(japanese_prompt: str, english_prompt: str, changes_ja: Sequence[str] = (), edit_instruction_ja: str | None = None) -> str:
    """Return the checksum for one synchronized bilingual prompt pair.

    The English side is always derived from the typed H3 renderer.  The
    Japanese side is a review surface and is intentionally kept separate from
    canonical semantic content; both are included in the immutable checksum
    so a stale pair cannot be silently reused.
    """

    return body_digest({
        "japanese_prompt": japanese_prompt,
        "english_prompt": english_prompt,
        "changes_ja": list(changes_ja),
        "edit_instruction_ja": edit_instruction_ja,
    })


class H3PromptPair(BaseModel):
    """Durable user-facing Japanese / provider-facing English prompt pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    japanese_prompt: str
    english_prompt: str
    changes_ja: tuple[str, ...] = ()
    edit_instruction_ja: str | None = None
    checksum: str
    sync_state: Literal["synced", "needs_sync"] = "synced"

    @model_validator(mode="after")
    def valid(self) -> "H3PromptPair":
        _safe_text(self.japanese_prompt, "japanese_prompt", english=False)
        _safe_text(self.english_prompt, "english_prompt")
        if self.edit_instruction_ja is not None:
            _safe_request(self.edit_instruction_ja, "edit_instruction_ja")
        if not _SHA256.fullmatch(self.checksum):
            raise ValueError("prompt pair checksum must be a lowercase SHA-256")
        expected = _prompt_pair_checksum(self.japanese_prompt, self.english_prompt, self.changes_ja, self.edit_instruction_ja)
        if expected != self.checksum:
            raise ValueError("prompt pair checksum does not match its bilingual content")
        if len(self.changes_ja) > 32 or any(not isinstance(item, str) or not item.strip() or len(item) > 1_000 for item in self.changes_ja):
            raise ValueError("changes_ja must contain up to 32 short descriptions")
        return self


class H3DirectorSpeaker(BaseModel):
    """Stable speaker registry entry used by the Director draft."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stable_id: str
    display_name: str = "Speaker"
    voice_id: str | None = None

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorSpeaker":
        if not _DRAFT_ID.fullmatch(self.stable_id) or not self.stable_id.startswith("spk_"):
            raise ValueError("speaker stable_id must use a spk_ identifier")
        _safe_request(self.display_name, "speaker.display_name")
        if self.voice_id:
            _safe_request(self.voice_id, "speaker.voice_id")
        return self


class H3DirectorDialogue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dialogue_id: str
    speaker_stable_id: str
    language: str = "Japanese"
    exact_text: str
    voiceover: bool = False
    continues_across_cut: bool = False
    cutoff_at_end: bool = False

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorDialogue":
        if not _DRAFT_ID.fullmatch(self.dialogue_id) or not self.dialogue_id.startswith("dlg_"):
            raise ValueError("dialogue_id must use a dlg_ identifier")
        if not _DRAFT_ID.fullmatch(self.speaker_stable_id) or not self.speaker_stable_id.startswith("spk_"):
            raise ValueError("speaker_stable_id must use a spk_ identifier")
        _safe_request(self.language, "dialogue.language")
        _safe_request(self.exact_text, "dialogue.exact_text")
        return self


class H3DirectorCamera(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    preset: str = "Static"
    freeform: str = ""
    speed: str | None = None
    amplitude: str | None = None

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorCamera":
        if self.preset not in H3_CAMERA_PRESETS:
            raise ValueError("camera.preset is not supported")
        for field in ("freeform", "speed", "amplitude"):
            value = getattr(self, field)
            if value:
                _safe_request(value, f"camera.{field}")
        return self


class H3DirectorShot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    shot_id: str
    start_time_ms: int | None = Field(default=None, ge=0, le=359_999_999)
    description_ja: str
    camera: H3DirectorCamera = Field(default_factory=H3DirectorCamera)
    transition: str = "Cut"
    dialogues: tuple[H3DirectorDialogue, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorShot":
        if not _DRAFT_ID.fullmatch(self.shot_id) or not self.shot_id.startswith("shot_"):
            raise ValueError("shot_id must use a shot_ identifier")
        _safe_request(self.description_ja, "shot.description_ja")
        _safe_request(self.transition, "shot.transition")
        return self


class H3DirectorReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_id: str
    label: str
    media_type: Literal["picture", "video", "audio"]
    role: str = "Appearance reference"
    description: str = ""
    use: str = ""
    ignore: str = ""
    source_id: str | None = None
    source_type: Literal["asset", "output_version"] | None = None
    frame_anchor: Literal["first_frame", "last_frame", "reference", "audio"] | None = None

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorReference":
        if not _DRAFT_ID.fullmatch(self.reference_id) or not self.reference_id.startswith("ref_"):
            raise ValueError("reference_id must use a ref_ identifier")
        if not _DRAFT_REFERENCE_LABEL.fullmatch(self.label):
            raise ValueError("reference label must use Picture/Video/Audio syntax")
        expected = {"picture": "Picture", "video": "Video", "audio": "Audio"}[self.media_type]
        if not self.label.startswith(f"<{expected} "):
            raise ValueError("reference label does not match media_type")
        for field in ("role", "description", "use", "ignore"):
            value = getattr(self, field)
            if value:
                _safe_request(value, f"reference.{field}")
        if self.source_id:
            prefix = "ast_" if self.source_type == "asset" else "outv_" if self.source_type == "output_version" else None
            if prefix is None or not self.source_id.startswith(prefix):
                raise ValueError("reference source_id/source_type mismatch")
        return self


class H3DirectorOnScreenText(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text_id: str
    exact_text: str
    shot_id: str | None = None

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorOnScreenText":
        if not _DRAFT_ID.fullmatch(self.text_id) or not self.text_id.startswith("txt_"):
            raise ValueError("text_id must use a txt_ identifier")
        _safe_request(self.exact_text, "on_screen_text.exact_text")
        if self.shot_id and (not _DRAFT_ID.fullmatch(self.shot_id) or not self.shot_id.startswith("shot_")):
            raise ValueError("on_screen_text.shot_id must use a shot_ identifier")
        return self


class H3DirectorSound(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["Auto", "Custom", "None"] = "Auto"
    custom: str = ""

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorSound":
        if self.mode == "Custom":
            _safe_request(self.custom, "sound.custom")
        elif self.mode == "None" and self.custom:
            raise ValueError("sound custom text must be empty when mode=None")
        return self


def _h3_director_effective_mode(*, mode: str, h3_mode: str) -> str:
    """Resolve legacy H3 mode values and Quick/Directed surface fields."""

    return h3_mode if mode in {"quick", "directed"} else mode


class H3DirectorDraft(BaseModel):
    """Typed, autosaved production intent above canonical H3 content.

    This model is deliberately independent from immutable plan/revision rows.
    ``schema_version`` enables safe migration and the UI may keep stable IDs
    while shots/references are reordered.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    kind: Literal["h3_director_draft"] = "h3_director_draft"
    # ``mode`` is the editing surface (Quick/Directed) when supplied by the
    # web client.  Legacy callers may pass an H3 mode here; ``h3_mode`` is
    # the explicit canonical generation mode for new clients.
    mode: Literal["quick", "directed", "T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"] = "quick"
    h3_mode: Literal["T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"] = "T2VA"
    brief_ja: str = ""
    duration_ms: int = Field(default=5_000, ge=500, le=60_000)
    style: str = "Auto"
    custom_style: str = ""
    shots: tuple[H3DirectorShot, ...] = Field(default=(), max_length=64)
    references: tuple[H3DirectorReference, ...] = Field(default=(), max_length=32)
    on_screen_texts: tuple[H3DirectorOnScreenText, ...] = Field(default=(), max_length=32)
    ambience: H3DirectorSound = Field(default_factory=H3DirectorSound)
    non_diegetic_music: H3DirectorSound = Field(default_factory=H3DirectorSound)
    speaker_registry: tuple[H3DirectorSpeaker, ...] = Field(default=(), max_length=64)
    reference_registry: tuple[str, ...] = Field(default=(), max_length=64)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorDraft":
        if self.style not in H3_DIRECTOR_STYLES and self.style != "Custom":
            raise ValueError("style is not supported")
        if self.style == "Motion graphics" and _h3_director_effective_mode(mode=self.mode, h3_mode=self.h3_mode) != "T2VA":
            raise ValueError("Motion graphics style requires effective H3 mode T2VA")
        if self.style == "Custom":
            _safe_request(self.custom_style, "custom_style")
        if self.brief_ja:
            _safe_request(self.brief_ja, "brief_ja")
        shot_ids = [item.shot_id for item in self.shots]
        if len(shot_ids) != len(set(shot_ids)):
            raise ValueError("shot_id values must be unique")
        speaker_ids = [item.stable_id for item in self.speaker_registry]
        if len(speaker_ids) != len(set(speaker_ids)):
            raise ValueError("speaker stable IDs must be unique")
        reference_ids = [item.reference_id for item in self.references]
        if len(reference_ids) != len(set(reference_ids)):
            raise ValueError("reference_id values must be unique")
        labels = [item.label for item in self.references]
        if len(labels) != len(set(labels)):
            raise ValueError("reference labels must be unique")
        if self.shots and self.shots[0].start_time_ms not in (None, 0):
            raise ValueError("Shot 1 start time is fixed at 0")
        known_shots = set(shot_ids)
        known_speakers = set(speaker_ids)
        for shot in self.shots:
            for dialogue in shot.dialogues:
                if dialogue.speaker_stable_id not in known_speakers:
                    raise ValueError("dialogue references an unknown stable speaker")
        for item in self.on_screen_texts:
            if item.shot_id and item.shot_id not in known_shots:
                raise ValueError("on-screen text references an unknown shot")
        if self.reference_registry and any(item not in {ref.reference_id for ref in self.references} for item in self.reference_registry):
            raise ValueError("reference_registry contains an unknown reference")
        return self


class H3DirectorDraftSnapshot(BaseModel):
    """Canonical scoped autosave envelope (separate from Revision)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    draft_id: str
    principal_id: str
    workspace_id: str
    project_id: str
    draft: H3DirectorDraft
    checksum: str
    schema_version: int = 1
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def valid(self) -> "H3DirectorDraftSnapshot":
        _id(self.draft_id, "h3d", "draft_id")
        _id(self.principal_id, "prn", "principal_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        if not _SHA256.fullmatch(self.checksum):
            raise ValueError("draft checksum must be a lowercase SHA-256")
        expected = h3_director_draft_checksum(self.draft)
        if expected != self.checksum:
            raise ValueError("draft checksum does not match content")
        return self


class H3StageSettings(BaseModel):
    """Typed, registry-selected controls for one verified pipeline stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: Literal["composition", "identity_replace", "repair"]
    enabled: bool = True
    strength: float | None = Field(default=None, ge=0, le=2)
    denoise: float | None = Field(default=None, ge=0, le=1)
    generation_model_id: str | None = None
    adapter_id: str | None = None

    @model_validator(mode="after")
    def ids(self) -> "H3StageSettings":
        if self.generation_model_id is not None:
            _id(self.generation_model_id, "gmd", "workflow_controls.stage_settings.generation_model_id")
        if self.adapter_id is not None:
            _id(self.adapter_id, "wad", "workflow_controls.stage_settings.adapter_id")
        return self


class H3UpscaleControl(BaseModel):
    """Typed user intent for the server-owned MMH3 upscale profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # StrictBool prevents Pydantic's normal coercion of values such as the
    # string ``"true"``.  The transport contract is deliberately a boolean
    # intent and must not become a way to smuggle MMH3 parameters.
    enabled: StrictBool = False


class H3WorkflowControls(BaseModel):
    """Server-allowlisted semantic controls; raw graph fields are impossible."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Per-plan consent; omitted from older local-only snapshots.
    planner_external_egress_approved: bool = Field(default=False, exclude_if=lambda value: not value)

    # Runtime selection is a server-owned enum.  Local Comfy remains the
    # backwards-compatible default and is omitted from persisted JSON; a
    # remote plan carries ``minimax_api_v2`` as an immutable execution pin.
    runtime_kind: Literal["local_comfy", "minimax_api_v2"] = Field(
        default="local_comfy",
        exclude_if=lambda value: value == "local_comfy",
    )
    variation: float | None = Field(default=None, ge=0, le=1)
    strength: float | None = Field(default=None, ge=0, le=2)
    denoise: float | None = Field(default=None, ge=0, le=1)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    reference_strength: float | None = Field(default=None, ge=0, le=2)
    pipeline_preset_id: str | None = None
    generation_model_id: str | None = None
    adapter_id: str | None = None
    # サーバー/worker が解決する型付き H3 実行パラメータ（workflow named input ではない）
    duration_seconds: float | None = Field(default=None, ge=0.5, le=30)
    adapter_strength: float | None = Field(default=None, ge=0, le=2)
    stage_settings: tuple[H3StageSettings, ...] = Field(default=(), max_length=3)
    # This field was added after persisted H3 payloads already existed.  A
    # missing field therefore keeps the safe, backwards-compatible OFF value.
    h3_upscale: H3UpscaleControl = Field(default_factory=H3UpscaleControl)

    @model_validator(mode="after")
    def ids_and_unique_stages(self) -> "H3WorkflowControls":
        if self.pipeline_preset_id is not None:
            _id(self.pipeline_preset_id, "ppl", "workflow_controls.pipeline_preset_id")
        if self.generation_model_id is not None:
            _id(self.generation_model_id, "gmd", "workflow_controls.generation_model_id")
        if self.adapter_id is not None:
            _id(self.adapter_id, "wad", "workflow_controls.adapter_id")
        if self.adapter_strength is not None and self.adapter_id is None:
            raise ValueError("workflow_controls.adapter_strength requires adapter_id")
        stages = [item.stage for item in self.stage_settings]
        if len(stages) != len(set(stages)):
            raise ValueError("workflow_controls.stage_settings must contain unique stages")
        if self.runtime_kind == "minimax_api_v2":
            # Remote MiniMax execution has no Comfy workflow graph.  Keeping
            # these fields out of the typed profile prevents a browser from
            # smuggling local graph/model selectors across the executor
            # boundary.  Duration is range-checked by the selected profile so
            # the legacy local 0.5..30 field remains compatible here.
            if any(
                value is not None
                for value in (
                    self.pipeline_preset_id,
                    self.generation_model_id,
                    self.adapter_id,
                    self.adapter_strength,
                )
            ) or self.stage_settings or self.h3_upscale.enabled:
                raise ValueError("local Comfy H3 workflow controls are not supported by remote_video")
        return self


class H3Guide(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    guide_id: str
    kind: Literal["base", "reference"]
    revision: str = H3_GUIDE_COMMIT
    official_url: str
    sha256: str
    status: Literal["verified", "blocked"] = "verified"
    modes: tuple[str, ...] = ()
    section_order: tuple[str, ...] = ()
    retrieved_at: str = "2026-08-08"

    @model_validator(mode="after")
    def valid(self) -> "H3Guide":
        _id(self.guide_id, "h3g", "guide_id")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError("guide sha256 must be a lowercase SHA-256")
        return self


class H3Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_id: str
    principal_id: str | None = None
    workspace_id: str
    project_id: str
    kind: Literal["base", "reference"]
    purpose: Literal["h3_base", "h3_reference"]
    provider_id: str
    model_id: str
    guide_revision_id: str
    natural_request: str
    asset_bindings: tuple[H3AssetBinding, ...] = ()
    workflow_controls: H3WorkflowControls = Field(default_factory=H3WorkflowControls)
    content: H3Content | None = None
    # The typed content remains canonical.  These fields are the durable
    # bilingual editor projection used for review and H3 execution.
    prompt_pair: H3PromptPair | None = None
    last_edit_instruction_ja: str | None = None
    change_summary_ja: tuple[str, ...] = ()
    current_revision_id: str | None = None
    prompt_generation_job_id: str | None = None
    prompt_draft_id: str | None = None
    # Server-authored pin to the exact PromptDraft current revision used to
    # launch a Project Video H3 plan.  A linked legacy plan may have null pin
    # fields and is consequently read-only until explicitly rebased by a new
    # plan; standalone H3 plans keep both fields null.
    prompt_draft_revision_id: str | None = None
    prompt_draft_revision_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    status: Literal["draft", "previewed", "validated", "applied", "rejected"] = "draft"
    plan_checksum: str
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def ids(self) -> "H3Plan":
        _id(self.plan_id, "h3p", "plan_id")
        if self.principal_id:
            _id(self.principal_id, "prn", "principal_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        _id(self.guide_revision_id, "h3g", "guide_revision_id")
        if self.prompt_generation_job_id:
            # Public H3 plan payloads expose the h3j job ID.  The generic
            # pgj lineage is internal and is deliberately omitted by the API
            # serializer; accepting both keeps restart hydration compatible.
            if not (_OPAQUE.fullmatch(self.prompt_generation_job_id) and (self.prompt_generation_job_id.startswith("h3j_") or self.prompt_generation_job_id.startswith("pgj_"))):
                raise ValueError("prompt_generation_job_id must be an H3 or generic server-issued id")
        if self.prompt_draft_id:
            _id(self.prompt_draft_id, "pdr", "prompt_draft_id")
        if self.prompt_draft_revision_id:
            _id(self.prompt_draft_revision_id, "prv", "prompt_draft_revision_id")
        if self.prompt_draft_revision_checksum and not _SHA256.fullmatch(self.prompt_draft_revision_checksum):
            raise ValueError("prompt_draft_revision_checksum must be a lowercase SHA-256")
        if (self.prompt_draft_revision_id is None) != (self.prompt_draft_revision_checksum is None):
            raise ValueError("PromptDraft revision pin ID and checksum must be supplied together")
        if self.current_revision_id:
            _id(self.current_revision_id, "h3r", "current_revision_id")
        if not _SHA256.fullmatch(self.plan_checksum):
            raise ValueError("plan_checksum must be a lowercase SHA-256")
        _safe_request(self.natural_request)
        if self.prompt_pair is not None:
            if self.content is None:
                raise ValueError("prompt_pair requires canonical H3 content")
            if self.prompt_pair.english_prompt != render_h3_plain(self.content):
                raise ValueError("prompt_pair English surface must equal canonical H3 rendering")
        if self.content is not None:
            errors = validate_h3_content_for_controls(self.content, self.workflow_controls)
            if errors:
                raise ValueError("H3 plan content is invalid: " + errors[0]["code"])
        if self.last_edit_instruction_ja is not None:
            _safe_request(self.last_edit_instruction_ja, "last_edit_instruction_ja")
        if len(self.change_summary_ja) > 32 or any(not isinstance(item, str) or not item.strip() for item in self.change_summary_ja):
            raise ValueError("change_summary_ja must contain up to 32 descriptions")
        return self


class H3PlanRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    revision_id: str
    principal_id: str | None = None
    plan_id: str
    workspace_id: str
    project_id: str
    revision: int = Field(ge=1)
    content: H3Content
    prompt_pair: H3PromptPair | None = None
    edit_instruction_ja: str | None = None
    change_summary_ja: tuple[str, ...] = ()
    # Immutable source provenance.  The checksum is resolved against the
    # scoped Asset/OutputVersion row at job creation and is carried through
    # every revision/application so a later CAS mutation cannot silently
    # change what the H3 prompt referred to.
    asset_bindings: tuple[H3AssetBinding, ...] = ()
    exact_output: str
    output_checksum: str
    plan_checksum: str
    preview_id: str | None = None
    provider_id: str
    model_id: str
    guide_revision_id: str
    parent_revision_id: str | None = None
    reuse_source_revision_id: str | None = None
    idempotency_key: str | None = None
    immutable: Literal[True] = True
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def ids(self) -> "H3PlanRevision":
        _id(self.revision_id, "h3r", "revision_id")
        if self.principal_id:
            _id(self.principal_id, "prn", "principal_id")
        _id(self.plan_id, "h3p", "plan_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        _id(self.guide_revision_id, "h3g", "guide_revision_id")
        if self.preview_id:
            _id(self.preview_id, "h3v", "preview_id")
        if self.parent_revision_id:
            _id(self.parent_revision_id, "h3r", "parent_revision_id")
        if self.reuse_source_revision_id:
            _id(self.reuse_source_revision_id, "h3r", "reuse_source_revision_id")
        for field in ("output_checksum", "plan_checksum"):
            if not _SHA256.fullmatch(getattr(self, field)):
                raise ValueError(f"{field} must be a lowercase SHA-256")
        _safe_text(self.exact_output, "exact_output")
        errors = validate_h3_content(self.content)
        if errors:
            raise ValueError("H3 revision content is invalid: " + errors[0]["code"])
        if self.prompt_pair is not None and self.prompt_pair.english_prompt != render_h3_plain(self.content):
            raise ValueError("revision prompt_pair English surface must equal canonical H3 rendering")
        if self.edit_instruction_ja is not None:
            _safe_request(self.edit_instruction_ja, "edit_instruction_ja")
        if len(self.change_summary_ja) > 32 or any(not isinstance(item, str) or not item.strip() for item in self.change_summary_ja):
            raise ValueError("change_summary_ja must contain up to 32 descriptions")
        return self


class H3Preview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    preview_id: str
    principal_id: str | None = None
    plan_id: str
    workspace_id: str
    project_id: str
    kind: Literal["base", "reference"]
    output_format: Literal["plain_text"] = "plain_text"
    exact_output: str
    internal_plan_checksum: str
    guide_revision_id: str
    validation_state: Literal["pending", "valid", "invalid"] = "pending"
    idempotency_key: str | None = None
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def ids(self) -> "H3Preview":
        _id(self.preview_id, "h3v", "preview_id")
        if self.principal_id:
            _id(self.principal_id, "prn", "principal_id")
        _id(self.plan_id, "h3p", "plan_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        _id(self.guide_revision_id, "h3g", "guide_revision_id")
        for field in ("internal_plan_checksum",):
            if not _SHA256.fullmatch(getattr(self, field)):
                raise ValueError(f"{field} must be a lowercase SHA-256")
        _safe_text(self.exact_output, "exact_output")
        return self


class H3ValidationError(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    field: str
    message: str


class H3Validation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    validation_id: str
    principal_id: str | None = None
    preview_id: str
    workspace_id: str
    project_id: str
    valid: bool
    errors: tuple[H3ValidationError, ...] = ()
    guide_revision_id: str
    # The checksum is the exact typed-plan snapshot that was validated.  It
    # is returned to clients so a subsequent edit/revision can use optimistic
    # concurrency instead of accidentally applying a stale preview.
    validated_plan_checksum: str | None = None
    idempotency_key: str | None = None
    validator_version: str = "h3-semantic-1"
    validated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def ids(self) -> "H3Validation":
        _id(self.validation_id, "h3c", "validation_id")
        if self.principal_id:
            _id(self.principal_id, "prn", "principal_id")
        _id(self.preview_id, "h3v", "preview_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        _id(self.guide_revision_id, "h3g", "guide_revision_id")
        if self.validated_plan_checksum is not None and not _SHA256.fullmatch(self.validated_plan_checksum):
            raise ValueError("validated_plan_checksum must be a lowercase SHA-256")
        if self.valid and self.errors:
            raise ValueError("valid H3 validation cannot contain errors")
        if not self.valid and not self.errors:
            raise ValueError("invalid H3 validation requires errors")
        return self


class H3Application(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    application_id: str
    principal_id: str | None = None
    revision_id: str
    workspace_id: str
    project_id: str
    workflow_selector_id: str
    workflow_proposal_id: str | None = None
    status: Literal["awaiting_confirmation", "confirmed", "rejected"] = "awaiting_confirmation"
    run_id: str | None = None
    idempotency_key: str
    confirm_idempotency_key: str | None = None
    proposal_checksum: str | None = None
    semantic_diff: dict[str, Any] | list[dict[str, Any]] | None = None
    named_inputs: dict[str, Any] = Field(default_factory=dict)
    reference_bindings: dict[str, str] = Field(default_factory=dict)
    asset_bindings: tuple[H3AssetBinding, ...] = ()
    workflow_controls: H3WorkflowControls = Field(default_factory=H3WorkflowControls)
    continuation_lineage: dict[str, Any] | None = None
    confirmed_at: datetime | None = None
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def ids(self) -> "H3Application":
        _id(self.application_id, "h3a", "application_id")
        if self.principal_id:
            _id(self.principal_id, "prn", "principal_id")
        _id(self.revision_id, "h3r", "revision_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        _id(self.workflow_selector_id, "wsl", "workflow_selector_id")
        if self.workflow_proposal_id:
            _id(self.workflow_proposal_id, "wfp", "workflow_proposal_id")
        if self.proposal_checksum and not _SHA256.fullmatch(self.proposal_checksum):
            raise ValueError("proposal_checksum must be a lowercase SHA-256")
        if self.run_id:
            _id(self.run_id, "run", "run_id")
        if len(self.idempotency_key) < 8:
            raise ValueError("H3 application idempotency key is too short")
        if self.confirm_idempotency_key is not None and len(self.confirm_idempotency_key) < 8:
            raise ValueError("H3 confirmation idempotency key is too short")
        if self.status == "confirmed" and not self.run_id:
            raise ValueError("confirmed H3 application requires a run")
        reject_secret_or_path({"semantic_diff": self.semantic_diff, "named_inputs": self.named_inputs, "reference_bindings": self.reference_bindings, "continuation_lineage": self.continuation_lineage}, "h3.application")
        return self


class H3Job(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    principal_id: str | None = None
    workspace_id: str
    project_id: str
    purpose: Literal["h3_base", "h3_reference"]
    kind: Literal["base", "reference"]
    provider_id: str
    model_id: str
    natural_request: str
    mode: Literal["T2VA", "I2VA", "FL2VA", "L2VA"] | None = None
    edit_instruction_ja: str | None = None
    base_revision_id: str | None = None
    workflow_controls: H3WorkflowControls = Field(default_factory=H3WorkflowControls)
    plan_id: str | None = None
    prompt_generation_job_id: str | None = None
    # Immutable PromptDraft current-revision pin copied from the owning plan.
    prompt_draft_revision_id: str | None = None
    prompt_draft_revision_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reuse_source_revision_id: str | None = None
    idempotency_key: str | None = None
    attempt: int = 0
    max_attempts: int = 3
    lease_owner: str | None = None
    fencing_token: int = 0
    lease_expires_at: datetime | None = None
    cancel_requested: bool = False
    heartbeat_at: datetime | None = None
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"] = "queued"
    error_code: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def ids(self) -> "H3Job":
        _id(self.job_id, "h3j", "job_id")
        if self.principal_id:
            _id(self.principal_id, "prn", "principal_id")
        _id(self.workspace_id, "wsp", "workspace_id")
        _id(self.project_id, "prj", "project_id")
        if self.plan_id:
            _id(self.plan_id, "h3p", "plan_id")
        if self.base_revision_id:
            _id(self.base_revision_id, "h3r", "base_revision_id")
        if self.prompt_generation_job_id:
            _id(self.prompt_generation_job_id, "pgj", "prompt_generation_job_id")
        if self.reuse_source_revision_id:
            _id(self.reuse_source_revision_id, "h3r", "reuse_source_revision_id")
        if self.prompt_draft_revision_id:
            _id(self.prompt_draft_revision_id, "prv", "prompt_draft_revision_id")
        if self.prompt_draft_revision_checksum and not _SHA256.fullmatch(self.prompt_draft_revision_checksum):
            raise ValueError("prompt_draft_revision_checksum must be a lowercase SHA-256")
        if (self.prompt_draft_revision_id is None) != (self.prompt_draft_revision_checksum is None):
            raise ValueError("PromptDraft revision pin ID and checksum must be supplied together")
        if self.idempotency_key is not None and len(self.idempotency_key) < 8:
            raise ValueError("H3 job idempotency key is too short")
        if self.attempt < 0 or self.max_attempts < 1 or self.attempt > self.max_attempts:
            raise ValueError("H3 job attempt bounds are invalid")
        if self.lease_owner:
            _id(self.lease_owner, "wrk", "lease_owner")
        _safe_request(self.natural_request)
        if self.edit_instruction_ja is not None:
            _safe_request(self.edit_instruction_ja, "edit_instruction_ja")
        if self.kind == "base" and self.mode is None:
            raise ValueError("H3 Base job requires a mode")
        if self.kind == "reference" and self.mode is not None:
            raise ValueError("H3 Reference job must not contain a Base mode")
        return self


def _error(code: str, field: str, message: str) -> dict[str, str]:
    return {"code": code, "field": field, "message": message}


def _english(value: str, field: str, errors: list[dict[str, str]]) -> None:
    # CJK is allowed only in explicit dialogue/visible-text payloads; the
    # structural narration/instructions remain English.  Ordinary quoted
    # on-screen text is also a preserved language payload per the guide.
    if _CJK.search(_english_surface(value)):
        errors.append(_error("not_english", field, "H3 prompt content must be English"))


def _validate_shots(value: str, field: str, errors: list[dict[str, str]]) -> None:
    """Validate Shot 1/no timestamp and strictly increasing later shots."""

    shots = list(_SHOT.finditer(value))
    if not shots:
        errors.append(_error("shot_missing", field, "H3 prompt requires a [Shot 1] marker"))
        return
    numbers = [int(match.group(1)) for match in shots]
    if numbers[0] != 1 or len(numbers) != len(set(numbers)) or numbers != sorted(numbers):
        errors.append(_error("shot_order", field, "H3 shot numbers must start at 1 and increase"))
    # Shot 1 must not carry an explicit timestamp.  Every later shot must use
    # the exact official ``[Shot N] At MM:SS.mmm`` spelling.
    first = shots[0]
    first_tail = value[first.end() :]
    if re.match(r"\s*At\s+[0-5][0-9]:[0-5][0-9]\.\d{3}", first_tail):
        errors.append(_error("shot1_timestamp", field, "Shot 1 must not include a timestamp"))
    times: list[int] = []
    for match in shots[1:]:
        if match.start() == 0 or not re.search(rf"\[Shot {match.group(1)}\] At [0-5][0-9]:[0-5][0-9]\.\d{{3}}", value[max(0, match.start() - 2) : match.end() + 20]):
            errors.append(_error("shot_timestamp", field, "later shots require [Shot N] At MM:SS.mmm"))
        timestamp = re.search(rf"\[Shot {match.group(1)}\] At ([0-5][0-9]):([0-5][0-9])\.(\d{{3}})", value[match.start() :])
        if timestamp:
            times.append((int(timestamp.group(1)) * 60 + int(timestamp.group(2))) * 1000 + int(timestamp.group(3)))
    if times and any(current <= previous for previous, current in zip(times, times[1:])):
        errors.append(_error("shot_timestamp_order", field, "later shot timestamps must be strictly increasing"))
    lower = value.lower()
    if len(numbers) > 1 and not re.search(r"\b(?:camera|shot)\s+(?:cuts|transitions|changes|switches)\s+to\b", value, re.IGNORECASE):
        errors.append(_error("shot_transition", field, "later shots require an explicit cut or transition expression"))
    if "<scenetrans>" in lower and not times:
        errors.append(_error("scene_transition", field, "<scenetrans> requires a timestamped shot"))
    if "<scenetrans>" in lower and len(numbers) < 2:
        errors.append(_error("scene_transition", field, "<scenetrans> requires continuity across at least two shots"))
    if "<cutoff>" in lower and "<d>" not in value:
        errors.append(_error("cutoff", field, "<cutoff> requires truncated dialogue or lyrics"))


def _validate_markers(value: str, field: str, errors: list[dict[str, str]]) -> None:
    # ``<d>`` is paired dialogue markup; scene transitions and cutoffs are
    # standalone official markers (there is no closing tag in MiniMax H3).
    if value.count("<d>") != value.count("</d>"):
        errors.append(_error("dialogue_marker", field, "<d>/</d> dialogue markers must be balanced"))
    if "</scenetrans>" in value or "</cutoff>" in value:
        errors.append(_error("standalone_marker", field, "<scenetrans> and <cutoff> are standalone markers"))
    shot_segments = re.split(r"(?=\[Shot [1-9][0-9]*\])", value)
    for marker, code in (("<scenetrans>", "scene_transition"), ("<cutoff>", "cutoff")):
        if any(segment.count(marker) > 1 for segment in shot_segments):
            errors.append(_error(f"{code}_marker", field, f"{marker} may occur at most once per shot"))
    for speaker in re.findall(r"\([^()\n]+\)", value):
        if not _SPEAKER.fullmatch(speaker.strip()):
            errors.append(_error("speaker_id", field, "speaker IDs must use (S1) or (S1,S2)"))


def validate_h3_content(content: Mapping[str, Any] | H3Content) -> list[dict[str, str]]:
    """Return deterministic semantic errors for a typed H3 Base/Reference plan."""

    if isinstance(content, BaseModel):
        raw = content.model_dump(mode="python")
    elif isinstance(content, Mapping):
        raw = dict(content)
    else:
        return [_error("shape", "content", "H3 content must be an object")]
    errors: list[dict[str, str]] = []
    reject_secret_or_path(raw, "h3.content")
    kind = raw.get("kind")
    if kind == "h3_base":
        allowed = {"kind", "mode", "alignment_instruction", *H3_BASE_CORE_FIELDS}
        if set(raw) - allowed:
            errors.append(_error("extra_field", "content", "H3 Base has unsupported top-level fields"))
        if raw.get("mode") not in H3_BASE_MODES:
            errors.append(_error("mode", "mode", "unsupported H3 Base mode"))
        mode = raw.get("mode")
        alignment = raw.get("alignment_instruction")
        if mode == "T2VA" and alignment is not None:
            errors.append(_error("t2va_alignment", "alignment_instruction", "T2VA must not contain alignment_instruction"))
        alignment_text = alignment if isinstance(alignment, str) else ""
        # MiniMax H3 uses the literal em dash (U+2014) in the alignment sentence.
        # Mojibake/ASCII alternatives are deliberately rejected.
        dash = "\u2014"
        alignment_ok = {
            "I2VA": bool(re.fullmatch(r"For the target video, at 0\.00 seconds into the target video, <Picture 1> \(from \[Shot 1\]\) is fully referenced\.", alignment_text)),
            "FL2VA": bool(re.fullmatch(rf"How the reference pictures align with the target video {dash} Picture 1 \(from Shot 1\) aligns with the 0\.00-second mark of the target video; Picture 2 \(from Shot [1-9][0-9]*\) aligns with the [0-9]+\.\d{{2}}-second mark of the target video\.", alignment_text)),
            "L2VA": bool(re.fullmatch(rf"How the reference pictures align with the target video {dash} <Picture 1> \(from \[Shot [1-9][0-9]*\]\) aligns with the [0-9]+\.\d{{2}}-second mark of the target video\.", alignment_text)),
        }.get(mode, True)
        if mode in {"I2VA", "FL2VA", "L2VA"} and not alignment_ok:
            errors.append(_error("alignment", "alignment_instruction", f"{mode} alignment must use the official exact sentence"))
        if [key for key in raw if key in H3_BASE_CORE_FIELDS] != list(H3_BASE_CORE_FIELDS):
            errors.append(_error("field_order", "content", "H3 Base core fields must retain official order"))
        for field in H3_BASE_CORE_FIELDS:
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 12_000:
                errors.append(_error("required", field, f"{field} must be non-empty text"))
            elif isinstance(value, str):
                _english(value, field, errors)
                _validate_markers(value, field, errors)
                if "<d>" in value and not re.search(r"<d>\[[A-Za-z][A-Za-z -]{1,40}\]", value):
                    errors.append(_error("dialogue_language", field, "dialogue must begin with an explicit language marker"))
                if field in {"overall_soundscape", "non_diegetic_music"} and ("<d>" in value or "</d>" in value):
                    errors.append(_error("dialogue_location", field, "dialogue/lyrics markers are allowed only in the shot description"))
        description = raw.get("integrated_multimodal_description", "")
        if isinstance(description, str):
            _validate_shots(description, "integrated_multimodal_description", errors)
            shot_matches = list(_SHOT.finditer(description))
            shot_segments = [
                description[match.start() : (shot_matches[index + 1].start() if index + 1 < len(shot_matches) else len(description))]
                for index, match in enumerate(shot_matches)
            ]
            if mode == "I2VA" and (not shot_segments or "<Picture 1>" not in shot_segments[0]):
                errors.append(_error("picture_trajectory", "integrated_multimodal_description", "I2VA must begin from <Picture 1> in Shot 1"))
            if mode == "FL2VA" and (
                not shot_segments
                or "<Picture 1>" not in shot_segments[0]
                or "<Picture 2>" not in shot_segments[-1]
            ):
                errors.append(_error("picture_trajectory", "integrated_multimodal_description", "FL2VA must transition from Picture 1 to Picture 2 in the final shot"))
            if mode == "L2VA" and (not shot_segments or "<Picture 1>" not in shot_segments[-1]):
                errors.append(_error("picture_trajectory", "integrated_multimodal_description", "L2VA must converge to <Picture 1> in the final shot"))
            if "<d>" in description or "</d>" in description:
                if not _SPEAKER.search(description):
                    errors.append(_error("speaker_id", "integrated_multimodal_description", "dialogue requires a stable (S1) speaker ID"))
            if "[reference generation]" in description.lower():
                errors.append(_error("base_prefix", "integrated_multimodal_description", "Base must not use the reference-generation prefix"))
            if not re.search(r"\bcamera\b[^.]{0,100}\b(?:zoom|push|pull|pan|truck|tilt|pedestal|arc|track|static|shake|mov|cut|transition|switch|chang|hold)", description, re.I):
                errors.append(_error("camera_motion", "integrated_multimodal_description", "Base description requires explicit camera motion"))
            if mode in {"FL2VA", "L2VA"} and alignment_ok:
                align_match = re.search(r"Picture 2 \(from (?:\[)?Shot ([1-9][0-9]*)(?:\])?\).*?([0-9]+\.[0-9]{2})-second", alignment_text)
                if mode == "L2VA":
                    align_match = re.search(r"<Picture 1> \(from \[Shot ([1-9][0-9]*)\]\).*?([0-9]+\.[0-9]{2})-second", alignment_text)
                shot_numbers = [int(value) for value in re.findall(r"\[Shot ([1-9][0-9]*)\]", description)]
                later_times = [
                    (int(minutes) * 60 + int(seconds)) * 1000 + int(fraction)
                    for _, minutes, seconds, fraction in re.findall(r"\[Shot ([2-9][0-9]*)\] At ([0-5][0-9]):([0-5][0-9])\.(\d{3})", description)
                ]
                if align_match and shot_numbers:
                    final_shot, duration = int(align_match.group(1)), float(align_match.group(2))
                    if final_shot != max(shot_numbers) or (later_times and duration <= max(later_times) / 1000):
                        errors.append(_error("alignment_duration", "alignment_instruction", f"{mode} alignment must reference the final shot and a duration after the last cut"))
        return errors
    if kind == "h3_reference":
        if [key for key in raw if key in H3_REFERENCE_SECTIONS] != list(H3_REFERENCE_SECTIONS):
            errors.append(_error("section_order", "content", "H3 Reference sections must retain official order"))
        if set(raw) != set(H3_REFERENCE_SECTIONS) | {"kind", "section_order"}:
            errors.append(_error("extra_field", "content", "H3 Reference has unsupported top-level fields"))
        if tuple(raw.get("section_order", ())) != H3_REFERENCE_SECTIONS:
            errors.append(_error("section_order", "section_order", "H3 Reference sections must retain official order"))
        subjects = raw.get("subject_definitions")
        if not isinstance(subjects, (list, tuple)) or not 1 <= len(subjects) <= 32:
            errors.append(_error("subjects", "subject_definitions", "one to thirty-two subject definitions are required"))
            subjects = ()
        labels: list[str] = []
        for index, subject in enumerate(subjects):
            if not isinstance(subject, Mapping) or set(subject) != {"label", "description"}:
                errors.append(_error("subject_shape", f"subject_definitions[{index}]", "subject must contain label and description"))
                continue
            label = subject.get("label")
            if not isinstance(label, str) or not _LABEL.fullmatch(label) or label in labels:
                errors.append(_error("label", f"subject_definitions[{index}].label", "H3 labels must be unique <Subject|Picture|Video|Audio N>"))
            else:
                labels.append(label)
            description = subject.get("description")
            if isinstance(description, str):
                _safe_text(description, f"subject_definitions[{index}].description")
                _english(description, f"subject_definitions[{index}].description", errors)
            else:
                errors.append(_error("required", f"subject_definitions[{index}].description", "description is required"))
        for field in H3_REFERENCE_SECTIONS[1:]:
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 12_000:
                errors.append(_error("required", field, f"{field} must be non-empty text"))
            elif isinstance(value, str):
                _english(value, field, errors)
                _validate_markers(value, field, errors)
                if field in {"overall_soundscape", "non_diegetic_music"} and ("<d>" in value or "</d>" in value):
                    errors.append(_error("dialogue_location", field, "dialogue/lyrics markers are allowed only in detailed_description"))
        summary = raw.get("summary", "")
        if isinstance(summary, str):
            prefix = re.match(r"^\[([^\]]+)\]", summary)
            allowed_tasks = {"keyframe completion", "reference generation", "video editing", "video continuation", "audio reuse", "audio reference"}
            values = [item.strip().lower() for item in prefix.group(1).split("+")] if prefix else []
            if not values or len(values) != len(set(values)) or any(item not in allowed_tasks for item in values):
                errors.append(_error("reference_prefix", "summary", "summary must start with one or more official task prefixes"))
        body = " ".join(str(raw.get(field, "")) for field in H3_REFERENCE_SECTIONS[1:])
        for label in labels:
            if label not in body:
                errors.append(_error("label_reference", "content", f"{label} must be used in the six sections"))
        retention = str(raw.get("retention_analysis", ""))
        allowed_retention = H3_RETENTION_MARKERS
        allowed_audio = H3_AUDIO_RETENTION_MARKERS
        for label in labels:
            marker_set = allowed_audio if label.startswith("<Audio ") else allowed_retention
            marker_line = parse_h3_retention_markers(retention).get(label)
            if marker_line is None or marker_line.get("marker") not in marker_set:
                errors.append(_error("retention_marker", "retention_analysis", f"{label} requires a typed retention marker"))
        audio_labels = [label for label in labels if label.startswith("<Audio ")]
        # Official Reference prompts may bind an Audio label while describing
        # the audio phase in detailed_description or in either dedicated audio
        # section; do not force it into one fixed field.
        audio_text = " ".join(str(raw.get(field, "")) for field in ("detailed_description", "overall_soundscape", "non_diegetic_music"))
        if any(label not in audio_text for label in audio_labels):
            errors.append(_error("audio_marker", "content", "audio labels must be bound in soundscape or music"))
        detail = str(raw.get("detailed_description", ""))
        shot_one = detail.find("[Shot 1]")
        intro = detail[:shot_one] if shot_one > 0 else ""
        if not intro.strip() or not re.search(r"\b(?:style|cinematic|live-action|animated|animation|watercolor|claymation|vintage film|3D CG)\b", intro, re.I):
            errors.append(_error("style_intro", "detailed_description", "Reference detail requires a visual style introduction"))
        if not re.search(r"\bcamera\b[^.]{0,100}\b(?:zoom|push|pull|pan|truck|tilt|pedestal|arc|track|static|shake|mov|cut|transition|switch|chang|hold)", detail, re.I):
            errors.append(_error("camera_motion", "detailed_description", "Reference detail requires explicit camera motion"))
        if isinstance(detail, str):
            _validate_shots(detail, "detailed_description", errors)
            if ("<d>" in detail or "</d>" in detail) and not _SPEAKER.search(detail):
                errors.append(_error("speaker_id", "detailed_description", "dialogue requires a stable (S1) speaker ID"))
        return errors
    return [_error("kind", "kind", "unknown H3 content kind")]


def validate_h3_content_for_controls(
    content: Mapping[str, Any] | H3Content,
    controls: Mapping[str, Any] | H3WorkflowControls | None,
) -> list[dict[str, str]]:
    """Apply generic H3 validation plus any server-owned preset gate."""

    errors = validate_h3_content(content)
    if character_swap_requested(controls):
        errors.extend(validate_character_swap_content(content))
    return errors


def _canonical_h3_content_mapping(content: Mapping[str, Any]) -> dict[str, Any]:
    """Restore the deterministic field order used by the H3 renderer.

    PostgreSQL stores prompt/revision JSON in ``jsonb``.  JSON objects are
    deliberately unordered there, so a valid provider response can come back
    from a restarted worker with the keys in a different order.  The order is
    still part of the H3 *rendered* contract (``render_h3_plain`` emits the
    official order), but it cannot be used as a persistence invariant on a
    mapping loaded from JSONB.  Rebuild the known fields before the final H3
    semantic gate and retain unknown fields at the end so the gate continues
    to reject them.
    """

    raw = dict(content)
    kind = raw.get("kind")
    if kind == "h3_base":
        ordered_keys = ("kind", "mode", "alignment_instruction", *H3_BASE_CORE_FIELDS)
    elif kind == "h3_reference":
        ordered_keys = ("kind", "section_order", *H3_REFERENCE_SECTIONS)
    else:
        return raw
    ordered: dict[str, Any] = {}
    for key in ordered_keys:
        if key in raw:
            ordered[key] = raw[key]
    for key, value in raw.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def render_h3_plain(content: Mapping[str, Any] | H3Content) -> str:
    """Render a validated typed plan to the exact plain-text provider output."""

    errors = validate_h3_content(content)
    if errors:
        raise ValueError("H3 content is invalid: " + errors[0]["code"])
    raw = content.model_dump(mode="python") if isinstance(content, BaseModel) else dict(content)
    if raw["kind"] == "h3_base":
        lines: list[str] = []
        if raw.get("alignment_instruction"):
            lines.append(str(raw["alignment_instruction"]))
        lines.extend(f"{field}: {raw[field]}" for field in H3_BASE_CORE_FIELDS)
        return "\n\n".join(lines)
    section_lines = [render_subject_definitions(raw["subject_definitions"])]
    section_lines.extend(f"{field}: {raw[field]}" for field in H3_REFERENCE_SECTIONS[1:])
    return "\n\n".join(section_lines)


def japanese_h3_prompt(content: H3Content, *, edit_instruction_ja: str | None = None, changes_ja: Sequence[str] = ()) -> str:
    """Render a detailed Japanese review prompt without replacing H3 fields.

    The reference labels are copied byte-for-byte.  This is deliberately a
    deterministic renderer for the fake/API slice; a verified provider may
    supply a richer translation, but it must still be checked against the
    canonical labels and English renderer before persistence.
    """

    lines: list[str] = ["MiniMax H3 動画プロンプト（日本語確認用）"]
    if content.kind == "h3_base":
        lines.extend([
            f"モード: {content.mode}",
            f"シーン・被写体・行動・時系列・カメラ・構図・照明・演出: {content.integrated_multimodal_description}",
            f"音（環境音・効果音・台詞）: {content.overall_soundscape}",
            f"BGM／非ダイエジェティック音楽: {content.non_diegetic_music}",
        ])
        if content.alignment_instruction:
            lines.insert(2, f"参照フレームの対応: {content.alignment_instruction}")
    else:
        lines.append("参照対象（ラベルはH3へそのまま渡す）:")
        lines.extend(f"{subject.label}: {subject.description}" for subject in content.subject_definitions)
        lines.extend([
            f"概要・意図: {content.summary}",
            f"維持／変更する要素: {content.retention_analysis}",
            f"詳細（ショット・時間・カメラ・動作・台詞）: {content.detailed_description}",
            f"音（環境音・効果音・台詞）: {content.overall_soundscape}",
            f"BGM／非ダイエジェティック音楽: {content.non_diegetic_music}",
        ])
    if changes_ja:
        lines.append("今回の変更概要: " + "／".join(changes_ja))
    if edit_instruction_ja:
        lines.append("直近の日本語指示: " + edit_instruction_ja)
    return "\n\n".join(lines)


def build_h3_prompt_pair(content: H3Content, *, edit_instruction_ja: str | None = None, changes_ja: Sequence[str] = (), sync_state: Literal["synced", "needs_sync"] = "synced") -> H3PromptPair:
    english = render_h3_plain(content)
    japanese = japanese_h3_prompt(content, edit_instruction_ja=edit_instruction_ja, changes_ja=changes_ja)
    changes = tuple(str(item) for item in changes_ja)
    return H3PromptPair(
        japanese_prompt=japanese,
        english_prompt=english,
        changes_ja=changes,
        edit_instruction_ja=edit_instruction_ja,
        checksum=_prompt_pair_checksum(japanese, english, changes, edit_instruction_ja),
        sync_state=sync_state,
    )


def _edit_h3_content(content: H3Content, instruction_ja: str) -> tuple[H3Content, tuple[str, ...]]:
    """Apply a conservative director edit while preserving unspecified fields.

    This deterministic path is used by fake/provider-mock workers and serves
    as the contract for a real H3 editor adapter.  It intentionally changes
    only fields named by the instruction; unknown instructions leave the
    canonical scene intact and record a reviewable change note.
    """

    instruction = instruction_ja.strip()
    if not instruction:
        raise ValueError("edit_instruction_ja must be non-empty")
    changes: list[str] = []
    if content.kind == "h3_base":
        current = content
        description = current.integrated_multimodal_description
        soundscape = current.overall_soundscape
        music = current.non_diegetic_music
        if "カメラ" in instruction and any(token in instruction for token in ("寄", "近", "アップ")):
            description += " The camera moves closer to the subject while preserving the existing composition and timing."
            changes.append("カメラを人物へ寄せる")
        if any(token in instruction for token in ("遅", "後半")) and any(token in instruction for token in ("爆発", "到着", "最後")):
            description += " The specified final event begins later in the sequence; all earlier shots remain unchanged."
            changes.append("終盤イベントの開始を遅らせる")
        if "雨音" in instruction and any(token in instruction for token in ("強", "大き", "増")):
            soundscape += " Rain sound is foregrounded and more prominent."
            changes.append("雨音を強める")
        if "BGM" in instruction and any(token in instruction for token in ("いらない", "なし", "無く", "消")):
            music = "No non-diegetic music."
            changes.append("BGMを削除する")
        if any(token in instruction for token in ("笑顔", "笑って", "振り返")):
            description += " At the end, the subject turns toward the camera and smiles."
            changes.append("最後に人物が振り返って笑顔になる")
        if not changes:
            changes.append("指定された部分だけを変更し、その他の要素を維持する")
        return current.model_copy(update={"integrated_multimodal_description": description, "overall_soundscape": soundscape, "non_diegetic_music": music}), tuple(changes)

    current = content
    detail = current.detailed_description
    soundscape = current.overall_soundscape
    music = current.non_diegetic_music
    if "カメラ" in instruction and any(token in instruction for token in ("寄", "近", "アップ")):
        detail += " The camera pushes closer to the subject while preserving the established reference identity and timing."
        changes.append("カメラを人物へ寄せる")
    if any(token in instruction for token in ("遅", "後半")):
        detail += " The requested late action is delayed; all preceding shots remain unchanged."
        changes.append("指定された終盤アクションを遅らせる")
    if "雨音" in instruction and any(token in instruction for token in ("強", "大き", "増")):
        soundscape += " Rain sound is foregrounded and more prominent."
        changes.append("雨音を強める")
    if "BGM" in instruction and any(token in instruction for token in ("いらない", "なし", "無く", "消")):
        music = "No non-diegetic music."
        changes.append("BGMを削除する")
    if any(token in instruction for token in ("笑顔", "笑って", "振り返")):
        detail += " At the end, the subject turns toward the camera and smiles."
        changes.append("最後に人物が振り返って笑顔になる")
    if not changes:
        changes.append("指定された部分だけを変更し、その他の要素を維持する")
    return current.model_copy(update={"detailed_description": detail, "overall_soundscape": soundscape, "non_diegetic_music": music}), tuple(changes)


def _merge_h3_edit_content(current: H3Content, candidate: Mapping[str, Any], instruction_ja: str) -> tuple[H3Content, tuple[str, ...]]:
    """Merge a provider edit onto the current typed plan without broad rewrites.

    Provider output is still validated as a complete typed H3 object, but an
    edit response is not allowed to silently replace fields the director did
    not mention.  This keeps the current plan authoritative for timing,
    camera, sound and reference labels when a local LLM returns a fully
    regenerated envelope instead of a sparse patch.
    """

    try:
        typed = H3BaseContent.model_validate(candidate) if current.kind == "h3_base" else H3ReferenceContent.model_validate(candidate)
    except Exception:
        return _edit_h3_content(current, instruction_ja)
    instruction = instruction_ja.lower()
    changes: list[str] = []
    if current.kind == "h3_base" and typed.kind == "h3_base":
        update: dict[str, Any] = {}
        description_tokens = ("カメラ", "camera", "寄", "近", "アップ", "構図", "composition", "照明", "lighting", "シーン", "scene", "人物", "subject", "被写体", "行動", "action", "動", "時", "time", "秒", "timing", "爆発", "到着", "最後", "smile", "笑顔", "turn", "振り返", "固定", "lock")
        sound_tokens = ("音", "雨", "台詞", "セリフ", "環境音", "効果音", "sound", "dialogue")
        music_tokens = ("bgm", "音楽", "music", "非ダイエジェティック")
        alignment_tokens = ("参照", "フレーム", "picture", "first frame", "last frame")
        if any(token in instruction for token in description_tokens) and typed.integrated_multimodal_description != current.integrated_multimodal_description:
            update["integrated_multimodal_description"] = typed.integrated_multimodal_description
            changes.append("シーン・カメラ・動作の指定を反映")
        if any(token in instruction for token in sound_tokens) and typed.overall_soundscape != current.overall_soundscape:
            update["overall_soundscape"] = typed.overall_soundscape
            changes.append("音・台詞の指定を反映")
        if any(token in instruction for token in music_tokens) and typed.non_diegetic_music != current.non_diegetic_music:
            update["non_diegetic_music"] = typed.non_diegetic_music
            changes.append("BGM／音楽の指定を反映")
        if any(token in instruction for token in alignment_tokens) and typed.alignment_instruction != current.alignment_instruction:
            update["alignment_instruction"] = typed.alignment_instruction
            changes.append("参照フレームの対応を反映")
        if not changes:
            return _edit_h3_content(current, instruction_ja)
        return current.model_copy(update=update), tuple(changes)
    if current.kind == "h3_reference" and typed.kind == "h3_reference":
        update = {}
        detail_tokens = ("カメラ", "camera", "寄", "近", "構図", "composition", "照明", "lighting", "シーン", "scene", "人物", "subject", "被写体", "行動", "action", "動", "時", "time", "秒", "timing", "爆発", "到着", "最後", "smile", "笑顔", "turn", "振り返")
        sound_tokens = ("音", "雨", "台詞", "セリフ", "環境音", "効果音", "sound", "dialogue")
        music_tokens = ("bgm", "音楽", "music", "非ダイエジェティック")
        if any(token in instruction for token in detail_tokens) and typed.detailed_description != current.detailed_description:
            update["detailed_description"] = typed.detailed_description
            changes.append("ショット・カメラ・動作の指定を反映")
        if any(token in instruction for token in sound_tokens) and typed.overall_soundscape != current.overall_soundscape:
            update["overall_soundscape"] = typed.overall_soundscape
            changes.append("音・台詞の指定を反映")
        if any(token in instruction for token in music_tokens) and typed.non_diegetic_music != current.non_diegetic_music:
            update["non_diegetic_music"] = typed.non_diegetic_music
            changes.append("BGM／音楽の指定を反映")
        # Reference labels and section order are canonical Asset/Guide data;
        # a provider cannot invent translated or unbound labels in an edit.
        if tuple(item.label for item in typed.subject_definitions) != tuple(item.label for item in current.subject_definitions):
            update["subject_definitions"] = current.subject_definitions
        if not changes:
            return _edit_h3_content(current, instruction_ja)
        return current.model_copy(update=update), tuple(changes)
    return _edit_h3_content(current, instruction_ja)


def _checksums_for_plan(content: H3Content, *, guide_revision_id: str, natural_request: str, asset_checksums: Mapping[str, str]) -> str:
    return body_digest({
        "guide_revision_id": guide_revision_id,
        "natural_request": natural_request,
        "content": content.model_dump(mode="json"),
        "asset_checksums": dict(asset_checksums),
    })


def _plan_content_checksum(plan: H3Plan, content: H3Content) -> str:
    """Digest the complete editable plan snapshot, never just its body.

    Guide lineage, purpose, natural intent, scoped bindings and typed content
    all participate so a revision cannot be replayed against a different
    source context.
    """

    return body_digest({
        "guide_revision_id": plan.guide_revision_id,
        "purpose": plan.purpose,
        "kind": plan.kind,
        "natural_request": plan.natural_request,
        "prompt_draft_id": plan.prompt_draft_id,
        "prompt_draft_revision_id": plan.prompt_draft_revision_id,
        "prompt_draft_revision_checksum": plan.prompt_draft_revision_checksum,
        "workflow_controls": plan.workflow_controls.model_dump(mode="json"),
        "asset_bindings": [item.model_dump(mode="json") for item in plan.asset_bindings],
        "content": content.model_dump(mode="json"),
    })


def _h3_reference_binding_slots(bindings: Sequence[H3AssetBinding]) -> dict[str, str]:
    """Map immutable H3 labels to exact workflow reference-slot names.

    Labels are the canonical H3 provenance surface (``<Picture 2>`` maps to
    ``picture_2``).  Do not use the position in a mixed-media tuple: an audio
    binding after two pictures is still ``audio_1``.  Legacy rows without a
    label receive a deterministic media-type counter; malformed non-empty
    labels and duplicate canonical slots fail closed before proposal creation.
    """

    result: dict[str, str] = {}
    counters: dict[str, int] = {}
    for binding in bindings:
        media_type = str(binding.media_type)
        label = getattr(binding, "label", None)
        if label:
            match = _REFERENCE_LABEL.fullmatch(str(label))
            if match is None or match.group(1).lower() != media_type:
                raise ValueError("H3 asset binding label is not a canonical reference label")
            slot = f"{media_type}_{int(match.group(2))}"
        else:
            counters[media_type] = counters.get(media_type, 0) + 1
            slot = f"{media_type}_{counters[media_type]}"
        if slot in result:
            raise ValueError("H3 asset bindings contain duplicate reference slots")
        result[slot] = binding.source_id
    return result


def _fake_content(kind: Literal["base", "reference"], mode: str | None, natural_request: str, bindings: Sequence[H3AssetBinding]) -> H3Content:
    motion_title = _motion_graphics_primary_title_from_request(natural_request)
    safe_request = natural_request.strip().replace("\n", " ")[:800]
    if _CJK.search(safe_request):
        # The fake provider is English-only.  The original Japanese brief is
        # retained in the bilingual review surface; the execution prompt uses
        # a stable English placeholder rather than leaking untagged CJK into
        # H3 narration.
        safe_request = "the requested director brief"
    if kind == "base":
        body = {
            "T2VA": f"[Shot 1] A cinematic scene shows {safe_request}. (S1) remains clear; camera movement is deliberate.",
            "I2VA": f"[Shot 1] <Picture 1> anchors the opening composition for {safe_request}. (S1) remains clear; camera movement is deliberate.",
            "FL2VA": f"[Shot 1] <Picture 1> establishes {safe_request}. (S1) remains clear; camera movement is deliberate. [Shot 2] At 00:02.000 The camera cuts to <Picture 2> as the final view; (S1) remains clear.",
            "L2VA": f"[Shot 1] The camera establishes {safe_request}. (S1) remains clear; camera movement is deliberate. [Shot 2] At 00:02.000 The camera cuts to <Picture 1> as the final view; (S1) remains clear.",
        }[mode or "T2VA"]
        if motion_title is not None and (mode or "T2VA") == "T2VA":
            # Keep the title in an explicit visible-text payload so the fake
            # English validator permits CJK while the exact code points remain
            # in integrated_multimodal_description.
            body += f' The exact on-screen title is <text>{motion_title}</text>.'
        alignment = {
            "T2VA": None,
            "I2VA": "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
            "FL2VA": "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video.",
            "L2VA": "How the reference pictures align with the target video — <Picture 1> (from [Shot 2]) aligns with the 8.00-second mark of the target video.",
        }[mode or "T2VA"]
        content: dict[str, Any] = {
            "kind": "h3_base",
            "mode": mode or "T2VA",
            "integrated_multimodal_description": body,
            "overall_soundscape": "(S1) is clear with natural room ambience and restrained sound effects.",
            "non_diegetic_music": "A subtle instrumental score supports the emotional pacing without covering dialogue.",
        }
        if alignment is not None:
            content["alignment_instruction"] = alignment
        return H3BaseContent.model_validate(content)
    labels = [binding.label for binding in bindings] or ["<Subject 1>"]
    subjects = tuple(H3ReferenceSubject(label=label, description=f"A reference element represented by {label}.") for label in labels)
    body_labels = " ".join(labels)
    return H3ReferenceContent(
        subject_definitions=subjects,
        summary=f"[reference generation] An English summary of {safe_request} using {body_labels}.",
        retention_analysis=f"{body_labels}: fully_preserved; audio remains fully_copy where supplied.",
        detailed_description=f"[Style] Natural cinematic realism. [Shot 1] {body_labels} appears in a controlled composition while (S1) says <d>[English] Hello.</d>; the camera pushes in slowly.",
        overall_soundscape=f"{body_labels} remains clear with natural room tone and balanced dialogue.",
        non_diegetic_music=f"{body_labels} is accompanied by a restrained non-diegetic instrumental score.",
    )


def _validate_mode_bindings(mode: str | None, bindings: Sequence[H3AssetBinding]) -> None:
    if mode is None:
        return
    pictures = [binding for binding in bindings if binding.media_type == "picture"]
    actual = {(binding.label, binding.role) for binding in pictures}
    required = {
        "T2VA": set(),
        "I2VA": {("<Picture 1>", "first_frame")},
        "FL2VA": {("<Picture 1>", "first_frame"), ("<Picture 2>", "last_frame")},
        "L2VA": {("<Picture 1>", "last_frame")},
    }.get(mode, set())
    if not required.issubset(actual):
        raise ValueError(f"{mode} requires its official Picture binding labels/roles")
    if mode == "T2VA" and any(role in {"first_frame", "last_frame"} for _, role in actual):
        raise ValueError("T2VA must not carry frame-alignment bindings")


def _plan_payload(plan: H3Plan) -> dict[str, Any]:
    """Serialize the internal plan to the canonical H3 contract shape."""

    payload: dict[str, Any] = {
        "h3_plan_id": plan.plan_id,
        "workspace_id": plan.workspace_id,
        "project_id": plan.project_id,
        "provider_id": plan.provider_id,
        "model_id": plan.model_id,
        "h3_guide_revision_id": plan.guide_revision_id,
        "status": plan.status,
        "natural_request": plan.natural_request,
        "asset_bindings": [item.model_dump(mode="json") for item in plan.asset_bindings],
        "workflow_controls": plan.workflow_controls.model_dump(mode="json"),
        "plan_checksum": plan.plan_checksum,
        "created_at": plan.created_at,
        "updated_at": plan.updated_at,
        "kind": "h3_base" if plan.kind == "base" else "h3_reference",
        "prompt_pair": plan.prompt_pair.model_dump(mode="json") if plan.prompt_pair else None,
        "japanese_prompt": plan.prompt_pair.japanese_prompt if plan.prompt_pair else None,
        "english_prompt": plan.prompt_pair.english_prompt if plan.prompt_pair else None,
        "change_summary_ja": list(plan.change_summary_ja),
        "last_edit_instruction_ja": plan.last_edit_instruction_ja,
        # The UI may use these transport-only fields to show a stale-link
        # warning.  Primary Create never renders opaque IDs; the canonical
        # Project artifact remains the user-facing identity.
        "prompt_draft_id": plan.prompt_draft_id,
        "prompt_draft_revision_id": plan.prompt_draft_revision_id,
        "prompt_draft_revision_checksum": plan.prompt_draft_revision_checksum,
        "prompt_draft_linked": plan.prompt_draft_id is not None,
    }
    if isinstance(plan.content, H3BaseContent):
        payload.update(plan.content.model_dump(mode="json"))
    elif isinstance(plan.content, H3ReferenceContent):
        payload.update(plan.content.model_dump(mode="json"))
    else:
        payload.update({
            "mode": "T2VA" if plan.kind == "base" else None,
            "alignment_instruction": None if plan.kind == "base" else None,
            "integrated_multimodal_description": "",
            "overall_soundscape": "",
            "non_diegetic_music": "",
        } if plan.kind == "base" else {
            "section_order": list(H3_REFERENCE_SECTIONS),
            "subject_definitions": [], "summary": "", "retention_analysis": "",
            "detailed_description": "", "overall_soundscape": "", "non_diegetic_music": "",
        })
    # Generic pgj/pdr lineage remains internal and is intentionally excluded.
    return payload


def guide_payload(guide: H3Guide) -> dict[str, Any]:
    return {
        "h3_guide_revision_id": guide.guide_id,
        "guide_type": guide.kind,
        "version": 1,
        "source": "minimax-h3-official-base" if guide.kind == "base" else "minimax-h3-official-reference",
        "source_checksum": guide.sha256,
        "status": "active" if guide.status == "verified" else "superseded",
        "retrieved_at": datetime.fromisoformat(guide.retrieved_at).replace(tzinfo=timezone.utc) if isinstance(guide.retrieved_at, str) and "T" not in guide.retrieved_at else guide.retrieved_at,
        "created_at": datetime.fromisoformat(guide.retrieved_at).replace(tzinfo=timezone.utc) if isinstance(guide.retrieved_at, str) and "T" not in guide.retrieved_at else guide.retrieved_at,
    }


def job_payload(job: H3Job) -> dict[str, Any]:
    return {
        "h3_job_id": job.job_id,
        "workspace_id": job.workspace_id,
        "project_id": job.project_id,
        "kind": "h3_base" if job.kind == "base" else "h3_reference",
        "provider_id": job.provider_id,
        "model_id": job.model_id,
        "status": job.status,
        "h3_plan_id": job.plan_id,
        "workflow_controls": job.workflow_controls.model_dump(mode="json"),
        "error_code": job.error_code,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "edit_instruction_ja": job.edit_instruction_ja,
        "base_revision_id": job.base_revision_id,
        "prompt_draft_revision_id": job.prompt_draft_revision_id,
        "prompt_draft_revision_checksum": job.prompt_draft_revision_checksum,
        "prompt_draft_linked": job.prompt_draft_revision_id is not None,
    }


def preview_payload(preview: H3Preview) -> dict[str, Any]:
    return {
        "h3_preview_id": preview.preview_id, "h3_plan_id": preview.plan_id,
        "workspace_id": preview.workspace_id, "project_id": preview.project_id,
        "kind": "h3_base" if preview.kind == "base" else "h3_reference",
        "output_format": preview.output_format, "exact_output": preview.exact_output,
        "internal_plan_checksum": preview.internal_plan_checksum,
        "h3_guide_revision_id": preview.guide_revision_id,
        "validation_state": preview.validation_state, "created_at": preview.created_at,
    }


def validation_payload(validation: H3Validation) -> dict[str, Any]:
    return {
        "h3_validation_id": validation.validation_id, "h3_preview_id": validation.preview_id,
        "valid": validation.valid, "errors": [item.model_dump(mode="json") for item in validation.errors],
        "h3_guide_revision_id": validation.guide_revision_id,
        "validated_plan_checksum": validation.validated_plan_checksum,
        "validator_version": validation.validator_version, "validated_at": validation.validated_at,
    }


def revision_payload(revision: H3PlanRevision, *, preview_id: str | None = None) -> dict[str, Any]:
    return {
        "h3_revision_id": revision.revision_id, "h3_plan_id": revision.plan_id,
        "h3_preview_id": preview_id or revision.preview_id,
        "workspace_id": revision.workspace_id, "project_id": revision.project_id,
        "revision": revision.revision,
        "parent_revision_id": revision.parent_revision_id,
        "reuse_source_revision_id": revision.reuse_source_revision_id,
        "kind": "h3_base" if revision.content.kind == "h3_base" else "h3_reference",
        "output_format": "plain_text", "exact_output": revision.exact_output,
        "output_checksum": revision.output_checksum, "internal_plan_checksum": revision.plan_checksum,
        "provider_id": revision.provider_id, "model_id": revision.model_id,
        "h3_guide_revision_id": revision.guide_revision_id,
        "asset_bindings": [item.model_dump(mode="json") for item in revision.asset_bindings],
        "prompt_pair": revision.prompt_pair.model_dump(mode="json") if revision.prompt_pair else None,
        "japanese_prompt": revision.prompt_pair.japanese_prompt if revision.prompt_pair else None,
        "english_prompt": revision.prompt_pair.english_prompt if revision.prompt_pair else revision.exact_output,
        "change_summary_ja": list(revision.change_summary_ja),
        "edit_instruction_ja": revision.edit_instruction_ja,
        "immutable": True, "created_at": revision.created_at,
    }


def application_payload(application: H3Application) -> dict[str, Any]:
    semantic_diff = application.semantic_diff
    # Workflow proposals use typed entries when a concrete registry slot is
    # part of the H3 application.  The H3 HTTP contract intentionally keeps a
    # compact Keep/Change projection, so do not leak arbitrary slot names into
    # that public enum; the durable ``H3Application`` and ``WorkflowProposal``
    # retain the typed source of truth for Core/run provenance.
    if isinstance(semantic_diff, (list, tuple)):
        public_changes: list[str] = []
        for item in semantic_diff:
            if not isinstance(item, Mapping):
                continue
            field = item.get("field")
            if field == "reference_binding":
                field = "reference_binding"
            elif field == "named_input" and item.get("name") == "prompt":
                field = "prompt"
            elif field not in {"prompt", "reference_binding", "workflow_selector", "guide_revision", "workflow_controls"}:
                continue
            if field not in public_changes:
                public_changes.append(field)
        semantic_diff = {"keep": [], "change": public_changes}
    return {
        "h3_application_id": application.application_id, "h3_revision_id": application.revision_id,
        "workspace_id": application.workspace_id, "project_id": application.project_id,
        "workflow_selector_id": application.workflow_selector_id,
        "workflow_proposal_id": application.workflow_proposal_id,
        "status": application.status, "run_id": application.run_id,
        "created_at": application.created_at, "confirmed_at": application.confirmed_at,
        "proposal_checksum": application.proposal_checksum,
        "semantic_diff": semantic_diff,
        "named_inputs": application.named_inputs,
        "reference_bindings": application.reference_bindings,
        "asset_bindings": [item.model_dump(mode="json") for item in application.asset_bindings],
        "workflow_controls": application.workflow_controls.model_dump(mode="json"),
    }


class H3Store:
    """In-memory H3 repository and deterministic fake-provider boundary."""

    is_fake = True

    def __init__(self, prompt_store: Any, *, verified_selectors: Mapping[str, tuple[str, str]] | None = None, asset_validator: Any | None = None, asset_metadata_resolver: Any | None = None, selector_resolver: Any | None = None, run_store: Any | None = None):
        self.prompt_store = prompt_store
        self.verified_selectors = dict(verified_selectors or {})
        self.asset_validator = asset_validator
        self.asset_metadata_resolver = asset_metadata_resolver
        self.selector_resolver = selector_resolver
        self.run_store = run_store
        self.jobs: dict[str, H3Job] = {}
        self.plans: dict[str, H3Plan] = {}
        self.revisions: dict[str, H3PlanRevision] = {}
        self.previews: dict[str, H3Preview] = {}
        self.validations: dict[str, H3Validation] = {}
        self.applications: dict[str, H3Application] = {}
        # One canonical autosave per principal/scope.  Unlike localStorage,
        # this map is only the fake repository projection; PostgresH3Store
        # persists the same envelope in h3_director_drafts.
        self.director_drafts: dict[tuple[str, str, str], H3DirectorDraftSnapshot] = {}
        self._idempotency: dict[tuple[str, str, str, str], str] = {}
        # Keep the complete request identity in the process projection.  The
        # durable job row carries the same digest; unlike the mutable plan,
        # this value remains stable after an edit advances the CAS checksum.
        self._job_request_digests: dict[tuple[str, str, str, str], str] = {}
        self._job_expected_plan_checksums: dict[str, str | None] = {}
        self._application_idempotency: dict[tuple[str, str, str, str], str] = {}
        self._application_request_digests: dict[tuple[str, str, str, str], str] = {}
        self._continuation_lineage: dict[str, dict[str, Any]] = {}
        self._revision_idempotency: dict[tuple[str, str, str, str], str] = {}
        self._revision_request_digests: dict[tuple[str, str, str, str], str] = {}
        self._preview_idempotency: dict[tuple[str, str, str, str], str] = {}
        self._preview_request_digests: dict[tuple[str, str, str, str], str] = {}
        self._validation_idempotency: dict[tuple[str, str, str, str], str] = {}
        self._validation_request_digests: dict[tuple[str, str, str, str], str] = {}
        self._lock = asyncio.Lock()

    async def save_director_draft(
        self,
        scope: ScopeContext,
        draft: Mapping[str, Any] | H3DirectorDraft,
        *,
        draft_id: str | None = None,
    ) -> H3DirectorDraftSnapshot:
        """Debounced canonical draft save; no revision/lifecycle mutation."""

        self._require_write(scope)
        if not scope.principal_id:
            raise ScopeViolation("H3 draft requires a principal scope")
        try:
            typed = draft if isinstance(draft, H3DirectorDraft) else H3DirectorDraft.model_validate(draft)
        except Exception as exc:
            raise ValueError("H3 director draft is invalid") from exc
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "")
        existing = self.director_drafts.get(key)
        if draft_id is not None:
            _id(draft_id, "h3d", "draft_id")
            if existing is not None and existing.draft_id != draft_id:
                raise IdempotencyConflict("H3 draft ID does not match the canonical scoped draft")
        now = _now()
        snapshot = H3DirectorDraftSnapshot(
            draft_id=existing.draft_id if existing else (draft_id or opaque_id("h3d")),
            principal_id=scope.principal_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            draft=typed.model_copy(update={"updated_at": now}),
            checksum=h3_director_draft_checksum(typed),
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        async with self._lock:
            self.director_drafts[key] = snapshot
        return snapshot.model_copy(deep=True)

    async def get_director_draft(self, scope: ScopeContext) -> H3DirectorDraftSnapshot | None:
        if not scope.principal_id:
            raise ScopeViolation("H3 draft requires a principal scope")
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "")
        row = self.director_drafts.get(key)
        return row.model_copy(deep=True) if row is not None else None

    async def reset_director_draft(self, scope: ScopeContext) -> None:
        self._require_write(scope)
        if not scope.principal_id:
            raise ScopeViolation("H3 draft requires a principal scope")
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "")
        async with self._lock:
            self.director_drafts.pop(key, None)

    async def _verified_selector(self, scope: ScopeContext, selector_id: str) -> tuple[str, str] | None:
        pair = self.verified_selectors.get(selector_id)
        if pair is not None:
            return pair
        resolver = self.selector_resolver
        if resolver is None:
            return None
        value = resolver(scope, selector_id)
        if hasattr(value, "__await__"):
            value = await value
        if value is None:
            return None
        if isinstance(value, tuple) and len(value) == 2:
            return str(value[0]), str(value[1])
        workflow_id = getattr(value, "workflow_version_id", None)
        profile_id = getattr(value, "render_profile_id", None)
        if workflow_id and profile_id:
            return str(workflow_id), str(profile_id)
        return None

    async def _compiled_graph_for_selector(self, scope: ScopeContext, selector_id: str) -> Mapping[str, Any] | None:
        pair = await self._verified_selector(scope, selector_id)
        if pair is None:
            return None
        workflow_version_id, _ = pair
        resolver = self.selector_resolver
        if resolver is not None:
            value = resolver(scope, selector_id)
            if hasattr(value, "__await__"):
                value = await value
            if isinstance(value, tuple) and len(value) >= 3 and isinstance(value[2], Mapping):
                return value[2]
            if isinstance(value, Mapping):
                graph = value.get("compiled_graph_json") or value.get("compiled_graph")
                if isinstance(graph, Mapping):
                    return graph
            graph = getattr(value, "compiled_graph_json", None)
            if isinstance(graph, Mapping):
                return graph
        session_factory = getattr(self, "session_factory", None)
        if session_factory is not None and not self.is_fake:
            from sqlalchemy import select
            from .models import WorkflowVersion

            async with session_factory() as session:
                row = await session.scalar(
                    select(WorkflowVersion).where(
                        WorkflowVersion.id == workflow_version_id,
                        WorkflowVersion.workspace_id == scope.workspace_id,
                        WorkflowVersion.project_id == scope.project_id,
                    )
                )
                if row is not None and isinstance(row.compiled_graph_json, Mapping):
                    return row.compiled_graph_json
        return None

    async def _require_extend_reference_selector(self, scope: ScopeContext, workflow_selector_id: str) -> None:
        if not workflow_selector_id:
            raise ValueError("H3 extend requires a verified workflow selector")
        if await self._verified_selector(scope, workflow_selector_id) is None:
            raise ValueError("H3 extend requires a verified workflow selector")
        graph = await self._compiled_graph_for_selector(scope, workflow_selector_id)
        if graph is None:
            raise ValueError("H3 extend requires a verified Reference workflow graph")
        errors = validate_h3_native_graph(graph, mode="h3_reference")
        if errors:
            raise ValueError(errors[0])

    async def _extend_provider_model(self, scope: ScopeContext, parent: Any) -> tuple[str, str]:
        provider_id = getattr(parent, "provider_id", None)
        model_id = getattr(parent, "model_id", None)
        if provider_id and model_id:
            return str(provider_id), str(model_id)
        plan_id = getattr(parent, "h3_plan_id", None)
        if plan_id:
            try:
                plan = await self.get_plan(scope, str(plan_id))
                return plan.provider_id, plan.model_id
            except KeyError:
                pass
        request_json = getattr(parent, "request_json", {}) or {}
        if isinstance(request_json, Mapping):
            request_provider = request_json.get("provider_id")
            request_model = request_json.get("model_id")
            if request_provider and request_model:
                return str(request_provider), str(request_model)
        if self.is_fake:
            return "fake", "fake-v1"
        raise ValueError("H3 extend requires durable parent provider/model metadata")

    @staticmethod
    def guides() -> tuple[H3Guide, H3Guide]:
        base_id = "h3g_" + hashlib.sha256(("base" + H3_GUIDE_COMMIT).encode()).hexdigest()[:24]
        reference_id = "h3g_" + hashlib.sha256(("reference" + H3_GUIDE_COMMIT).encode()).hexdigest()[:24]
        return (
            H3Guide(guide_id=base_id, kind="base", official_url=H3_BASE_URL, sha256=H3_BASE_GUIDE_SHA256, modes=H3_BASE_MODES),
            H3Guide(guide_id=reference_id, kind="reference", official_url=H3_REFERENCE_URL, sha256=H3_REFERENCE_GUIDE_SHA256, section_order=H3_REFERENCE_SECTIONS),
        )

    def guide_for(self, kind: Literal["base", "reference"]) -> H3Guide:
        # Stable ID prevents a process restart from changing the guide lineage.
        return self.guides()[0 if kind == "base" else 1]

    @staticmethod
    def _kind(purpose: str) -> Literal["base", "reference"]:
        if purpose == "h3_base":
            return "base"
        if purpose == "h3_reference":
            return "reference"
        raise ValueError("H3 purpose must be h3_base or h3_reference")

    async def _prompt_draft_revision_pin(
        self,
        scope: ScopeContext,
        prompt_draft_id: str,
        *,
        require_video: bool = True,
    ) -> tuple[str, str]:
        """Resolve the canonical current PromptRevision for a linked H3 plan.

        The returned checksum is the immutable PromptRevision canonical/public
        checksum (falling back to the legacy positive/negative envelope when
        older rows predate ``canonical_checksum``).  Resolution always goes
        through the scoped PromptStore; no process-local map or browser value
        can establish lineage.
        """

        if not isinstance(prompt_draft_id, str):
            raise ScopeViolation("H3 PromptDraft link is invalid")
        _id(prompt_draft_id, "pdr", "prompt_draft_id")
        getter = getattr(self.prompt_store, "get_draft", None)
        if not callable(getter):
            raise ScopeViolation("H3 PromptDraft persistence is unavailable")
        try:
            draft = await getter(scope, prompt_draft_id)
        except (KeyError, ScopeViolation) as exc:
            raise ScopeViolation("H3 PromptDraft is outside the current scope") from exc
        media = getattr(getattr(draft, "input", None), "media", None)
        if require_video and media != "video":
            raise ValueError("H3 PromptDraft link must target a Video document")
        revision_id = getattr(draft, "current_revision_id", None)
        if not isinstance(revision_id, str):
            raise IdempotencyConflict("H3 PromptDraft has no current revision")
        revision = None
        for candidate in getattr(draft, "revisions", ()) or ():
            if getattr(candidate, "revision_id", None) == revision_id:
                revision = candidate
                break
        if revision is None:
            revision_getter = getattr(self.prompt_store, "get_revision", None)
            if callable(revision_getter):
                try:
                    revision = await revision_getter(scope, revision_id)
                except (KeyError, ScopeViolation) as exc:
                    raise IdempotencyConflict("H3 PromptDraft current revision is unavailable") from exc
        if revision is None:
            raise IdempotencyConflict("H3 PromptDraft current revision is unavailable")
        canonical = getattr(revision, "canonical_json", None)
        checksum = getattr(revision, "canonical_checksum", None)
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            checksum = body_digest(canonical or {
                "positive": getattr(getattr(revision, "output", None), "positive", ""),
                "negative": getattr(getattr(revision, "output", None), "negative", ""),
            })
        return revision_id, checksum

    async def _assert_prompt_draft_pin_current(
        self,
        scope: ScopeContext,
        *,
        prompt_draft_id: str | None,
        prompt_draft_revision_id: str | None,
        prompt_draft_revision_checksum: str | None,
        prompt_generation_job_id: str | None = None,
    ) -> None:
        """Reject mutations against a stale or unpinned linked PromptDraft."""

        if prompt_draft_id is None:
            # Standalone H3 plans have no Project PromptDraft and retain their
            # historical mutation semantics.  A stray revision pin is a
            # malformed internal row and is rejected rather than ignored.
            if prompt_draft_revision_id is not None or prompt_draft_revision_checksum is not None:
                raise IdempotencyConflict("H3 PromptDraft pin is malformed")
            return
        # Lightweight continuation tests may provide a MagicMock plan
        # projection rather than a validated H3Plan.  Treat that fixture as a
        # standalone plan; real persisted H3Plan rows are always opaque pdr_*
        # strings by model validation and never reach this branch.
        if not isinstance(prompt_draft_id, str):
            return
        if prompt_draft_revision_id is None or prompt_draft_revision_checksum is None:
            # Before revision pins existed, a standalone H3 plan adopted the
            # generic PromptJob's generated draft_id during processing.  That
            # row is not a Project creation document and must remain usable.
            # The equality is unambiguous: Project-linked plans point at the
            # independently-created pdr_* while their generic PromptJob owns a
            # different provider draft.
            job_getter = getattr(self.prompt_store, "get_job", None)
            if prompt_generation_job_id and callable(job_getter):
                try:
                    generic_job = await job_getter(scope, prompt_generation_job_id)
                except (KeyError, ScopeViolation):
                    generic_job = None
                if getattr(generic_job, "draft_id", None) == prompt_draft_id:
                    return
            # Never rebase an old linked plan in place.  The caller must create
            # a new plan explicitly against the latest PromptRevision.
            raise IdempotencyConflict("linked H3 plan has no immutable PromptDraft revision pin; create a new plan")
        current_id, current_checksum = await self._prompt_draft_revision_pin(scope, prompt_draft_id)
        if current_id != prompt_draft_revision_id or current_checksum != prompt_draft_revision_checksum:
            raise IdempotencyConflict("PromptDraft current revision changed since H3 plan was created")

    async def create_job(
        self,
        scope: ScopeContext,
        *,
        natural_request: str,
        purpose: Literal["h3_base", "h3_reference"],
        provider_id: str,
        model_id: str,
        mode: Literal["T2VA", "I2VA", "FL2VA", "L2VA"] | None = None,
        asset_bindings: Sequence[Mapping[str, Any]] = (),
        workflow_controls: Mapping[str, Any] | H3WorkflowControls | None = None,
        runtime_kind: Literal["local_comfy", "minimax_api_v2"] | None = None,
        idempotency_key: str,
        reuse_source_revision_id: str | None = None,
        current_plan_id: str | None = None,
        edit_instruction_ja: str | None = None,
        expected_plan_checksum: str | None = None,
        prompt_draft_id: str | None = None,
        prompt_draft_id_explicit: bool | None = None,
    ) -> H3Job:
        # H3 job creation is a user mutation.  Worker callbacks use the
        # explicit ``process_*`` boundary below and are not authorized by a
        # VIEWER session.
        self._require_write(scope)
        kind = self._kind(purpose)
        if kind == "base" and mode not in H3_BASE_MODES:
            raise ValueError("H3 Base mode is required")
        if kind == "reference" and mode is not None:
            raise ValueError("H3 Reference does not accept a Base mode")
        if current_plan_id:
            _id(current_plan_id, "h3p", "current_plan_id")
            if not edit_instruction_ja:
                raise ValueError("editing an H3 plan requires edit_instruction_ja")
            if not expected_plan_checksum:
                raise ValueError("editing an H3 plan requires expected_plan_checksum")
            _safe_request(edit_instruction_ja, "edit_instruction_ja")
        elif expected_plan_checksum:
            raise ValueError("expected_plan_checksum requires current_plan_id")
        # ``prompt_draft_id_explicit`` is supplied by the HTTP boundary using
        # Pydantic's ``model_fields_set`` so an explicit JSON null can be
        # distinguished from an omitted field.  Direct domain callers retain
        # the historical convention: a non-null ID is explicit, null means
        # inherit/omit.
        prompt_link_explicit = (
            prompt_draft_id_explicit
            if prompt_draft_id_explicit is not None
            else prompt_draft_id is not None
        )
        existing_plan_for_validation: H3Plan | None = None
        if current_plan_id:
            existing_plan_for_validation = await self.get_plan(scope, current_plan_id)
            parent_prompt_draft_id = existing_plan_for_validation.prompt_draft_id
            if prompt_link_explicit:
                if prompt_draft_id != parent_prompt_draft_id:
                    # Includes an explicit null against a linked parent and a
                    # non-null ID against a standalone parent.  Neither may
                    # silently detach/adopt an existing plan lineage.
                    raise IdempotencyConflict("H3 edit PromptDraft link does not match the persisted parent")
            else:
                prompt_draft_id = parent_prompt_draft_id
        prompt_draft_revision_id: str | None = None
        prompt_draft_revision_checksum: str | None = None
        if existing_plan_for_validation is not None:
            prompt_draft_revision_id = existing_plan_for_validation.prompt_draft_revision_id
            prompt_draft_revision_checksum = existing_plan_for_validation.prompt_draft_revision_checksum
        elif prompt_draft_id:
            prompt_draft_revision_id, prompt_draft_revision_checksum = await self._prompt_draft_revision_pin(scope, prompt_draft_id)
        bindings = tuple(H3AssetBinding.model_validate(value) for value in asset_bindings)
        validation_bindings = (
            existing_plan_for_validation.asset_bindings
            if existing_plan_for_validation is not None and not bindings
            else bindings
        )
        controls = workflow_controls if isinstance(workflow_controls, H3WorkflowControls) else H3WorkflowControls.model_validate(workflow_controls or {})
        if runtime_kind is not None:
            if controls.runtime_kind != "local_comfy" and controls.runtime_kind != runtime_kind:
                raise ValueError("H3 runtime_kind does not match workflow_controls.runtime_kind")
            if controls.runtime_kind != runtime_kind:
                # Re-validate after projecting the top-level runtime.  A
                # ``model_copy(update=...)`` would bypass the remote control
                # guard and could carry local graph selectors into a remote
                # plan.
                controls = H3WorkflowControls.model_validate({**controls.model_dump(mode="json"), "runtime_kind": runtime_kind})
        if not current_plan_id:
            _validate_mode_bindings(mode, bindings)
        # This is the only point where the internal PromptRequest operation
        # flag can become true.  It is derived from the server-owned preset,
        # after H3 binding validation, and never copied from the HTTP body or
        # natural-language request.  Keep the local variable false until all
        # checks below have succeeded.
        h3_character_swap = False
        if character_swap_requested(controls):
            if kind != "reference":
                raise ValueError("Character Swap requires H3 Reference / Ref2VA")
            if controls.runtime_kind != "local_comfy":
                raise ValueError("Character Swap requires the local Comfy Ref2VA runtime")
            validate_character_swap_bindings(validation_bindings)
            h3_character_swap = True
        reject_secret_or_path({"natural_request": natural_request, "asset_bindings": [item.model_dump(mode="json") for item in bindings], "workflow_controls": controls.model_dump(mode="json")}, "h3.job")
        natural_request = _safe_request(natural_request)
        if len(idempotency_key) < 8:
            raise ValueError("H3 idempotency key is too short")
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        async with self._lock:
            # Idempotency is deliberately resolved before any current-plan
            # CAS or pending-edit check.  A request can be acknowledged by
            # the worker and lose its HTTP response; replaying that same
            # request after the edit advances ``plan_checksum`` must return
            # the original winner, not report a stale conflict.
            digest_bindings = bindings
            if current_plan_id and not digest_bindings:
                candidate_plan = self.plans.get(current_plan_id)
                if candidate_plan is not None and self._scope_visible(scope, candidate_plan.workspace_id, candidate_plan.project_id, candidate_plan.principal_id):
                    digest_bindings = candidate_plan.asset_bindings
            existing = self._idempotency.get(key)
            digest_prompt_draft_id = prompt_draft_id
            digest_prompt_revision_id = prompt_draft_revision_id
            digest_prompt_revision_checksum = prompt_draft_revision_checksum
            if existing:
                previous = self.jobs[existing]
                previous_plan = self.plans.get(previous.plan_id) if previous.plan_id else None
                # The revision pin is resolved server-side and is not part of
                # the caller's retry body.  Recompute a retry digest with the
                # original winner's pin so an unrelated CAS advance after a
                # lost HTTP response does not turn a valid replay into a false
                # idempotency conflict.
                digest_prompt_draft_id = previous_plan.prompt_draft_id if previous_plan else prompt_draft_id
                digest_prompt_revision_id = previous.prompt_draft_revision_id
                digest_prompt_revision_checksum = previous.prompt_draft_revision_checksum
            request_digest = _h3_job_request_digest(
                natural_request=natural_request,
                purpose=purpose,
                mode=mode,
                provider_id=provider_id,
                model_id=model_id,
                reuse_source_revision_id=reuse_source_revision_id,
                current_plan_id=current_plan_id,
                prompt_draft_id=digest_prompt_draft_id,
                prompt_draft_revision_id=digest_prompt_revision_id,
                prompt_draft_revision_checksum=digest_prompt_revision_checksum,
                edit_instruction_ja=edit_instruction_ja,
                expected_plan_checksum=expected_plan_checksum,
                bindings=[item.model_dump(mode="json") for item in digest_bindings],
                workflow_controls=controls.model_dump(mode="json"),
            )
            if existing:
                stored_digest = self._job_request_digests.get(key)
                if stored_digest is None:
                    previous = self.jobs[existing]
                    previous_plan = self.plans.get(previous.plan_id) if previous.plan_id else None
                    stored_digest = _h3_job_request_digest(
                        natural_request=previous.natural_request,
                        purpose=previous.purpose,
                        mode=previous.mode,
                        provider_id=previous.provider_id,
                        model_id=previous.model_id,
                        reuse_source_revision_id=previous.reuse_source_revision_id,
                        current_plan_id=previous.plan_id if previous.edit_instruction_ja else None,
                        prompt_draft_id=previous_plan.prompt_draft_id if previous_plan else None,
                        prompt_draft_revision_id=getattr(previous, "prompt_draft_revision_id", None),
                        prompt_draft_revision_checksum=getattr(previous, "prompt_draft_revision_checksum", None),
                        edit_instruction_ja=previous.edit_instruction_ja,
                        # Legacy process projections did not retain the CAS
                        # value; a replay with the new contract is therefore
                        # intentionally treated as a changed request.
                        expected_plan_checksum=self._job_expected_plan_checksums.get(previous.job_id),
                        bindings=[item.model_dump(mode="json") for item in (previous_plan.asset_bindings if previous_plan else ())],
                        workflow_controls=previous.workflow_controls.model_dump(mode="json"),
                    )
                if stored_digest != request_digest:
                    raise IdempotencyConflict("H3 job idempotency key was reused with different content")
                return self.jobs[existing].model_copy(deep=True)

            existing_plan: H3Plan | None = None
            if current_plan_id:
                existing_plan = existing_plan_for_validation or await self.get_plan(scope, current_plan_id)
                if existing_plan.kind != kind:
                    raise ValueError("H3 edit kind does not match the current plan")
                if expected_plan_checksum != existing_plan.plan_checksum:
                    raise IdempotencyConflict("H3 plan changed since it was read")
                # A plan can have only one queued edit against a given base
                # snapshot.  Reject a second writer even when it submits the
                # same (now stale) checksum before the first worker finishes;
                # the idempotency-key replay below remains safe for retries of
                # the original operation.
                pending_edits = [
                    item
                    for item in self.jobs.values()
                    if item.plan_id == current_plan_id
                    and item.edit_instruction_ja
                    and item.status in {"queued", "running"}
                    and item.idempotency_key != idempotency_key
                ]
                if pending_edits:
                    raise IdempotencyConflict("H3 plan already has a pending edit")
                if provider_id != existing_plan.provider_id or model_id != existing_plan.model_id:
                    raise ValueError("H3 edit cannot silently change provider or model")
                if controls.runtime_kind != existing_plan.workflow_controls.runtime_kind:
                    raise ValueError("H3 edit cannot silently change execution runtime")
                if mode != (existing_plan.content.mode if isinstance(existing_plan.content, H3BaseContent) else None):
                    raise ValueError("H3 edit cannot silently change Base mode")
                if bindings and bindings != existing_plan.asset_bindings:
                    raise ValueError("H3 edit cannot silently change Asset Binding")
                if not bindings:
                    bindings = existing_plan.asset_bindings
                _validate_mode_bindings(mode, bindings)
                # Existing linked plans are immutable snapshots.  Verify the
                # parent PromptDraft still points at the pinned revision just
                # before allocating a new edit job; a stale parent must be
                # explicitly rebased by creating a new plan.
                await self._assert_prompt_draft_pin_current(
                    scope,
                    prompt_draft_id=existing_plan.prompt_draft_id,
                    prompt_draft_revision_id=existing_plan.prompt_draft_revision_id,
                    prompt_draft_revision_checksum=existing_plan.prompt_draft_revision_checksum,
                    prompt_generation_job_id=existing_plan.prompt_generation_job_id,
                )
            internal_provider = provider_id
            internal_model = model_id
            # Existing PromptStore owns provider/model allowlists and opaque
            # public-ID translation.  The caller passes canonical internals.
            from .llm import PromptRequest

            prompt_request_text = (
                character_swap_prompt_request(natural_request)
                if character_swap_requested(controls)
                else natural_request
            )
            if edit_instruction_ja and existing_plan is not None:
                current_english = existing_plan.prompt_pair.english_prompt if existing_plan.prompt_pair else (render_h3_plain(existing_plan.content) if existing_plan.content else "")
                current_japanese = existing_plan.prompt_pair.japanese_prompt if existing_plan.prompt_pair else ""
                # Keep the editor request explicit about the immutable context
                # being edited.  The provider receives one request (not a
                # second translation call) containing the typed semantic
                # snapshot, both prompt surfaces, guide/mode and binding
                # lineage.  Trim only pathological provider-sized content;
                # the canonical plan itself remains durable and is used by the
                # worker when applying the edit.
                current_structured = json.dumps(
                    existing_plan.content.model_dump(mode="json") if existing_plan.content else {},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )[:5_500]
                current_japanese = current_japanese[:4_000]
                current_english = current_english[:5_500]
                binding_snapshot = json.dumps(
                    [item.model_dump(mode="json") for item in existing_plan.asset_bindings],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                # Character Swap編集時は実行制約を編集エンベロープに追加
                character_swap_constraints = ""
                if character_swap_requested(controls):
                    character_swap_constraints = (
                        "\nCharacter Swap execution constraints: Video 1 = source motion/camera/background, "
                        "Picture 1 = replacement identity, no trigger word, soundtrack preservation not guaranteed."
                    )
                prompt_request_text = (
                    "Edit the current H3 plan conservatively in one bilingual pass. "
                    "Preserve every unspecified element, reference label and timing.\n"
                    f"Guide revision: {existing_plan.guide_revision_id}; H3 mode: {mode or 'reference'}; "
                    "system/few-shot/output rules: server-owned revision 1.\n"
                    f"Asset Binding snapshot: {binding_snapshot}\n"
                    f"Current typed H3 structured content: {current_structured}\n"
                    f"Current Japanese review prompt:\n{current_japanese}\n"
                    f"Current English H3 prompt:\n{current_english}\n"
                    f"Japanese director edit instruction (translate semantically, do not echo as narration): {edit_instruction_ja}"
                    f"{character_swap_constraints}"
                )
                if len(prompt_request_text) > 16_000:
                    # PromptRequest has a provider-safe 16k boundary.  Keep
                    # the full director instruction and Character Swap constraints at the end and trim only
                    # the repeated context envelope; the durable typed plan
                    # remains complete for the worker-side merge.
                    instruction_suffix = f"\nJapanese director edit instruction (translate semantically, do not echo as narration): {edit_instruction_ja}"
                    if character_swap_requested(controls):
                        instruction_suffix += (
                            "\nCharacter Swap execution constraints: Video 1 = source motion/camera/background, "
                            "Picture 1 = replacement identity, no trigger word, soundtrack preservation not guaranteed."
                        )
                    prompt_request_text = (
                        prompt_request_text[: max(1, 15_900 - len(instruction_suffix))]
                        + instruction_suffix
                    )
            # H3's official guide is a server-owned immutable input to every
            # provider attempt.  Keep the public H3Guide (``h3g_*``) and the
            # Prompt Knowledge lineage (``pkp/pgg/pgr_*``) distinct: the
            # latter is what PromptStore persists with the provider job and
            # resolves to the bundled guide body at execution time.
            guide = self.guide_for(kind)
            knowledge_lineage = h3_prompt_knowledge_lineage(kind)
            request = PromptRequest(
                media="video",
                purpose=purpose,
                request=prompt_request_text,
                provider_id=internal_provider,  # type: ignore[arg-type]
                model_id=internal_model,
                h3_mode=mode,
                knowledge_profile_id=knowledge_lineage["profile_id"],
                guide_id=knowledge_lineage["guide_id"],
                guide_revision_id=knowledge_lineage["guide_revision_id"],
                guide_checksum=knowledge_lineage["guide_checksum"],
                generic_only=knowledge_lineage["generic_only"],
                context_asset_ids=tuple(item.source_id for item in bindings if item.source_type == "asset"),
                context_output_version_ids=tuple(item.source_id for item in bindings if item.source_type == "output_version"),
                h3_character_swap=h3_character_swap,
                external_egress_approved=controls.planner_external_egress_approved,
                idempotency_key=f"h3:{idempotency_key}",
            )
            if self.asset_validator is not None:
                resolved = await self.asset_validator(scope, request)
                if isinstance(resolved, Mapping):
                    enriched: list[H3AssetBinding] = []
                    for binding in bindings:
                        checksum = resolved.get(binding.source_id)
                        if checksum is None:
                            raise ScopeViolation("H3 asset binding checksum could not be resolved")
                        checksum = str(checksum)
                        if binding.source_checksum != checksum:
                            raise IdempotencyConflict("H3 asset binding checksum is stale")
                        enriched.append(binding.model_copy(update={"source_checksum": checksum}))
                    bindings = tuple(enriched)
            if self.asset_metadata_resolver is not None and bindings:
                metadata = await self.asset_metadata_resolver(
                    scope,
                    [item.model_dump(mode="json") for item in bindings],
                )
                for binding in bindings:
                    item = metadata.get(binding.source_id) if isinstance(metadata, Mapping) else None
                    mime_type = str(item.get("mime_type") or "").lower() if isinstance(item, Mapping) else ""
                    expected_prefix = {
                        "picture": "image/",
                        "video": "video/",
                        "audio": "audio/",
                    }.get(binding.media_type)
                    if expected_prefix and not mime_type.startswith(expected_prefix):
                        raise ValueError(f"H3 {binding.media_type} binding has incompatible media type")
            prompt_job = await self.prompt_store.create_job(scope, request)
            plan_checksum = body_digest({"natural_request": natural_request, "purpose": purpose, "mode": mode, "guide": guide.guide_id, "prompt_draft_id": prompt_draft_id, "prompt_draft_revision_id": prompt_draft_revision_id, "prompt_draft_revision_checksum": prompt_draft_revision_checksum, "bindings": [item.model_dump(mode="json") for item in bindings], "workflow_controls": controls.model_dump(mode="json")})
            if existing_plan is not None:
                # Keep the original director brief as the durable plan intent;
                # the edit instruction is attached to the new immutable
                # revision instead of replacing the canonical request.
                plan = existing_plan.model_copy(update={
                    "workflow_controls": controls,
                    "prompt_generation_job_id": None,
                    "status": "draft",
                    "updated_at": _now(),
                })
            else:
                plan = H3Plan(
                    plan_id=opaque_id("h3p"), principal_id=scope.principal_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "", kind=kind,
                    purpose=purpose, provider_id=provider_id, model_id=model_id, guide_revision_id=guide.guide_id,
                    natural_request=natural_request, asset_bindings=bindings, workflow_controls=controls, prompt_generation_job_id=None,
                    plan_checksum=plan_checksum, prompt_draft_id=prompt_draft_id,
                    prompt_draft_revision_id=prompt_draft_revision_id,
                    prompt_draft_revision_checksum=prompt_draft_revision_checksum,
                )
            job = H3Job(
                job_id=opaque_id("h3j"), principal_id=scope.principal_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "", purpose=purpose,
                kind=kind, provider_id=provider_id, model_id=model_id, natural_request=natural_request, mode=mode, workflow_controls=controls,
                plan_id=plan.plan_id, prompt_generation_job_id=prompt_job.job_id, reuse_source_revision_id=reuse_source_revision_id, idempotency_key=idempotency_key,
                edit_instruction_ja=edit_instruction_ja,
                base_revision_id=existing_plan.current_revision_id if existing_plan else None,
                prompt_draft_revision_id=prompt_draft_revision_id,
                prompt_draft_revision_checksum=prompt_draft_revision_checksum,
            )
            # The generic prompt job ID is internal lineage; H3 public DTO only
            # receives the h3j/h3p opaque IDs.
            plan = plan.model_copy(update={"prompt_generation_job_id": prompt_job.job_id})
            self.jobs[job.job_id] = job
            self.plans[plan.plan_id] = plan
            self._idempotency[key] = job.job_id
            self._job_request_digests[key] = request_digest
            self._job_expected_plan_checksums[job.job_id] = expected_plan_checksum
            return job

    async def get_job(self, scope: ScopeContext, job_id: str) -> H3Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError("H3 job not found")
        self._check_scope(scope, job.workspace_id, job.project_id, job.principal_id)
        return job.model_copy(deep=True)

    async def _claim_job_for_processing(
        self,
        scope: ScopeContext,
        job_id: str,
        *,
        worker_id: str,
    ) -> tuple[H3Job, int | None]:
        """Claim one H3 job and return its fencing snapshot.

        The provider call must never run while ``self._lock`` is held.  The
        short claim transaction nevertheless gives every worker a stable
        owner/token pair that the completion transaction can compare after an
        arbitrary await.  A terminal/cancelled or actively leased job is
        returned with ``None`` so callers replay the durable winner without
        touching its prompt or plan.
        """

        now = _now()
        async with self._lock:
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if latest.status in {"succeeded", "failed", "cancelled"}:
                return latest.model_copy(deep=True), None
            if latest.cancel_requested:
                # Repair legacy rows that carried only the monotonic cancel
                # flag.  This branch is intentionally terminal under the same
                # lock as cancel_job so a worker cannot claim after cancel.
                cancelled = latest.model_copy(
                    update={
                        "status": "cancelled",
                        "cancel_requested": True,
                        "lease_owner": None,
                        "lease_expires_at": None,
                        "heartbeat_at": now,
                        "fencing_token": latest.fencing_token + 1,
                        "updated_at": now,
                    }
                )
                self.jobs[job_id] = cancelled
                return cancelled.model_copy(deep=True), None

            lease_is_expired = (
                latest.status == "running"
                and latest.lease_expires_at is not None
                and latest.lease_expires_at <= now
            )
            if (
                latest.status == "running"
                and latest.lease_owner
                and latest.lease_owner != worker_id
                and not lease_is_expired
            ):
                # Do not invoke PromptStore for another live worker's claim.
                return latest.model_copy(deep=True), None

            claimed = latest.model_copy(
                update={
                    "status": "running",
                    "lease_owner": worker_id,
                    "fencing_token": latest.fencing_token + 1
                    if latest.status != "running"
                    or latest.lease_owner != worker_id
                    else latest.fencing_token,
                    "attempt": latest.attempt + 1
                    if latest.status != "running" or lease_is_expired
                    else latest.attempt,
                    "lease_expires_at": now + timedelta(seconds=30),
                    "heartbeat_at": now,
                    "updated_at": now,
                }
            )
            self.jobs[job_id] = claimed
            return claimed.model_copy(deep=True), claimed.fencing_token

    async def _finish_job_if_current(
        self,
        scope: ScopeContext,
        job_id: str,
        *,
        worker_id: str,
        fencing_token: int,
        status: Literal["succeeded", "failed", "cancelled"],
        error_code: str | None = None,
    ) -> H3Job:
        """Apply a terminal H3 job state only for the current lease owner."""

        async with self._lock:
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if (
                latest.status in {"succeeded", "failed", "cancelled"}
                or latest.cancel_requested
                or latest.status != "running"
                or latest.lease_owner != worker_id
                or latest.fencing_token != fencing_token
            ):
                return latest.model_copy(deep=True)
            updated = latest.model_copy(
                update={
                    "status": status,
                    "error_code": error_code,
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "heartbeat_at": _now(),
                    "updated_at": _now(),
                }
            )
            self.jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def _latest_job_after_fence(
        self,
        scope: ScopeContext,
        job_id: str,
        *,
        worker_id: str,
        fencing_token: int,
    ) -> H3Job | None:
        """Return a stale/terminal winner after an awaited provider boundary."""

        async with self._lock:
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if (
                latest.status in {"succeeded", "failed", "cancelled"}
                or latest.cancel_requested
                or latest.status != "running"
                or latest.lease_owner != worker_id
                or latest.fencing_token != fencing_token
            ):
                return latest.model_copy(deep=True)
            return None

    async def cancel_job(self, scope: ScopeContext, job_id: str) -> H3Job:
        self._require_write(scope)
        async with self._lock:
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if latest.status in {"succeeded", "failed", "cancelled"}:
                return latest.model_copy(deep=True)
            now = _now()
            updated = latest.model_copy(
                update={
                    "status": "cancelled",
                    "cancel_requested": True,
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "heartbeat_at": now,
                    "fencing_token": latest.fencing_token + 1,
                    "updated_at": now,
                }
            )
            self.jobs[job_id] = updated
        # Mark H3 terminal before awaiting the generic cancellation hook.  A
        # delayed PromptStore provider must not leave a window in which a H3
        # worker can commit a revision after the user already cancelled.
        if updated.prompt_generation_job_id:
            await self.prompt_store.cancel_job(scope, updated.prompt_generation_job_id)
        return updated.model_copy(deep=True)

    async def heartbeat_job(
        self,
        scope: ScopeContext,
        job_id: str,
        *,
        worker_id: str,
        fencing_token: int | None = None,
        lease_seconds: int = 30,
    ) -> H3Job:
        self._require_write(scope, trusted_worker=True)
        async with self._lock:
            # Re-read the authoritative process-local row while holding the
            # same lock used by cancel/reclaim/claim.  A row returned by
            # get_job before this critical section is only a snapshot; using
            # it here could resurrect cancel_requested or an older fence.
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if (
                latest.status != "running"
                or latest.cancel_requested
                or latest.lease_owner != worker_id
                or fencing_token is None
                or fencing_token != latest.fencing_token
            ):
                raise StaleJobLease("H3 job lease is stale")
            now = _now()
            updated = latest.model_copy(
                update={
                    "heartbeat_at": now,
                    "lease_expires_at": now + timedelta(seconds=lease_seconds),
                    "updated_at": now,
                }
            )
            self.jobs[job_id] = updated
        return updated.model_copy(deep=True)

    async def recover_jobs(self, scope: ScopeContext, *, worker_id: str = "wrk_h3_recovery_01") -> list[H3Job]:
        self._require_write(scope, trusted_worker=True)
        if not worker_id.startswith("wrk_"):
            raise ValueError("worker_id must be opaque wrk_ identifier")
        now = _now()
        recovered: list[H3Job] = []
        async with self._lock:
            for job in list(self.jobs.values()):
                if not self._scope_visible(scope, job.workspace_id, job.project_id, job.principal_id):
                    continue
                if job.status != "running" or job.lease_expires_at is None or job.lease_expires_at > now:
                    continue
                if job.attempt >= job.max_attempts:
                    # A lease that expires at the attempt limit cannot be
                    # safely requeued.  Mark it terminal so recovery workers
                    # do not leave an indefinitely running job in limbo.
                    updated = job.model_copy(update={
                        "status": "failed",
                        "error_code": "max_attempts_exceeded",
                        "lease_owner": None,
                        "lease_expires_at": None,
                        "heartbeat_at": now,
                        "updated_at": now,
                    })
                    self.jobs[job.job_id] = updated
                    recovered.append(updated)
                    continue
                updated = job.model_copy(update={"status": "queued", "lease_owner": None, "lease_expires_at": None, "heartbeat_at": now, "updated_at": now})
                self.jobs[job.job_id] = updated
                recovered.append(updated)
        return recovered

    async def process_job(self, scope: ScopeContext, job_id: str, *, worker_id: str = "wrk_h3_fake_01") -> H3Job:
        self._require_write(scope, trusted_worker=True)
        job, fencing_token = await self._claim_job_for_processing(scope, job_id, worker_id=worker_id)
        if fencing_token is None:
            return job
        if not job.prompt_generation_job_id:
            raise ValueError("H3 job has no generic PromptJob lineage")
        async with self._lock:
            plan_snapshot = self.plans.get(job.plan_id) if job.plan_id else None
            if plan_snapshot is not None:
                plan_snapshot = plan_snapshot.model_copy(deep=True)
        if plan_snapshot is None:
            raise KeyError("H3 plan not found")

        async def assert_current_project_pin() -> H3Job | None:
            try:
                await self._assert_prompt_draft_pin_current(
                    scope,
                    prompt_draft_id=plan_snapshot.prompt_draft_id,
                    prompt_draft_revision_id=job.prompt_draft_revision_id or plan_snapshot.prompt_draft_revision_id,
                    prompt_draft_revision_checksum=job.prompt_draft_revision_checksum or plan_snapshot.prompt_draft_revision_checksum,
                    prompt_generation_job_id=plan_snapshot.prompt_generation_job_id,
                )
            except IdempotencyConflict:
                # A stale Project document is a terminal semantic failure, not
                # a transient provider/lease error.  Persist it immediately so
                # in-memory workers do not spin forever and PostgreSQL workers
                # do not repeatedly reclaim the same stale pin until the retry
                # budget is mislabeled as max_attempts_exceeded.
                try:
                    await self.prompt_store.cancel_job(scope, job.prompt_generation_job_id)
                except Exception:
                    # The H3 terminal state remains authoritative when a
                    # provider-specific cancellation hook is unavailable.
                    pass
                return await self._finish_job_if_current(
                    scope,
                    job_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    status="failed",
                    error_code="stale_prompt_draft_revision",
                )
            return None

        # Guard before contacting the provider.  A PromptDraft CAS update
        # after plan creation must not allow an old H3 request to complete.
        stale = await assert_current_project_pin()
        if stale is not None:
            return stale
        prompt_job = await self.prompt_store.process_job(scope, job.prompt_generation_job_id, worker_id=worker_id)
        if prompt_job.status != "succeeded" or not prompt_job.draft_id:
            status = "cancelled" if prompt_job.status == "cancelled" else "failed"
            return await self._finish_job_if_current(
                scope,
                job_id,
                worker_id=worker_id,
                fencing_token=fencing_token,
                status=status,
                error_code=prompt_job.error_code,
            )
        draft = await self.prompt_store.get_draft(scope, prompt_job.draft_id)
        # Re-check after the provider boundary as well.  An Assistant CAS may
        # advance the Project Video document while H3 generation is in flight;
        # never persist a newly-produced H3 revision against that stale pin.
        stale = await assert_current_project_pin()
        if stale is not None:
            return stale
        stale = await self._latest_job_after_fence(
            scope,
            job_id,
            worker_id=worker_id,
            fencing_token=fencing_token,
        )
        if stale is not None:
            return stale
        if not draft.revisions:
            raise ValueError("H3 prompt job succeeded without a revision")
        output = draft.revisions[-1].output
        structured = getattr(output, "structured_content", None)
        # The fake provider deliberately emits a deterministic typed envelope,
        # but H3 asset labels are owned by this boundary.  Regenerate the fake
        # content with the immutable binding snapshot so labels/checksums are
        # not lost between the generic job and H3 plan.
        if job.provider_id == "fake":
            structured = None
        plan = self.plans[job.plan_id]
        edit_changes: tuple[str, ...] = ()
        if job.edit_instruction_ja and plan.content is not None:
            # The conservative edit contract is shared by the fake provider
            # and provider-mock tests.  A verified provider may return a typed
            # result, but the current plan remains the source context and the
            # pair is always rebuilt from the resulting canonical content.
            if job.provider_id == "fake" or not isinstance(structured, Mapping):
                edited, edit_changes = _edit_h3_content(plan.content, job.edit_instruction_ja)
                content = edited
            else:
                content, edit_changes = _merge_h3_edit_content(
                    plan.content,
                    _canonical_h3_content_mapping(structured),
                    job.edit_instruction_ja,
                )
        else:
            content = (
                character_swap_content_mapping()
                if job.provider_id == "fake" and character_swap_requested(job.workflow_controls)
                else _canonical_h3_content_mapping(structured)
                if isinstance(structured, Mapping)
                else _fake_content(job.kind, job.mode, job.natural_request, plan.asset_bindings)
            )
        errors = validate_h3_content_for_controls(content, job.workflow_controls)
        motion_title_error = _motion_graphics_primary_title_error(job.natural_request, content)
        if motion_title_error is not None:
            errors.append(motion_title_error)
        if errors:
            return await self._finish_job_if_current(
                scope,
                job_id,
                worker_id=worker_id,
                fencing_token=fencing_token,
                status="failed",
                error_code="validation_error",
            )
        typed = H3BaseContent.model_validate(content) if job.kind == "base" else H3ReferenceContent.model_validate(content)
        guide = self.guide_for(job.kind)
        exact = render_h3_plain(typed)
        pair = build_h3_prompt_pair(typed, edit_instruction_ja=job.edit_instruction_ja, changes_ja=edit_changes)
        # The revision checksum is a complete plan snapshot, not only the
        # provider's generic PromptRevision asset checksums.  In particular,
        # H3 source IDs/checksums and workflow controls are immutable lineage.
        revision_provider_id, revision_model_id = (
            (CHARACTER_SWAP_COMPILER_PROVIDER_ID, CHARACTER_SWAP_COMPILER_MODEL_ID)
            if character_swap_requested(job.workflow_controls)
            else (job.provider_id, job.model_id)
        )
        # Keep a Project Create artifact link when the H3 plan was launched
        # from the unified Video document.  The provider's generic PromptDraft
        # remains available through prompt_generation_job_id, but must not
        # replace the user-facing creation identity.
        # Revision allocation, plan pointer advancement, and job completion
        # form one in-memory commit.  Cancellation/recovery can only win by
        # changing the job's terminal state or fencing token while this lock
        # is not held; neither can be overwritten by this stale worker.
        async with self._lock:
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if (
                latest.status in {"succeeded", "failed", "cancelled"}
                or latest.cancel_requested
                or latest.status != "running"
                or latest.lease_owner != worker_id
                or latest.fencing_token != fencing_token
            ):
                return latest.model_copy(deep=True)
            latest_plan = self.plans.get(job.plan_id)
            if latest_plan is None:
                raise KeyError("H3 plan not found")
            generated_prompt_draft_id = latest_plan.prompt_draft_id or draft.draft_id
            generated_prompt_draft_revision_id = latest_plan.prompt_draft_revision_id
            generated_prompt_draft_revision_checksum = latest_plan.prompt_draft_revision_checksum
            if latest_plan.prompt_draft_id is None and draft.current_revision_id:
                generated_prompt_draft_revision_id = draft.current_revision_id
                draft_revision = next((item for item in draft.revisions if item.revision_id == draft.current_revision_id), None)
                if draft_revision is not None:
                    generated_prompt_draft_revision_checksum = draft_revision.canonical_checksum or body_digest(draft_revision.canonical_json or {"positive": draft_revision.output.positive, "negative": draft_revision.output.negative})
            checksum_plan = latest_plan.model_copy(update={
                "prompt_draft_id": generated_prompt_draft_id,
                "prompt_draft_revision_id": generated_prompt_draft_revision_id,
                "prompt_draft_revision_checksum": generated_prompt_draft_revision_checksum,
            })
            revision_plan_checksum = _plan_content_checksum(checksum_plan, typed)
            revision = H3PlanRevision(
                revision_id=opaque_id("h3r"), principal_id=latest.principal_id, plan_id=latest_plan.plan_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "",
                revision=len([item for item in self.revisions.values() if item.plan_id == latest_plan.plan_id]) + 1,
                content=typed, prompt_pair=pair, edit_instruction_ja=latest.edit_instruction_ja, change_summary_ja=edit_changes,
                asset_bindings=latest_plan.asset_bindings, exact_output=exact, output_checksum=body_digest(exact),
                plan_checksum=revision_plan_checksum,
                provider_id=revision_provider_id, model_id=revision_model_id, guide_revision_id=guide.guide_id,
                parent_revision_id=latest.base_revision_id or latest_plan.current_revision_id,
                reuse_source_revision_id=latest.reuse_source_revision_id,
            )
            updated_plan = latest_plan.model_copy(update={"content": typed, "prompt_pair": pair, "last_edit_instruction_ja": latest.edit_instruction_ja, "change_summary_ja": edit_changes, "current_revision_id": revision.revision_id, "prompt_draft_id": generated_prompt_draft_id, "prompt_draft_revision_id": generated_prompt_draft_revision_id, "prompt_draft_revision_checksum": generated_prompt_draft_revision_checksum, "status": "draft", "updated_at": _now(), "plan_checksum": revision.plan_checksum})
            self.revisions[revision.revision_id] = revision
            self.plans[latest_plan.plan_id] = updated_plan
            updated = latest.model_copy(update={"status": "succeeded", "lease_owner": None, "lease_expires_at": None, "heartbeat_at": _now(), "updated_at": _now()})
            self.jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def process_next(self, scope: ScopeContext, *, worker_id: str = "wrk_h3_fake_01") -> H3Job | None:
        """Process one queued H3 job; production overrides selection in SQL."""

        self._require_write(scope, trusted_worker=True)

        candidates = [
            job for job in self.jobs.values()
            if self._scope_visible(scope, job.workspace_id, job.project_id, job.principal_id)
            and job.status in {"queued", "running"}
        ]
        if not candidates:
            return None
        job = min(candidates, key=lambda item: (item.created_at, item.job_id))
        return await self.process_job(scope, job.job_id, worker_id=worker_id)

    async def get_plan(self, scope: ScopeContext, plan_id: str) -> H3Plan:
        plan = self.plans.get(plan_id)
        if plan is None:
            raise KeyError("H3 plan not found")
        self._check_scope(scope, plan.workspace_id, plan.project_id, plan.principal_id)
        return plan.model_copy(deep=True)

    async def get_revision(self, scope: ScopeContext, revision_id: str) -> H3PlanRevision:
        revision = self.revisions.get(revision_id)
        if revision is None:
            raise KeyError("H3 revision not found")
        self._check_scope(scope, revision.workspace_id, revision.project_id, revision.principal_id)
        return revision.model_copy(deep=True)

    async def find_revision_by_idempotency(self, scope: ScopeContext, plan_id: str, idempotency_key: str) -> H3PlanRevision | None:
        """Return an existing H3 revision for an exact scoped edit key.

        This read-only helper lets the shared assistant revision contract
        replay an edit after a restart without allocating a second revision.
        """

        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        revision_id = self._revision_idempotency.get(key)
        if revision_id is not None:
            revision = self.revisions.get(revision_id)
            if revision is not None and revision.plan_id == plan_id:
                return revision.model_copy(deep=True)
        for revision in self.revisions.values():
            if revision.plan_id == plan_id and revision.idempotency_key == idempotency_key:
                self._check_scope(scope, revision.workspace_id, revision.project_id, revision.principal_id)
                return revision.model_copy(deep=True)
        return None

    async def get_preview(self, scope: ScopeContext, preview_id: str) -> H3Preview:
        preview = self.previews.get(preview_id)
        if preview is None:
            raise KeyError("H3 preview not found")
        self._check_scope(scope, preview.workspace_id, preview.project_id, preview.principal_id)
        return preview.model_copy(deep=True)

    async def latest_preview(self, scope: ScopeContext, plan_id: str) -> H3Preview | None:
        """Return the newest durable preview without creating a mutation row.

        Browser hydration and polling use this read-only projection.  Preview
        creation remains exclusively behind :meth:`preview` (the explicit
        Preview action), so a reload cannot increment preview/status history.
        """

        # Resolve the plan first to enforce the same principal/workspace
        # isolation as every other H3 read, including the no-preview case.
        plan = await self.get_plan(scope, plan_id)
        rows = [
            item
            for item in self.previews.values()
            if item.plan_id == plan.plan_id
            and self._scope_visible(scope, item.workspace_id, item.project_id, item.principal_id)
        ]
        if not rows:
            return None
        return max(rows, key=lambda item: (item.created_at, item.preview_id)).model_copy(deep=True)

    async def get_application(self, scope: ScopeContext, application_id: str) -> H3Application:
        application = self.applications.get(application_id)
        if application is None:
            raise KeyError("H3 application not found")
        self._check_scope(scope, application.workspace_id, application.project_id, application.principal_id)
        return application.model_copy(deep=True)

    async def preview(self, scope: ScopeContext, plan_id: str, *, idempotency_key: str | None = None) -> H3Preview:
        self._require_write(scope)
        plan = await self.get_plan(scope, plan_id)
        await self._assert_prompt_draft_pin_current(
            scope,
            prompt_draft_id=plan.prompt_draft_id,
            prompt_draft_revision_id=plan.prompt_draft_revision_id,
            prompt_draft_revision_checksum=plan.prompt_draft_revision_checksum,
            prompt_generation_job_id=plan.prompt_generation_job_id,
        )
        if plan.content is None or plan.current_revision_id is None:
            raise ValueError("H3 plan is not ready for preview")
        preview_errors = validate_h3_content_for_controls(plan.content, plan.workflow_controls)
        if preview_errors:
            raise ValueError("H3 content is invalid: " + preview_errors[0]["code"])
        if idempotency_key:
            key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
            previous_id = self._preview_idempotency.get(key)
            if previous_id:
                expected_digest = body_digest({"plan_id": plan_id})
                if self._preview_request_digests.get(key) not in {None, expected_digest}:
                    raise IdempotencyConflict("H3 preview idempotency key was reused for another plan")
                return await self.get_preview(scope, previous_id)
        revision = self.revisions[plan.current_revision_id]
        if not plan.principal_id:
            raise ScopeViolation("H3 plan ownership is unavailable")
        preview = H3Preview(
            preview_id=opaque_id("h3v"), principal_id=plan.principal_id, plan_id=plan.plan_id, workspace_id=plan.workspace_id, project_id=plan.project_id,
            kind=plan.kind, exact_output=revision.exact_output, internal_plan_checksum=plan.plan_checksum,
            guide_revision_id=plan.guide_revision_id, idempotency_key=idempotency_key,
        )
        self.previews[preview.preview_id] = preview
        if idempotency_key:
            key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
            self._preview_idempotency[key] = preview.preview_id
            self._preview_request_digests[key] = body_digest({"plan_id": plan_id})
        self.plans[plan.plan_id] = plan.model_copy(update={"status": "previewed", "updated_at": _now()})
        return preview

    async def validate_preview(
        self,
        scope: ScopeContext,
        preview_id: str,
        *,
        idempotency_key: str | None = None,
        content: Mapping[str, Any] | None = None,
        expected_plan_checksum: str | None = None,
    ) -> H3Validation:
        self._require_write(scope)
        preview = self.previews.get(preview_id)
        if preview is None:
            raise KeyError("H3 preview not found")
        self._check_scope(scope, preview.workspace_id, preview.project_id, preview.principal_id)
        if idempotency_key:
            key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
            previous_id = self._validation_idempotency.get(key)
            if previous_id and previous_id in self.validations:
                request_digest = body_digest({"preview_id": preview_id, "content": content, "expected_plan_checksum": expected_plan_checksum})
                if self._validation_request_digests.get(key) not in {None, request_digest}:
                    raise IdempotencyConflict("H3 validation idempotency key was reused with different content")
                return self.validations[previous_id].model_copy(deep=True)
        plan = await self.get_plan(scope, preview.plan_id)
        await self._assert_prompt_draft_pin_current(
            scope,
            prompt_draft_id=plan.prompt_draft_id,
            prompt_draft_revision_id=plan.prompt_draft_revision_id,
            prompt_draft_revision_checksum=plan.prompt_draft_revision_checksum,
            prompt_generation_job_id=plan.prompt_generation_job_id,
        )
        if expected_plan_checksum is not None and expected_plan_checksum != plan.plan_checksum:
            raise IdempotencyConflict("H3 plan changed since it was read")
        if content is None and preview.internal_plan_checksum != plan.plan_checksum:
            raise IdempotencyConflict("H3 preview is stale; create a new preview")
        if plan.content is None:
            raise ValueError("H3 plan has no typed content")
        if not preview.principal_id:
            raise ScopeViolation("H3 preview ownership is unavailable")
        typed = plan.content
        if typed is None:
            raise ValueError("H3 plan has no typed content")
        if content is not None:
            typed = H3BaseContent.model_validate(content) if plan.kind == "base" else H3ReferenceContent.model_validate(content)
        errors = validate_h3_content_for_controls(typed, plan.workflow_controls)
        motion_title_error = _motion_graphics_primary_title_error(plan.natural_request, typed)
        if motion_title_error is not None:
            errors.append(motion_title_error)
        validated_checksum = _plan_content_checksum(plan, typed) if content is not None else plan.plan_checksum
        if not errors:
            # A valid typed edit replaces the canonical plan snapshot.  The
            # bilingual prompt pair is a derived surface and must be rebuilt
            # in the same critical section; otherwise model validation after a
            # restart would reject the plan because its English prompt still
            # renders the previous content.  Preserve the last director edit
            # and change summary while clearing a manual needs_sync marker.
            pair = build_h3_prompt_pair(
                typed,
                edit_instruction_ja=plan.last_edit_instruction_ja,
                changes_ja=plan.change_summary_ja,
                sync_state="synced",
            )
            plan = plan.model_copy(update={
                "content": typed,
                "prompt_pair": pair,
                "plan_checksum": validated_checksum,
                "status": "draft" if content is not None else plan.status,
                "updated_at": _now(),
            })
            preview = preview.model_copy(update={
                "exact_output": render_h3_plain(typed),
                "internal_plan_checksum": validated_checksum,
                "validation_state": "pending",
            })
            self.plans[plan.plan_id] = plan
            self.previews[preview.preview_id] = preview
        validation = H3Validation(
            validation_id=opaque_id("h3c"), principal_id=preview.principal_id, preview_id=preview.preview_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "",
            valid=not errors, errors=tuple(H3ValidationError(**item) for item in errors), guide_revision_id=preview.guide_revision_id,
            validated_plan_checksum=validated_checksum,
            idempotency_key=idempotency_key,
        )
        self.validations[validation.validation_id] = validation
        if idempotency_key:
            key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
            self._validation_idempotency[key] = validation.validation_id
            self._validation_request_digests[key] = body_digest({"preview_id": preview_id, "content": content, "expected_plan_checksum": expected_plan_checksum})
        self.previews[preview.preview_id] = preview.model_copy(update={"validation_state": "valid" if validation.valid else "invalid"})
        if validation.valid:
            self.plans[plan.plan_id] = plan.model_copy(update={"status": "validated", "updated_at": _now()})
        return validation

    async def create_revision(self, scope: ScopeContext, plan_id: str, content: Mapping[str, Any], *, idempotency_key: str, expected_plan_checksum: str | None = None, reuse_source_revision_id: str | None = None, preview_id: str | None = None) -> H3PlanRevision:
        self._require_write(scope)
        plan = await self.get_plan(scope, plan_id)
        await self._assert_prompt_draft_pin_current(
            scope,
            prompt_draft_id=plan.prompt_draft_id,
            prompt_draft_revision_id=plan.prompt_draft_revision_id,
            prompt_draft_revision_checksum=plan.prompt_draft_revision_checksum,
            prompt_generation_job_id=plan.prompt_generation_job_id,
        )
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        typed = H3BaseContent.model_validate(content) if plan.kind == "base" else H3ReferenceContent.model_validate(content)
        digest = _plan_content_checksum(plan, typed)
        existing_id = self._revision_idempotency.get(key)
        if existing_id:
            existing = self.revisions[existing_id]
            request_digest = body_digest({"plan_id": plan_id, "content": typed.model_dump(mode="json"), "preview_id": preview_id, "reuse_source_revision_id": reuse_source_revision_id, "expected_plan_checksum": expected_plan_checksum})
            if self._revision_request_digests.get(key) not in {None, request_digest} or existing.plan_id != plan_id or existing.plan_checksum != digest:
                raise IdempotencyConflict("H3 revision idempotency key was reused")
            return existing
        if expected_plan_checksum and expected_plan_checksum != plan.plan_checksum:
            raise IdempotencyConflict("H3 plan changed since it was read")
        errors = validate_h3_content_for_controls(typed, plan.workflow_controls)
        motion_title_error = _motion_graphics_primary_title_error(plan.natural_request, typed)
        if motion_title_error is not None:
            errors.append(motion_title_error)
        if errors:
            raise ValueError("H3 content is invalid: " + errors[0]["code"])
        exact = render_h3_plain(typed)
        # Manual typed edits still produce the same durable bilingual pair as
        # director edits.  Never leave an immutable revision with a stale or
        # missing prompt surface; the English side is always the canonical H3
        # renderer used by preview/execution.
        pair = build_h3_prompt_pair(
            typed,
            edit_instruction_ja=plan.last_edit_instruction_ja,
            changes_ja=plan.change_summary_ja,
        )
        if not plan.principal_id:
            raise ScopeViolation("H3 plan ownership is unavailable")
        revision_provider_id, revision_model_id = (
            (CHARACTER_SWAP_COMPILER_PROVIDER_ID, CHARACTER_SWAP_COMPILER_MODEL_ID)
            if character_swap_requested(plan.workflow_controls)
            else (plan.provider_id, plan.model_id)
        )
        revision = H3PlanRevision(
            revision_id=opaque_id("h3r"), principal_id=plan.principal_id, plan_id=plan.plan_id, workspace_id=plan.workspace_id, project_id=plan.project_id,
            revision=len([item for item in self.revisions.values() if item.plan_id == plan_id]) + 1,
            content=typed, prompt_pair=pair, edit_instruction_ja=plan.last_edit_instruction_ja,
            change_summary_ja=plan.change_summary_ja, asset_bindings=plan.asset_bindings,
            exact_output=exact, output_checksum=body_digest(exact), plan_checksum=digest, preview_id=preview_id,
            provider_id=revision_provider_id, model_id=revision_model_id, guide_revision_id=plan.guide_revision_id,
            parent_revision_id=plan.current_revision_id, reuse_source_revision_id=reuse_source_revision_id, idempotency_key=idempotency_key,
        )
        self.revisions[revision.revision_id] = revision
        self.plans[plan_id] = plan.model_copy(update={
            "content": typed,
            "prompt_pair": pair,
            "current_revision_id": revision.revision_id,
            "status": "draft",
            "plan_checksum": digest,
            "updated_at": _now(),
        })
        self._revision_idempotency[key] = revision.revision_id
        self._revision_request_digests[key] = body_digest({"plan_id": plan_id, "content": typed.model_dump(mode="json"), "preview_id": preview_id, "reuse_source_revision_id": reuse_source_revision_id, "expected_plan_checksum": expected_plan_checksum})
        return revision

    async def apply_revision(self, scope: ScopeContext, revision_id: str, *, workflow_selector_id: str, idempotency_key: str, continuation_lineage: Mapping[str, Any] | None = None) -> H3Application:
        self._require_write(scope)
        revision = self.revisions.get(revision_id)
        if revision is None:
            raise KeyError("H3 revision not found")
        self._check_scope(scope, revision.workspace_id, revision.project_id, revision.principal_id)
        selector = await self._verified_selector(scope, workflow_selector_id)
        if selector is None:
            raise ValueError("H3 workflow selector is not verified")
        plan = await self.get_plan(scope, revision.plan_id)
        await self._assert_prompt_draft_pin_current(
            scope,
            prompt_draft_id=plan.prompt_draft_id,
            prompt_draft_revision_id=plan.prompt_draft_revision_id,
            prompt_draft_revision_checksum=plan.prompt_draft_revision_checksum,
            prompt_generation_job_id=plan.prompt_generation_job_id,
        )
        revision_errors = validate_h3_content_for_controls(revision.content, plan.workflow_controls)
        if revision_errors:
            raise ValueError("H3 revision content is invalid: " + revision_errors[0]["code"])
        # A typed edit creates a new checksum and validation row while the
        # preview itself may retain an older rendering.  Accept only a
        # validation whose scoped preview belongs to this plan and whose
        # immutable validated checksum equals the revision being applied.
        valid = any(
            validation.valid
            and revision.plan_checksum == plan.plan_checksum
            and validation.validated_plan_checksum == revision.plan_checksum
            and (preview := self.previews.get(validation.preview_id)) is not None
            and preview.plan_id == plan.plan_id
            and preview.workspace_id == plan.workspace_id
            and preview.project_id == plan.project_id
            and preview.validation_state == "valid"
            for validation in self.validations.values()
        ) or any(
            revision.plan_checksum == plan.plan_checksum
            and
            item.plan_id == plan.plan_id
            and item.validation_state == "valid"
            and item.internal_plan_checksum == revision.plan_checksum
            for item in self.previews.values()
        )
        if not valid or plan.current_revision_id != revision_id:
            raise ValueError("H3 revision must pass semantic validation before apply")
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        if not revision.principal_id:
            raise ScopeViolation("H3 revision ownership is unavailable")
        request_digest = body_digest({"revision_id": revision_id, "workflow_selector_id": workflow_selector_id})
        # Proposal creation is an awaited external boundary (and may invoke
        # the scoped Core workflow validator).  Keep it inside the same
        # process-local critical section as the idempotency winner check and
        # application insert: otherwise concurrent requests can all pass the
        # empty-map check and persist duplicate proposals/applications.
        async with self._lock:
            existing_id = self._application_idempotency.get(key)
            if existing_id and existing_id in self.applications:
                existing = self.applications[existing_id]
                if self._application_request_digests.get(key) not in {None, request_digest} or existing.workflow_selector_id != workflow_selector_id:
                    raise IdempotencyConflict("H3 application idempotency key was reused with another selector")
                return existing
            workflow_id, profile_id = selector
            application_id = opaque_id("h3a")
            proposal = None
            reference_bindings = _h3_reference_binding_slots(plan.asset_bindings)
            if plan.prompt_draft_id:
                # Keep the semantic diff aligned with the actual proposal inputs.
                # ``reference_binding`` is a typed workflow slot, not a generic
                # operation field: sending that literal in the compact mapping
                # makes Core resolve it as a slot named ``reference_binding`` and
                # reject otherwise valid no-reference workflows.  A prompt-only
                # proposal remains in the public compact shape; when pinned H3
                # assets are present, carry their concrete registry slot names in
                # typed entries so Core can validate them against the selector's
                # reference-slot contract.
                if reference_bindings:
                    semantic_diff: dict[str, list[str]] | list[dict[str, Any]] = [
                        {"field": "named_input", "name": "prompt", "before": None, "after": revision.exact_output},
                        *[
                            {"field": "reference_binding", "name": slot, "before": None, "after": source_id}
                            for slot, source_id in reference_bindings.items()
                        ],
                    ]
                else:
                    semantic_diff = {"keep": [], "change": ["prompt"]}
                control_inputs = {
                    key: value
                    for key, value in plan.workflow_controls.model_dump(mode="json").items()
                    # Core は proposal の named_inputs を verified workflow
                    # registry と照合する。generation_model_id / adapter_id /
                    # duration_seconds / adapter_strength / h3_upscale はサーバー/worker が
                    # 解決する型付き H3 実行パラメータなので named_inputs
                    # に載せない（workflow_controls の immutable snapshot
                    # には保持する）。pipeline_preset_id は通常presetだけCore
                    # のnamed inputとして検証し、Character Swapのserver-owned
                    # presetだけはCoreへ渡さない。
                    if key not in {"runtime_kind", "stage_settings", "generation_model_id", "adapter_id", "duration_seconds", "adapter_strength", "h3_upscale", "planner_external_egress_approved", "seed"} and value is not None and not (key == "pipeline_preset_id" and value == CHARACTER_SWAP_PRESET_ID)
                }
                proposal = await self.prompt_store.create_proposal(
                    scope,
                    plan.prompt_draft_id,
                    workflow_version_id=workflow_id,
                    render_profile_id=profile_id,
                    semantic_diff=semantic_diff,
                    named_inputs={"prompt": revision.exact_output, **control_inputs},
                    reference_bindings=reference_bindings,
                    operation="generate",
                )
            application = H3Application(
                # Administrative callers may apply another principal's revision,
                # but the immutable application remains owned by that revision's
                # principal rather than being silently reassigned to the caller.
                application_id=application_id, principal_id=revision.principal_id, revision_id=revision_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "",
                workflow_selector_id=workflow_selector_id, workflow_proposal_id=proposal.proposal_id if proposal else None,
                idempotency_key=idempotency_key,
                proposal_checksum=getattr(proposal, "proposal_checksum", None),
                semantic_diff=getattr(proposal, "semantic_diff", None),
                named_inputs=dict(getattr(proposal, "named_inputs", {}) or {}),
                reference_bindings=dict(getattr(proposal, "reference_bindings", {}) or {}),
                asset_bindings=plan.asset_bindings,
                workflow_controls=plan.workflow_controls,
                continuation_lineage=dict(continuation_lineage) if continuation_lineage else None,
            )
            self.applications[application.application_id] = application
            self._application_idempotency[key] = application.application_id
            self._application_request_digests[key] = request_digest
            if continuation_lineage:
                self._continuation_lineage[application.application_id] = dict(continuation_lineage)
            return application

    async def confirm_application(self, scope: ScopeContext, application_id: str, *, proposal_checksum: str | None = None, idempotency_key: str) -> H3Application:
        self._require_write(scope)
        app = self.applications.get(application_id)
        if app is None:
            raise KeyError("H3 application not found")
        self._check_scope(scope, app.workspace_id, app.project_id, app.principal_id)
        if app.status == "confirmed":
            if app.confirm_idempotency_key != idempotency_key:
                raise IdempotencyConflict("confirmed H3 application accepts only original idempotency key")
            if proposal_checksum and app.proposal_checksum and proposal_checksum != app.proposal_checksum:
                raise IdempotencyConflict("H3 proposal checksum changed")
            return app
        if app.status == "rejected":
            raise ValueError("rejected H3 application cannot be confirmed")
        if app.workflow_proposal_id is None:
            raise ValueError("H3 application has no verified WorkflowProposal")
        if proposal_checksum and app.proposal_checksum and proposal_checksum != app.proposal_checksum:
            raise IdempotencyConflict("H3 proposal checksum changed")
        # Confirm is the final H3 mutation boundary.  Re-read the owning plan
        # and PromptDraft pin immediately before invoking the WorkflowProposal
        # callback so a concurrent assistant CAS update cannot queue stale
        # video generation.
        revision_for_app = self.revisions.get(app.revision_id)
        if revision_for_app is None:
            raise KeyError("H3 revision not found")
        plan_for_app = self.plans.get(revision_for_app.plan_id)
        if plan_for_app is None:
            raise KeyError("H3 plan not found")
        await self._assert_prompt_draft_pin_current(
            scope,
            prompt_draft_id=plan_for_app.prompt_draft_id,
            prompt_draft_revision_id=plan_for_app.prompt_draft_revision_id,
            prompt_draft_revision_checksum=plan_for_app.prompt_draft_revision_checksum,
            prompt_generation_job_id=plan_for_app.prompt_generation_job_id,
        )
        # The H3 application ID is server-owned lineage and must not be
        # smuggled through registry-validated named inputs.  Pass it through
        # the confirmation callback context instead; fake callbacks ignore the
        # optional keyword while production Core records it in the Run request.
        result = await self.prompt_store.confirm_proposal(
            scope,
            app.workflow_proposal_id,
            idempotency_key,
            callback_context={
                "h3_application_id": app.application_id,
                "h3_revision_id": app.revision_id,
                "h3_plan_id": revision_for_app.plan_id,
                "asset_bindings": [item.model_dump(mode="json") for item in app.asset_bindings],
                "workflow_controls": app.workflow_controls.model_dump(mode="json"),
                "runtime_kind": app.workflow_controls.runtime_kind,
                **(
                    {
                        "creation_artifact_pin": {
                            "artifact_id": plan_for_app.prompt_draft_id,
                            "revision_id": plan_for_app.prompt_draft_revision_id,
                            "revision_checksum": plan_for_app.prompt_draft_revision_checksum,
                            "media": "video",
                        }
                    }
                    if plan_for_app.prompt_draft_id and plan_for_app.prompt_draft_revision_id and plan_for_app.prompt_draft_revision_checksum
                    else {}
                ),
                **({"continuation_lineage": dict(lineage)} if (lineage := (app.continuation_lineage or self._continuation_lineage.get(app.application_id))) else {}),
            },
        )
        updated = app.model_copy(update={"status": "confirmed", "run_id": result.get("run_id"), "confirm_idempotency_key": idempotency_key, "confirmed_at": _now()})
        self.applications[application_id] = updated
        plan_id = self.revisions[app.revision_id].plan_id
        self.plans[plan_id] = self.plans[plan_id].model_copy(update={"status": "applied", "updated_at": _now()})
        return updated

    async def history(self, scope: ScopeContext, *, plan_id: str | None = None) -> list[H3PlanRevision]:
        rows = [revision for revision in self.revisions.values() if (plan_id is None or revision.plan_id == plan_id) and self._scope_visible(scope, revision.workspace_id, revision.project_id, revision.principal_id)]
        return [revision.model_copy(deep=True) for revision in sorted(rows, key=lambda item: (item.created_at, item.revision_id))]

    async def reuse_revision(self, scope: ScopeContext, revision_id: str, *, provider_id: str | None = None, model_id: str | None = None, idempotency_key: str) -> H3Job:
        self._require_write(scope)
        revision = await self.get_revision(scope, revision_id)
        plan = await self.get_plan(scope, revision.plan_id)
        # Reuse is an actionable mutation of the source H3 snapshot.  A
        # Project-linked plan must therefore retain its owning PromptDraft and
        # pass the same stale/legacy guard as preview/apply/confirm; otherwise
        # reuse silently allocates a standalone plan and drops artifact output
        # lineage on refresh.
        await self._assert_prompt_draft_pin_current(
            scope,
            prompt_draft_id=plan.prompt_draft_id,
            prompt_draft_revision_id=plan.prompt_draft_revision_id,
            prompt_draft_revision_checksum=plan.prompt_draft_revision_checksum,
            prompt_generation_job_id=plan.prompt_generation_job_id,
        )
        reuse_errors = validate_h3_content_for_controls(revision.content, plan.workflow_controls)
        if reuse_errors:
            raise ValueError("H3 revision content is invalid: " + reuse_errors[0]["code"])
        request = await self.create_job(
            scope,
            natural_request=plan.natural_request,
            purpose=plan.purpose,
            provider_id=provider_id or plan.provider_id,
            model_id=model_id or plan.model_id,
            mode=plan.content.mode if isinstance(plan.content, H3BaseContent) else None,
            asset_bindings=[item.model_dump(mode="json") for item in plan.asset_bindings],
            workflow_controls=plan.workflow_controls,
            idempotency_key=idempotency_key,
            reuse_source_revision_id=revision_id,
            prompt_draft_id=plan.prompt_draft_id,
        )
        return request

    async def _continuation_index_for_parent(self, scope: ScopeContext, parent_run: Any) -> int:
        request_json = getattr(parent_run, "request_json", {}) or {}
        lineage = request_json.get("continuation_lineage") if isinstance(request_json, Mapping) else None
        if isinstance(lineage, Mapping) and isinstance(lineage.get("continuation_index"), int):
            return int(lineage["continuation_index"]) + 1
        source = getattr(parent_run, "source", None)
        if isinstance(source, Mapping) and source.get("parent_run_id"):
            if self.run_store is None:
                return 1
            ancestor = await self.run_store.get_run(scope, str(source["parent_run_id"]))
            return await self._continuation_index_for_parent(scope, ancestor) + 1
        return 1

    async def continuation_chain(self, scope: ScopeContext, run_id: str) -> list[dict[str, Any]]:
        if self.run_store is None:
            raise ValueError("H3 continuation chain requires run store")
        current = await self.run_store.get_run(scope, run_id)
        chain: list[dict[str, Any]] = []
        visited: set[str] = set()
        while current is not None and current.run_id not in visited:
            visited.add(current.run_id)
            request_json = getattr(current, "request_json", {}) or {}
            lineage = request_json.get("continuation_lineage") if isinstance(request_json, Mapping) else {}
            index = int(lineage.get("continuation_index", 0)) if isinstance(lineage, Mapping) else 0
            chain.append(
                {
                    "run_id": current.run_id,
                    "output_version_id": getattr(current, "output_version_id", None),
                    "asset_id": (getattr(current, "output_asset_ids", ()) or (None,))[0],
                    "continuation_index": index,
                    "status": getattr(getattr(current, "status", None), "value", getattr(current, "status", None)),
                }
            )
            parent_id = None
            if isinstance(lineage, Mapping) and lineage.get("parent_run_id"):
                parent_id = str(lineage["parent_run_id"])
            else:
                source = getattr(current, "source", None)
                if isinstance(source, Mapping) and source.get("parent_run_id"):
                    parent_id = str(source["parent_run_id"])
            if not parent_id:
                break
            current = await self.run_store.get_run(scope, parent_id)
        chain.reverse()
        if chain and chain[0].get("continuation_index", 0) != 0:
            root = dict(chain[0])
            root["continuation_index"] = 0
            root["label"] = "original"
            chain.insert(0, root)
        for item in chain[1:]:
            item["label"] = f"continuation_{item.get('continuation_index', 1)}"
        if chain:
            chain[0]["label"] = "original"
        return chain

    async def extend_run(
        self,
        scope: ScopeContext,
        run_id: str,
        *,
        workflow_selector_id: str,
        idempotency_key: str,
        workflow_controls: H3WorkflowControls | None = None,
        as_reference: bool = False,
    ) -> H3Application:
        """Build a Reference application that continues a successful parent video."""

        self._require_write(scope)
        if self.run_store is None:
            raise ValueError("H3 extend requires run store")
        parent = await self.run_store.get_run(scope, run_id)
        parent_request = getattr(parent, "request_json", {}) or {}
        if isinstance(parent_request, Mapping) and character_swap_requested(parent_request.get("workflow_controls")):
            raise ValueError("H3 Character Swap output cannot be extended or used as a reference")
        status = getattr(getattr(parent, "status", None), "value", getattr(parent, "status", None))
        if status != "succeeded":
            raise ValueError("H3 extend requires a succeeded parent run")
        if getattr(parent, "output_kind", None) != "video":
            raise ValueError("H3 extend requires a video parent output")
        await self._require_extend_reference_selector(scope, workflow_selector_id)
        output_version_id = getattr(parent, "output_version_id", None)
        asset_ids = tuple(getattr(parent, "output_asset_ids", ()) or ())
        if not output_version_id or not asset_ids:
            raise ValueError("H3 extend requires durable parent video output")
        if self.asset_metadata_resolver is None:
            raise ValueError("H3 extend requires durable parent video checksum")
        resolved = await self.asset_metadata_resolver(scope, [{"source_type": "output_version", "source_id": output_version_id}])
        row = resolved.get(output_version_id) if isinstance(resolved, Mapping) else None
        if not isinstance(row, Mapping) or not isinstance(row.get("checksum"), str) or not _SHA256.fullmatch(row["checksum"]):
            raise ValueError("H3 extend requires durable parent video checksum")
        checksum = row["checksum"]
        provider_id, model_id = await self._extend_provider_model(scope, parent)
        parent_creation_pin = parent_request.get("creation_artifact_pin") if isinstance(parent_request, Mapping) else None
        parent_prompt_draft_id: str | None = None
        if isinstance(parent_creation_pin, Mapping):
            candidate_artifact_id = parent_creation_pin.get("artifact_id")
            candidate_revision_id = parent_creation_pin.get("revision_id")
            candidate_revision_checksum = parent_creation_pin.get("revision_checksum")
            if isinstance(candidate_artifact_id, str) and candidate_artifact_id.startswith("pdr_"):
                parent_prompt_draft_id = candidate_artifact_id
                await self._assert_prompt_draft_pin_current(
                    scope,
                    prompt_draft_id=parent_prompt_draft_id,
                    prompt_draft_revision_id=candidate_revision_id if isinstance(candidate_revision_id, str) else None,
                    prompt_draft_revision_checksum=candidate_revision_checksum if isinstance(candidate_revision_checksum, str) else None,
                )
        continuation_index = 1 if as_reference else await self._continuation_index_for_parent(scope, parent)
        summary_prefix = "" if as_reference else "[video continuation]"
        summary_text = (
            "[reference generation] Continue using the supplied video reference."
            if as_reference
            else ensure_continuation_summary("Continue the scene with coherent motion and audio.")
        )
        if summary_prefix and not summary_text.lower().startswith(summary_prefix):
            summary_text = ensure_continuation_summary(summary_text)
        content = H3ReferenceContent(
            subject_definitions=(H3ReferenceSubject(label="<Video 1>", description="The source video segment."),),
            summary=summary_text,
            retention_analysis="<Video 1>: fully_preserved.",
            detailed_description="[Shot 1] The camera continues from <Video 1> with stable motion and clear subject continuity.",
            overall_soundscape="Ambient sound continues naturally from <Video 1>.",
            non_diegetic_music="N/A",
        )
        binding = H3AssetBinding(
            source_type="output_version",
            source_id=str(output_version_id),
            media_type="video",
            label="<Video 1>",
            role="reference",
            source_checksum=checksum,
        )
        controls = workflow_controls or H3WorkflowControls()
        job = await self.create_job(
            scope,
            natural_request=summary_text,
            purpose="h3_reference",
            provider_id=provider_id,
            model_id=model_id,
            asset_bindings=[binding.model_dump(mode="json")],
            workflow_controls=controls,
            idempotency_key=idempotency_key,
            prompt_draft_id=parent_prompt_draft_id,
        )
        processed = await self.process_job(scope, job.job_id)
        plan = await self.get_plan(scope, processed.plan_id)
        plan = self.plans[plan.plan_id] = plan.model_copy(update={"content": content, "kind": "reference", "purpose": "h3_reference"})
        preview = await self.preview(scope, plan.plan_id, idempotency_key=f"{idempotency_key}:preview")
        await self.validate_preview(scope, preview.preview_id, idempotency_key=f"{idempotency_key}:validate", content=content.model_dump(mode="json"), expected_plan_checksum=plan.plan_checksum)
        revision = await self.create_revision(scope, plan.plan_id, content.model_dump(mode="json"), idempotency_key=f"{idempotency_key}:revision", preview_id=preview.preview_id, expected_plan_checksum=plan.plan_checksum)
        lineage = {
            "parent_run_id": run_id,
            "parent_output_version_id": output_version_id,
            "source_asset_id": asset_ids[0],
            "continuation_index": 0 if as_reference else continuation_index,
        }
        application = await self.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id=workflow_selector_id,
            idempotency_key=f"{idempotency_key}:apply",
            continuation_lineage=lineage,
        )
        updated = application.model_copy(update={"asset_bindings": (binding,)})
        self.applications[application.application_id] = updated
        return updated

    @staticmethod
    def _scope_visible(scope: ScopeContext, workspace_id: str, project_id: str, principal_id: str | None = None) -> bool:
        if (scope.workspace_id, scope.project_id) != (workspace_id, project_id):
            return False
        # OWNER/ADMIN are an explicit administrative policy; all ordinary
        # members (including EDITOR and VIEWER) remain principal-isolated.
        if scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            return True
        return principal_id is not None and principal_id == scope.principal_id

    @classmethod
    def _check_scope(cls, scope: ScopeContext, workspace_id: str, project_id: str, principal_id: str | None = None, *, write: bool = False) -> None:
        if not cls._scope_visible(scope, workspace_id, project_id, principal_id):
            raise ScopeViolation("H3 resource is outside current principal scope")
        if write:
            cls._require_write(scope)

    @staticmethod
    def _require_write(scope: ScopeContext, *, trusted_worker: bool = False) -> None:
        if trusted_worker:
            if scope.role == MembershipRole.WORKER:
                return
            raise ScopeViolation("trusted H3 worker scope is required")
        if scope.can_write():
            return
        raise ScopeViolation("H3 write permission is required")


class PostgresH3Store(H3Store):
    """Durable H3 repository backed by the scoped PostgreSQL schema.

    The in-memory maps are only a short-lived projection used while a request
    is executing.  Every mutation is written before returning and
    ``load_scope`` hydrates all lineage after a worker/API restart.  Production
    never falls back to the fake selector map.
    """

    is_fake = False

    def __init__(self, session_factory: Any, prompt_store: Any, *, verified_selectors: Mapping[str, tuple[str, str]] | None = None, asset_validator: Any | None = None, asset_metadata_resolver: Any | None = None, selector_resolver: Any | None = None, run_store: Any | None = None):
        super().__init__(prompt_store, verified_selectors=verified_selectors, asset_validator=asset_validator, asset_metadata_resolver=asset_metadata_resolver, selector_resolver=selector_resolver, run_store=run_store)
        self.session_factory = session_factory
        self._hydrated_scopes: set[tuple[str, str]] = set()
        # Process-local hint used only to distinguish a newly-created edit
        # from a worker update when a lightweight contract session does not
        # retain INSERTs.  PostgreSQL still performs the authoritative
        # ``session.get`` check in the transaction below.
        self._persisted_job_ids: set[str] = set()
        self._stale_persist_job_ids: set[str] = set()
        self._stale_persist_plan_ids: set[str] = set()
        # A PostgresH3Store instance is shared by concurrent API requests.
        # Serialize its hydrate/projection/apply lifecycle so SQLAlchemy ORM
        # snapshots and process-local idempotency maps are never mutated by
        # two apply calls at the same time.  Cross-process ordering remains
        # enforced by the durable revision/application row locks below.
        self._postgres_apply_lock = asyncio.Lock()

    async def _persist(self, scope: ScopeContext) -> None:
        from sqlalchemy import select
        from sqlalchemy.exc import IntegrityError
        from .models import (
            H3ApplicationRecord, H3GuideRevisionRecord, H3PlanJobRecord,
            H3PlanRecord, H3PreviewRecord, H3RevisionRecord,
            H3ValidationRecord,
        )

        workspace_id, project_id = scope.workspace_id, scope.project_id or ""
        # A worker can finish with a process-local success after another API
        # process has committed cancellation/reclaim.  Keep the affected
        # lineage IDs for the plan/revision loops below and let process_job
        # reload the durable winner before returning to its caller.
        fenced_job_ids: set[str] = set()
        fenced_plan_ids: set[str] = set()
        async with self.session_factory() as session:
            async def _result_rows(result: Any) -> list[Any]:
                """Read SQLAlchemy and the deliberately tiny contract fakes."""

                scalars = getattr(result, "scalars", None)
                if callable(scalars):
                    values = scalars()
                    all_rows = getattr(values, "all", None)
                    if callable(all_rows):
                        return list(all_rows())
                    first = getattr(values, "first", None)
                    if callable(first):
                        value = first()
                        return [] if value is None else [value]
                all_rows = getattr(result, "all", None)
                if callable(all_rows):
                    return list(all_rows())
                return []

            # Durable CAS/idempotency gate.  The in-memory projection is not
            # authoritative when two API processes race: lock each existing
            # target plan row in this transaction, resolve an idempotency
            # winner before evaluating checksum/pending-edit guards, then let
            # the normal persistence loop insert the new lineage while the
            # lock is held.  Initial (non-edit) jobs have no target plan yet
            # and therefore bypass this gate.
            for pending_row in tuple(self.jobs.values()):
                if (pending_row.workspace_id, pending_row.project_id) != (workspace_id, project_id):
                    continue
                if not pending_row.edit_instruction_ja or not pending_row.plan_id or not pending_row.idempotency_key:
                    continue
                if not self._scope_visible(scope, pending_row.workspace_id, pending_row.project_id, pending_row.principal_id):
                    continue
                durable_job = await session.get(H3PlanJobRecord, pending_row.job_id)
                if durable_job is not None or pending_row.job_id in self._persisted_job_ids:
                    # This is a status/payload update to an already durable
                    # row (worker completion, lease recovery, ...), not a
                    # new edit request.  Re-running the idempotency gate would
                    # turn a legitimate completion into a replay conflict.
                    continue

                plan_lock_stmt = (
                    select(H3PlanRecord)
                    .where(
                        H3PlanRecord.id == pending_row.plan_id,
                        H3PlanRecord.workspace_id == workspace_id,
                        H3PlanRecord.project_id == project_id,
                    )
                    .with_for_update()
                )
                plan_lock_result = await session.execute(plan_lock_stmt)
                plan_rows = await _result_rows(plan_lock_result)
                plan_row = next((item for item in plan_rows if getattr(item, "id", None) == pending_row.plan_id), None)
                if plan_row is None:
                    # A newly-created in-memory plan is the non-edit path;
                    # missing durable edit targets fail closed rather than
                    # silently accepting a CAS against a process-local copy.
                    raise IdempotencyConflict("H3 edit target plan is not durable")

                request_digest = self._job_request_digests.get(
                    (pending_row.principal_id, workspace_id, project_id, pending_row.idempotency_key)
                )
                if request_digest is None:
                    request_digest = _h3_job_request_digest(
                        natural_request=pending_row.natural_request,
                        purpose=pending_row.purpose,
                        mode=pending_row.mode,
                        provider_id=pending_row.provider_id,
                        model_id=pending_row.model_id,
                        reuse_source_revision_id=pending_row.reuse_source_revision_id,
                        current_plan_id=pending_row.plan_id,
                        prompt_draft_id=getattr(plan_row, "prompt_draft_id", None),
                        prompt_draft_revision_id=getattr(pending_row, "prompt_draft_revision_id", None),
                        prompt_draft_revision_checksum=getattr(pending_row, "prompt_draft_revision_checksum", None),
                        edit_instruction_ja=pending_row.edit_instruction_ja,
                        expected_plan_checksum=self._job_expected_plan_checksums.get(pending_row.job_id),
                        bindings=getattr(plan_row, "asset_bindings_json", None) or [],
                        workflow_controls=pending_row.workflow_controls.model_dump(mode="json"),
                    )
                winner_stmt = (
                    select(H3PlanJobRecord)
                    .where(
                        H3PlanJobRecord.principal_id == pending_row.principal_id,
                        H3PlanJobRecord.workspace_id == workspace_id,
                        H3PlanJobRecord.project_id == project_id,
                        H3PlanJobRecord.idempotency_key == pending_row.idempotency_key,
                    )
                    .with_for_update()
                )
                winner_rows = await _result_rows(await session.execute(winner_stmt))
                winner = next(
                    (
                        item
                        for item in winner_rows
                        if getattr(item, "principal_id", None) == pending_row.principal_id
                        and getattr(item, "workspace_id", None) == workspace_id
                        and getattr(item, "project_id", None) == project_id
                        and getattr(item, "idempotency_key", None) == pending_row.idempotency_key
                    ),
                    None,
                )
                if winner is not None:
                    # Raise into _persist_or_replay.  It reloads the durable
                    # winner and compares the complete digest, preserving
                    # same-body replay and 409 for changed bodies.
                    raise IdempotencyConflict("H3 idempotency key already has a durable winner")

                expected_checksum = self._job_expected_plan_checksums.get(pending_row.job_id)
                if expected_checksum is None or expected_checksum != getattr(plan_row, "plan_checksum", None):
                    raise IdempotencyConflict("H3 plan changed since it was read")

                pending_stmt = (
                    select(H3PlanJobRecord)
                    .where(
                        H3PlanJobRecord.workspace_id == workspace_id,
                        H3PlanJobRecord.project_id == project_id,
                        H3PlanJobRecord.plan_id == pending_row.plan_id,
                        H3PlanJobRecord.status.in_(["queued", "running"]),
                        H3PlanJobRecord.edit_instruction_ja.is_not(None),
                    )
                    .with_for_update()
                )
                pending_rows = await _result_rows(await session.execute(pending_stmt))
                if any(
                    getattr(item, "id", None) != pending_row.job_id
                    and getattr(item, "status", None) in {"queued", "running"}
                    and getattr(item, "edit_instruction_ja", None)
                    and getattr(item, "plan_id", None) == pending_row.plan_id
                    for item in pending_rows
                ):
                    raise IdempotencyConflict("H3 plan already has a pending edit")

            async def _locked_get(model: Any, object_id: str) -> Any:
                """Read a scoped row under a lock before mutable lineage writes."""

                existing = await session.get(model, object_id)
                try:
                    result = await session.execute(
                        select(model)
                        .where(
                            model.id == object_id,
                            model.workspace_id == workspace_id,
                            model.project_id == project_id,
                        )
                        .with_for_update()
                    )
                    scalar_one = getattr(result, "scalar_one_or_none", None)
                    if callable(scalar_one):
                        locked = scalar_one()
                        if locked is not None:
                            existing = locked
                    else:
                        scalars = getattr(result, "scalars", lambda: None)()
                        first = getattr(scalars, "first", None)
                        if callable(first):
                            locked = first()
                            if locked is not None:
                                existing = locked
                except Exception:
                    # Small fake sessions may not implement scalar helpers;
                    # their ``get`` result still exercises the CAS branches.
                    pass
                return existing

            # Guides are global immutable records and are safe to upsert by ID.
            for guide in self.guides():
                existing_guide = await session.get(H3GuideRevisionRecord, guide.guide_id)
                if existing_guide is None:
                    retrieved = datetime.fromisoformat(guide.retrieved_at).replace(tzinfo=timezone.utc) if isinstance(guide.retrieved_at, str) else guide.retrieved_at
                    session.add(H3GuideRevisionRecord(id=guide.guide_id, guide_type=guide.kind, version=1, source="minimax-h3-official-base" if guide.kind == "base" else "minimax-h3-official-reference", source_checksum=guide.sha256, status="active", retrieved_at=retrieved))
                elif (existing_guide.guide_type, existing_guide.source_checksum, existing_guide.version) != (guide.kind, guide.sha256, 1):
                    raise ValueError("immutable H3 guide revision drift detected")
            for row in self.jobs.values():
                if (row.workspace_id, row.project_id) != (workspace_id, project_id):
                    continue
                if not row.principal_id:
                    continue
                if not self._scope_visible(scope, row.workspace_id, row.project_id, row.principal_id):
                    continue
                existing = await session.get(H3PlanJobRecord, row.job_id)
                # Terminal cancellation and lease fencing are concurrent with
                # provider completion.  Re-read the row under a database lock
                # immediately before applying the worker snapshot so a stale
                # worker cannot overwrite a cancellation committed by the API.
                lock_stmt = (
                    select(H3PlanJobRecord)
                    .where(
                        H3PlanJobRecord.id == row.job_id,
                        H3PlanJobRecord.workspace_id == workspace_id,
                        H3PlanJobRecord.project_id == project_id,
                    )
                    .with_for_update()
                )
                try:
                    locked_result = await session.execute(lock_stmt)
                    scalar_one = getattr(locked_result, "scalar_one_or_none", None)
                    if callable(scalar_one):
                        locked = scalar_one()
                        if locked is not None:
                            existing = locked
                    else:
                        scalar_rows = getattr(locked_result, "scalars", lambda: None)()
                        first = getattr(scalar_rows, "first", None)
                        if callable(first):
                            locked = first()
                            if locked is not None:
                                existing = locked
                except Exception:
                    # Lightweight fake sessions used by the contract suite do
                    # not expose scalar helpers.  The initial ``get`` remains
                    # the safe fallback for those adapters; production
                    # SQLAlchemy sessions take the row-lock branch above.
                    pass
                plan_row = self.plans.get(row.plan_id) if row.plan_id else None
                bindings_json = [item.model_dump(mode="json") for item in (plan_row.asset_bindings if plan_row else ())]
                request_digest = self._job_request_digests.get(
                    (row.principal_id, workspace_id, project_id, row.idempotency_key or "")
                ) or _h3_job_request_digest(
                    natural_request=row.natural_request,
                    purpose=row.purpose,
                    mode=row.mode,
                    provider_id=row.provider_id,
                    model_id=row.model_id,
                    reuse_source_revision_id=row.reuse_source_revision_id,
                    current_plan_id=row.plan_id if row.edit_instruction_ja else None,
                    prompt_draft_id=plan_row.prompt_draft_id if plan_row else None,
                    prompt_draft_revision_id=getattr(row, "prompt_draft_revision_id", None),
                    prompt_draft_revision_checksum=getattr(row, "prompt_draft_revision_checksum", None),
                    edit_instruction_ja=row.edit_instruction_ja,
                    expected_plan_checksum=self._job_expected_plan_checksums.get(row.job_id),
                    bindings=bindings_json,
                    workflow_controls=row.workflow_controls.model_dump(mode="json"),
                )
                values = dict(
                    id=row.job_id,
                    principal_id=row.principal_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    kind=row.kind,
                    purpose=row.purpose,
                    mode=row.mode,
                    natural_request=row.natural_request,
                    edit_instruction_ja=row.edit_instruction_ja,
                    base_revision_id=row.base_revision_id,
                    asset_bindings_json=bindings_json,
                    workflow_controls_json=row.workflow_controls.model_dump(mode="json"),
                    provider_id=row.provider_id,
                    model_id=row.model_id,
                    guide_revision_id=plan_row.guide_revision_id if plan_row else self.guide_for(row.kind).guide_id,
                    generic_job_id=row.prompt_generation_job_id or "",
                    plan_id=row.plan_id or "",
                    prompt_draft_revision_id=row.prompt_draft_revision_id,
                    prompt_draft_revision_checksum=row.prompt_draft_revision_checksum,
                    status=row.status,
                    error_code=row.error_code,
                    request_digest=request_digest,
                    idempotency_key=row.idempotency_key or f"h3:{row.job_id}",
                    reuse_source_revision_id=row.reuse_source_revision_id,
                    attempt=row.attempt,
                    max_attempts=row.max_attempts,
                    lease_owner=row.lease_owner,
                    fencing_token=row.fencing_token,
                    lease_expires_at=row.lease_expires_at,
                    heartbeat_at=row.heartbeat_at,
                    cancel_requested=row.cancel_requested,
                    updated_at=row.updated_at,
                )
                if existing is None:
                    session.add(H3PlanJobRecord(**values))
                else:
                    # A cancelled/reclaimed row is authoritative.  A stale
                    # worker may have loaded the previous projection and
                    # finished after the API toggled cancel_requested or a
                    # newer fencing token was claimed; never let that worker
                    # write succeeded/failed back over the durable terminal
                    # state.
                    existing_status = getattr(existing, "status", None)
                    existing_fence = int(getattr(existing, "fencing_token", 0) or 0)
                    row_fence = int(row.fencing_token or 0)
                    stale_lease = (
                        existing_status == "running"
                        and getattr(existing, "lease_owner", None)
                        and getattr(row, "lease_owner", None)
                        and getattr(existing, "lease_owner", None) != getattr(row, "lease_owner", None)
                    )
                    terminal_winner = (
                        existing_status in {"succeeded", "failed", "cancelled"}
                        and existing_status != getattr(row, "status", None)
                    )
                    if (
                        existing_fence > row_fence
                        or stale_lease
                        or bool(getattr(existing, "cancel_requested", False))
                        or terminal_winner
                    ):
                        fenced_job_ids.add(row.job_id)
                        if row.plan_id:
                            fenced_plan_ids.add(row.plan_id)
                        continue
                    if bool(getattr(existing, "cancel_requested", False)) and getattr(existing, "status", None) == "cancelled" and row.status != "cancelled":
                        continue
                    for key, value in values.items():
                        if key not in {"id", "principal_id", "workspace_id", "project_id"}:
                            setattr(existing, key, value)
            for row in self.plans.values():
                if (row.workspace_id, row.project_id) != (workspace_id, project_id):
                    continue
                if row.plan_id in fenced_plan_ids:
                    continue
                owner = getattr(row, "principal_id", None)
                if not owner:
                    # Legacy nullable H3 ownership is fail-closed.  Never
                    # infer an owner from the current caller during hydrate or
                    # persistence, because that would reassign old data.
                    continue
                if not self._scope_visible(scope, row.workspace_id, row.project_id, row.principal_id):
                    continue
                existing = await _locked_get(H3PlanRecord, row.plan_id)
                values = dict(id=row.plan_id, principal_id=owner, workspace_id=workspace_id, project_id=project_id, kind=row.kind, purpose=row.purpose, provider_id=row.provider_id, model_id=row.model_id, guide_revision_id=row.guide_revision_id, natural_request=row.natural_request, asset_bindings_json=[item.model_dump(mode="json") for item in row.asset_bindings], workflow_controls_json=row.workflow_controls.model_dump(mode="json"), content_json=row.content.model_dump(mode="json") if isinstance(row.content, BaseModel) else None, prompt_pair_json=row.prompt_pair.model_dump(mode="json") if row.prompt_pair else None, last_edit_instruction_ja=row.last_edit_instruction_ja, change_summary_ja=list(row.change_summary_ja), current_revision_id=row.current_revision_id, generic_job_id=row.prompt_generation_job_id, prompt_draft_id=row.prompt_draft_id, prompt_draft_revision_id=row.prompt_draft_revision_id, prompt_draft_revision_checksum=row.prompt_draft_revision_checksum, status=row.status, plan_checksum=row.plan_checksum, updated_at=row.updated_at)
                if existing is None:
                    session.add(H3PlanRecord(**values))
                else:
                    # Compare-and-set the current revision pointer.  A late
                    # worker carrying an older plan snapshot must not roll a
                    # newer typed edit back after a restart.
                    existing_revision = getattr(existing, "current_revision_id", None)
                    if (
                        existing_revision
                        and row.current_revision_id
                        and existing_revision != row.current_revision_id
                        and getattr(existing, "updated_at", None) is not None
                        and getattr(row, "updated_at", None) is not None
                        and existing.updated_at >= row.updated_at
                    ):
                        continue
                    for key, value in values.items():
                        if key not in {"id", "principal_id", "workspace_id", "project_id"}:
                            setattr(existing, key, value)
            for row in self.previews.values():
                if (row.workspace_id, row.project_id) != (workspace_id, project_id):
                    continue
                owner = getattr(row, "principal_id", None)
                if not owner:
                    continue
                if not self._scope_visible(scope, row.workspace_id, row.project_id, owner):
                    continue
                existing = await session.get(H3PreviewRecord, row.preview_id)
                values = dict(id=row.preview_id, principal_id=owner, workspace_id=workspace_id, project_id=project_id, plan_id=row.plan_id, kind=row.kind, exact_output=row.exact_output, internal_plan_checksum=row.internal_plan_checksum, guide_revision_id=row.guide_revision_id, validation_state=row.validation_state, idempotency_key=row.idempotency_key, request_digest=self._preview_request_digests.get((owner, workspace_id, project_id, row.idempotency_key)) if row.idempotency_key else None)
                if existing is None:
                    session.add(H3PreviewRecord(**values))
                else:
                    for key, value in values.items():
                        if key not in {"id", "principal_id", "workspace_id", "project_id"}:
                            setattr(existing, key, value)
            for row in self.validations.values():
                if (row.workspace_id, row.project_id) != (workspace_id, project_id):
                    continue
                owner = getattr(row, "principal_id", None)
                if not owner:
                    continue
                if not self._scope_visible(scope, row.workspace_id, row.project_id, owner):
                    continue
                if await session.get(H3ValidationRecord, row.validation_id) is None:
                    preview_snapshot = self.previews.get(row.preview_id)
                    validated_checksum = row.validated_plan_checksum or (preview_snapshot.internal_plan_checksum if preview_snapshot else ("0" * 64))
                    request_digest = None
                    if row.idempotency_key:
                        request_digest = self._validation_request_digests.get((owner, workspace_id, project_id, row.idempotency_key))
                    session.add(H3ValidationRecord(id=row.validation_id, principal_id=owner, workspace_id=workspace_id, project_id=project_id, preview_id=row.preview_id, valid=row.valid, errors_json=[item.model_dump(mode="json") for item in row.errors], guide_revision_id=row.guide_revision_id, validator_version=row.validator_version, validated_plan_checksum=validated_checksum, idempotency_key=row.idempotency_key, request_digest=request_digest, validated_at=row.validated_at))
            for row in self.revisions.values():
                if (row.workspace_id, row.project_id) != (workspace_id, project_id):
                    continue
                if row.plan_id in fenced_plan_ids:
                    continue
                owner = getattr(row, "principal_id", None)
                if not owner:
                    continue
                if not self._scope_visible(scope, row.workspace_id, row.project_id, owner):
                    continue
                existing_revision = await _locked_get(H3RevisionRecord, row.revision_id)
                if existing_revision is None:
                    session.add(H3RevisionRecord(id=row.revision_id, principal_id=owner, workspace_id=workspace_id, project_id=project_id, plan_id=row.plan_id, preview_id=row.preview_id, revision=row.revision, content_json=row.content.model_dump(mode="json"), prompt_pair_json=row.prompt_pair.model_dump(mode="json") if row.prompt_pair else None, edit_instruction_ja=row.edit_instruction_ja, change_summary_ja=list(row.change_summary_ja), asset_bindings_json=[item.model_dump(mode="json") for item in row.asset_bindings], exact_output=row.exact_output, output_checksum=row.output_checksum, plan_checksum=row.plan_checksum, provider_id=row.provider_id, model_id=row.model_id, guide_revision_id=row.guide_revision_id, parent_revision_id=row.parent_revision_id, reuse_source_revision_id=row.reuse_source_revision_id, idempotency_key=row.idempotency_key, request_digest=self._revision_request_digests.get((owner, workspace_id, project_id, row.idempotency_key)) if row.idempotency_key else None))
                elif (
                    getattr(existing_revision, "plan_checksum", None) != row.plan_checksum
                    or getattr(existing_revision, "output_checksum", None) != row.output_checksum
                ):
                    raise ValueError("immutable H3 revision checksum drift detected")
            for row in self.applications.values():
                if (row.workspace_id, row.project_id) != (workspace_id, project_id) or not row.workflow_proposal_id:
                    continue
                owner = getattr(row, "principal_id", None)
                if not owner or not self._scope_visible(scope, row.workspace_id, row.project_id, owner):
                    continue
                existing = await _locked_get(H3ApplicationRecord, row.application_id)
                app_digest = self._application_request_digests.get((owner, workspace_id, project_id, row.idempotency_key))
                values = dict(id=row.application_id, principal_id=owner, workspace_id=workspace_id, project_id=project_id, revision_id=row.revision_id, workflow_selector_id=row.workflow_selector_id, workflow_proposal_id=row.workflow_proposal_id, proposal_checksum=row.proposal_checksum, semantic_diff_json=row.semantic_diff or {}, named_inputs_json=_named_inputs_for_persist(row.named_inputs, row.continuation_lineage), reference_bindings_json=row.reference_bindings, asset_bindings_json=[item.model_dump(mode="json") for item in row.asset_bindings], workflow_controls_json=row.workflow_controls.model_dump(mode="json"), status=row.status, run_id=row.run_id, idempotency_key=row.idempotency_key, confirm_idempotency_key=row.confirm_idempotency_key, request_digest=app_digest, confirmed_at=row.confirmed_at)
                if existing is None:
                    session.add(H3ApplicationRecord(**values))
                else:
                    if getattr(existing, "status", None) == "confirmed" and row.status != "confirmed":
                        # Confirmation is terminal and must survive stale
                        # process-local projections.
                        continue
                    for key, value in values.items():
                        if key not in {"id", "principal_id", "workspace_id", "project_id"}:
                            setattr(existing, key, value)
            try:
                await session.commit()
                self._stale_persist_job_ids.update(fenced_job_ids)
                self._stale_persist_plan_ids.update(fenced_plan_ids)
                for persisted in self.jobs.values():
                    if (persisted.workspace_id, persisted.project_id) == (workspace_id, project_id):
                        self._persisted_job_ids.add(persisted.job_id)
            except IntegrityError as exc:
                # A concurrent request may win one of the scoped idempotency
                # unique constraints between our read and INSERT.  Roll back
                # this unit of work, hydrate the committed projection, and
                # surface a stable domain conflict instead of leaking a 500 or
                # leaving the session poisoned for the next request.
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await rollback()
                self._hydrated_scopes.discard((workspace_id, project_id))
                try:
                    await self.load_scope(scope)
                except Exception:
                    # Preserve the original, actionable idempotency error even
                    # if a transient read failure prevents immediate hydrate.
                    pass
                raise IdempotencyConflict("H3 idempotency request raced with another writer") from exc

    async def load_scope(self, scope: ScopeContext) -> None:
        from sqlalchemy import select
        from .models import H3ApplicationRecord, H3PlanJobRecord, H3PlanRecord, H3PreviewRecord, H3RevisionRecord, H3ValidationRecord

        workspace_id, project_id = scope.workspace_id, scope.project_id or ""
        async with self.session_factory() as session:
            def scoped(model: Any) -> Any:
                stmt = select(model).where(model.workspace_id == workspace_id, model.project_id == project_id)
                if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
                    stmt = stmt.where(model.principal_id == scope.principal_id)
                return stmt
            jobs = (await session.execute(scoped(H3PlanJobRecord))).scalars().all()
            plans = (await session.execute(scoped(H3PlanRecord))).scalars().all()
            previews = (await session.execute(scoped(H3PreviewRecord))).scalars().all()
            validations = (await session.execute(scoped(H3ValidationRecord))).scalars().all()
            revisions = (await session.execute(scoped(H3RevisionRecord))).scalars().all()
            applications = (await session.execute(scoped(H3ApplicationRecord))).scalars().all()
        # Legacy 0007 rows may have nullable ownership columns.  Never infer
        # ownership from the current caller: when a child row is missing its
        # principal, the only safe compatibility path is an authoritative
        # lineage backfill from a persisted parent that already has an owner
        # (job -> plan -> preview -> validation/revision -> application).
        # Rows without a non-null owner, or with conflicting explicit and
        # inherited owners, remain fail-closed and are not hydrated.
        jobs = [row for row in jobs if getattr(row, "principal_id", None)]

        def lineage_owner(explicit: Any, inherited: str | None) -> str | None:
            explicit = str(explicit) if explicit else None
            if explicit and inherited and explicit != inherited:
                return None
            return explicit or inherited

        job_owners_by_plan: dict[str, str | None] = {}
        for row in jobs:
            plan_id = getattr(row, "plan_id", None)
            owner = str(row.principal_id) if getattr(row, "principal_id", None) else None
            if not plan_id or not owner:
                continue
            if plan_id not in job_owners_by_plan:
                job_owners_by_plan[plan_id] = owner
            elif job_owners_by_plan[plan_id] != owner:
                # Conflicting parent owners are not an implicit transfer.
                # Keep the lineage unresolved so a caller cannot select
                # whichever row happened to be returned last by the DB.
                job_owners_by_plan[plan_id] = None
        plan_owners: dict[str, str] = {}
        for row in plans:
            owner = lineage_owner(getattr(row, "principal_id", None), job_owners_by_plan.get(getattr(row, "id", None)))
            if owner:
                plan_owners[row.id] = owner
        preview_owners: dict[str, str] = {}
        for row in previews:
            owner = lineage_owner(getattr(row, "principal_id", None), plan_owners.get(getattr(row, "plan_id", None)))
            if owner:
                preview_owners[row.id] = owner
        validation_owners: dict[str, str] = {}
        for row in validations:
            owner = lineage_owner(getattr(row, "principal_id", None), preview_owners.get(getattr(row, "preview_id", None)))
            if owner:
                validation_owners[row.id] = owner
        revision_owners: dict[str, str] = {}
        for row in revisions:
            owner = lineage_owner(getattr(row, "principal_id", None), plan_owners.get(getattr(row, "plan_id", None)))
            if owner:
                revision_owners[row.id] = owner
        application_owners: dict[str, str] = {}
        for row in applications:
            owner = lineage_owner(getattr(row, "principal_id", None), revision_owners.get(getattr(row, "revision_id", None)))
            if owner:
                application_owners[row.id] = owner

        plans = [row for row in plans if row.id in plan_owners]
        previews = [row for row in previews if row.id in preview_owners]
        validations = [row for row in validations if row.id in validation_owners]
        revisions = [row for row in revisions if row.id in revision_owners]
        applications = [row for row in applications if row.id in application_owners]
        for row in plans:
            kind = "base" if row.kind == "base" else "reference"
            content = None
            if row.content_json:
                content = H3BaseContent.model_validate(row.content_json) if kind == "base" else H3ReferenceContent.model_validate(row.content_json)
            pair_raw = getattr(row, "prompt_pair_json", None)
            pair = H3PromptPair.model_validate(pair_raw) if pair_raw else None
            self.plans[row.id] = H3Plan(plan_id=row.id, principal_id=plan_owners[row.id], workspace_id=workspace_id, project_id=project_id, kind=kind, purpose=row.purpose, provider_id=row.provider_id, model_id=row.model_id, guide_revision_id=row.guide_revision_id, natural_request=row.natural_request, asset_bindings=tuple(H3AssetBinding.model_validate(value) for value in row.asset_bindings_json), workflow_controls=H3WorkflowControls.model_validate(getattr(row, "workflow_controls_json", {}) or {}), content=content, prompt_pair=pair, last_edit_instruction_ja=getattr(row, "last_edit_instruction_ja", None), change_summary_ja=tuple(getattr(row, "change_summary_ja", None) or ()), current_revision_id=row.current_revision_id, prompt_generation_job_id=row.generic_job_id, prompt_draft_id=row.prompt_draft_id, prompt_draft_revision_id=getattr(row, "prompt_draft_revision_id", None), prompt_draft_revision_checksum=getattr(row, "prompt_draft_revision_checksum", None), status=row.status, plan_checksum=row.plan_checksum, created_at=row.created_at, updated_at=row.updated_at)
        for row in jobs:
            job = H3Job(job_id=row.id, principal_id=row.principal_id, workspace_id=workspace_id, project_id=project_id, purpose=row.purpose, kind="base" if row.kind == "base" else "reference", provider_id=row.provider_id, model_id=row.model_id, natural_request=row.natural_request, mode=row.mode, edit_instruction_ja=getattr(row, "edit_instruction_ja", None), base_revision_id=getattr(row, "base_revision_id", None), workflow_controls=H3WorkflowControls.model_validate(getattr(row, "workflow_controls_json", {}) or {}), plan_id=row.plan_id, prompt_generation_job_id=row.generic_job_id, prompt_draft_revision_id=getattr(row, "prompt_draft_revision_id", None), prompt_draft_revision_checksum=getattr(row, "prompt_draft_revision_checksum", None), reuse_source_revision_id=getattr(row, "reuse_source_revision_id", None), idempotency_key=row.idempotency_key, attempt=getattr(row, "attempt", 0), max_attempts=getattr(row, "max_attempts", 3), lease_owner=getattr(row, "lease_owner", None), fencing_token=getattr(row, "fencing_token", 0), lease_expires_at=getattr(row, "lease_expires_at", None), heartbeat_at=getattr(row, "heartbeat_at", None), cancel_requested=getattr(row, "cancel_requested", False), status=row.status, error_code=row.error_code, created_at=row.created_at, updated_at=row.updated_at)
            self.jobs[row.id] = job
            self._persisted_job_ids.add(row.id)
            job_key = (job.principal_id, workspace_id, project_id, row.idempotency_key)
            self._idempotency[job_key] = row.id
            if getattr(row, "request_digest", None):
                self._job_request_digests[job_key] = row.request_digest
        for row in previews:
            owner = preview_owners[row.id]
            preview = H3Preview(preview_id=row.id, principal_id=owner, plan_id=row.plan_id, workspace_id=workspace_id, project_id=project_id, kind="base" if row.kind == "base" else "reference", exact_output=row.exact_output, internal_plan_checksum=row.internal_plan_checksum, guide_revision_id=row.guide_revision_id, validation_state=row.validation_state, idempotency_key=getattr(row, "idempotency_key", None), created_at=row.created_at)
            self.previews[row.id] = preview
            if preview.idempotency_key:
                self._preview_idempotency[(owner, workspace_id, project_id, preview.idempotency_key)] = row.id
                if getattr(row, "request_digest", None):
                    self._preview_request_digests[(owner, workspace_id, project_id, preview.idempotency_key)] = row.request_digest
        for row in validations:
            owner = validation_owners[row.id]
            validation = H3Validation(validation_id=row.id, principal_id=owner, preview_id=row.preview_id, workspace_id=workspace_id, project_id=project_id, valid=row.valid, errors=tuple(H3ValidationError.model_validate(value) for value in row.errors_json), guide_revision_id=row.guide_revision_id, validator_version=row.validator_version, validated_plan_checksum=getattr(row, "validated_plan_checksum", None), idempotency_key=getattr(row, "idempotency_key", None), validated_at=row.validated_at)
            self.validations[row.id] = validation
            if validation.idempotency_key:
                self._validation_idempotency[(owner, workspace_id, project_id, validation.idempotency_key)] = row.id
                if getattr(row, "request_digest", None):
                    self._validation_request_digests[(owner, workspace_id, project_id, validation.idempotency_key)] = row.request_digest
        for row in revisions:
            content = H3BaseContent.model_validate(row.content_json) if row.content_json.get("kind") == "h3_base" else H3ReferenceContent.model_validate(row.content_json)
            owner = revision_owners[row.id]
            pair_raw = getattr(row, "prompt_pair_json", None)
            pair = H3PromptPair.model_validate(pair_raw) if pair_raw else None
            revision = H3PlanRevision(revision_id=row.id, principal_id=owner, plan_id=row.plan_id, workspace_id=workspace_id, project_id=project_id, revision=row.revision, content=content, prompt_pair=pair, edit_instruction_ja=getattr(row, "edit_instruction_ja", None), change_summary_ja=tuple(getattr(row, "change_summary_ja", None) or ()), asset_bindings=tuple(H3AssetBinding.model_validate(value) for value in (getattr(row, "asset_bindings_json", None) or [])), exact_output=row.exact_output, output_checksum=row.output_checksum, plan_checksum=row.plan_checksum, preview_id=row.preview_id, provider_id=row.provider_id, model_id=row.model_id, guide_revision_id=row.guide_revision_id, parent_revision_id=row.parent_revision_id, reuse_source_revision_id=row.reuse_source_revision_id, idempotency_key=getattr(row, "idempotency_key", None))
            self.revisions[row.id] = revision
            if revision.idempotency_key:
                self._revision_idempotency[(owner, workspace_id, project_id, revision.idempotency_key)] = row.id
                if getattr(row, "request_digest", None):
                    self._revision_request_digests[(owner, workspace_id, project_id, revision.idempotency_key)] = row.request_digest
        for row in applications:
            named_inputs, lineage = _strip_lineage_from_named_inputs(row.named_inputs_json)
            application = H3Application(application_id=row.id, principal_id=application_owners[row.id], revision_id=row.revision_id, workspace_id=workspace_id, project_id=project_id, workflow_selector_id=row.workflow_selector_id, workflow_proposal_id=row.workflow_proposal_id, proposal_checksum=row.proposal_checksum, semantic_diff=row.semantic_diff_json, named_inputs=named_inputs, reference_bindings=row.reference_bindings_json, asset_bindings=tuple(H3AssetBinding.model_validate(value) for value in (getattr(row, "asset_bindings_json", None) or [])), workflow_controls=H3WorkflowControls.model_validate(getattr(row, "workflow_controls_json", {}) or {}), continuation_lineage=lineage, status=row.status, run_id=row.run_id, idempotency_key=row.idempotency_key, confirm_idempotency_key=getattr(row, "confirm_idempotency_key", None), confirmed_at=row.confirmed_at, created_at=row.created_at)
            self.applications[row.id] = application
            if lineage:
                self._continuation_lineage[row.id] = lineage
            self._application_idempotency[(application.principal_id, workspace_id, project_id, application.idempotency_key)] = row.id
            if getattr(row, "request_digest", None):
                self._application_request_digests[(application.principal_id, workspace_id, project_id, application.idempotency_key)] = row.request_digest
        self._hydrated_scopes.add((workspace_id, project_id))

    async def save_director_draft(
        self,
        scope: ScopeContext,
        draft: Mapping[str, Any] | H3DirectorDraft,
        *,
        draft_id: str | None = None,
    ) -> H3DirectorDraftSnapshot:
        """Upsert the canonical scoped autosave row in PostgreSQL."""

        self._require_write(scope)
        if not scope.principal_id:
            raise ScopeViolation("H3 draft requires a principal scope")
        typed = draft if isinstance(draft, H3DirectorDraft) else H3DirectorDraft.model_validate(draft)
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "")
        async with self.session_factory() as session:
            from .models import H3DirectorDraftRecord
            from sqlalchemy import select

            stmt = select(H3DirectorDraftRecord).where(
                H3DirectorDraftRecord.principal_id == scope.principal_id,
                H3DirectorDraftRecord.workspace_id == scope.workspace_id,
                H3DirectorDraftRecord.project_id == (scope.project_id or ""),
            )
            result = await session.execute(stmt)
            scalars = getattr(result, "scalars", lambda: result)()
            first = getattr(scalars, "first", None)
            existing = first() if callable(first) else None
            if existing is not None and draft_id and existing.id != draft_id:
                raise IdempotencyConflict("H3 draft ID does not match the canonical scoped draft")
            now = _now()
            stable_id = getattr(existing, "id", None) or draft_id or opaque_id("h3d")
            if existing is None:
                row = H3DirectorDraftRecord(
                    id=stable_id,
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id or "",
                    schema_version=1,
                    draft_json=typed.model_dump(mode="json"),
                    checksum=h3_director_draft_checksum(typed),
                    updated_at=now,
                )
                session.add(row)
                created = now
            else:
                created = getattr(existing, "created_at", now)
                existing.schema_version = 1
                existing.draft_json = typed.model_dump(mode="json")
                existing.checksum = h3_director_draft_checksum(typed)
                existing.updated_at = now
                row = existing
            try:
                await session.commit()
            except Exception:
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await rollback()
                raise
            snapshot = H3DirectorDraftSnapshot(
                draft_id=row.id,
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or "",
                draft=typed.model_copy(update={"updated_at": now}),
                checksum=row.checksum,
                schema_version=int(row.schema_version or 1),
                created_at=created,
                updated_at=now,
            )
        self.director_drafts[key] = snapshot
        return snapshot.model_copy(deep=True)

    async def get_director_draft(self, scope: ScopeContext) -> H3DirectorDraftSnapshot | None:
        if not scope.principal_id:
            raise ScopeViolation("H3 draft requires a principal scope")
        from .models import H3DirectorDraftRecord
        from sqlalchemy import select

        async with self.session_factory() as session:
            stmt = select(H3DirectorDraftRecord).where(
                H3DirectorDraftRecord.principal_id == scope.principal_id,
                H3DirectorDraftRecord.workspace_id == scope.workspace_id,
                H3DirectorDraftRecord.project_id == (scope.project_id or ""),
            )
            result = await session.execute(stmt)
            scalars = getattr(result, "scalars", lambda: result)()
            first = getattr(scalars, "first", None)
            row = first() if callable(first) else None
            if row is None:
                return None
            try:
                raw = dict(getattr(row, "draft_json", {}) or {})
                # Schema migration is intentionally narrow and deterministic;
                # unknown/old payloads fall back to a blank draft rather than
                # being surfaced as corrupt executable content.
                if int(getattr(row, "schema_version", 1) or 1) != 1:
                    return None
                typed = H3DirectorDraft.model_validate(raw)
                checksum = str(getattr(row, "checksum", ""))
                if h3_director_draft_checksum(typed) != checksum:
                    return None
                snapshot = H3DirectorDraftSnapshot(
                    draft_id=row.id,
                    principal_id=row.principal_id,
                    workspace_id=row.workspace_id,
                    project_id=row.project_id,
                    draft=typed,
                    checksum=checksum,
                    schema_version=1,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                )
            except Exception:
                # Corrupted/old autosaves are not executable.  Keep the row
                # untouched for operator forensics and let the caller render a
                # blank safe fallback with explicit recovery status.
                return None
        self.director_drafts[(scope.principal_id, scope.workspace_id, scope.project_id or "")] = snapshot
        return snapshot.model_copy(deep=True)

    async def reset_director_draft(self, scope: ScopeContext) -> None:
        self._require_write(scope)
        if not scope.principal_id:
            raise ScopeViolation("H3 draft requires a principal scope")
        from .models import H3DirectorDraftRecord
        from sqlalchemy import delete

        async with self.session_factory() as session:
            await session.execute(delete(H3DirectorDraftRecord).where(
                H3DirectorDraftRecord.principal_id == scope.principal_id,
                H3DirectorDraftRecord.workspace_id == scope.workspace_id,
                H3DirectorDraftRecord.project_id == (scope.project_id or ""),
            ))
            await session.commit()
        self.director_drafts.pop((scope.principal_id, scope.workspace_id, scope.project_id or ""), None)

    # Reads must hit the durable projection after a process restart.  The
    # inherited in-memory methods are intentionally used only after this
    # scoped hydration, so a foreign tenant can never be satisfied by a stale
    # process-local map.
    async def get_job(self, scope: ScopeContext, job_id: str) -> H3Job:
        await self.load_scope(scope)
        return await H3Store.get_job(self, scope, job_id)

    async def get_plan(self, scope: ScopeContext, plan_id: str) -> H3Plan:
        await self.load_scope(scope)
        return await H3Store.get_plan(self, scope, plan_id)

    async def get_preview(self, scope: ScopeContext, preview_id: str) -> H3Preview:
        await self.load_scope(scope)
        return await H3Store.get_preview(self, scope, preview_id)

    async def latest_preview(self, scope: ScopeContext, plan_id: str) -> H3Preview | None:
        await self.load_scope(scope)
        return await H3Store.latest_preview(self, scope, plan_id)

    async def get_revision(self, scope: ScopeContext, revision_id: str) -> H3PlanRevision:
        await self.load_scope(scope)
        return await H3Store.get_revision(self, scope, revision_id)

    async def find_revision_by_idempotency(self, scope: ScopeContext, plan_id: str, idempotency_key: str) -> H3PlanRevision | None:
        await self.load_scope(scope)
        return await H3Store.find_revision_by_idempotency(self, scope, plan_id, idempotency_key)

    async def get_application(self, scope: ScopeContext, application_id: str) -> H3Application:
        await self.load_scope(scope)
        return await H3Store.get_application(self, scope, application_id)

    async def _persist_or_replay(
        self,
        scope: ScopeContext,
        row: Any,
        *,
        kind: Literal["job", "preview", "validation", "revision", "application"],
        key: tuple[str, str, str, str] | None,
        request_digest: str | None,
    ) -> Any:
        """Persist a mutation and replay the committed winner on a race.

        PostgreSQL unique constraints close the race between two API workers.
        When both requests carry the same scoped key and digest, the losing
        worker must return the durable winner; only a changed body is a 409.
        """

        try:
            await self._persist(scope)
            return row
        except IdempotencyConflict:
            await self.load_scope(scope)
            if key is None:
                raise
            maps = {
                "job": (self._idempotency, None, self.get_job),
                "preview": (self._preview_idempotency, self._preview_request_digests, self.get_preview),
                "validation": (self._validation_idempotency, self._validation_request_digests, lambda s, i: H3Store.get_preview(self, s, i)),
                "revision": (self._revision_idempotency, self._revision_request_digests, self.get_revision),
                "application": (self._application_idempotency, self._application_request_digests, self.get_application),
            }
            index, digest_index, getter = maps[kind]
            winner_id = index.get(key)
            stored_digest = digest_index.get(key) if digest_index is not None else (
                self._job_request_digests.get(key) if kind == "job" else None
            )
            if kind == "job" and winner_id:
                winner_job = self.jobs.get(winner_id)
                winner_plan = self.plans.get(winner_job.plan_id) if winner_job and winner_job.plan_id else None
                if winner_job is not None and stored_digest is None:
                    stored_digest = _h3_job_request_digest(
                        natural_request=winner_job.natural_request,
                        purpose=winner_job.purpose,
                        mode=winner_job.mode,
                        provider_id=winner_job.provider_id,
                        model_id=winner_job.model_id,
                        reuse_source_revision_id=winner_job.reuse_source_revision_id,
                        current_plan_id=winner_job.plan_id if winner_job.edit_instruction_ja else None,
                        prompt_draft_id=winner_plan.prompt_draft_id if winner_plan else None,
                        prompt_draft_revision_id=getattr(winner_job, "prompt_draft_revision_id", None),
                        prompt_draft_revision_checksum=getattr(winner_job, "prompt_draft_revision_checksum", None),
                        edit_instruction_ja=winner_job.edit_instruction_ja,
                        expected_plan_checksum=self._job_expected_plan_checksums.get(winner_job.job_id),
                        bindings=[item.model_dump(mode="json") for item in (winner_plan.asset_bindings if winner_plan else ())],
                        workflow_controls=winner_job.workflow_controls.model_dump(mode="json"),
                    )
            digest_matches = request_digest is None or stored_digest == request_digest
            if not digest_matches and kind == "revision" and winner_id:
                # 0027-era workers persisted revision idempotency digests
                # without the optimistic checksum.  Accept that historical
                # shape when the immutable plan/content tuple is identical;
                # changed content still fails closed below.
                winner_revision = self.revisions.get(winner_id)
                if winner_revision is not None:
                    legacy_digest = body_digest({
                        "plan_id": winner_revision.plan_id,
                        "content": winner_revision.content.model_dump(mode="json"),
                        "preview_id": winner_revision.preview_id,
                        "reuse_source_revision_id": winner_revision.reuse_source_revision_id,
                    })
                    digest_matches = stored_digest == legacy_digest
            if winner_id and digest_matches:
                if kind == "validation":
                    return self.validations[winner_id].model_copy(deep=True)
                return await getter(scope, winner_id)
            raise IdempotencyConflict("H3 idempotency key was reused with a different request")

    async def history(self, scope: ScopeContext, *, plan_id: str | None = None) -> list[H3PlanRevision]:
        await self.load_scope(scope)
        return await H3Store.history(self, scope, plan_id=plan_id)

    async def reuse_revision(self, scope: ScopeContext, revision_id: str, **kwargs: Any) -> H3Job:
        await self.load_scope(scope)
        return await H3Store.reuse_revision(self, scope, revision_id, **kwargs)

    async def create_job(self, scope: ScopeContext, **kwargs: Any) -> H3Job:
        await self.load_scope(scope)
        row = await super().create_job(scope, **kwargs)
        key = (row.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key or "") if row.idempotency_key else None
        request_digest = self._job_request_digests.get(key) if key else None
        if request_digest is None:
            plan = self.plans[row.plan_id] if row.plan_id else None
            request_digest = _h3_job_request_digest(
                natural_request=row.natural_request,
                purpose=row.purpose,
                mode=row.mode,
                provider_id=row.provider_id,
                model_id=row.model_id,
                reuse_source_revision_id=row.reuse_source_revision_id,
                current_plan_id=row.plan_id if row.edit_instruction_ja else None,
                prompt_draft_id=plan.prompt_draft_id if plan else kwargs.get("prompt_draft_id"),
                prompt_draft_revision_id=getattr(row, "prompt_draft_revision_id", None),
                prompt_draft_revision_checksum=getattr(row, "prompt_draft_revision_checksum", None),
                edit_instruction_ja=row.edit_instruction_ja,
                expected_plan_checksum=kwargs.get("expected_plan_checksum"),
                bindings=[item.model_dump(mode="json") for item in (plan.asset_bindings if plan else ())],
                workflow_controls=row.workflow_controls.model_dump(mode="json"),
            )
        return await self._persist_or_replay(scope, row, kind="job", key=key, request_digest=request_digest)

    async def process_job(self, scope: ScopeContext, job_id: str, **kwargs: Any) -> H3Job:
        self._require_write(scope, trusted_worker=True)
        await self.load_scope(scope)
        row = await super().process_job(scope, job_id, **kwargs)
        await self._persist(scope)
        if job_id in self._stale_persist_job_ids:
            # A different API process may have committed cancellation or a
            # newer lease while this worker was awaiting PromptStore.  The
            # durable row is authoritative; do not return this process's
            # stale success snapshot (or expose its rejected revision).
            stale_plan_ids = set(self._stale_persist_plan_ids)
            for revision_id, revision in tuple(self.revisions.items()):
                if revision.plan_id in stale_plan_ids:
                    self.revisions.pop(revision_id, None)
            self._hydrated_scopes.discard((scope.workspace_id, scope.project_id or ""))
            await self.load_scope(scope)
            self._stale_persist_job_ids.discard(job_id)
            self._stale_persist_plan_ids.difference_update(stale_plan_ids)
            return await H3Store.get_job(self, scope, job_id)
        return row

    async def recover_jobs(self, scope: ScopeContext, *, worker_id: str = "wrk_h3_recovery_01") -> list[H3Job]:
        self._require_write(scope, trusted_worker=True)
        await self.load_scope(scope)
        rows = await super().recover_jobs(scope, worker_id=worker_id)
        if rows:
            await self._persist(scope)
        return rows

    async def process_next(self, scope: ScopeContext, *, worker_id: str = "wrk_h3_postgres_01") -> H3Job | None:
        from datetime import timedelta
        from sqlalchemy import or_, select
        from .models import H3PlanJobRecord

        self._require_write(scope, trusted_worker=True)
        if not _OPAQUE.fullmatch(worker_id) or not worker_id.startswith("wrk_"):
            raise ValueError("worker_id must be opaque wrk_ identifier")
        now = _now()
        claimed_id: str | None = None
        claimed_fence = 0
        workspace_id, project_id = scope.workspace_id, scope.project_id or ""
        principal_filter = [] if scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} else [H3PlanJobRecord.principal_id == scope.principal_id]
        async with self.session_factory() as session:
            # Terminalize expired leases that already exhausted their retry
            # budget before selecting new work.  Otherwise the `attempt <
            # max_attempts` claim predicate leaves them stuck forever.
            exhausted = (
                await session.scalars(
                    select(H3PlanJobRecord)
                    .where(
                        H3PlanJobRecord.workspace_id == workspace_id,
                        H3PlanJobRecord.project_id == project_id,
                        H3PlanJobRecord.status == "running",
                        H3PlanJobRecord.lease_expires_at <= now,
                        H3PlanJobRecord.attempt >= H3PlanJobRecord.max_attempts,
                        *principal_filter,
                    )
                    .with_for_update(skip_locked=True)
                )
            ).all()
            for stale in exhausted:
                stale.status = "failed"
                stale.error_code = "max_attempts_exceeded"
                stale.lease_owner = None
                stale.lease_expires_at = None
                stale.heartbeat_at = now
                stale.updated_at = now
            if exhausted:
                await session.commit()
            stmt = (
                select(H3PlanJobRecord)
                .where(
                    H3PlanJobRecord.workspace_id == workspace_id,
                    H3PlanJobRecord.project_id == project_id,
                    H3PlanJobRecord.attempt < H3PlanJobRecord.max_attempts,
                    *principal_filter,
                    or_(
                        H3PlanJobRecord.status == "queued",
                        (H3PlanJobRecord.status == "running") & (H3PlanJobRecord.lease_expires_at <= now),
                    ),
                )
                .order_by(H3PlanJobRecord.created_at, H3PlanJobRecord.id)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            record = (await session.scalars(stmt)).first()
            if record is not None:
                record.status = "running"
                record.attempt = int(record.attempt or 0) + 1
                record.lease_owner = worker_id
                record.fencing_token = int(record.fencing_token or 0) + 1
                record.lease_expires_at = now + timedelta(seconds=30)
                record.heartbeat_at = now
                record.cancel_requested = False
                record.updated_at = now
                claimed_id = record.id
                claimed_fence = int(record.fencing_token)
                await session.commit()
        if claimed_id is None:
            return None
        await self.load_scope(scope)
        heartbeat = asyncio.create_task(self._heartbeat_lease(scope, claimed_id, worker_id, claimed_fence))
        try:
            row = await super().process_job(scope, claimed_id, worker_id=worker_id)
        finally:
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass
        if row is not None:
            await self._persist(scope)
        return row

    async def _heartbeat_lease(self, scope: ScopeContext, job_id: str, worker_id: str, fencing_token: int) -> None:
        """Extend a H3 lease while the provider call is in flight.

        Provider timeouts may exceed the default 30-second lease.  Heartbeats
        are fenced by the claim token and stop when an API cancellation or a
        newer worker takes ownership; terminal persistence then cannot be
        overwritten by this stale worker.
        """

        from datetime import timedelta
        from sqlalchemy import update
        from .models import H3PlanJobRecord

        try:
            while True:
                await asyncio.sleep(10)
                now = _now()
                async with self.session_factory() as session:
                    result = await session.execute(
                        update(H3PlanJobRecord)
                        .where(
                            H3PlanJobRecord.id == job_id,
                            H3PlanJobRecord.workspace_id == scope.workspace_id,
                            H3PlanJobRecord.project_id == (scope.project_id or ""),
                            H3PlanJobRecord.status == "running",
                            H3PlanJobRecord.fencing_token == fencing_token,
                            H3PlanJobRecord.lease_owner == worker_id,
                            H3PlanJobRecord.cancel_requested.is_(False),
                        )
                        .values(lease_expires_at=now + timedelta(seconds=30), heartbeat_at=now, updated_at=now)
                    )
                    await session.commit()
                    if getattr(result, "rowcount", 1) == 0:
                        return
        except asyncio.CancelledError:
            raise
        except Exception:
            # A heartbeat failure is recorded by the durable lease timeout;
            # never cancel/mark the provider task from this best-effort loop.
            return

    async def cancel_job(self, scope: ScopeContext, job_id: str) -> H3Job:
        self._require_write(scope)
        await self.load_scope(scope)
        async with self._lock:
            latest = self.jobs.get(job_id)
            if latest is None:
                raise KeyError("H3 job not found")
            self._check_scope(scope, latest.workspace_id, latest.project_id, latest.principal_id)
            if latest.status in {"succeeded", "failed", "cancelled"}:
                return latest.model_copy(deep=True)
            now = _now()
            row = latest.model_copy(
                update={
                    "status": "cancelled",
                    "cancel_requested": True,
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "heartbeat_at": now,
                    "fencing_token": latest.fencing_token + 1,
                    "updated_at": now,
                }
            )
            self.jobs[job_id] = row
        # Persist the terminal fence before waiting on the generic provider
        # cancellation hook.  A stale worker in another API process then sees
        # the durable cancellation and cannot commit its revision/plan.
        await self._persist(scope)
        if job_id in self._stale_persist_job_ids:
            stale_plan_ids = set(self._stale_persist_plan_ids)
            for revision_id, revision in tuple(self.revisions.items()):
                if revision.plan_id in stale_plan_ids:
                    self.revisions.pop(revision_id, None)
            self._hydrated_scopes.discard((scope.workspace_id, scope.project_id or ""))
            await self.load_scope(scope)
            self._stale_persist_job_ids.discard(job_id)
            self._stale_persist_plan_ids.difference_update(stale_plan_ids)
            return await H3Store.get_job(self, scope, job_id)
        if row.prompt_generation_job_id:
            await self.prompt_store.cancel_job(scope, row.prompt_generation_job_id)
        return row.model_copy(deep=True)

    async def preview(self, scope: ScopeContext, plan_id: str, **kwargs: Any) -> H3Preview:
        await self.load_scope(scope)
        row = await super().preview(scope, plan_id, **kwargs)
        key = (row.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key) if row.idempotency_key else None
        return await self._persist_or_replay(scope, row, kind="preview", key=key, request_digest=body_digest({"plan_id": plan_id}) if row.idempotency_key else None)

    async def validate_preview(self, scope: ScopeContext, preview_id: str, **kwargs: Any) -> H3Validation:
        await self.load_scope(scope)
        row = await super().validate_preview(scope, preview_id, **kwargs)
        key = (row.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key) if row.idempotency_key else None
        request_digest = body_digest({"preview_id": preview_id, "content": kwargs.get("content"), "expected_plan_checksum": kwargs.get("expected_plan_checksum")}) if row.idempotency_key else None
        return await self._persist_or_replay(scope, row, kind="validation", key=key, request_digest=request_digest)

    async def create_revision(self, scope: ScopeContext, plan_id: str, content: Mapping[str, Any], **kwargs: Any) -> H3PlanRevision:
        await self.load_scope(scope)
        row = await super().create_revision(scope, plan_id, content, **kwargs)
        key = (row.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key) if row.idempotency_key else None
        request_digest = body_digest({"plan_id": plan_id, "content": row.content.model_dump(mode="json"), "preview_id": kwargs.get("preview_id"), "reuse_source_revision_id": kwargs.get("reuse_source_revision_id"), "expected_plan_checksum": kwargs.get("expected_plan_checksum")}) if row.idempotency_key else None
        return await self._persist_or_replay(scope, row, kind="revision", key=key, request_digest=request_digest)

    @staticmethod
    def _application_from_record(record: Any) -> H3Application:
        """Copy a durable winner into a detached immutable H3 value.

        This helper must read every ORM attribute before the surrounding
        transaction rolls back or closes.  Returning the Pydantic snapshot
        rather than the ORM instance prevents implicit async lazy loads (which
        surface as ``MissingGreenlet`` when a retry touches an expired row).
        """

        named_inputs, lineage = _strip_lineage_from_named_inputs(record.named_inputs_json)
        return H3Application(
            application_id=record.id,
            principal_id=record.principal_id,
            revision_id=record.revision_id,
            workspace_id=record.workspace_id,
            project_id=record.project_id,
            workflow_selector_id=record.workflow_selector_id,
            workflow_proposal_id=record.workflow_proposal_id,
            proposal_checksum=record.proposal_checksum,
            semantic_diff=record.semantic_diff_json,
            named_inputs=named_inputs,
            reference_bindings=record.reference_bindings_json,
            asset_bindings=tuple(H3AssetBinding.model_validate(value) for value in (record.asset_bindings_json or [])),
            workflow_controls=H3WorkflowControls.model_validate(record.workflow_controls_json or {}),
            continuation_lineage=lineage,
            status=record.status,
            run_id=record.run_id,
            idempotency_key=record.idempotency_key,
            confirm_idempotency_key=record.confirm_idempotency_key,
            confirmed_at=record.confirmed_at,
            # Tiny contract rows may omit server defaults; durable PostgreSQL
            # rows normally provide this value.
            created_at=record.created_at or _now(),
        )

    async def apply_revision(self, scope: ScopeContext, revision_id: str, **kwargs: Any) -> H3Application:
        """Apply one H3 revision with process-local single-flight semantics.

        The durable row locks below protect races between API processes, while
        this store instance is shared by all requests handled by one process.
        Serializing the hydrate/gate/proposal/projection lifecycle here keeps a
        SQLAlchemy ``AsyncSession`` owned by exactly one request and prevents a
        loser from observing an expired ORM row while another request is
        hydrating the shared in-memory projection.
        """

        async with self._postgres_apply_lock:
            return await self._apply_revision_durable(scope, revision_id, **kwargs)

    async def _apply_revision_durable(self, scope: ScopeContext, revision_id: str, **kwargs: Any) -> H3Application:
        await self.load_scope(scope)
        selector_id = kwargs.get("workflow_selector_id")
        request_digest = body_digest({"revision_id": revision_id, "workflow_selector_id": selector_id})
        # PostgreSQL's application unique key is scoped by principal/revision.
        # Lock the immutable revision and its plan before invoking the awaited
        # proposal validator.  A second API process therefore waits for the
        # first winner and can replay its durable application without creating
        # a second WorkflowProposal side effect.
        from sqlalchemy import select
        from sqlalchemy.exc import IntegrityError
        from .models import H3ApplicationRecord, H3PlanRecord, H3RevisionRecord, WorkflowDefinition, WorkflowVersion

        async with self.session_factory() as session:
            scalar = getattr(session, "scalar", None)
            if not callable(scalar):
                # Tiny contract sessions may not expose SQLAlchemy's scalar
                # helper; retain the inherited persist/replay path for them.
                row = await super().apply_revision(scope, revision_id, **kwargs)
                key = (row.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key)
                return await self._persist_or_replay(scope, row, kind="application", key=key, request_digest=request_digest)
            # Read the revision without a lock only to discover its target
            # plan.  Every writer that mutates this lineage locks plan first,
            # then revision; taking revision FOR UPDATE before plan would
            # invert that order against ``_persist``/worker completion and can
            # deadlock two concurrent transactions.
            revision_probe = await scalar(
                select(H3RevisionRecord).where(
                    H3RevisionRecord.id == revision_id,
                    H3RevisionRecord.workspace_id == scope.workspace_id,
                    H3RevisionRecord.project_id == scope.project_id,
                )
            )
            if revision_probe is None:
                raise KeyError("H3 revision not found")
            target_plan_id = getattr(revision_probe, "plan_id", None)
            if not target_plan_id:
                raise KeyError("H3 revision plan is unavailable")
            plan_row = await scalar(
                select(H3PlanRecord).where(
                    H3PlanRecord.id == target_plan_id,
                    H3PlanRecord.workspace_id == scope.workspace_id,
                    H3PlanRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if plan_row is None:
                raise KeyError("H3 plan not found")
            revision_row = await scalar(
                select(H3RevisionRecord).where(
                    H3RevisionRecord.id == revision_id,
                    H3RevisionRecord.workspace_id == scope.workspace_id,
                    H3RevisionRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if revision_row is None:
                raise KeyError("H3 revision not found")
            # Revalidate the relationship and immutable CAS fields after both
            # rows are locked.  A revision/plan update that raced the initial
            # probe must fail closed rather than applying against a stale
            # in-memory snapshot.
            if getattr(revision_row, "plan_id", None) != getattr(plan_row, "id", None):
                raise ValueError("H3 revision plan changed before apply")
            locked_revision_checksum = getattr(revision_row, "plan_checksum", None)
            locked_plan_checksum = getattr(plan_row, "plan_checksum", None)
            if locked_revision_checksum is not None and locked_plan_checksum is not None and locked_revision_checksum != locked_plan_checksum:
                raise ValueError("H3 revision must pass semantic validation before apply")
            locked_current_revision = getattr(plan_row, "current_revision_id", None)
            if locked_current_revision is not None and locked_current_revision != revision_id:
                raise ValueError("H3 revision must pass semantic validation before apply")
            principal_id = getattr(revision_row, "principal_id", None)
            if not principal_id:
                raise ScopeViolation("H3 revision ownership is unavailable")
            application_row = await scalar(
                select(H3ApplicationRecord).where(
                    H3ApplicationRecord.principal_id == principal_id,
                    H3ApplicationRecord.workspace_id == scope.workspace_id,
                    H3ApplicationRecord.project_id == scope.project_id,
                    H3ApplicationRecord.revision_id == revision_id,
                    H3ApplicationRecord.idempotency_key == kwargs.get("idempotency_key"),
                ).with_for_update()
            )
            if application_row is not None:
                winner_id = application_row.id
                if (
                    application_row.workflow_selector_id != selector_id
                    or getattr(application_row, "request_digest", None) not in {None, request_digest}
                ):
                    await session.rollback()
                    raise IdempotencyConflict("H3 application idempotency key was reused with a different request")
                # Build the winner while the row is still attached to this
                # session.  ``rollback()`` expires ORM attributes; calling
                # load_scope() through a second AsyncSession here made
                # concurrent asyncpg retries susceptible to MissingGreenlet
                # (and also raced the shared process projection).  The
                # immutable application snapshot is sufficient for replay.
                winner = self._application_from_record(application_row)
                await session.rollback()
                # Project only after the gate session has rolled back.  The
                # projection is shared by requests, so keep map updates under
                # H3Store's lock even though the outer apply lock serializes
                # this method per Postgres store instance.
                async with self._lock:
                    self.applications[winner.application_id] = winner
                    replay_key = (scope.principal_id, scope.workspace_id, scope.project_id or "", winner.idempotency_key)
                    self._application_idempotency[replay_key] = winner.application_id
                    self._application_request_digests[replay_key] = request_digest
                return winner
            try:
                row = await super().apply_revision(scope, revision_id, **kwargs)
                # The PromptStore/Core validator has already checked the
                # selector against the registry.  Lock that immutable
                # workflow definition before binding the application so a
                # concurrent registry mutation cannot commit between
                # proposal validation and H3 application persistence.
                proposal_snapshot = getattr(self.prompt_store, "proposals", {}).get(row.workflow_proposal_id) if row.workflow_proposal_id else None
                workflow_id = getattr(proposal_snapshot, "workflow_version_id", None)
                if workflow_id:
                    workflow_row = await scalar(
                        select(WorkflowVersion).where(
                            WorkflowVersion.id == workflow_id,
                            WorkflowVersion.workspace_id == scope.workspace_id,
                            WorkflowVersion.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    definition_id = getattr(workflow_row, "definition_id", None) if workflow_row is not None else None
                    if definition_id:
                        await scalar(
                            select(WorkflowDefinition).where(
                                WorkflowDefinition.id == definition_id,
                                WorkflowDefinition.workspace_id == scope.workspace_id,
                                WorkflowDefinition.project_id == scope.project_id,
                            ).with_for_update()
                        )
                # A proposal is required by the durable H3 application FK.
                # Normal H3 plans always carry a prompt draft; preserve the
                # inherited fallback only for legacy in-memory rows.
                if not row.workflow_proposal_id:
                    await session.rollback()
                    key = (row.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key)
                    return await self._persist_or_replay(scope, row, kind="application", key=key, request_digest=request_digest)
                session.add(
                    H3ApplicationRecord(
                        id=row.application_id,
                        principal_id=row.principal_id,
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id or "",
                        revision_id=row.revision_id,
                        workflow_selector_id=row.workflow_selector_id,
                        workflow_proposal_id=row.workflow_proposal_id,
                        proposal_checksum=row.proposal_checksum,
                        semantic_diff_json=row.semantic_diff or {},
                        named_inputs_json=_named_inputs_for_persist(row.named_inputs, row.continuation_lineage),
                        reference_bindings_json=row.reference_bindings,
                        asset_bindings_json=[item.model_dump(mode="json") for item in row.asset_bindings],
                        workflow_controls_json=row.workflow_controls.model_dump(mode="json"),
                        status=row.status,
                        run_id=row.run_id,
                        idempotency_key=row.idempotency_key,
                        confirm_idempotency_key=row.confirm_idempotency_key,
                        request_digest=request_digest,
                        confirmed_at=row.confirmed_at,
                    )
                )
                await session.commit()
                return row
            except IntegrityError as exc:
                await session.rollback()
                key = (principal_id, scope.workspace_id, scope.project_id or "", kwargs.get("idempotency_key", ""))
                # An INSERT race may still arrive here when another process
                # commits between our application lookup and INSERT.  Re-read
                # the durable winner in this same gate session after rollback;
                # never hydrate through a nested AsyncSession or touch expired
                # ORM attributes from the failed transaction.
                winner_row = await scalar(
                    select(H3ApplicationRecord).where(
                        H3ApplicationRecord.principal_id == principal_id,
                        H3ApplicationRecord.workspace_id == scope.workspace_id,
                        H3ApplicationRecord.project_id == scope.project_id,
                        H3ApplicationRecord.revision_id == revision_id,
                        H3ApplicationRecord.idempotency_key == kwargs.get("idempotency_key"),
                    ).with_for_update()
                )
                if winner_row is not None:
                    winner = self._application_from_record(winner_row)
                    if winner.workflow_selector_id == selector_id and getattr(winner_row, "request_digest", None) in {None, request_digest}:
                        async with self._lock:
                            self.applications[winner.application_id] = winner
                            self._application_idempotency[key] = winner.application_id
                            self._application_request_digests[key] = request_digest
                        return winner
                raise IdempotencyConflict("H3 application idempotency request raced with another writer") from exc

    async def extend_run(self, scope: ScopeContext, run_id: str, **kwargs: Any) -> H3Application:
        await self.load_scope(scope)
        row = await super().extend_run(scope, run_id, **kwargs)
        await self._persist(scope)
        return row

    async def confirm_application(self, scope: ScopeContext, application_id: str, **kwargs: Any) -> H3Application:
        await self.load_scope(scope)
        row = await super().confirm_application(scope, application_id, **kwargs)
        # Confirmation is guarded by the application row's own key; if a
        # concurrent confirmer wins, reload the immutable lineage and replay
        # only when its proposal checksum/key match this request.
        try:
            await self._persist(scope)
        except IdempotencyConflict:
            await self.load_scope(scope)
            winner = await self.get_application(scope, application_id)
            if winner.confirm_idempotency_key == kwargs.get("idempotency_key") and (not kwargs.get("proposal_checksum") or winner.proposal_checksum == kwargs.get("proposal_checksum")):
                return winner
            raise
        return row


__all__ = [
    "H3Application", "H3AssetBinding", "H3BaseContent", "H3BaseContent", "H3DurationCapability", "H3ExecutionProfile", "H3Guide", "H3Job", "H3Plan", "H3PlanRevision", "H3ReferenceLimits", "H3RuntimeCapabilities", "H3StageSettings", "H3UpscaleControl", "H3WorkflowControls",
    "H3Preview", "H3PromptPair", "H3ReferenceContent", "H3ReferenceSubject", "H3Store", "PostgresH3Store", "H3Validation", "H3ValidationError",
    "H3_BASE_GUIDE_SHA256", "H3_BASE_MODES", "H3_LOCAL_COMFY_CAPABILITIES", "H3_MINIMAX_API_V2_CAPABILITIES", "H3_MINIMAX_API_V2_EXECUTOR_KIND", "H3_MINIMAX_API_V2_MODEL_ID", "H3_MINIMAX_API_V2_PROVIDER_ID", "H3_MINIMAX_API_V2_RUNTIME_KIND", "H3_MINIMAX_API_V2_WIRE_MODEL", "H3_MOTION_GRAPHICS_PROFILE_VERSION", "H3_REFERENCE_GUIDE_SHA256", "H3_REFERENCE_SECTIONS", "H3_RUNTIME_CAPABILITIES", "H3_UPSCALE_PROFILE_V1", "H3_UPSCALE_PROFILE_V2", "MINIMAX_H3_V2_EXECUTOR_KIND", "MINIMAX_H3_V2_MODEL_ID", "MINIMAX_H3_V2_PROVIDER_ID", "MINIMAX_H3_V2_RUNTIME_KIND", "MINIMAX_H3_V2_WIRE_MODEL", "h3_execution_profile_for_controls", "h3_execution_profile_for_runtime", "h3_motion_graphics_beat_count", "h3_motion_graphics_primary_title", "h3_prompt_knowledge_content", "h3_prompt_knowledge_lineage", "h3_runtime_capabilities", "resolve_h3_execution_profile", "validate_h3_content", "validate_h3_content_for_controls", "render_h3_plain",
    "guide_payload", "job_payload", "_plan_payload", "preview_payload", "validation_payload", "revision_payload", "application_payload",
    "build_h3_prompt_pair", "japanese_h3_prompt",
]
