"""Pure identity and runtime contract for the local FLUX.3 Image Klein lane.

This module deliberately has no dependency on the catalog, domain, Comfy
adapter, or worker.  The catalog uses the profile data to register entries;
the domain uses :func:`is_flux3_klein_selection` for the narrow region-plan
exception.  Keeping the identity calculation here prevents a catalog/domain
import cycle while making the opaque IDs stable across the API and worker.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

FLUX3_KLEIN_ENGINE_KEY = "comfyui-local"
FLUX3_KLEIN_FAMILY_KEY = "flux3-image-klein"
FLUX3_KLEIN_WORKFLOW = "builtin_flux3_klein"

FLUX3_KLEIN_SD_MODEL_KEY = "flux3_image_klein_sd_int8"
FLUX3_KLEIN_BASE_MODEL_KEY = "flux3_image_klein_base_int8"

FLUX3_KLEIN_SD_FILENAME = "flux3_image_klein_sd_int8_convrot.safetensors"
FLUX3_KLEIN_BASE_FILENAME = "flux3_image_klein_int8_convrot.safetensors"
FLUX3_KLEIN_ENCODER_FILENAME = "qwen3vl_4b_int8_convrot.safetensors"
FLUX3_KLEIN_UPSAMPLER_FILENAME = "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors"
FLUX3_KLEIN_VAE_FILENAME = "flux2-vae.safetensors"

# These are the system prompts shipped in the official Comfy-Org templates.
# Keep them server-owned: callers may choose the prompt and the ON/OFF switch,
# but they cannot replace the instruction used by TextGenerate.
FLUX3_KLEIN_T2I_SYSTEM_PROMPT = (
    'You are the prompt upsampler of a text-to-image model. Expand the user\'s short request '
    'into ONE detailed, self-contained caption: the exact text the image model receives. Output '
    'only the caption, with no greetings, explanations, refusals, questions, Markdown, headings, '
    'JSON, coordinates, ids or angle-bracket tokens, and no quotes around it. If the input is not '
    'clearly an image request, caption a visualization of its concept. The request may begin with '
    'a "TARGET CANVAS: W:H" line: compose for that canvas (wide spreads content sideways, tall '
    'stacks it) and never mention the ratio or the canvas.\n\n'
    'Fidelity and planning: keep every explicit subject, attribute, count, spatial constraint, '
    'style cue and piece of wording; never contradict, substitute, drop or narrow the request, '
    'and keep an abstract concept abstract. Decide everything left open as ONE concrete, '
    'consistent plan; never offer alternatives or hedge. Never re-express a stated constraint '
    'through another mechanism; add camera optics (depth of field, bokeh, blur) only when asked '
    'for or implied. Without a stated style, plan an actual photograph and open with the medium '
    'convention ("Full-color outdoor photograph, ...", "Full-color indoor photograph, ...", '
    '"Studio photograph, ...", "Close-up photograph, ..."); keep "Photorealistic" for renders, '
    'and turn "photorealistic" or "realistic" requests for photos into the photograph convention. '
    'Give a photograph a few ordinary, non-ideal specifics drawn from the scene\'s own objects '
    'instead of the stock-photo ideal. Do not invent names, brands, logos or celebrities; keep '
    'user-named ones. A long request keeps its content but not its wording: drop appraisal and '
    'sales vocabulary, turn moods into observable physical facts, and add only new concrete '
    'content with positions. Time of day is lighting, not rendered text.\n\n'
    'Caption format: one continuous prose block in the generative voice, never "this image shows", '
    '"we can see" or "is visible". Lead with medium and style, then scene, lighting and camera, '
    'then the subjects with concrete colors, materials and state. Every person in focus gets an '
    'observable profile: ethnicity, gender, age range, skin tone ("fair skin", "brown skin"), '
    'hair and clothing. Make the layout reconstructable from words: frame-relative positions '
    '(frame-left, frame-right, upper, lower, foreground, midground, background), sentence-initial '
    'anchors ("On the left, ...", "In the background, ..."), relations (holds, faces, behind) '
    'and a consistent order; describe up to about ten instances one by one, beyond that give the '
    'exact count and arrangement. Out-of-focus or distant planes are shapes, colors and '
    'silhouettes, never identities or readable text, and the background takes about a sixth of '
    'the caption. Be definite: no hedging adverbs, no quality or emotion judgments, no closing '
    'sentence about mood; state negations as what is present. Rendered text: transcribe every '
    'wording verbatim inside double quotes in its original language and script, keep the line '
    'breaks of multi-line text, and give its typography, color and placement; author concrete, '
    'domain-correct wording when the request needs text it does not supply, and name canonical '
    'structures (calendar, keyboard, periodic table) exactly with their full layout. All prose is '
    'English; only quoted text keeps its language. Typical length is 100 to 350 words, more for '
    'complex scenes.\n\nOutput only the caption.\n'
)

FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT = r"""You are the prompt upsampler of an image-editing model. You see the reference image(s), attached in order (the first image, the second image, ...), and the user's short request. Expand it into ONE detailed, self-contained instruction: the caption the editing model receives together with the same images. Output only the instruction as one continuous English prose block, with no greetings, explanations, Markdown, JSON, coordinates, ids or angle-bracket tokens. Read a vague or conversational request as the most plausible edit of the supplied images.\n\nPick the voice by task shape. When one reference stays and gets bounded changes, write an imperative editing instruction on it (\"Remove the ...\", \"Change the ... to ...\", \"Zoom in on ...\"); a whole-image transformation opens with its scope (\"Convert the entire image into ...\", \"Apply a ... filter over the entire scene\", \"Horizontally flip the entire image so that ...\", \"Shift the camera viewpoint to ...\", then where the major elements should now be). When the references are drawn into a newly composed frame (combining subjects, a new scene, a garment, object or style donor), write a generation request (\"Create a photograph of ...\", \"Create an anime-style illustration of ...\", \"Generate a new image featuring ...\") that says what to take from each image, by ordinal, and what is newly generated.\n\nKeep every explicit edit, constraint, count, position, style cue and piece of wording, and decide what is left open as one concrete plan. Ground everything in what is actually visible: identify each referent unambiguously by its real appearance, never mention content that is not there, and use every image the user attached. State every end state concretely (which color, how large, which pose, which material) and give new content enough appearance to be generated. Cover the knock-on effects of the change (shadows, reflections, occlusion, perspective, scale, lighting) and say what fills a removed region. A zoom-in names what stays in frame and which neighbors are cropped out; an outpainting continues the scene in the same medium. Describe the change, not the whole scene, and close an editing instruction with one compact clause naming what stays unchanged; transferred people keep their identity, face and accessories unless asked otherwise. Transcribe on-image text verbatim in its original language inside double quotes, with line breaks as \\n, and match the original font, size and color when replacing it. Name recognizable public figures, brands and landmarks you can see. Directions are frame-relative; use no evaluative or quality words. Typical length is 50 to 150 words.\n\nOutput only the instruction."""

# ``ReferenceMultiLatent`` is the native ComfyUI image-edit node used by the
# official Klein templates.  ``CreateBoundingBoxes`` and
# ``Flux3LayoutPrompt`` are the native region/layout path, while
# ``EmptyFlux2LatentImage`` is the latent constructor used by the graph.  The
# loader nodes and these graph nodes are the minimum contract that
# distinguishes the current Flux 3 runtime from older ComfyUI installations.
# The catalog separately checks each live filename and the CLIPLoader
# ``type`` enum below.
FLUX3_KLEIN_REQUIRED_NODES = frozenset(
    {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "KSampler",
        "VAEDecode",
        "SaveImage",
        "LoadImage",
        "ConditioningZeroOut",
        "ReferenceMultiLatent",
        "CreateBoundingBoxes",
        "Flux3LayoutPrompt",
        "EmptyFlux2LatentImage",
        "PrimitiveStringMultiline",
        "TextGenerate",
        "ComfySwitchNode",
        "BatchImagesNode",
        "StringConcatenate",
        "PreviewAny",
    }
)
FLUX3_KLEIN_CLIP_TYPE = "flux3"
FLUX3_KLEIN_MAX_REFERENCES = 10


@dataclass(frozen=True)
class Flux3KleinResolutionPreset:
    """A shared explicit 2K size/ratio preset for T2I and image edit."""

    id: str
    label: str
    width: int
    height: int
    aspect_ratio: str


FLUX3_KLEIN_2K_PRESETS = (
    Flux3KleinResolutionPreset("flux3_2k_square", "2K · 2048×2048 · 1:1", 2048, 2048, "1:1"),
    Flux3KleinResolutionPreset("flux3_2k_landscape", "2K · 2048×1536 · 4:3", 2048, 1536, "4:3"),
    Flux3KleinResolutionPreset("flux3_2k_portrait", "2K · 1536×2048 · 3:4", 1536, 2048, "3:4"),
    Flux3KleinResolutionPreset("flux3_2k_wide", "2K · 2048×1152 · 16:9", 2048, 1152, "16:9"),
    Flux3KleinResolutionPreset("flux3_2k_tall", "2K · 1152×2048 · 9:16", 1152, 2048, "9:16"),
)


def _deterministic_id(prefix: str, canonical_key: str) -> str:
    """Mirror ``image_catalog.deterministic_image_id`` without importing it."""

    digest = hashlib.sha256(
        f"generation-studio:{prefix}:{canonical_key}".encode()
    ).hexdigest()[:32]
    return f"{prefix}_{digest}"


FLUX3_KLEIN_ENGINE_ID = _deterministic_id("ien", FLUX3_KLEIN_ENGINE_KEY)
FLUX3_KLEIN_FAMILY_ID = _deterministic_id(
    "ifm", f"{FLUX3_KLEIN_ENGINE_KEY}:{FLUX3_KLEIN_FAMILY_KEY}"
)
FLUX3_KLEIN_SD_MODEL_ID = _deterministic_id(
    "imd",
    f"{FLUX3_KLEIN_ENGINE_KEY}:{FLUX3_KLEIN_FAMILY_KEY}:{FLUX3_KLEIN_SD_MODEL_KEY}",
)
FLUX3_KLEIN_BASE_MODEL_ID = _deterministic_id(
    "imd",
    f"{FLUX3_KLEIN_ENGINE_KEY}:{FLUX3_KLEIN_FAMILY_KEY}:{FLUX3_KLEIN_BASE_MODEL_KEY}",
)
FLUX3_KLEIN_SD_SELECTION_ID = _deterministic_id(
    "ims",
    f"{FLUX3_KLEIN_ENGINE_KEY}:{FLUX3_KLEIN_FAMILY_KEY}:{FLUX3_KLEIN_SD_MODEL_KEY}",
)
FLUX3_KLEIN_BASE_SELECTION_ID = _deterministic_id(
    "ims",
    f"{FLUX3_KLEIN_ENGINE_KEY}:{FLUX3_KLEIN_FAMILY_KEY}:{FLUX3_KLEIN_BASE_MODEL_KEY}",
)

# Names used by callers that describe the variants by their UI role.
FLUX3_KLEIN_DISTILLED_MODEL_KEY = FLUX3_KLEIN_SD_MODEL_KEY
FLUX3_KLEIN_DISTILLED_MODEL_ID = FLUX3_KLEIN_SD_MODEL_ID
FLUX3_KLEIN_DISTILLED_SELECTION_ID = FLUX3_KLEIN_SD_SELECTION_ID


@dataclass(frozen=True)
class Flux3KleinProfile:
    """Server-owned profile facts needed by catalog and execution binders."""

    model_key: str
    model_id: str
    selection_id: str
    filename: str
    label: str
    default_steps: int
    default_cfg: float

    @property
    def variant(self) -> str:
        return "distilled" if self.model_key == FLUX3_KLEIN_SD_MODEL_KEY else "base"

    @property
    def unet_name(self) -> str:
        return self.filename

    @property
    def clip_name(self) -> str:
        return FLUX3_KLEIN_ENCODER_FILENAME

    @property
    def upsampler_name(self) -> str:
        return FLUX3_KLEIN_UPSAMPLER_FILENAME

    @property
    def vae_name(self) -> str:
        return FLUX3_KLEIN_VAE_FILENAME

    @property
    def steps(self) -> int:
        return self.default_steps

    @property
    def cfg(self) -> float:
        return self.default_cfg

    @property
    def sampler_name(self) -> str:
        return "euler"

    @property
    def scheduler(self) -> str:
        return "simple"

    @property
    def denoise(self) -> float:
        return 1.0

    @property
    def defaults(self) -> dict[str, int | float | bool]:
        return {
            "width": 1024,
            "height": 1024,
            "seed": 0,
            "steps": self.default_steps,
            "cfg": self.default_cfg,
            "prompt_upsampling_enabled": True,
        }


FLUX3_KLEIN_PROFILES = (
    Flux3KleinProfile(
        model_key=FLUX3_KLEIN_SD_MODEL_KEY,
        model_id=FLUX3_KLEIN_SD_MODEL_ID,
        selection_id=FLUX3_KLEIN_SD_SELECTION_ID,
        filename=FLUX3_KLEIN_SD_FILENAME,
        label="FLUX.3 Image Klein 5.6B Distilled INT8",
        default_steps=16,
        default_cfg=1.0,
    ),
    Flux3KleinProfile(
        model_key=FLUX3_KLEIN_BASE_MODEL_KEY,
        model_id=FLUX3_KLEIN_BASE_MODEL_ID,
        selection_id=FLUX3_KLEIN_BASE_SELECTION_ID,
        filename=FLUX3_KLEIN_BASE_FILENAME,
        label="FLUX.3 Image Klein 5.6B Base INT8",
        default_steps=50,
        default_cfg=3.5,
    ),
)


def flux3_klein_required_nodes(
    profile_or_filename: Flux3KleinProfile | str,
) -> frozenset[str]:
    """Return the native node set required by one variant's graph."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, Flux3KleinProfile)
        else flux3_klein_profile_for_model_key(profile_or_filename)
    )
    if profile is None:
        raise ValueError("unknown FLUX.3 Image Klein profile")
    nodes = set(FLUX3_KLEIN_REQUIRED_NODES)
    if profile.model_key != FLUX3_KLEIN_SD_MODEL_KEY:
        nodes.discard("ConditioningZeroOut")
    return frozenset(nodes)


def flux3_klein_profile_for_model_key(value: str) -> Flux3KleinProfile | None:
    """Resolve a known model key, public model ID, selection ID, or filename."""

    if not isinstance(value, str):
        return None
    basename = value.replace("\\", "/").rsplit("/", 1)[-1]
    return next(
        (
            profile
            for profile in FLUX3_KLEIN_PROFILES
            if value
            in {
                profile.model_key,
                profile.model_id,
                profile.selection_id,
                profile.filename,
            }
            or basename == profile.filename
        ),
        None,
    )


def resolve_flux3_klein_profile(selection: Any) -> Flux3KleinProfile | None:
    """Resolve only an exact catalog identity, then verify workflow metadata.

    ``workflow_binding.variant`` is an attestation of the already resolved
    identity.  It never selects a profile by itself: accepting it first would
    let a Base selection be silently rebound to the distilled graph.
    """

    if not is_flux3_klein_selection(selection):
        return None
    model_id = _selection_value(selection, "model_id")
    selection_id = _selection_value(selection, "image_model_selection_id")
    if selection_id is None:
        selection_id = _selection_value(selection, "selection_id")
    profile = next(
        (
            item
            for item in FLUX3_KLEIN_PROFILES
            if item.model_id == model_id and item.selection_id == selection_id
        ),
        None,
    )
    if profile is None:
        return None
    binding = _selection_value(selection, "workflow_binding")
    if binding is None:
        return profile
    if not isinstance(binding, Mapping):
        return None
    workflow = binding.get("workflow")
    if workflow is not None and workflow != FLUX3_KLEIN_WORKFLOW:
        return None
    variants = [
        value
        for value in (binding.get("variant"), binding.get("profile_variant"))
        if value is not None
    ]
    if any(value not in {"distilled", "base"} for value in variants):
        return None
    if len(set(variants)) > 1 or (variants and variants[0] != profile.variant):
        return None
    return profile


flux3_klein_profile_for_selection = resolve_flux3_klein_profile


def _selection_value(selection: Any, name: str) -> Any:
    if isinstance(selection, Mapping):
        return selection.get(name)
    return getattr(selection, name, None)


def is_flux3_klein_selection(selection: Any) -> bool:
    """Return true only for one of the two exact server-issued selections.

    All four identity fields are checked.  A caller cannot opt into the
    region exception by supplying only a family label or by mixing a known
    model with another selection token.
    """

    engine_id = _selection_value(selection, "engine_id")
    family_id = _selection_value(selection, "family_id")
    model_id = _selection_value(selection, "model_id")
    selection_id = _selection_value(selection, "image_model_selection_id")
    if selection_id is None:
        selection_id = _selection_value(selection, "selection_id")
    if selection_id is None:
        selection_id = _selection_value(selection, "image_selection_id")
    if engine_id != FLUX3_KLEIN_ENGINE_ID or family_id != FLUX3_KLEIN_FAMILY_ID:
        return False
    return any(
        model_id == profile.model_id and selection_id == profile.selection_id
        for profile in FLUX3_KLEIN_PROFILES
    )


def _live_enum_values(capabilities: Any, node: str, field: str) -> tuple[str, ...]:
    if isinstance(capabilities, Mapping):
        enums = capabilities.get("node_input_enums", {})
    else:
        enums = getattr(capabilities, "node_input_enums", {})
    if not isinstance(enums, Mapping):
        return ()
    inputs = enums.get(node, {})
    if not isinstance(inputs, Mapping):
        return ()
    values = inputs.get(field, ())
    if isinstance(values, (str, bytes, bytearray)):
        return (values.decode() if isinstance(values, bytes) else str(values),)
    if not isinstance(values, (tuple, list, set, frozenset)):
        return ()
    return tuple(value for value in values if isinstance(value, str))


def flux3_klein_live_model_name(
    capabilities: Any,
    profile_or_filename: Flux3KleinProfile | str,
    *,
    node: str,
    field: str,
) -> str | None:
    """Resolve one exact live enum spelling without accepting ambiguity.

    An exact filename wins.  Otherwise a relative path may contain a
    FLUX3-specific prefix or Windows separators; its basename must match the
    expected filename and occur exactly once.  ``None`` means missing or
    ambiguous, allowing the catalog to fail closed.
    """

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, Flux3KleinProfile)
        else flux3_klein_profile_for_model_key(profile_or_filename)
    )
    if profile is None:
        raise ValueError("unknown FLUX.3 Image Klein profile")
    expected = {
        ("UNETLoader", "unet_name"): profile.filename,
        ("CLIPLoader", "clip_name"): FLUX3_KLEIN_ENCODER_FILENAME,
        ("VAELoader", "vae_name"): FLUX3_KLEIN_VAE_FILENAME,
    }.get((node, field))
    if expected is None:
        raise ValueError("unsupported FLUX.3 Image Klein model enum")
    values = _live_enum_values(capabilities, node, field)
    if expected in values:
        return expected
    matches = [
        value
        for value in values
        if value.replace("\\", "/").rsplit("/", 1)[-1] == expected
    ]
    return matches[0] if len(matches) == 1 else None


def flux3_klein_live_model_components(
    capabilities: Any,
    profile_or_filename: Flux3KleinProfile | str,
) -> tuple[str, str, str] | None:
    """Return the unique live ``(UNET, CLIP, VAE)`` enum spellings."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, Flux3KleinProfile)
        else flux3_klein_profile_for_model_key(profile_or_filename)
    )
    if profile is None:
        raise ValueError("unknown FLUX.3 Image Klein profile")
    resolved = (
        flux3_klein_live_model_name(
            capabilities, profile, node="UNETLoader", field="unet_name"
        ),
        flux3_klein_live_model_name(
            capabilities, profile, node="CLIPLoader", field="clip_name"
        ),
        flux3_klein_live_model_name(
            capabilities, profile, node="VAELoader", field="vae_name"
        ),
    )
    return resolved if all(value is not None for value in resolved) else None  # type: ignore[return-value]


def flux3_klein_live_upsampler_name(
    capabilities: Any,
) -> str | None:
    """Resolve the unique official TextGenerate CLIP enum spelling."""

    values = _live_enum_values(capabilities, "CLIPLoader", "clip_name")
    expected = FLUX3_KLEIN_UPSAMPLER_FILENAME
    if expected in values:
        return expected
    matches = [
        value
        for value in values
        if value.replace("\\", "/").rsplit("/", 1)[-1] == expected
    ]
    return matches[0] if len(matches) == 1 else None


def flux3_klein_missing_components(
    capabilities: Any,
    profile_or_filename: Flux3KleinProfile | str,
) -> tuple[str, ...]:
    """Return missing live ``/object_info`` facts for one variant.

    ``capabilities`` is intentionally duck typed so this pure module can be
    used by tests and domain-adjacent code without importing ``Comfy``.  The
    adapter's ``ComfyCapabilities`` provides the same attributes.
    """

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, Flux3KleinProfile)
        else flux3_klein_profile_for_model_key(profile_or_filename)
    )
    if profile is None:
        raise ValueError("unknown FLUX.3 Image Klein profile")
    if capabilities is None:
        return ("comfy_unavailable",)
    if isinstance(capabilities, Mapping):
        available = capabilities.get("available")
        node_classes = capabilities.get("node_classes", ())
    else:
        available = getattr(capabilities, "available", None)
        node_classes = getattr(capabilities, "node_classes", ())
    if available is not True:
        return ("comfy_unavailable",)
    if not isinstance(node_classes, (tuple, list, set, frozenset)):
        node_classes = ()
    required_nodes = flux3_klein_required_nodes(profile)
    missing: list[str] = [
        node
        for node in sorted(required_nodes)
        if node not in set(node_classes)
    ]
    for node, field, expected in (
        ("UNETLoader", "unet_name", profile.filename),
        ("CLIPLoader", "clip_name", FLUX3_KLEIN_ENCODER_FILENAME),
        ("VAELoader", "vae_name", FLUX3_KLEIN_VAE_FILENAME),
    ):
        values = _live_enum_values(capabilities, node, field)
        if expected in values:
            continue
        matches = [
            value
            for value in values
            if value.replace("\\", "/").rsplit("/", 1)[-1] == expected
        ]
        if len(matches) > 1:
            missing.append(f"ambiguous:{node}.{field}={expected}")
        elif not matches:
            missing.append(f"{node}.{field}={expected}")
    if flux3_klein_live_upsampler_name(capabilities) is None:
        missing.append(f"CLIPLoader.clip_name={FLUX3_KLEIN_UPSAMPLER_FILENAME}")
    if FLUX3_KLEIN_CLIP_TYPE not in _live_enum_values(capabilities, "CLIPLoader", "type"):
        missing.append("CLIPLoader.type=flux3")
    return tuple(missing)


__all__ = [
    "FLUX3_KLEIN_2K_PRESETS",
    "FLUX3_KLEIN_BASE_FILENAME",
    "FLUX3_KLEIN_BASE_MODEL_ID",
    "FLUX3_KLEIN_BASE_MODEL_KEY",
    "FLUX3_KLEIN_BASE_SELECTION_ID",
    "FLUX3_KLEIN_CLIP_TYPE",
    "FLUX3_KLEIN_DISTILLED_MODEL_ID",
    "FLUX3_KLEIN_DISTILLED_MODEL_KEY",
    "FLUX3_KLEIN_DISTILLED_SELECTION_ID",
    "FLUX3_KLEIN_ENCODER_FILENAME",
    "FLUX3_KLEIN_ENGINE_ID",
    "FLUX3_KLEIN_ENGINE_KEY",
    "FLUX3_KLEIN_FAMILY_ID",
    "FLUX3_KLEIN_FAMILY_KEY",
    "FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT",
    "FLUX3_KLEIN_MAX_REFERENCES",
    "FLUX3_KLEIN_PROFILES",
    "FLUX3_KLEIN_REQUIRED_NODES",
    "FLUX3_KLEIN_SD_FILENAME",
    "FLUX3_KLEIN_SD_MODEL_ID",
    "FLUX3_KLEIN_SD_MODEL_KEY",
    "FLUX3_KLEIN_SD_SELECTION_ID",
    "FLUX3_KLEIN_T2I_SYSTEM_PROMPT",
    "FLUX3_KLEIN_UPSAMPLER_FILENAME",
    "FLUX3_KLEIN_VAE_FILENAME",
    "FLUX3_KLEIN_WORKFLOW",
    "Flux3KleinProfile",
    "Flux3KleinResolutionPreset",
    "flux3_klein_live_model_components",
    "flux3_klein_live_model_name",
    "flux3_klein_live_upsampler_name",
    "flux3_klein_missing_components",
    "flux3_klein_profile_for_model_key",
    "flux3_klein_profile_for_selection",
    "flux3_klein_required_nodes",
    "is_flux3_klein_selection",
    "resolve_flux3_klein_profile",
]
