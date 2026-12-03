"""Server-owned MiniMax H3 Character Swap semantic preset."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

CHARACTER_SWAP_PRESET_ID = "ppl_h3_character_swap_v1"
CHARACTER_SWAP_LORA_FILENAME = "h3_character_swap_pro4500_1000.safetensors"
CHARACTER_SWAP_REF2VA_MODEL_FILENAME = "minimax_h3_ref2va_pruned_nvfp4.safetensors"
CHARACTER_SWAP_DEFAULT_STRENGTH = 1.0
CHARACTER_SWAP_DURATION_SECONDS = 5.0
# H3Plan/H3Job retain the selected natural-language planner provider/model for
# request provenance.  A generated H3PlanRevision, however, is authored by
# this fixed server compiler and must not claim that an LLM produced it.
CHARACTER_SWAP_COMPILER_PROVIDER_ID = "server_deterministic_compiler"
CHARACTER_SWAP_COMPILER_MODEL_ID = "h3_character_swap_v1"
CHARACTER_SWAP_KIND = "h3_reference"
CHARACTER_SWAP_SECTION_ORDER = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)

# These phrases are server-owned semantic contract tokens.  They deliberately
# describe ownership rather than attempting to blacklist every possible scene
# adjective a provider might invent.
CHARACTER_SWAP_VIDEO_SUBJECT_DESCRIPTION = (
    "<Video 1> is the source video owning visual style, lighting, palette, environment, "
    "framing, camera, background, composition, motion, timing, and all non-target people/objects. "
    "This is an in-place replacement, not an addition: exactly one existing target person in <Video 1> "
    "is replaced, the source person count remains unchanged, and the target's original spatial/temporal "
    "role/trajectory remains occupied. All non-target people are preserved."
)
CHARACTER_SWAP_PICTURE_SUBJECT_DESCRIPTION = (
    "<Picture 1> is the replacement character reference owning target identity, appearance, "
    "outfit, and character design only. This is an in-place replacement, not an addition: it replaces exactly "
    "one existing target person in <Video 1> in place; the original target identity/appearance is removed "
    "completely, and <Picture 1> occupies the target's original spatial/temporal role/trajectory. The source "
    "person count remains unchanged; never introduce an additional, fourth, or new person; all non-target "
    "people are preserved."
)
CHARACTER_SWAP_SUMMARY = (
    "[video editing + reference generation] Perform a surgical in-place replacement, not an addition: "
    "exactly one existing target person in <Video 1> is replaced by <Picture 1>; source person count "
    "unchanged; remove the original target identity/appearance completely; <Picture 1> must occupy "
    "the target's original spatial/temporal role/trajectory; never introduce an additional, fourth, or new "
    "person; all non-target people are preserved. Preserve "
    "<Video 1> source visual style, lighting, palette, environment, framing, camera, background, "
    "composition, motion, and timing; replace only the target person's identity, appearance, outfit, and "
    "character design with <Picture 1>."
)
CHARACTER_SWAP_RETENTION_ANALYSIS = (
    "<Video 1>: fully_preserved - preserve source visual style/lighting/palette/environment/"
    "framing/camera/background/composition/motion/timing and all non-target people/objects; replace "
    "exactly one existing target person in place, keep the source person count unchanged, remove the "
    "original target identity/appearance completely, and retain the target's original spatial/temporal "
    "role/trajectory. All non-target people are preserved.\n"
    "<Picture 1>: attribute_transfer - identity-only transfer of target identity/appearance/outfit/character "
    "design into that one existing target role; <Picture 1> occupies the target's original spatial/temporal "
    "role/trajectory and must never introduce an additional, fourth, or new person."
)
CHARACTER_SWAP_DETAILED_DESCRIPTION = (
    "Source visual style, lighting, palette, environment, framing, camera, background, composition, "
    "motion, timing, and all non-target people/objects from <Video 1> are fully preserved; all non-target "
    "people remain preserved. [Shot 1] This is an in-place replacement, not an addition: exactly one "
    "existing target person in <Video 1> is replaced by <Picture 1>, the source person count remains "
    "unchanged, the original target identity/appearance is removed completely, and <Picture 1> occupies "
    "the target's original spatial/temporal role/trajectory. Never introduce an additional, fourth, or new "
    "person. The edit keeps the source framing, background, composition, motion, and timing exactly; the "
    "camera holds that source continuity; replace only the target person's identity, appearance, outfit, "
    "and character design with <Picture 1>."
)
CHARACTER_SWAP_OVERALL_SOUNDSCAPE = (
    "The soundscape and soundtrack handling remain governed by <Video 1>; no new audio is inferred, "
    "and the original soundtrack is not automatically preserved, while <Picture 1> contributes no audio."
)
CHARACTER_SWAP_NON_DIEGETIC_MUSIC = "None."


def _contract_error(field: str) -> dict[str, str]:
    """Return bounded, provider-independent Character Swap error metadata."""

    return {
        "code": "character_swap_source_ownership",
        "field": field,
        "message": "Character Swap content must use the server-owned source/identity contract",
    }


def character_swap_content_mapping() -> dict[str, Any]:
    """Return a fresh JSON-shaped copy of the fixed Character Swap content."""

    return {
        "kind": CHARACTER_SWAP_KIND,
        "section_order": list(CHARACTER_SWAP_SECTION_ORDER),
        "subject_definitions": [
            {"label": "<Video 1>", "description": CHARACTER_SWAP_VIDEO_SUBJECT_DESCRIPTION},
            {"label": "<Picture 1>", "description": CHARACTER_SWAP_PICTURE_SUBJECT_DESCRIPTION},
        ],
        "summary": CHARACTER_SWAP_SUMMARY,
        "retention_analysis": CHARACTER_SWAP_RETENTION_ANALYSIS,
        "detailed_description": CHARACTER_SWAP_DETAILED_DESCRIPTION,
        "overall_soundscape": CHARACTER_SWAP_OVERALL_SOUNDSCAPE,
        "non_diegetic_music": CHARACTER_SWAP_NON_DIEGETIC_MUSIC,
    }


def _json_shape(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_shape(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_shape(item) for item in value]
    return value


def validate_character_swap_content(content: Mapping[str, Any] | Any) -> list[dict[str, str]]:
    """Require exact equality with the server-owned Character Swap envelope.

    Generic H3 validation checks the typed shape and ordinary reference rules,
    but this operation has one immutable semantic plan.  Comparing the whole
    JSON-shaped mapping rejects appended prose, ownership contradictions,
    invented scenes, extra sections, and altered audio claims without copying
    provider text into errors or repair prompts.
    """

    if isinstance(content, Mapping):
        raw = content
    else:
        model_dump = getattr(content, "model_dump", None)
        if not callable(model_dump):
            return [_contract_error("content")]
        try:
            raw = model_dump(mode="json")
        except (TypeError, ValueError):
            return [_contract_error("content")]
    if not isinstance(raw, Mapping) or _json_shape(raw) != character_swap_content_mapping():
        return [_contract_error("content")]
    return []


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def character_swap_requested(controls: Any) -> bool:
    if controls is None:
        return False
    if isinstance(controls, Mapping):
        return controls.get("pipeline_preset_id") == CHARACTER_SWAP_PRESET_ID
    return getattr(controls, "pipeline_preset_id", None) == CHARACTER_SWAP_PRESET_ID


def validate_character_swap_bindings(bindings: Sequence[Any]) -> None:
    """Require EXACTLY one <Video 1> and one <Picture 1> with no extra bindings."""

    videos = [
        item for item in bindings
        if _field(item, "media_type") == "video"
        and _field(item, "label") == "<Video 1>"
        and _field(item, "role") == "reference"
    ]
    pictures = [
        item for item in bindings
        if _field(item, "media_type") == "picture"
        and _field(item, "label") == "<Picture 1>"
        and _field(item, "role") == "reference"
    ]

    # Check for required slots
    if len(videos) != 1:
        raise ValueError("Character Swap requires exactly one Source Video bound as <Video 1>")
    if len(pictures) != 1:
        raise ValueError("Character Swap requires exactly one Replacement Character bound as <Picture 1>")

    # Reject any other bindings (fail closed)
    if len(bindings) != 2:
        extra_bindings = [
            item for item in bindings
            if not (
                (_field(item, "media_type") == "video" and _field(item, "label") == "<Video 1>" and _field(item, "role") == "reference") or
                (_field(item, "media_type") == "picture" and _field(item, "label") == "<Picture 1>" and _field(item, "role") == "reference")
            )
        ]
        if extra_bindings:
            extra_labels = [_field(item, "label") or "unlabeled" for item in extra_bindings]
            raise ValueError(f"Character Swap allows only <Video 1> and <Picture 1>. Found extra bindings: {', '.join(extra_labels)}")
        else:
            raise ValueError("Character Swap detected incorrect binding configuration")


def character_swap_prompt_request(target_prompt: str) -> str:
    target = str(target_prompt or "").strip()
    if not target:
        raise ValueError("Character Swap target person / prompt is required")
    return (
        f"{target}\n\n"
        "Character Swap execution intent: <Video 1> is the source clip and owns visual style, lighting, palette, "
        "environment, camera, background, composition, motion, timing, and all non-target people/objects as closely "
        "as possible. Perform an in-place replacement, not an addition: replace exactly one existing target "
        "person in <Video 1> with <Picture 1>, source person count unchanged, and remove the original "
        "target identity/appearance completely. <Picture 1> must occupy the target's original spatial/temporal "
        "role/trajectory; never introduce an additional, fourth, or new person; preserve all non-target people. "
        "<Picture 1> is the replacement character reference and owns the target person's identity, appearance, "
        "outfit, and character design only. Replace only the person identified by the user; preserve the rest of "
        "the source scene. "
        "Do not require or invent a trigger word. Treat exact source soundtrack preservation as unavailable unless the "
        "runtime explicitly provides it."
    )


__all__ = [
    "CHARACTER_SWAP_COMPILER_MODEL_ID",
    "CHARACTER_SWAP_COMPILER_PROVIDER_ID",
    "CHARACTER_SWAP_DEFAULT_STRENGTH",
    "CHARACTER_SWAP_DETAILED_DESCRIPTION",
    "CHARACTER_SWAP_DURATION_SECONDS",
    "CHARACTER_SWAP_KIND",
    "CHARACTER_SWAP_LORA_FILENAME",
    "CHARACTER_SWAP_NON_DIEGETIC_MUSIC",
    "CHARACTER_SWAP_OVERALL_SOUNDSCAPE",
    "CHARACTER_SWAP_PICTURE_SUBJECT_DESCRIPTION",
    "CHARACTER_SWAP_PRESET_ID",
    "CHARACTER_SWAP_REF2VA_MODEL_FILENAME",
    "CHARACTER_SWAP_RETENTION_ANALYSIS",
    "CHARACTER_SWAP_SECTION_ORDER",
    "CHARACTER_SWAP_SUMMARY",
    "CHARACTER_SWAP_VIDEO_SUBJECT_DESCRIPTION",
    "character_swap_content_mapping",
    "character_swap_prompt_request",
    "character_swap_requested",
    "validate_character_swap_bindings",
    "validate_character_swap_content",
]
