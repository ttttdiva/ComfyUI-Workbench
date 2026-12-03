"""部品revisionから動画用の編集可能なプロンプトを組み立てる。"""

from collections import defaultdict
from typing import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from .creative_prompt import VideoCreativePrompt
from .h3 import H3DirectorCamera, H3DirectorDraft, H3DirectorShot
from .prompt_profiles import PromptProfile
from .variation_program import PromptComponentRevision, rewrite_prompt_emphasis


ROLE_FIELDS = {
    "situation": "scene", "background": "scene", "lighting": "scene",
    "composition": "scene", "style": "scene",
    "pose": "subject_action", "expression": "subject_action",
    "character": "subject_action", "outfit": "subject_action",
    "camera": "camera", "motion": "motion", "timeline": "timeline",
    "audio_dialogue": "audio_dialogue", "reference_alignment": "reference_alignment",
    "fragment": "constraints",
}


class ComponentPin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    role: str
    component_id: str
    component_revision_id: str
    checksum: str


class VideoComponentProvenance(BaseModel):
    profile_id: str
    profile_version: str
    components: tuple[ComponentPin, ...]


class VideoComponentResult(BaseModel):
    prompt: VideoCreativePrompt
    provenance: VideoComponentProvenance


def compose_video_prompt(selections: Mapping[str, Sequence[PromptComponentRevision]], profile: PromptProfile) -> VideoComponentResult:
    if profile.media != "video":
        raise ValueError("video profile required")
    fields: dict[str, list[str]] = defaultdict(list)
    pins = []
    for role, revisions in selections.items():
        if role not in ROLE_FIELDS:
            raise ValueError(f"unsupported component role: {role}")
        for revision in revisions:
            if role != "fragment" and revision.role_id != role:
                raise ValueError("component role mismatch")
            if role == "fragment" and str(revision.component_kind.value) != "fragment":
                raise ValueError("fragment component required")
            text = (revision.natural_text or "").strip()
            if not text:
                text = ", ".join(rewrite_prompt_emphasis(segment.template_source, target="plain").strip() for segment in revision.positive_segments if segment.template_source.strip())
            if text:
                fields[ROLE_FIELDS[role]].append(text)
            pins.append(ComponentPin(role=role, component_id=revision.component_id, component_revision_id=revision.component_revision_id, checksum=revision.checksum))
    payload = {key: ", ".join(values) for key, values in fields.items() if key != "constraints"}
    payload["constraints"] = tuple(dict.fromkeys(fields.get("constraints", ())))
    return VideoComponentResult(prompt=VideoCreativePrompt(**payload), provenance=VideoComponentProvenance(profile_id=profile.profile_id, profile_version=profile.profile_version, components=tuple(pins)))


def to_h3_composer(prompt: VideoCreativePrompt) -> dict:
    """Shotに移せない内容を未対応欄として保持する。"""
    description = "\n".join(value for value in (prompt.scene, prompt.subject_action, prompt.motion) if value)
    shots = (H3DirectorShot(shot_id="shot_000001", description_ja=description, camera=H3DirectorCamera(freeform=prompt.camera)),) if description else ()
    # updated_atは永続化時にComposer側が付与する。
    draft = H3DirectorDraft(shots=shots).model_dump(mode="json", exclude={"updated_at"})
    unmapped = {key: value for key, value in {
        "timeline": prompt.timeline, "audio_dialogue": prompt.audio_dialogue,
        "constraints": list(prompt.constraints), "reference_alignment": prompt.reference_alignment,
        "camera": prompt.camera if not shots else "",
        "camera_preset": "Static は既定値です。カメラの動きに合わせて選択してください。" if shots and prompt.camera else "",
    }.items() if value}
    return {"draft": draft, "unmapped_fields": unmapped}
