import type { VideoCreativePrompt } from "./assistantEditingTypes";

export const VIDEO_COMPONENT_ROLES = ["situation", "background", "lighting", "composition", "style", "pose", "expression", "character", "outfit", "camera", "motion", "timeline", "audio_dialogue", "reference_alignment", "fragment"] as const;
export type VideoComponentRole = typeof VIDEO_COMPONENT_ROLES[number];
export interface VideoComponentRequest {
  selections: Partial<Record<VideoComponentRole, string[]>>;
  provider?: string;
  workflow?: string;
  family?: string;
}
export interface VideoComponentResult {
  prompt: VideoCreativePrompt;
  provenance: { profile_id: string; profile_version: string; components: Array<{ role: string; component_id: string; component_revision_id: string; checksum: string }> };
  h3_composer: { draft: { shots: Array<{ shot_id: string; start_time_ms: number | null; description_ja: string; camera: { preset: string; speed: string | null; amplitude: string | null; freeform: string }; transition: string }> }; unmapped_fields: Record<string, string | string[]>; guide: Record<string, unknown> } | null;
}

export function videoPromptToText(prompt: VideoCreativePrompt): string {
  return [prompt.scene, prompt.subject_action, prompt.motion, prompt.camera, prompt.timeline, prompt.audio_dialogue, prompt.reference_alignment, prompt.constraints.join("; ")].filter(value => value.trim()).join("\n");
}
