/**
 * Human-facing H3 Composer draft.  This is deliberately separate from the
 * canonical H3BaseContent/H3ReferenceContent response: the draft captures
 * director intent and editing identity before deterministic compilation.
 */
export type H3ComposerSurface = "quick" | "directed";
export type H3Style = "auto" | "motion_graphics" | "cinematic" | "live_action" | "2d_animation" | "3d_cg" | "claymation" | "watercolor" | "vintage_film" | "custom";
export type H3SoundMode = "auto" | "custom" | "none";
export type H3ReferenceRole = "appearance" | "motion" | "style" | "first_frame" | "last_frame" | "audio" | "custom";

/** Fixed creative-profile identifier shared with the H3 planner contract. */
export const H3_MOTION_GRAPHICS_PROFILE_VERSION = "motion_graphics_v1" as const;

/**
 * Motion Graphics target beat count is derived from the draft duration, never
 * from an LLM response.  Draft durations are stored in milliseconds.
 */
export function h3MotionGraphicsBeatCount(durationMs: number): 3 | 4 | 5 {
  const durationSeconds = Math.max(0, durationMs) / 1000;
  if (durationSeconds <= 5) return 3;
  if (durationSeconds <= 10) return 4;
  return 5;
}

/** Convenience alias for callers that already work in seconds. */
export function h3MotionGraphicsBeatCountFromSeconds(durationSeconds: number): 3 | 4 | 5 {
  return h3MotionGraphicsBeatCount(Math.max(0, durationSeconds) * 1000);
}

export const motionGraphicsBeatCount = h3MotionGraphicsBeatCount;

/** Remove a previously compiled Motion profile from a hydrated brief. */
export function h3MotionGraphicsBrief(brief: string): string {
  const marker = `\ncreative_profile: ${H3_MOTION_GRAPHICS_PROFILE_VERSION}`;
  const profileStart = brief.indexOf(marker);
  if (profileStart < 0) return brief;
  const prefix = brief.slice(0, profileStart);
  const durationStart = prefix.indexOf("\nDuration:");
  return (durationStart >= 0 ? prefix.slice(0, durationStart) : prefix).trim();
}

export const stripMotionGraphicsProfile = h3MotionGraphicsBrief;

/**
 * Infer an exact primary title from a short brief.  This intentionally uses
 * Unicode code points (Array.from) rather than UTF-16 length.
 */
export function h3MotionGraphicsPrimaryTitle(brief: string): string | undefined {
  const value = h3MotionGraphicsBrief(brief).trim();
  if (!value || Array.from(value).length > 40 || value.includes("\n") || value.includes("\r") || value.includes("\u2028") || value.includes("\u2029")) return undefined;
  if (/[。.!?！？"“”]/u.test(value)) return undefined;
  return value;
}

export const inferMotionGraphicsPrimaryTitle = h3MotionGraphicsPrimaryTitle;

/** Fixed, deterministic profile block appended only for Motion graphics. */
export function h3MotionGraphicsProfileBlock(draft: Pick<H3DirectorDraft, "briefJa" | "durationMs">): string {
  const title = h3MotionGraphicsPrimaryTitle(draft.briefJa);
  const exactTitle = title === undefined ? "none" : `"${title}"`;
  return [
    `creative_profile: ${H3_MOTION_GRAPHICS_PROFILE_VERSION}`,
    `target_beat_count: ${h3MotionGraphicsBeatCount(draft.durationMs)}`,
    `primary_on_screen_text_exact: ${exactTitle}`,
    "",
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
  ].join("\n");
}

export const motionGraphicsProfileBlock = h3MotionGraphicsProfileBlock;

/** Compile the Quick surface through the same profile helper as Directed. */
export function compileMotionGraphicsRequest(brief: string, draft: H3DirectorDraft): string {
  const briefValue = h3MotionGraphicsBrief(brief).trim() || "動画の制作意図を構成する。";
  return `${briefValue}\n${h3MotionGraphicsProfileBlock({ ...draft, briefJa: briefValue })}`;
}

export interface H3DialogueDraft {
  dialogueId: string;
  speakerStableId: string;
  language: "ja" | "en" | "other";
  exactText: string;
  voiceover: boolean;
  continuesAcrossCut: boolean;
  cutoffAtEnd: boolean;
}

export interface H3CameraDraft {
  preset: string;
  speed: string;
  amplitude: string;
  freeform: string;
}

export interface H3ShotDraft {
  shotId: string;
  startTimeMs: number | null;
  descriptionJa: string;
  camera: H3CameraDraft;
  transition: string;
  dialogues: H3DialogueDraft[];
}

export interface H3ReferenceDraft {
  referenceId: string;
  assetId?: string;
  mediaType: "picture" | "video" | "audio";
  label: string;
  role: H3ReferenceRole;
  description: string;
  use: string;
  ignore: string;
}

export interface H3DirectorDraft {
  schemaVersion: 1;
  kind: "h3_director_draft";
  draftId: string;
  mode: H3ComposerSurface;
  h3Mode: "T2VA" | "I2VA" | "FL2VA" | "L2VA" | "RF2VA";
  briefJa: string;
  durationMs: number;
  style: H3Style;
  customStyle: string;
  shots: H3ShotDraft[];
  references: H3ReferenceDraft[];
  onScreenTexts: string[];
  ambience: { mode: H3SoundMode; value: string };
  nonDiegeticMusic: { mode: H3SoundMode; value: string };
  speakerRegistry: Record<string, string>;
  referenceRegistry: Record<string, string>;
}

let sequence = 0;
export function stableDraftId(prefix: string): string {
  sequence += 1;
  return `${prefix}_${Date.now().toString(36)}_${sequence.toString(36)}`;
}

export function createDefaultDirectorDraft(briefJa = ""): H3DirectorDraft {
  const shotId = stableDraftId("shot");
  return {
    schemaVersion: 1,
    kind: "h3_director_draft",
    draftId: stableDraftId("draft"),
    mode: "quick",
    h3Mode: "T2VA",
    briefJa,
    durationMs: 5000,
    style: "auto",
    customStyle: "",
    shots: [{ shotId, startTimeMs: 0, descriptionJa: "", camera: { preset: "Static", speed: "", amplitude: "", freeform: "" }, transition: "Cut", dialogues: [] }],
    references: [],
    onScreenTexts: [],
    ambience: { mode: "auto", value: "" },
    nonDiegeticMusic: { mode: "auto", value: "" },
    speakerRegistry: {},
    referenceRegistry: {},
  };
}

export function cloneDirectorDraft(draft: H3DirectorDraft): H3DirectorDraft {
  return JSON.parse(JSON.stringify(draft)) as H3DirectorDraft;
}

function timecode(value: number | null, index: number): string {
  if (index === 0) return "00:00.000";
  if (value === null || value === undefined) return "Auto";
  const safe = Math.max(0, Math.round(value));
  const minutes = Math.floor(safe / 60000).toString().padStart(2, "0");
  const seconds = Math.floor((safe % 60000) / 1000).toString().padStart(2, "0");
  return `${minutes}:${seconds}.${(safe % 1000).toString().padStart(3, "0")}`;
}

/** Deterministic, human-readable upstream request for the existing H3 job API. */
export function compileDirectorDraft(draft: H3DirectorDraft): string {
  const lines: string[] = [];
  lines.push((draft.style === "motion_graphics" ? h3MotionGraphicsBrief(draft.briefJa) : draft.briefJa).trim() || "動画の制作意図を構成する。");
  lines.push(`Duration: ${(draft.durationMs / 1000).toFixed(3)}s`);
  lines.push(`Style: ${draft.style === "custom" ? draft.customStyle || "Custom" : draft.style === "motion_graphics" ? "Motion graphics" : draft.style}`);
  // Keep all pre-existing styles byte-identical.  Motion graphics is the
  // sole style that receives the deterministic Creative Profile envelope.
  if (draft.style === "motion_graphics") lines.push(h3MotionGraphicsProfileBlock(draft));
  draft.shots.forEach((shot, index) => {
    lines.push(`[Shot ${index + 1}] At ${timecode(shot.startTimeMs, index)}`);
    if (shot.descriptionJa.trim()) lines.push(`Scene / Action: ${shot.descriptionJa.trim()}`);
    const camera = [shot.camera.preset, shot.camera.speed && `speed ${shot.camera.speed}`, shot.camera.amplitude && `amplitude ${shot.camera.amplitude}`, shot.camera.freeform].filter(Boolean).join(", ");
    if (camera) lines.push(`Camera: ${camera}`);
    if (shot.transition.trim()) lines.push(`Transition: ${shot.transition.trim()}`);
    shot.dialogues.forEach((dialogue) => {
      const speaker = draft.speakerRegistry[dialogue.speakerStableId] || dialogue.speakerStableId;
      const flags = [dialogue.voiceover ? "voiceover" : "diegetic", dialogue.continuesAcrossCut ? "across cut" : "", dialogue.cutoffAtEnd ? "cutoff" : ""].filter(Boolean).join(", ");
      lines.push(`Dialogue (${speaker}, ${dialogue.language}${flags ? `, ${flags}` : ""}): ${dialogue.exactText}`);
    });
  });
  if (draft.onScreenTexts.length) lines.push(`On-screen text (exact): ${draft.onScreenTexts.filter(Boolean).join(" | ")}`);
  const sound = (label: string, value: { mode: H3SoundMode; value: string }) => lines.push(`${label}: ${value.mode === "none" ? "N/A" : value.mode === "custom" ? value.value || "N/A" : "Auto"}`);
  sound("Ambience", draft.ambience);
  sound("Non-diegetic music", draft.nonDiegeticMusic);
  draft.references.forEach((reference, index) => lines.push(`<${reference.mediaType[0].toUpperCase()}${reference.mediaType.slice(1)} ${index + 1}> ${reference.role}: ${reference.description || reference.use || "Use the scoped reference."}${reference.ignore ? ` Ignore: ${reference.ignore}` : ""}`));
  return lines.join("\n");
}

export function draftHasMeaningfulContent(draft: H3DirectorDraft): boolean {
  return Boolean(draft.briefJa.trim() || draft.shots.some((shot) => shot.descriptionJa.trim() || shot.dialogues.some((dialogue) => dialogue.exactText.trim())) || draft.references.length || draft.onScreenTexts.some(Boolean));
}
