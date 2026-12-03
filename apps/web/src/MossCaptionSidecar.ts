import { parseMossCaptionTriplet } from "./api/mossCaptionClient";
import type { MossCaptionTriplet } from "./api/mossCaptionTypes";

export const MOSS_CAPTION_SIDECAR_SCHEMA = "generation-studio.moss-image-caption" as const;
export const MOSS_CAPTION_SIDECAR_SCHEMA_VERSION = 1 as const;
export const MOSS_SD_SCRIPTS_SEPARATOR = "---===---";

export interface MossCaptionSidecar {
  schema: typeof MOSS_CAPTION_SIDECAR_SCHEMA;
  schemaVersion: typeof MOSS_CAPTION_SIDECAR_SCHEMA_VERSION;
  source: { sha256: string };
  model: { profileId: string; modelRevision: string };
  promptRevision: string;
  captions: MossCaptionTriplet;
}

export type MossCaptionSidecarParseResult =
  | { valid: true; sidecar: MossCaptionSidecar }
  | { valid: false; error: string };

function object(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function hasForbiddenControlCharacter(value: string): boolean {
  return Array.from(value).some((character) => {
    const codePoint = character.codePointAt(0);
    return codePoint !== undefined && (codePoint <= 0x1f || codePoint === 0x7f);
  });
}

function replaceControlCharacters(value: string): string {
  return Array.from(value, (character) => {
    const codePoint = character.codePointAt(0);
    return codePoint !== undefined && codePoint <= 0x1f ? "-" : character;
  }).join("");
}

/** Validate caption-only MOSS sidecars and bind them to one selected image checksum. */
export function parseMossCaptionSidecar(input: string, expectedChecksum: string): MossCaptionSidecarParseResult {
  let parsed: unknown;
  try { parsed = JSON.parse(input) as unknown; } catch { return { valid: false, error: "This file is not valid JSON." }; }
  const raw = object(parsed);
  if (raw.schema !== MOSS_CAPTION_SIDECAR_SCHEMA || raw.schemaVersion !== MOSS_CAPTION_SIDECAR_SCHEMA_VERSION) {
    return { valid: false, error: "This is not a supported caption sidecar. Layout JSON is not supported." };
  }
  const source = object(raw.source);
  const checksum = typeof source.sha256 === "string" ? source.sha256 : "";
  if (!/^[a-f0-9]{64}$/.test(checksum)) return { valid: false, error: "The sidecar source checksum is invalid." };
  if (checksum !== expectedChecksum.toLowerCase()) return { valid: false, error: "The sidecar checksum does not match the selected image." };
  const model = object(raw.model);
  const safePinnedId = (value: unknown): value is string => typeof value === "string"
    && value.trim().length > 0
    && value.length <= 128
    && !hasForbiddenControlCharacter(value)
    && !/^(?:https?:|file:|[A-Za-z]:[\\/])/i.test(value);
  if (!safePinnedId(model.profileId) || !safePinnedId(model.modelRevision)) {
    return { valid: false, error: "The sidecar does not include its pinned profile revision." };
  }
  if (!safePinnedId(raw.promptRevision)) return { valid: false, error: "The sidecar does not include its prompt revision." };
  const captions = parseMossCaptionTriplet(raw.captions);
  if (!captions) return { valid: false, error: "The sidecar needs non-empty long, medium, and short captions without the sd-scripts separator." };
  return {
    valid: true,
    sidecar: {
      schema: MOSS_CAPTION_SIDECAR_SCHEMA,
      schemaVersion: MOSS_CAPTION_SIDECAR_SCHEMA_VERSION,
      source: { sha256: checksum },
      model: { profileId: model.profileId, modelRevision: model.modelRevision },
      promptRevision: raw.promptRevision,
      captions,
    },
  };
}

/** Keep candidate-internal newlines; the sd-scripts separator is the only boundary. */
export function serializeMossCaptionSdScripts(captions: MossCaptionTriplet): string {
  const validated = parseMossCaptionTriplet(captions);
  if (!validated) throw new Error("Captions must be non-empty and must not contain an sd-scripts separator line.");
  return [
    `---===--- # long\n${validated.long}`,
    `---===--- # medium\n${validated.medium}`,
    `---===--- # short\n${validated.short}`,
  ].join("\n");
}

export function serializeMossCaptionSidecar(sidecar: MossCaptionSidecar): string {
  const parsed = parseMossCaptionSidecar(JSON.stringify(sidecar), sidecar.source.sha256);
  if (parsed.valid === false) throw new Error("Caption sidecar data is invalid.");
  return `${JSON.stringify(parsed.sidecar, null, 2)}\n`;
}

export function mossCaptionSidecarBaseName(label: string, checksum: string): string {
  const stem = replaceControlCharacters(label.replace(/\.[^.]+$/, "").normalize("NFKC").replace(/[<>:"/\\|?*]/g, "-")).replace(/[. ]+$/g, "").trim().replace(/\s+/g, "-").slice(0, 80) || "caption";
  const suffix = /^[a-f0-9]{8,}$/i.test(checksum) ? checksum.slice(0, 8).toLowerCase() : "unknown";
  return `${stem}--${suffix}`;
}

export function mossCaptionTripletFromResult(value: unknown): MossCaptionTriplet | null {
  return parseMossCaptionTriplet(value);
}
