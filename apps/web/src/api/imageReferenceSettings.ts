import { StudioApiError } from "./client";
import type { ImageReferencePatchIdentity } from "./types";

export const RETIRED_ANIMA_INPAINT_REFERENCE_ID = "anima_lllite_inpaint_v2";
export const RETIRED_IMAGE_REFERENCE_REASON =
  "The saved reference adapter anima_lllite_inpaint_v2 is retired. Select a current Reference adapter before creating a new Run.";

export const IMAGE_REFERENCE_SETTING_IDS = [
  "reference_mode",
  "reference_role_ref_kv_strength",
  "reference_patch_id",
  "reference_strength",
  "reference_start_percent",
  "reference_end_percent",
  "reference_v2_strength",
  "reference_v2_guidance",
  "reference_v2_end",
  "reference_v2_correction",
  "snapref_mode", "snapref_fidelity",
  "snapref_strength_1", "snapref_strength_2", "snapref_strength_3", "snapref_strength_4",
  "snapref_strength_5", "snapref_strength_6", "snapref_strength_7", "snapref_strength_8",
] as const;

export function hasRetiredImageReference(settings: Readonly<Record<string, unknown>> | null | undefined): boolean {
  return settings?.reference_patch_id === RETIRED_ANIMA_INPAINT_REFERENCE_ID;
}

export function assertCurrentImageReference(settings: Readonly<Record<string, unknown>> | null | undefined): void {
  if (hasRetiredImageReference(settings)) {
    throw new StudioApiError(422, "invalid_request", RETIRED_IMAGE_REFERENCE_REASON);
  }
}

export function isImageReferenceProvenanceSetting(key: string): boolean {
  return /^reference_?patch_?(?:identity|sha256|revision)/i.test(key);
}

export function mapImageReferencePatchIdentity(value: unknown, expectedPatchId?: string): ImageReferencePatchIdentity | undefined {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return undefined;
  const source = value as Record<string, unknown>;
  const patchId = source.patch_id ?? source.patchId;
  const sha256 = source.sha256;
  const revision = source.revision;
  const filename = source.filename;
  const byteSize = source.byte_size ?? source.byteSize;
  const condInChannels = source.cond_in_channels ?? source.condInChannels;
  const inpaintMaskedInput = source.inpaint_masked_input ?? source.inpaintMaskedInput;
  if (
    typeof patchId !== "string" || !/^[A-Za-z0-9_-]{1,160}$/.test(patchId) ||
    (expectedPatchId !== undefined && patchId !== expectedPatchId) ||
    typeof sha256 !== "string" || !/^[A-Fa-f0-9]{64}$/.test(sha256) ||
    typeof revision !== "string" || !/^[A-Fa-f0-9]{40}$/.test(revision) ||
    typeof filename !== "string" || !/^[A-Za-z0-9_. -]{1,240}\.safetensors$/.test(filename) ||
    typeof byteSize !== "number" || !Number.isSafeInteger(byteSize) || byteSize <= 0 ||
    condInChannels !== 4 || inpaintMaskedInput !== true
  ) return undefined;
  return { patchId, sha256, revision, filename, byteSize, condInChannels, inpaintMaskedInput };
}
