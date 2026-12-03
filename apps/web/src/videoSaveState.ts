/**
 * Return the semantic identity used by Project Video's save boundary.
 *
 * The Video form can temporarily include a small set of optional controls
 * with a `null` value, while the server projection omits those top-level
 * controls. Object key order is also not semantic for the JSONB settings map.
 * Keep arrays ordered and retain meaningful scalar values (including `false`,
 * `0`, `""`, and semantic nulls). The input tree is never mutated.
 */
const SERVER_OMITTED_NULL_KEYS = new Set([
  "channels",
  "sampleRateHz",
  "sample_rate_hz",
  "h3_lora",
  "h3Lora",
  "posterAssetId",
  "poster_asset_id",
  "posterTimestampMs",
  "poster_timestamp_ms",
]);
const SERVER_PROJECTION_METADATA_KEYS = new Set([
  "provider_id",
  "model_id",
  "external_egress_approved",
]);

function canonicalValue(value: unknown): unknown {
  if (value === undefined) return undefined;
  if (value === null) return null;
  if (Array.isArray(value)) return value.map((child) => canonicalValue(child));
  if (typeof value === "object") {
    const source = value as Record<string, unknown>;
    const result: Record<string, unknown> = {};
    for (const key of Object.keys(source).sort()) {
      const child = canonicalValue(source[key]);
      if (child !== undefined) result[key] = child;
    }
    return result;
  }
  return value;
}

function canonicalSettings(value: unknown): unknown {
  if (!value || typeof value !== "object" || Array.isArray(value)) return canonicalValue(value);
  const source = value as Record<string, unknown>;
  const result: Record<string, unknown> = {};
  for (const key of Object.keys(source).sort()) {
    // These are PromptDraft projection metadata, not Video form controls.
    if (SERVER_PROJECTION_METADATA_KEYS.has(key)) continue;
    // The server drops only these optional controls from the settings object;
    // nested maps and references keep null as a semantic value.
    if (source[key] === null && SERVER_OMITTED_NULL_KEYS.has(key)) continue;
    const child = canonicalValue(source[key]);
    if (child !== undefined) result[key] = child;
  }
  return result;
}

export interface VideoSaveSnapshot {
  references?: unknown;
  settings?: unknown;
}

/** Canonical JSON for the two Video fields owned by the save comparison. */
export function canonicalVideoSaveSnapshot(snapshot?: VideoSaveSnapshot): string {
  const normalized = {
    references: canonicalValue(snapshot?.references ?? []),
    settings: canonicalSettings(snapshot?.settings ?? {}),
  };
  return JSON.stringify(normalized);
}

/** Compare Video references/settings without changing either source object. */
export function sameVideoSaveSnapshot(left?: VideoSaveSnapshot, right?: VideoSaveSnapshot): boolean {
  return canonicalVideoSaveSnapshot(left) === canonicalVideoSaveSnapshot(right);
}
