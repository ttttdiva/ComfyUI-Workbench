/**
 * Duplicate-generation guard.
 *
 * Idempotency keys already prevent the *transport* from creating two Runs for
 * one click.  This guard is different: it catches an accidental second click
 * that would queue the exact same semantic request (prompt, negative, model,
 * settings, references and a fixed seed) while the previous identical Run is
 * still pending or was queued moments ago.  It only warns; the user can
 * always generate again on purpose.
 */

const VOLATILE_KEYS = new Set(["idempotencyKey", "creationArtifactPin", "assistantArtifactId", "assistantRevisionId", "assistantRevisionChecksum", "acceptMeteredGeneration", "accept_metered_generation"]);

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value as Record<string, unknown>)
      .filter(([key, entry]) => !VOLATILE_KEYS.has(key) && entry !== undefined)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, entry]) => [key, canonical(entry)]));
  }
  if (typeof value === "string") return value.trim();
  return value;
}

export function generationFingerprint(input: Record<string, unknown>): string {
  return JSON.stringify(canonical(input));
}

/** A request is reproducible only with a fixed seed; random seeds differ. */
export function hasFixedSeed(input: Record<string, unknown>): boolean {
  if (typeof input.seed === "number" && Number.isFinite(input.seed)) return true;
  const settings = input.generationSettings;
  if (settings && typeof settings === "object") {
    return Object.entries(settings as Record<string, unknown>).some(([key, value]) => /^seed$/i.test(key) && typeof value === "number" && Number.isFinite(value) && value >= 0);
  }
  return false;
}

export interface SubmittedGeneration {
  fingerprint: string;
  submittedAt: number;
  /** Latest known status of the Run created from this request. */
  status?: string;
}

const PENDING = new Set(["queued", "claimed", "running", "output_pending", "draft"]);
export const DUPLICATE_WINDOW_MS = 15_000;

export function shouldWarnDuplicate(previous: SubmittedGeneration | undefined, input: Record<string, unknown>, now = Date.now()): boolean {
  if (!previous || !hasFixedSeed(input)) return false;
  if (previous.fingerprint !== generationFingerprint(input)) return false;
  return (previous.status !== undefined && PENDING.has(previous.status)) || now - previous.submittedAt < DUPLICATE_WINDOW_MS;
}
