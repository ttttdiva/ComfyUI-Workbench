import type { VideoJob, VideoOutput, VideoOutputLineage } from "./api/videoTypes";

/**
 * The Core Gallery projection carries only the identities that were present
 * on the immutable output row.  Keep this resolver intentionally narrower than
 * the full Gallery DTO so it cannot accidentally infer a plan from display
 * fields or an Asset label.
 */
export type VideoHistoryIdentity = Pick<VideoOutput, "outputVersionId" | "runId" | "assetId">;

function present(value: string | null | undefined): value is string {
  return typeof value === "string" && value.length > 0;
}

function arraysConflict(left: readonly string[] | undefined, right: readonly string[] | undefined): boolean {
  if (!left || !right) return false;
  return left.length !== right.length || left.some((value, index) => value !== right[index]);
}

function definedValueConflicts<T>(left: T | null | undefined, right: T | null | undefined): boolean {
  return left !== undefined && right !== undefined && left !== right;
}

/**
 * A video output is immutable even when the surrounding job projection is
 * sparse.  Treat every server-owned identity field as an assertion: two
 * complete but different assertions must never be assembled into one output.
 */
function videoOutputIdentityConflicts(left: VideoOutput, right: VideoOutput): boolean {
  const identityFields: Array<"outputVersionId" | "runId" | "assetId" | "manifestId" | "checksum"> = ["outputVersionId", "runId", "assetId", "manifestId", "checksum"];
  if (identityFields.some((field) => definedValueConflicts(left[field], right[field])) || definedValueConflicts(left.posterTimestampMs, right.posterTimestampMs)) return true;

  const leftLineage = left.lineage;
  const rightLineage = right.lineage;
  if (!leftLineage || !rightLineage) return false;
  if (
    present(leftLineage.videoPlanId) && present(rightLineage.videoPlanId) && leftLineage.videoPlanId !== rightLineage.videoPlanId
    || present(leftLineage.videoApplicationId) && present(rightLineage.videoApplicationId) && leftLineage.videoApplicationId !== rightLineage.videoApplicationId
    || definedValueConflicts(leftLineage.parentOutputVersionId, rightLineage.parentOutputVersionId)
    || arraysConflict(leftLineage.sourceAssetIds, rightLineage.sourceAssetIds)
    || arraysConflict(leftLineage.sourceOutputVersionIds, rightLineage.sourceOutputVersionIds)
  ) return true;
  return false;
}

function hasVideoOutputIdentity(output: VideoOutput): boolean {
  return [output.outputVersionId, output.runId, output.assetId, output.manifestId, output.checksum].some(present);
}

function definedFields<T extends object>(value: T | undefined): Partial<T> {
  if (!value) return {};
  return Object.fromEntries(Object.entries(value).filter(([, entry]) => entry !== undefined)) as Partial<T>;
}

function mergeVideoOutput(current: VideoOutput | undefined, incoming: VideoOutput | undefined): VideoOutput | undefined {
  if (!current) return incoming;
  if (!incoming || !hasVideoOutputIdentity(incoming)) return current;
  if (videoOutputIdentityConflicts(current, incoming)) return current;
  const merged: VideoOutput = { ...current, ...definedFields(incoming) };
  if (current.lineage || incoming.lineage) merged.lineage = { ...current.lineage, ...definedFields(incoming.lineage) } as VideoOutputLineage;
  return merged;
}

function videoJobIdentityConflicts(current: VideoJob, incoming: VideoJob): boolean {
  return (
    present(current.planId) && present(incoming.planId) && current.planId !== incoming.planId
    || present(current.applicationId) && present(incoming.applicationId) && current.applicationId !== incoming.applicationId
    || Boolean(current.output && incoming.output && videoOutputIdentityConflicts(current.output, incoming.output))
  );
}

function mergeVideoJob(current: VideoJob | undefined, incoming: VideoJob): VideoJob {
  if (!current) return incoming;
  const merged = { ...current, ...incoming, output: mergeVideoOutput(current.output, incoming.output) };
  if (!videoJobIdentityConflicts(current, incoming)) return merged;

  // Keep the already-known immutable association intact while accepting the
  // current status/progress/timestamp from the newest projection.
  return {
    ...merged,
    ...(current.planId === undefined ? {} : { planId: current.planId }),
    ...(current.applicationId === undefined ? {} : { applicationId: current.applicationId }),
    ...(current.provenance === undefined ? {} : { provenance: current.provenance }),
    ...(current.output === undefined ? {} : { output: current.output }),
  };
}

/** Merge History and sparse Core projections without losing immutable output lineage. */
export function mergeVideoJobs(current: readonly VideoJob[], incoming: readonly VideoJob[]): VideoJob[] {
  const byId = new Map(current.map((job) => [job.id, job]));
  incoming.forEach((job) => byId.set(job.id, mergeVideoJob(byId.get(job.id), job)));
  return Array.from(byId.values()).sort((left, right) => (right.updatedAt || right.createdAt).localeCompare(left.updatedAt || left.createdAt));
}

function unique(values: Array<string | undefined>): string[] {
  return Array.from(new Set(values.filter(present)));
}

/**
 * Compare two video history rows for Gallery deduplication without treating a
 * shared CAS Asset as an immutable output identity.  OutputVersion is the
 * strongest key; older rows require an exact Run+Asset pair, and only rows
 * with neither immutable identity may use Asset-only legacy matching.
 */
export function sameVideoHistoryIdentity(left: VideoHistoryIdentity | undefined, right: VideoHistoryIdentity | undefined): boolean {
  if (!left || !right) return false;
  const leftOutputVersionId = present(left.outputVersionId) ? left.outputVersionId : undefined;
  const rightOutputVersionId = present(right.outputVersionId) ? right.outputVersionId : undefined;
  if (leftOutputVersionId && rightOutputVersionId) return leftOutputVersionId === rightOutputVersionId;

  const leftRunId = present(left.runId) ? left.runId : undefined;
  const rightRunId = present(right.runId) ? right.runId : undefined;
  if (leftRunId || rightRunId) {
    return Boolean(leftRunId && rightRunId && leftRunId === rightRunId && present(left.assetId) && present(right.assetId) && left.assetId === right.assetId);
  }
  return !leftOutputVersionId && !rightOutputVersionId && Boolean(present(left.assetId) && present(right.assetId) && left.assetId === right.assetId);
}

function effectivePlanId(job: VideoJob): string | undefined {
  const lineagePlanId = job.output?.lineage?.videoPlanId;
  const topLevelPlanId = job.planId;
  // The output lineage is the server-owned source of truth.  A top-level plan
  // is useful only when it agrees with that immutable output projection.
  if (present(lineagePlanId) && present(topLevelPlanId) && lineagePlanId !== topLevelPlanId) return undefined;
  return lineagePlanId ?? topLevelPlanId;
}

function hasExplicitPlanConflict(job: VideoJob): boolean {
  const lineagePlanId = job.output?.lineage?.videoPlanId;
  return present(lineagePlanId) && present(job.planId) && lineagePlanId !== job.planId;
}

function jobRunIds(job: VideoJob): string[] {
  // VideoJob.id is the adapter's video_job_id, not the canonical shared Run
  // identity.  Only the server-owned output run_id may satisfy a Run lookup.
  return unique([job.output?.runId]);
}

function identityContradicts(job: VideoJob, identity: VideoHistoryIdentity): boolean {
  const outputVersionId = job.output?.outputVersionId;
  const assetId = job.output?.assetId;
  if (present(identity.outputVersionId) && present(outputVersionId) && outputVersionId !== identity.outputVersionId) return true;
  if (present(identity.runId) && !jobRunIds(job).includes(identity.runId)) return true;
  if (present(identity.assetId) && present(assetId) && assetId !== identity.assetId) return true;
  return false;
}

/**
 * Resolve the immutable video plan attached to a history output.
 *
 * OutputVersion is the strongest identity, then the canonical Run.  Only an
 * old output with neither identity may use its Asset as a legacy lookup.  A
 * matched row with conflicting identity or plan lineage invalidates the
 * resolution, even when another row happens to share the same Asset.
 */
export function resolveVideoPlanId(identity: VideoHistoryIdentity | undefined, videoJobs: readonly VideoJob[]): string | undefined {
  if (!identity) return undefined;
  const outputVersionId = present(identity.outputVersionId) ? identity.outputVersionId : undefined;
  const runId = present(identity.runId) ? identity.runId : undefined;
  const assetId = present(identity.assetId) ? identity.assetId : undefined;

  let candidates: VideoJob[];
  if (outputVersionId) {
    candidates = videoJobs.filter((job) => job.output?.outputVersionId === outputVersionId);
    // A supplied but unknown OutputVersion is still an identity assertion; do
    // not weaken it to a different Run or a shared CAS Asset.
  } else if (runId) {
    candidates = videoJobs.filter((job) => jobRunIds(job).includes(runId));
  } else if (assetId) {
    // Asset-only matching is intentionally reserved for legacy DTOs which
    // carry neither immutable OutputVersion nor Run identity.
    candidates = videoJobs.filter((job) => job.output?.assetId === assetId);
  } else {
    return undefined;
  }

  if (!candidates.length || candidates.some((job) => identityContradicts(job, identity))) return undefined;

  if (candidates.some(hasExplicitPlanConflict)) return undefined;
  const planIds = unique(candidates.map(effectivePlanId));
  // A matching projection may be corroborating but plan-sparse.  Ignore only
  // those unknown rows for a strong OutputVersion/Run identity.  Asset-only
  // legacy rows remain strict because a shared CAS Asset is not an output key.
  if (!outputVersionId && !runId && candidates.some((job) => !effectivePlanId(job))) return undefined;
  if (planIds.length !== 1) return undefined;
  return planIds[0];
}
