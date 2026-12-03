export const MOSS_CAPTION_VARIANTS = ["long", "medium", "short"] as const;

export type MossCaptionVariant = typeof MOSS_CAPTION_VARIANTS[number];

export interface MossCaptionTriplet {
  long: string;
  medium: string;
  short: string;
}

export interface MossCaptionProfile {
  profileId: string;
  label: string;
  /** Server-owned revision identity; never a user-editable model or endpoint. */
  modelRevision: string;
}

export interface MossCaptionCapabilities {
  enabled: boolean;
  profiles: MossCaptionProfile[];
  reason: string | null;
  promptRevision: string;
  maxSources: number;
}

export type MossCaptionSourceType = "asset" | "output_version";

export interface MossCaptionSourceRef {
  sourceType: MossCaptionSourceType;
  sourceId: string;
  checksum: string;
}

export interface MossCaptionJobCounts {
  total: number;
  queued: number;
  running: number;
  succeeded: number;
  failed: number;
  cancelled: number;
}

export type MossCaptionJobStatus = "queued" | "running" | "succeeded" | "partial_failed" | "failed" | "cancel_requested" | "cancelled";
export type MossCaptionItemStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface MossCaptionJobSummary {
  jobId: string;
  status: MossCaptionJobStatus;
  profileId: string;
  promptRevision: string;
  modelRevision: string;
  createdAt: string;
  updatedAt: string;
  counts: MossCaptionJobCounts;
}

export interface MossCaptionJobItem {
  itemId: string;
  sourceType: MossCaptionSourceType;
  sourceId: string;
  assetId: string | null;
  outputVersionId: string | null;
  checksum: string;
  status: MossCaptionItemStatus;
  result: MossCaptionTriplet | null;
  errorCode: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface MossCaptionJob extends MossCaptionJobSummary {
  items: MossCaptionJobItem[];
}

export interface MossCaptionJobCreateInput {
  profileId: string;
  idempotencyKey: string;
  sources: MossCaptionSourceRef[];
}

export type MossCaptionExportFormat = "sd_scripts" | "json";

export interface MossCaptionApiClient {
  capabilities(): Promise<MossCaptionCapabilities>;
  createJob(input: MossCaptionJobCreateInput): Promise<{ jobId: string }>;
  listJobs(limit?: number): Promise<MossCaptionJobSummary[]>;
  getJob(jobId: string): Promise<MossCaptionJob>;
  resumeJob(jobId: string): Promise<MossCaptionJob>;
  cancelJob(jobId: string): Promise<MossCaptionJob>;
  exportJob(jobId: string, format: MossCaptionExportFormat, itemIds?: string[]): Promise<Blob>;
}

export function isMossCaptionJobActive(status: MossCaptionJobStatus): boolean {
  return status === "queued" || status === "running" || status === "cancel_requested";
}

/** A succeeded summary is trustworthy only when every item is complete and valid. */
export function isMossCaptionJobFullySuccessful(job: MossCaptionJob): boolean {
  return job.status === "succeeded"
    && Boolean(job.profileId && job.promptRevision && job.modelRevision)
    && job.items.length === job.counts.total
    && job.items.length > 0
    && job.counts.succeeded === job.items.length
    && job.counts.queued === 0
    && job.counts.running === 0
    && job.counts.failed === 0
    && job.counts.cancelled === 0
    && job.items.every((item) => item.status === "succeeded" && item.result !== null);
}
