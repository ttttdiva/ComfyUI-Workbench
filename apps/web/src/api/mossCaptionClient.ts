import type { AuthTransport } from "./auth";
import {
  MOSS_CAPTION_VARIANTS,
  type MossCaptionApiClient,
  type MossCaptionCapabilities,
  type MossCaptionJob,
  type MossCaptionJobCreateInput,
  type MossCaptionJobItem,
  type MossCaptionJobStatus,
  type MossCaptionJobSummary,
  type MossCaptionItemStatus,
  type MossCaptionProfile,
  type MossCaptionTriplet,
} from "./mossCaptionTypes";

export interface MossCaptionApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

export class MossCaptionApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "MossCaptionApiError";
    this.status = status;
    this.code = code;
  }
}

type JsonRecord = Record<string, unknown>;

function record(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};
}

function text(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function nullableText(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

function count(value: unknown): number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

function isSafeCaption(value: unknown): value is string {
  return typeof value === "string"
    && Boolean(value.trim())
    && !/^\s*---===---(?:\s|$)/m.test(value);
}

export function parseMossCaptionTriplet(value: unknown): MossCaptionTriplet | null {
  const raw = record(value);
  const captions = Object.fromEntries(MOSS_CAPTION_VARIANTS.map((variant) => [variant, raw[variant]])) as Record<string, unknown>;
  if (!MOSS_CAPTION_VARIANTS.every((variant) => isSafeCaption(captions[variant]))) return null;
  return {
    long: captions.long as string,
    medium: captions.medium as string,
    short: captions.short as string,
  };
}

function capabilitiesFromWire(value: unknown): MossCaptionCapabilities {
  const raw = record(value);
  const profiles = Array.isArray(raw.profiles) ? raw.profiles.flatMap((profileValue): MossCaptionProfile[] => {
    const profile = record(profileValue);
    const profileId = text(profile.profile_id);
    const label = text(profile.label).trim();
    const modelRevision = text(profile.model_revision);
    return profileId && label && modelRevision ? [{ profileId, label, modelRevision }] : [];
  }) : [];
  const maxSources = count(raw.max_sources);
  const enabled = raw.enabled === true && profiles.length > 0 && maxSources > 0;
  return {
    enabled,
    profiles,
    reason: enabled ? nullableText(raw.reason) : nullableText(raw.reason) ?? (profiles.length ? "Captioning is not available in this session." : "No verified image caption profile is available."),
    promptRevision: text(raw.prompt_revision),
    maxSources,
  };
}

const JOB_STATUSES = new Set<MossCaptionJobStatus>(["queued", "running", "succeeded", "partial_failed", "failed", "cancel_requested", "cancelled"]);
const ITEM_STATUSES = new Set<MossCaptionItemStatus>(["queued", "running", "succeeded", "failed", "cancelled"]);

function sourceType(value: unknown): "asset" | "output_version" | undefined {
  return value === "output_version" || value === "asset" ? value : undefined;
}

function jobStatus(value: unknown): MossCaptionJobStatus {
  return typeof value === "string" && JOB_STATUSES.has(value as MossCaptionJobStatus) ? value as MossCaptionJobStatus : "failed";
}

function itemStatus(value: unknown): MossCaptionItemStatus {
  return typeof value === "string" && ITEM_STATUSES.has(value as MossCaptionItemStatus) ? value as MossCaptionItemStatus : "failed";
}

function mapSummary(value: unknown): MossCaptionJobSummary {
  const raw = record(value);
  const counts = record(raw.counts);
  const mappedCounts = {
    total: count(counts.total),
    queued: count(counts.queued),
    running: count(counts.running),
    succeeded: count(counts.succeeded),
    failed: count(counts.failed),
    cancelled: count(counts.cancelled),
  };
  return {
    jobId: text(raw.job_id),
    status: jobStatus(raw.status),
    profileId: text(raw.profile_id),
    promptRevision: text(raw.prompt_revision),
    modelRevision: text(raw.model_revision),
    createdAt: text(raw.created_at),
    updatedAt: text(raw.updated_at),
    counts: mappedCounts,
  };
}

function mapItem(value: unknown): MossCaptionJobItem {
  const raw = record(value);
  const status = itemStatus(raw.status);
  const parsedResult = raw.result === null || raw.result === undefined ? null : parseMossCaptionTriplet(raw.result);
  const mappedSourceType = sourceType(raw.source_type);
  const mappedSourceId = text(raw.source_id);
  const mappedChecksum = text(raw.checksum);
  const sourceValid = Boolean(mappedSourceType && mappedSourceId && /^[a-f0-9]{64}$/i.test(mappedChecksum));
  // Invalid/missing caption data must never be surfaced as a successful item.
  const safeStatus = status === "succeeded" && (!parsedResult || !sourceValid) ? "failed" : status;
  return {
    itemId: text(raw.item_id),
    sourceType: mappedSourceType ?? "asset",
    sourceId: mappedSourceId,
    assetId: nullableText(raw.asset_id),
    outputVersionId: nullableText(raw.output_version_id),
    checksum: mappedChecksum,
    status: safeStatus,
    result: parsedResult,
    errorCode: nullableText(raw.error_code),
    createdAt: text(raw.created_at),
    updatedAt: text(raw.updated_at),
  };
}

export function mapMossCaptionJob(value: unknown): MossCaptionJob {
  const raw = record(value);
  const summary = mapSummary(raw);
  const items = Array.isArray(raw.items) ? raw.items.map(mapItem) : [];
  const complete = items.length === summary.counts.total
    && items.length > 0
    && items.every((item) => item.status === "succeeded" && item.result !== null)
    && summary.counts.succeeded === items.length
    && summary.counts.queued === 0
    && summary.counts.running === 0
    && summary.counts.failed === 0
    && summary.counts.cancelled === 0;
  const failedItems = items.some((item) => item.status === "failed" || item.status === "cancelled");
  const pinnedRevisionsValid = Boolean(summary.profileId && summary.promptRevision && summary.modelRevision);
  const status = summary.status === "succeeded" && (!complete || failedItems || !pinnedRevisionsValid) ? "partial_failed" : summary.status;
  return { ...summary, status, items };
}

function errorMessage(status: number): string {
  if (status === 401) return "Sign in again to access image captions.";
  if (status === 403) return "This session cannot access image captions.";
  if (status === 404) return "The saved caption job is no longer available.";
  if (status === 409) return "Image captioning is unavailable or the selected sources changed.";
  if (status === 422) return "The caption request could not be validated.";
  if (status === 429) return "The caption service is busy. Try again later.";
  return "The caption request could not be completed.";
}

function apiError(status: number): MossCaptionApiError {
  const code = status === 401 ? "unauthorized"
    : status === 403 ? "forbidden"
      : status === 404 ? "not_found"
        : status === 409 ? "conflict"
          : status === 422 ? "invalid_request"
            : status === 429 ? "busy" : "request_error";
  return new MossCaptionApiError(status, code, errorMessage(status));
}

function toWireCreate(input: MossCaptionJobCreateInput): JsonRecord {
  const sources = input.sources.map((source) => {
    if (!source.sourceId.trim() || !/^[a-f0-9]{64}$/i.test(source.checksum)) {
      throw new MossCaptionApiError(422, "invalid_source", "Each selected image needs a valid source checksum.");
    }
    return { source_type: source.sourceType, source_id: source.sourceId, checksum: source.checksum };
  });
  if (!input.profileId.trim() || !input.idempotencyKey.trim() || sources.length < 1) {
    throw new MossCaptionApiError(422, "invalid_request", "Select a supported caption profile and at least one image.");
  }
  if (new Set(sources.map((source) => `${source.source_type}:${source.source_id}`)).size !== sources.length) {
    throw new MossCaptionApiError(422, "duplicate_source", "A selected image appears more than once.");
  }
  return { profile_id: input.profileId, idempotency_key: input.idempotencyKey, sources };
}

/** Authenticated adapter. Scope comes only from the shared session transport. */
export function createHttpMossCaptionApiClient(options: MossCaptionApiClientOptions = {}): MossCaptionApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function request(path: string, init: RequestInit = {}): Promise<Response> {
    const headers = new Headers(init.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    if (!headers.has("Accept")) headers.set("Accept", "application/json");
    if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) throw apiError(response.status);
    return response;
  }

  async function json(path: string, init?: RequestInit): Promise<unknown> {
    const response = await request(path, init);
    try { return await response.json() as unknown; } catch { throw new MossCaptionApiError(502, "invalid_response", "The caption service returned an invalid response."); }
  }

  async function jobAction(jobId: string, action: "resume" | "cancel"): Promise<MossCaptionJob> {
    return mapMossCaptionJob(await json(`/api/v1/moss-captions/jobs/${encodeURIComponent(jobId)}/${action}`, { method: "POST" }));
  }

  return {
    async capabilities() {
      return capabilitiesFromWire(await json("/api/v1/moss-captions/capabilities"));
    },
    async createJob(input) {
      const raw = record(await json("/api/v1/moss-captions/jobs", { method: "POST", body: JSON.stringify(toWireCreate(input)) }));
      const jobId = text(raw.job_id);
      if (!jobId) throw new MossCaptionApiError(502, "invalid_response", "The caption service did not return a job id.");
      return { jobId };
    },
    async listJobs(limit = 50) {
      const boundedLimit = Number.isFinite(limit) ? Math.max(1, Math.min(100, Math.floor(limit))) : 50;
      const raw = record(await json(`/api/v1/moss-captions/jobs?limit=${boundedLimit}`));
      return (Array.isArray(raw.jobs) ? raw.jobs : []).map(mapSummary);
    },
    async getJob(jobId) {
      return mapMossCaptionJob(await json(`/api/v1/moss-captions/jobs/${encodeURIComponent(jobId)}`));
    },
    resumeJob(jobId) { return jobAction(jobId, "resume"); },
    cancelJob(jobId) { return jobAction(jobId, "cancel"); },
    async exportJob(jobId, format, itemIds) {
      const body: JsonRecord = { format };
      if (itemIds?.length) body.item_ids = [...new Set(itemIds)];
      const response = await request(`/api/v1/moss-captions/jobs/${encodeURIComponent(jobId)}/export`, { method: "POST", body: JSON.stringify(body), headers: { Accept: "application/zip" } });
      return response.blob();
    },
  };
}

export interface FakeMossCaptionClientOptions {
  capabilities?: MossCaptionCapabilities;
}

/** Disabled-by-default fake; it cannot report inferred captions as successful. */
export function createFakeMossCaptionApiClient(options: FakeMossCaptionClientOptions = {}): MossCaptionApiClient {
  const capabilities = options.capabilities ?? {
    enabled: false,
    profiles: [],
    reason: "No verified image caption profile is available.",
    promptRevision: "",
    maxSources: 0,
  };
  const unavailable = async (): Promise<never> => { throw new MossCaptionApiError(409, "unavailable", "Image captioning is unavailable in this runtime."); };
  return {
    capabilities: async () => capabilities,
    createJob: unavailable,
    listJobs: async () => [],
    getJob: unavailable,
    resumeJob: unavailable,
    cancelJob: unavailable,
    exportJob: unavailable,
  };
}
