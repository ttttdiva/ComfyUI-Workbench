import type {
  CapabilitiesResponse,
  ComfyCapabilityAction,
  ComfyCapabilityReasonCode,
  ComfyCapabilityStatus,
  CreateJobRequest,
  HealthResponse,
  Job,
  StudioApiClient,
} from "./types";
import type { AuthTransport } from "./auth";

interface BackendHealthResponse {
  status: string;
  service: string;
  database?: string;
  worker?: string;
  version?: string;
  time?: string;
}

interface BackendCapabilitiesResponse {
  capabilities?: Array<{
    id: string;
    label: string;
    kind: "workflow" | "model" | "custom_node" | "feature";
    enabled: boolean;
    evidence?: { source: "fake" | "real" | "operator"; observed_at: string };
    /** Forward-compatible server field; absent means unverified. */
    verification?: "verified" | "unverified" | "blocked" | "fake";
    verification_status?: "verified" | "unverified" | "blocked" | "fake";
    status?: "verified" | "unverified" | "blocked" | "fake" | ComfyCapabilityStatus;
    dependency?: "comfyui";
    retryable?: boolean;
    reason_code?: ComfyCapabilityReasonCode;
    action?: ComfyCapabilityAction;
  }>;
  server_time?: string;
}

interface BackendJobResponse {
  job_id: string;
  workspace_id: string;
  project_id: string;
  status: "draft" | "queued" | "claimed" | "running" | "output_pending" | "succeeded" | "failed" | "cancelled" | "quarantined";
  progress: number;
  created_at: string;
  updated_at: string;
  attempt: number;
  cancel_requested: boolean;
  output_asset_ids: string[];
}

export interface ApiClientOptions {
  baseUrl?: string;
  /** A caller-owned in-memory token provider. Never persisted by this module. */
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  /** Shared auth transport; enables single-flight refresh and one retry. */
  auth?: AuthTransport;
}

export type ApiErrorCode = "unauthorized" | "forbidden" | "not_found" | "invalid_request" | "conflict" | "request_error" | "canvas_video_legacy_settings_rejected";

/** Safe transport error: server detail is not echoed into the normal UI. */
export class StudioApiError extends Error {
  readonly status: number;
  readonly code: ApiErrorCode;
  readonly retryable: boolean;
  readonly requestId?: string;

  constructor(status: number, code: ApiErrorCode, message: string, retryable = false, requestId?: string) {
    super(message);
    this.name = "StudioApiError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
    this.requestId = requestId;
  }
}

/**
 * HTTP adapter. Routes are intentionally semantic and versioned; opaque asset
 * routes are returned by the API and are never resolved to local filesystem paths.
 */
export function createHttpApiClient(options: ApiClientOptions = {}): StudioApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  const localInputs = new Map<string, CreateJobRequest>();
  let idempotencyCounter = 0;

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const token = options.getToken?.();
    const headers = new Headers(init?.headers);
    // Scope is resolved by the API session; callers cannot smuggle tenant or
    // role headers through this adapter.
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let envelope: unknown;
      try {
        envelope = await response.json();
      } catch {
        envelope = undefined;
      }
      throw toApiError(response.status, envelope);
    }
    return (await response.json()) as T;
  }

  return {
    async health() {
      const raw = await request<BackendHealthResponse>("/api/v1/health");
      return {
        ok: raw.status === "ok",
        service: raw.service,
        version: raw.version ?? "unknown",
        checkedAt: raw.time ?? new Date().toISOString(),
      } satisfies HealthResponse;
    },
    async capabilities() {
      const raw = await request<BackendCapabilitiesResponse>("/api/v1/capabilities");
      const refreshedAt = new Date().toISOString();
      const entries = raw.capabilities ?? [];
      // A custom node/model may be present while the actual image feature is
      // still unverified. Prefer the server's feature evidence when present;
      // only fall back to all entries for older servers without that kind.
      const runtimeEntries = entries.filter((entry) => entry.kind === "feature");
      const evidenceEntries = runtimeEntries.length > 0 ? runtimeEntries : entries;
      const verification = aggregateVerification(evidenceEntries);
      const available = evidenceEntries.some((entry) => entry.enabled && deriveVerification(entry) === "verified");
      const comfyEntry = entries.find((entry) => entry.dependency === "comfyui") ?? entries.find((entry) => entry.kind === "feature");
      const comfyui = comfyEntry?.dependency === "comfyui" && comfyEntry.status && comfyEntry.status !== "verified" && comfyEntry.status !== "unverified" && comfyEntry.status !== "blocked" && comfyEntry.status !== "fake"
        ? { status: comfyEntry.status, retryable: comfyEntry.retryable ?? true, reasonCode: comfyEntry.reason_code ?? "unavailable", action: comfyEntry.action }
        : undefined;
      const dependencyState = comfyui ? { dependency: "comfyui" as const, dependencyState: comfyui } : {};
      return {
        refreshedAt: raw.server_time ?? refreshedAt,
        comfyui,
        capabilities: [
          { key: "image", label: "Image generation", enabled: available, verification, note: verificationNote(verification, "Image runtime"), ...dependencyState },
          { key: "batch", label: "Batch variations", enabled: available, verification, note: verificationNote(verification, "Queue-backed previews"), ...dependencyState },
          { key: "reference", label: "Reference binding", enabled: available, verification, note: verificationNote(verification, "Opaque asset routes"), ...dependencyState },
          { key: "video", label: "Video generation", enabled: false, verification: "blocked", note: "Blocked until a verified runtime is available" },
        ],
      } satisfies CapabilitiesResponse;
    },
    async createJob(input) {
      const body = {
        prompt: input.prompt,
        seed: input.seed ?? undefined,
        parameters: { profile: input.profile },
        idempotency_key: `studio-${Date.now()}-${idempotencyCounter++}`,
      };
      const raw = await request<BackendJobResponse>("/api/v1/jobs", { method: "POST", body: JSON.stringify(body) });
      localInputs.set(raw.job_id, input);
      return toUiJob(raw, input);
    },
    async getJob(jobId) {
      const raw = await request<BackendJobResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
      return toUiJob(raw, localInputs.get(jobId));
    },
    async cancelJob(jobId) {
      const raw = await request<BackendJobResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      return toUiJob(raw, localInputs.get(jobId));
    },
    async retryJob(jobId) {
      const raw = await request<BackendJobResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
      return toUiJob(raw, localInputs.get(jobId));
    },
  };
}

function toUiJob(raw: BackendJobResponse, input?: CreateJobRequest): Job {
  const status = normalizeStatus(raw.status);
  const progress = Math.round(raw.progress * 100);
  return {
    id: raw.job_id,
    status,
    progress: progress ?? (status === "succeeded" ? 100 : status === "running" ? 50 : status === "queued" ? 0 : 15),
    prompt: input?.prompt ?? "Generation preview",
    promptIsPlaceholder: input?.prompt === undefined,
    profile: input?.profile ?? "studio profile",
    seed: input?.seed ?? undefined,
    createdAt: raw.created_at,
    updatedAt: raw.updated_at,
    cancelRequested: raw.cancel_requested,
    message: status === "output_pending" ? "Finishing preview" : undefined,
  };
}

function normalizeStatus(status: string): Job["status"] {
  if (status === "canceled") return "cancelled";
  if (["draft", "queued", "claimed", "running", "output_pending", "succeeded", "cancelled", "failed", "quarantined"].includes(status)) {
    return status as Job["status"];
  }
  return "failed";
}

type BackendCapabilityEntry = NonNullable<BackendCapabilitiesResponse["capabilities"]>[number];
type Verification = "verified" | "fake" | "unverified" | "blocked";

function deriveVerification(entry: BackendCapabilityEntry): Verification {
  if (entry.verification === "verified" || entry.verification_status === "verified" || entry.status === "verified") return "verified";
  if (entry.verification === "blocked" || entry.verification_status === "blocked" || entry.status === "blocked") return "blocked";
  if (entry.verification === "fake" || entry.verification_status === "fake" || entry.status === "fake" || entry.evidence?.source === "fake") return "fake";
  return "unverified";
}

function aggregateVerification(entries: BackendCapabilityEntry[]): Verification {
  if (entries.some((entry) => entry.enabled && deriveVerification(entry) === "verified")) return "verified";
  if (entries.some((entry) => deriveVerification(entry) === "blocked")) return "blocked";
  if (entries.some((entry) => deriveVerification(entry) === "fake")) return "fake";
  return "unverified";
}

function verificationNote(verification: Verification, readyNote: string): string {
  if (verification === "verified") return readyNote;
  if (verification === "fake") return "Simulation only; runtime evidence is not verified";
  if (verification === "blocked") return "Blocked until a verified runtime is available";
  return "Unavailable until verified runtime evidence is reported";
}

function toApiError(status: number, body: unknown): StudioApiError {
  const error = isRecord(body) && isRecord(body.error) ? body.error : undefined;
  const code: ApiErrorCode = status === 401
    ? "unauthorized"
    : status === 403
      ? "forbidden"
      : status === 404
        ? "not_found"
        : status === 422
          ? "invalid_request"
          : status === 409
            ? "conflict"
            : "request_error";
  const message = code === "unauthorized"
    ? "Authentication is required to use the Studio."
    : code === "forbidden"
      ? "This Studio session does not have access to that resource."
      : code === "not_found"
        ? "The requested Studio resource was not found."
        : code === "invalid_request"
          ? "The Studio request could not be accepted."
          : code === "conflict"
            ? "The Studio resource changed; reload before continuing."
            : "The Studio request could not be completed.";
  const requestId = typeof error?.request_id === "string" ? error.request_id : undefined;
  const retryable = typeof error?.retryable === "boolean" ? error.retryable : false;
  // Deliberately do not expose server message, details, prompt, paths, or credentials.
  return new StudioApiError(status, code, message, retryable, requestId);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/**
 * Session credential helper. The value lives only in this module's closure and
 * is intentionally not written to localStorage, IndexedDB, or URL parameters.
 */
export function createSessionTokenStore(initialToken?: string) {
  let token = initialToken;
  return {
    get: () => token,
    set: (nextToken: string | undefined) => {
      token = nextToken;
    },
    clear: () => {
      token = undefined;
    },
  };
}
