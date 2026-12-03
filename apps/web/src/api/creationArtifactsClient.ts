import { StudioApiError } from "./client";
import type { ApiClientOptions } from "./client";
import type { GenerationReferencePin } from "./assistantEditingTypes";

export type CreationMedia = "image" | "video";
export type CreationArtifactStatus = "draft" | "edited" | "applied" | "validated" | "queued" | "running" | "succeeded" | "failed" | "cancelled" | "quarantined" | string;

/** Immutable Project ownership pin sent with a Run request.  The pin is
 * deliberately separate from the Assistant revision pin: an Assistant
 * proposal may supply semantic prompt text while the Project artifact owns
 * the durable document/lineage. */
export interface CreationArtifactPin {
  artifactId: string;
  revisionId: string;
  revisionChecksum: string;
}

/** Owner-issued receipt for a save followed by the canonical selection/restore boundary. */
export interface CreationArtifactSaveTransitionReceipt {
  artifactId: string;
  previousRevisionId: string;
  previousRevisionChecksum: string;
  nextRevisionId: string;
  nextRevisionChecksum: string;
  expectedRestoreKey: string;
  expectedRestoreEpoch: number;
}

/** The latest canonical output projected onto a Project Creation document.
 * Asset routes are protected same-origin API routes and are consumed only by
 * the authenticated media loader; opaque IDs never become visible text. */
export interface CreationArtifactOutput {
  /** 元動画から取得したready Asset。生成済みOutputVersionとは区別する。 */
  sourceKind?: "video_frame";
  /** Canonical General Video plan for legacy output-only history. */
  videoPlanId?: string;
  runId?: string;
  outputVersionId?: string;
  assetId?: string;
  media: CreationMedia;
  status: CreationArtifactStatus;
  createdAt: string;
  updatedAt: string;
  assetRoute?: string;
  posterRoute?: string;
  checksum?: string;
  mimeType?: string;
  width?: number;
  height?: number;
  actualSeed?: number;
  seedProvenance?: "provider_reported" | "unreported";
  seedEvidence?: "comfy_output_png_graph";
  durationMs?: number;
  label?: string;
}

export interface CreationArtifact {
  id: string;
  media: CreationMedia;
  label: string;
  /** Canonical current creative prompt text projected by the Project list. */
  prompt?: string;
  negative?: string;
  status: CreationArtifactStatus;
  revisionId: string;
  revisionChecksum: string;
  /** Server-owned workspace/project of this artifact; absent for legacy rows. */
  workspaceId?: string;
  projectId?: string;
  revision: number;
  references: GenerationReferencePin[];
  /** Server-projected semantic settings; raw provider identifiers are kept
   * adapter-private and must not be rendered by Primary Create. */
  settings: Record<string, unknown>;
  outputIds: string[];
  outputCount: number;
  latestOutput?: CreationArtifactOutput;
  createdAt: string;
  updatedAt: string;
}

export interface CreationArtifactCreateInput {
  media: CreationMedia;
  prompt: string;
  label?: string;
  negative?: string;
  references?: GenerationReferencePin[];
  settings?: Record<string, unknown>;
  idempotencyKey: string;
}

export interface CreationArtifactDraftState {
  negative?: string;
  references?: GenerationReferencePin[];
  settings?: Record<string, unknown>;
}

export interface CreationArtifactSaveInput extends CreationArtifactDraftState {
  prompt: string;
  label?: string;
  expectedRevisionId: string;
  expectedRevisionChecksum: string;
  idempotencyKey: string;
}

export interface CreationArtifactsApiClient {
  list(): Promise<CreationArtifact[]>;
  get?(id: string): Promise<CreationArtifact>;
  create(input: CreationArtifactCreateInput): Promise<CreationArtifact>;
  rename(id: string, label: string): Promise<CreationArtifact>;
  save(id: string, input: CreationArtifactSaveInput): Promise<CreationArtifact>;
}

type WireRecord = Record<string, unknown>;

function record(value: unknown): WireRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? value as WireRecord : {};
}

function text(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function number(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function array(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function mapOutput(value: unknown, fallbackMedia: CreationMedia, fallbackStatus: CreationArtifactStatus, fallbackTimestamp: string): CreationArtifactOutput | undefined {
  const source = record(value);
  const nested = record(source.output ?? source.latest_output_value ?? source.latestOutputValue);
  const nestedOutput = record(nested.output);
  const row = { ...nestedOutput, ...nested, ...source };
  const media = row.media === "video" || row.output_kind === "video" || row.outputKind === "video" || row.media_type === "video" || row.mediaType === "video" ? "video" : row.media === "image" || row.output_kind === "image" || row.outputKind === "image" || row.media_type === "picture" || row.mediaType === "picture" ? "image" : fallbackMedia;
  const runId = text(row.run_id ?? row.runId ?? row.output_run_id ?? row.outputRunId);
  const outputVersionId = text(row.output_version_id ?? row.outputVersionId ?? row.output_version ?? row.outputVersion);
  const assetId = text(row.asset_id ?? row.assetId ?? row.output_asset_id ?? row.outputAssetId);
  const assetRoute = text(row.asset_route ?? row.assetRoute ?? row.content_url ?? row.contentUrl ?? row.output_asset_url ?? row.outputAssetUrl) || undefined;
  const posterRoute = text(row.poster_route ?? row.posterRoute ?? row.thumbnail_url ?? row.thumbnailUrl ?? row.output_asset_poster_url ?? row.outputAssetPosterUrl ?? row.output_asset_thumbnail_url ?? row.outputAssetThumbnailUrl) || undefined;
  // A projection without any canonical lineage identity is not a usable
  // output. Keep outputCount for accounting, but avoid rendering a broken
  // preview/action target in Primary Create.
  if (!runId && !outputVersionId && !assetId && !assetRoute) return undefined;
  return {
    runId: runId || undefined,
    outputVersionId: outputVersionId || undefined,
    assetId: assetId || undefined,
    media,
    status: text(row.status, fallbackStatus),
    createdAt: text(row.created_at ?? row.createdAt, fallbackTimestamp),
    updatedAt: text(row.updated_at ?? row.updatedAt, text(row.created_at ?? row.createdAt, fallbackTimestamp)),
    assetRoute,
    posterRoute,
    checksum: text(row.checksum ?? row.output_checksum ?? row.outputChecksum) || undefined,
    mimeType: text(row.mime_type ?? row.mimeType) || undefined,
    width: number(row.width, 0) || undefined,
    height: number(row.height, 0) || undefined,
    actualSeed: typeof row.actual_seed === "number" && Number.isSafeInteger(row.actual_seed) && row.actual_seed >= 0 ? row.actual_seed : undefined,
    seedProvenance: row.seed_provenance === "provider_reported" || row.seed_provenance === "unreported" ? row.seed_provenance : undefined,
    seedEvidence: row.seed_evidence === "comfy_output_png_graph" ? row.seed_evidence : undefined,
    durationMs: number(row.duration_ms ?? row.durationMs, 0) || undefined,
    label: text(row.label) || undefined,
  };
}

function mapReference(value: unknown): GenerationReferencePin {
  const row = record(value);
  return {
    reference_id: text(row.reference_id ?? row.referenceId ?? row.source_id ?? row.sourceId),
    checksum: text(row.checksum),
    role: text(row.role, "reference"),
    source_type: text(row.source_type ?? row.sourceType, "asset") as GenerationReferencePin["source_type"],
  };
}

function mapArtifact(value: unknown): CreationArtifact {
  const row = record(value);
  const media = row.media === "video" ? "video" : "image";
  const createdAt = text(row.created_at ?? row.createdAt, new Date().toISOString());
  const updatedAt = text(row.updated_at ?? row.updatedAt, createdAt);
  const workspaceId = text(row.workspace_id ?? row.workspaceId);
  const projectId = text(row.project_id ?? row.projectId);
  const outputIds = array(row.output_ids ?? row.outputIds).filter((item): item is string => typeof item === "string");
  const latestOutput = mapOutput(row.latest_output ?? row.latestOutput ?? row.latest_output_projection ?? row.latestOutputProjection, media, text(row.status, "draft"), updatedAt);
  const references = array(row.references).map(mapReference).filter((item) => item.reference_id && item.checksum);
  return {
    id: text(row.artifact_id ?? row.artifactId),
    media,
    label: text(row.label, media === "image" ? "Image draft" : "Video draft"),
    prompt: text(row.prompt),
    negative: text(row.negative),
    status: text(row.status, "draft"),
    revisionId: text(row.current_revision_id ?? row.currentRevisionId),
    revisionChecksum: text(row.current_revision_checksum ?? row.currentRevisionChecksum),
    ...(workspaceId ? { workspaceId } : {}),
    ...(projectId ? { projectId } : {}),
    revision: number(row.revision, 1),
    references,
    settings: record(row.settings),
    outputIds,
    outputCount: number(row.output_count ?? row.outputCount, outputIds.length),
    latestOutput,
    createdAt,
    updatedAt,
  };
}

function mapError(status: number, body: unknown): StudioApiError {
  const row = record(body);
  const error = record(row.error);
  const code = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : status === 422 ? "invalid_request" : "request_error";
  return new StudioApiError(status, code, "Creation artifact operation is unavailable", status >= 500 || error.retryable === true, text(error.request_id ?? row.request_id) || undefined);
}

function jsonBody(value: unknown): string {
  return JSON.stringify(value);
}

export function createHttpCreationArtifactsApiClient(options: ApiClientOptions = {}): CreationArtifactsApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let body: unknown;
      try { body = await response.json(); } catch { /* stable error below */ }
      throw mapError(response.status, body);
    }
    return await response.json() as T;
  }
  return {
    async list() {
      const raw = record(await request<unknown>("/api/v1/assistant/artifacts"));
      return array(raw.items ?? raw).map(mapArtifact);
    },
    async get(id) {
      return mapArtifact(await request<unknown>(`/api/v1/assistant/artifacts/${encodeURIComponent(id)}`));
    },
    async create(input) {
      const raw = await request<unknown>("/api/v1/assistant/artifacts", {
        method: "POST",
        body: jsonBody({ media: input.media, prompt: input.prompt, label: input.label, negative: input.negative, references: input.references, settings: input.settings ?? {}, idempotency_key: input.idempotencyKey }),
      });
      return mapArtifact(raw);
    },
    async rename(id, label) {
      return mapArtifact(await request<unknown>(`/api/v1/assistant/artifacts/${encodeURIComponent(id)}`, { method: "PATCH", body: jsonBody({ label }) }));
    },
    async save(id, input) {
      return mapArtifact(await request<unknown>(`/api/v1/assistant/artifacts/${encodeURIComponent(id)}/save`, {
        method: "POST",
        body: jsonBody({ prompt: input.prompt, negative: input.negative, label: input.label, references: input.references, settings: input.settings, expected_revision_id: input.expectedRevisionId, expected_revision_checksum: input.expectedRevisionChecksum, idempotency_key: input.idempotencyKey }),
      }));
    },
  };
}

/** Explicit fake boundary for component tests and local UI rehearsal only. */
export function createFakeCreationArtifactsApiClient(): CreationArtifactsApiClient {
  const artifacts = new Map<string, CreationArtifact>();
  let sequence = 1;
  const now = () => new Date().toISOString();
  const checksum = (value: string) => `${Math.abs(Array.from(value).reduce((hash, char) => Math.imul(hash ^ char.charCodeAt(0), 16777619), 2166136261)).toString(16).padStart(8, "0")}${"0".repeat(56)}`;
  const make = (input: CreationArtifactCreateInput): CreationArtifact => {
    const stamp = now();
    const id = `pdr_fake_creation_${String(sequence++).padStart(6, "0")}`;
    const revisionId = `prv_fake_creation_${String(sequence++).padStart(6, "0")}`;
    const prompt = input.prompt.trim();
    return { id, media: input.media, label: input.label?.trim() || prompt.slice(0, 64) || `${input.media === "image" ? "Image" : "Video"} draft`, prompt, negative: input.negative ?? "", status: "edited", revisionId, revisionChecksum: checksum(prompt), revision: 1, references: [...(input.references ?? [])], settings: { ...(input.settings ?? {}) }, outputIds: [], outputCount: 0, latestOutput: undefined, createdAt: stamp, updatedAt: stamp };
  };
  return {
    async list() { return Array.from(artifacts.values()).sort((left, right) => right.updatedAt.localeCompare(left.updatedAt)); },
    async get(id) { const artifact = artifacts.get(id); if (!artifact) throw new StudioApiError(404, "not_found", "Creation artifact is unavailable"); return artifact; },
    async create(input) { const artifact = make(input); artifacts.set(artifact.id, artifact); return artifact; },
    async rename(id, label) { const current = artifacts.get(id); if (!current) throw new StudioApiError(404, "not_found", "Creation artifact is unavailable"); const next = { ...current, label: label.trim() || current.label, updatedAt: now() }; artifacts.set(id, next); return next; },
    async save(id, input) { const current = artifacts.get(id); if (!current) throw new StudioApiError(404, "not_found", "Creation artifact is unavailable"); if (current.revisionId !== input.expectedRevisionId || current.revisionChecksum !== input.expectedRevisionChecksum) throw new StudioApiError(409, "conflict", "Creation artifact revision is stale"); const next = { ...current, label: input.label?.trim() || current.label, prompt: input.prompt.trim(), negative: input.negative ?? current.negative, revisionId: `prv_fake_creation_${String(sequence++).padStart(6, "0")}`, revisionChecksum: checksum(input.prompt.trim()), revision: current.revision + 1, references: [...(input.references ?? current.references)], settings: { ...(input.settings ?? current.settings) }, updatedAt: now() }; artifacts.set(id, next); return next; },
  };
}
