import { StudioApiError } from "./client";
import { mapImageGenerationSnapshot } from "./imageGenerationClient";
import type { AuthTransport } from "./auth";
import { imageGenerationErrorCode, type Job, type JobStatus } from "./types";
import type {
  CoreBatchInput,
  CoreBatchResult,
  CoreCompareCreateInput,
  CoreCompareSet,
  CoreCompareWinnerInput,
  CoreComposePreview,
  CoreCursorPage,
  CoreGalleryItem,
  CompareSourceSnapshot,
  CoreSession,
  CoreStudioApiClient,
  EvaluationInput,
  EvaluationDecision,
  TransportEvaluationDecision,
  IdentityAssetInput,
  LibraryAsset,
  IdentityPack,
  PatternDefinition,
  RenderProfileOption,
  WorkflowSelectorResolution,
} from "./coreTypes";

export interface CoreApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
  /** Scope is resolved by the authenticated session, never by UI headers. */
  workspaceId?: string;
  projectId?: string;
}

interface IdentityReferenceDto {
  asset_id: string;
  role: "face" | "body" | "outfit" | "style" | "reference" | "control";
  weight: number;
  traits?: string[];
  decision: "approved" | "rejected";
}

interface IdentityVersionDto {
  identity_version_id: string;
  identity_pack_id: string;
  version: number;
  checksum?: string;
  references: IdentityReferenceDto[];
  status: "draft" | "published" | "rejected";
  created_at: string;
}

interface IdentityPackDto {
  identity_pack_id: string;
  label: string;
  promptless: true;
  references: IdentityReferenceDto[];
  current_version_id?: string | null;
  status?: "draft" | "published" | "archived";
  versions?: IdentityVersionDto[];
  current_version?: IdentityVersionDto | null;
  created_at: string;
}

interface PatternDto {
  pattern_id: string;
  label: string;
  current_version_id?: string | null;
  versions?: Array<{ pattern_version_id: string; version: number; checksum?: string; status: "draft" | "published" | "rejected"; definition?: Record<string, unknown>; created_at: string }>;
  current_version?: { pattern_version_id: string; version: number; checksum?: string; status: "draft" | "published" | "rejected"; definition?: Record<string, unknown>; created_at: string } | null;
  created_at: string;
}

interface BatchItemDto {
  batch_item_id: string;
  prompt_id: string;
  run_id?: string | null;
  pattern_version_id: string;
  identity_version_id: string;
  seed: number;
  status: "draft" | "queued" | "running" | "succeeded" | "failed" | "cancelled" | "ingested";
  cancel_requested?: boolean;
  output_version_id?: string | null;
  source?: { source_type?: string; source_id?: string; parent_run_id?: string | null; manifest_id?: string } | null;
}

interface BatchDto {
  batch_id: string;
  compose_plan_id: string;
  status: "draft" | "preview" | "queued" | "running" | "partial" | "completed" | "cancelled" | "failed";
  items: BatchItemDto[];
  created_at: string;
  updated_at: string;
}

interface SessionDto {
  session_id: string;
  principal_id?: string;
  expires_at?: string;
  scope: { workspace_id: string; project_id?: string | null };
}

interface RenderProfileDto {
  render_profile_id: string;
  workspace_id?: string;
  project_id?: string;
  label: string;
  model_label?: string | null;
  workflow_version_id: string;
  capability_ids?: string[];
  evidence_ids?: string[];
  available?: boolean;
  enabled?: boolean;
  verification?: "unverified" | "verified" | "blocked";
  image_model_selection_id?: string | null;
  binding_checksum?: string | null;
  execution_binding_checksum?: string | null;
  image_execution_binding?: Record<string, unknown> | null;
  evidence?: Record<string, unknown>;
}

interface GalleryDto {
  items?: Array<Record<string, unknown>>;
  next_cursor?: string | null;
  has_more?: boolean;
}

interface CompareSourceSnapshotDto extends Record<string, unknown> {
  gallery_id?: string;
  source_type?: string;
  source_id?: string;
  checksum?: string;
  backing_asset_id?: string | null;
  backing_asset_checksum?: string | null;
  output_version_id?: string | null;
  pipeline_output_id?: string | null;
  run_id?: string | null;
  stage_id?: string | null;
  stage_index?: number | null;
  manifest_id?: string | null;
  pattern_version_id?: string | null;
  workspace_id?: string | null;
  project_id?: string | null;
  stage?: string | null;
  label?: string | null;
  media_type?: string | null;
  mime_type?: string | null;
  thumbnail_url?: string | null;
  poster_url?: string | null;
  content_url?: string | null;
  width?: number | null;
  height?: number | null;
  duration_ms?: number | null;
  state?: string | null;
}

interface CompareDto {
  compare_id?: string;
  workspace_id?: string;
  project_id?: string;
  group_by?: "pattern" | "seed" | "stage";
  comparison_checksum?: string;
  gallery_ids?: string[];
  source_snapshots?: CompareSourceSnapshotDto[];
  winner_gallery_id?: string | null;
  winner?: CompareSourceSnapshotDto | null;
  winner_snapshot?: CompareSourceSnapshotDto | null;
  winner_source_snapshot?: CompareSourceSnapshotDto | null;
  winner_checksum?: string | null;
  evaluation_id?: string | null;
  expected_comparison_checksum?: string | null;
  idempotency_key?: string | null;
  request_digest?: string | null;
  status?: "open" | "winner_saved" | null;
  receipt_id?: string | null;
  decision_sequence?: number | null;
  receipt_lineage?: Record<string, unknown> | null;
  created_at?: string;
  updated_at?: string | null;
  evaluation?: EvaluationDto | null;
}

interface JobPageDto {
  items?: JobDto[];
  next_cursor?: string | null;
  has_more?: boolean;
}

interface AssetMetadataDto {
  asset_id: string;
  content_url?: string;
  thumbnail_url?: string;
  poster_url?: string;
  thumbnail_key?: string;
  poster_key?: string;
  kind?: string;
  mime_type?: string;
  state?: "uploading" | "ready" | "quarantined" | "trashed";
  width?: number;
  height?: number;
  duration_ms?: number;
  filename?: string;
  label?: string;
  checksum?: string;
}

interface EvaluationDto {
  evaluation_id?: string;
  workspace_id?: string;
  project_id?: string;
  source_type?: string;
  source_id?: string;
  source_checksum?: string | null;
  source_snapshot?: CompareSourceSnapshotDto | null;
  source_snapshots?: CompareSourceSnapshotDto[] | null;
  compare_id?: string | null;
  comparison_id?: string | null;
  comparison_checksum?: string | null;
  expected_comparison_checksum?: string | null;
  winner_gallery_id?: string | null;
  receipt_id?: string | null;
  receipt_lineage?: Record<string, unknown> | null;
  stage?: string | null;
  stage_id?: string | null;
  idempotency_key?: string | null;
  request_digest?: string | null;
  job_id?: string;
  decision?: string;
  score?: number | null;
  reason?: string;
  notes?: string | null;
  dimension?: Record<string, number>;
  dimensions?: Record<string, number>;
  tags?: string[];
  evaluator?: string;
  evaluator_principal_id?: string;
  winner?: boolean;
  immutable?: true;
  favorite?: boolean;
  created_at?: string;
  updated_at?: string | null;
}

function compareSourceSnapshotWire(snapshot: CompareSourceSnapshot): CompareSourceSnapshotDto {
  return {
    // A direct output/asset projection can be evaluated before the Gallery
    // index has materialized its row.  Only canonical gal_ identities belong
    // in gallery_id; source_id remains the server-issued output/asset ID.
    ...(snapshot.galleryId.startsWith("gal_") ? { gallery_id: snapshot.galleryId } : {}),
    source_type: snapshot.sourceType,
    source_id: snapshot.sourceId,
    checksum: snapshot.checksum,
    ...(snapshot.backingAssetId ? { backing_asset_id: snapshot.backingAssetId } : {}),
    ...(snapshot.backingAssetChecksum ? { backing_asset_checksum: snapshot.backingAssetChecksum } : {}),
    ...(snapshot.outputVersionId ? { output_version_id: snapshot.outputVersionId } : {}),
    ...(snapshot.pipelineOutputId ? { pipeline_output_id: snapshot.pipelineOutputId } : {}),
    ...(snapshot.runId ? { run_id: snapshot.runId } : {}),
    ...(snapshot.stageId ? { stage_id: snapshot.stageId } : {}),
    ...(snapshot.stageIndex !== undefined ? { stage_index: snapshot.stageIndex } : {}),
    ...(snapshot.manifestId ? { manifest_id: snapshot.manifestId } : {}),
    ...(snapshot.patternVersionId ? { pattern_version_id: snapshot.patternVersionId } : {}),
    ...(snapshot.workspaceId ? { workspace_id: snapshot.workspaceId } : {}),
    ...(snapshot.projectId ? { project_id: snapshot.projectId } : {}),
    ...(snapshot.stage ? { stage: snapshot.stage } : {}),
    ...(snapshot.label ? { label: snapshot.label } : {}),
    ...(snapshot.mediaType ? { media_type: snapshot.mediaType } : {}),
    ...(snapshot.mimeType ? { mime_type: snapshot.mimeType } : {}),
    ...(snapshot.width !== undefined ? { width: snapshot.width } : {}),
    ...(snapshot.height !== undefined ? { height: snapshot.height } : {}),
    ...(snapshot.durationMs !== undefined ? { duration_ms: snapshot.durationMs } : {}),
  };
}

interface RevisionDto {
  child_run_id: string;
  created_at?: string;
}

interface JobDto {
  job_id: string;
  generation_snapshot?: unknown;
  status: "draft" | "queued" | "claimed" | "running" | "output_pending" | "succeeded" | "failed" | "cancelled" | "quarantined";
  progress: number;
  created_at: string;
  updated_at?: string;
  cancel_requested?: boolean;
  prompt?: string;
  profile?: string;
  seed?: number;
  output_version_id?: string;
  output_asset_id?: string;
  output_version_ids?: string[];
  output_asset_ids?: string[];
  output_asset_urls?: string[];
  output_asset_thumbnail_urls?: string[];
  output_asset_poster_urls?: string[];
  source?: { parent_run_id?: string | null; source_type?: string; source_id?: string; manifest_id?: string; h3_application_id?: string; h3_revision_id?: string; h3_plan_id?: string } | null;
  batch_id?: string;
  batch_item_id?: string;
  parent_job_id?: string;
  pattern_version_id?: string;
  identity_version_id?: string;
  purpose?: "image_generation" | "body_repair" | "h3_base" | "h3_reference" | string | null;
  output_kind?: "image" | "video" | "audio" | string | null;
  error_code?: string | null;
  h3_application_id?: string | null;
  h3_revision_id?: string | null;
  h3_plan_id?: string | null;
}

/**
 * Canonical Core Image transport adapter. UI-facing semantic objects are
 * deliberately mapped here so generated OpenAPI bindings can replace this
 * module without leaking transport DTOs into React components.
 */
const ASSET_MEDIA_CONCURRENCY = 6;
const TRANSIENT_MEDIA_STATUS = new Set([502, 503, 504]);
let assetMediaActive = 0;
const assetMediaWaiters: Array<() => void> = [];
async function withAssetMediaSlot<T>(task: () => Promise<T>): Promise<T> {
  // 解放時は待機中の要求へslotをそのまま渡し、同時数が上限を超えないようにする。
  if (assetMediaActive >= ASSET_MEDIA_CONCURRENCY) await new Promise<void>((resolve) => assetMediaWaiters.push(resolve));
  else assetMediaActive += 1;
  try {
    return await task();
  } finally {
    const next = assetMediaWaiters.shift();
    if (next) next(); else assetMediaActive -= 1;
  }
}

export function createHttpCoreApiClient(options: CoreApiClientOptions = {}): CoreStudioApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  let resolvedWorkspaceId = options.workspaceId;
  let resolvedProjectId = options.projectId;
  const identityVersions = new Map<string, string>();
  const identityContexts = new Map<string, { name: string; assets: IdentityAssetInput[] }>();
  const batchContexts = new Map<string, { profile: string; names: Record<string, string>; itemIds: Record<string, string> }>();
  const jobContexts = new Map<string, { prompt: string; profile: string; seed: number; batchId?: string; itemId?: string }>();
  let idempotencyCounter = 0;

  const scope = () => {
    if (!resolvedWorkspaceId || !resolvedProjectId) throw new Error("Studio scope is not configured");
    return { workspace_id: resolvedWorkspaceId, project_id: resolvedProjectId };
  };

  const resolveScope = async () => {
    if (resolvedWorkspaceId && resolvedProjectId) return scope();
    const session = await request<SessionDto>("/api/v1/session");
    resolvedWorkspaceId = session.scope.workspace_id;
    resolvedProjectId = session.scope.project_id ?? undefined;
    return scope();
  };
  const scopeQuery = async (cursor?: string, limit?: number) => {
    const current = await resolveScope();
    const params = new URLSearchParams({ workspace_id: current.workspace_id, project_id: current.project_id });
    if (cursor) params.set("cursor", cursor);
    if (limit !== undefined) params.set("limit", String(limit));
    return `?${params.toString()}`;
  };

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body && !(init.body instanceof Blob) && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let envelope: unknown;
      try { envelope = await response.json(); } catch { envelope = undefined; }
      throw coreApiError(response.status, envelope);
    }
    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  }

  const listJobsPage = async (cursor?: string): Promise<CoreCursorPage<Job>> => {
    const raw = await request<JobPageDto | JobDto[]>(`/api/v1/jobs${await scopeQuery(cursor, 100)}`);
    const rows = Array.isArray(raw) ? raw : raw.items ?? [];
    return {
      items: rows.map((item) => mapTransportJob(item, jobContexts.get(item.job_id))),
      nextCursor: Array.isArray(raw) ? undefined : raw.next_cursor ?? undefined,
      hasMore: Array.isArray(raw) ? false : raw.has_more === true || Boolean(raw.next_cursor),
    } satisfies CoreCursorPage<Job>;
  };

  const listAssetsPage = async (cursor?: string): Promise<CoreCursorPage<LibraryAsset>> => {
    const raw = await request<(AssetMetadataDto[] & { next_cursor?: string | null }) | { items?: AssetMetadataDto[]; next_cursor?: string | null; has_more?: boolean }>(`/api/v1/assets${await scopeQuery(cursor, 100)}`);
    const rows = Array.isArray(raw) ? raw : raw.items ?? [];
    return {
      items: rows.map((item) => mapLibraryAsset(item)).filter((item) => item.state === "ready"),
      nextCursor: Array.isArray(raw) ? undefined : raw.next_cursor ?? undefined,
      hasMore: Array.isArray(raw) ? false : raw.has_more === true || Boolean(raw.next_cursor),
    } satisfies CoreCursorPage<LibraryAsset>;
  };

  return {
    async getSession() {
      const raw = await request<SessionDto>("/api/v1/session");
      resolvedWorkspaceId = raw.scope.workspace_id;
      resolvedProjectId = raw.scope.project_id ?? undefined;
      return { workspaceId: raw.scope.workspace_id, projectId: raw.scope.project_id ?? undefined, principalId: raw.principal_id, expiresAt: raw.expires_at } satisfies CoreSession;
    },
    async listIdentityPacks() {
      const raw = await request<IdentityPackDto[] | { items?: IdentityPackDto[] }>(`/api/v1/identity-packs${await scopeQuery()}`);
      const rows = Array.isArray(raw) ? raw : raw.items ?? [];
      return rows.map((item) => toIdentityPack(item, []));
    },
    async getIdentityPack(packId) {
      const raw = await request<IdentityPackDto>(`/api/v1/identity-packs/${encodeURIComponent(packId)}`);
      return toIdentityPack(raw, []);
    },
    async listPatterns() {
      const raw = await request<PatternDto[] | { items?: PatternDto[] }>(`/api/v1/patterns${await scopeQuery()}`);
      const rows = Array.isArray(raw) ? raw : raw.items ?? [];
      return rows.map((item) => toPatternFromDto(item));
    },
    async getPattern(patternId) {
      return toPatternFromDto(await request<PatternDto>(`/api/v1/patterns/${encodeURIComponent(patternId)}`));
    },
    async listRenderProfiles() {
      const raw = await request<RenderProfileDto[] | { items?: RenderProfileDto[] }>("/api/v1/render-profiles");
      const rows = Array.isArray(raw) ? raw : raw.items ?? [];
      return rows.map((item) => toRenderProfileOption(item));
    },
    async resolveWorkflowSelector(renderProfileId, requiredCapabilityIds = []) {
      const raw = await request<{ selector_id: string; render_profile_id: string; workflow_version_id: string; capability_ids?: string[]; preflight: "ready" | "warning" | "disabled"; reason?: string | null; image_model_selection_id?: string | null; binding_checksum?: string | null }>("/api/v1/workflow-selectors/resolve", { method: "POST", body: JSON.stringify({ render_profile_id: renderProfileId, required_capability_ids: requiredCapabilityIds }) });
      return { selectorId: raw.selector_id, renderProfileId: raw.render_profile_id, workflowVersionId: raw.workflow_version_id, capabilityIds: raw.capability_ids ?? requiredCapabilityIds, preflight: raw.preflight, reason: raw.reason ?? undefined, imageModelSelectionId: raw.image_model_selection_id ?? undefined, bindingChecksum: raw.binding_checksum ?? undefined } satisfies WorkflowSelectorResolution;
    },
    listJobsPage,
    async listBatches() {
      const raw = await request<BatchDto[] | { items?: BatchDto[] }>(`/api/v1/batches${await scopeQuery()}`);
      const rows = Array.isArray(raw) ? raw : raw.items ?? [];
      return rows.map((item) => mapBatch(item, { composePlanId: item.compose_plan_id, patternVersionIds: item.items.map((candidate) => candidate.pattern_version_id), seeds: item.items.map((candidate) => candidate.seed), profile: "Studio profile", patternNames: {} }, batchContexts, jobContexts));
    },
    async listGallery(cursor) {
      const raw = await request<GalleryDto>(`/api/v1/gallery${await scopeQuery(cursor)}`);
      const items = (raw.items ?? []).map((item) => mapGalleryItem(item, resolvedWorkspaceId, resolvedProjectId));
      return { items, nextCursor: raw.next_cursor ?? undefined, hasMore: raw.has_more === true || Boolean(raw.next_cursor) };
    },
    async createCompare(input: CoreCompareCreateInput) {
      if (input.galleryIds.length < 2) throw new Error("Compare requires at least two Gallery sources");
      // Send only opaque browser intents.  Checksums, backing assets and the
      // ordered immutable snapshots are resolved by the server.
      const sources = input.galleryIds.map((sourceId) => ({ source_type: "gallery" as const, source_id: sourceId }));
      const raw = await request<CompareDto>("/api/v1/comparisons", { method: "POST", body: JSON.stringify({ ...(await resolveScope()), gallery_ids: input.galleryIds, sources, group_by: input.groupBy ?? "pattern", ...(input.idempotencyKey ? { idempotency_key: input.idempotencyKey } : {}) }) });
      return mapCompare(raw);
    },
    async getCompare(compareId: string) {
      return mapCompare(await request<CompareDto>(`/api/v1/comparisons/${encodeURIComponent(compareId)}`));
    },
    async saveCompareWinner(compareId: string, input: CoreCompareWinnerInput) {
      const winner = input.winner ?? { sourceType: "gallery" as const, sourceId: input.galleryId };
      const dimensions = input.dimensions ?? input.dimension;
      const decision = input.decision === undefined ? undefined : toTransportDecision(input.decision);
      const idempotencyKey = input.idempotencyKey ?? `compare-winner-${Date.now()}-${idempotencyCounter++}`;
      const body: Record<string, unknown> = {
        // Keep the compact alias for older API deployments while the typed
        // intent is the canonical source selector for newer deployments.
        gallery_id: input.galleryId,
        winner: { source_type: winner.sourceType, source_id: winner.sourceId },
        expected_comparison_checksum: input.expectedComparisonChecksum,
        idempotency_key: idempotencyKey,
      };
      if (decision !== undefined) body.decision = decision;
      if (input.score !== undefined) body.score = input.score;
      if (input.reason?.trim()) body.reason = input.reason.trim();
      if (input.notes?.trim()) body.notes = input.notes.trim();
      if (dimensions) {
        body.dimensions = dimensions;
      }
      if (input.tags) body.tags = input.tags;
      const raw = await request<CompareDto>(`/api/v1/comparisons/${encodeURIComponent(compareId)}/winner`, { method: "POST", body: JSON.stringify(body) });
      return mapCompare(raw);
    },
    async listEvaluations() {
      const raw = await request<EvaluationDto[] | { items?: EvaluationDto[] }>(`/api/v1/evaluations${await scopeQuery()}`);
      const rows = Array.isArray(raw) ? raw : raw.items ?? [];
      return rows.map((item) => mapEvaluation(item));
    },
    listAssetsPage,
    async getAssetMedia(contentUrl) {
      // Gallery media may be a protected thumbnail/poster as well as full
      // content.  Keep the same origin/opaque-id allowlist for every suffix;
      // the caller still receives bytes only through the authenticated
      // transport and never mounts a bare bearer-protected URL.
      const route = safeAssetMediaUrl(contentUrl, "content") || safeAssetMediaUrl(contentUrl, "thumbnail") || safeAssetMediaUrl(contentUrl, "poster");
      if (!route) throw new StudioApiError(422, "invalid_request", "Asset media route is invalid.");
      const headers = new Headers({ Accept: "video/*,image/*,audio/*" });
      const token = options.getToken?.();
      if (token) headers.set("Authorization", `Bearer ${token}`);
      // 一覧表示で数百件のmediaを同時に要求するとproxy/APIが502を返すため、
      // 同時取得数を制限し、一時的な上流エラーだけを短い間隔で再試行する。
      return await withAssetMediaSlot(async () => {
        for (let attempt = 0; ; attempt += 1) {
          const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${route}`, { headers, redirect: "error" });
          if (response.ok) return await response.blob();
          if (!TRANSIENT_MEDIA_STATUS.has(response.status) || attempt >= 2) throw coreApiError(response.status, undefined);
          await new Promise((resolve) => setTimeout(resolve, 300 * (attempt + 1)));
        }
      });
    },
    async uploadAssetWithMetadata(file: File, label?: string) {
      const uploaded = await request<AssetMetadataDto>("/api/v1/assets/upload", {
        method: "POST",
        body: file,
        headers: {
          "Content-Type": file.type || "application/octet-stream",
          // Raw-byte uploads have no multipart filename; carry the browser
          // filename as management metadata, never as generation prompt text.
          "X-Asset-Label": label ?? file.name,
        },
      });
      return mapLibraryAsset(uploaded);
    },
    async uploadAsset(file: File, label?: string) {
      return (await this.uploadAssetWithMetadata!(file, label)).assetId;
    },
    async renameAsset(assetId: string, label: string) {
      const updated = await request<AssetMetadataDto>(`/api/v1/assets/${encodeURIComponent(assetId)}`, { method: "PATCH", body: JSON.stringify({ label }) });
      return mapLibraryAsset(updated);
    },

    async createIdentityPack(input) {
      const references = input.assets.map((asset) => toIdentityReference(asset));
      const draft = await request<IdentityPackDto>("/api/v1/identity-packs", { method: "POST", body: JSON.stringify({ ...(await resolveScope()), label: input.name, references }) });
      const pack = toIdentityPack(draft, input.assets);
      const version = await request<IdentityVersionDto>(`/api/v1/identity-packs/${encodeURIComponent(draft.identity_pack_id)}/versions`, { method: "POST", body: JSON.stringify({ references }) });
      identityVersions.set(draft.identity_pack_id, version.identity_version_id);
      identityContexts.set(draft.identity_pack_id, { name: input.name, assets: input.assets });
      return { ...pack, identityVersionId: version.identity_version_id, versionChecksum: version.checksum, version: version.version, status: "draft" as const };
    },

    async publishIdentityPack(packId) {
      const versionId = identityVersions.get(packId);
      if (!versionId) throw new Error("Identity Pack version is unavailable");
      const context = identityContexts.get(packId);
      const published = await request<IdentityVersionDto>(`/api/v1/identity-packs/${encodeURIComponent(packId)}/versions/${encodeURIComponent(versionId)}/publish`, { method: "POST" });
      return {
        id: packId,
        name: context?.name ?? "Identity pack",
        version: published.version,
        status: "published" as const,
        assets: published.references.map((reference, index) => ({ label: context?.assets[index]?.label ?? "Reference asset", role: fromIdentityRole(reference.role), weight: reference.weight * 2, approved: reference.decision === "approved", traits: reference.traits ?? [], assetId: reference.asset_id })),
        createdAt: published.created_at,
        identityVersionId: published.identity_version_id,
        versionChecksum: published.checksum,
      } satisfies IdentityPack;
    },

    async createPattern(input) {
      const definition = toPatternDefinition(input);
      const existing = input as Partial<PatternDefinition>;
      if (existing.id && existing.patternVersionId && existing.id !== "") {
        const version = await request<{ pattern_version_id: string; version: number; checksum?: string }>(`/api/v1/patterns/${encodeURIComponent(existing.id)}/versions`, { method: "POST", body: JSON.stringify({ definition }) });
        return { ...input, id: existing.id, version: version.version, patternVersionId: version.pattern_version_id, versionChecksum: version.checksum };
      }
      const draft = await request<PatternDto>("/api/v1/patterns", { method: "POST", body: JSON.stringify({ ...(await resolveScope()), label: input.name, ...definition }) });
      const version = await request<{ pattern_version_id: string; version: number; checksum?: string }>(`/api/v1/patterns/${encodeURIComponent(draft.pattern_id)}/versions`, { method: "POST", body: JSON.stringify({ definition }) });
      return { ...input, id: draft.pattern_id, version: version.version, patternVersionId: version.pattern_version_id, versionChecksum: version.checksum };
    },

    async createComposePreview(input) {
      const raw = await request<{ compose_plan_id: string; pattern_version_ids: string[]; matrix: Array<{ pattern_version_id: string; seed: number }> }>("/api/v1/compose/preview", { method: "POST", body: JSON.stringify({ ...(await resolveScope()), identity_version_id: input.identityVersionId, pattern_version_ids: input.patternVersionIds, render_profile_id: input.renderProfileId, seeds: input.seeds, ...(input.idempotencyKey ? { idempotency_key: input.idempotencyKey } : {}) }) });
      return { composePlanId: raw.compose_plan_id, patternVersionIds: raw.pattern_version_ids, seeds: raw.matrix.map((cell) => cell.seed) } satisfies CoreComposePreview;
    },

    async createBatch(input) {
      const raw = await request<BatchDto>("/api/v1/batches", { method: "POST", body: JSON.stringify({ ...(await resolveScope()), compose_plan_id: input.composePlanId, idempotency_key: `studio-core-${Date.now()}-${idempotencyCounter++}` }) });
      return mapBatch(raw, input, batchContexts, jobContexts);
    },

    async getBatch(batchId) {
      const raw = await request<BatchDto>(`/api/v1/batches/${encodeURIComponent(batchId)}`);
      const context = batchContexts.get(batchId) ?? { profile: "studio profile", names: {}, itemIds: {} };
      return mapBatch(raw, { composePlanId: raw.compose_plan_id, patternVersionIds: raw.items.map((item) => item.pattern_version_id), seeds: raw.items.map((item) => item.seed), profile: context.profile, patternNames: context.names }, batchContexts, jobContexts);
    },

    async getJob(jobId) {
      const raw = await request<JobDto>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
      const context = jobContexts.get(jobId);
      return mapTransportJob(raw, context);
    },

    async cancelJob(jobId) {
      const raw = await request<JobDto>(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      return mapTransportJob(raw, jobContexts.get(jobId));
    },

    async retryJob(jobId) {
      const raw = await request<JobDto>(`/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
      return mapTransportJob(raw, jobContexts.get(jobId));
    },

    async cancelBatchItem(batchId, jobId) {
      const context = batchContexts.get(batchId);
      const itemId = context?.itemIds[jobId] ?? jobId;
      const raw = await request<BatchItemDto>(`/api/v1/batches/${encodeURIComponent(batchId)}/cancel`, { method: "POST", body: JSON.stringify({ batch_item_ids: [itemId] }) });
      const item = "items" in (raw as unknown as Record<string, unknown>) ? ((raw as unknown as BatchDto).items.find((candidate) => candidate.batch_item_id === itemId) ?? (raw as unknown as BatchDto).items[0]) : raw;
      return mapItem(item, context?.profile ?? "studio profile", context?.names ?? {}, batchId, jobContexts);
    },

    async retryBatchItem(batchId, jobId) {
      const context = batchContexts.get(batchId);
      const itemId = context?.itemIds[jobId] ?? jobId;
      const raw = await request<BatchItemDto>(`/api/v1/batches/${encodeURIComponent(batchId)}/items/${encodeURIComponent(itemId)}/retry`, { method: "POST" });
      return mapItem(raw, context?.profile ?? "studio profile", context?.names ?? {}, batchId, jobContexts);
    },

    async rerollJob(jobId, seed) {
      const context = jobContexts.get(jobId);
      const raw = await request<RevisionDto>(`/api/v1/jobs/${encodeURIComponent(jobId)}/reroll`, { method: "POST", body: JSON.stringify({ seed, seed_only: true, idempotency_key: `studio-reroll-${Date.now()}-${idempotencyCounter++}` }) });
      const childId = raw.child_run_id;
      if (context) jobContexts.set(childId, { ...context, seed });
      return { id: childId, status: "queued", progress: 0, prompt: context?.prompt ?? "Generation preview", profile: context?.profile ?? "studio profile", seed, createdAt: raw.created_at ?? new Date().toISOString() };
    },

    async saveEvaluation(input) {
      const sourceSnapshot = input.sourceSnapshot ?? input.sourceSnapshots?.[0];
      if (!sourceSnapshot) throw new Error("Evaluation source snapshot is unavailable");
      const raw = await request<EvaluationDto>("/api/v1/evaluations", { method: "POST", body: JSON.stringify({ ...(await resolveScope()), source_snapshot: compareSourceSnapshotWire(sourceSnapshot), decision: toTransportDecision(input.decision), reason: input.notes.trim(), dimension: input.dimensions, tags: [], winner: input.winner }) });
      const mapped = mapEvaluation(raw);
      return { ...input, ...mapped, sourceSnapshot: mapped.sourceSnapshot ?? sourceSnapshot, sourceSnapshots: mapped.sourceSnapshots ?? input.sourceSnapshots ?? [sourceSnapshot], decision: internalDecisionFromTransport(raw.decision) ?? input.decision, transportDecision: fromTransportDecision(raw.decision) };
    },
  };
}

/** Deterministic fake implementing the same single-preview/single-batch contract. */
export function createFakeCoreApiClient(): CoreStudioApiClient {
  let identityCounter = 1;
  let patternCounter = 1;
  let batchCounter = 1;
  let itemCounter = 1;
  const packs = new Map<string, IdentityPack>();
  const patterns = new Map<string, PatternDefinition>();
  const batches = new Map<string, { jobs: Job[]; itemIds: Record<string, string> }>();
  const jobs = new Map<string, Job>();
  const assets = new Map<string, LibraryAsset>();
  const compares = new Map<string, CoreCompareSet>();
  const compareIdempotency = new Map<string, { digest: string; compareId: string }>();
  const winnerIdempotency = new Map<string, { digest: string; result: CoreCompareSet }>();
  const profiles: RenderProfileOption[] = [
    { value: "rpf_fake_verified", label: "Foundation editorial", hint: "Verified fixture · balanced detail", verification: "verified", enabled: true, available: true, workflowVersionId: "wfv_fake_foundation", selectorId: "wsl_fake_foundation", imageModelSelectionId: "ims_fake_foundation", bindingChecksum: "f".repeat(64), bound: true },
    { value: "rpf_fake_unverified", label: "Cinematic portrait", hint: "Awaiting runtime evidence", verification: "unverified", enabled: false, available: false, workflowVersionId: "wfv_fake_cinematic", selectorId: "wsl_fake_cinematic" },
    { value: "rpf_fake_blocked", label: "Graphic study", hint: "Blocked until a verified workflow is available", verification: "blocked", enabled: false, available: false, workflowVersionId: "wfv_fake_graphic", selectorId: "wsl_fake_graphic" },
  ];
  const now = () => new Date().toISOString();
  const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
  const advance = (job: Job) => {
    if (job.status === "queued") return { ...job, status: "running" as const, progress: 24 };
    if (job.status === "running") {
      const progress = Math.min(100, job.progress + 38);
      return progress >= 100 ? { ...job, status: "succeeded" as const, progress } : { ...job, progress };
    }
    return job;
  };
  return {
    async getSession() { return { workspaceId: "wsp_fake_scope", projectId: "prj_fake_scope", principalId: "usr_fake_scope" }; },
    async listIdentityPacks() { return Array.from(packs.values()); },
    async getIdentityPack(packId) { const pack = packs.get(packId); if (!pack) throw new Error("Identity Pack is unavailable"); return pack; },
    async listPatterns() { return Array.from(patterns.values()); },
    async getPattern(patternId) { const pattern = patterns.get(patternId); if (!pattern) throw new Error("Pattern is unavailable"); return pattern; },
    async listRenderProfiles() { return profiles; },
    async resolveWorkflowSelector(renderProfileId, requiredCapabilityIds = []) { const profile = profiles.find((item) => item.value === renderProfileId); if (!profile) throw new Error("Render profile is unavailable"); const ready = profile.verification === "verified" && profile.enabled === true && profile.available === true && profile.bound === true; return { selectorId: profile.selectorId ?? "selector-unavailable", renderProfileId, workflowVersionId: profile.workflowVersionId ?? "workflow-unavailable", capabilityIds: requiredCapabilityIds, preflight: ready ? "ready" as const : "disabled" as const, reason: ready ? undefined : "Runtime evidence or image execution binding is unavailable", imageModelSelectionId: profile.imageModelSelectionId, bindingChecksum: profile.bindingChecksum }; },
    async listJobsPage() { return { items: Array.from(jobs.values()), hasMore: false }; },
    async listBatches() { return Array.from(batches, ([batchId, value]) => ({ batchId, jobs: value.jobs, itemIds: value.itemIds })); },
    async listGallery() { return { items: [], hasMore: false }; },
    async createCompare(input: CoreCompareCreateInput) {
      if (input.galleryIds.length < 2) throw new Error("Compare requires at least two Gallery sources");
      const groupBy = input.groupBy ?? "pattern";
      const digest = JSON.stringify({ galleryIds: [...input.galleryIds], groupBy });
      if (input.idempotencyKey) {
        const previous = compareIdempotency.get(input.idempotencyKey);
        if (previous) {
          if (previous.digest !== digest) throw new Error("Compare idempotency key was reused with different content");
          const replay = compares.get(previous.compareId);
          if (!replay) throw new Error("Compare idempotency response is unavailable");
          return clone(replay);
        }
      }
      const compareId = `cmpr_fake_${String(itemCounter++).padStart(8, "0")}`;
      const sourceSnapshots: CompareSourceSnapshot[] = input.galleryIds.map((galleryId) => ({ galleryId, sourceType: "output_version", sourceId: galleryId, checksum: "" }));
      const compare: CoreCompareSet = { compareId, comparisonChecksum: `fake:${input.galleryIds.join(",")}`, sourceSnapshots, galleryIds: [...input.galleryIds], groupBy, status: "open", createdAt: now() };
      compares.set(compareId, compare);
      if (input.idempotencyKey) compareIdempotency.set(input.idempotencyKey, { digest, compareId });
      return clone(compare);
    },
    async getCompare(compareId) {
      const compare = compares.get(compareId);
      if (!compare) throw new Error("Compare is unavailable");
      return { ...compare, sourceSnapshots: compare.sourceSnapshots.map((source) => ({ ...source })), winner: compare.winner ? { ...compare.winner } : undefined, evaluation: compare.evaluation ? { ...compare.evaluation, dimensions: { ...compare.evaluation.dimensions }, sourceSnapshots: compare.evaluation.sourceSnapshots?.map((source) => ({ ...source })) } : undefined };
    },
    async saveCompareWinner(compareId, input) {
      const compare = compares.get(compareId);
      if (!compare) throw new Error("Compare is unavailable");
      const winner = input.winner ?? { sourceType: "gallery" as const, sourceId: input.galleryId };
      if (winner.sourceType !== "gallery" || winner.sourceId !== input.galleryId) throw new Error("Winner source intent does not match the Gallery selection");
      const dimensions = input.dimensions ?? input.dimension;
      const transportDecision = input.decision === undefined ? "Winner" : toTransportDecision(input.decision);
      const winnerKey = input.idempotencyKey ?? `compare-winner-${Date.now()}-${itemCounter++}`;
      const winnerDigest = JSON.stringify({
        compareId,
        galleryId: input.galleryId,
        winner,
        expectedComparisonChecksum: input.expectedComparisonChecksum,
        decision: transportDecision,
        score: input.score,
        reason: input.reason ?? "",
        notes: input.notes ?? "",
        dimensions: dimensions ?? {},
        tags: input.tags ?? [],
        idempotencyKey: winnerKey,
      });
      if (input.idempotencyKey) {
        const previous = winnerIdempotency.get(input.idempotencyKey);
        if (previous) {
          if (previous.digest !== winnerDigest) throw new Error("Winner idempotency key was reused with different content");
          return clone(previous.result);
        }
      }
      if (compare.comparisonChecksum !== input.expectedComparisonChecksum) throw new Error("Compare changed; reload before saving the winner");
      const winnerSource = compare.sourceSnapshots.find((source) => source.galleryId === input.galleryId);
      if (!winnerSource) throw new Error("Winner must be one of the compared sources");
      const internalDecision = internalDecisionFromTransport(transportDecision) ?? "winner";
      const evaluationId = `eva_fake_compare_${String(itemCounter++).padStart(8, "0")}`;
      const receiptId = `cwr_fake_${String(itemCounter++).padStart(8, "0")}`;
      const decisionSequence = (compare.decisionSequence ?? 0) + 1;
      const evaluation: EvaluationInput = {
        jobId: winnerSource.sourceId,
        decision: internalDecision,
        transportDecision,
        notes: input.notes ?? input.reason ?? "Compare winner selected",
        reason: input.reason ?? input.notes ?? "Compare winner selected",
        dimensions: dimensions ? { ...dimensions } : {},
        favorite: transportDecision === "Favorite",
        winner: true,
        outputVersionId: winnerSource.outputVersionId,
        assetId: winnerSource.backingAssetId,
        patternVersionId: winnerSource.patternVersionId,
        evaluationId,
        sourceType: winnerSource.sourceType,
        sourceId: winnerSource.sourceId,
        sourceChecksum: winnerSource.checksum,
        sourceSnapshot: { ...winnerSource },
        sourceSnapshots: compare.sourceSnapshots.map((source) => ({ ...source })),
        compareId,
        comparisonChecksum: compare.comparisonChecksum,
        expectedComparisonChecksum: compare.comparisonChecksum,
        winnerGalleryId: winnerSource.galleryId,
        receiptId,
        receiptLineage: { receiptId, evaluationId, decisionSequence },
        stage: winnerSource.stage,
        stageId: winnerSource.stageId,
        score: input.score,
        tags: input.tags ? [...input.tags] : [],
        evaluator: "usr_fake_scope",
        evaluatorPrincipalId: "usr_fake_scope",
        idempotencyKey: input.idempotencyKey,
        immutable: true,
        createdAt: now(),
      };
      const next = { ...compare, winnerGalleryId: winnerSource.galleryId, winner: { ...winnerSource }, winnerChecksum: winnerSource.checksum, evaluationId, receiptId, decisionSequence, status: "winner_saved" as const, receiptLineage: evaluation.receiptLineage, evaluation, updatedAt: now() };
      compares.set(compareId, next);
      const result = clone({ ...next, sourceSnapshots: next.sourceSnapshots.map((source) => ({ ...source })), evaluation: { ...evaluation, dimensions: { ...evaluation.dimensions }, sourceSnapshots: evaluation.sourceSnapshots?.map((source) => ({ ...source })) } });
      if (input.idempotencyKey) winnerIdempotency.set(input.idempotencyKey, { digest: winnerDigest, result });
      return result;
    },
    async listEvaluations() { return []; },
    async listAssetsPage() { return { items: Array.from(assets.values()).map((asset) => clone(asset)), hasMore: false }; },
    async uploadAssetWithMetadata(file: File, label?: string) {
      const assetId = `ast_fake_${String(itemCounter++).padStart(8, "0")}`;
      const mimeType = file?.type || "application/octet-stream";
      const mediaType: LibraryAsset["mediaType"] = mimeType.startsWith("video/") ? "video" : mimeType.startsWith("audio/") ? "audio" : "picture";
      const asset: LibraryAsset = { assetId, label: label?.trim() || file?.name || "Uploaded asset", mediaType, mimeType, state: "ready", checksum: "a".repeat(64), contentUrl: `/api/v1/assets/${assetId}/content` };
      assets.set(assetId, asset);
      return clone(asset);
    },
    async uploadAsset(file: File, label?: string) { return (await this.uploadAssetWithMetadata!(file, label)).assetId; },
    async renameAsset(assetId: string, label: string) {
      const current = assets.get(assetId);
      if (!current) throw new Error("Asset is unavailable");
      const updated = { ...current, label: label.trim() };
      assets.set(assetId, updated);
      return clone(updated);
    },
    async createIdentityPack(input) {
      const id = `idp_fake_${String(identityCounter++).padStart(8, "0")}`;
      const pack: IdentityPack = { ...input, id, version: 1, status: "draft", createdAt: now(), identityVersionId: `${id}-version-1` };
      packs.set(id, pack);
      return pack;
    },
    async publishIdentityPack(packId) {
      const pack = packs.get(packId);
      if (!pack) throw new Error("Identity Pack version is unavailable");
      const published = { ...pack, status: "published" as const, version: pack.version + 1, identityVersionId: `${pack.id}-version-${pack.version + 1}` };
      packs.set(packId, published);
      return published;
    },
    async createPattern(input) {
      const id = `pat_fake_${String(patternCounter++).padStart(8, "0")}`;
      const pattern = { ...input, id, version: 1, patternVersionId: `${id}-version-1` };
      patterns.set(id, pattern);
      return pattern;
    },
    async createComposePreview(input) {
      return { composePlanId: `cmp_fake_${String(batchCounter).padStart(8, "0")}`, patternVersionIds: input.patternVersionIds, seeds: input.seeds };
    },
    async createBatch(input) {
      const batchId = `bat_fake_${String(batchCounter++).padStart(8, "0")}`;
      const jobsForBatch: Job[] = [];
      const itemIds: Record<string, string> = {};
      input.patternVersionIds.slice(0, 3).forEach((patternVersionId, patternIndex) => input.seeds.slice(0, 2).forEach((seed, seedIndex) => {
        const id = `run_fake_${String(itemCounter++).padStart(8, "0")}`;
        const job: Job = { id, status: "queued", progress: 0, prompt: `${input.patternNames[patternVersionId] ?? "Pattern"} preview`, profile: input.profile, seed, createdAt: now(), patternVersionId, identityVersionId: input.identityVersionId };
        jobs.set(id, job);
        itemIds[id] = `bti_fake_${String(itemCounter + patternIndex + seedIndex).padStart(8, "0")}`;
        jobsForBatch.push(job);
      }));
      batches.set(batchId, { jobs: jobsForBatch, itemIds });
      return { batchId, jobs: jobsForBatch, itemIds };
    },
    async getBatch(batchId) {
      const batch = batches.get(batchId);
      if (!batch) throw new Error("Batch is unavailable");
      const nextJobs = batch.jobs.map((job) => { const next = advance(jobs.get(job.id) ?? job); jobs.set(job.id, next); return next; });
      batch.jobs = nextJobs;
      return { batchId, jobs: nextJobs, itemIds: batch.itemIds };
    },
    async getJob(jobId) {
      const current = jobs.get(jobId);
      if (!current) throw new Error("Generation is unavailable");
      const next = advance(current);
      jobs.set(jobId, next);
      return next;
    },
    async cancelJob(jobId) {
      const current = jobs.get(jobId);
      if (!current) throw new Error("Generation is unavailable");
      const next = current.status === "succeeded" ? current : { ...current, status: "cancelled" as const, message: "Generation cancelled" };
      jobs.set(jobId, next);
      return next;
    },
    async retryJob(jobId) {
      const current = jobs.get(jobId);
      if (!current) throw new Error("Generation is unavailable");
      const next = { ...current, status: "queued" as const, progress: 0, message: undefined };
      jobs.set(jobId, next);
      return next;
    },
    async cancelBatchItem(batchId, jobId) {
      const batch = batches.get(batchId);
      const current = batch?.jobs.find((job) => job.id === jobId) ?? jobs.get(jobId);
      if (!current) throw new Error("Batch item is unavailable");
      const next = { ...current, status: current.status === "succeeded" ? current.status : "cancelled" as const, message: "Generation cancelled" };
      jobs.set(jobId, next);
      if (batch) batch.jobs = batch.jobs.map((job) => job.id === jobId ? next : job);
      return next;
    },
    async retryBatchItem(batchId, jobId) {
      const batch = batches.get(batchId);
      const current = batch?.jobs.find((job) => job.id === jobId) ?? jobs.get(jobId);
      if (!current) throw new Error("Batch item is unavailable");
      const next = { ...current, status: "queued" as const, progress: 0, message: undefined };
      jobs.set(jobId, next);
      if (batch) batch.jobs = batch.jobs.map((job) => job.id === jobId ? next : job);
      return next;
    },
    async rerollJob(jobId, seed) {
      const parent = jobs.get(jobId);
      if (!parent) throw new Error("Generation is unavailable");
      const id = `run_fake_${String(itemCounter++).padStart(8, "0")}`;
      const child = { ...parent, id, seed, status: "queued" as const, progress: 0, createdAt: now(), message: undefined };
      jobs.set(id, child);
      return child;
    },
    async saveEvaluation(input) {
      const sourceSnapshot = input.sourceSnapshot ?? input.sourceSnapshots?.[0];
      if (!sourceSnapshot) throw new Error("Evaluation source snapshot is unavailable");
      return { ...input, sourceSnapshot, sourceSnapshots: input.sourceSnapshots ?? [sourceSnapshot] };
    },
  };
}

function toIdentityReference(asset: IdentityAssetInput): IdentityReferenceDto {
  if (!asset.assetId) throw new Error("Reference asset is not uploaded");
  const role = asset.role === "front" ? "face" : asset.role === "full_body" ? "body" : asset.role === "detail" ? "style" : "reference";
  return { asset_id: asset.assetId, role, weight: Math.min(1, Math.max(0, asset.weight / 2)), traits: asset.traits, decision: asset.approved ? "approved" : "rejected" };
}

function fromIdentityRole(role: IdentityReferenceDto["role"]): IdentityAssetInput["role"] {
  if (role === "face") return "front";
  if (role === "body") return "full_body";
  if (role === "style") return "detail";
  return "profile";
}

function toIdentityPack(dto: IdentityPackDto, assets: IdentityAssetInput[]): IdentityPack {
  const published = dto.current_version ?? dto.versions?.find((version) => version.identity_version_id === dto.current_version_id) ?? dto.versions?.[dto.versions.length - 1];
  const references = dto.references.length ? dto.references : published?.references ?? [];
  const mappedAssets = assets.length ? assets : references.map((reference, index) => ({ label: `Reference ${index + 1}`, role: fromIdentityRole(reference.role), weight: reference.weight * 2, approved: reference.decision === "approved", traits: reference.traits ?? [], assetId: reference.asset_id }));
  return { id: dto.identity_pack_id, name: dto.label, version: published?.version ?? 1, status: dto.status === "published" || published?.status === "published" ? "published" : "draft", assets: mappedAssets, createdAt: dto.created_at, identityVersionId: dto.current_version_id ?? published?.identity_version_id, versionChecksum: published?.checksum };
}

function toPatternDefinition(input: Omit<PatternDefinition, "id" | "version">): Record<string, unknown> {
  return { take: input.take, do_not_take: input.doNotTake, composition: { pose: input.pose, composition: input.composition, camera: input.camera, framing: input.framing, crop: input.crop, gaze: input.gaze, background: input.background }, character_slots: ["slot_character_main"] };
}

function toPatternFromDto(dto: PatternDto): PatternDefinition {
  const latest = dto.current_version ?? dto.versions?.[dto.versions.length - 1];
  const definition = latest?.definition ?? {};
  const composition = typeof definition.composition === "object" && definition.composition ? definition.composition as Record<string, unknown> : {};
  const text = (value: unknown, fallback: string) => typeof value === "string" || typeof value === "number" || typeof value === "boolean" ? String(value) : fallback;
  const list = (value: unknown, fallback: string[]) => Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : fallback;
  return {
    id: dto.pattern_id,
    name: dto.label,
    pose: text(composition.pose, "Semantic pose"),
    composition: text(composition.composition, "Balanced composition"),
    camera: text(composition.camera, "Eye level"),
    framing: text(composition.framing, "Waist-up"),
    crop: text(composition.crop, "Leave headroom"),
    gaze: text(composition.gaze, "Past camera"),
    background: text(composition.background, "Soft separation"),
    take: list(definition.take, ["Preserve the selected direction"]),
    doNotTake: list(definition.do_not_take, ["Avoid unrequested changes"]),
    version: latest?.version ?? 1,
    patternVersionId: dto.current_version_id ?? latest?.pattern_version_id,
    versionChecksum: latest?.checksum,
  };
}

function toRenderProfileOption(dto: RenderProfileDto): RenderProfileOption {
  const verification = dto.verification ?? "unverified";
  const nestedBinding = dto.image_execution_binding && typeof dto.image_execution_binding === "object" ? dto.image_execution_binding : undefined;
  const nestedSelection = nestedBinding?.image_model_selection_id ?? (nestedBinding?.image_selection && typeof nestedBinding.image_selection === "object" ? (nestedBinding.image_selection as Record<string, unknown>).image_model_selection_id : undefined);
  const rawSelectionId = typeof dto.image_model_selection_id === "string" && dto.image_model_selection_id.trim()
    ? dto.image_model_selection_id
    : typeof nestedSelection === "string" && nestedSelection.trim() ? nestedSelection : undefined;
  const imageModelSelectionId = rawSelectionId && /^(?:ims|imd|ien)_[A-Za-z0-9_-]{8,160}$/.test(rawSelectionId) ? rawSelectionId : undefined;
  const nestedChecksum = nestedBinding?.binding_checksum;
  const bindingChecksumValue = dto.binding_checksum ?? dto.execution_binding_checksum ?? nestedChecksum;
  const bindingChecksum = typeof bindingChecksumValue === "string" && /^[a-f0-9]{64}$/.test(bindingChecksumValue) ? bindingChecksumValue : undefined;
  // A profile without both server-owned binding facts must never become a
  // selectable Core Image runtime, even if legacy ``enabled``/``available``
  // flags are stale or overly optimistic.
  const bound = Boolean(imageModelSelectionId && bindingChecksum);
  const runtimeReady = verification === "verified" && dto.enabled === true && dto.available === true && bound;
  return {
    value: dto.render_profile_id,
    label: dto.label,
    hint: verification === "blocked"
      ? "Blocked until runtime evidence is verified"
      : !bound
        ? "Unavailable until an immutable image execution binding is attached"
        : runtimeReady
          ? "Verified runtime evidence"
          : "Unavailable until verified runtime evidence is reported",
    verification,
    enabled: runtimeReady,
    available: runtimeReady,
    workflowVersionId: dto.workflow_version_id,
    imageModelSelectionId,
    bindingChecksum,
    bound,
    modelLabel: typeof dto.model_label === "string" ? dto.model_label : undefined,
    evidenceIds: Array.isArray(dto.evidence_ids) ? dto.evidence_ids.filter((value): value is string => typeof value === "string") : undefined,
    imageExecutionBinding: nestedBinding,
  };
}

function mapLibraryAsset(dto: AssetMetadataDto): LibraryAsset {
  const mimeType = dto.mime_type ?? "application/octet-stream";
  const mediaType: LibraryAsset["mediaType"] = mimeType.startsWith("video/") || dto.kind === "video"
    ? "video"
    : mimeType.startsWith("audio/") || dto.kind === "audio"
      ? "audio"
      : "picture";
  return {
    assetId: dto.asset_id,
    label: dto.label ?? dto.filename ?? (mediaType === "video" ? "Library video" : mediaType === "audio" ? "Library audio" : "Library picture"),
    mediaType,
    mimeType,
    state: dto.state ?? "ready",
    width: dto.width,
    height: dto.height,
    durationMs: dto.duration_ms,
    checksum: dto.checksum ?? "",
    contentUrl: safeAssetMediaUrl(dto.content_url, "content") || canonicalAssetContentUrl(dto.asset_id),
    thumbnailUrl: safeAssetMediaUrl(dto.thumbnail_url, "thumbnail") || safeAssetMediaUrl(dto.thumbnail_key, "thumbnail") || undefined,
    posterUrl: safeAssetMediaUrl(dto.poster_url, "poster") || safeAssetMediaUrl(dto.poster_key, "poster") || undefined,
  };
}

function mapGalleryItem(item: Record<string, unknown>, fallbackWorkspaceId?: string, fallbackProjectId?: string): CoreGalleryItem {
  const assetId = typeof item.asset_id === "string" ? item.asset_id : undefined;
  const contentUrl = safeAssetMediaUrl(
    typeof item.content_url === "string" ? item.content_url : typeof item.asset_content_url === "string" ? item.asset_content_url : typeof item.asset_url === "string" ? item.asset_url : undefined,
    "content",
  ) || (assetId ? canonicalAssetContentUrl(assetId) : "");
  const thumbnailUrl = safeAssetMediaUrl(
    typeof item.thumbnail_url === "string" ? item.thumbnail_url : typeof item.thumbnailUrl === "string" ? item.thumbnailUrl : typeof item.thumbnail === "string" ? item.thumbnail : undefined,
    "thumbnail",
  ) || undefined;
  const posterUrl = safeAssetMediaUrl(
    typeof item.poster_url === "string" ? item.poster_url : typeof item.posterUrl === "string" ? item.posterUrl : typeof item.poster === "string" ? item.poster : undefined,
    "poster",
  ) || undefined;
  const mimeType = typeof item.mime_type === "string" ? item.mime_type : undefined;
  const mediaType = mimeType?.startsWith("video/") || item.media_type === "video" || item.kind === "video"
    ? "video"
    : mimeType?.startsWith("audio/") || item.media_type === "audio" || item.kind === "audio"
      ? "audio"
      : "picture";
  return {
    id: String(item.gallery_id ?? item.id ?? "gallery-item"),
    workspaceId: typeof item.workspace_id === "string" ? item.workspace_id : fallbackWorkspaceId,
    projectId: typeof item.project_id === "string" ? item.project_id : fallbackProjectId,
    outputVersionId: typeof item.output_version_id === "string" ? item.output_version_id : undefined,
    pipelineOutputId: typeof item.pipeline_output_id === "string" ? item.pipeline_output_id : undefined,
    assetId,
    patternVersionId: typeof item.pattern_version_id === "string" ? item.pattern_version_id : undefined,
    canonicalSourceType: compareSourceType(item.source_type ?? item.sourceType ?? item.kind),
    sourceId: typeof item.source_id === "string" ? item.source_id : undefined,
    checksum: typeof item.checksum === "string" ? item.checksum : undefined,
    backingAssetId: typeof item.backing_asset_id === "string" ? item.backing_asset_id : undefined,
    backingAssetChecksum: typeof item.backing_asset_checksum === "string" ? item.backing_asset_checksum : undefined,
    parentOutputVersionId: typeof item.parent_output_version_id === "string" ? item.parent_output_version_id : undefined,
    runId: typeof item.run_id === "string" ? item.run_id : undefined,
    stageId: typeof item.stage_id === "string" ? item.stage_id : undefined,
    stageIndex: typeof item.stage_index === "number" ? item.stage_index : undefined,
    manifestId: typeof item.manifest_id === "string" ? item.manifest_id : undefined,
    decision: typeof item.decision === "string" ? item.decision : undefined,
    favorite: item.favorite === true,
    stage: typeof item.stage === "string" ? item.stage : typeof item.kind === "string" ? item.kind : "final",
    thumbnailKey: typeof item.thumbnail_key === "string" ? item.thumbnail_key : undefined,
    thumbnailUrl,
    posterUrl,
    contentUrl: contentUrl || undefined,
    mediaType,
    mimeType,
    width: typeof item.width === "number" ? item.width : undefined,
    height: typeof item.height === "number" ? item.height : undefined,
    durationMs: typeof item.duration_ms === "number" ? item.duration_ms : undefined,
    createdAt: typeof item.created_at === "string" ? item.created_at : new Date().toISOString(),
  } satisfies CoreGalleryItem;
}

function compareSourceType(value: unknown): CompareSourceSnapshot["sourceType"] | undefined {
  return value === "asset" || value === "output_version" || value === "stage" || value === "pattern_version" ? value : undefined;
}

function mapCompareSourceSnapshot(dto: CompareSourceSnapshotDto, fallbackGalleryId?: string): CompareSourceSnapshot {
  const outputVersionId = typeof dto.output_version_id === "string" ? dto.output_version_id : undefined;
  const backingAssetId = typeof dto.backing_asset_id === "string" ? dto.backing_asset_id : undefined;
  const patternVersionId = typeof dto.pattern_version_id === "string" ? dto.pattern_version_id : undefined;
  const sourceType = compareSourceType(dto.source_type) ?? (outputVersionId ? "output_version" : backingAssetId ? "asset" : patternVersionId ? "pattern_version" : "stage");
  const sourceId = typeof dto.source_id === "string" ? dto.source_id : outputVersionId ?? backingAssetId ?? patternVersionId ?? (typeof dto.gallery_id === "string" ? dto.gallery_id : "");
  return {
    // The durable domain snapshot may omit gallery_id.  CompareResponse
    // carries the ordered gallery_ids alongside it; use that positional
    // fallback rather than treating an asset/output id as a Gallery id.
    galleryId: typeof dto.gallery_id === "string" ? dto.gallery_id : fallbackGalleryId ?? sourceId,
    sourceType,
    sourceId,
    checksum: typeof dto.checksum === "string" ? dto.checksum : "",
    backingAssetId,
    backingAssetChecksum: typeof dto.backing_asset_checksum === "string" ? dto.backing_asset_checksum : undefined,
    outputVersionId,
    runId: typeof dto.run_id === "string" ? dto.run_id : undefined,
    stageId: typeof dto.stage_id === "string" ? dto.stage_id : undefined,
    stageIndex: typeof dto.stage_index === "number" ? dto.stage_index : undefined,
    pipelineOutputId: typeof dto.pipeline_output_id === "string" ? dto.pipeline_output_id : undefined,
    manifestId: typeof dto.manifest_id === "string" ? dto.manifest_id : undefined,
    patternVersionId,
    workspaceId: typeof dto.workspace_id === "string" ? dto.workspace_id : undefined,
    projectId: typeof dto.project_id === "string" ? dto.project_id : undefined,
    stage: typeof dto.stage === "string" ? dto.stage : undefined,
    label: typeof dto.label === "string" ? dto.label : undefined,
    mediaType: dto.media_type === "video" || dto.media_type === "audio" || dto.media_type === "picture" ? dto.media_type : undefined,
    mimeType: typeof dto.mime_type === "string" ? dto.mime_type : undefined,
    thumbnailUrl: safeAssetMediaUrl(typeof dto.thumbnail_url === "string" ? dto.thumbnail_url : undefined, "thumbnail") || undefined,
    posterUrl: safeAssetMediaUrl(typeof dto.poster_url === "string" ? dto.poster_url : undefined, "poster") || undefined,
    contentUrl: safeAssetMediaUrl(typeof dto.content_url === "string" ? dto.content_url : undefined, "content") || undefined,
    width: typeof dto.width === "number" ? dto.width : undefined,
    height: typeof dto.height === "number" ? dto.height : undefined,
    durationMs: typeof dto.duration_ms === "number" ? dto.duration_ms : undefined,
    state: dto.state === "ready" || dto.state === "quarantined" || dto.state === "trashed" || dto.state === "archived" ? dto.state : undefined,
  } satisfies CompareSourceSnapshot;
}

function mapCompare(dto: CompareDto): CoreCompareSet {
  const galleryIds = Array.isArray(dto.gallery_ids) ? dto.gallery_ids.filter((value): value is string => typeof value === "string") : [];
  const sourceSnapshots = (dto.source_snapshots ?? []).map((source, index) => mapCompareSourceSnapshot(source, galleryIds[index]));
  const winnerGalleryId = typeof dto.winner_gallery_id === "string" ? dto.winner_gallery_id : undefined;
  const winnerDto = dto.winner ?? dto.winner_source_snapshot ?? dto.winner_snapshot;
  const winner = winnerDto ? mapCompareSourceSnapshot(winnerDto, winnerGalleryId) : undefined;
  return {
    compareId: typeof dto.compare_id === "string" ? dto.compare_id : "",
    comparisonChecksum: typeof dto.comparison_checksum === "string" ? dto.comparison_checksum : "",
    sourceSnapshots,
    galleryIds: galleryIds.length ? galleryIds : sourceSnapshots.map((source) => source.galleryId),
    groupBy: dto.group_by,
    workspaceId: typeof dto.workspace_id === "string" ? dto.workspace_id : undefined,
    projectId: typeof dto.project_id === "string" ? dto.project_id : undefined,
    winnerGalleryId: winnerGalleryId ?? winner?.galleryId,
    winner,
    winnerChecksum: typeof dto.winner_checksum === "string" ? dto.winner_checksum : winner?.checksum,
    evaluationId: typeof dto.evaluation_id === "string" ? dto.evaluation_id : typeof dto.evaluation?.evaluation_id === "string" ? dto.evaluation.evaluation_id : undefined,
    expectedComparisonChecksum: typeof dto.expected_comparison_checksum === "string" ? dto.expected_comparison_checksum : undefined,
    requestDigest: typeof dto.request_digest === "string" ? dto.request_digest : undefined,
    status: dto.status === "open" || dto.status === "winner_saved" ? dto.status : undefined,
    receiptId: typeof dto.receipt_id === "string" ? dto.receipt_id : undefined,
    decisionSequence: typeof dto.decision_sequence === "number" ? dto.decision_sequence : undefined,
    receiptLineage: dto.receipt_lineage && typeof dto.receipt_lineage === "object" && !Array.isArray(dto.receipt_lineage) ? dto.receipt_lineage : undefined,
    createdAt: typeof dto.created_at === "string" ? dto.created_at : new Date().toISOString(),
    updatedAt: typeof dto.updated_at === "string" ? dto.updated_at : undefined,
    evaluation: dto.evaluation ? mapEvaluation(dto.evaluation) : undefined,
  } satisfies CoreCompareSet;
}

function mapEvaluation(dto: EvaluationDto): EvaluationInput {
  const sourceSnapshots = Array.isArray(dto.source_snapshots)
    ? dto.source_snapshots.map((source, index) => mapCompareSourceSnapshot(source, source.gallery_id ?? (index === 0 ? (typeof dto.winner_gallery_id === "string" ? dto.winner_gallery_id : undefined) : undefined)))
    : undefined;
  const sourceSnapshot = dto.source_snapshot ? mapCompareSourceSnapshot(dto.source_snapshot, typeof dto.winner_gallery_id === "string" ? dto.winner_gallery_id : undefined) : sourceSnapshots?.[0];
  const outputVersionId = sourceSnapshot?.outputVersionId;
  const assetId = sourceSnapshot?.backingAssetId;
  const patternVersionId = sourceSnapshot?.patternVersionId;
  const sourceType = sourceSnapshot?.sourceType ?? compareSourceType(dto.source_type);
  const sourceId = sourceSnapshot?.sourceId ?? (typeof dto.source_id === "string" ? dto.source_id : typeof dto.stage_id === "string" ? dto.stage_id : undefined);
  const rawDecision = String(dto.decision ?? "");
  const decision = rawDecision.toLowerCase();
  const transportDecision = fromTransportDecision(rawDecision) ?? (rawDecision === "Favorite" ? "Favorite" : rawDecision === "Winner" ? "Winner" : undefined);
  const internalDecision: EvaluationDecision = decision === "good" ? "good" : decision === "needs revision" || decision === "needs_revision" ? "needs_revision" : decision === "reject" ? "reject" : decision === "favorite" ? "favorite" : decision === "winner" ? "winner" : "maybe";
  const dimensions = dto.dimensions ?? dto.dimension;
  return {
    jobId: dto.job_id ?? sourceId ?? dto.evaluation_id ?? "evaluation-source-unavailable",
    decision: internalDecision,
    transportDecision,
    notes: dto.notes ?? dto.reason ?? "",
    dimensions: dimensions ? { ...dimensions } : {},
    favorite: dto.favorite === true || dto.decision === "Favorite",
    winner: dto.winner === true,
    outputVersionId,
    assetId,
    patternVersionId,
    evaluationId: typeof dto.evaluation_id === "string" ? dto.evaluation_id : undefined,
    sourceType,
    sourceId,
    sourceChecksum: typeof dto.source_checksum === "string" ? dto.source_checksum : sourceSnapshot?.checksum,
    sourceSnapshot,
    sourceSnapshots,
    compareId: typeof dto.compare_id === "string" ? dto.compare_id : typeof dto.comparison_id === "string" ? dto.comparison_id : undefined,
    comparisonChecksum: typeof dto.comparison_checksum === "string" ? dto.comparison_checksum : undefined,
    expectedComparisonChecksum: typeof dto.expected_comparison_checksum === "string" ? dto.expected_comparison_checksum : undefined,
    winnerGalleryId: typeof dto.winner_gallery_id === "string" ? dto.winner_gallery_id : undefined,
    receiptId: typeof dto.receipt_id === "string" ? dto.receipt_id : undefined,
    receiptLineage: dto.receipt_lineage && typeof dto.receipt_lineage === "object" && !Array.isArray(dto.receipt_lineage) ? dto.receipt_lineage : undefined,
    stage: typeof dto.stage === "string" ? dto.stage : sourceSnapshot?.stage,
    stageId: typeof dto.stage_id === "string" ? dto.stage_id : sourceSnapshot?.stageId,
    score: typeof dto.score === "number" ? dto.score : undefined,
    reason: dto.reason,
    tags: Array.isArray(dto.tags) ? dto.tags.filter((tag): tag is string => typeof tag === "string") : undefined,
    evaluator: typeof dto.evaluator === "string" ? dto.evaluator : typeof dto.evaluator_principal_id === "string" ? dto.evaluator_principal_id : undefined,
    evaluatorPrincipalId: typeof dto.evaluator_principal_id === "string" ? dto.evaluator_principal_id : typeof dto.evaluator === "string" ? dto.evaluator : undefined,
    idempotencyKey: typeof dto.idempotency_key === "string" ? dto.idempotency_key : undefined,
    requestDigest: typeof dto.request_digest === "string" ? dto.request_digest : undefined,
    immutable: dto.immutable === true ? true : undefined,
    createdAt: typeof dto.created_at === "string" ? dto.created_at : undefined,
    updatedAt: typeof dto.updated_at === "string" ? dto.updated_at : undefined,
  };
}

function safeAssetMediaUrl(value: string | undefined, kind: "content" | "thumbnail" | "poster" = "content"): string {
  if (!value) return "";
  try {
    const parsed = new URL(value, "http://studio.local");
    const suffix = kind === "content" ? "content" : kind;
    if (parsed.origin !== "http://studio.local" || !new RegExp(`^\\/api\\/v1\\/assets\\/ast_[A-Za-z0-9_-]+\\/${suffix}$`).test(parsed.pathname) || parsed.search || parsed.hash) return "";
    return parsed.pathname;
  } catch { return ""; }
}

function canonicalAssetContentUrl(assetId: string): string {
  return /^ast_[A-Za-z0-9_-]+$/.test(assetId) ? `/api/v1/assets/${assetId}/content` : "";
}

/** Backwards-compatible helper retained for tests and H3 output mapping. */
function safeAssetContentUrl(value: string | undefined): string {
  return safeAssetMediaUrl(value, "content");
}

function mapBatch(raw: BatchDto, input: CoreBatchInput, contexts: Map<string, { profile: string; names: Record<string, string>; itemIds: Record<string, string> }>, jobs: Map<string, { prompt: string; profile: string; seed: number; batchId?: string; itemId?: string }>): CoreBatchResult {
  const itemIds: Record<string, string> = {};
  const mapped = raw.items.map((item) => mapItem(item, input.profile, input.patternNames, raw.batch_id, jobs, itemIds));
  contexts.set(raw.batch_id, { profile: input.profile, names: input.patternNames, itemIds });
  return { batchId: raw.batch_id, jobs: mapped, itemIds };
}

function mapItem(item: BatchItemDto, profile: string, names: Record<string, string>, batchId: string, jobs: Map<string, { prompt: string; profile: string; seed: number; batchId?: string; itemId?: string }>, itemIds?: Record<string, string>): Job {
  const id = item.run_id ?? item.batch_item_id;
  const status: JobStatus = item.status === "ingested" ? "succeeded" : item.status === "draft" ? "queued" : item.status;
  const current = jobs.get(id);
  const prompt = current?.prompt ?? `${names[item.pattern_version_id] ?? "Pattern"} preview`;
  const source = item.source;
  const job: Job = { id, status, progress: status === "succeeded" ? 100 : status === "running" ? 50 : 0, prompt, profile: current?.profile ?? profile, seed: item.seed, createdAt: current?.seed === item.seed ? new Date().toISOString() : new Date().toISOString(), outputVersionId: item.output_version_id ?? (source?.source_type === "output_version" ? source.source_id : undefined), assetId: source?.source_type === "asset" ? source.source_id : undefined, patternVersionId: item.pattern_version_id, identityVersionId: item.identity_version_id, batchId, batchItemId: item.batch_item_id, parentJobId: source?.parent_run_id ?? undefined };
  jobs.set(id, { prompt, profile, seed: item.seed, batchId, itemId: item.batch_item_id });
  if (itemIds) itemIds[id] = item.batch_item_id;
  return job;
}

function mapTransportJob(raw: JobDto, context?: { prompt: string; profile: string; seed: number; batchId?: string; itemId?: string }): Job {
  const outputVersionId = raw.output_version_id ?? raw.output_version_ids?.[0];
  const assetId = raw.output_asset_id ?? raw.output_asset_ids?.[0];
  const generationSnapshot = mapImageGenerationSnapshot(raw.generation_snapshot);
  return {
    id: raw.job_id,
    status: raw.status,
    progress: Math.round(raw.progress <= 1 ? raw.progress * 100 : raw.progress),
    prompt: raw.prompt ?? context?.prompt ?? "Generation preview",
    promptIsPlaceholder: raw.prompt === undefined && context?.prompt === undefined,
    profile: raw.profile ?? context?.profile ?? "studio profile",
    seed: raw.seed ?? context?.seed,
    createdAt: raw.created_at,
    updatedAt: raw.updated_at,
    cancelRequested: raw.cancel_requested,
    outputVersionId,
    assetId,
    ...(generationSnapshot ? { generationSnapshot } : {}),
    output: assetId && raw.output_asset_urls?.[0] ? { assetRoute: safeAssetContentUrl(raw.output_asset_urls[0]), thumbnailRoute: safeAssetMediaUrl(raw.output_asset_thumbnail_urls?.[0], "thumbnail"), posterRoute: safeAssetMediaUrl(raw.output_asset_poster_urls?.[0], "poster"), width: 0, height: 0, label: raw.output_kind === "video" ? "Generated video" : "Generated output" } : undefined,
    patternVersionId: raw.pattern_version_id,
    identityVersionId: raw.identity_version_id,
    batchId: raw.batch_id ?? context?.batchId,
    batchItemId: raw.batch_item_id ?? context?.itemId,
    parentJobId: raw.parent_job_id ?? raw.source?.parent_run_id ?? undefined,
    purpose: raw.purpose === "image_generation" || raw.purpose === "body_repair" || raw.purpose === "image_tool" || raw.purpose === "h3_base" || raw.purpose === "h3_reference" || raw.purpose === "h3_production" ? raw.purpose : undefined,
    outputKind: raw.output_kind === "video" || raw.output_kind === "audio" || raw.output_kind === "image" ? raw.output_kind : undefined,
    errorCode: imageGenerationErrorCode(raw.error_code),
    h3ApplicationId: raw.h3_application_id ?? raw.source?.h3_application_id ?? undefined,
    h3RevisionId: raw.h3_revision_id ?? raw.source?.h3_revision_id ?? undefined,
    h3PlanId: raw.h3_plan_id ?? raw.source?.h3_plan_id ?? undefined,
  };
}

function toTransportDecision(decision: EvaluationInput["decision"] | TransportEvaluationDecision): TransportEvaluationDecision {
  if (decision === "Good" || decision === "Maybe" || decision === "Needs Revision" || decision === "Reject" || decision === "Favorite" || decision === "Winner") return decision;
  return decision === "good" ? "Good" : decision === "maybe" ? "Maybe" : decision === "needs_revision" ? "Needs Revision" : decision === "favorite" ? "Favorite" : decision === "winner" ? "Winner" : "Reject";
}

function fromTransportDecision(decision?: unknown): TransportEvaluationDecision | undefined {
  if (decision === "Good") return "Good";
  if (decision === "Maybe") return "Maybe";
  if (decision === "Needs Revision") return "Needs Revision";
  if (decision === "Reject") return "Reject";
  if (decision === "Favorite") return "Favorite";
  if (decision === "Winner") return "Winner";
  return undefined;
}

function internalDecisionFromTransport(decision?: unknown): EvaluationDecision | undefined {
  if (decision === "Good" || decision === "good") return "good";
  if (decision === "Maybe" || decision === "maybe") return "maybe";
  if (decision === "Needs Revision" || decision === "needs_revision" || decision === "needs revision") return "needs_revision";
  if (decision === "Reject" || decision === "reject") return "reject";
  if (decision === "Favorite" || decision === "favorite") return "favorite";
  if (decision === "Winner" || decision === "winner") return "winner";
  return undefined;
}

function coreApiError(status: number, _body: unknown): StudioApiError {
  const code = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 422 ? "invalid_request" : status === 409 ? "conflict" : "request_error";
  const message = code === "unauthorized" ? "Authentication is required to use the Studio." : code === "forbidden" ? "This Studio session does not have access to that resource." : code === "not_found" ? "The requested Studio resource was not found." : code === "invalid_request" ? "The Studio request could not be accepted." : code === "conflict" ? "The Studio resource changed; reload before continuing." : "The Studio request could not be completed.";
  return new StudioApiError(status, code, message);
}
