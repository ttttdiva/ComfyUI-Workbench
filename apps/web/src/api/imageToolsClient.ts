import type { AuthTransport } from "./auth";

export type ImageToolOperation =
  | "mosaic"
  | "blur"
  | "blackout"
  | "restore_parent"
  | "crop"
  | "rotate"
  | "flip"
  | "resize"
  | "background_remove"
  | "adjust"
  | "auto_color"
  | "denoise"
  | "deblur"
  | "jpeg_artifact"
  | "upscale"
  | "convert"
  | "metadata_strip"
  | "watermark_text"
  | "watermark_image"
  | "focus_composite";
// 領域認識も既存Image Tools Runとして保持する。

export type ImageToolBatchOperation = Exclude<ImageToolOperation, "mosaic" | "blur" | "blackout" | "restore_parent" | "focus_composite" | "semantic_mask">;

/** Focus Inpaint settings; the source is never modified. */
export interface FocusInpaintSettings {
  /** Context around the selection, as a fraction of the selection size. */
  contextMargin: number;
  /** Generation size for the enlarged crop, in megapixels. */
  targetMegapixels: number;
  /** Optional multiplier of the expanded crop dimensions. */
  scaleFactor?: number;
  /** Optional inpaint denoise; omitted preserves the provider default. */
  strength?: number;
  /** Grow the selection before cropping/compositing, in source pixels. */
  maskExpand: number;
  /** Soft composite edge, in source pixels. */
  feather: number;
}

export const DEFAULT_FOCUS_INPAINT_SETTINGS: FocusInpaintSettings = { contextMargin: 0.25, targetMegapixels: 1, maskExpand: 8, feather: 12 };

export interface FocusInpaintPrepareInput extends ImageToolSource {
  maskAssetId: string;
  contextMargin: number;
  targetMegapixels: number;
  scaleFactor?: number;
  maskExpand: number;
}

export interface FocusInpaintPreparation {
  sourceType: "asset" | "output_version";
  sourceId: string;
  sourceAssetId: string;
  sourceChecksum: string;
  maskAssetId: string;
  box: { x: number; y: number; width: number; height: number };
  targetWidth: number;
  targetHeight: number;
  cropAsset: { assetId: string; checksum: string; width: number; height: number };
  cropMaskAsset: { assetId: string; checksum: string; width: number; height: number };
}

export type ImageToolSource = {
  sourceType: "asset" | "output_version";
  sourceId: string;
};

export interface ImageToolMetadata {
  sourceType: "asset" | "output_version";
  sourceId: string;
  assetId: string;
  checksum: string;
  parentAvailable: boolean;
  /** Exact lineage parent (image-tool derived outputs) for Before/After. */
  parent?: { outputVersionId: string; assetId: string; checksum: string };
  metadata: Record<string, unknown>;
}

export interface ImageToolProfile {
  profileId: string;
  operation: string;
  label: string;
  available: boolean;
  verification: string;
  builtin: boolean;
}

export interface ImageToolFont {
  fontId: string;
  label: string;
  available: boolean;
  japanese: boolean;
}

export interface ImageToolCapabilities {
  operations: Record<string, ImageToolProfile[]>;
  externalProfilesConfigured: boolean;
  /** Server-owned text overlay faces; file paths never reach the browser. */
  fonts: ImageToolFont[];
  /** Export formats that can keep the safe generation-metadata projection. */
  metadataPreservingFormats: string[];
}

export interface ImageToolRunInput extends ImageToolSource {
  operation: ImageToolOperation | "semantic_mask" | "sdpose_extract";
  sourceChecksum?: string;
  parameters?: Record<string, unknown>;
  maskAssetId?: string;
  overlayAssetId?: string;
  idempotencyKey: string;
}

export interface ImageToolRun {
  runId: string;
  status: string;
  purpose: "image_tool";
  outputKind: "image";
}

export interface ImageToolMask {
  assetId: string;
  checksum: string;
  mimeType: "image/png";
  width: number;
  height: number;
}

export interface ImageToolBatchPreview {
  count: number;
  operation: ImageToolOperation;
  executionAvailable: boolean;
  message: string;
}

export interface ImageToolBatchItem {
  index: number;
  runId: string;
  status: string;
  sourceType?: "asset" | "output_version";
  sourceId?: string;
  operation?: ImageToolOperation;
  outputVersionId?: string;
  outputAssetIds: string[];
}

export interface ImageToolBatch {
  batchId: string;
  status: string;
  total: number;
  counts: Record<string, number>;
  items: ImageToolBatchItem[];
}

export interface AutoCensorPreset {
  id: string;
  name: string;
  schemaVersion: number;
  available?: boolean;
  reason?: string;
}

export interface AutoCensorStatus {
  available: boolean;
  reason: string;
  presets: AutoCensorPreset[];
}

export interface ImageToolBatchCreateInput {
  sources: ImageToolSource[];
  operation: ImageToolBatchOperation;
  parameters?: Record<string, unknown>;
  overlayAssetId?: string;
  idempotencyKey: string;
}

export type ImageToolPreviewInput = Omit<ImageToolRunInput, "idempotencyKey" | "operation"> & {
  operation: Exclude<ImageToolOperation, "restore_parent">;
  maxEdge?: number;
};

export interface ImageToolPreview {
  blob: Blob;
  outputWidth?: number;
  outputHeight?: number;
}

export interface ImageToolRunResult {
  runId: string;
  status: string;
  outputAssetIds: string[];
  outputAssetUrls: string[];
  outputVersionIds: string[];
}

export interface DatasetHandoffSource extends ImageToolSource {
  label?: string;
}

export interface DatasetHandoffInput {
  sources: DatasetHandoffSource[];
  includeGenerationMetadata: boolean;
  idempotencyKey: string;
}

export interface DatasetHandoffResult {
  handoffId: string;
  bundleName: string;
  itemCount: number;
  byteSize: number;
}

export interface ImageToolsApiClient {
  inspect(source: ImageToolSource): Promise<ImageToolMetadata>;
  capabilities(): Promise<ImageToolCapabilities>;
  createRun(input: ImageToolRunInput): Promise<ImageToolRun>;
  /** Ephemeral builtin preview; nothing is persisted and AI profiles are refused. */
  preview?(input: ImageToolPreviewInput): Promise<ImageToolPreview>;
  /** Terminal state and canonical outputs of an Image Tool Run. */
  getRun?(runId: string): Promise<ImageToolRunResult>;
  /** Send to LoRA Dataset: server-owned outbox availability (no paths). */
  datasetHandoffCapabilities?(): Promise<{ outboxConfigured: boolean; maxItems: number }>;
  createDatasetHandoff?(input: DatasetHandoffInput): Promise<DatasetHandoffResult>;
  downloadDatasetHandoff?(input: DatasetHandoffInput): Promise<{ blob: Blob; fileName: string }>;
  uploadMask(blob: Blob): Promise<ImageToolMask>;
  /** Crop + enlarge the masked region into new input Assets for Focus Inpaint. */
  prepareFocusInpaint?(input: FocusInpaintPrepareInput): Promise<FocusInpaintPreparation>;
  /** Optional Manual Image Censor (71) probe; missing engine still resolves. */
  autoCensorStatus?(): Promise<AutoCensorStatus>;
  /** Optional detection mask PNG from 71; apply via existing mask upload + mosaic/blur/blackout. */
  autoCensorMask?(source: ImageToolSource, presetId: string): Promise<Blob>;
  previewBatch(sources: ImageToolSource[], operation: ImageToolOperation): Promise<ImageToolBatchPreview>;
  createBatch(input: ImageToolBatchCreateInput): Promise<ImageToolBatch>;
  getBatch(batchId: string): Promise<ImageToolBatch>;
  cancelBatch(batchId: string): Promise<ImageToolBatch>;
  retryBatchItem(batchId: string, runId: string): Promise<ImageToolBatch>;
}

export interface ImageToolsClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

function sourcePath(source: ImageToolSource): string {
  return `${source.sourceType}/${encodeURIComponent(source.sourceId)}`;
}

function handoffBody(input: DatasetHandoffInput) {
  return {
    sources: input.sources.map((source) => ({
      source_type: source.sourceType,
      source_id: source.sourceId,
      ...(source.label ? { label: source.label.slice(0, 200) } : {}),
    })),
    include_generation_metadata: input.includeGenerationMetadata,
    idempotency_key: input.idempotencyKey,
  };
}

function mapBatch(raw: {
  batch_id: string;
  status: string;
  total: number;
  counts: Record<string, number>;
  items: Array<{
    index: number;
    run_id: string;
    status: string;
    source_type?: "asset" | "output_version";
    source_id?: string;
    operation?: ImageToolOperation;
    output_version_id?: string;
    output_asset_ids?: string[];
  }>;
}): ImageToolBatch {
  return {
    batchId: raw.batch_id,
    status: raw.status,
    total: raw.total,
    counts: raw.counts,
    items: raw.items.map((item) => ({
      index: item.index,
      runId: item.run_id,
      status: item.status,
      sourceType: item.source_type,
      sourceId: item.source_id,
      operation: item.operation,
      outputVersionId: item.output_version_id,
      outputAssetIds: item.output_asset_ids ?? [],
    })),
  };
}

export function createHttpImageToolsApiClient(options: ImageToolsClientOptions = {}): ImageToolsApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function send(path: string, init: RequestInit | undefined, accept: string): Promise<Response> {
    const headers = new Headers(init?.headers);
    const token = options.getToken?.();
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", accept);
    if (init?.body && !(init.body instanceof Blob)) headers.set("Content-Type", "application/json");
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let detail = "";
      try {
        const body = await response.json() as { error?: { message?: unknown }; detail?: unknown };
        const message = body.error?.message ?? body.detail;
        if (typeof message === "string" && message && message !== "request rejected") detail = `: ${message}`;
      } catch {
        // Non-JSON error bodies keep the status-only message.
      }
      throw new Error(`Image Tools request failed (${response.status})${detail}`);
    }
    return response;
  }

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    return (await (await send(path, init, "application/json")).json()) as T;
  }

  return {
    async inspect(source) {
      const raw = await request<{
        source_type: "asset" | "output_version";
        source_id: string;
        asset_id: string;
        checksum: string;
        parent_available: boolean;
        parent?: { output_version_id: string; asset_id: string; checksum: string };
        metadata: ImageToolMetadata["metadata"];
      }>(`/api/v1/image-tools/metadata/${sourcePath(source)}`);
      return {
        sourceType: raw.source_type,
        sourceId: raw.source_id,
        assetId: raw.asset_id,
        checksum: raw.checksum,
        parentAvailable: raw.parent_available,
        ...(raw.parent ? { parent: { outputVersionId: raw.parent.output_version_id, assetId: raw.parent.asset_id, checksum: raw.parent.checksum } } : {}),
        metadata: raw.metadata,
      };
    },
    async capabilities() {
      const raw = await request<{
        operations: Record<string, Array<{ profile_id: string; operation: string; label: string; available: boolean; verification: string; builtin: boolean }>>;
        external_profiles_configured: boolean;
        fonts?: Array<{ font_id: string; label: string; available: boolean; japanese?: boolean }>;
        metadata_preserving_formats?: string[];
      }>("/api/v1/image-tools/capabilities");
      return {
        operations: Object.fromEntries(Object.entries(raw.operations).map(([operation, profiles]) => [
          operation,
          profiles.map((profile) => ({
            profileId: profile.profile_id,
            operation: profile.operation,
            label: profile.label,
            available: profile.available,
            verification: profile.verification,
            builtin: profile.builtin,
          })),
        ])),
        externalProfilesConfigured: raw.external_profiles_configured,
        fonts: (raw.fonts ?? []).map((font) => ({ fontId: font.font_id, label: font.label, available: font.available, japanese: font.japanese === true })),
        metadataPreservingFormats: raw.metadata_preserving_formats ?? [],
      };
    },
    async preview(input) {
      const response = await send("/api/v1/image-tools/preview", {
        method: "POST",
        body: JSON.stringify({
          source_type: input.sourceType,
          source_id: input.sourceId,
          operation: input.operation,
          parameters: input.parameters ?? {},
          ...(input.maskAssetId ? { mask_asset_id: input.maskAssetId } : {}),
          ...(input.overlayAssetId ? { overlay_asset_id: input.overlayAssetId } : {}),
          ...(input.maxEdge ? { max_edge: input.maxEdge } : {}),
        }),
      }, "image/png");
      const width = Number(response.headers.get("x-image-tool-output-width"));
      const height = Number(response.headers.get("x-image-tool-output-height"));
      return {
        blob: await response.blob(),
        ...(Number.isInteger(width) && width > 0 ? { outputWidth: width } : {}),
        ...(Number.isInteger(height) && height > 0 ? { outputHeight: height } : {}),
      };
    },
    async datasetHandoffCapabilities() {
      const raw = await request<{ outbox_configured: boolean; max_items: number }>("/api/v1/dataset-handoffs/capabilities");
      return { outboxConfigured: raw.outbox_configured, maxItems: raw.max_items };
    },
    async createDatasetHandoff(input) {
      const raw = await request<{ handoff_id: string; bundle_name: string; item_count: number; byte_size: number }>("/api/v1/dataset-handoffs", {
        method: "POST",
        body: JSON.stringify(handoffBody(input)),
      });
      return { handoffId: raw.handoff_id, bundleName: raw.bundle_name, itemCount: raw.item_count, byteSize: raw.byte_size };
    },
    async downloadDatasetHandoff(input) {
      const response = await send("/api/v1/dataset-handoffs/bundle", { method: "POST", body: JSON.stringify(handoffBody(input)) }, "application/zip");
      const match = /filename="(dsh_[A-Za-z0-9_-]+\.zip)"/.exec(response.headers.get("content-disposition") ?? "");
      return { blob: await response.blob(), fileName: match?.[1] ?? "dataset-handoff.zip" };
    },
    async getRun(runId) {
      const raw = await request<{
        run_id?: string;
        id?: string;
        status: string;
        output_asset_ids?: string[];
        output_asset_urls?: string[];
        output_version_ids?: string[];
      }>(`/api/v1/jobs/${encodeURIComponent(runId)}`);
      return {
        runId: raw.run_id ?? raw.id ?? runId,
        status: raw.status,
        outputAssetIds: raw.output_asset_ids ?? [],
        outputAssetUrls: (raw.output_asset_urls ?? []).filter((url) => /^\/api\/v1\/assets\/ast_[A-Za-z0-9_-]+\/content$/.test(url)),
        outputVersionIds: raw.output_version_ids ?? [],
      };
    },
    async createRun(input) {
      const raw = await request<{ run_id: string; status: string; purpose: "image_tool"; output_kind: "image" }>("/api/v1/image-tools/runs", {
        method: "POST",
        body: JSON.stringify({
          source_type: input.sourceType,
          source_id: input.sourceId,
          operation: input.operation,
          parameters: input.parameters ?? {},
          mask_asset_id: input.maskAssetId,
          overlay_asset_id: input.overlayAssetId,
          idempotency_key: input.idempotencyKey,
          source_checksum: input.sourceChecksum,
        }),
      });
      return { runId: raw.run_id, status: raw.status, purpose: raw.purpose, outputKind: raw.output_kind };
    },
    async uploadMask(blob) {
      const raw = await request<{ asset_id: string; checksum: string; mime_type: "image/png"; width: number; height: number }>("/api/v1/image-tools/masks", {
        method: "POST",
        headers: { "Content-Type": blob.type || "image/png" },
        body: blob,
      });
      return { assetId: raw.asset_id, checksum: raw.checksum, mimeType: raw.mime_type, width: raw.width, height: raw.height };
    },
    async autoCensorStatus() {
      const raw = await request<{ available: boolean; reason: string; presets?: Array<{ id: string; name: string; schema_version: number; available?: boolean; reason?: string }> }>("/api/v1/image-tools/auto-censor");
      return {
        available: raw.available === true,
        reason: typeof raw.reason === "string" ? raw.reason : "engine_unavailable",
        presets: (raw.presets ?? []).map((preset) => ({
          id: preset.id,
          name: preset.name,
          schemaVersion: preset.schema_version,
          available: preset.available !== false,
          reason: typeof preset.reason === "string" ? preset.reason : "ok",
        })),
      };
    },
    async autoCensorMask(source, presetId) {
      const response = await send("/api/v1/image-tools/auto-censor", {
        method: "POST",
        body: JSON.stringify({
          source_type: source.sourceType,
          source_id: source.sourceId,
          preset_id: presetId,
        }),
      }, "image/png");
      return response.blob();
    },
    async prepareFocusInpaint(input) {
      type RawAsset = { asset_id: string; checksum: string; width: number; height: number };
      const raw = await request<{ source_type: "asset" | "output_version"; source_id: string; source_asset_id: string; source_checksum: string; mask_asset_id: string; box: { x: number; y: number; width: number; height: number }; target_width: number; target_height: number; crop_asset: RawAsset; crop_mask_asset: RawAsset }>("/api/v1/image-tools/focus-inpaint/prepare", {
        method: "POST",
        body: JSON.stringify({ source_type: input.sourceType, source_id: input.sourceId, mask_asset_id: input.maskAssetId, context_margin: input.contextMargin, target_megapixels: input.targetMegapixels, scale_factor: input.scaleFactor, mask_expand: input.maskExpand }),
      });
      const asset = (value: RawAsset) => ({ assetId: value.asset_id, checksum: value.checksum, width: value.width, height: value.height });
      return { sourceType: raw.source_type, sourceId: raw.source_id, sourceAssetId: raw.source_asset_id, sourceChecksum: raw.source_checksum, maskAssetId: raw.mask_asset_id, box: { ...raw.box }, targetWidth: raw.target_width, targetHeight: raw.target_height, cropAsset: asset(raw.crop_asset), cropMaskAsset: asset(raw.crop_mask_asset) };
    },
    async previewBatch(sources, operation) {
      const raw = await request<{ count: number; operation: ImageToolOperation; execution_available: boolean; message: string }>("/api/v1/image-tools/batch/preview", {
        method: "POST",
        body: JSON.stringify({
          operation,
          sources: sources.map((source) => ({ source_type: source.sourceType, source_id: source.sourceId })),
        }),
      });
      return { count: raw.count, operation: raw.operation, executionAvailable: raw.execution_available, message: raw.message };
    },
    async createBatch(input) {
      const raw = await request<Parameters<typeof mapBatch>[0]>("/api/v1/image-tools/batches", {
        method: "POST",
        body: JSON.stringify({
          sources: input.sources.map((source) => ({ source_type: source.sourceType, source_id: source.sourceId })),
          operation: input.operation,
          parameters: input.parameters ?? {},
          overlay_asset_id: input.overlayAssetId,
          idempotency_key: input.idempotencyKey,
        }),
      });
      return mapBatch(raw);
    },
    async getBatch(batchId) {
      return mapBatch(await request<Parameters<typeof mapBatch>[0]>(`/api/v1/image-tools/batches/${encodeURIComponent(batchId)}`));
    },
    async cancelBatch(batchId) {
      return mapBatch(await request<Parameters<typeof mapBatch>[0]>(`/api/v1/image-tools/batches/${encodeURIComponent(batchId)}/cancel`, { method: "POST" }));
    },
    async retryBatchItem(batchId, runId) {
      return mapBatch(await request<Parameters<typeof mapBatch>[0]>(`/api/v1/image-tools/batches/${encodeURIComponent(batchId)}/items/${encodeURIComponent(runId)}/retry`, { method: "POST" }));
    },
  };
}

export function createFakeImageToolsApiClient(): ImageToolsApiClient {
  const batches = new Map<string, ImageToolBatch>();
  return {
    async inspect(source) {
      return {
        sourceType: source.sourceType,
        sourceId: source.sourceId,
        assetId: source.sourceType === "asset" ? source.sourceId : "ast_sim_image_tool",
        checksum: "a".repeat(64),
        parentAvailable: source.sourceType === "output_version",
        ...(source.sourceType === "output_version" ? { parent: { outputVersionId: "outv_sim_parent", assetId: "ast_sim_parent", checksum: "e".repeat(64) } } : {}),
        metadata: { format: "PNG", width: 1024, height: 1024, source_format: "simulation" },
      };
    },
    async capabilities() {
      return {
        operations: {
          background_remove: [{ profileId: "solid_color", operation: "background_remove", label: "Solid / corner color (non-AI)", available: true, verification: "builtin", builtin: true }],
          upscale: [{ profileId: "local_lanczos", operation: "upscale", label: "Lanczos resample (non-AI)", available: true, verification: "builtin", builtin: true }],
          denoise: [{ profileId: "local_median", operation: "denoise", label: "Median filter (non-AI)", available: true, verification: "builtin", builtin: true }],
          deblur: [{ profileId: "local_unsharp", operation: "deblur", label: "Unsharp mask (non-AI)", available: true, verification: "builtin", builtin: true }],
        },
        externalProfilesConfigured: false,
        fonts: [{ fontId: "default", label: "Default sans (built-in)", available: true, japanese: false }],
        metadataPreservingFormats: ["jpeg", "png", "webp"],
      };
    },
    async createRun(input) {
      return { runId: `run_sim_image_tool_${input.operation}`, status: "queued", purpose: "image_tool", outputKind: "image" };
    },
    async uploadMask() {
      return { assetId: "ast_sim_mask_image_tool", checksum: "b".repeat(64), mimeType: "image/png", width: 1024, height: 1024 };
    },
    async autoCensorStatus() {
      return { available: false, reason: "engine_unavailable", presets: [] };
    },
    async autoCensorMask() {
      return new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" });
    },
    async prepareFocusInpaint(input) {
      return { sourceType: input.sourceType, sourceId: input.sourceId, sourceAssetId: input.sourceType === "asset" ? input.sourceId : "ast_sim_focus_source", sourceChecksum: "a".repeat(64), maskAssetId: input.maskAssetId, box: { x: 256, y: 192, width: 256, height: 256 }, targetWidth: 1024, targetHeight: 1024, cropAsset: { assetId: "ast_sim_focus_crop", checksum: "c".repeat(64), width: 1024, height: 1024 }, cropMaskAsset: { assetId: "ast_sim_focus_crop_mask", checksum: "d".repeat(64), width: 1024, height: 1024 } };
    },
    async previewBatch(sources, operation) {
      return {
        count: sources.length,
        operation,
        executionAvailable: true,
        message: "Phase 2 batch execution is available.",
      };
    },
    async createBatch(input) {
      const batchId = `itb_sim_${batches.size + 1}`;
      const batch: ImageToolBatch = {
        batchId,
        status: "queued",
        total: input.sources.length,
        counts: { queued: input.sources.length, running: 0, succeeded: 0, failed: 0, cancelled: 0, quarantined: 0 },
        items: input.sources.map((source, index) => ({
          index,
          runId: `run_sim_batch_${index}`,
          status: "queued",
          sourceType: source.sourceType,
          sourceId: source.sourceId,
          operation: input.operation,
          outputAssetIds: [],
        })),
      };
      batches.set(batchId, batch);
      return batch;
    },
    async getBatch(batchId) {
      const batch = batches.get(batchId);
      if (!batch) throw new Error("Image Tool batch not found");
      return batch;
    },
    async cancelBatch(batchId) {
      const batch = batches.get(batchId);
      if (!batch) throw new Error("Image Tool batch not found");
      const cancelled = {
        ...batch,
        status: "completed",
        counts: { ...batch.counts, queued: 0, cancelled: batch.total },
        items: batch.items.map((item) => ({ ...item, status: "cancelled" })),
      };
      batches.set(batchId, cancelled);
      return cancelled;
    },
    async retryBatchItem(batchId, runId) {
      const batch = batches.get(batchId);
      if (!batch) throw new Error("Image Tool batch not found");
      const items = batch.items.map((item) => item.runId === runId ? { ...item, status: "queued" } : item);
      const retried = {
        ...batch,
        status: "running",
        counts: items.reduce<Record<string, number>>((counts, item) => ({ ...counts, [item.status]: (counts[item.status] ?? 0) + 1 }), { queued: 0, running: 0, succeeded: 0, failed: 0, cancelled: 0, quarantined: 0 }),
        items,
      };
      batches.set(batchId, retried);
      return retried;
    },
    async preview() {
      return { blob: new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" }), outputWidth: 1024, outputHeight: 1024 };
    },
    async datasetHandoffCapabilities() {
      return { outboxConfigured: true, maxItems: 200 };
    },
    async createDatasetHandoff(input) {
      return { handoffId: "dsh_simulation_handoff", bundleName: "dsh_simulation_handoff.zip", itemCount: input.sources.length, byteSize: 1024 * input.sources.length };
    },
    async downloadDatasetHandoff() {
      return { blob: new Blob(["PK"], { type: "application/zip" }), fileName: "dsh_simulation_handoff.zip" };
    },
    async getRun(runId) {
      return { runId, status: "succeeded", outputAssetIds: ["ast_sim_image_tool_output"], outputAssetUrls: ["/api/v1/assets/ast_sim_image_tool_output/content"], outputVersionIds: ["outv_sim_image_tool_output"] };
    },
  };
}
