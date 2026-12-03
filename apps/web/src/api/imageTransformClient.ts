import type { AuthTransport } from "./auth";
import { StudioApiError } from "./client";
import {
  DEFAULT_IMAGE_TRANSFORM_SPEC,
} from "./imageTransformTypes";
import type {
  ImageTransformApiClient,
  ImageTransformCapability,
  ImageTransformMetadataPolicy,
  ImageTransformOutputFormat,
  ImageTransformPreparedRequest,
  ImageTransformPreview,
  ImageTransformSourceSnapshot,
  ImageTransformSpec,
  ImageTransformSubmission,
} from "./imageTransformTypes";

export interface ImageTransformApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

type Json = Record<string, unknown>;
const record = (value: unknown): Json => value && typeof value === "object" && !Array.isArray(value) ? value as Json : {};
const strings = (value: unknown): string[] => Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
const numberValue = (value: unknown, fallback: number): number => typeof value === "number" && Number.isFinite(value) ? value : fallback;
const outputFormats = new Set<ImageTransformOutputFormat>(["same", "png", "webp", "jpeg"]);
const metadataPolicies = new Set<ImageTransformMetadataPolicy>(["preserve", "drop"]);
const imageMimeTypes = new Set(["image/png", "image/jpeg", "image/webp"] as const);

function parseSpec(value: unknown): ImageTransformSpec {
  const source = record(value);
  const outputFormat = typeof source.output_format === "string" && outputFormats.has(source.output_format as ImageTransformOutputFormat)
    ? source.output_format as ImageTransformOutputFormat
    : DEFAULT_IMAGE_TRANSFORM_SPEC.outputFormat;
  const metadataPolicy = typeof source.metadata_policy === "string" && metadataPolicies.has(source.metadata_policy as ImageTransformMetadataPolicy)
    ? source.metadata_policy as ImageTransformMetadataPolicy
    : DEFAULT_IMAGE_TRANSFORM_SPEC.metadataPolicy;
  return {
    outputFormat,
    resizePercent: numberValue(source.resize_percent, 100),
    quality: numberValue(source.quality, 90),
    webpLossless: source.webp_lossless === true,
    optimizeFileSize: source.optimize_file_size === true,
    metadataPolicy,
    jpegBackground: typeof source.jpeg_background === "string" ? source.jpeg_background : "#ffffff",
  };
}

function parseSource(value: unknown): ImageTransformSourceSnapshot {
  const source = record(value);
  if (
    typeof source.asset_id !== "string"
    || typeof source.checksum !== "string"
    || typeof source.mime_type !== "string"
    || !imageMimeTypes.has(source.mime_type as "image/png" | "image/jpeg" | "image/webp")
  ) {
    throw new Error("invalid image transform source");
  }
  return {
    assetId: source.asset_id,
    checksum: source.checksum,
    mimeType: source.mime_type as ImageTransformSourceSnapshot["mimeType"],
    width: typeof source.width === "number" ? source.width : undefined,
    height: typeof source.height === "number" ? source.height : undefined,
    label: typeof source.label === "string" ? source.label : undefined,
  };
}

function parseCapability(value: unknown): ImageTransformCapability {
  const source = record(value);
  if (
    source.schema_version !== "1.0"
    || source.preview_available !== true
    || source.submit_available !== true
    || source.executor_kind !== "local_media"
  ) {
    throw new Error("invalid image transform capability");
  }
  return {
    schemaVersion: "1.0",
    previewAvailable: true,
    submitAvailable: true,
    executorKind: "local_media",
    supportedInputMimeTypes: strings(source.supported_input_mime_types).filter((item): item is "image/png" | "image/jpeg" | "image/webp" => imageMimeTypes.has(item as "image/png" | "image/jpeg" | "image/webp")),
    supportedOutputFormats: strings(source.supported_output_formats).filter((item): item is ImageTransformOutputFormat => outputFormats.has(item as ImageTransformOutputFormat)),
    minResizePercent: numberValue(source.min_resize_percent, 10),
    maxResizePercent: numberValue(source.max_resize_percent, 100),
    metadataPolicies: strings(source.metadata_policies).filter((item): item is ImageTransformMetadataPolicy => metadataPolicies.has(item as ImageTransformMetadataPolicy)),
  };
}

function parsePrepared(value: unknown): ImageTransformPreparedRequest {
  const source = record(value);
  if (
    source.schema_version !== "1.0"
    || source.purpose !== "image_transform"
    || source.executor_kind !== "local_media"
    || source.output_kind !== "image"
    || typeof source.spec_digest !== "string"
    || !Array.isArray(source.input_asset_ids)
  ) {
    throw new Error("invalid image transform prepared request");
  }
  const resolved = source.resolved_output_format;
  const mime = source.output_mime_type;
  if (!["png", "webp", "jpeg"].includes(String(resolved)) || !imageMimeTypes.has(mime as "image/png" | "image/jpeg" | "image/webp")) {
    throw new Error("invalid image transform output contract");
  }
  return {
    schemaVersion: "1.0",
    purpose: "image_transform",
    executorKind: "local_media",
    outputKind: "image",
    inputAssetIds: strings(source.input_asset_ids),
    source: parseSource(source.source),
    spec: parseSpec(source.spec),
    resolvedOutputFormat: resolved as "png" | "webp" | "jpeg",
    outputMimeType: mime as "image/png" | "image/webp" | "image/jpeg",
    specDigest: source.spec_digest,
  };
}


function parseSubmission(value: unknown): ImageTransformSubmission {
  const source = record(value);
  const status = source.status;
  const allowed = new Set(["draft", "queued", "claimed", "running", "output_pending", "succeeded", "failed", "cancelled", "quarantined"]);
  if (
    typeof source.run_id !== "string"
    || typeof status !== "string"
    || !allowed.has(status)
    || typeof source.request_digest !== "string"
    || typeof source.source_asset_id !== "string"
    || typeof source.spec_digest !== "string"
  ) {
    throw new Error("invalid image transform submission");
  }
  return {
    runId: source.run_id,
    status: status as ImageTransformSubmission["status"],
    requestDigest: source.request_digest,
    sourceAssetId: source.source_asset_id,
    specDigest: source.spec_digest,
  };
}

function snakeSpec(spec: ImageTransformSpec): Json {
  return {
    output_format: spec.outputFormat,
    resize_percent: spec.resizePercent,
    quality: spec.quality,
    webp_lossless: spec.webpLossless,
    optimize_file_size: spec.optimizeFileSize,
    metadata_policy: spec.metadataPolicy,
    jpeg_background: spec.jpegBackground,
  };
}

export function createHttpImageTransformApiClient(options: ImageTransformApiClientOptions = {}): ImageTransformApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function request(path: string, init: RequestInit = {}): Promise<unknown> {
    const headers = new Headers({ Accept: "application/json", ...(init.body ? { "Content-Type": "application/json" } : {}) });
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, {
      ...init,
      headers,
      credentials: "same-origin",
    });
    if (!response.ok) {
      let detail = "Image transform request failed";
      try {
        const body = record(await response.json());
        if (typeof body.detail === "string") detail = body.detail;
      } catch { /* response body is optional */ }
      throw new StudioApiError(
        response.status,
        response.status === 401 ? "unauthorized" : "request_error",
        detail,
        response.status >= 500,
      );
    }
    try {
      return await response.json();
    } catch {
      throw new StudioApiError(response.status, "request_error", "Image transform returned an invalid response", false);
    }
  }

  return {
    capability: async () => parseCapability(await request("/api/v1/image-transforms/capability")),
    preview: async (sourceAssetId, spec = DEFAULT_IMAGE_TRANSFORM_SPEC) => {
      const value = record(await request("/api/v1/image-transforms/preview", {
        method: "POST",
        body: JSON.stringify({
          source_asset_id: sourceAssetId,
          spec: snakeSpec(spec),
        }),
      }));
      return {
        capability: parseCapability(value.capability),
        request: parsePrepared(value.request),
        warnings: strings(value.warnings),
      } satisfies ImageTransformPreview;
    },
    submit: async (sourceAssetId, spec = DEFAULT_IMAGE_TRANSFORM_SPEC, idempotencyKey) =>
      parseSubmission(await request("/api/v1/image-transforms", {
        method: "POST",
        body: JSON.stringify({
          source_asset_id: sourceAssetId,
          spec: snakeSpec(spec),
          idempotency_key: idempotencyKey,
        }),
      })),
  };
}
