export type ImageTransformOutputFormat = "same" | "png" | "webp" | "jpeg";
export type ImageTransformMetadataPolicy = "preserve" | "drop";

export interface ImageTransformSpec {
  outputFormat: ImageTransformOutputFormat;
  resizePercent: number;
  quality: number;
  webpLossless: boolean;
  optimizeFileSize: boolean;
  metadataPolicy: ImageTransformMetadataPolicy;
  jpegBackground: string;
}

export const DEFAULT_IMAGE_TRANSFORM_SPEC: ImageTransformSpec = {
  outputFormat: "same",
  resizePercent: 100,
  quality: 90,
  webpLossless: false,
  optimizeFileSize: false,
  metadataPolicy: "preserve",
  jpegBackground: "#ffffff",
};

export interface ImageTransformSourceSnapshot {
  assetId: string;
  checksum: string;
  mimeType: "image/png" | "image/jpeg" | "image/webp";
  width?: number;
  height?: number;
  label?: string;
}

export interface ImageTransformPreparedRequest {
  schemaVersion: "1.0";
  purpose: "image_transform";
  executorKind: "local_media";
  outputKind: "image";
  inputAssetIds: string[];
  source: ImageTransformSourceSnapshot;
  spec: ImageTransformSpec;
  resolvedOutputFormat: "png" | "webp" | "jpeg";
  outputMimeType: "image/png" | "image/webp" | "image/jpeg";
  specDigest: string;
}

export interface ImageTransformCapability {
  schemaVersion: "1.0";
  previewAvailable: true;
  submitAvailable: true;
  executorKind: "local_media";
  supportedInputMimeTypes: Array<"image/png" | "image/jpeg" | "image/webp">;
  supportedOutputFormats: ImageTransformOutputFormat[];
  minResizePercent: number;
  maxResizePercent: number;
  metadataPolicies: ImageTransformMetadataPolicy[];
}

export interface ImageTransformPreview {
  capability: ImageTransformCapability;
  request: ImageTransformPreparedRequest;
  warnings: string[];
}

export interface ImageTransformSubmission {
  runId: string;
  status: "draft" | "queued" | "claimed" | "running" | "output_pending" | "succeeded" | "failed" | "cancelled" | "quarantined";
  requestDigest: string;
  sourceAssetId: string;
  specDigest: string;
}

export interface ImageTransformApiClient {
  capability(): Promise<ImageTransformCapability>;
  preview(sourceAssetId: string, spec?: ImageTransformSpec): Promise<ImageTransformPreview>;
  submit(sourceAssetId: string, spec: ImageTransformSpec | undefined, idempotencyKey: string): Promise<ImageTransformSubmission>;
}
