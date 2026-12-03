/**
 * Stable UI-facing API contracts. The adapter deliberately owns transport details
 * so this file can be replaced by generated OpenAPI types without changing views.
 */
import type { ImageGenerationSemantics, ImageSaveSettings } from "./imageGenerationTypes";

export type CapabilityKind = "image" | "video" | "reference" | "batch";

export type JobStatus =
  | "draft"
  | "queued"
  | "claimed"
  | "running"
  | "output_pending"
  | "succeeded"
  | "cancelled"
  | "failed"
  | "quarantined";

/** Bounded server-owned failure reasons for terminal image Runs. Raw provider
 * errors never cross this UI contract. */
export type ImageGenerationErrorCode = "generation_failed" | "auto_mosaic_detection_failed" | "auto_mosaic_apply_failed" | "comfy_progress_timeout" | "comfy_poll_attempt_limit";

export function imageGenerationErrorMessage(code?: ImageGenerationErrorCode): string | undefined {
  if (code === "generation_failed") return "Image generation failed. Retry the Run.";
  if (code === "auto_mosaic_detection_failed") return "Automatic mosaic detection failed. The result was not saved.";
  if (code === "auto_mosaic_apply_failed") return "Automatic mosaic could not be applied. The image was not saved.";
  if (code === "comfy_progress_timeout" || code === "comfy_poll_attempt_limit") return "Generation status timed out.";
  return undefined;
}

export function imageGenerationErrorCode(value: unknown): ImageGenerationErrorCode | undefined {
  return value === "generation_failed" || value === "auto_mosaic_detection_failed" || value === "auto_mosaic_apply_failed" || value === "comfy_progress_timeout" || value === "comfy_poll_attempt_limit"
    ? value
    : undefined;
}

export interface HealthResponse {
  ok: boolean;
  service: string;
  version: string;
  checkedAt: string;
}

export type ComfyCapabilityStatus = "available" | "starting" | "unreachable" | "unavailable";
export type ComfyCapabilityReasonCode = "ready" | "starting" | "unreachable" | "not_configured" | "invalid_response" | "unavailable";
export type ComfyCapabilityAction = "retry" | "open_launcher";

export interface ComfyDependencyState {
  status: ComfyCapabilityStatus;
  retryable: boolean;
  reasonCode: ComfyCapabilityReasonCode;
  action?: ComfyCapabilityAction;
}

export interface Capability {
  key: CapabilityKind;
  label: string;
  enabled: boolean;
  /** Runtime evidence is deliberately explicit; only verified evidence is ready. */
  verification: "verified" | "fake" | "unverified" | "blocked";
  note?: string;
  dependency?: "comfyui";
  dependencyState?: ComfyDependencyState;
}

export interface CapabilitiesResponse {
  capabilities: Capability[];
  refreshedAt: string;
  comfyui?: ComfyDependencyState;
}

export interface CreateJobRequest {
  prompt: string;
  profile: string;
  seed: number | null;
  /** Kept as a semantic slot; no node graph or file path crosses this boundary. */
  referenceAssetRoute?: string;
}

export interface JobOutput {
  assetRoute: string;
  thumbnailRoute?: string;
  posterRoute?: string;
  width: number;
  height: number;
  label: string;
}

export interface ImageReferencePatchIdentity {
  readonly patchId: string;
  readonly sha256: string;
  readonly revision: string;
  readonly filename: string;
  readonly byteSize: number;
  readonly condInChannels: 4;
  readonly inpaintMaskedInput: true;
}

/**
 * Server-owned allowlist of the immutable settings used by a completed image
 * Run.  It deliberately excludes raw requests, provider secrets, and Comfy
 * graphs.  Older Run projections omit this optional field.
 */
export interface ImageGenerationSnapshot {
  modelSelectionId?: string;
  /** Safe catalog labels captured with the completed Run. Opaque model IDs
   * remain available for restore, while History may render these labels
   * without exposing provider graphs or credentials. */
  modelLabel?: string;
  familyLabel?: string;
  engineLabel?: string;
  modelVariant?: string;
  presetIds?: string[];
  prompt?: string;
  negativePrompt?: string;
  /** Optional raw draft prompt supplied by a trusted history projection. */
  draftPrompt?: string;
  draftNegativePrompt?: string;
  /** FLUX3 Prompt Upsampler history projection. `prompt` remains the
   * execution prompt for legacy rows; these fields are explicit when the
   * server can distinguish the user's source from the provider expansion. */
  originalPrompt?: string;
  expandedPrompt?: string;
  promptUpsamplingEnabled?: boolean;
  promptUpsamplerModel?: string;
  workflowKey?: string;
  workflowVersionId?: string;
  settings: Record<string, string | number | boolean>;
  inputAssetIds?: string[];
  inputAssetChecksums?: Record<string, string>;
  attachmentRoles?: Record<string, string>;
  imageSave?: ImageSaveSettings;
  /** Optional typed structured inputs saved by the immutable image Run. */
  imageSemantics?: ImageGenerationSemantics;
  readonly referencePatchIdentity?: ImageReferencePatchIdentity;
  /** Public, provider-neutral image History additions. */
  readonly loraSelections?: Array<{ adapterId: string; strength?: number; enabled?: boolean; settingsEnabled?: boolean; promptEnabled?: boolean }>;
  readonly recommendationTrace?: Array<{
    resourceKind: string;
    resourceId: string;
    revision?: string;
    settingsEnabled?: boolean;
    promptEnabled?: boolean;
    effectiveSettingsEnabled?: boolean;
    effectivePromptEnabled?: boolean;
    settingsApplied?: Record<string, string | number | boolean>;
    positiveOverlay?: string;
    negativeOverlay?: string;
    ignoredReasons?: string[];
    sourceRef?: string;
  }>;
  readonly postprocess?: {
    operation?: string;
    status?: string;
    detector?: string;
    presetId?: string;
    blockSize?: number;
    sourceChecksum?: string;
    outputChecksum?: string;
    stepOrder?: string[];
  };
  readonly recommendationPresetRefs?: Array<{ presetId: string; revision?: number; revisionId?: string; checksum?: string }>;
  /** Exact resource ownership for each immutable recommendation Preset pin. */
  readonly recommendationPresetRefResources?: Record<string, string[]>;
  /** Persisted explicit opt-in switches from the completed Run. */
  readonly recommendationSwitches?: {
    model: { settingsEnabled?: boolean; promptEnabled?: boolean };
    loras: Record<string, { settingsEnabled?: boolean; promptEnabled?: boolean }>;
  };
  readonly lora_1_id?: string;
  readonly lora_1_strength?: number;
  readonly lora_1_enabled?: boolean;
  readonly lora_2_id?: string;
  readonly lora_2_strength?: number;
  readonly lora_2_enabled?: boolean;
  readonly lora_3_id?: string;
  readonly lora_3_strength?: number;
  readonly lora_3_enabled?: boolean;
  readonly lora_4_id?: string;
  readonly lora_4_strength?: number;
  readonly lora_4_enabled?: boolean;
}

export interface Job {
  id: string;
  status: JobStatus;
  progress: number;
  prompt: string;
  /** The transport supplied a label because it had no prompt for this Run. */
  promptIsPlaceholder?: boolean;
  profile: string;
  seed?: number;
  createdAt: string;
  updatedAt?: string;
  cancelRequested?: boolean;
  output?: JobOutput;
  outputVersionId?: string;
  assetId?: string;
  generationSnapshot?: ImageGenerationSnapshot;
  patternVersionId?: string;
  identityVersionId?: string;
  batchId?: string;
  batchItemId?: string;
  parentJobId?: string;
  message?: string;
  errorCode?: ImageGenerationErrorCode;
  /** Confirmed H3 video lineage; only semantic UI labels use these fields. */
  purpose?: "image_generation" | "body_repair" | "image_tool" | "h3_base" | "h3_reference" | "h3_production";
  outputKind?: "image" | "video" | "audio";
  h3ApplicationId?: string;
  h3RevisionId?: string;
  h3PlanId?: string;
}

export interface StudioApiClient {
  health(): Promise<HealthResponse>;
  capabilities(): Promise<CapabilitiesResponse>;
  createJob(input: CreateJobRequest): Promise<Job>;
  getJob(jobId: string): Promise<Job>;
  cancelJob(jobId: string): Promise<Job>;
  retryJob(jobId: string): Promise<Job>;
}

export function isCapabilityReady(capability: Capability): boolean {
  return capability.enabled && capability.verification === "verified";
}
