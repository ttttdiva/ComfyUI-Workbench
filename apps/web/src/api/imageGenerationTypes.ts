import type { Job } from "./types";
import type { AuthTransport } from "./auth";

/** Server contract limit for semantic image-generation prompts. */
export const IMAGE_GENERATION_PROMPT_MAX_LENGTH = 32_000;
/** Raw union capacity for semantic image inputs (source/mask plus references). */
export const IMAGE_GENERATION_MAX_INPUT_ASSETS = 18;
/** Generic reference lane capacity; structured semantic assets are separate. */
export const IMAGE_GENERATION_MAX_GENERIC_REFERENCES = 10;

/** Capability readiness values from the image-generation contract. */
export type ImageGenerationVerification = "configured" | "unconfigured" | "unverified" | "verified" | "fake" | "blocked";

/** Server-owned execution boundary for one image catalog selection. */
export type ImageGenerationTransport = "browser" | "api" | "local";

/** A catalog issue is intentionally actionable and safe to show in the UI.
 * Provider credentials, raw payloads, and filesystem paths never cross this
 * boundary. */
export interface ImageAvailabilityIssue {
  code: string;
  message: string;
  action?: string;
  retryable?: boolean;
}

export interface ImageControlOption {
  value: string;
  label: string;
  enabled?: boolean;
  issues?: ImageAvailabilityIssue[];
}

/** Server-owned semantic control metadata.  A renderer may safely ignore an
 * unfamiliar control type without needing family/provider-specific branches. */
export interface ImageControlSpec {
  id: string;
  label: string;
  type: "select" | "number" | "range" | "boolean" | "text" | "unknown";
  options?: ImageControlOption[];
  defaultValue?: string | number | boolean;
  min?: number;
  max?: number;
  step?: number;
  enabled?: boolean;
  description?: string;
  /** Optional capability-derived availability for quality/graph controls. */
  availability?: { feature?: string; available: boolean; issues?: ImageAvailabilityIssue[] | string[] };
}

/** Capability availability for an optional image quality graph lane. */
export interface ImageQualityAvailability {
  feature: string;
  available: boolean;
  issues?: string[];
  reason?: string;
}

/** One executable catalog choice.  This is the only model identity the
 * normal image-generation UI needs to send back to the server. */
export interface ImageLoraOption {
  adapterId: string;
  label: string;
  displayName?: string;
  category?: string;
  previewUrl?: string;
  baseModelLabel?: string;
  /** Server-owned initial strength for a newly added adapter. */
  defaultStrength?: number;
  recommendationAvailable?: boolean;
  recommendationSourceRef?: string;
  recommendationRevision?: string;
  recommendation?: ImageCatalogRecommendationProjection | null;
}

/** Public recommendation metadata projected by the image catalog. */
export interface ImageCatalogRecommendationProjection {
  available: boolean;
  baseModelLabel?: string;
  sourceRef?: string;
  resourceId?: string;
  revision?: string;
  settings: Record<string, string | number | boolean>;
  positivePrompt?: string;
  negativePrompt?: string;
  issues?: Array<{ code?: string; message?: string }>;
  defaultSettingsEnabled?: boolean;
  defaultPromptEnabled?: boolean;
}

export interface ImageLoraSelectionSnapshot {
  adapterId: string;
  strength?: number;
  /** Omitted by older snapshots; omission means enabled. */
  enabled?: boolean;
  settingsEnabled?: boolean;
  promptEnabled?: boolean;
}

export interface ImageRecommendationTraceSnapshot {
  order?: number;
  resourceKind: "model" | "lora" | string;
  resourceId: string;
  revision?: string;
  settingsEnabled?: boolean;
  promptEnabled?: boolean;
  effectiveSettingsEnabled?: boolean;
  effectivePromptEnabled?: boolean;
  settingsApplied: Record<string, string | number | boolean>;
  positiveOverlay?: string;
  negativeOverlay?: string;
  ignoredReasons: string[];
  sourceRef?: string;
}

export interface ImagePostprocessSnapshot {
  operation?: string;
  status?: string;
  detector?: string;
  presetId?: string;
  blockSize?: number;
  sourceChecksum?: string;
  outputChecksum?: string;
  stepOrder?: string[];
}

/** Optional public fields added to completed image History snapshots. */
export interface ImageGenerationSnapshotExtensions {
  loraSelections?: ImageLoraSelectionSnapshot[];
  recommendationTrace?: ImageRecommendationTraceSnapshot[];
  postprocess?: ImagePostprocessSnapshot;
  lora_1_id?: string;
  lora_1_strength?: number;
  lora_1_enabled?: boolean;
  lora_2_id?: string;
  lora_2_strength?: number;
  lora_2_enabled?: boolean;
  lora_3_id?: string;
  lora_3_strength?: number;
  lora_3_enabled?: boolean;
  lora_4_id?: string;
  lora_4_strength?: number;
  lora_4_enabled?: boolean;
  /** FLUX3 Prompt Upsampler receipt projection. */
  originalPrompt?: string;
  expandedPrompt?: string;
  promptUpsamplingEnabled?: boolean;
  promptUpsamplerModel?: string;
  workflowKey?: string;
  workflowVersionId?: string;
}

/** Stable semantic key for the FLUX3 Klein workflow family. */
export const FLUX3_KLEIN_WORKFLOW_KEY = "builtin_flux3_klein";

/** Explicit FLUX3 Klein output frames. A label never carries the dimensions. */
export const FLUX3_KLEIN_2K_SIZE_PRESETS: readonly ImageSizePresetOption[] = [
  { id: "flux3_2k_square", label: "2K · 2048 × 2048 · 1:1", width: 2048, height: 2048 },
  { id: "flux3_2k_landscape", label: "2K · 2048 × 1536 · 4:3", width: 2048, height: 1536 },
  { id: "flux3_2k_portrait", label: "2K · 1536 × 2048 · 3:4", width: 1536, height: 2048 },
  { id: "flux3_2k_wide", label: "2K · 2048 × 1152 · 16:9", width: 2048, height: 1152 },
  { id: "flux3_2k_tall", label: "2K · 1152 × 2048 · 9:16", width: 1152, height: 2048 },
];

/** Server-owned fixed recipe projection. Presence alone selects recipe UI;
 * the browser must not infer this from model labels or provider family. */
export interface ImageFixedRecipeInputSlot {
  role: string;
  label: string;
  description: string;
  imageNumber: number;
  required: boolean;
  minItems: number;
  maxItems: number;
}

export interface ImageFixedRecipe {
  recipeId: string;
  prompt: string;
  promptEditable: boolean;
  inputSlots: ImageFixedRecipeInputSlot[];
  fixedParameters: { loraStrength: number; scale: number };
  notices: string[];
}

export interface ImageModelSelection {
  imageModelSelectionId: string;
  label: string;
  group?: string;
  engineLabel?: string;
  familyLabel?: string;
  modelLabel?: string;
  /** Optional display-only opaque hierarchy metadata from the catalog. */
  engineId?: string;
  familyId?: string;
  modelId?: string;
  executorKind?: string;
  /** Browser and API lanes are separate choices even when they share a
   * provider family.  Optional keeps older server projections readable. */
  transport?: ImageGenerationTransport;
  providerFamily?: string;
  defaultForProvider?: boolean;
  available: boolean;
  issues: ImageAvailabilityIssue[];
  controls: ImageControlSpec[];
  defaults: Record<string, string | number | boolean>;
  operationDefaults?: Record<string, Record<string, string | number | boolean>>;
  /** Capacity for the generic Reference Images picker. Structured image
   * semantics (img2img, inpaint, and vibes) are represented separately. */
  maxReferenceAssets?: number;
  /** Server-owned billing policy for generic references.  Optional is
   * intentional: an absent field is unknown and Canvas must fail closed when
   * references are present rather than infer policy from a display label. */
  genericReferenceRequiresMeteredConfirmation?: boolean;
  /** Newer catalogs may expose the same billing gate under a generic name.
   * Keep both projections so Canvas can fail closed during the migration. */
  requiresMeteredConfirmation?: boolean;
  maxInputAssets?: number;
  /** Optional capability-declared semantic attachment roles. */
  supportedAttachmentRoles?: Array<string | { id?: string; value?: string; role?: string; label?: string; description?: string }> | Record<string, unknown>;
  inputRoles?: Array<string | { id?: string; value?: string; role?: string; label?: string; description?: string }> | Record<string, unknown>;
  /** Local ComfyUI-only, server-inventoried LoRA choices. The browser sends
   * only opaque adapter IDs in generation settings. */
  loraOptions?: ImageLoraOption[];
  maxLoras?: number;
  /** DMD-like profiles require one explicit adapter selection before Generate. */
  loraSelectionRequired?: boolean;
  /** Server-owned model recommendation metadata; switches remain opt-in. */
  baseModelLabel?: string;
  recommendationAvailable?: boolean;
  recommendationSourceRef?: string;
  recommendationRevision?: string;
  recommendation?: ImageCatalogRecommendationProjection | null;
  /** Snake-case `quality_availability` projected by the image catalog. */
  qualityAvailability?: Record<string, ImageQualityAvailability>;
  structuredCapabilities?: ImageStructuredCapabilities;
  /** Catalog-owned fixed recipe. Truthy enables recipe UI; absent/null means
   * ordinary composer controls for that selection. */
  fixedRecipe?: ImageFixedRecipe | null;
  /** Server-owned workflow identity used for feature routing. The browser
   * must never infer an execution graph from a display label. */
  workflowKey?: string;
  workflowVersionId?: string;
  /** Optional server-declared feature names for narrow UI affordances. */
  featureFlags?: string[];
  /** Selection-specific output presets (for example FLUX3's explicit 2K
   * frames). Older catalogs may omit this and use the typed fallback. */
  sizePresets?: ImageSizePresetOption[];
}

/**
 * Resolve the FLUX3 Klein feature family from server-declared metadata.
 * Control IDs are retained as a compatibility bridge for catalogs that have
 * the new controls but predate workflowKey/featureFlags in their projection.
 */
/** P-H3 Image は catalog上のfamily/workflow/model/selectionのいずれかで識別する。 */
export function isPh3ImageSelection(selection: Pick<ImageModelSelection, "familyId" | "workflowKey" | "modelId" | "imageModelSelectionId"> | undefined): boolean {
  if (!selection) return false;
  return selection.familyId === "p-h3-image"
    || selection.workflowKey === "builtin_ph3_image"
    || selection.modelId === "imd_0b89cd0add8ec1abdeb1d71430666e61"
    || selection.imageModelSelectionId === "ims_1899d4cc4e1137c74fe627048ac4a473";
}

export function isFlux3KleinImageSelection(selection: ImageModelSelection | undefined): boolean {
  if (!selection) return false;
  if (selection.workflowKey === FLUX3_KLEIN_WORKFLOW_KEY) return true;
  // P-H3もプロンプト拡張controlを持つため、下の制御IDによる推定より先に除外する。
  if (isPh3ImageSelection(selection)) return false;
  if (selection.featureFlags?.some((flag) => flag === "flux3_klein" || flag === FLUX3_KLEIN_WORKFLOW_KEY)) return true;
  const controls = new Set(selection.controls.map((control) => control.id));
  return controls.has("prompt_upsampling_enabled")
    || controls.has("face_refine_enabled")
    || controls.has("hand_refine_enabled");
}

export function flux3KleinSizePresets(selection: ImageModelSelection | undefined): readonly ImageSizePresetOption[] {
  if (!selection || !isFlux3KleinImageSelection(selection)) return [];
  return selection.sizePresets?.length ? selection.sizePresets : FLUX3_KLEIN_2K_SIZE_PRESETS;
}

/** Browser-facing flattened image catalog.  The nested arrays are retained
 * for compatibility/inspection, while `selections` is the primary UX. */
export interface ImageGenerationCatalog {
  selections: ImageModelSelection[];
  engines: Array<Record<string, unknown>>;
  families: Array<Record<string, unknown>>;
  models: Array<Record<string, unknown>>;
  controls: ImageControlSpec[];
  defaults: Record<string, string | number | boolean>;
  available: boolean;
  issues: ImageAvailabilityIssue[];
  /** Optional catalog-wide metered gate used by newer server projections. */
  requiresMeteredConfirmation?: boolean;
  /** Provider-aware defaults; selection.defaultForProvider is authoritative. */
  providerDefaults?: Record<string, string>;
  /** Optional server-selected family for selector-less new operations. */
  preferredProviderFamily?: string;
  serverTime: string;
}

/** A server-owned aspect ratio option.  The UI never invents provider values. */
export interface ImageAspectRatioOption {
  value: string;
  label: string;
  enabled?: boolean;
}

/** Server-owned dimensions exposed as semantic size choices. */
export interface ImageSizePresetOption {
  id: string;
  label: string;
  width: number;
  height: number;
}

export interface ImageGenerationCapability {
  capabilityId: string;
  label: string;
  enabled: boolean;
  configured?: boolean;
  verification: ImageGenerationVerification;
  aspectRatios: ImageAspectRatioOption[];
  maxInputAssets: number;
  maxReferenceAssets?: number;
  /** Optional capability-declared semantic attachment roles. */
  supportedAttachmentRoles?: Array<string | { id?: string; value?: string; role?: string; label?: string; description?: string }> | Record<string, unknown>;
  inputRoles?: Array<string | { id?: string; value?: string; role?: string; label?: string; description?: string }> | Record<string, unknown>;
  structuredCapabilities?: ImageStructuredCapabilities;
  singleImageOnly: boolean;
  freeTierProfile: "opus_normal" | "v5_curated" | "v5_full" | "legacy";
  defaultSteps: number;
  baseImageFreeEligible: boolean;
  defaultWidth: number;
  defaultHeight: number;
  sizePresets: ImageSizePresetOption[];
  customSize: boolean;
  requiresMeteredConfirmation: boolean;
  sizeAlignment: number;
  minWidth: number;
  maxWidth: number;
  minHeight: number;
  maxHeight: number;
  maxPixels: number;
}

/** Public capability projection for the semantic image-generation surface. */
export interface ImageGenerationCapabilities {
  enabled: boolean;
  available: boolean;
  configured?: boolean;
  maxInputAssets: number;
  maxReferenceAssets?: number;
  structuredCapabilities?: ImageStructuredCapabilities;
  singleImageOnly: boolean;
  freeTierProfile: "opus_normal" | "v5_curated" | "v5_full" | "legacy";
  defaultSteps: number;
  baseImageFreeEligible: boolean;
  defaultWidth: number;
  defaultHeight: number;
  aspectRatios: ImageAspectRatioOption[];
  sizePresets: ImageSizePresetOption[];
  customSize: boolean;
  requiresMeteredConfirmation: boolean;
  sizeAlignment: number;
  minWidth: number;
  maxWidth: number;
  minHeight: number;
  maxHeight: number;
  maxPixels: number;
  capabilities: ImageGenerationCapability[];
  refreshedAt: string;
}

export type ImageSaveFormat = "png" | "jpeg" | "webp";

export interface ImageSaveSettings {
  format: ImageSaveFormat;
  quality: number;
  jpegBackground: string;
}

export interface ImageSaveWire {
  format: ImageSaveFormat;
  quality: number;
  jpeg_background: string;
}

export const DEFAULT_IMAGE_SAVE_SETTINGS: ImageSaveSettings = {
  format: "png",
  quality: 90,
  jpegBackground: "#ffffff",
};

export function defaultImageSaveQuality(format: ImageSaveFormat): number {
  return format === "webp" ? 85 : 90;
}

function imageSaveBackground(value: unknown): string {
  return typeof value === "string" && /^#[0-9a-f]{6}$/i.test(value) ? value.toLowerCase() : DEFAULT_IMAGE_SAVE_SETTINGS.jpegBackground;
}

export function normalizeImageSaveSettings(value: unknown): ImageSaveSettings | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const source = value as Record<string, unknown>;
  const format = source.format === "jpeg" || source.format === "png" || source.format === "webp" ? source.format : undefined;
  if (!format) return undefined;
  const quality = source.quality === undefined ? defaultImageSaveQuality(format) : source.quality;
  if (typeof quality !== "number" || !Number.isFinite(quality) || !Number.isInteger(quality) || quality < 1 || quality > 100) return undefined;
  return {
    format,
    quality,
    jpegBackground: imageSaveBackground(source.jpegBackground ?? source.jpeg_background),
  };
}

export function imageSaveToWire(value: ImageSaveSettings): ImageSaveWire {
  const normalized = normalizeImageSaveSettings(value) ?? DEFAULT_IMAGE_SAVE_SETTINGS;
  return {
    format: normalized.format,
    quality: normalized.quality,
    jpeg_background: normalized.jpegBackground,
  };
}

/** Only semantic image-generation inputs cross the API boundary. */
export interface ImageGenerationInput {
  prompt: string;
  materialBindings?: { handle: string; component_id: string; component_revision_id: string; checksum: string }[];
  /** Optional model-neutral negative prompt; the server preserves it as a
   * first-class field instead of hiding it in a provider payload. */
  negativePrompt?: string;
  /** Optional deterministic seed.  Provider-specific seed semantics remain
   * server-owned after this semantic value crosses the boundary. */
  seed?: number;
  /** Raw input union. Generic references are limited separately to three;
   * structured source/mask/vibe assets may use the remaining capacity. */
  inputAssetIds: string[];
  /** Optional role per raw input asset (reference/style/pose/etc.). The
   * server validates capability compatibility and rejects unknown roles. */
  attachmentRoles?: Record<string, string>;
  /** Stable opaque catalog choice.  Optional during the bounded legacy API
   * migration so old callers can continue using the server default. */
  imageModelSelectionId?: string;
  /** Generic server-declared generation controls; never raw graph/provider
   * data. */
  generationSettings?: Record<string, string | number | boolean>;
  imageSave?: ImageSaveSettings;
  /** Optional structured image semantics. This remains a first-class request
   * field rather than being embedded in scalar generation settings. */
  imageSemantics?: ImageGenerationSemantics;
  /** Identity-only Prompt Library fragments. Templates are resolved by the
   * server during preview/submit and are never expanded in the browser. */
  promptFragments?: PromptFragmentIdentity[];
  /** Ordered Generation Preset identities resolved server-side. */
  presetIds?: string[];
  /** Optional recommendation Preset pins and explicit opt-in switches. */
  recommendationPresetRefs?: ImageRecommendationPresetRef[];
  recommendationSwitches?: ImageRecommendationSwitchesInput;
  aspectRatio?: string;
  sizePresetId?: "normal_square" | "normal_landscape" | "normal_portrait" | "custom" | string;
  width?: number;
  height?: number;
  acceptMeteredGeneration?: boolean;
  /** Optional Assistant revision source. When set, the server ignores any
   * divergent free-text prompt and compiles the pinned current revision. */
  assistantArtifactId?: string;
  assistantRevisionId?: string;
  assistantRevisionChecksum?: string;
  /** Optional Project Creation ownership pin. This is intentionally a
   * separate CAS identity from the Assistant semantic revision above. */
  creationArtifactPin?: {
    artifactId: string;
    revisionId: string;
    revisionChecksum: string;
  };
  idempotencyKey: string;
}

export interface PromptFragmentIdentity {
  componentId: string;
  componentRevisionId: string;
  label?: string;
  namespacePath?: string;
}

export interface ImageRecommendationPresetRef {
  presetId: string;
  presetRevision?: number;
  presetRevisionId?: string;
  /** Optional immutable revision checksum retained in the draft/history pin. */
  presetChecksum?: string;
}

export interface ImageRecommendationSwitchState {
  settingsEnabled?: boolean;
  promptEnabled?: boolean;
}

/** User opt-ins carried beside the normal image request. Values are resolved
 * server-side from the pinned recommendation catalog metadata. */
export interface ImageRecommendationSwitchesInput {
  model?: ImageRecommendationSwitchState;
  loras?: Record<string, ImageRecommendationSwitchState>;
}

export interface ImageCharacterPosition {
  x: number;
  y: number;
}

export interface ImageCharacterRegion {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ImageCharacterPrompt {
  /** Optional display name. Provenance only; never sent to a provider prompt. */
  label?: string;
  prompt: string;
  negativePrompt?: string;
  /** Raw NovelAI action-tag strings, preserved in user order. */
  actionTags?: string[];
  position?: ImageCharacterPosition;
  region?: ImageCharacterRegion;
}

export interface ImageToImageSpec {
  assetId: string;
  strength: number;
  noise: number;
}

export interface ImageInpaintSpec {
  assetId: string;
  maskAssetId: string;
  addOriginalImage: boolean;
  strength?: number;
}

export interface ImageVibeReference {
  assetId: string;
  informationExtracted: number;
  strength: number;
}

/** Provider-neutral geometry in the image frame, never Canvas node coordinates. */
export interface ImageNormalizedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type ImageRegionOperation = "create" | "keep" | "move" | "replace" | "remove";

export interface ImageEditRegion {
  regionId: string;
  operation: ImageRegionOperation;
  description: string;
  /** Omitted in Canvas branch drafts. The server binds the adopted parent. */
  sourceAssetId?: string;
  sourceBox?: ImageNormalizedBox;
  targetBox?: ImageNormalizedBox;
}

export interface ImageRegionPlan {
  schemaVersion: 1;
  kind: "layout" | "edit";
  targetAspectRatio: string;
  regions: ImageEditRegion[];
}

export interface PreciseReferenceInput {
  assetId: string;
  mode: "character" | "style" | "character_and_style" | "costume";
  strength: number;
  fidelity: number;
  preferSameOutfit?: boolean;
}

export interface ImageGenerationSemantics {
  characters: ImageCharacterPrompt[];
  preserveCharacterOrder: boolean;
  imageToImage?: ImageToImageSpec;
  inpaint?: ImageInpaintSpec;
  vibes: ImageVibeReference[];
  preciseReferences?: PreciseReferenceInput[];
  regionPlan?: ImageRegionPlan;
}

export interface ImageStructuredCapabilities {
  preciseReferenceVersion?: "v5";
  regionLayout?: boolean;
  regionEdit?: boolean;
  regionOperations?: ImageRegionOperation[];
  multiCharacter: boolean;
  maxCharacterPrompts: number;
  characterPositioning: boolean;
  /** NovelAI-only source#/target#/mutual# character action tags. */
  characterActionTags?: boolean;
  characterRegionFallback?: boolean;
  regionalCharacterInpaint?: boolean;
  perCharacterNegativePrompt: boolean;
  imageToImage: boolean;
  inpaintMode: "unsupported" | "native" | "fallback";
  inpaintStrength?: boolean;
  vibeTransfer: boolean;
  maxVibes: number;
  alphaOutput: boolean;
}

export const EMPTY_IMAGE_GENERATION_SEMANTICS: ImageGenerationSemantics = {
  characters: [],
  preserveCharacterOrder: true,
  vibes: [],
};

/** Semantic image request shared by Preview and Manual Run adapters.  It is
 * deliberately identical to ImageGenerationInput minus the Run idempotency
 * key, which the server owns for Variation submit. */
export type ImageGenerationSemanticInput = Omit<ImageGenerationInput, "idempotencyKey">;

/** Durable Body Repair preprocessing plan projected by the semantic API. */
export type BodyRepairStatus =
  | "detect_queued"
  | "detecting"
  | "awaiting_target"
  | "analyze_queued"
  | "analyzing"
  | "ready"
  | "generating"
  | "completed"
  | "failed";

export interface BodyRepairCapabilityIssue {
  code: string;
  message: string;
  retryable: boolean;
}

export interface BodyRepairCapability {
  enabled: boolean;
  sam31Ready: boolean;
  sam3dReady: boolean;
  animaInpaintReady: boolean;
  structureGuideReady: boolean;
  sam3dModelId?: string;
  issues: BodyRepairCapabilityIssue[];
}

export interface BodyRepairPerson {
  personIndex: number;
  maskAssetId: string;
  maskChecksum: string;
  maskContentUrl: string;
  bboxXyxy: [number, number, number, number];
  areaRatio: number;
}

export interface BodyRepairPlan {
  planId: string;
  status: BodyRepairStatus;
  revision: number;
  sourceOutputVersionId: string;
  sourceOutputId: string;
  sourceAssetId: string;
  sourceChecksum: string;
  sourceContentUrl: string;
  sourceWidth: number;
  sourceHeight: number;
  persons: BodyRepairPerson[];
  selectedPersonIndex?: number;
  observedMaskAssetId?: string;
  inferredMaskAssetId?: string;
  autoMaskAssetId?: string;
  finalMaskAssetId?: string;
  overlayAssetId?: string;
  observedMaskContentUrl?: string;
  inferredMaskContentUrl?: string;
  autoMaskContentUrl?: string;
  finalMaskContentUrl?: string;
  overlayContentUrl?: string;
  repairRunId?: string;
  resultOutputVersionId?: string;
  warnings: string[];
  errorCode?: string;
  errorMessage?: string;
}

export interface BodyRepairGenerateSettings {
  prompt: string;
  negativePrompt: string;
  denoise: number;
  repairStrength: number;
  featherPx: number;
  structureGuideEnabled: boolean;
  structureStrength: number;
  seed?: number;
}

export interface BodyRepairGenerateResult {
  plan: BodyRepairPlan;
  job: Job;
}

/** Public Scenario/CG Album records.  These types deliberately keep the
 * server's story payload provider-neutral; opaque image selection IDs are the
 * only model identity sent back by the browser. */
export interface ScenarioStoryScene {
  ordinal: number;
  title: string;
  description: string;
  visualPrompt: string;
  negativePrompt: string;
  speaker: string;
  dialogue: string;
  placement: string;
}

export interface ScenarioStory {
  title: string;
  summary: string;
  scenes: ScenarioStoryScene[];
}

export interface ScenarioSituationRecord {
  id: string;
  title: string;
  summary: string;
  source?: string;
  story?: ScenarioStory;
  pinned?: boolean;
  resettable?: boolean;
  revision?: number;
}

export interface ScenarioSituationPayload {
  title: string;
  summary?: string;
  source?: string;
  story: ScenarioStory;
  pinned?: boolean;
}

export interface ScenarioSceneRecord {
  sceneId: string;
  ordinal: number;
  story: ScenarioStoryScene;
  runs?: Array<Record<string, unknown>>;
}

export interface ScenarioSnapshot {
  id: string;
  characterId?: string;
  character: Record<string, unknown>;
  situationId?: string;
  sceneCount: number;
  imageModelSelectionId: string;
  status: "draft" | "queued" | "running" | "completed" | "failed" | string;
  title: string;
  story?: ScenarioStory;
  scenes: ScenarioSceneRecord[];
  error?: string;
}

export interface ScenarioDraftInput {
  character?: Record<string, unknown>;
  characterId?: string;
  situationId?: string;
  sceneCount: number;
  imageModelSelectionId: string;
  mode?: "preset" | "llm";
  story?: ScenarioStory;
  direction?: string;
  outputLanguage?: string;
  /** Newer facades accept this flag; the HTTP adapter retries without it for
   * older strict ScenarioDraftRequest deployments. */
  reviewBeforeGeneration?: boolean;
}

export interface ScenarioGenerateInput {
  story?: ScenarioStory;
  generationSettings?: Record<string, string | number | boolean>;
  inputAssetIds?: string[];
  seed?: number;
  /** One-operation acknowledgement for server-declared metered selections. */
  acceptMeteredGeneration?: boolean;
}

export interface ScenarioRegenerateInput extends ScenarioGenerateInput {
  imageModelSelectionId?: string;
}

export interface ScenarioRunResult {
  sceneOrdinal?: number;
  job: Job;
}

export interface ScenarioApiResult {
  scenario: ScenarioSnapshot;
  runs: ScenarioRunResult[];
}

/** Shared Run projection returned by the semantic image-generation adapter. */
export interface ImageGenerationApiClient {
  getCapabilities(): Promise<ImageGenerationCapabilities>;
  /** Primary catalog endpoint.  Optional keeps narrow legacy test fakes and
   * older integrations source-compatible during migration. */
  getImageGenerationCatalog?(options?: { refresh?: boolean }): Promise<ImageGenerationCatalog>;
  listLoras?(options?: { refresh?: boolean }): Promise<ImageLoraOption[]>;
  loadLoraPreview?(adapterId: string): Promise<Blob>;
  createGeneration(input: ImageGenerationInput): Promise<Job>;
  /** Uploads an inline image through the existing scoped Asset/CAS route. */
  uploadAsset?(file: File, label?: string): Promise<string>;
  /** Optional metadata-rich upload used by the inline Create attachment UI. */
  uploadAssetWithMetadata?(file: File, label?: string): Promise<{ assetId: string; checksum: string; label?: string }>;
  /** Rename an uploaded/selected asset without changing its CAS identity. */
  renameAsset?(assetId: string, label: string): Promise<{ assetId: string; label: string; checksum?: string }>;
  /** Shared Run lifecycle methods are optional for narrow test fakes. */
  getGeneration?(runId: string): Promise<Job>;
  cancelGeneration?(runId: string): Promise<Job>;
  retryGeneration?(runId: string): Promise<Job>;
  /** Durable Body Repair preprocessing and generation surface. */
  getBodyRepairCapability?(): Promise<BodyRepairCapability>;
  createBodyRepair?(sourceOutputVersionId: string, idempotencyKey: string): Promise<BodyRepairPlan>;
  getBodyRepair?(planId: string): Promise<BodyRepairPlan>;
  selectBodyRepairTarget?(planId: string, personIndex: number, expectedRevision: number): Promise<BodyRepairPlan>;
  updateBodyRepairMask?(planId: string, maskAssetId: string, expectedRevision: number): Promise<BodyRepairPlan>;
  generateBodyRepair?(planId: string, expectedRevision: number, settings: BodyRepairGenerateSettings): Promise<BodyRepairGenerateResult>;
  /** Optional Scenario/CG Album facade.  Keeping these methods optional lets
   * narrow component fakes continue to exercise the legacy single-image path. */
  listSituations?(): Promise<ScenarioSituationRecord[]>;
  createSituation?(payload: ScenarioSituationPayload): Promise<ScenarioSituationRecord>;
  updateSituation?(situationId: string, payload: ScenarioSituationPayload): Promise<ScenarioSituationRecord>;
  createScenarioDraft?(input: ScenarioDraftInput): Promise<ScenarioSnapshot>;
  getScenario?(scenarioId: string): Promise<ScenarioSnapshot>;
  updateScenarioStory?(scenarioId: string, story: ScenarioStory): Promise<ScenarioSnapshot>;
  generateScenario?(scenarioId: string, input?: ScenarioGenerateInput): Promise<ScenarioApiResult>;
  regenerateScenarioScene?(scenarioId: string, ordinal: number, input?: ScenarioRegenerateInput): Promise<ScenarioApiResult>;
}

export interface ImageGenerationApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}
