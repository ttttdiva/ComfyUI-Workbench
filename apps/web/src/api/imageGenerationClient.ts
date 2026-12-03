import { StudioApiError } from "./client";
import { IMAGE_GENERATION_MAX_INPUT_ASSETS, IMAGE_GENERATION_PROMPT_MAX_LENGTH, imageSaveToWire, normalizeImageSaveSettings } from "./imageGenerationTypes";
import { mapImageSemantics, snakeImageSemantics } from "./imageGenerationSemantics";
import { assertCurrentImageReference, IMAGE_REFERENCE_SETTING_IDS, isImageReferenceProvenanceSetting, mapImageReferencePatchIdentity } from "./imageReferenceSettings";
import { imageGenerationErrorCode, type ImageGenerationSnapshot, type Job, type JobStatus } from "./types";
import type {
  ImageAspectRatioOption,
  ImageAvailabilityIssue,
  ImageControlOption,
  ImageControlSpec,
  ImageGenerationApiClient,
  ImageGenerationCatalog,
  ImageGenerationApiClientOptions,
  ImageGenerationCapabilities,
  ImageGenerationCapability,
  ImageGenerationInput,
  ImageGenerationSemantics,
  ImageCharacterRegion,
  ImageGenerationSnapshotExtensions,
  ImageLoraSelectionSnapshot,
  ImagePostprocessSnapshot,
  ImageRecommendationTraceSnapshot,
  ImageFixedRecipe,
  ImageFixedRecipeInputSlot,
  ImageQualityAvailability,
  ImageModelSelection,
  ImageGenerationVerification,
  ImageStructuredCapabilities,
  ImageSizePresetOption,
  BodyRepairCapability,
  BodyRepairCapabilityIssue,
  BodyRepairGenerateResult,
  BodyRepairPerson,
  BodyRepairPlan,
  BodyRepairStatus,
  BodyRepairGenerateSettings,
  ScenarioApiResult,
  ScenarioDraftInput,
  ScenarioGenerateInput,
  ScenarioRegenerateInput,
  ScenarioSituationPayload,
  ScenarioSituationRecord,
  ScenarioSnapshot,
  ScenarioStory,
  ScenarioStoryScene,
} from "./imageGenerationTypes";

type JsonRecord = Record<string, unknown>;
type ImageGenerationSnapshotProjection = ImageGenerationSnapshot & ImageGenerationSnapshotExtensions;

interface BackendImageCapability {
  capability_id?: string;
  id?: string;
  key?: string;
  label?: string;
  enabled?: boolean;
  available?: boolean;
  configured?: boolean;
  verification?: ImageGenerationVerification;
  verification_status?: ImageGenerationVerification;
  status?: ImageGenerationVerification;
  aspect_ratios?: unknown;
  supported_aspect_ratios?: unknown;
  max_input_assets?: number;
  max_reference_assets?: number;
  supported_attachment_roles?: unknown;
  supportedAttachmentRoles?: unknown;
  supported_binding_roles?: unknown;
  supportedBindingRoles?: unknown;
  attachment_roles?: unknown;
  attachmentRoles?: unknown;
  input_roles?: unknown;
  inputRoles?: unknown;
  structured_capabilities?: unknown;
  single_image_only?: boolean;
  free_tier_profile?: "opus_normal" | "v5_curated" | "v5_full" | "legacy";
  default_steps?: number;
  base_image_free_eligible?: boolean;
  default_width?: number;
  default_height?: number;
  size_presets?: unknown;
  custom_size?: boolean;
  requires_metered_confirmation?: boolean;
  size_alignment?: number;
  min_width?: number;
  max_width?: number;
  min_height?: number;
  max_height?: number;
  max_pixels?: number;
}

interface BackendImageCapabilitiesResponse {
  capabilities?: BackendImageCapability[];
  enabled?: boolean;
  available?: boolean;
  configured?: boolean;
  max_input_assets?: number;
  maxInputAssets?: number;
  max_reference_assets?: number;
  maxReferenceAssets?: number;
  supported_attachment_roles?: unknown;
  supportedAttachmentRoles?: unknown;
  supported_binding_roles?: unknown;
  supportedBindingRoles?: unknown;
  attachment_roles?: unknown;
  attachmentRoles?: unknown;
  input_roles?: unknown;
  inputRoles?: unknown;
  structured_capabilities?: unknown;
  structuredCapabilities?: unknown;
  single_image_only?: boolean;
  free_tier_profile?: "opus_normal" | "v5_curated" | "v5_full" | "legacy";
  default_steps?: number;
  base_image_free_eligible?: boolean;
  default_width?: number;
  default_height?: number;
  size_presets?: unknown;
  custom_size?: boolean;
  requires_metered_confirmation?: boolean;
  size_alignment?: number;
  min_width?: number;
  max_width?: number;
  min_height?: number;
  max_height?: number;
  max_pixels?: number;
  supported_aspect_ratios?: unknown;
  aspect_ratios?: unknown;
  server_time?: string;
  refreshed_at?: string;
}

interface BackendImageGenerationResponse extends JsonRecord {
  image_generation_id?: string;
  run_id?: string;
  job_id?: string;
  status?: string;
  progress?: number;
  prompt?: string;
  output_kind?: string;
  output_asset_ids?: string[];
  output_asset_urls?: string[];
  output_asset_thumbnail_urls?: string[];
  output_asset_poster_urls?: string[];
  output_version_ids?: string[];
  purpose?: "image_generation" | "body_repair" | string;
  created_at?: string;
  updated_at?: string;
  parent_job_id?: string;
  source?: { parent_run_id?: string };
}

interface GenerationContext {
  prompt: string;
  aspectRatio?: string;
  sizePresetId?: string;
  imageModelSelectionId?: string;
}

const BODY_REPAIR_STATUSES: readonly BodyRepairStatus[] = [
  "detect_queued",
  "detecting",
  "awaiting_target",
  "analyze_queued",
  "analyzing",
  "ready",
  "generating",
  "completed",
  "failed",
];

function bodyRepairStatus(value: unknown): BodyRepairStatus {
  return BODY_REPAIR_STATUSES.includes(value as BodyRepairStatus) ? value as BodyRepairStatus : "failed";
}

function bodyRepairIssues(value: unknown): BodyRepairCapabilityIssue[] {
  const values = Array.isArray(value) ? value : value && typeof value === "object" ? [value] : [];
  return values.map((item) => {
    const source = record(item);
    const message = stringValue(source.message ?? source.reason ?? source.detail, "Body Repair capability is unavailable.");
    return {
      code: stringValue(source.code ?? source.issue_code ?? source.issueCode, "unavailable"),
      message,
      retryable: boolValue(source.retryable),
    } satisfies BodyRepairCapabilityIssue;
  });
}

function mapBodyRepairCapability(value: unknown): BodyRepairCapability {
  const source = record(value);
  return {
    enabled: boolValue(source.enabled),
    sam31Ready: boolValue(source.sam31_ready ?? source.sam31Ready),
    sam3dReady: boolValue(source.sam3d_ready ?? source.sam3dReady),
    animaInpaintReady: boolValue(source.anima_inpaint_ready ?? source.animaInpaintReady),
    structureGuideReady: boolValue(source.structure_guide_ready ?? source.structureGuideReady),
    sam3dModelId: stringValue(source.sam3d_model_id ?? source.sam3dModelId) || undefined,
    issues: bodyRepairIssues(source.issues),
  };
}

function mapBodyRepairPerson(value: unknown, fallbackIndex = 0): BodyRepairPerson | undefined {
  const source = record(value);
  const maskAssetId = stringValue(source.mask_asset_id ?? source.maskAssetId);
  if (!/^ast_[A-Za-z0-9_-]+$/.test(maskAssetId)) return undefined;
  const rawBbox = source.bbox_xyxy ?? source.bboxXyxy;
  const bbox = Array.isArray(rawBbox) && rawBbox.length === 4
    ? rawBbox.map((entry) => Math.max(0, Math.floor(numberValue(entry, 0)))) as [number, number, number, number]
    : [0, 0, 1, 1] as [number, number, number, number];
  return {
    personIndex: Math.max(0, Math.floor(numberValue(source.person_index ?? source.personIndex, fallbackIndex))),
    maskAssetId,
    maskChecksum: stringValue(source.mask_checksum ?? source.maskChecksum),
    maskContentUrl: canonicalAssetUrl(maskAssetId),
    bboxXyxy: bbox,
    areaRatio: Math.max(0, Math.min(1, numberValue(source.area_ratio ?? source.areaRatio, 0))),
  };
}

function mapBodyRepairPlan(value: unknown): BodyRepairPlan {
  const source = record(record(value).plan ?? value);
  const sourceAssetId = stringValue(source.source_asset_id ?? source.sourceAssetId);
  const content = safeAssetMediaUrl(source.source_content_url ?? source.sourceContentUrl, "content") || canonicalAssetUrl(sourceAssetId);
  const persons = array(source.persons).map((item, index) => mapBodyRepairPerson(item, index)).filter((item): item is BodyRepairPerson => Boolean(item));
  const asset = (snake: string, camel: string) => stringValue(source[snake] ?? source[camel]) || undefined;
  const contentFor = (assetId: string | undefined, snakeUrl: string, camelUrl: string) => {
    if (!assetId) return undefined;
    return safeAssetMediaUrl(source[snakeUrl] ?? source[camelUrl], "content") || canonicalAssetUrl(assetId);
  };
  return {
    planId: stringValue(source.plan_id ?? source.planId, "brp_unavailable"),
    status: bodyRepairStatus(source.status),
    revision: Math.max(1, Math.floor(numberValue(source.revision, 1))),
    sourceOutputVersionId: stringValue(source.source_output_version_id ?? source.sourceOutputVersionId),
    sourceOutputId: stringValue(source.source_output_id ?? source.sourceOutputId),
    sourceAssetId,
    sourceChecksum: stringValue(source.source_checksum ?? source.sourceChecksum),
    sourceContentUrl: content,
    sourceWidth: Math.max(1, Math.floor(numberValue(source.source_width ?? source.sourceWidth, 1))),
    sourceHeight: Math.max(1, Math.floor(numberValue(source.source_height ?? source.sourceHeight, 1))),
    persons,
    selectedPersonIndex: source.selected_person_index === undefined && source.selectedPersonIndex === undefined
      ? undefined
      : Math.max(0, Math.floor(numberValue(source.selected_person_index ?? source.selectedPersonIndex, 0))),
    observedMaskAssetId: asset("observed_mask_asset_id", "observedMaskAssetId"),
    inferredMaskAssetId: asset("inferred_mask_asset_id", "inferredMaskAssetId"),
    autoMaskAssetId: asset("auto_mask_asset_id", "autoMaskAssetId"),
    finalMaskAssetId: asset("final_mask_asset_id", "finalMaskAssetId"),
    overlayAssetId: asset("overlay_asset_id", "overlayAssetId"),
    observedMaskContentUrl: contentFor(asset("observed_mask_asset_id", "observedMaskAssetId"), "observed_mask_content_url", "observedMaskContentUrl"),
    inferredMaskContentUrl: contentFor(asset("inferred_mask_asset_id", "inferredMaskAssetId"), "inferred_mask_content_url", "inferredMaskContentUrl"),
    autoMaskContentUrl: contentFor(asset("auto_mask_asset_id", "autoMaskAssetId"), "auto_mask_content_url", "autoMaskContentUrl"),
    finalMaskContentUrl: contentFor(asset("final_mask_asset_id", "finalMaskAssetId"), "final_mask_content_url", "finalMaskContentUrl"),
    overlayContentUrl: contentFor(asset("overlay_asset_id", "overlayAssetId"), "overlay_content_url", "overlayContentUrl"),
    repairRunId: stringValue(source.repair_run_id ?? source.repairRunId) || undefined,
    resultOutputVersionId: stringValue(source.result_output_version_id ?? source.resultOutputVersionId) || undefined,
    warnings: array(source.warnings).filter((item): item is string => typeof item === "string"),
    errorCode: stringValue(source.error_code ?? source.errorCode) || undefined,
    errorMessage: stringValue(source.error_message ?? source.errorMessage) || undefined,
  };
}

function mapBodyRepairJob(value: unknown): Job {
  const source = record(value);
  const candidate = record(source.response ?? source.job ?? value);
  const output = record(candidate.output);
  const outputAssetId = stringValue(candidate.asset_id ?? candidate.assetId ?? candidate.output_asset_id ?? candidate.outputAssetId)
    || array(candidate.output_asset_ids ?? candidate.outputAssetIds).find((item): item is string => typeof item === "string")
    || undefined;
  const raw: Record<string, unknown> = {
    ...candidate,
    run_id: candidate.run_id ?? candidate.runId ?? candidate.id,
    output_asset_ids: candidate.output_asset_ids ?? candidate.outputAssetIds ?? (outputAssetId ? [outputAssetId] : undefined),
    output_asset_urls: candidate.output_asset_urls ?? candidate.outputAssetUrls ?? (output.asset_route || output.assetRoute ? [output.asset_route ?? output.assetRoute] : undefined),
    output_asset_thumbnail_urls: candidate.output_asset_thumbnail_urls ?? candidate.outputAssetThumbnailUrls ?? (output.thumbnail_route || output.thumbnailRoute ? [output.thumbnail_route ?? output.thumbnailRoute] : undefined),
    output_version_ids: candidate.output_version_ids ?? candidate.outputVersionIds ?? (candidate.output_version_id || candidate.outputVersionId ? [candidate.output_version_id ?? candidate.outputVersionId] : undefined),
    output_kind: candidate.output_kind ?? candidate.outputKind ?? "image",
    created_at: candidate.created_at ?? candidate.createdAt,
  };
  const job = normalizeImageGenerationJob(raw);
  const outputWidth = numberValue(output.width, 0);
  const outputHeight = numberValue(output.height, 0);
  return {
    ...job,
    purpose: "body_repair",
    outputKind: "image",
    ...(outputWidth > 0 || outputHeight > 0 ? { output: { ...(job.output ?? { assetRoute: "", width: 0, height: 0, label: "Generated image" }), width: outputWidth, height: outputHeight } } : {}),
  };
}

function mapBodyRepairGenerateResult(value: unknown): BodyRepairGenerateResult {
  const source = record(value);
  return { plan: mapBodyRepairPlan(source.plan ?? value), job: mapBodyRepairJob(source.job ?? source.response ?? {}) };
}

interface BackendScenarioResponse extends JsonRecord {
  id?: string;
  scenario?: unknown;
  runs?: unknown;
}

interface BackendImageCatalogResponse extends JsonRecord {
  selections?: unknown;
  options?: unknown;
  image_model_selections?: unknown;
  engines?: unknown;
  families?: unknown;
  models?: unknown;
  controls?: unknown;
  defaults?: unknown;
  available?: boolean;
  enabled?: boolean;
  issues?: unknown;
  requires_metered_confirmation?: boolean;
  requiresMeteredConfirmation?: boolean;
  provider_defaults?: unknown;
  providerDefaults?: unknown;
  preferred_provider_family?: unknown;
  preferredProviderFamily?: unknown;
  server_time?: string;
  serverTime?: string;
  refreshed_at?: string;
}

const MAX_GENERIC_REFERENCE_ASSETS = IMAGE_GENERATION_MAX_INPUT_ASSETS;
const MAX_TOTAL_INPUT_ASSETS = IMAGE_GENERATION_MAX_INPUT_ASSETS;
const idempotencyPrefix = "image-generation";
type ExtendedImageGenerationInput = ImageGenerationInput & { negativePrompt?: string; seed?: number };
export interface UploadedImageAssetReference { assetId: string; checksum: string; label?: string }
type UploadCapableImageGenerationClient = ImageGenerationApiClient & {
  uploadAsset(file: File, label?: string): Promise<string>;
  uploadAssetWithMetadata(file: File, label?: string): Promise<UploadedImageAssetReference>;
};

export { mapImageSemantics, snakeImageSemantics } from "./imageGenerationSemantics";

const record = (value: unknown): JsonRecord => value && typeof value === "object" ? value as JsonRecord : {};
const stringValue = (value: unknown, fallback = "") => typeof value === "string" ? value : fallback;
const numberValue = (value: unknown, fallback = 0) => typeof value === "number" && Number.isFinite(value) ? value : fallback;
const boolValue = (value: unknown, fallback = false) => typeof value === "boolean" ? value : fallback;
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];

const IMAGE_ASSET_ID_RE = /^ast_[A-Za-z0-9_-]{8,160}$/;
const IMAGE_REGION_ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
const IMAGE_REGION_OPERATIONS = new Set(["create", "keep", "move", "replace", "remove"]);

function semanticRecord(value: unknown): JsonRecord | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : undefined;
}

function finiteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function normalizedPosition(value: unknown): boolean {
  const source = semanticRecord(value);
  if (!source || !finiteNumber(source.x) || !finiteNumber(source.y)) return false;
  return source.x >= 0 && source.x <= 1 && source.y >= 0 && source.y <= 1;
}

function normalizedBox(value: unknown): ImageCharacterRegion | undefined {
  const source = semanticRecord(value);
  if (!source || !finiteNumber(source.x) || !finiteNumber(source.y) || !finiteNumber(source.width) || !finiteNumber(source.height)) return undefined;
  if (source.x < 0 || source.x > 1 || source.y < 0 || source.y > 1 || source.width <= 0 || source.width > 1 || source.height <= 0 || source.height > 1) return undefined;
  if (source.x + source.width > 1 || source.y + source.height > 1) return undefined;
  return { x: source.x, y: source.y, width: source.width, height: source.height };
}

function semanticAssetId(value: unknown): value is string {
  return typeof value === "string" && IMAGE_ASSET_ID_RE.test(value);
}

function semanticText(value: unknown, allowEmpty = false): value is string {
  return typeof value === "string" && value.length <= 32_000 && !value.includes("\0") && (allowEmpty || Boolean(value.trim()));
}

function semanticCharacter(value: unknown): boolean {
  const source = semanticRecord(value);
  if (!source) return false;
  const prompt = source.prompt ?? source.char_caption ?? source.charCaption;
  if (!semanticText(prompt, false)) return false;
  const negative = source.negative_prompt ?? source.negativePrompt ?? source.undesired_content;
  if (negative !== undefined && !semanticText(negative, true)) return false;
  if (source.label !== undefined && source.label !== null && (typeof source.label !== "string" || !source.label.trim() || source.label.length > 80 || /[\r\n]/.test(source.label) || source.label.includes("\0"))) return false;
  const actionTags = source.action_tags ?? source.actionTags;
  if (actionTags !== undefined && (!Array.isArray(actionTags) || actionTags.length > 16 || actionTags.some((tag) => !semanticText(tag, false) || /[\r\n\t]/.test(String(tag)) || !/^(?:source|target|mutual)#\S.*$/.test(String(tag))))) return false;
  const position = source.position ?? source.center;
  if (position !== undefined && position !== null && !normalizedPosition(position)) return false;
  const region = source.region ?? source.normalized_region;
  if (region !== undefined && region !== null && !normalizedBox(region)) return false;
  return true;
}

function semanticImageToImage(value: unknown): boolean {
  if (value === undefined || value === null) return true;
  const source = semanticRecord(value);
  if (!source || !semanticAssetId(source.asset_id ?? source.assetId)) return false;
  const strength = source.strength;
  const noise = source.noise;
  return (strength === undefined || (finiteNumber(strength) && strength >= 0.01 && strength <= 0.99))
    && (noise === undefined || (finiteNumber(noise) && noise >= 0 && noise <= 0.99));
}

function semanticInpaint(value: unknown): boolean {
  if (value === undefined || value === null) return true;
  const source = semanticRecord(value);
  const assetId = source?.asset_id ?? source?.assetId;
  const maskAssetId = source?.mask_asset_id ?? source?.maskAssetId;
  if (!source || !semanticAssetId(assetId) || !semanticAssetId(maskAssetId) || assetId === maskAssetId) return false;
  const addOriginalImage = source.add_original_image ?? source.addOriginalImage;
  return addOriginalImage === undefined || typeof addOriginalImage === "boolean";
}

function semanticVibe(value: unknown): boolean {
  const source = semanticRecord(value);
  if (!source || !semanticAssetId(source.asset_id ?? source.assetId)) return false;
  const informationExtracted = source.information_extracted ?? source.informationExtracted;
  const strength = source.strength;
  return (informationExtracted === undefined || (finiteNumber(informationExtracted) && informationExtracted >= 0.01 && informationExtracted <= 1))
    && (strength === undefined || (finiteNumber(strength) && strength >= 0.01 && strength <= 1));
}

function sameBox(left: ImageCharacterRegion, right: ImageCharacterRegion): boolean {
  return left.x === right.x && left.y === right.y && left.width === right.width && left.height === right.height;
}

function semanticRegion(value: unknown): boolean {
  const source = semanticRecord(value);
  if (!source) return false;
  const schemaVersion = source.schema_version ?? source.schemaVersion;
  const kind = source.kind;
  const aspectRatio = source.target_aspect_ratio ?? source.targetAspectRatio;
  const regions = source.regions;
  if (schemaVersion !== 1 || (kind !== "layout" && kind !== "edit") || typeof aspectRatio !== "string" || !/^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$/.test(aspectRatio) || !Array.isArray(regions) || regions.length < 1 || regions.length > 64) return false;
  const ids = new Set<string>();
  for (const item of regions) {
    const row = semanticRecord(item);
    if (!row) return false;
    const regionId = row.region_id ?? row.regionId;
    const operation = row.operation;
    const description = row.description;
    const sourceAssetId = row.source_asset_id ?? row.sourceAssetId;
    const sourceBoxValue = row.source_box ?? row.sourceBox;
    const targetBoxValue = row.target_box ?? row.targetBox;
    const sourceBox = sourceBoxValue === undefined || sourceBoxValue === null ? undefined : normalizedBox(sourceBoxValue);
    const targetBox = targetBoxValue === undefined || targetBoxValue === null ? undefined : normalizedBox(targetBoxValue);
    if (typeof regionId !== "string" || !IMAGE_REGION_ID_RE.test(regionId) || ids.has(regionId) || typeof description !== "string" || !semanticText(description, false) || !IMAGE_REGION_OPERATIONS.has(String(operation))) return false;
    if (sourceAssetId !== undefined && sourceAssetId !== null && !semanticAssetId(sourceAssetId)) return false;
    if (sourceBoxValue !== undefined && sourceBoxValue !== null && !sourceBox) return false;
    if (targetBoxValue !== undefined && targetBoxValue !== null && !targetBox) return false;
    ids.add(regionId);
    if (kind === "layout" && operation !== "create") return false;
    if (operation === "create") {
      if (sourceAssetId !== undefined && sourceAssetId !== null || sourceBox) return false;
      if (!targetBox) return false;
    } else {
      if (!sourceAssetId || !sourceBox) return false;
      if (operation === "remove") {
        if (targetBox) return false;
      } else if (!targetBox || operation === "keep" && !sameBox(sourceBox, targetBox)) return false;
    }
  }
  return true;
}

/**
 * Strict reader for the immutable History projection.  The normal request
 * mapper intentionally tolerates partial drafts; History must instead keep a
 * malformed or missing semantic envelope unknown so it cannot manufacture a
 * new empty/default structured request.
 */
export function mapImageGenerationHistorySemantics(value: unknown): ImageGenerationSemantics | undefined {
  if (value === undefined || value === null) return undefined;
  const source = semanticRecord(value);
  if (!source || !Array.isArray(source.characters) || typeof (source.preserve_character_order ?? source.preserveCharacterOrder) !== "boolean" || !Array.isArray(source.vibes)) return undefined;
  const charactersRaw = source.characters;
  const vibesRaw = source.vibes;
  if (charactersRaw.length > 22 || vibesRaw.length > 16 || charactersRaw.some((item) => !semanticCharacter(item)) || vibesRaw.some((item) => !semanticVibe(item))) return undefined;
  const preciseRaw = source.precise_references ?? source.preciseReferences;
  if (preciseRaw !== undefined && (!Array.isArray(preciseRaw) || preciseRaw.length > 18 || preciseRaw.some((item: unknown) => {
    const row = semanticRecord(item);
    if (!row) return true;
    const assetId = row.asset_id ?? row.assetId;
    return typeof assetId !== "string" || !assetId.trim() || (row.mode !== undefined && !["character", "style", "character_and_style", "costume"].includes(String(row.mode))) || (row.strength !== undefined && (!finiteNumber(row.strength) || row.strength < 0 || row.strength > 5)) || (row.fidelity !== undefined && (!finiteNumber(row.fidelity) || row.fidelity < 0 || row.fidelity > 1)) || ((row.prefer_same_outfit ?? row.preferSameOutfit) !== undefined && typeof (row.prefer_same_outfit ?? row.preferSameOutfit) !== "boolean");
  }) || new Set(preciseRaw.map((item: unknown) => { const row = semanticRecord(item); return row?.asset_id ?? row?.assetId; })).size !== preciseRaw.length)) return undefined;
  const vibeAssetIds = vibesRaw.map((item) => {
    const row = semanticRecord(item);
    return row?.asset_id ?? row?.assetId;
  });
  if (new Set(vibeAssetIds).size !== vibeAssetIds.length) return undefined;
  const imageToImage = source.image_to_image ?? source.imageToImage;
  const inpaint = source.inpaint ?? source.inPaint;
  const regionPlan = source.region_plan ?? source.regionPlan;
  if (!semanticImageToImage(imageToImage) || !semanticInpaint(inpaint) || (regionPlan !== undefined && regionPlan !== null && !semanticRegion(regionPlan))) return undefined;
  const hasRegion = regionPlan !== undefined && regionPlan !== null;
  const hasImageToImage = imageToImage !== undefined && imageToImage !== null;
  const hasInpaint = inpaint !== undefined && inpaint !== null;
  if (hasRegion && (charactersRaw.length > 0 || hasImageToImage || hasInpaint || vibesRaw.length > 0) || hasImageToImage && hasInpaint || Array.isArray(preciseRaw) && preciseRaw.length > 0 && (hasImageToImage || hasInpaint || vibesRaw.length > 0)) return undefined;
  try {
    const mapped = mapImageSemantics(value);
    if (mapped.characters.length !== charactersRaw.length || mapped.vibes.length !== vibesRaw.length) return undefined;
    const characters = mapped.characters.map((character, index) => {
      const row = semanticRecord(charactersRaw[index])!;
      const label = typeof row.label === "string" && row.label.trim() ? row.label.trim() : undefined;
      const regionValue = row.region ?? row.normalized_region;
      const region = regionValue === undefined || regionValue === null ? undefined : normalizedBox(regionValue);
      return { ...character, ...(label ? { label } : {}), ...(region ? { region } : {}) };
    });
    return { ...mapped, characters };
  } catch {
    return undefined;
  }
}

function mapStructuredCapabilities(value: unknown): ImageStructuredCapabilities | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const source = record(value);
  const inpaintMode = source.inpaint_mode === "native" || source.inpaintMode === "native"
    ? "native"
    : source.inpaint_mode === "fallback" || source.inpaintMode === "fallback"
      ? "fallback"
      : "unsupported";
  return {
    regionLayout: boolValue(source.region_layout ?? source.regionLayout),
    regionEdit: boolValue(source.region_edit ?? source.regionEdit),
    regionOperations: array(source.region_operations ?? source.regionOperations).filter((operation): operation is import("./imageGenerationTypes").ImageRegionOperation => ["create", "keep", "move", "replace", "remove"].includes(String(operation))),
    multiCharacter: boolValue(source.multi_character ?? source.multiCharacter),
    maxCharacterPrompts: Math.max(0, Math.min(22, Math.floor(numberValue(source.max_character_prompts ?? source.maxCharacterPrompts, 0)))),
    characterPositioning: boolValue(source.character_positioning ?? source.characterPositioning),
    characterActionTags: boolValue(source.character_action_tags ?? source.characterActionTags),
    characterRegionFallback: boolValue(source.character_region_fallback ?? source.characterRegionFallback),
    regionalCharacterInpaint: boolValue(source.regional_character_inpaint ?? source.regionalCharacterInpaint),
    perCharacterNegativePrompt: boolValue(source.per_character_negative_prompt ?? source.perCharacterNegativePrompt),
    imageToImage: boolValue(source.image_to_image ?? source.imageToImage),
    inpaintMode,
    inpaintStrength: boolValue(source.inpaint_strength ?? source.inpaintStrength),
    vibeTransfer: boolValue(source.vibe_transfer ?? source.vibeTransfer),
    maxVibes: Math.max(0, Math.min(16, Math.floor(numberValue(source.max_vibes ?? source.maxVibes, 0)))),
    alphaOutput: boolValue(source.alpha_output ?? source.alphaOutput),
    ...((source.precise_reference_version ?? source.preciseReferenceVersion) === "v5" ? { preciseReferenceVersion: "v5" as const } : {}),
  };
}

/** Keep the action-tag array on the request while the shared semantics
 * serializer remains compatible with older character projections. */
function imageSemanticsRequestBody(value: ImageGenerationInput["imageSemantics"], capabilities?: ImageStructuredCapabilities): JsonRecord | undefined {
  const body = snakeImageSemantics(value, capabilities);
  if (!body || !value) return body;
  const serializedCharacters = Array.isArray(body.characters) ? body.characters : [];
  return {
    ...body,
    characters: value.characters.map((character, index) => {
      const serialized = record(serializedCharacters[index]);
      return {
        ...serialized,
        ...(character.actionTags && character.actionTags.length > 0 ? { action_tags: [...character.actionTags] } : {}),
      };
    }),
  };
}

function verification(value: unknown): ImageGenerationCapability["verification"] {
  return value === "configured" || value === "unconfigured" || value === "unverified" || value === "verified" || value === "fake" || value === "blocked" ? value : "unverified";
}

function aspectOption(value: unknown): ImageAspectRatioOption | undefined {
  if (typeof value === "string" && value.trim()) return { value: value.trim(), label: value.trim() };
  const source = record(value);
  const option = stringValue(source.value ?? source.aspect_ratio ?? source.aspectRatio ?? source.id);
  if (!option) return undefined;
  const label = stringValue(source.label, option);
  return { value: option, label, enabled: source.enabled === undefined ? undefined : boolValue(source.enabled) };
}

function aspectOptions(value: unknown): ImageAspectRatioOption[] {
  return array(value).map((item) => aspectOption(item)).filter((item): item is ImageAspectRatioOption => Boolean(item));
}

function sizePresetOption(value: unknown): ImageSizePresetOption | undefined {
  const source = record(value);
  const id = stringValue(source.id ?? source.size_preset_id ?? source.value ?? source.preset_id);
  if (!id) return undefined;
  const width = Math.floor(numberValue(source.width, 0));
  const height = Math.floor(numberValue(source.height, 0));
  if (width < 1 || height < 1) return undefined;
  return { id, label: stringValue(source.label, `${width} × ${height}`), width, height };
}

function sizePresetOptions(value: unknown): ImageSizePresetOption[] {
  return array(value).map((item) => sizePresetOption(item)).filter((item): item is ImageSizePresetOption => Boolean(item));
}

const scalar = (value: unknown): string | number | boolean | undefined =>
  typeof value === "string" || typeof value === "number" && Number.isFinite(value) || typeof value === "boolean" ? value : undefined;

function imageIssue(value: unknown): ImageAvailabilityIssue | undefined {
  if (typeof value === "string" && value.trim()) return { code: "unavailable", message: value.trim() };
  const source = record(value);
  const message = stringValue(source.message ?? source.reason ?? source.detail);
  if (!message) return undefined;
  return {
    code: stringValue(source.code ?? source.issue_code ?? source.issueCode, "unavailable"),
    message,
    action: stringValue(source.action ?? source.action_label ?? source.actionLabel) || undefined,
    retryable: source.retryable === undefined ? undefined : boolValue(source.retryable),
  };
}

function imageIssues(value: unknown): ImageAvailabilityIssue[] {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const issue = imageIssue(value);
    return issue ? [issue] : [];
  }
  return array(value).map((item) => imageIssue(item)).filter((item): item is ImageAvailabilityIssue => Boolean(item));
}

function controlOption(value: unknown): ImageControlOption | undefined {
  if (typeof value === "string" && value.trim()) return { value: value.trim(), label: value.trim() };
  const source = record(value);
  const option = stringValue(source.option_id ?? source.optionId ?? source.value ?? source.id ?? source.key);
  if (!option) return undefined;
  return {
    value: option,
    label: stringValue(source.label ?? source.name, option),
    enabled: source.enabled === undefined ? undefined : boolValue(source.enabled),
    issues: imageIssues(source.issues ?? source.availability_issues ?? source.availabilityIssues),
  };
}

function controlSpec(value: unknown): ImageControlSpec | undefined {
  const source = record(value);
  const id = stringValue(source.id ?? source.control_id ?? source.controlId ?? source.key ?? source.name);
  if (!id) return undefined;
  const rawType = stringValue(source.type ?? source.kind ?? source.control_type).toLowerCase();
  const type: ImageControlSpec["type"] = rawType === "select" || rawType === "enum" || rawType === "choice" ? "select"
    : rawType === "number" || rawType === "integer" ? "number"
      : rawType === "range" || rawType === "slider" ? "range"
        : rawType === "boolean" || rawType === "bool" || rawType === "toggle" ? "boolean"
          : rawType === "text" || rawType === "string" ? "text" : "unknown";
  const rawDefault = scalar(source.default_value ?? source.defaultValue ?? source.default);
  const rawAvailability = source.availability ?? source.quality_availability ?? source.qualityAvailability;
  const availability = rawAvailability && typeof rawAvailability === "object" && !Array.isArray(rawAvailability)
    ? { feature: stringValue(record(rawAvailability).feature) || undefined, available: boolValue(record(rawAvailability).available, true), issues: imageIssues(record(rawAvailability).issues) }
    : undefined;
  return {
    id,
    label: stringValue(source.label ?? source.title ?? source.name, id),
    type,
    options: array(source.options ?? source.values ?? source.choices).map((item) => controlOption(item)).filter((item): item is ImageControlOption => Boolean(item)),
    defaultValue: rawDefault,
    min: typeof source.min === "number" ? source.min : typeof source.minimum === "number" ? source.minimum : typeof source.min_value === "number" ? source.min_value : typeof source.minValue === "number" ? source.minValue : undefined,
    max: typeof source.max === "number" ? source.max : typeof source.maximum === "number" ? source.maximum : typeof source.max_value === "number" ? source.max_value : typeof source.maxValue === "number" ? source.maxValue : undefined,
    step: typeof source.step === "number" ? source.step : typeof source.step_size === "number" ? source.step_size : typeof source.stepSize === "number" ? source.stepSize : undefined,
    enabled: source.enabled === undefined ? undefined : boolValue(source.enabled),
    description: stringValue(source.description ?? source.help) || undefined,
    ...(availability ? { availability } : {}),
  };
}

function controlSpecs(value: unknown): ImageControlSpec[] {
  if (!value) return [];
  if (Array.isArray(value)) return value.map((item) => controlSpec(item)).filter((item): item is ImageControlSpec => Boolean(item));
  const source = record(value);
  return Object.entries(source).map(([key, item]) => {
    if (item && typeof item === "object" && !Array.isArray(item)) return controlSpec({ ...record(item), id: record(item).id ?? key });
    return controlSpec({ id: key, label: key, type: typeof item === "boolean" ? "boolean" : typeof item === "number" ? "number" : "text", default: item });
  }).filter((item): item is ImageControlSpec => Boolean(item));
}

function scalarRecord(value: unknown): Record<string, string | number | boolean> {
  const source = record(value);
  return Object.fromEntries(Object.entries(source).map(([key, item]) => [key, scalar(item)]).filter((entry): entry is [string, string | number | boolean] => entry[1] !== undefined));
}

function qualityAvailability(value: unknown): Record<string, ImageQualityAvailability> {
  const source = record(value);
  return Object.fromEntries(Object.entries(source).flatMap(([key, item]) => {
    const row = record(item);
    if (!Object.keys(row).length) return [];
    const feature = stringValue(row.feature ?? row.feature_name ?? row.featureName, key);
    if (!feature) return [];
    const issues = array(row.issues ?? row.reasons).map((issue) => {
      if (typeof issue === "string") return issue;
      const mapped = record(issue);
      return stringValue(mapped.message ?? mapped.reason ?? mapped.code);
    }).filter(Boolean);
    return [[key, {
      feature,
      available: boolValue(row.available, false),
      ...(issues.length ? { issues } : {}),
      ...(stringValue(row.reason) ? { reason: stringValue(row.reason) } : {}),
    } satisfies ImageQualityAvailability]] as const;
  }));
}

function recommendationProjection(value: unknown): NonNullable<ImageModelSelection["recommendation"]> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const source = record(value);
  const issues = array(source.issues).map((item) => {
    const issue = record(item);
    return {
      ...(stringValue(issue.code) ? { code: stringValue(issue.code) } : {}),
      ...(stringValue(issue.message ?? issue.reason ?? issue.detail) ? { message: stringValue(issue.message ?? issue.reason ?? issue.detail) } : {}),
    };
  });
  return {
    available: boolValue(source.available ?? source.recommendation_available),
    baseModelLabel: stringValue(source.base_model_label ?? source.baseModelLabel) || undefined,
    sourceRef: stringValue(source.source_ref ?? source.sourceRef) || undefined,
    resourceId: stringValue(source.resource_id ?? source.resourceId) || undefined,
    revision: stringValue(source.revision ?? source.recommendation_revision ?? source.recommendationRevision) || undefined,
    settings: scalarRecord(source.settings ?? source.recommendation_settings ?? source.recommendationSettings),
    positivePrompt: stringValue(source.positive_prompt ?? source.positivePrompt) || undefined,
    negativePrompt: stringValue(source.negative_prompt ?? source.negativePrompt) || undefined,
    issues: issues.length ? issues : undefined,
    defaultSettingsEnabled: typeof source.default_settings_enabled === "boolean" ? source.default_settings_enabled : typeof source.defaultSettingsEnabled === "boolean" ? source.defaultSettingsEnabled : undefined,
    defaultPromptEnabled: typeof source.default_prompt_enabled === "boolean" ? source.default_prompt_enabled : typeof source.defaultPromptEnabled === "boolean" ? source.defaultPromptEnabled : undefined,
  };
}

/**
 * Preserve server-declared attachment roles without teaching the browser
 * provider-specific semantics.  The composer performs the small display
 * normalization (labels/aliases) and the API remains the authority for
 * accepting or rejecting the selected role.
 */
function attachmentRoles(value: unknown): ImageModelSelection["supportedAttachmentRoles"] | undefined {
  if (Array.isArray(value)) {
    const rows = value.filter((item) => typeof item === "string" || (item && typeof item === "object" && !Array.isArray(item))) as Array<string | { id?: string; value?: string; role?: string; label?: string; description?: string }>;
    return rows.length ? rows : undefined;
  }
  if (value && typeof value === "object") return value as Record<string, unknown>;
  return undefined;
}

function loraOptions(value: unknown): NonNullable<ImageModelSelection["loraOptions"]> {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const source = record(item);
    const adapterId = stringValue(source.adapter_id ?? source.adapterId ?? source.id);
    const label = stringValue(source.label ?? source.name);
    if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(adapterId) || !label) return [];
    const preview = stringValue(source.preview_url ?? source.previewUrl);
    const recommendation = recommendationProjection(source.recommendation ?? source.recommendation_projection ?? source.recommendationProjection);
    const recommendationAvailable = source.recommendation_available ?? source.recommendationAvailable ?? recommendation?.available;
    const defaultStrength = numberValue(source.default_strength ?? source.defaultStrength, Number.NaN);
    return [{
      adapterId,
      label,
      displayName: stringValue(source.display_name ?? source.displayName) || undefined,
      category: stringValue(source.category) || undefined,
      previewUrl: preview === `/api/v1/image-generation/loras/${adapterId}/preview` ? preview : undefined,
      baseModelLabel: stringValue(source.base_model_label ?? source.baseModelLabel) || recommendation?.baseModelLabel || undefined,
      ...(Number.isFinite(defaultStrength) && defaultStrength >= -2 && defaultStrength <= 2 ? { defaultStrength } : {}),
      ...(typeof recommendationAvailable === "boolean" ? { recommendationAvailable } : {}),
      recommendationSourceRef: stringValue(source.recommendation_source_ref ?? source.recommendationSourceRef) || recommendation?.sourceRef || undefined,
      recommendationRevision: stringValue(source.recommendation_revision ?? source.recommendationRevision) || recommendation?.revision || undefined,
      ...(recommendation ? { recommendation } : {}),
    }];
  });
}

function mapFixedRecipeInputSlot(value: unknown): ImageFixedRecipeInputSlot | undefined {
  const source = record(value);
  const role = stringValue(source.role ?? source.id ?? source.value).trim();
  if (!role || !/^[a-z][a-z0-9_.-]{0,63}$/i.test(role)) return undefined;
  const imageNumber = Math.max(1, Math.floor(numberValue(source.image_number ?? source.imageNumber, 1)));
  const minItems = Math.max(0, Math.floor(numberValue(source.min_items ?? source.minItems, 1)));
  const maxItems = Math.max(minItems, Math.floor(numberValue(source.max_items ?? source.maxItems, 1)));
  return {
    role,
    label: stringValue(source.label ?? source.name, role),
    description: stringValue(source.description ?? source.help),
    imageNumber,
    required: source.required === undefined ? true : boolValue(source.required),
    minItems,
    maxItems,
  };
}

/** Normalize snake_case / camelCase catalog fixed_recipe projections. */
function mapFixedRecipe(value: unknown): ImageFixedRecipe | null | undefined {
  if (value === null) return null;
  if (value === undefined) return undefined;
  const source = record(value);
  const recipeId = stringValue(source.recipe_id ?? source.recipeId);
  const prompt = stringValue(source.prompt);
  if (!recipeId || !prompt) return undefined;
  const params = record(source.fixed_parameters ?? source.fixedParameters);
  const inputSlots = array(source.input_slots ?? source.inputSlots)
    .map((item) => mapFixedRecipeInputSlot(item))
    .filter((item): item is ImageFixedRecipeInputSlot => Boolean(item));
  const notices = array(source.notices).map((item) => stringValue(item).trim()).filter(Boolean);
  return {
    recipeId,
    prompt,
    promptEditable: boolValue(source.prompt_editable ?? source.promptEditable, false),
    inputSlots,
    fixedParameters: {
      loraStrength: numberValue(params.lora_strength ?? params.loraStrength, 1),
      scale: numberValue(params.scale, 3),
    },
    notices,
  };
}

function mapSelection(value: unknown, context: { group?: string; engineLabel?: string; familyLabel?: string; engineId?: string; familyId?: string; providerFamily?: string } = {}, index = 0): ImageModelSelection | undefined {
  const source = record(value);
  // A hierarchy descriptor's plain `id` is not an executable selection. Only
  // the server-issued flattened selection ID may become a picker option.
  const id = stringValue(source.image_model_selection_id ?? source.imageModelSelectionId ?? source.selection_id ?? source.selectionId);
  if (!id) return undefined;
  const engineLabel = stringValue(source.engine_label ?? source.engineLabel ?? source.engine_name ?? source.engineName, context.engineLabel);
  const familyLabel = stringValue(source.family_label ?? source.familyLabel ?? source.family_name ?? source.familyName, context.familyLabel);
  const modelLabel = stringValue(source.model_label ?? source.modelLabel ?? source.model_name ?? source.modelName ?? source.checkpoint_label ?? source.checkpointName);
  const label = stringValue(source.label ?? source.display_name ?? source.displayName ?? source.name, modelLabel || familyLabel || engineLabel || `Image model ${index + 1}`);
  const providerFamily = stringValue(source.provider_family ?? source.providerFamily, context.providerFamily) || undefined;
  const providerGroupLabel = providerFamily === "chatgpt" ? "ChatGPT" : providerFamily === "gemini" ? "Gemini" : providerFamily;
  const group = stringValue(source.group ?? source.group_label ?? source.groupLabel) || providerGroupLabel || [engineLabel, familyLabel].filter(Boolean).join(" / ") || context.group;
  const defaults = scalarRecord(source.defaults ?? source.default_settings ?? source.defaultSettings);
  const controls = controlSpecs(source.controls ?? source.control_specs ?? source.controlSpecs);
  for (const control of controls) if (defaults[control.id] === undefined && control.defaultValue !== undefined) defaults[control.id] = control.defaultValue;
  const available = source.available === undefined ? source.enabled === undefined ? imageIssues(source.issues ?? source.availability_issues).length === 0 : boolValue(source.enabled) : boolValue(source.available);
  const meteredReferenceRaw = source.generic_reference_requires_metered_confirmation ?? source.genericReferenceRequiresMeteredConfirmation;
  const requiresMeteredRaw = source.requires_metered_confirmation ?? source.requiresMeteredConfirmation;
  const transportRaw = source.transport;
  const transport = transportRaw === "browser" || transportRaw === "api" || transportRaw === "local" ? transportRaw : undefined;
  const defaultForProviderRaw = source.default_for_provider ?? source.defaultForProvider;
  const supportedRolesRaw = source.supported_attachment_roles ?? source.supportedAttachmentRoles ?? source.attachment_roles ?? source.attachmentRoles ?? source.supported_binding_roles ?? source.supportedBindingRoles;
  const inputRolesRaw = source.input_roles ?? source.inputRoles ?? source.supported_binding_roles ?? source.supportedBindingRoles ?? source.binding_roles ?? source.bindingRoles;
  const fixedRecipe = mapFixedRecipe(source.fixed_recipe ?? source.fixedRecipe);
  const recommendation = recommendationProjection(source.recommendation ?? source.recommendation_projection ?? source.recommendationProjection);
  const recommendationAvailable = source.recommendation_available ?? source.recommendationAvailable ?? recommendation?.available;
  const qualityAvailabilityMap = qualityAvailability(source.quality_availability ?? source.qualityAvailability);
  const featureFlags = array(source.feature_flags ?? source.featureFlags)
    .filter((item): item is string => typeof item === "string" && item.trim().length > 0);
  const sizePresets = sizePresetOptions(source.size_presets ?? source.sizePresets);
  return {
    imageModelSelectionId: id,
    label,
    group,
    engineLabel: engineLabel || undefined,
    familyLabel: familyLabel || undefined,
    modelLabel: modelLabel || undefined,
    engineId: stringValue(source.engine_id ?? source.engineId, context.engineId) || undefined,
    familyId: stringValue(source.family_id ?? source.familyId, context.familyId) || undefined,
    modelId: stringValue(source.model_id ?? source.modelId) || undefined,
    executorKind: stringValue(source.executor_kind ?? source.executorKind) || undefined,
    transport,
    providerFamily,
    defaultForProvider: typeof defaultForProviderRaw === "boolean" ? defaultForProviderRaw : undefined,
    available,
    issues: imageIssues(source.issues ?? source.availability_issues ?? source.availabilityIssues ?? source.reason),
    controls,
    defaults,
    operationDefaults: Object.fromEntries(Object.entries(record(source.operation_defaults ?? source.operationDefaults)).map(([operation, values]) => [operation, scalarRecord(values)])),
    maxInputAssets: (source.max_input_assets ?? source.maxInputAssets ?? source._max_input_assets) === undefined ? undefined : Math.max(0, Math.min(MAX_TOTAL_INPUT_ASSETS, Math.floor(numberValue(source.max_input_assets ?? source.maxInputAssets ?? source._max_input_assets, 0)))),
    maxReferenceAssets: (source.max_reference_assets ?? source.maxReferenceAssets) === undefined ? undefined : Math.max(0, Math.min(MAX_GENERIC_REFERENCE_ASSETS, Math.floor(numberValue(source.max_reference_assets ?? source.maxReferenceAssets, 0)))),
    genericReferenceRequiresMeteredConfirmation: typeof meteredReferenceRaw === "boolean" ? meteredReferenceRaw : undefined,
    requiresMeteredConfirmation: typeof requiresMeteredRaw === "boolean" ? requiresMeteredRaw : undefined,
    ...(attachmentRoles(supportedRolesRaw) ? { supportedAttachmentRoles: attachmentRoles(supportedRolesRaw) } : {}),
    ...(attachmentRoles(inputRolesRaw) ? { inputRoles: attachmentRoles(inputRolesRaw) } : {}),
    loraOptions: loraOptions(source.lora_options ?? source.loraOptions),
    maxLoras: (source.max_loras ?? source.maxLoras) === undefined ? undefined : Math.max(0, Math.min(4, Math.floor(numberValue(source.max_loras ?? source.maxLoras, 0)))),
    loraSelectionRequired: typeof (source.lora_selection_required ?? source.loraSelectionRequired) === "boolean"
      ? Boolean(source.lora_selection_required ?? source.loraSelectionRequired)
      : undefined,
    baseModelLabel: stringValue(source.base_model_label ?? source.baseModelLabel) || recommendation?.baseModelLabel || undefined,
    ...(typeof recommendationAvailable === "boolean" ? { recommendationAvailable } : {}),
    recommendationSourceRef: stringValue(source.recommendation_source_ref ?? source.recommendationSourceRef) || recommendation?.sourceRef || undefined,
    recommendationRevision: stringValue(source.recommendation_revision ?? source.recommendationRevision) || recommendation?.revision || undefined,
    ...(recommendation ? { recommendation } : {}),
    ...(Object.keys(qualityAvailabilityMap).length ? { qualityAvailability: qualityAvailabilityMap } : {}),
    structuredCapabilities: mapStructuredCapabilities(source.structured_capabilities ?? source.structuredCapabilities),
    ...(fixedRecipe !== undefined ? { fixedRecipe } : {}),
    ...(stringValue(source.workflow_key ?? source.workflowKey) ? { workflowKey: stringValue(source.workflow_key ?? source.workflowKey) } : {}),
    ...(stringValue(source.workflow_version_id ?? source.workflowVersionId) ? { workflowVersionId: stringValue(source.workflow_version_id ?? source.workflowVersionId) } : {}),
    ...(featureFlags.length ? { featureFlags: Array.from(new Set(featureFlags)) } : {}),
    ...(sizePresets.length ? { sizePresets } : {}),
  };
}

/** Flatten all known catalog response shapes into one executable selector. */
function flattenCatalogSelections(raw: BackendImageCatalogResponse): ImageModelSelection[] {
  const result: ImageModelSelection[] = [];
  const add = (value: unknown, context?: Parameters<typeof mapSelection>[1]) => {
    const direct = mapSelection(value, context, result.length);
    if (direct) { result.push(direct); return; }
    const source = record(value);
    const nextContext = {
      group: stringValue(source.group ?? source.group_label ?? source.groupLabel) || context?.group,
      engineLabel: stringValue(source.engine_label ?? source.engineLabel ?? source.label ?? source.name) || context?.engineLabel,
      familyLabel: stringValue(source.family_label ?? source.familyLabel) || context?.familyLabel,
      engineId: stringValue(source.engine_id ?? source.engineId) || context?.engineId,
      familyId: stringValue(source.family_id ?? source.familyId) || context?.familyId,
      providerFamily: stringValue(source.provider_family ?? source.providerFamily) || context?.providerFamily,
    };
    const children = source.selections ?? source.options ?? source.image_model_selections ?? source.models ?? source.families;
    if (Array.isArray(children)) children.forEach((child) => add(child, nextContext));
  };
  const directValues = raw.selections ?? raw.image_model_selections ?? raw.options;
  if (Array.isArray(directValues)) directValues.forEach((item) => add(item));
  const engines = array(raw.engines);
  engines.forEach((engine) => add(engine));
  const families = array(raw.families);
  families.forEach((family) => add(family));
  const models = array(raw.models);
  models.forEach((model) => add(model));
  // The production catalog can expose the same executable selection in both
  // the flattened `selections` projection and the hierarchy's `models`
  // projection.  The flattened entry owns policy fields such as the generic
  // reference billing flag; a later hierarchy descriptor may omit those
  // fields.  Do not let that duplicate erase a known value (or other richer
  // metadata) while still allowing a sparse first descriptor to be enriched.
  const byId = new Map<string, ImageModelSelection>();
  for (const item of result) {
    const previous = byId.get(item.imageModelSelectionId);
    if (!previous) {
      byId.set(item.imageModelSelectionId, item);
      continue;
    }
    byId.set(item.imageModelSelectionId, {
      ...previous,
      group: previous.group ?? item.group,
      engineLabel: previous.engineLabel ?? item.engineLabel,
      familyLabel: previous.familyLabel ?? item.familyLabel,
      modelLabel: previous.modelLabel ?? item.modelLabel,
      engineId: previous.engineId ?? item.engineId,
      familyId: previous.familyId ?? item.familyId,
      modelId: previous.modelId ?? item.modelId,
      executorKind: previous.executorKind ?? item.executorKind,
      transport: previous.transport ?? item.transport,
      providerFamily: previous.providerFamily ?? item.providerFamily,
      defaultForProvider: previous.defaultForProvider ?? item.defaultForProvider,
      // The first (flattened) projection is authoritative when both expose a
      // boolean.  Optional policy/capacity fields are filled only when absent.
      available: previous.available,
      issues: previous.issues.length > 0 ? previous.issues : item.issues,
      controls: previous.controls.length > 0 ? previous.controls : item.controls,
      defaults: Object.keys(previous.defaults).length > 0 ? previous.defaults : item.defaults,
      maxInputAssets: previous.maxInputAssets ?? item.maxInputAssets,
      maxReferenceAssets: previous.maxReferenceAssets ?? item.maxReferenceAssets,
      genericReferenceRequiresMeteredConfirmation: previous.genericReferenceRequiresMeteredConfirmation ?? item.genericReferenceRequiresMeteredConfirmation,
      requiresMeteredConfirmation: previous.requiresMeteredConfirmation ?? item.requiresMeteredConfirmation,
      supportedAttachmentRoles: previous.supportedAttachmentRoles ?? item.supportedAttachmentRoles,
      inputRoles: previous.inputRoles ?? item.inputRoles,
      baseModelLabel: previous.baseModelLabel ?? item.baseModelLabel,
      recommendationAvailable: previous.recommendationAvailable ?? item.recommendationAvailable,
      recommendationSourceRef: previous.recommendationSourceRef ?? item.recommendationSourceRef,
      recommendationRevision: previous.recommendationRevision ?? item.recommendationRevision,
      recommendation: previous.recommendation ?? item.recommendation,
      qualityAvailability: Object.keys(previous.qualityAvailability ?? {}).length ? previous.qualityAvailability : item.qualityAvailability,
      structuredCapabilities: previous.structuredCapabilities ?? item.structuredCapabilities,
      fixedRecipe: previous.fixedRecipe !== undefined ? previous.fixedRecipe : item.fixedRecipe,
      workflowKey: previous.workflowKey ?? item.workflowKey,
      workflowVersionId: previous.workflowVersionId ?? item.workflowVersionId,
      featureFlags: previous.featureFlags ?? item.featureFlags,
      sizePresets: previous.sizePresets ?? item.sizePresets,
    });
  }
  return Array.from(byId.values());
}

function mapImageCatalog(raw: BackendImageCatalogResponse): ImageGenerationCatalog {
  const selections = flattenCatalogSelections(raw);
  const descriptors = (values: unknown[], idKeys: string[]) => new Map(values.map((value) => {
    const source = record(value);
    const id = idKeys.map((key) => source[key]).map((item) => stringValue(item)).find(Boolean) ?? "";
    return [id, source] as const;
  }).filter(([id]) => Boolean(id)));
  const engines = descriptors(array(raw.engines), ["engine_id", "engineId", "id"]);
  const families = descriptors(array(raw.families), ["family_id", "familyId", "id"]);
  const models = descriptors(array(raw.models), ["model_id", "modelId", "id"]);
  const enrichedSelections = selections.map((item) => {
    const engine = item.engineId ? engines.get(item.engineId) : undefined;
    const family = item.familyId ? families.get(item.familyId) : undefined;
    const model = item.modelId ? models.get(item.modelId) : undefined;
    const engineLabel = item.engineLabel ?? (stringValue(engine?.label ?? engine?.name) || undefined);
    const familyLabel = item.familyLabel ?? (stringValue(family?.label ?? family?.name) || undefined);
    const modelLabel = item.modelLabel ?? (stringValue(model?.label ?? model?.name) || undefined);
    return { ...item, engineLabel, familyLabel, modelLabel, group: item.group || [engineLabel, familyLabel].filter(Boolean).join(" / ") || undefined };
  });
  return {
    selections: enrichedSelections,
    engines: array(raw.engines).map((item) => record(item)),
    families: array(raw.families).map((item) => record(item)),
    models: array(raw.models).map((item) => record(item)),
    controls: controlSpecs(raw.controls),
    defaults: scalarRecord(raw.defaults),
    available: raw.available === undefined ? raw.enabled === undefined ? enrichedSelections.some((item) => item.available) : boolValue(raw.enabled) : boolValue(raw.available),
    issues: imageIssues(raw.issues),
    ...(typeof (raw.requires_metered_confirmation ?? raw.requiresMeteredConfirmation) === "boolean" ? { requiresMeteredConfirmation: Boolean(raw.requires_metered_confirmation ?? raw.requiresMeteredConfirmation) } : {}),
    ...(raw.provider_defaults ?? raw.providerDefaults ? { providerDefaults: Object.fromEntries(Object.entries(record(raw.provider_defaults ?? raw.providerDefaults)).map(([key, value]) => [key, stringValue(value)]).filter((entry): entry is [string, string] => Boolean(entry[1]))) } : {}),
    ...(stringValue(raw.preferred_provider_family ?? raw.preferredProviderFamily) ? { preferredProviderFamily: stringValue(raw.preferred_provider_family ?? raw.preferredProviderFamily) } : {}),
    serverTime: stringValue(raw.server_time ?? raw.serverTime ?? raw.refreshed_at, new Date().toISOString()),
  };
}

function mapCapability(raw: BackendImageCapability, index: number): ImageGenerationCapability {
  const state = verification(raw.verification ?? raw.verification_status ?? raw.status);
  return {
    capabilityId: stringValue(raw.capability_id ?? raw.id ?? raw.key, `image_generation_${index + 1}`),
    label: stringValue(raw.label, "Image generation"),
    enabled: boolValue(raw.enabled ?? raw.available, state === "configured" || state === "verified"),
    configured: raw.configured === undefined ? undefined : boolValue(raw.configured),
    verification: state,
    aspectRatios: aspectOptions(raw.aspect_ratios ?? raw.supported_aspect_ratios),
    maxInputAssets: Math.max(0, Math.min(MAX_TOTAL_INPUT_ASSETS, Math.floor(numberValue(raw.max_input_assets, MAX_TOTAL_INPUT_ASSETS)))),
    maxReferenceAssets: raw.max_reference_assets === undefined
      ? undefined
      : Math.max(0, Math.min(MAX_GENERIC_REFERENCE_ASSETS, Math.floor(numberValue(raw.max_reference_assets, 0)))),
    ...(attachmentRoles(raw.supported_attachment_roles ?? raw.supportedAttachmentRoles ?? raw.attachment_roles ?? raw.attachmentRoles ?? raw.supported_binding_roles ?? raw.supportedBindingRoles) ? { supportedAttachmentRoles: attachmentRoles(raw.supported_attachment_roles ?? raw.supportedAttachmentRoles ?? raw.attachment_roles ?? raw.attachmentRoles ?? raw.supported_binding_roles ?? raw.supportedBindingRoles) } : {}),
    ...(attachmentRoles(raw.input_roles ?? raw.inputRoles) ? { inputRoles: attachmentRoles(raw.input_roles ?? raw.inputRoles) } : {}),
    structuredCapabilities: mapStructuredCapabilities(raw.structured_capabilities),
    singleImageOnly: raw.single_image_only === undefined ? false : boolValue(raw.single_image_only),
    freeTierProfile: raw.free_tier_profile === "opus_normal" || raw.free_tier_profile === "v5_curated" || raw.free_tier_profile === "v5_full" ? raw.free_tier_profile : "legacy",
    defaultSteps: Math.max(0, Math.floor(numberValue(raw.default_steps, 0))),
    baseImageFreeEligible: raw.base_image_free_eligible === undefined ? false : boolValue(raw.base_image_free_eligible),
    defaultWidth: Math.max(1, Math.floor(numberValue(raw.default_width, 1024))),
    defaultHeight: Math.max(1, Math.floor(numberValue(raw.default_height, 1024))),
    sizePresets: sizePresetOptions(raw.size_presets),
    customSize: raw.custom_size === undefined ? false : boolValue(raw.custom_size),
    requiresMeteredConfirmation: raw.requires_metered_confirmation === undefined ? false : boolValue(raw.requires_metered_confirmation),
    sizeAlignment: Math.max(1, Math.floor(numberValue(raw.size_alignment, 1))),
    minWidth: Math.max(1, Math.floor(numberValue(raw.min_width, 1))),
    maxWidth: Math.max(1, Math.floor(numberValue(raw.max_width, 8192))),
    minHeight: Math.max(1, Math.floor(numberValue(raw.min_height, 1))),
    maxHeight: Math.max(1, Math.floor(numberValue(raw.max_height, 8192))),
    maxPixels: Math.max(1, Math.floor(numberValue(raw.max_pixels, 67_108_864))),
  };
}

function mapCapabilities(raw: BackendImageCapabilitiesResponse): ImageGenerationCapabilities {
  const capabilities = array(raw.capabilities).map((value, index) => mapCapability(record(value) as BackendImageCapability, index));
  const first = capabilities.find((item) => item.enabled) ?? capabilities[0];
  const topRatios = aspectOptions(raw.supported_aspect_ratios ?? raw.aspect_ratios);
  const aspectRatios = topRatios.length ? topRatios : first?.aspectRatios ?? [];
  const maxInputAssets = Math.max(0, Math.min(MAX_TOTAL_INPUT_ASSETS, Math.floor(numberValue(raw.max_input_assets ?? raw.maxInputAssets, first?.maxInputAssets ?? MAX_TOTAL_INPUT_ASSETS))));
  const maxReferenceAssets = raw.max_reference_assets === undefined && raw.maxReferenceAssets === undefined
    ? first?.maxReferenceAssets
    : Math.max(0, Math.min(MAX_GENERIC_REFERENCE_ASSETS, Math.floor(numberValue(raw.max_reference_assets ?? raw.maxReferenceAssets, 0))));
  const structuredCapabilities = mapStructuredCapabilities(
    raw.structured_capabilities ?? raw.structuredCapabilities ?? first?.structuredCapabilities,
  );
  const supportedAttachmentRoles = attachmentRoles(raw.supported_attachment_roles ?? raw.supportedAttachmentRoles ?? first?.supportedAttachmentRoles);
  const inputRoles = attachmentRoles(raw.input_roles ?? raw.inputRoles ?? first?.inputRoles);
  const singleImageOnly = raw.single_image_only === undefined ? first?.singleImageOnly ?? false : boolValue(raw.single_image_only);
  const freeTierProfile = raw.free_tier_profile === "opus_normal" || raw.free_tier_profile === "v5_curated" || raw.free_tier_profile === "v5_full" ? raw.free_tier_profile : first?.freeTierProfile ?? "legacy";
  const defaultSteps = Math.max(0, Math.floor(numberValue(raw.default_steps, first?.defaultSteps ?? 0)));
  const baseImageFreeEligible = raw.base_image_free_eligible === undefined ? first?.baseImageFreeEligible ?? false : boolValue(raw.base_image_free_eligible);
  const defaultWidth = Math.max(1, Math.floor(numberValue(raw.default_width, first?.defaultWidth ?? 1024)));
  const defaultHeight = Math.max(1, Math.floor(numberValue(raw.default_height, first?.defaultHeight ?? 1024)));
  const topPresets = sizePresetOptions(raw.size_presets);
  const sizePresets = topPresets.length ? topPresets : first?.sizePresets ?? [];
  const customSize = raw.custom_size === undefined ? first?.customSize ?? false : boolValue(raw.custom_size);
  const requiresMeteredConfirmation = raw.requires_metered_confirmation === undefined ? first?.requiresMeteredConfirmation ?? false : boolValue(raw.requires_metered_confirmation);
  const sizeAlignment = Math.max(1, Math.floor(numberValue(raw.size_alignment, first?.sizeAlignment ?? 1)));
  const minWidth = Math.max(1, Math.floor(numberValue(raw.min_width, first?.minWidth ?? 1)));
  const maxWidth = Math.max(1, Math.floor(numberValue(raw.max_width, first?.maxWidth ?? 8192)));
  const minHeight = Math.max(1, Math.floor(numberValue(raw.min_height, first?.minHeight ?? 1)));
  const maxHeight = Math.max(1, Math.floor(numberValue(raw.max_height, first?.maxHeight ?? 8192)));
  const maxPixels = Math.max(1, Math.floor(numberValue(raw.max_pixels, first?.maxPixels ?? 67_108_864)));
  const enabled = raw.enabled === undefined ? capabilities.some((item) => item.enabled) : boolValue(raw.enabled);
  const available = raw.available === undefined ? enabled : boolValue(raw.available);
  const configured = raw.configured === undefined ? undefined : boolValue(raw.configured);
  return {
    enabled,
    available,
    configured,
    maxInputAssets,
    maxReferenceAssets,
    ...(supportedAttachmentRoles ? { supportedAttachmentRoles } : {}),
    ...(inputRoles ? { inputRoles } : {}),
    structuredCapabilities,
    singleImageOnly,
    freeTierProfile,
    defaultSteps,
    baseImageFreeEligible,
    defaultWidth,
    defaultHeight,
    aspectRatios,
    sizePresets,
    customSize,
    requiresMeteredConfirmation,
    sizeAlignment,
    minWidth,
    maxWidth,
    minHeight,
    maxHeight,
    maxPixels,
    capabilities,
    refreshedAt: stringValue(raw.server_time ?? raw.refreshed_at, new Date().toISOString()),
  };
}

function normalizeStatus(value: unknown): JobStatus {
  if (value === "canceled") return "cancelled";
  if (value === "cancel_requested") return "queued";
  if (value === "draft" || value === "queued" || value === "claimed" || value === "running" || value === "output_pending" || value === "succeeded" || value === "cancelled" || value === "failed" || value === "quarantined") return value;
  return "failed";
}

function safeAssetMediaUrl(value: unknown, suffix: "content" | "thumbnail" | "poster"): string {
  if (typeof value !== "string" || !value) return "";
  try {
    const parsed = new URL(value, "http://studio.local");
    if (parsed.origin !== "http://studio.local" || !new RegExp(`^\\/api\\/v1\\/assets\\/ast_[A-Za-z0-9_-]+\\/${suffix}$`).test(parsed.pathname) || parsed.search || parsed.hash) return "";
    return parsed.pathname;
  } catch {
    return "";
  }
}

function canonicalAssetUrl(assetId: string | undefined, suffix: "content" | "thumbnail" | "poster" = "content"): string {
  return assetId && /^ast_[A-Za-z0-9_-]+$/.test(assetId) ? `/api/v1/assets/${assetId}/${suffix}` : "";
}

function mapLoraSelectionSnapshot(value: unknown): ImageLoraSelectionSnapshot | undefined {
  const source = record(value);
  const adapterId = stringValue(source.adapter_id ?? source.adapterId ?? source.id);
  if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(adapterId)) return undefined;
  const strength = numberValue(source.strength, Number.NaN);
  return {
    adapterId,
    ...(Number.isFinite(strength) ? { strength } : {}),
    // The enabled field was added after the original LoRA snapshot contract;
    // old rows are therefore interpreted as enabled.
    enabled: source.enabled === false ? false : true,
    ...(typeof (source.settings_enabled ?? source.settingsEnabled) === "boolean" ? { settingsEnabled: Boolean(source.settings_enabled ?? source.settingsEnabled) } : {}),
    ...(typeof (source.prompt_enabled ?? source.promptEnabled) === "boolean" ? { promptEnabled: Boolean(source.prompt_enabled ?? source.promptEnabled) } : {}),
  };
}

function mapRecommendationTraceSnapshot(value: unknown): ImageRecommendationTraceSnapshot | undefined {
  const source = record(value);
  const resourceId = stringValue(source.resource_id ?? source.resourceId);
  const resourceKind = stringValue(source.resource_kind ?? source.resourceKind);
  if (!resourceId || !resourceKind) return undefined;
  const settingsApplied = scalarRecord(source.settings_applied ?? source.settingsApplied);
  return {
    order: typeof (source.order) === "number" && Number.isFinite(source.order) ? source.order : undefined,
    resourceKind,
    resourceId,
    revision: stringValue(source.revision) || undefined,
    settingsEnabled: typeof (source.settings_enabled ?? source.settingsEnabled) === "boolean" ? Boolean(source.settings_enabled ?? source.settingsEnabled) : undefined,
    promptEnabled: typeof (source.prompt_enabled ?? source.promptEnabled) === "boolean" ? Boolean(source.prompt_enabled ?? source.promptEnabled) : undefined,
    effectiveSettingsEnabled: typeof (source.effective_settings_enabled ?? source.effectiveSettingsEnabled) === "boolean" ? Boolean(source.effective_settings_enabled ?? source.effectiveSettingsEnabled) : undefined,
    effectivePromptEnabled: typeof (source.effective_prompt_enabled ?? source.effectivePromptEnabled) === "boolean" ? Boolean(source.effective_prompt_enabled ?? source.effectivePromptEnabled) : undefined,
    settingsApplied,
    positiveOverlay: stringValue(source.positive_overlay ?? source.positiveOverlay) || undefined,
    negativeOverlay: stringValue(source.negative_overlay ?? source.negativeOverlay) || undefined,
    ignoredReasons: array(source.ignored_reasons ?? source.ignoredReasons).filter((item): item is string => typeof item === "string"),
    sourceRef: stringValue(source.source_ref ?? source.sourceRef) || undefined,
  };
}

function mapPostprocessSnapshot(value: unknown): ImagePostprocessSnapshot | undefined {
  const outer = record(value);
  const source = record(outer.image_postprocess ?? outer.imagePostprocess ?? value);
  const operation = stringValue(source.operation);
  const status = stringValue(source.status);
  const detector = stringValue(source.detector);
  const presetId = stringValue(source.preset_id ?? source.presetId);
  const blockSize = numberValue(source.block_size ?? source.blockSize, Number.NaN);
  const sourceChecksum = stringValue(source.source_checksum ?? source.sourceChecksum);
  const outputChecksum = stringValue(source.output_checksum ?? source.outputChecksum);
  const stepOrder = array(source.step_order ?? source.stepOrder).filter((item): item is string => typeof item === "string");
  if (!operation && !status && !detector && !presetId && !Number.isFinite(blockSize) && !sourceChecksum && !outputChecksum && !stepOrder.length) return undefined;
  return {
    operation: operation || undefined,
    status: status || undefined,
    detector: detector || undefined,
    presetId: presetId || undefined,
    ...(Number.isFinite(blockSize) ? { blockSize } : {}),
    sourceChecksum: sourceChecksum || undefined,
    outputChecksum: outputChecksum || undefined,
    stepOrder: stepOrder.length ? stepOrder : undefined,
  };
}

export function mapImageGenerationSnapshot(raw: unknown): ImageGenerationSnapshotProjection | undefined {
  const source = record(raw);
  const selection = record(source.image_selection ?? source.imageSelection ?? source.selection);
  const nestedSettings = record(source.settings ?? source.generation_settings ?? source.generationSettings ?? selection.settings);
  const settings: Record<string, string | number | boolean> = {};
  const scalar = (value: unknown): value is string | number | boolean =>
    typeof value === "string" || (typeof value === "number" && Number.isFinite(value)) || typeof value === "boolean";
  const aliases: Array<[string, string[]]> = [
    ["seed", ["seed"]],
    ["steps", ["steps"]],
    ["cfg", ["cfg", "cfg_scale", "guidance", "scale"]],
    ["sampler_name", ["sampler_name", "sampler"]],
    ["scheduler", ["scheduler"]],
    ["width", ["width"]],
    ["height", ["height"]],
    ["denoise", ["denoise"]],
    ["size_preset_id", ["size_preset_id", "sizePresetId"]],
    ["aspect_ratio", ["aspect_ratio", "aspectRatio"]],
    ["resolution", ["resolution"]],
    ["grounding", ["grounding"]],
    ["safety_tolerance", ["safety_tolerance", "safetyTolerance"]],
    ["version", ["version"]],
    ["quality", ["quality"]],
    ["output_format", ["output_format", "outputFormat"]],
    ...[
      "hires_enabled", "hires_scale_by", "hires_upscale_method", "hires_steps", "hires_cfg", "hires_sampler_name", "hires_scheduler", "hires_denoise",
      "face_detailer_enabled", "hand_detailer_enabled", "controlnet_enabled", "controlnet_model_id", "controlnet_preprocessor", "controlnet_strength", "controlnet_start_percent", "controlnet_end_percent", "auto_mosaic_enabled",
      "prompt_upsampling_enabled", "face_refine_enabled", "hand_refine_enabled",
      "regional_local_refine_enabled", "regional_local_refine_denoise",
    ].map((key): [string, string[]] => [key, [key]]),
    ...IMAGE_REFERENCE_SETTING_IDS.map((key): [string, string[]] => [key, [key]]),
  ];
  aliases.forEach(([canonical, keys]) => {
    const value = keys.map(key => nestedSettings[key] ?? source[key]).find(scalar);
    if (value !== undefined) settings[canonical] = value;
  });
  const rawInputIds = source.input_asset_ids ?? source.inputAssetIds;
  const rawRoles = record(source.attachment_roles ?? source.attachmentRoles);
  const rawChecksums = record(source.input_asset_checksums ?? source.inputAssetChecksums);
  const inputAssetIds = Array.isArray(rawInputIds) && rawInputIds.every((id) => typeof id === "string" && /^ast_[A-Za-z0-9_-]+$/.test(id)) ? rawInputIds as string[] : undefined;
  const snapshotRoles = inputAssetIds && Object.fromEntries(inputAssetIds.flatMap((id) => rawRoles[id] === "reference" || rawRoles[id] === "pose_structure" ? [[id, rawRoles[id] as string]] : []));
  const snapshotChecksums = inputAssetIds && Object.fromEntries(inputAssetIds.flatMap((id) => typeof rawChecksums[id] === "string" && /^[a-f0-9]{64}$/i.test(rawChecksums[id] as string) ? [[id, rawChecksums[id] as string]] : []));
  const modelSelectionId = stringValue(source.model_selection_id ?? source.modelSelectionId ?? selection.image_model_selection_id ?? selection.imageModelSelectionId) || undefined;
  const rawPresetIds = source.preset_ids ?? source.presetIds;
  const hasPresetIds = Array.isArray(rawPresetIds);
  const presetIds = array(rawPresetIds).filter((value): value is string => typeof value === "string" && /^pst_[A-Za-z0-9_-]+$/.test(value));
  const prompt = stringValue(source.prompt) || undefined;
  const negativePrompt = typeof source.negative_prompt === "string" ? source.negative_prompt : typeof source.negativePrompt === "string" ? source.negativePrompt : undefined;
  const draftPrompt = typeof source.draft_positive_prompt === "string" ? source.draft_positive_prompt : typeof source.draft_prompt === "string" ? source.draft_prompt : typeof source.draftPositivePrompt === "string" ? source.draftPositivePrompt : typeof source.draftPrompt === "string" ? source.draftPrompt : undefined;
  const draftNegativePrompt = typeof source.draft_negative_prompt === "string" ? source.draft_negative_prompt : typeof source.draftNegativePrompt === "string" ? source.draftNegativePrompt : undefined;
  const generationResult = record(source.generation_result ?? source.generationResult);
  const flux3Receipt = record(source.flux3_klein ?? source.flux3Klein ?? generationResult.flux3_klein ?? generationResult.flux3_klein_prompt);
  const originalPrompt = stringValue(
    source.original_prompt
      ?? source.originalPrompt
      ?? source.source_prompt
      ?? source.sourcePrompt
      ?? flux3Receipt.original_prompt
      ?? flux3Receipt.originalPrompt,
  ) || undefined;
  const expandedPrompt = stringValue(
    source.expanded_prompt
      ?? source.expandedPrompt
      ?? source.actual_prompt
      ?? source.actualPrompt
      ?? flux3Receipt.expanded_prompt
      ?? flux3Receipt.expandedPrompt,
  ) || undefined;
  const promptUpsamplingRaw = source.prompt_upsampling_enabled
    ?? source.promptUpsamplingEnabled
    ?? nestedSettings.prompt_upsampling_enabled
    ?? nestedSettings.promptUpsamplingEnabled
    ?? flux3Receipt.prompt_upsampling_enabled
    ?? flux3Receipt.promptUpsamplingEnabled;
  const promptUpsamplingEnabled = typeof promptUpsamplingRaw === "boolean" ? promptUpsamplingRaw : undefined;
  const promptUpsamplerModel = stringValue(
    source.prompt_upsampler_model
      ?? source.promptUpsamplerModel
      ?? source.upsampler_model
      ?? source.upsamplerModel
      ?? source.upsampler_model_id
      ?? source.upsamplerModelId
      ?? flux3Receipt.prompt_upsampler_model
      ?? flux3Receipt.promptUpsamplerModel,
  ) || undefined;
  const workflowKey = stringValue(source.workflow_key ?? source.workflowKey ?? flux3Receipt.workflow_key ?? flux3Receipt.workflowKey) || undefined;
  const workflowVersionId = stringValue(source.workflow_version_id ?? source.workflowVersionId ?? flux3Receipt.workflow_version_id ?? flux3Receipt.workflowVersionId) || undefined;
  const imageSave = normalizeImageSaveSettings(source.image_save ?? source.imageSave ?? nestedSettings.image_save ?? nestedSettings.imageSave);
  const referencePatchIdentity = mapImageReferencePatchIdentity(
    source.reference_patch_identity ?? source.referencePatchIdentity,
    typeof settings.reference_patch_id === "string" ? settings.reference_patch_id : undefined,
  );
  const hasImageSemantics = Object.prototype.hasOwnProperty.call(source, "image_semantics") || Object.prototype.hasOwnProperty.call(source, "imageSemantics");
  const imageSemantics = hasImageSemantics
    ? mapImageGenerationHistorySemantics(Object.prototype.hasOwnProperty.call(source, "image_semantics") ? source.image_semantics : source.imageSemantics)
    : undefined;
  const loraSelections: ImageLoraSelectionSnapshot[] = [];
  const rawLoraSelections = source.lora_selections ?? source.loraSelections ?? nestedSettings.lora_selections ?? nestedSettings.loraSelections ?? selection.lora_selections ?? selection.loraSelections;
  const hasLoraSelections = Array.isArray(rawLoraSelections);
  const addLoraSelection = (value: unknown) => {
    const mapped = mapLoraSelectionSnapshot(value);
    if (mapped && !loraSelections.some((item) => item.adapterId === mapped.adapterId)) loraSelections.push(mapped);
  };
  array(rawLoraSelections).forEach(addLoraSelection);
  if (!hasLoraSelections) {
    for (let index = 1; index <= 4; index += 1) {
      const adapterId = stringValue(source[`lora_${index}_id`] ?? source[`lora${index}Id`] ?? nestedSettings[`lora_${index}_id`] ?? nestedSettings[`lora${index}Id`] ?? selection[`lora_${index}_id`] ?? selection[`lora${index}Id`]);
      if (!adapterId) continue;
      addLoraSelection({
        adapter_id: adapterId,
        strength: source[`lora_${index}_strength`] ?? source[`lora${index}Strength`] ?? nestedSettings[`lora_${index}_strength`] ?? nestedSettings[`lora${index}Strength`] ?? selection[`lora_${index}_strength`] ?? selection[`lora${index}Strength`],
        enabled: source[`lora_${index}_enabled`] ?? source[`lora${index}Enabled`] ?? nestedSettings[`lora_${index}_enabled`] ?? nestedSettings[`lora${index}Enabled`] ?? selection[`lora_${index}_enabled`] ?? selection[`lora${index}Enabled`],
      });
    }
  }
  const recommendationTrace = array(source.recommendation_trace ?? source.recommendationTrace ?? nestedSettings.recommendation_trace ?? nestedSettings.recommendationTrace ?? selection.recommendation_trace ?? selection.recommendationTrace)
    .map(mapRecommendationTraceSnapshot)
    .filter((item): item is ImageRecommendationTraceSnapshot => Boolean(item));
  const recommendationPresetRefs = array(source.recommendation_preset_refs ?? source.recommendationPresetRefs ?? selection.recommendation_preset_refs ?? selection.recommendationPresetRefs).flatMap((item) => {
    const value = record(item);
    const presetId = stringValue(value.preset_id ?? value.presetId);
    const revisionId = stringValue(value.revision_id ?? value.revisionId ?? value.preset_revision_id ?? value.presetRevisionId);
    const revision = numberValue(value.revision ?? value.preset_revision ?? value.presetRevision, Number.NaN);
    const checksum = stringValue(value.checksum);
    if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) || !/^psr_[A-Za-z0-9_-]{8,160}$/.test(revisionId) || !Number.isInteger(revision) || revision < 1 || !/^[0-9a-f]{64}$/.test(checksum)) return [];
    return [{ presetId, revision, revisionId, checksum }];
  });
  const rawRecommendationResources = source.recommendation_preset_ref_resources ?? source.recommendationPresetRefResources ?? selection.recommendation_preset_ref_resources ?? selection.recommendationPresetRefResources;
  const recommendationPresetRefResources: Record<string, string[]> = {};
  if (rawRecommendationResources && typeof rawRecommendationResources === "object" && !Array.isArray(rawRecommendationResources)) {
    Object.entries(rawRecommendationResources as Record<string, unknown>).forEach(([presetId, raw]) => {
      if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) || !Array.isArray(raw)) return;
      const resources = raw.filter((item): item is string => typeof item === "string" && /^(?:model|lora):[A-Za-z0-9_.:-]{8,199}$/.test(item));
      if (resources.length) recommendationPresetRefResources[presetId] = Array.from(new Set(resources));
    });
  }
  const rawRecommendationSwitches = source.recommendation_switches ?? source.recommendationSwitches ?? selection.recommendation_switches ?? selection.recommendationSwitches;
  let recommendationSwitches: ImageGenerationSnapshot["recommendationSwitches"];
  if (rawRecommendationSwitches && typeof rawRecommendationSwitches === "object" && !Array.isArray(rawRecommendationSwitches)) {
    const switches = rawRecommendationSwitches as Record<string, unknown>;
    const model = switches.model && typeof switches.model === "object" && !Array.isArray(switches.model) ? switches.model as Record<string, unknown> : {};
    const loras = switches.loras && typeof switches.loras === "object" && !Array.isArray(switches.loras) ? switches.loras as Record<string, unknown> : {};
    const modelSwitch = {
      ...(typeof (model.settings_enabled ?? model.settingsEnabled) === "boolean" ? { settingsEnabled: Boolean(model.settings_enabled ?? model.settingsEnabled) } : {}),
      ...(typeof (model.prompt_enabled ?? model.promptEnabled) === "boolean" ? { promptEnabled: Boolean(model.prompt_enabled ?? model.promptEnabled) } : {}),
    };
    const loraSwitches = Object.fromEntries(Object.entries(loras).flatMap(([id, raw]) => {
      if (!/^wad_[A-Za-z0-9_.:-]{8,199}$/.test(id) || !raw || typeof raw !== "object" || Array.isArray(raw)) return [];
      const value = raw as Record<string, unknown>;
      return [[id, {
        ...(typeof (value.settings_enabled ?? value.settingsEnabled) === "boolean" ? { settingsEnabled: Boolean(value.settings_enabled ?? value.settingsEnabled) } : {}),
        ...(typeof (value.prompt_enabled ?? value.promptEnabled) === "boolean" ? { promptEnabled: Boolean(value.prompt_enabled ?? value.promptEnabled) } : {}),
      }]] as const;
    }));
    recommendationSwitches = { model: modelSwitch, loras: loraSwitches };
  }
  const postprocess = mapPostprocessSnapshot(source.postprocess ?? source.post_process ?? source.image_postprocess ?? source.imagePostprocess ?? nestedSettings.postprocess ?? nestedSettings.image_postprocess ?? selection.postprocess ?? selection.image_postprocess);
  // The server may capture safe catalog presentation alongside the opaque
  // selection identity. Keep only labels/variant names here so History can
  // explain a completed Run without exposing provider payloads, graph names,
  // filesystem paths, or credentials.
  const modelLabel = stringValue(
    source.model_label
      ?? source.modelLabel
      ?? source.selection_label
      ?? source.selectionLabel
      ?? selection.model_label
      ?? selection.modelLabel
      ?? selection.label,
  ) || undefined;
  const familyLabel = stringValue(
    source.family_label
      ?? source.familyLabel
      ?? selection.family_label
      ?? selection.familyLabel,
  ) || undefined;
  const engineLabel = stringValue(
    source.engine_label
      ?? source.engineLabel
      ?? selection.engine_label
      ?? selection.engineLabel,
  ) || undefined;
  const modelVariant = stringValue(
    source.model_variant
      ?? source.modelVariant
      ?? source.variant_label
      ?? source.variantLabel
      ?? selection.model_variant
      ?? selection.modelVariant
      ?? selection.variant_label
      ?? selection.variantLabel,
  ) || undefined;
  const loraFields: JsonRecord = {};
  loraSelections.slice(0, 4).forEach((item, index) => {
    const ordinal = index + 1;
    loraFields[`lora_${ordinal}_id`] = item.adapterId;
    if (item.strength !== undefined) loraFields[`lora_${ordinal}_strength`] = item.strength;
    loraFields[`lora_${ordinal}_enabled`] = item.enabled !== false;
  });
  if (!Object.keys(settings).length && !modelSelectionId && !presetIds.length && prompt === undefined && negativePrompt === undefined && draftPrompt === undefined && draftNegativePrompt === undefined && originalPrompt === undefined && expandedPrompt === undefined && promptUpsamplingEnabled === undefined && promptUpsamplerModel === undefined && workflowKey === undefined && workflowVersionId === undefined && !imageSave && !imageSemantics && !referencePatchIdentity && !hasLoraSelections && !recommendationTrace.length && !recommendationPresetRefs.length && !Object.keys(recommendationPresetRefResources).length && !recommendationSwitches && !postprocess) return undefined;
  return {
    settings,
    ...(inputAssetIds && snapshotRoles && snapshotChecksums && Object.keys(snapshotRoles).length === inputAssetIds.length && Object.keys(snapshotChecksums).length === inputAssetIds.length ? { inputAssetIds, attachmentRoles: snapshotRoles, inputAssetChecksums: snapshotChecksums } : {}),
    ...(modelSelectionId ? { modelSelectionId } : {}),
    ...(modelLabel ? { modelLabel } : {}),
    ...(familyLabel ? { familyLabel } : {}),
    ...(engineLabel ? { engineLabel } : {}),
    ...(modelVariant ? { modelVariant } : {}),
    ...(hasPresetIds ? { presetIds } : {}),
    ...(prompt !== undefined ? { prompt } : {}),
    ...(negativePrompt !== undefined ? { negativePrompt } : {}),
    ...(draftPrompt !== undefined ? { draftPrompt } : {}),
    ...(draftNegativePrompt !== undefined ? { draftNegativePrompt } : {}),
    ...(originalPrompt !== undefined ? { originalPrompt } : {}),
    ...(expandedPrompt !== undefined ? { expandedPrompt } : {}),
    ...(promptUpsamplingEnabled !== undefined ? { promptUpsamplingEnabled } : {}),
    ...(promptUpsamplerModel !== undefined ? { promptUpsamplerModel } : {}),
    ...(workflowKey !== undefined ? { workflowKey } : {}),
    ...(workflowVersionId !== undefined ? { workflowVersionId } : {}),
    ...(imageSave ? { imageSave } : {}),
    ...(imageSemantics ? { imageSemantics } : {}),
    ...(referencePatchIdentity ? { referencePatchIdentity } : {}),
    ...(hasLoraSelections ? { loraSelections } : {}),
    ...(recommendationTrace.length ? { recommendationTrace } : {}),
    ...(recommendationPresetRefs.length ? { recommendationPresetRefs } : {}),
    ...(Object.keys(recommendationPresetRefResources).length ? { recommendationPresetRefResources } : {}),
    ...(recommendationSwitches ? { recommendationSwitches } : {}),
    ...(postprocess ? { postprocess } : {}),
    ...loraFields,
  };
}

/** Shared normalizer for image jobs returned by manual and Variation submit. */
export function normalizeImageGenerationJob(raw: Record<string, unknown>, context?: GenerationContext): Job {
  const id = stringValue(raw.run_id ?? raw.image_generation_id ?? raw.job_id, "run_unavailable");
  const outputAssetId = array(raw.output_asset_ids).find((item): item is string => typeof item === "string");
  const contentUrl = safeAssetMediaUrl(array(raw.output_asset_urls)[0], "content") || canonicalAssetUrl(outputAssetId);
  // Thumbnail and poster routes are optional server-provided representations.
  // Never infer them from the asset id: the Asset service only guarantees the
  // canonical `/content` representation for every durable output.
  const thumbnailUrl = safeAssetMediaUrl(array(raw.output_asset_thumbnail_urls)[0], "thumbnail");
  const posterUrl = safeAssetMediaUrl(array(raw.output_asset_poster_urls)[0], "poster");
  const rawProgress = numberValue(raw.progress, normalizeStatus(raw.status) === "succeeded" ? 1 : 0);
  return {
    id,
    status: normalizeStatus(raw.status),
    progress: Math.round(rawProgress <= 1 ? rawProgress * 100 : rawProgress),
    prompt: stringValue(raw.prompt, context?.prompt || "Image generation"),
    promptIsPlaceholder: typeof raw.prompt !== "string" && !context?.prompt,
    profile: "Image generation",
    seed: typeof raw.seed === "number" ? raw.seed : undefined,
    createdAt: stringValue(raw.created_at, new Date().toISOString()),
    updatedAt: stringValue(raw.updated_at) || undefined,
    cancelRequested: typeof raw.cancel_requested === "boolean" ? raw.cancel_requested : undefined,
    outputVersionId: array(raw.output_version_ids).find((item): item is string => typeof item === "string"),
    assetId: outputAssetId,
    generationSnapshot: mapImageGenerationSnapshot(raw.generation_snapshot ?? raw.generationSnapshot ?? raw.execution_snapshot ?? raw.executionSnapshot),
    output: contentUrl ? {
      assetRoute: contentUrl,
      ...(thumbnailUrl ? { thumbnailRoute: thumbnailUrl } : {}),
      ...(posterUrl ? { posterRoute: posterUrl } : {}),
      width: 0,
      height: 0,
      label: "Generated image",
    } : undefined,
    parentJobId: stringValue(raw.parent_job_id ?? record(raw.source).parent_run_id) || undefined,
    purpose: raw.purpose === "image_generation" || raw.purpose === "body_repair" ? raw.purpose : undefined,
    outputKind: raw.output_kind === "image" ? "image" : undefined,
    errorCode: imageGenerationErrorCode(raw.error_code ?? raw.errorCode),
  };
}

// Keep the internal name used throughout this adapter while exposing one
// canonical mapper to the Variation client.
const mapGeneration = normalizeImageGenerationJob;

function mapStoryScene(value: unknown, ordinal = 1): ScenarioStoryScene {
  const source = record(value);
  return {
    ordinal: Math.max(1, Math.floor(numberValue(source.ordinal, ordinal))),
    title: stringValue(source.title, `Scene ${ordinal}`),
    description: stringValue(source.description ?? source.summary, stringValue(source.visual_prompt ?? source.visualPrompt, "Scene")),
    visualPrompt: stringValue(source.visual_prompt ?? source.visualPrompt, stringValue(source.description, "Scene")),
    negativePrompt: stringValue(source.negative_prompt ?? source.negativePrompt),
    speaker: stringValue(source.speaker),
    dialogue: stringValue(source.dialogue, "(no dialogue)"),
    placement: stringValue(source.placement, "bottom"),
  };
}

function mapStory(value: unknown): ScenarioStory | undefined {
  const source = record(value);
  const scenes = array(source.scenes).map((item, index) => mapStoryScene(item, index + 1));
  if (!scenes.length) return undefined;
  return {
    title: stringValue(source.title, "Scenario"),
    summary: stringValue(source.summary),
    scenes,
  };
}

function mapScenarioSituation(value: unknown): ScenarioSituationRecord {
  const source = record(value);
  return {
    id: stringValue(source.id ?? source.situation_id, "situation-unavailable"),
    title: stringValue(source.title ?? source.label, "Situation"),
    summary: stringValue(source.summary ?? source.description),
    source: stringValue(source.source) || undefined,
    story: mapStory(source.story),
    pinned: source.pinned === undefined ? undefined : boolValue(source.pinned),
    resettable: source.resettable === undefined ? undefined : boolValue(source.resettable),
    revision: source.revision === undefined ? undefined : Math.max(1, Math.floor(numberValue(source.revision, 1))),
  };
}

function mapScenario(value: unknown): ScenarioSnapshot {
  const source = record(record(value).scenario ?? value);
  const story = mapStory(source.story);
  const scenes = array(source.scenes).map((item, index) => {
    const scene = record(item);
    const ordinal = Math.max(1, Math.floor(numberValue(scene.ordinal, index + 1)));
    return {
      sceneId: stringValue(scene.scene_id ?? scene.sceneId, `scene-${ordinal}`),
      ordinal,
      story: mapStoryScene(scene.story ?? scene, ordinal),
      runs: array(scene.runs).map((run) => record(run)),
    };
  });
  return {
    id: stringValue(source.id ?? source.scenario_id, "scenario-unavailable"),
    characterId: stringValue(source.character_id ?? source.characterId) || undefined,
    character: record(source.character),
    situationId: stringValue(source.situation_id ?? source.situationId) || undefined,
    sceneCount: Math.max(1, Math.floor(numberValue(source.scene_count ?? source.sceneCount, story?.scenes.length || scenes.length || 1))),
    imageModelSelectionId: stringValue(source.image_model_selection_id ?? source.imageModelSelectionId),
    status: stringValue(source.status, "draft"),
    title: stringValue(source.title ?? story?.title, "Scenario"),
    story,
    scenes,
    error: stringValue(source.error) || undefined,
  };
}

function mapScenarioResult(value: unknown): ScenarioApiResult {
  const source = record(value);
  const runs = array(source.runs).map((item, index) => {
    const entry = record(item);
    const response = record(entry.response ?? entry.job ?? item);
    return {
      sceneOrdinal: Math.max(1, Math.floor(numberValue(entry.scene_ordinal ?? entry.sceneOrdinal ?? response.scene_ordinal, index + 1))),
      job: mapGeneration(response),
    };
  });
  return { scenario: mapScenario(source.scenario ?? value), runs };
}

function scenarioStoryBody(story: ScenarioStory): Record<string, unknown> {
  return {
    title: story.title,
    summary: story.summary,
    scenes: story.scenes.map((scene) => ({
      ordinal: scene.ordinal,
      title: scene.title,
      description: scene.description,
      visual_prompt: scene.visualPrompt,
      negative_prompt: scene.negativePrompt,
      speaker: scene.speaker,
      dialogue: scene.dialogue,
      placement: scene.placement,
    })),
  };
}

function scenarioDraftBody(input: ScenarioDraftInput, includeReviewFlag = true): Record<string, unknown> {
  const body: Record<string, unknown> = {
    character: input.character,
    character_id: input.characterId,
    situation_id: input.situationId,
    scene_count: input.sceneCount,
    image_model_selection_id: input.imageModelSelectionId,
    mode: input.mode ?? "preset",
    direction: input.direction ?? "",
    output_language: input.outputLanguage ?? "Japanese",
  };
  if (input.story) body.story = scenarioStoryBody(input.story);
  if (includeReviewFlag && input.reviewBeforeGeneration !== undefined) body.review_before_generation = input.reviewBeforeGeneration;
  return Object.fromEntries(Object.entries(body).filter(([, value]) => value !== undefined));
}

function scenarioGenerationBody(input: ScenarioGenerateInput | undefined): Record<string, unknown> {
  assertCurrentImageReference(input?.generationSettings);
  const body: Record<string, unknown> = {};
  if (input?.story) body.story = scenarioStoryBody(input.story);
  if (input?.generationSettings) {
    const forbiddenSetting = /^(?:provider|engine|family|model|executor|workflow|graph|raw_|credential|token|secret|checkpoint|ckpt|novelai_api_model)/i;
    body.generation_settings = Object.fromEntries(Object.entries(input.generationSettings).filter(([key, value]) => !forbiddenSetting.test(key) && !isImageReferenceProvenanceSetting(key) && scalar(value) !== undefined));
  }
  if (input?.inputAssetIds?.length) body.input_asset_ids = [...input.inputAssetIds];
  if (input?.seed !== undefined) body.seed = input.seed;
  // Keep the billing acknowledgement as a dedicated, one-operation field.
  // ``false`` is omitted so persisted presets/overrides cannot accidentally
  // become a durable consent value.
  if (input?.acceptMeteredGeneration === true) body.accept_metered_generation = true;
  return body;
}

/** Semantic HTTP adapter. Provider/model/executor fields are intentionally not accepted. */
export function createHttpImageGenerationApiClient(options: ImageGenerationApiClientOptions = {}): UploadCapableImageGenerationClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  const contexts = new Map<string, GenerationContext>();
  const selectionCapabilities = new Map<string, ImageStructuredCapabilities | undefined>();
  // The generic reference lane is selection-specific. Keep the server
  // projection here so direct callers cannot silently regain the historical
  // three-reference cap after the catalog has declared a larger capacity.
  // An unknown selection remains fail-closed at the legacy limit.
  const selectionReferenceLimits = new Map<string, number | undefined>();
  let idempotencyCounter = 0;

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body && !(typeof Blob !== "undefined" && init.body instanceof Blob) && !(typeof FormData !== "undefined" && init.body instanceof FormData) && !(typeof ArrayBuffer !== "undefined" && init.body instanceof ArrayBuffer)) {
      headers.set("Content-Type", "application/json");
    }
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let envelope: unknown;
      try { envelope = await response.json(); } catch { envelope = undefined; }
      throw imageApiError(response.status, envelope);
    }
    return (await response.json()) as T;
  }

  const lifecycle = async (runId: string, action?: "cancel" | "retry") => {
    const route = action ? `/api/v1/jobs/${encodeURIComponent(runId)}/${action}` : `/api/v1/jobs/${encodeURIComponent(runId)}`;
    const raw = await request<BackendImageGenerationResponse>(route, action ? { method: "POST" } : undefined);
    return mapGeneration(raw, contexts.get(runId));
  };

  const uploadImageAsset = async (file: File, label?: string): Promise<UploadedImageAssetReference> => {
    if (!file || typeof file.type !== "string" || !file.type.toLowerCase().startsWith("image/")) {
      throw new StudioApiError(422, "invalid_request", "Only image attachments are supported.");
    }
    const response = await request<{ asset_id?: string; assetId?: string; checksum?: string; label?: string }>("/api/v1/assets/upload", {
      method: "POST",
      body: file,
      headers: {
        "Content-Type": file.type || "application/octet-stream",
        "X-Asset-Label": label ?? file.name,
      },
    });
    const assetId = stringValue(response.asset_id ?? response.assetId);
    const checksum = stringValue(response.checksum);
    if (!/^ast_[A-Za-z0-9_-]+$/.test(assetId) || !/^[a-f0-9]{64}$/.test(checksum)) {
      throw new StudioApiError(502, "request_error", "The uploaded image was not accepted by the Asset service.");
    }
    const returnedLabel = stringValue(response.label) || label;
    return returnedLabel ? { assetId, checksum, label: returnedLabel } : { assetId, checksum };
  };

  const renameImageAsset = async (assetId: string, label: string): Promise<{ assetId: string; label: string; checksum?: string }> => {
    const normalizedId = assetId.trim();
    const normalizedLabel = label.trim();
    if (!/^ast_[A-Za-z0-9_-]+$/.test(normalizedId) || !normalizedLabel) {
      throw new StudioApiError(422, "invalid_request", "An asset id and name are required.");
    }
    const response = await request<{ asset_id?: string; assetId?: string; label?: string; checksum?: string }>(`/api/v1/assets/${encodeURIComponent(normalizedId)}`, {
      method: "PATCH",
      body: JSON.stringify({ label: normalizedLabel }),
    });
    const returnedId = stringValue(response.asset_id ?? response.assetId, normalizedId);
    const returnedLabel = stringValue(response.label, normalizedLabel);
    if (returnedId !== normalizedId || !returnedLabel) throw new StudioApiError(502, "request_error", "The renamed asset response was invalid.");
    return { assetId: returnedId, label: returnedLabel, checksum: stringValue(response.checksum) || undefined };
  };

  return {
    async getImageGenerationCatalog(refreshOptions) {
      const raw = await request<BackendImageCatalogResponse>(`/api/v1/image-generation/catalog${refreshOptions?.refresh ? "?refresh=true" : ""}`);
      const catalog = mapImageCatalog(raw);
      catalog.selections.forEach((selection) => {
        selectionCapabilities.set(selection.imageModelSelectionId, selection.structuredCapabilities);
        selectionReferenceLimits.set(selection.imageModelSelectionId, selection.maxReferenceAssets);
      });
      return catalog;
    },
    async listLoras(refreshOptions) {
      const raw = await request<{ items?: unknown }>(`/api/v1/image-generation/loras${refreshOptions?.refresh ? "?refresh=true" : ""}`);
      return loraOptions(raw.items);
    },
    async loadLoraPreview(adapterId) {
      if (!/^wad_[A-Za-z0-9_-]{8,160}$/.test(adapterId)) throw new StudioApiError(422, "invalid_request", "Invalid LoRA selection.");
      const headers = new Headers({ Accept: "image/webp" });
      const token = options.getToken?.();
      if (token) headers.set("Authorization", `Bearer ${token}`);
      const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}/api/v1/image-generation/loras/${adapterId}/preview`, { headers });
      if (!response.ok) throw new StudioApiError(response.status, "request_error", "LoRA preview unavailable.");
      return response.blob();
    },
    async listSituations() {
      const raw = await request<unknown>("/api/v1/situations");
      return array(raw).map((item) => mapScenarioSituation(item));
    },
    async createSituation(input: ScenarioSituationPayload) {
      const raw = await request<unknown>("/api/v1/situations", {
        method: "POST",
        body: JSON.stringify({
          title: input.title,
          summary: input.summary ?? "",
          source: input.source ?? "user",
          story: scenarioStoryBody(input.story),
          ...(input.pinned === undefined ? {} : { pinned: input.pinned }),
        }),
      });
      return mapScenarioSituation(raw);
    },
    async updateSituation(situationId: string, input: ScenarioSituationPayload) {
      const path = `/api/v1/situations/${encodeURIComponent(situationId)}`;
      try {
        const raw = await request<unknown>(path, {
          method: "PATCH",
          body: JSON.stringify({
            title: input.title,
            summary: input.summary ?? "",
            source: input.source ?? "user",
            story: scenarioStoryBody(input.story),
            ...(input.pinned === undefined ? {} : { pinned: input.pinned }),
          }),
        });
        return mapScenarioSituation(raw);
      } catch (reason: unknown) {
        // Some early Scenario facades expose only POST /situations while
        // accepting an opaque situation_id for an update.  Keep that seam
        // compatible without changing the browser-facing semantic payload.
        if (!(reason instanceof StudioApiError) || ![404, 405, 501].includes(reason.status)) throw reason;
        const raw = await request<unknown>("/api/v1/situations", {
          method: "POST",
          body: JSON.stringify({
            title: input.title,
            summary: input.summary ?? "",
            source: input.source ?? "user",
            story: scenarioStoryBody(input.story),
            situation_id: situationId,
            id: situationId,
            ...(input.pinned === undefined ? {} : { pinned: input.pinned }),
          }),
        });
        return mapScenarioSituation(raw);
      }
    },
    async createScenarioDraft(input: ScenarioDraftInput) {
      const body = scenarioDraftBody(input);
      try {
        const raw = await request<unknown>("/api/v1/scenarios", { method: "POST", body: JSON.stringify(body) });
        return mapScenario(raw);
      } catch (reason: unknown) {
        // ``review_before_generation`` was added after the first facade
        // deployment.  Strict Pydantic deployments reject the extra field;
        // retrying without it preserves draft/review semantics there.
        if (!(reason instanceof StudioApiError) || reason.status !== 422 || input.reviewBeforeGeneration === undefined) throw reason;
        const fallback = scenarioDraftBody(input, false);
        const raw = await request<unknown>("/api/v1/scenarios", { method: "POST", body: JSON.stringify(fallback) });
        return mapScenario(raw);
      }
    },
    async getScenario(scenarioId: string) {
      const raw = await request<unknown>(`/api/v1/scenarios/${encodeURIComponent(scenarioId)}`);
      return mapScenario(raw);
    },
    async updateScenarioStory(scenarioId: string, story: ScenarioStory) {
      const body = JSON.stringify({ story: scenarioStoryBody(story) });
      try {
        const raw = await request<unknown>(`/api/v1/scenarios/${encodeURIComponent(scenarioId)}/story`, { method: "PATCH", body });
        return mapScenario(raw);
      } catch (reason: unknown) {
        // A newer facade may expose PATCH /scenarios/{id} directly.  Keep the
        // canonical /story route first for the current backend.
        if (!(reason instanceof StudioApiError) || ![404, 405, 501].includes(reason.status)) throw reason;
        const raw = await request<unknown>(`/api/v1/scenarios/${encodeURIComponent(scenarioId)}`, { method: "PATCH", body });
        return mapScenario(raw);
      }
    },
    async generateScenario(scenarioId: string, input?: ScenarioGenerateInput) {
      const raw = await request<BackendScenarioResponse>(`/api/v1/scenarios/${encodeURIComponent(scenarioId)}/generate`, { method: "POST", body: JSON.stringify(scenarioGenerationBody(input)) });
      return mapScenarioResult(raw);
    },
    async regenerateScenarioScene(scenarioId: string, ordinal: number, input?: ScenarioRegenerateInput) {
      const body = scenarioGenerationBody(input);
      if (input?.imageModelSelectionId) body.image_model_selection_id = input.imageModelSelectionId;
      const raw = await request<BackendScenarioResponse>(`/api/v1/scenarios/${encodeURIComponent(scenarioId)}/scenes/${Math.max(1, Math.floor(ordinal))}/regenerate`, { method: "POST", body: JSON.stringify(body) });
      return mapScenarioResult(raw);
    },
    async getCapabilities() {
      const raw = await request<BackendImageCapabilitiesResponse>("/api/v1/image-generation/capabilities");
      return mapCapabilities(raw);
    },
    async getBodyRepairCapability() {
      const raw = await request<unknown>("/api/v1/body-repairs/capability");
      return mapBodyRepairCapability(raw);
    },
    async createBodyRepair(sourceOutputVersionId: string, idempotencyKey: string) {
      const raw = await request<unknown>("/api/v1/body-repairs", {
        method: "POST",
        body: JSON.stringify({ source_output_version_id: sourceOutputVersionId, idempotency_key: idempotencyKey }),
      });
      return mapBodyRepairPlan(raw);
    },
    async getBodyRepair(planId: string) {
      const raw = await request<unknown>(`/api/v1/body-repairs/${encodeURIComponent(planId)}`);
      return mapBodyRepairPlan(raw);
    },
    async selectBodyRepairTarget(planId: string, personIndex: number, expectedRevision: number) {
      const raw = await request<unknown>(`/api/v1/body-repairs/${encodeURIComponent(planId)}/target`, {
        method: "POST",
        body: JSON.stringify({ person_index: personIndex, expected_revision: expectedRevision }),
      });
      return mapBodyRepairPlan(raw);
    },
    async updateBodyRepairMask(planId: string, maskAssetId: string, expectedRevision: number) {
      const raw = await request<unknown>(`/api/v1/body-repairs/${encodeURIComponent(planId)}/mask`, {
        method: "POST",
        body: JSON.stringify({ mask_asset_id: maskAssetId, expected_revision: expectedRevision }),
      });
      return mapBodyRepairPlan(raw);
    },
    async generateBodyRepair(planId: string, expectedRevision: number, settings: BodyRepairGenerateSettings) {
      const body: Record<string, unknown> = {
        expected_revision: expectedRevision,
        settings: {
          prompt: settings.prompt,
          negative_prompt: settings.negativePrompt,
          denoise: settings.denoise,
          repair_strength: settings.repairStrength,
          feather_px: settings.featherPx,
          structure_guide_enabled: settings.structureGuideEnabled,
          structure_strength: settings.structureStrength,
          ...(settings.seed === undefined ? {} : { seed: settings.seed }),
        },
      };
      const raw = await request<unknown>(`/api/v1/body-repairs/${encodeURIComponent(planId)}/generate`, {
        method: "POST",
        body: JSON.stringify(body),
      });
      return mapBodyRepairGenerateResult(raw);
    },
    async createGeneration(input: ImageGenerationInput) {
      assertCurrentImageReference(input.generationSettings);
      const extendedInput = input as ExtendedImageGenerationInput;
      const prompt = input.prompt.trim();
      if (!prompt && !input.assistantArtifactId) throw new StudioApiError(422, "invalid_request", "A prompt is required.");
      if (prompt.length > IMAGE_GENERATION_PROMPT_MAX_LENGTH) throw new StudioApiError(422, "invalid_request", "The prompt must be 32,000 characters or fewer.");
      const negativePrompt = extendedInput.negativePrompt?.trim() ?? "";
      if (negativePrompt.length > IMAGE_GENERATION_PROMPT_MAX_LENGTH) throw new StudioApiError(422, "invalid_request", "The negative prompt must be 32,000 characters or fewer.");
      const structuredAssetIds = new Set<string>();
      const semantics = input.imageSemantics;
      if (semantics?.imageToImage?.assetId) structuredAssetIds.add(semantics.imageToImage.assetId);
      if (semantics?.inpaint?.assetId) structuredAssetIds.add(semantics.inpaint.assetId);
      if (semantics?.inpaint?.maskAssetId) structuredAssetIds.add(semantics.inpaint.maskAssetId);
      semantics?.vibes.forEach((vibe) => structuredAssetIds.add(vibe.assetId));
      semantics?.regionPlan?.regions.forEach((region) => { if (region.sourceAssetId) structuredAssetIds.add(region.sourceAssetId); });
      const genericReferenceCount = input.inputAssetIds.filter((assetId) => !structuredAssetIds.has(assetId)).length;
      const declaredReferenceLimit = input.imageModelSelectionId ? selectionReferenceLimits.get(input.imageModelSelectionId) : undefined;
      const referenceLimit = typeof declaredReferenceLimit === "number"
        ? Math.max(0, Math.min(MAX_GENERIC_REFERENCE_ASSETS, Math.floor(declaredReferenceLimit)))
        : 3;
      if (genericReferenceCount > referenceLimit) throw new StudioApiError(422, "invalid_request", `Up to ${referenceLimit} reference images are supported.`);
      // `inputAssetIds` is the raw semantic input union. Generic reference
      // capacity is model-specific after structured source/mask/vibe assets are
      // separated above; the union itself may contain up to eighteen inputs.
      if (input.inputAssetIds.length > MAX_TOTAL_INPUT_ASSETS) throw new StudioApiError(422, "invalid_request", `Up to ${MAX_TOTAL_INPUT_ASSETS} total image inputs are supported.`);
      if (input.attachmentRoles && Object.keys(input.attachmentRoles).length > MAX_TOTAL_INPUT_ASSETS) throw new StudioApiError(422, "invalid_request", `Up to ${MAX_TOTAL_INPUT_ASSETS} total image input roles are supported.`);
      const idempotencyKey = input.idempotencyKey || `${idempotencyPrefix}-${Date.now()}-${idempotencyCounter++}`;
      // Keep this object deliberately explicit: the backend contract rejects
      // provider/model/executor and any other implementation detail.
      const body: Record<string, unknown> = { prompt, input_asset_ids: [...input.inputAssetIds], idempotency_key: idempotencyKey };
      if (input.materialBindings?.length) body.material_bindings = input.materialBindings.map(({ handle, component_id, component_revision_id, checksum }) => ({ handle, component_id, component_revision_id, checksum }));
      if (input.assistantArtifactId) {
        body.assistant_artifact_id = input.assistantArtifactId;
        if (input.assistantRevisionId) body.assistant_revision_id = input.assistantRevisionId;
        if (input.assistantRevisionChecksum) body.assistant_revision_checksum = input.assistantRevisionChecksum;
      }
      // Project ownership is a distinct CAS pin from the Assistant semantic
      // revision. Keep the nested wire shape stable so preset/fragment
      // requests cannot accidentally become artifact-external Runs.
      if (input.creationArtifactPin) {
        body.creation_artifact_pin = {
          artifact_id: input.creationArtifactPin.artifactId,
          revision_id: input.creationArtifactPin.revisionId,
          revision_checksum: input.creationArtifactPin.revisionChecksum,
        };
      }
      if (extendedInput.negativePrompt !== undefined) body.negative_prompt = negativePrompt;
      if (input.attachmentRoles && Object.keys(input.attachmentRoles).length > 0) body.attachment_roles = { ...input.attachmentRoles };
      if (input.imageModelSelectionId) body.image_model_selection_id = input.imageModelSelectionId;
      if (input.promptFragments?.length) {
        body.prompt_fragments = input.promptFragments.map((fragment) => ({
          component_id: fragment.componentId,
          component_revision_id: fragment.componentRevisionId,
          ...(fragment.label ? { label: fragment.label } : {}),
          ...(fragment.namespacePath ? { namespace_path: fragment.namespacePath } : {}),
        }));
      }
      if (input.presetIds?.length) body.preset_ids = [...input.presetIds];
      if (input.recommendationPresetRefs?.length) {
        body.recommendation_preset_refs = input.recommendationPresetRefs.map((reference) => ({
          preset_id: reference.presetId,
          ...(reference.presetRevision === undefined ? {} : { preset_revision: reference.presetRevision }),
          ...(reference.presetRevisionId ? { preset_revision_id: reference.presetRevisionId } : {}),
          ...(reference.presetChecksum ? { checksum: reference.presetChecksum } : {}),
        }));
      }
      if (input.recommendationSwitches) {
        const model = input.recommendationSwitches.model;
        const loras = input.recommendationSwitches.loras;
        body.recommendation_switches = {
          ...(model ? {
            model: {
              ...(typeof model.settingsEnabled === "boolean" ? { settings_enabled: model.settingsEnabled } : {}),
              ...(typeof model.promptEnabled === "boolean" ? { prompt_enabled: model.promptEnabled } : {}),
            },
          } : {}),
          ...(loras ? {
            loras: Object.fromEntries(Object.entries(loras).map(([resourceId, switches]) => [resourceId, {
              ...(typeof switches.settingsEnabled === "boolean" ? { settings_enabled: switches.settingsEnabled } : {}),
              ...(typeof switches.promptEnabled === "boolean" ? { prompt_enabled: switches.promptEnabled } : {}),
            }])),
          } : {}),
        };
      }
      if (input.generationSettings) {
        const forbiddenSetting = /^(?:provider|engine|family|model|executor|workflow|graph|raw_|credential|token|secret|checkpoint|ckpt|novelai_api_model)/i;
        body.generation_settings = Object.fromEntries(Object.entries(input.generationSettings).filter(([key, value]) => !forbiddenSetting.test(key) && !isImageReferenceProvenanceSetting(key) && scalar(value) !== undefined));
      }
      if (input.imageSave) body.image_save = imageSaveToWire(input.imageSave);
      const imageSemantics = imageSemanticsRequestBody(input.imageSemantics, selectionCapabilities.get(input.imageModelSelectionId ?? ""));
      if (imageSemantics) body.image_semantics = imageSemantics;
      if (input.sizePresetId) body.size_preset_id = input.sizePresetId;
      if (input.width !== undefined) body.width = input.width;
      if (input.height !== undefined) body.height = input.height;
      if (input.acceptMeteredGeneration !== undefined) body.accept_metered_generation = input.acceptMeteredGeneration;
      if (input.aspectRatio) body.aspect_ratio = input.aspectRatio;
      if (extendedInput.seed !== undefined) body.seed = extendedInput.seed;
      const raw = await request<BackendImageGenerationResponse>("/api/v1/image-generations", { method: "POST", body: JSON.stringify(body) });
      const runId = stringValue(raw.run_id ?? raw.image_generation_id ?? raw.job_id, "run_unavailable");
      contexts.set(runId, { prompt, aspectRatio: input.aspectRatio, sizePresetId: input.sizePresetId, imageModelSelectionId: input.imageModelSelectionId });
      return mapGeneration(raw, { prompt, aspectRatio: input.aspectRatio, sizePresetId: input.sizePresetId, imageModelSelectionId: input.imageModelSelectionId });
    },
    async uploadAsset(file: File, label?: string) {
      return (await uploadImageAsset(file, label)).assetId;
    },
    uploadAssetWithMetadata: uploadImageAsset,
    renameAsset: renameImageAsset,
    async getGeneration(runId: string) { return lifecycle(runId); },
    async cancelGeneration(runId: string) { return lifecycle(runId, "cancel"); },
    async retryGeneration(runId: string) { return lifecycle(runId, "retry"); },
  } satisfies UploadCapableImageGenerationClient;
}

/** Small deterministic adapter used by local UI rehearsal and component tests. */
export function createFakeImageGenerationApiClient(): UploadCapableImageGenerationClient {
  const jobs = new Map<string, { job: Job; ticks: number }>();
  const uploadedLabels = new Map<string, string>();
  let nextId = 1;
  const now = () => new Date().toISOString();
  const capabilities: ImageGenerationCapabilities = {
    enabled: true,
    available: true,
    configured: true,
    maxInputAssets: MAX_TOTAL_INPUT_ASSETS,
    singleImageOnly: false,
    freeTierProfile: "legacy",
    defaultSteps: 0,
    baseImageFreeEligible: false,
    defaultWidth: 1024,
    defaultHeight: 1024,
    sizePresets: [
      { id: "normal_square", label: "Normal · Square (1024 × 1024)", width: 1024, height: 1024 },
      { id: "normal_landscape", label: "Normal · Landscape (1216 × 832)", width: 1216, height: 832 },
      { id: "normal_portrait", label: "Normal · Portrait (832 × 1216)", width: 832, height: 1216 },
    ],
    customSize: true,
    requiresMeteredConfirmation: true,
    sizeAlignment: 64,
    minWidth: 64,
    maxWidth: 2048,
    minHeight: 64,
    maxHeight: 2048,
    maxPixels: 4_000_000,
    aspectRatios: [{ value: "1:1", label: "Square" }, { value: "4:3", label: "Landscape" }, { value: "3:4", label: "Portrait" }],
    capabilities: [{ capabilityId: "fake-image-generation", label: "Image generation", enabled: true, configured: true, verification: "fake", aspectRatios: [{ value: "1:1", label: "Square" }, { value: "4:3", label: "Landscape" }, { value: "3:4", label: "Portrait" }], maxInputAssets: MAX_TOTAL_INPUT_ASSETS, singleImageOnly: false, freeTierProfile: "legacy", defaultSteps: 0, baseImageFreeEligible: false, defaultWidth: 1024, defaultHeight: 1024, sizePresets: [{ id: "normal_square", label: "Normal · Square (1024 × 1024)", width: 1024, height: 1024 }, { id: "normal_landscape", label: "Normal · Landscape (1216 × 832)", width: 1216, height: 832 }, { id: "normal_portrait", label: "Normal · Portrait (832 × 1216)", width: 832, height: 1216 }], customSize: true, requiresMeteredConfirmation: true, sizeAlignment: 64, minWidth: 64, maxWidth: 2048, minHeight: 64, maxHeight: 2048, maxPixels: 4_000_000 }],
    refreshedAt: now(),
  };
  const catalog: ImageGenerationCatalog = {
    available: true,
    issues: [],
    serverTime: now(),
    engines: [],
    families: [],
    models: [],
    controls: [],
    defaults: {},
    providerDefaults: { chatgpt: "ims_fake_chatgpt_browser", gemini: "ims_fake_gemini_browser" },
    selections: [
      { imageModelSelectionId: "ims_fake_novelai_v5_full", label: "NovelAI V5 Full", group: "NovelAI", engineLabel: "NovelAI", familyLabel: "NovelAI V5 Full", available: true, issues: [], controls: [], defaults: {}, executorKind: "remote_image", maxReferenceAssets: 18, maxInputAssets: 18, genericReferenceRequiresMeteredConfirmation: true, structuredCapabilities: { preciseReferenceVersion: "v5", multiCharacter: true, maxCharacterPrompts: 22, characterPositioning: true, characterActionTags: true, perCharacterNegativePrompt: true, imageToImage: true, inpaintMode: "native", vibeTransfer: false, maxVibes: 0, alphaOutput: true } },
      { imageModelSelectionId: "ims_fake_novelai_v5_curated", label: "NovelAI V5 Curated", group: "NovelAI", engineLabel: "NovelAI", familyLabel: "NovelAI V5 Curated", available: true, issues: [], controls: [], defaults: {}, executorKind: "remote_image", maxReferenceAssets: 18, maxInputAssets: 18, genericReferenceRequiresMeteredConfirmation: true, structuredCapabilities: { preciseReferenceVersion: "v5", multiCharacter: true, maxCharacterPrompts: 22, characterPositioning: true, characterActionTags: true, perCharacterNegativePrompt: true, imageToImage: true, inpaintMode: "fallback", vibeTransfer: false, maxVibes: 0, alphaOutput: true } },
      { imageModelSelectionId: "ims_fake_novelai_v45_full", label: "NovelAI V4.5 Full", group: "NovelAI", engineLabel: "NovelAI", familyLabel: "NovelAI V4.5 Full", available: true, issues: [], controls: [], defaults: {}, executorKind: "remote_image", maxReferenceAssets: 3, maxInputAssets: 18, genericReferenceRequiresMeteredConfirmation: true, structuredCapabilities: { multiCharacter: true, maxCharacterPrompts: 6, characterPositioning: true, characterActionTags: true, perCharacterNegativePrompt: true, imageToImage: true, inpaintMode: "native", vibeTransfer: true, maxVibes: 16, alphaOutput: false } },
      { imageModelSelectionId: "ims_fake_chatgpt_browser", label: "ChatGPT Web · Image generation", group: "ChatGPT", transport: "browser", providerFamily: "chatgpt", defaultForProvider: true, available: true, issues: [], controls: [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", defaultValue: "1:1", options: [{ value: "1:1", label: "Square" }, { value: "16:9", label: "Landscape" }, { value: "9:16", label: "Portrait" }, { value: "3:2", label: "Wide" }, { value: "2:3", label: "Tall" }] }], defaults: { aspect_ratio: "1:1" }, executorKind: "remote_image", maxReferenceAssets: 3, maxInputAssets: 3, structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false } },
      { imageModelSelectionId: "ims_fake_chatgpt_api", label: "ChatGPT API · GPT Image 2", group: "ChatGPT", transport: "api", providerFamily: "chatgpt", defaultForProvider: false, available: true, issues: [], controls: [], defaults: {}, executorKind: "remote_image", maxReferenceAssets: 3, maxInputAssets: 4 },
      { imageModelSelectionId: "ims_fake_gemini_browser", label: "Nano Banana Web · Image generation", group: "Gemini", transport: "browser", providerFamily: "gemini", defaultForProvider: true, available: true, issues: [], controls: [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", defaultValue: "1:1", options: [{ value: "1:1", label: "Square" }, { value: "16:9", label: "Landscape" }, { value: "9:16", label: "Portrait" }] }], defaults: { aspect_ratio: "1:1" }, executorKind: "remote_image", maxReferenceAssets: 3, maxInputAssets: 3, structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false } },
      { imageModelSelectionId: "ims_fake_gemini_api", label: "Gemini API · Gemini 3.1 Flash Image", group: "Gemini", transport: "api", providerFamily: "gemini", defaultForProvider: false, available: true, issues: [], controls: [], defaults: {}, executorKind: "remote_image", maxReferenceAssets: 3, maxInputAssets: 3 },
      { imageModelSelectionId: "ims_fake_sdxl_illustrious", label: "SDXL / Illustrious — waiNSFWIllustrious_v150", group: "ComfyUI Local / SDXL", engineLabel: "ComfyUI Local", familyLabel: "SDXL / Illustrious", modelLabel: "waiNSFWIllustrious_v150", available: true, issues: [], controls: [], defaults: { checkpoint: "waiNSFWIllustrious_v150" }, executorKind: "comfy", maxInputAssets: 0, loraOptions: [{ adapterId: "wad_fake_soft_portrait_12345678", label: "styles/soft_portrait.safetensors" }, { adapterId: "wad_fake_detail_boost_12345678", label: "characters/detail_boost.safetensors" }], maxLoras: 4 },
      { imageModelSelectionId: "ims_fake_anima", label: "Anima 3.8B — demo checkpoint", group: "ComfyUI Local / Anima 3.8B", engineLabel: "ComfyUI Local", familyLabel: "Anima 3.8B", modelLabel: "demo checkpoint", available: true, issues: [], controls: [], defaults: { checkpoint: "demo checkpoint" }, executorKind: "comfy", maxInputAssets: 1 },
    ],
  };
  const copy = (entry: { job: Job; ticks: number }): Job => ({ ...entry.job, output: entry.job.output ? { ...entry.job.output } : undefined });
  const advance = (entry: { job: Job; ticks: number }) => {
    if (entry.job.status === "queued") { entry.job.status = "running"; entry.job.progress = 20; }
    else if (entry.job.status === "running") {
      entry.ticks += 1;
      entry.job.progress = Math.min(100, 20 + entry.ticks * 40);
      if (entry.job.progress >= 100) {
        entry.job.status = "succeeded";
        // Keep the fake adapter on the same durable-asset contract as the
        // authenticated API: only the canonical content route is guaranteed.
        // Optional thumbnail/poster representations must come from the server
        // explicitly rather than being inferred from an asset id.
        entry.job.assetId = `ast_preview_${entry.job.id.replace(/[^A-Za-z0-9_-]/g, "")}`;
        entry.job.output = { assetRoute: canonicalAssetUrl(entry.job.assetId), width: 1024, height: 1024, label: "Generated image" };
      }
    }
  };
  return {
    async getImageGenerationCatalog(_options) { return catalog; },
    async listLoras(_options) { return catalog.selections.flatMap((selection) => selection.loraOptions ?? []); },
    async getCapabilities() { return capabilities; },
    async createGeneration(input) {
      assertCurrentImageReference(input.generationSettings);
      const id = `run_image_${String(nextId++).padStart(4, "0")}`;
      const job: Job = { id, status: "queued", progress: 0, prompt: input.prompt.trim(), profile: "Image generation", seed: 0, createdAt: now(), outputKind: "image" };
      jobs.set(id, { job, ticks: 0 });
      return copy({ job, ticks: 0 });
    },
    async uploadAsset(file: File, label?: string) {
      if (!file || typeof file.type !== "string" || !file.type.toLowerCase().startsWith("image/")) throw new StudioApiError(422, "invalid_request", "Only image attachments are supported.");
      const assetId = `ast_fake_upload_${String(nextId++).padStart(4, "0")}`;
      uploadedLabels.set(assetId, label?.trim() || file.name || "Uploaded image");
      return assetId;
    },
    async uploadAssetWithMetadata(file: File, label?: string) {
      if (!file || typeof file.type !== "string" || !file.type.toLowerCase().startsWith("image/")) throw new StudioApiError(422, "invalid_request", "Only image attachments are supported.");
      const assetId = `ast_fake_upload_${String(nextId++).padStart(4, "0")}`;
      const nextLabel = label?.trim() || file.name || "Uploaded image";
      uploadedLabels.set(assetId, nextLabel);
      return { assetId, checksum: "a".repeat(64), label: nextLabel };
    },
    async renameAsset(assetId: string, label: string) {
      if (!uploadedLabels.has(assetId)) throw new StudioApiError(404, "not_found", "Asset is unavailable");
      const nextLabel = label.trim();
      if (!nextLabel) throw new StudioApiError(422, "invalid_request", "Asset name is required");
      uploadedLabels.set(assetId, nextLabel);
      return { assetId, label: nextLabel, checksum: "a".repeat(64) };
    },
    async getGeneration(runId) {
      const entry = jobs.get(runId);
      if (!entry) throw new StudioApiError(404, "not_found", "The requested generation was not found.");
      advance(entry);
      return copy(entry);
    },
    async cancelGeneration(runId) {
      const entry = jobs.get(runId);
      if (!entry) throw new StudioApiError(404, "not_found", "The requested generation was not found.");
      if (entry.job.status !== "succeeded") entry.job.status = "cancelled";
      return copy(entry);
    },
    async retryGeneration(runId) {
      const entry = jobs.get(runId);
      if (!entry) throw new StudioApiError(404, "not_found", "The requested generation was not found.");
      entry.job.status = "queued"; entry.job.progress = 0; entry.job.output = undefined; entry.ticks = 0;
      return copy(entry);
    },
  } satisfies UploadCapableImageGenerationClient;
}

function imageApiError(status: number, _body: unknown): StudioApiError {
  const code = status === 401 ? "unauthorized" : status === 403 ? "forbidden" : status === 404 ? "not_found" : status === 409 ? "conflict" : status === 422 ? "invalid_request" : "request_error";
  const message = code === "unauthorized" ? "Authentication is required to use the Studio." : code === "forbidden" ? "This Studio session does not have access to that resource." : code === "not_found" ? "The requested Studio resource was not found." : code === "invalid_request" ? "The Studio request could not be accepted." : code === "conflict" ? "The Studio resource changed; reload before continuing." : "The Studio request could not be completed.";
  return new StudioApiError(status, code, message);
}
