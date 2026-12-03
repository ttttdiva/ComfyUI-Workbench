import type { AdoptedCharacter, SharedCharacterClient } from "./api/sharedCharacterClient";
import { ImageAspectChoices } from "./ImageAspectChoices";
import { ImageWorkspaceSlot, useImageWorkspaceLayout } from "./ImageWorkspaceLayout";
import { MaterialMentionTextarea, foldMaterialHandle, type MaterialBinding } from "./MaterialMentionTextarea";
import { readSavedMaterialBindings } from "./materialBindings";
import type { MaterialMention } from "./api/variationProgramTypes";
import { MaterialEditor } from "./MaterialEditor";
import { WardrobeCatalog, extractWardrobeTags, wardrobeFileLabel, wardrobeReferenceAssets, type WardrobeCategory } from "./WardrobeCatalog";
import { PromptProfileSettings } from "./PromptProfileSettings";
import { resolveImagePromptProfileId } from "./api/llmClient";
import { CharacterCatalogPicker } from "./CharacterCatalogPicker";
import { ImageDropPurposeModal, type ImageDropPurposeDecision, type ImageReferenceSubtype } from "./ImageDropPurposeModal";
import { applyCatalogCharacterToSlot } from "./characterCatalogSelection";
import type { CharacterCatalogApiClient } from "./api/characterCatalogClient";
import { maskedEditIssue, segmentationTarget } from "./conversation/localEdit";
import { videoFramePreview } from "./conversation/videoFrame";
import type { StyleTuningDraft } from "./api/styleTuningTypes";
import { ImageRegionEditor } from "./components/ImageRegionEditor";
import { emptyImageRegionPlan, imageRegionPlanIssue } from "./api/imageRegionSemantics";
import { LoraBrowser } from "./LoraBrowser";
import { ImageInspectorTabs } from "./ImageInspectorTabs";
import "./ImageInspector.css";
import { ImageWorkbenchSection, openImageWorkbenchSection } from "./ImageWorkbenchSection";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { imageGenerationErrorMessage, type Job } from "./api/types";
import { useLocale } from "./i18n";
import type { LibraryAsset } from "./api/coreTypes";
import { isMossCaptionJobActive, isMossCaptionJobFullySuccessful } from "./api/mossCaptionTypes";
import type { MossCaptionApiClient, MossCaptionCapabilities, MossCaptionJob } from "./api/mossCaptionTypes";
import type { CanvasApiClient, CanvasImageContextResult } from "./api/canvasTypes";
import { DEFAULT_IMAGE_SAVE_SETTINGS, EMPTY_IMAGE_GENERATION_SEMANTICS, IMAGE_GENERATION_MAX_GENERIC_REFERENCES, IMAGE_GENERATION_PROMPT_MAX_LENGTH, defaultImageSaveQuality, flux3KleinSizePresets, imageSaveToWire, isPh3ImageSelection, isFlux3KleinImageSelection, normalizeImageSaveSettings } from "./api/imageGenerationTypes";
import type { ImageAvailabilityIssue, ImageControlSpec, ImageFixedRecipe, ImageGenerationApiClient, ImageGenerationCapabilities, ImageGenerationCatalog, ImageGenerationInput, ImageGenerationSemantics, ImageLoraOption, ImageModelSelection, ImageRecommendationPresetRef, ImageSaveSettings, ImageStructuredCapabilities } from "./api/imageGenerationTypes";
import { mapImageGenerationHistorySemantics } from "./api/imageGenerationClient";
import { StudioApiError } from "./api/client";
import { hasRetiredImageReference, isImageReferenceProvenanceSetting, RETIRED_ANIMA_INPAINT_REFERENCE_ID, RETIRED_IMAGE_REFERENCE_REASON } from "./api/imageReferenceSettings";
import { useProtectedMedia, type ProtectedMediaLoader } from "./Gallery";
import { VariationProgramComposer } from "./VariationProgramComposer";
import { PromptBundleQuickSelect } from "./PromptBundleQuickSelect";
import { styleComparisonIdFromLocation } from "./StyleComparisonWorkspace";
import type { VariationProgramApiClient } from "./api/variationProgramTypes";
import type { ImageGenerationSemanticInput } from "./api/imageGenerationTypes";
import { NovelAIAdvancedControls, changeImageGuidanceMode } from "./NovelAIAdvancedControls";
import { ImageCommandComposer } from "./ImageCommandComposer.tsx";
import type { PresetApiClient, PresetAttachment, PresetInput, PresetRevision, ResolvedPreset } from "./api/presetTypes";
import {
  EMPTY_IMAGE_COMMAND_DRAFT,
  IMAGE_COMMAND_WORKBENCH_SLOTS,
  addImageCommandFragment,
  buildDirectComposeStageOverrides,
  imageCommandCandidatePartySizes,
  imageCommandWorkbenchSlotLabel,
  isImageCommandRole,
  isImageCommandSlotRole,
  removeImageCommandDirective,
  removeImageCommandFragment,
  selectEligibleImageCommandCandidates,
  toImageCommandComponentRef,
  toImageCommandFragmentRef,
  upsertImageCommandDirective,
  type ImageCommandCandidateProjection,
  type ImageCommandDraft,
  type ImageCommandRole,
  type ImageCommandWorkbenchSlot,
} from "./imageCommandComposer.ts";
import type { PromptComponent, PromptProgram, PromptProgramRevision, PromptSchema, PromptSchemaRevision } from "./api/variationProgramTypes";
import type { AssistantArtifact, ReferencePlanItem } from "./api/assistantEditingClient";
import type { GenerationReferencePin } from "./api/assistantEditingTypes";
import type { CreationArtifact, CreationArtifactDraftState, CreationArtifactPin, CreationArtifactOutput, CreationArtifactSaveTransitionReceipt } from "./api/creationArtifactsClient";
import type { PrimaryGenerateState } from "./CurrentCreation";
import type { MediaFirstInpaintBridge } from "./MediaCreateWorkspace";
import { Input, SelectMenu } from "./StudioPrimitives";
import type { CharacterSlotComponents } from "./NovelAIAdvancedControls";
import { PromptAssistProvider, PromptAssistTextarea, promptWeightSyntaxFor, usePromptAssistSettings, type PromptAssistSettings } from "./PromptAssist";
import { stripPromptComments } from "./promptText";
import type { TagDictionaryApiClient } from "./api/tagDictionaryClient";
import { planMetadataRestore, TRUSTED_IMAGE_HISTORY, type ImageMetadataProjection } from "./metadataRestore";
import { generationFingerprint, shouldWarnDuplicate, type SubmittedGeneration } from "./duplicateGuard";
import { WildcardBatchDialog, hasWildcardSyntax, type WildcardBatchItem } from "./WildcardBatchDialog";
import type { FocusInpaintPreparation, FocusInpaintSettings, ImageToolsApiClient } from "./api/imageToolsClient";
import { InlineHelp } from "./components/ui";
import ImageQualityControls, { IMAGE_QUALITY_CONTROL_IDS } from "./ImageQualityControls";
import ImageRecommendationsPanel from "./ImageRecommendationsPanel";
import { initialRecommendationSwitches, loraRecommendation, modelRecommendation, type ImageRecommendationSwitches, type RecommendationEditPatch, type RecommendationResource, type RecommendationScalar } from "./imageRecommendations";
import RepairSequenceControls from "./RepairSequenceControls";
import {
  autoStartBodyRepair,
  createRepairSequenceContinuation,
  createRepairSequenceIdempotencyKey,
  type RepairSequenceApiClient,
  type RepairMaskPresetCatalog,
  type RepairSequenceSnapshot,
} from "./api/repairSequenceClient";
import type { BodyRepairGenerateSettings, BodyRepairPlan } from "./api/imageGenerationTypes";

const PROMPT_WORKBENCH_COMPACT_PICKS = 3;

function isRepairSequenceActiveStatus(status: RepairSequenceSnapshot["status"] | undefined): status is "focus_prepare" | "focus_generation" | "focus_composite" | "body_repair" {
  return status === "focus_prepare" || status === "focus_generation" || status === "focus_composite" || status === "body_repair";
}

type FocusPlanSnapshotInput = FocusInpaintPreparation & { maskChecksum?: string };

function ownsFocusGenerationSnapshot(snapshot: RepairSequenceSnapshot | undefined, plan: FocusPlanSnapshotInput | undefined, runId: string | undefined): boolean {
  return Boolean(snapshot
    && plan
    && runId
    && snapshot.status === "focus_generation"
    && snapshot.focusRunId === runId
    && plan.sourceType === "output_version"
    && snapshot.sourceOutputVersionId === plan.sourceId
    && snapshot.sourceAssetId === plan.sourceAssetId
    && snapshot.sourceChecksum === plan.sourceChecksum
    && snapshot.maskAssetId === plan.maskAssetId
    && snapshot.maskChecksum === plan.maskChecksum);
}

function terminalFocusRepairSequenceSnapshot(snapshot: RepairSequenceSnapshot, job: Job): RepairSequenceSnapshot | undefined {
  if (!["failed", "cancelled", "quarantined"].includes(job.status)) return undefined;
  const cancelled = job.status === "cancelled";
  return {
    ...snapshot,
    status: cancelled ? "cancelled" : "failed",
    errorCode: cancelled ? "cancelled" : job.errorCode ?? "generation_failed",
    errorMessage: cancelled
      ? "Focus Inpaint generation was cancelled before compositing."
      : "Focus Inpaint generation failed before compositing.",
  };
}

function workbenchPickerCategory(namespacePath: string | undefined): string {
  const parts = (namespacePath ?? "").split("/").filter(Boolean);
  if (parts.length >= 2) return parts[parts.length - 2];
  return parts[0] || "general";
}

function groupWorkbenchPickerCandidates(candidates: ImageCommandCandidateProjection[]): Array<[string, ImageCommandCandidateProjection[]]> {
  const groups = new Map<string, ImageCommandCandidateProjection[]>();
  for (const candidate of candidates) {
    const key = workbenchPickerCategory(candidate.namespacePath);
    const current = groups.get(key);
    if (current) current.push(candidate);
    else groups.set(key, [candidate]);
  }
  return Array.from(groups.entries()).sort(([left], [right]) => left.localeCompare(right, undefined, { sensitivity: "base" }));
}

const CANONICAL_DIRECT_PROGRAM_ID = "vpg_direct_compose";
const CANONICAL_DIRECT_PROGRAM_REVISION_ID = "vpgr_direct_compose_v1";
const CANONICAL_PROMPT_SCHEMA_ID = "vps_default";
const CANONICAL_PROMPT_SCHEMA_REVISION_ID = "vpsr_default_v1";
const DIRECT_COMPOSE_ROLE_SET = new Set(["pose", "character", "outfit", "expression", "situation", "composition", "background", "camera", "lighting"]);
const hasAssetChecksum = (asset: LibraryAsset) => /^[a-f0-9]{64}$/i.test(asset.checksum);
const EMPTY_PRESET_ITEMS: readonly PresetRevision[] = [];

function isCompatibleDirectComposeProgram(program: PromptProgram): boolean {
  const revision = program.latestRevision;
  if (!revision) return false;
  return program.status === "active" && (revision.programKind ?? revision.kind) === "direct_compose" && (revision.maxPartySize ?? 0) >= 1 && (revision.maxPartySize ?? 0) <= 3 && Boolean(revision.stages?.some((stage) => DIRECT_COMPOSE_ROLE_SET.has(stage.roleId)));
}

function isCompatiblePromptSchema(schema: PromptSchema): boolean {
  return schema.status === "active" && Boolean(schema.latestRevision) && (schema.latestRevision?.categoryOrder ?? []).includes("positive");
}

export interface ImagePromptAssistantResult {
  positive: string;
  negative: string;
  modelLabel?: string;
  revisionId?: string;
  referencePlan?: ReferencePlanItem[];
}

export interface ImagePromptAssistantOption {
  key: string;
  providerId: string;
  modelId: string;
  label: string;
  providerLabel: string;
  available: boolean;
  verification: string;
  requiresExternalEgress?: boolean;
  defaultMaxCostMicros?: number;
}

export interface ImagePromptAssistant {
  result?: ImagePromptAssistantResult;
  modelLabel?: string;
  busy?: boolean;
  available?: boolean;
  error?: string;
  options?: ImagePromptAssistantOption[];
  selectedKey?: string;
  onSelectionChange?: (key: string) => void;
  externalEgressApproved?: boolean;
  onExternalEgressApprovedChange?: (approved: boolean) => void;
  onOptimize?: (input: {
    instruction: string;
    positive: string;
    negative: string;
    imageModelSelectionId?: string;
    /** Project設定でモデル系統別規則がONのとき、選択中モデルから解決したProfile ID。 */
    targetPromptProfileId?: string;
    reOptimize: boolean;
    materialBindings: MaterialBinding[];
    activeReferenceModes: string[];
  }) => Promise<ImagePromptAssistantResult | void> | ImagePromptAssistantResult | void;
}

export interface ImageMetadataRestoreOutcome {
  payload: ImageMetadataProjection;
  applied: boolean;
  modelSelectionId?: string;
  artifactId?: string;
  revisionId?: string;
  revisionChecksum?: string;
  assistantHydrationKey?: string;
}

export interface ImageCurrentCreationState {
  negative?: string;
  references?: GenerationReferencePin[];
  settings?: Record<string, unknown>;
}

export type SaveAsPresetPayload = PresetInput;

export interface ImageDraftReadiness {
  promptReady: boolean;
  saveBlockReason?: string;
}

export interface ImageAssistantDraft {
  prompt: string;
  state: ImageCurrentCreationState;
  roles: string[];
  saveBlockReason?: string;
}

export interface ImageGenerationComposerProps {
  onDraftMutation?: () => void;
  onDraftReadinessChange?: (readiness: ImageDraftReadiness) => void;
  assistantDraftRef?: { current: (() => ImageAssistantDraft) | undefined };
  pendingStyleTags?: { id: string; tags: string; negativeTags?: string };
  onStyleTagsConsumed?: () => void;
  styleTuningDraftRef?: { current?: () => StyleTuningDraft };
  apiClient: ImageGenerationApiClient;
  assets: LibraryAsset[];
  prompt: string;
  setPrompt: (value: string) => void;
  onJobCreated: (job: Job) => void;
  onOpenLibrary: () => void;
  onOpenMaterials?: () => void;
  onOpenSettings?: () => void;
  loadAssetMedia?: ProtectedMediaLoader;
  /** Optional workspace-owned Assistant bridge.  The composer never selects
   * a provider or sends a raw provider payload. */
  promptAssistant?: ImagePromptAssistant;
  /** Current server-owned Assistant artifact, when the revision sheet has
   * hydrated one. It is used only to pin the existing Generate request. */
  assistantArtifact?: AssistantArtifact;
  /** When true, the app-level durable Assistant owns instruction/revision
   * edits; this composer must not copy an instruction into the current
   * canonical prompt. */
  assistantEditingEnabled?: boolean;
  /** Project Creation document currently selected in the unified shell. */
  activeCreationArtifact?: CreationArtifact;
  /** Owner-issued selection/restore epoch for a save-to-Generate continuation. */
  creationArtifactRestoreEpoch?: number;
  /** Exact owner receipt matching the save revision and restore boundary. */
  creationArtifactSaveTransition?: CreationArtifactSaveTransitionReceipt;
  previewOutput?: CreationArtifactOutput;
  /** Whether previewOutput came from an explicit source selection. */
  previewOutputIsExplicit?: boolean;
  /** CAS save used by the unified shell before an artifact-owned Generate. */
  onCreationArtifactSave?: (artifact: CreationArtifact, prompt: string, state?: CreationArtifactDraftState) => Promise<CreationArtifact>;
  /** Generic Prompt Program V2 service. V2 is the default Variations surface. */
  variationProgramApiClient?: VariationProgramApiClient;
  /** App-owned ordered Generation Preset stack. */
  activePresetIds?: readonly string[];
  /** Rich preset projections used for labels and local fallback resolution. */
  presetItems?: readonly PresetRevision[];
  presetApiClient?: PresetApiClient;
  onPresetStackChange?: (presetIds: string[]) => void;
  /** Save the current semantic draft without changing the active stack. */
  onSaveAsPreset?: (payload: SaveAsPresetPayload) => Promise<PresetRevision | void> | PresetRevision | void;
  /** Open Studio Help at a topic (for example slash-commands). */
  onOpenHelp?: (topic?: string) => void;
  /** Prompt Library → Create handoff; applied as structured identity once. */
  pendingPromptComponent?: PromptComponent;
  /** 41採用版とキャラ部品のリンク。表示用で、生成時の版はserverが解決して固定する。 */
  sharedCharacterClient?: SharedCharacterClient;
  onPromptComponentConsumed?: () => void;
  /** When the artifact shell owns the primary action, avoid a second Generate
   * button inside the legacy form while keeping keyboard semantics in the
   * shell. */
  hidePrimaryGenerate?: boolean;
  /** Imperative bridge used only by the artifact shell's single Generate
   * action. The semantic submit function remains owned by this composer. */
  primaryGenerateRef?: { current?: () => void | Promise<void> };
  /** Hide legacy Manual/Variations taxonomy beneath the unified Create shell. */
  consolidatedPrimary?: boolean;
  /** Imperative output-action bridge for opening Variation from the shell. */
  openVariationRef?: { current?: () => void };
  /** Reports current semantic fields for the artifact Save action. */
  onCurrentCreationStateChange?: (state: ImageCurrentCreationState) => void;
  /** Keep the app-owned Library projection fresh after inline upload/rename. */
  onAssetChange?: (asset: LibraryAsset) => void;
  /** Reports the live semantic/capability gate for the shell Generate action. */
  onPrimaryGenerateStateChange?: (state: PrimaryGenerateState) => void;
  /** Media-first Primary Create presentation; semantic submit owners stay here. */
  mediaFirst?: boolean;
  referencePickerRef?: { current?: (assetId?: string, role?: string) => void };
  onReferenceRolesChange?: (roles: Array<{ value: string; label: string }>) => void;
  /** Stage-native Inpaint bridge. Fail-closed when upload or capability is missing. */
  inpaintBridgeRef?: { current?: MediaFirstInpaintBridge };
  /** Workspace Tag Dictionary for prompt autocomplete and related tags. */
  tagDictionaryApiClient?: TagDictionaryApiClient;
  characterCatalogApiClient?: CharacterCatalogApiClient;
  characterCatalogProjectId?: string;
  projectScopeKey?: string;
  /** Owner側が画像モデルカタログを再読込するための世代番号。 */
  imageCatalogRefreshKey?: number;
  /** Image Tools lane; enables Focus Inpaint (crop prepare + composite Run). */
  imageToolsApiClient?: ImageToolsApiClient;
  /** Existing Canvas Agent image-context tool; called only after explicit opt-in. */
  canvasApiClient?: Pick<CanvasApiClient, "requestImageContext" | "getAssetTags" | "saveAssetTags"> & Partial<Pick<CanvasApiClient, "analyzeAssetTags">>;
  /** Existing MOSS Caption client used to read an explicitly queued vision job. */
  mossCaptionApiClient?: MossCaptionApiClient;
  /** Optional Focus Inpaint → Body Repair continuation lane. */
  repairSequenceApiClient?: RepairSequenceApiClient;
  repairSequenceSnapshot?: RepairSequenceSnapshot;
  onRepairSequenceSnapshotChange?: (snapshot: RepairSequenceSnapshot | undefined) => void;
  /** Allowlisted image metadata to load into Create (Metadata Inspector). */
  pendingMetadataRestore?: ImageMetadataProjection;
  onMetadataRestoreConsumed?: () => void;
  metadataRestoreIsCurrent?: (payload: ImageMetadataProjection) => boolean;
  /** Commits owner-level prompt/preset changes only after restore gates pass. */
  onMetadataRestoreApplied?: (outcome: ImageMetadataRestoreOutcome) => void;
  /** Concrete prompts from Prompt Search to review as one batch. */
  pendingBatchPrompts?: string[];
  onBatchPromptsConsumed?: () => void;
  onInpaintBridgeChange?: (bridge: MediaFirstInpaintBridge | undefined) => void;
}

interface InlineImageAttachment {
  id: string;
  label: string;
  previewUrl: string;
  file?: File;
  assetId?: string;
  checksum?: string;
  /** Local semantic role for an inline image.  The role is resolved to the
   * provider-neutral imageSemantics/attachmentRoles contract before queueing. */
  role?: string;
  uploading?: boolean;
  error?: string;
}

interface ImageContextRequestState {
  sourceId: string;
  checksum: string;
  userInstruction: string;
  taggerLicenseAcknowledged: boolean;
  idempotencyKey: string;
  requestStatus: "requesting" | "requested" | "error";
  result?: CanvasImageContextResult;
  visionJob?: MossCaptionJob;
  visionPollError?: string;
  visionStatusRefreshPending?: boolean;
}

const IMAGE_CONTEXT_FAMILY_LABELS = [
  { id: "character", label: "Character" },
  { id: "attire", label: "衣装" },
  { id: "hair", label: "髪" },
  { id: "face", label: "表情・顔" },
  { id: "pose", label: "Pose" },
  { id: "background", label: "Background" },
  { id: "style", label: "Style" },
] as const;

function imageContextKey(sourceId: string, checksum: string): string {
  return `${sourceId}:${checksum.toLowerCase()}`;
}

function imageContextInstruction(engine?: "tagger" | "vision"): string {
  if (engine === "vision") return "タグは不要。この画像の説明・キャプションを抽出してください。";
  if (engine === "tagger") return "この画像のキャラクター、衣装、髪型、顔、ポーズ、背景、スタイルのタグを抽出してください。";
  return "この画像のタグとキャプションを抽出してください。";
}

function imageContextHasNoRequestedWork(result: CanvasImageContextResult | undefined): boolean {
  return Boolean(result
    && result.requestedFamilies.length === 0
    && result.vision.status === "not_requested"
    && result.tagger.status === "not_requested");
}

function imageContextRequestIsPending(state: ImageContextRequestState | undefined, userInstruction: string): boolean {
  if (state?.requestStatus === "requesting") return true;
  if (state?.requestStatus !== "requested" || state.userInstruction !== userInstruction) return false;
  if (!state.result) return true;
  if (imageContextHasNoRequestedWork(state.result)) return false;
  if (state.result.vision.status === "not_requested") return true;
  // Taggerが未同意・利用不可でも、既存MOSS jobの再作成を防ぐ。
  // 状態未確認・active・状態取得失敗・成功captionは同じ依頼に保持し、
  // 指示が編集されるまで複合依頼を再送しない。
  const visionPending = state.visionPollError !== undefined
    || state.visionStatusRefreshPending === true
    || !state.visionJob
    || isMossCaptionJobActive(state.visionJob.status)
    || state.visionJob.status === "succeeded";
  if (state.result.vision.status === "queued" && visionPending) return true;
  if (state.result.tagger.status === "unauthorized" || state.result.tagger.status === "unavailable") return false;
  if (state.result.vision.status === "unavailable") return false;
  return visionPending;
}

function imageContextRequestCanRetry(state: ImageContextRequestState | undefined, userInstruction: string): boolean {
  if (!state || state.userInstruction !== userInstruction) return false;
  if (imageContextRequestIsPending(state, userInstruction)) return false;
  if (state.requestStatus === "error") return true;
  if (state.requestStatus !== "requested" || !state.result) return false;
  if (imageContextHasNoRequestedWork(state.result)) return true;
  if (state.result.tagger.status === "unauthorized" || state.result.tagger.status === "unavailable") return true;
  if (state.result.vision.status === "unavailable") return true;
  return Boolean(state.visionJob && !isMossCaptionJobActive(state.visionJob.status) && state.visionJob.status !== "succeeded");
}

/** Append a successful short caption once, without changing or generating the prompt implicitly. */
export function appendReferenceCaptionToPrompt(prompt: string, caption: string): string {
  const current = prompt.trim();
  const next = caption.trim().replace(/\s+/g, " ");
  if (!next) return current;
  const normalizedCurrent = current.normalize("NFKC").replace(/\s+/g, " ").toLocaleLowerCase();
  const normalizedNext = next.normalize("NFKC").toLocaleLowerCase();
  if (normalizedCurrent.includes(normalizedNext)) return current;
  return current ? `${current}, ${next}` : next;
}

function successfulImageContextCaption(state: ImageContextRequestState | undefined): string | undefined {
  if (!state?.result || !state.visionJob || !isMossCaptionJobFullySuccessful(state.visionJob)) return undefined;
  const matchingItems = state.visionJob.items.filter((item) => item.sourceType === "asset"
    && item.sourceId === state.sourceId
    && item.checksum.toLowerCase() === state.checksum.toLowerCase()
    && item.status === "succeeded"
    && item.result?.short.trim());
  return matchingItems.length === 1 ? matchingItems[0].result?.short.trim() : undefined;
}

function imageContextStatusText(state: ImageContextRequestState, mossCaptionAvailable: boolean): string {
  const result = state.result;
  if (state.requestStatus === "requesting") return "依頼中…";
  if (state.requestStatus === "error") {
    return imageContextHasNoRequestedWork(result)
      ? "Tagger と Vision は依頼されませんでした。画像解析は開始されていません。再試行してください。"
      : "抽出を依頼できませんでした。もう一度お試しください。";
  }
  if (!result) return "解析依頼の状態を確認できません。";
  if (imageContextHasNoRequestedWork(result)) {
    return "Tagger と Vision は依頼されませんでした。画像解析は開始されていません。再試行してください。";
  }
  if (state.visionStatusRefreshPending) return "Vision jobの状態を再確認しています。";
  const vision = result.vision.status === "queued"
    ? state.visionPollError ? "Vision jobの状態を確認できませんでした。"
      : state.visionJob && isMossCaptionJobFullySuccessful(state.visionJob) && successfulImageContextCaption(state) ? "汎用MOSS Captionを確認しました。"
        : state.visionJob && isMossCaptionJobFullySuccessful(state.visionJob) ? "MOSS Captionの対象Asset/checksumが一致しません。"
        : state.visionJob && !isMossCaptionJobActive(state.visionJob.status) ? "MOSS Captionは完了しませんでした。"
          : mossCaptionAvailable ? "Visionを依頼済み・結果を確認中です。" : "Visionを依頼済み・MOSS Caption clientがないため結果は未確認です。"
    : result.vision.status === "unavailable" ? `Visionは利用できません。${result.vision.reason ?? ""}`
      : "Visionは依頼されていません。";
  const tagger = result.tagger.status === "ok"
    ? `${result.tagger.model?.tagger_id === "wd-eva02-tagger-2026-canary" ? "WD EVA02 2026 Canary" : "CL Tagger v2"}がconfidence付き候補${result.tagger.tags?.length ?? 0}件を返しました。`
    : result.tagger.status === "unauthorized"
      ? `CL Taggerは未実行です。${result.tagger.reason ?? "利用前の同意が必要です。"}`
      : result.tagger.status === "unavailable"
        ? `CL Taggerを利用できません。${result.tagger.reason ?? ""}`
        : "Taggerは依頼されていません。";
  const requested = result.requestedFamilies.length ? `依頼先: ${result.requestedFamilies.join(" / ")}。` : "解析依頼を受け付けました。";
  return `${requested} ${vision} ${tagger}`;
}

type ImageAttachmentRole = "image-to-image" | "reference" | "vibe" | string;

interface ImageAttachmentRoleOption {
  value: ImageAttachmentRole;
  label: string;
  description?: string;
}

function imageAttachmentRoleLabel(role: string): string {
  const normalized = role.trim().toLowerCase();
  if (normalized === "image-to-image" || normalized === "image_to_image" || normalized === "img2img" || normalized === "base") return "Base / img2img";
  if (normalized === "reference" || normalized === "visual-reference" || normalized === "visual_reference") return "Visual / reference";
  if (normalized === "vibe" || normalized === "style" || normalized === "style-vibe" || normalized === "style_vibe") return "Style / vibe";
  if (normalized === "pose_structure") return "Pose / structure";
  if (normalized === "pose" || normalized === "control" || normalized === "pose-control" || normalized === "pose_control") return "Pose / control";
  return role.replace(/[_.-]+/g, " ").replace(/\b\w/g, (character) => character.toUpperCase());
}

function canonicalImageAttachmentRole(role: string): ImageAttachmentRole {
  const normalized = role.trim().toLowerCase();
  if (["image-to-image", "image_to_image", "img2img", "base"].includes(normalized)) return "image-to-image";
  if (["reference", "visual-reference", "visual_reference"].includes(normalized)) return "reference";
  if (["vibe", "style", "style-vibe", "style_vibe"].includes(normalized)) return "vibe";
  if (["inpaint", "mask-inpaint", "mask_inpaint"].includes(normalized)) return "inpaint";
  return role.trim();
}

/**
 * Newer catalog projections may advertise extra image-input roles while old
 * clients know only the structured image semantics below. Keep this reader
 * deliberately permissive and identity-only: the server remains responsible
 * for validating any role that eventually crosses the API boundary.
 */
function declaredImageAttachmentRoles(selection: ImageModelSelection | undefined): ImageAttachmentRoleOption[] {
  if (!selection) return [];
  const source = selection as unknown as Record<string, unknown>;
  const structured = source.structuredCapabilities && typeof source.structuredCapabilities === "object"
    ? source.structuredCapabilities as Record<string, unknown>
    : {};
  const raw = source.supportedAttachmentRoles
    ?? source.supported_attachment_roles
    ?? source.attachmentRoles
    ?? source.attachment_roles
    ?? source.inputRoles
    ?? source.input_roles
    ?? source.supportedBindingRoles
    ?? source.supported_binding_roles
    ?? source.supportedRoles
    ?? source.supported_roles
    ?? structured.supportedAttachmentRoles
    ?? structured.supported_attachment_roles
    ?? structured.inputRoles
    ?? structured.input_roles
    ?? structured.supportedBindingRoles
    ?? structured.supported_binding_roles
    ?? structured.supportedRoles
    ?? structured.supported_roles;
  const rows: unknown[] = Array.isArray(raw)
    ? raw
    : raw && typeof raw === "object"
      ? Object.entries(raw as Record<string, unknown>).map(([id, value]) => value && typeof value === "object" && !Array.isArray(value) ? { ...(value as Record<string, unknown>), id } : { id, label: typeof value === "string" ? value : undefined })
      : [];
  if (!rows.length) return [];
  return rows.map((item): ImageAttachmentRoleOption | undefined => {
    if (typeof item === "string" && item.trim()) {
      const value = canonicalImageAttachmentRole(item);
      if (!/^[a-z][a-z0-9_.-]{0,63}$/i.test(value)) return undefined;
      return { value, label: imageAttachmentRoleLabel(value) };
    }
    if (!item || typeof item !== "object" || Array.isArray(item)) return undefined;
    const row = item as Record<string, unknown>;
    if (row.enabled === false || row.available === false || row.verification === "blocked" || row.verification === "unverified" || row.verification === "unconfigured") return undefined;
    const value = typeof row.id === "string" ? row.id : typeof row.value === "string" ? row.value : typeof row.role === "string" ? row.role : "";
    if (!value.trim()) return undefined;
    if (!/^[a-z][a-z0-9_.-]{0,63}$/i.test(value.trim())) return undefined;
    const label = typeof row.label === "string" && row.label.trim() ? row.label : imageAttachmentRoleLabel(value);
    const description = typeof row.description === "string" && row.description.trim() ? row.description : undefined;
    const canonical = canonicalImageAttachmentRole(value);
    return { value: canonical, label: canonical === value.trim() ? label : imageAttachmentRoleLabel(canonical), ...(description ? { description } : {}) };
  }).filter((item): item is ImageAttachmentRoleOption => Boolean(item));
}

type ExtendedImageGenerationInput = ImageGenerationInput & { negativePrompt?: string; seed?: number; recommendationSwitches?: ImageRecommendationSwitches };
interface PromptFragmentIdentity {
  componentId: string;
  componentRevisionId: string;
  label: string;
  namespacePath: string;
}
type ExtendedSemanticInput = ImageGenerationSemanticInput & { promptFragments?: PromptFragmentIdentity[]; presetIds?: string[]; recommendationSwitches?: ImageRecommendationSwitches };
type UploadCapableImageGenerationApiClient = ImageGenerationApiClient & {
  uploadAsset?: (file: File, label?: string) => Promise<string>;
  uploadAssetWithMetadata?: (file: File, label?: string) => Promise<{ assetId: string; checksum: string; label?: string }>;
  renameAsset?: (assetId: string, label: string) => Promise<{ assetId: string; label: string; checksum?: string }>;
};

const fallbackCapabilities: ImageGenerationCapabilities = {
  enabled: false,
  available: false,
  maxInputAssets: 3,
  singleImageOnly: false,
  freeTierProfile: "legacy",
  defaultSteps: 0,
  baseImageFreeEligible: false,
  defaultWidth: 1024,
  defaultHeight: 1024,
  sizePresets: [],
  customSize: false,
  requiresMeteredConfirmation: false,
  sizeAlignment: 1,
  minWidth: 1,
  maxWidth: 8192,
  minHeight: 1,
  maxHeight: 8192,
  maxPixels: 67_108_864,
  aspectRatios: [],
  capabilities: [],
  refreshedAt: "",
};

const fallbackCatalog: ImageGenerationCatalog = {
  selections: [],
  engines: [],
  families: [],
  models: [],
  controls: [],
  defaults: {},
  available: false,
  issues: [],
  serverTime: "",
};

function generationError(error: unknown): string {
  if (error instanceof StudioApiError && (error.status === 401 || error.status === 403)) return error.message;
  if (error instanceof StudioApiError && error.status === 409) return "This image request changed on the server; try again.";
  return "The image could not be added to the queue yet.";
}

function canonicalAssetPreview(asset: LibraryAsset): string {
  const source = asset.thumbnailUrl ?? asset.posterUrl ?? asset.contentUrl;
  try {
    const parsed = new URL(source, "http://studio.local");
    if (parsed.origin !== "http://studio.local" || !/^\/api\/v1\/assets\/ast_[A-Za-z0-9_-]+\/(?:content|thumbnail|poster)$/.test(parsed.pathname) || parsed.search || parsed.hash) return "";
    return parsed.pathname;
  } catch {
    return "";
  }
}

const SERVER_RUN_ID_PATTERN = /^run_[A-Za-z0-9_-]{8,160}$/;
const SERVER_OUTPUT_VERSION_ID_PATTERN = /^outv_[A-Za-z0-9_-]{8,160}$/;
const SERVER_ASSET_ID_PATTERN = /^ast_[A-Za-z0-9_-]{8,160}$/;
const SHA256_CHECKSUM_PATTERN = /^[a-f0-9]{64}$/;
type ServerAuthoritativeReadyImageOutput = NonNullable<CreationArtifact["latestOutput"]> & {
  runId: string;
  outputVersionId: string;
  assetId: string;
  assetRoute: string;
  checksum: string;
  width: number;
  height: number;
};

type VerifiedVideoFrameReadyImageOutput = NonNullable<CreationArtifact["latestOutput"]> & {
  sourceKind: "video_frame";
  media: "image";
  status: "ready";
  assetId: string;
  assetRoute: string;
  checksum: string;
  width: number;
  height: number;
};

/**
 * A Project output is a usable semantic source only when its identity and
 * protected media route are still the exact server projection.  In
 * particular, requested dimensions and arbitrary asset IDs are not evidence
 * that an output can be used as an Inpaint source.
 */
export function isServerAuthoritativeReadyImageOutput(output: CreationArtifact["latestOutput"]): output is ServerAuthoritativeReadyImageOutput {
  if (!output || output.media !== "image" || output.status !== "succeeded") return false;
  if (!output.runId || !SERVER_RUN_ID_PATTERN.test(output.runId)) return false;
  if (!output.outputVersionId || !SERVER_OUTPUT_VERSION_ID_PATTERN.test(output.outputVersionId)) return false;
  if (!output.assetId || !SERVER_ASSET_ID_PATTERN.test(output.assetId)) return false;
  if (!output.checksum || !SHA256_CHECKSUM_PATTERN.test(output.checksum)) return false;
  if (typeof output.width !== "number" || !Number.isFinite(output.width) || !Number.isInteger(output.width) || output.width <= 0) return false;
  if (typeof output.height !== "number" || !Number.isFinite(output.height) || !Number.isInteger(output.height) || output.height <= 0) return false;
  return output.assetRoute === `/api/v1/assets/${output.assetId}/content`;
}

export function isVerifiedVideoFrameReadyImageOutput(output: CreationArtifact["latestOutput"]): output is VerifiedVideoFrameReadyImageOutput {
  if (!output || output.sourceKind !== "video_frame" || output.media !== "image" || output.status !== "ready") return false;
  if (!output.assetId || !SERVER_ASSET_ID_PATTERN.test(output.assetId)) return false;
  if (!output.checksum || !SHA256_CHECKSUM_PATTERN.test(output.checksum)) return false;
  if (typeof output.width !== "number" || !Number.isInteger(output.width) || output.width <= 0 || typeof output.height !== "number" || !Number.isInteger(output.height) || output.height <= 0) return false;
  return output.assetRoute === `/api/v1/assets/${output.assetId}/content`;
}

function sameImmutableOutput(left?: CreationArtifactOutput, right?: CreationArtifactOutput): boolean {
  if (!left || !right || left.assetId !== right.assetId || left.checksum !== right.checksum) return false;
  if (right.outputVersionId && left.outputVersionId !== right.outputVersionId) return false;
  if (right.runId && left.runId !== right.runId) return false;
  return true;
}

type OutputLineageIdentity = { runId?: string; outputVersionId?: string; assetId?: string; checksum?: string };

type LateCompositeCancellationTarget = { runId: string; cancel: () => Promise<unknown>; pending: boolean };

type RepairSequenceCancellationState = {
  artifactKey?: string;
  sourceKey?: string;
  runIds: string[];
  bodyRepairPlanId?: string;
  bodyRepairPlanRevision?: number;
  idempotencyKey: string;
  failed: boolean;
  clearFocus: boolean;
  snapshot?: RepairSequenceSnapshot;
  focusPlan?: FocusInpaintPreparation & { feather: number; maskExpand: number; maskChecksum?: string };
  promise?: Promise<void>;
  operations: Array<() => Promise<unknown>>;
  lateTargets: LateCompositeCancellationTarget[];
};

function outputIdentityKey(output?: OutputLineageIdentity): string | undefined {
  if (!output) return undefined;
  return [output.runId ?? "", output.outputVersionId ?? "", output.assetId ?? "", output.checksum ?? ""].join(":");
}

function restoredLatestOutputKey(projectKey: string | undefined, source?: OutputLineageIdentity, output?: CreationArtifactOutput): string | undefined {
  if (!projectKey || !source || !output) return undefined;
  return [projectKey, source.runId ?? "", source.outputVersionId ?? "", source.assetId ?? "", source.checksum ?? "", outputIdentityKey(output) ?? ""].join(":");
}

/**
 * `sourceOutputId` is the Output identity on the repair wire.  Older saved
 * snapshots used that field for the source Run, so only that exact legacy
 * shape may be used as a Run fallback.  Canonical `out_…` and OutputVersion
 * `outv_…` values must never be sent to a Run route.
 */
function sourceRunIdForSnapshot(snapshot?: RepairSequenceSnapshot): string | undefined {
  if (!snapshot) return undefined;
  if (snapshot.sourceRunId) return SERVER_RUN_ID_PATTERN.test(snapshot.sourceRunId) ? snapshot.sourceRunId : undefined;
  return snapshot.sourceOutputId && SERVER_RUN_ID_PATTERN.test(snapshot.sourceOutputId)
    ? snapshot.sourceOutputId
    : undefined;
}

function contradictsOutputLineage(left?: OutputLineageIdentity, right?: OutputLineageIdentity): boolean {
  if (!left || !right) return false;
  const sameOutputVersion = Boolean(left.outputVersionId && right.outputVersionId && left.outputVersionId === right.outputVersionId);
  const sameAsset = Boolean(left.assetId && right.assetId && left.assetId === right.assetId);
  const differentAsset = Boolean(left.assetId && right.assetId && left.assetId !== right.assetId);
  if (sameOutputVersion && left.runId && right.runId && left.runId !== right.runId) return true;
  if (sameOutputVersion && differentAsset) return true;
  if (left.checksum && right.checksum && left.checksum !== right.checksum && (sameOutputVersion || sameAsset)) return true;
  return Boolean(left.runId && right.runId && left.runId === right.runId && (
    left.outputVersionId && right.outputVersionId && left.outputVersionId !== right.outputVersionId
    || left.assetId && right.assetId && left.assetId !== right.assetId
    || left.checksum && right.checksum && left.checksum !== right.checksum && (
      sameOutputVersion
      || sameAsset
    )
  ));
}

function createInlinePreviewUrl(file: File): string {
  if (typeof URL.createObjectURL === "function") return URL.createObjectURL(file);
  // JSDOM and a few embedded browsers do not expose object URLs.  Keep a
  // deterministic non-empty preview source for the attachment card; the
  // uploaded Asset ID remains the only value sent to the server.
  return `data:${file.type || "image/*"};name=${encodeURIComponent(file.name || "inline-image")}`;
}

function revokeInlinePreviewUrl(url: string): void {
  if (url.startsWith("blob:") && typeof URL.revokeObjectURL === "function") URL.revokeObjectURL(url);
}

function resolveImageControlValue(control: ImageControlSpec, value: string | number | boolean): string | number | boolean {
  if (control.id === "reference_patch_id" && value === RETIRED_ANIMA_INPAINT_REFERENCE_ID) return value;
  if (control.type !== "select" || typeof value !== "string") return value;
  const option = (control.options ?? []).find((item) => item.value === value || item.label === value || item.label.toLowerCase() === value.toLowerCase());
  return option?.value ?? value;
}

function normalizeImageSettings(settings: Record<string, string | number | boolean>, controls: ImageControlSpec[]): Record<string, string | number | boolean> {
  const normalized = { ...settings };
  for (const control of controls) {
    if (control.id === "reference_patch_id" && (normalized.reference_mode === "anima_snapref_char" || normalized.reference_mode === "anima_snapref_v2s" || normalized.reference_mode === "anima_ref_adapter_v2")) {
      delete normalized.reference_patch_id;
      continue;
    }
    if ((control.type === "number" || control.type === "range")
      && typeof control.min === "number"
      && typeof control.max === "number"
      && control.min === control.max) {
      normalized[control.id] = control.min;
      continue;
    }
    const value = normalized[control.id] ?? control.defaultValue;
    if (value !== undefined) normalized[control.id] = resolveImageControlValue(control, value);
  }
  return normalized;
}

const LOCAL_DIMENSION_FALLBACK = { min: 256, max: 2048, step: 32 } as const;

function greatestCommonDivisor(left: number, right: number): number {
  let a = Math.abs(Math.trunc(left));
  let b = Math.abs(Math.trunc(right));
  while (b) {
    const next = a % b;
    a = b;
    b = next;
  }
  return a || 1;
}

/** Convert a concrete local output size to the provider-neutral ratio used by
 * region plans. Existing plans keep their saved target ratio; this helper is
 * only used when a new plan is created or when the current output frame is
 * compared against an existing plan. */
export function imageAspectRatioForDimensions(width: unknown, height: unknown): string | undefined {
  if (typeof width !== "number" || typeof height !== "number" || !Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) return undefined;
  const divisor = greatestCommonDivisor(width, height);
  return `${width / divisor}:${height / divisor}`;
}

/** Validate a local dimension against the selected model's declared control.
 * Older catalogs omitted bounds, so each missing bound retains the historical
 * Workbench fallback independently. */
function localDimensionValueValid(value: unknown, control: ImageControlSpec | undefined): boolean {
  if (typeof value !== "number" || !Number.isFinite(value) || !Number.isInteger(value)) return false;
  const min = typeof control?.min === "number" && Number.isFinite(control.min) ? control.min : LOCAL_DIMENSION_FALLBACK.min;
  const max = typeof control?.max === "number" && Number.isFinite(control.max) ? control.max : LOCAL_DIMENSION_FALLBACK.max;
  const step = typeof control?.step === "number" && Number.isFinite(control.step) && control.step > 0 ? control.step : LOCAL_DIMENSION_FALLBACK.step;
  if (value < min || value > max) return false;
  return Math.abs((value - min) / step - Math.round((value - min) / step)) < 1e-9;
}

function executableImageSettings(settings: Record<string, string | number | boolean>, controls: ImageControlSpec[]): Record<string, string | number | boolean> {
  const declared = new Set(controls.map((control) => control.id));
  const result: Record<string, string | number | boolean> = {};
  for (const [key, value] of Object.entries(settings)) {
    if (!isImageReferenceProvenanceSetting(key) && (declared.has(key) || /^lora_[1-4]_(?:id|strength|enabled)$/.test(key))) result[key] = value;
  }
  return result;
}

function presetGenerationSettings(settings: Record<string, string | number | boolean>, imageSettings: Record<string, unknown>, selection: ImageModelSelection | undefined): Record<string, string | number | boolean> {
  // 旧custom Presetは上位width/heightが実requestで優先された。既定値で再解釈しない。
  if (selection?.executorKind !== "comfy" || (imageSettings.size_preset_id ?? imageSettings.sizePresetId) !== "custom") return settings;
  const dimensions = Object.fromEntries(["width", "height"].flatMap((key) => {
    const value = imageSettings[key];
    return typeof value === "number" && Number.isFinite(value) ? [[key, Math.floor(value)]] : [];
  }));
  return { ...settings, ...dimensions };
}

const IMAGE_LORA_MAX_COUNT = 4;

interface ImageLoraStackEntry {
  adapterId: string;
  strength: number;
  /** Omitted means enabled for legacy metadata/preset rows. */
  enabled?: boolean;
}

function readImageLoraStack(settings: Record<string, string | number | boolean>): ImageLoraStackEntry[] {
  const rows: ImageLoraStackEntry[] = [];
  for (let slot = 1; slot <= IMAGE_LORA_MAX_COUNT; slot += 1) {
    const adapterId = settings["lora_" + slot + "_id"];
    if (typeof adapterId !== "string" || !adapterId) continue;
    const rawStrength = settings["lora_" + slot + "_strength"];
    const strength = typeof rawStrength === "number" && Number.isFinite(rawStrength) ? rawStrength : 1;
    const rawEnabled = settings["lora_" + slot + "_enabled"];
    rows.push({ adapterId, strength, enabled: rawEnabled !== false });
  }
  return rows;
}

function writeImageLoraStack(settings: Record<string, string | number | boolean>, rows: ImageLoraStackEntry[]): Record<string, string | number | boolean> {
  const next = { ...settings };
  for (let slot = 1; slot <= IMAGE_LORA_MAX_COUNT; slot += 1) {
    delete next["lora_" + slot + "_id"];
    delete next["lora_" + slot + "_strength"];
    delete next["lora_" + slot + "_enabled"];
  }
  rows.slice(0, IMAGE_LORA_MAX_COUNT).forEach((row, index) => {
    next["lora_" + (index + 1) + "_id"] = row.adapterId;
    next["lora_" + (index + 1) + "_strength"] = Math.max(-2, Math.min(2, row.strength));
    // Omitted means enabled for backward-compatible request/snapshot payloads;
    // persist the flag only for the explicit disabled state.
    if (row.enabled === false) next["lora_" + (index + 1) + "_enabled"] = false;
  });
  return next;
}

function normalizeImageLoraSettings(
  settings: Record<string, string | number | boolean>,
  selection: ImageModelSelection | undefined,
): Record<string, string | number | boolean> {
  const allowed = new Set((selection?.loraOptions ?? []).map((item) => item.adapterId));
  const maxLoras = Math.max(0, Math.min(IMAGE_LORA_MAX_COUNT, selection?.maxLoras ?? 0));
  const rows = readImageLoraStack(settings).filter((row) => allowed.has(row.adapterId)).slice(0, maxLoras);
  return writeImageLoraStack(settings, rows);
}

function objectValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function parseRecommendationModelSwitchesById(value: unknown): Record<string, ImageRecommendationSwitches["model"]> {
  return Object.fromEntries(Object.entries(objectValue(value)).flatMap(([modelId, raw]) => {
    if (!modelId || !/^ims_[A-Za-z0-9_-]{4,160}$/.test(modelId)) return [];
    const switches = objectValue(raw);
    const parsed = {
      ...(typeof switches.settingsEnabled === "boolean" ? { settingsEnabled: switches.settingsEnabled } : {}),
      ...(typeof switches.promptEnabled === "boolean" ? { promptEnabled: switches.promptEnabled } : {}),
    };
    return Object.keys(parsed).length ? [[modelId, parsed]] as const : [];
  }));
}

function recommendationResourceKeysFromPresetRefs(refs: readonly ImageRecommendationPresetRef[], resourcesByPreset: Record<string, readonly string[]>): Record<string, boolean> {
  return Object.fromEntries(refs.flatMap((reference) => (resourcesByPreset[reference.presetId] ?? []).filter((resource) => /^(?:model|lora):[A-Za-z0-9_.:-]{8,199}$/.test(resource)).map((resource) => [resource, true] as const)));
}

function semanticSettings(value: Record<string, unknown>): Record<string, string | number | boolean> {
  return Object.fromEntries(Object.entries(value).filter(([key, item]) => !isImageReferenceProvenanceSetting(key) && (typeof item === "string" || typeof item === "number" || typeof item === "boolean"))) as Record<string, string | number | boolean>;
}

interface CurrentImageSettingsProjectionOptions {
  browserTransportSelected: boolean;
  dimensionControlsSelected: boolean;
  preserveSizePreset?: boolean;
  hasSizePresets: boolean;
  sizePresetId: string;
  aspectRatio: string;
  customSizeSelected: boolean;
  customWidth: number;
  customHeight: number;
  meteredConfirmed: boolean;
  imageSave: ImageSaveSettings;
  /** Explicit LoRA edits make the current stack authoritative over artifact settings. */
  loraStackEdited?: boolean;
}

/**
 * Project the editable image settings into the Project/PromptDraft state.
 * Provider-specific request envelopes are deliberately kept out of the
 * Comfy/local lane. Legacy markers stay on the immutable source artifact,
 * while unknown server-owned settings are copied through unchanged.
 */
function projectCurrentImageSettings(
  baseSettings: Record<string, unknown>,
  effectiveSettings: Record<string, string | number | boolean>,
  options: CurrentImageSettingsProjectionOptions,
): Record<string, unknown> {
  const settings: Record<string, unknown> = { ...baseSettings };
  if (options.loraStackEdited) {
    // An explicit stack edit, including Remove-all, owns the complete LoRA
    // projection. Clear stale artifact aliases before overlaying the current
    // effective settings so CAS save cannot resurrect an old adapter.
    for (let slot = 1; slot <= 4; slot += 1) {
      delete settings[`lora_${slot}_id`];
      delete settings[`lora_${slot}_strength`];
      delete settings[`lora_${slot}_enabled`];
    }
    delete settings.lora_selections;
    delete settings.loraSelections;
    delete settings.lora_stack;
    delete settings.loras;
  }
  Object.assign(settings, effectiveSettings);
  settings.image_save = imageSaveToWire(options.imageSave);
  const declaredBrowserAspect = effectiveSettings.aspect_ratio;
  // These aliases are known legacy size/aspect fields. Remove both spellings
  // before rebuilding the current provider's canonical projection.
  if (!options.preserveSizePreset) {
    delete settings.size_preset_id;
    delete settings.sizePresetId;
  }
  delete settings.aspect_ratio;
  delete settings.aspectRatio;
  if (options.dimensionControlsSelected) {
    // Width/height controls are canonical for Comfy/local models. The
    // immutable source artifact keeps any legacy marker for provenance; the
    // editable Project/PromptDraft projection must not re-emit that stale UI
    // envelope or an aspect-ratio pin.
  } else if (options.browserTransportSelected) {
    // Browser lanes declare aspect ratio only. Do not resurrect a hidden
    // size/custom envelope from a local or remote-image revision.
    delete settings.width;
    delete settings.height;
    if (typeof declaredBrowserAspect === "string" && declaredBrowserAspect) settings.aspect_ratio = declaredBrowserAspect;
  } else {
    if (options.aspectRatio) settings.aspect_ratio = options.aspectRatio;
    if (options.sizePresetId) settings.size_preset_id = options.sizePresetId;
  }
  if (!options.browserTransportSelected && options.hasSizePresets) settings.accept_metered_generation = options.meteredConfirmed;
  else delete settings.accept_metered_generation;
  if (!options.browserTransportSelected && !options.dimensionControlsSelected && options.customSizeSelected) {
    settings.width = options.customWidth;
    settings.height = options.customHeight;
  }
  return settings;
}

function projectArtifactIdentity(artifact: CreationArtifact | undefined): string | undefined {
  if (!artifact) return undefined;
  return `${artifact.id}:${artifact.revisionId}:${artifact.revisionChecksum}`;
}

interface FocusContinuationIdentity {
  sourceOutputVersionId: string;
  sourceAssetId: string;
  sourceChecksum: string;
  maskAssetId: string;
  maskChecksum: string;
}

function persistedFocusContinuationIdentity(settings: Record<string, unknown>): FocusContinuationIdentity | undefined {
  const sequence = objectValue(settings.repair_sequence ?? settings.repairSequence);
  const focusPlan = objectValue(sequence.focusPlan ?? sequence.focus_plan);
  if (sequence.enabled !== true
    || typeof sequence.sourceOutputVersionId !== "string"
    || typeof sequence.sourceAssetId !== "string"
    || typeof sequence.sourceChecksum !== "string"
    || typeof focusPlan.maskAssetId !== "string"
    || typeof focusPlan.maskChecksum !== "string") return undefined;
  return {
    sourceOutputVersionId: sequence.sourceOutputVersionId,
    sourceAssetId: sequence.sourceAssetId,
    sourceChecksum: sequence.sourceChecksum,
    maskAssetId: focusPlan.maskAssetId,
    maskChecksum: focusPlan.maskChecksum,
  };
}

function creationDraftFingerprint(prompt: string, state: ImageCurrentCreationState): string {
  const settings = { ...(state.settings ?? {}) };
  delete settings.repair_sequence;
  delete settings.repairSequence;
  return generationFingerprint({ prompt: prompt.trim(), negative: state.negative?.trim() ?? "", references: state.references ?? [], settings });
}

function creationDraftContentFingerprint(prompt: string, state: ImageCurrentCreationState): string {
  return generationFingerprint({ prompt: prompt.trim(), negative: state.negative?.trim() ?? "", references: state.references ?? [] });
}

function generationInputFingerprint(input: Record<string, unknown>): string {
  // Keep every functional generation input, including model-specific preset
  // identifiers. The API input projects seed both at the top level and in
  // generationSettings after hydration; normalize that duplicate projection
  // to one canonical settings field while preserving a seed value that exists
  // in either representation. Conflicting projections remain distinct so a
  // malformed or stale owner response cannot pass the fence silently.
  const { seed, ...withoutTopLevelSeed } = input;
  const generationSettings = { ...objectValue(withoutTopLevelSeed.generationSettings) };
  const settingsSeed = generationSettings.seed;
  if (seed !== undefined && settingsSeed !== undefined && seed !== settingsSeed) return generationFingerprint(input);
  if (seed !== undefined && settingsSeed === undefined) generationSettings.seed = seed;
  return generationFingerprint({
    ...withoutTopLevelSeed,
    ...(Object.keys(generationSettings).length ? { generationSettings } : {}),
  });
}

/**
 * Project settings are a server projection and may contain an older or
 * partially migrated semantic shape.  Read only the documented semantic
 * fields; malformed values are discarded rather than becoming a ready input.
 */
function readPersistedImageSemantics(value: unknown): ImageGenerationSemantics | undefined {
  const row = objectValue(value);
  const hasAnySemanticField = Array.isArray(row.characters)
    || row.imageToImage !== undefined
    || row.image_to_image !== undefined
    || row.inpaint !== undefined
    || row.inPaint !== undefined
    || Array.isArray(row.vibes)
    || Array.isArray(row.preciseReferences)
    || Array.isArray(row.precise_references)
    || row.regionPlan !== undefined
    || row.region_plan !== undefined
    || row.preserveCharacterOrder !== undefined
    || row.preserve_character_order !== undefined;
  if (!hasAnySemanticField) return undefined;
  // Older Project projections omitted preserveCharacterOrder. Keep that
  // known legacy envelope readable while delegating character actionTags,
  // character regions, region plans, and malformed-value rejection to the
  // shared History semantics reader.
  const hasPreserveOrder = row.preserveCharacterOrder !== undefined || row.preserve_character_order !== undefined;
  return mapImageGenerationHistorySemantics(hasPreserveOrder ? value : { ...row, preserve_character_order: true });
}

const unsafePresetSetting = /^(?:provider|engine|family|model|executor|workflow|graph|raw_|credential|token|secret|checkpoint|ckpt|novelai_api_model)/i;

export function clampImageSemantics(
  value: ImageGenerationSemantics,
  caps: ImageStructuredCapabilities | undefined,
): ImageGenerationSemantics {
  if (!caps) return { ...EMPTY_IMAGE_GENERATION_SEMANTICS, characters: [], vibes: [], ...(value.regionPlan ? { regionPlan: value.regionPlan } : {}) };
  return {
    characters: caps.multiCharacter
      ? value.characters.slice(0, caps.maxCharacterPrompts).map((character) => ({
          ...character,
          ...(!caps.characterPositioning ? { position: undefined } : {}),
          ...(!caps.perCharacterNegativePrompt ? { negativePrompt: "" } : {}),
        }))
      : [],
    preserveCharacterOrder: value.preserveCharacterOrder,
    // Preserve a region draft across model switches. Unsupported plans block Generate instead of disappearing.
    ...(value.regionPlan ? { regionPlan: value.regionPlan } : {}),
    imageToImage: caps.imageToImage ? value.imageToImage : undefined,
    inpaint: caps.inpaintMode !== "unsupported" ? value.inpaint : undefined,
    vibes: caps.vibeTransfer ? value.vibes.slice(0, caps.maxVibes) : [],
    ...(value.preciseReferences ? { preciseReferences: caps.preciseReferenceVersion === "v5" ? value.preciseReferences : value.preciseReferences.map(({ preferSameOutfit: _outfit, ...reference }) => ({ ...reference, mode: reference.mode === "costume" ? "character_and_style" as const : reference.mode, strength: Math.min(1, reference.strength) })) } : {}),
  };
}

/**
 * Generic-reference billing is a server-owned selection policy. Never infer
 * it from a provider/model display label: an absent flag is unknown and does
 * not open a new billing lane in the browser.
 */
/** Remove Prompt Tools comment lines from structured character prompts. A
 * character whose prompt is entirely commented out is treated as disabled. */
export function executableImageSemantics(value: ImageGenerationSemantics): ImageGenerationSemantics {
  if (!value.characters.length) return value;
  return {
    ...value,
    characters: value.characters
      .map((character) => ({ ...character, prompt: stripPromptComments(character.prompt).trim(), negativePrompt: character.negativePrompt === undefined ? undefined : stripPromptComments(character.negativePrompt).trim() }))
      .filter((character) => character.prompt.length > 0),
  };
}

function isMeteredNovelAIReferenceSelection(selection: ImageModelSelection | undefined): boolean {
  return Boolean(selection
    && selection.executorKind === "remote_image"
    && (selection.maxReferenceAssets ?? 0) > 0
    && selection.genericReferenceRequiresMeteredConfirmation === true);
}

/**
 * The primary image-generation interaction.  It deliberately knows only
 * semantic prompt fields, scoped image assets, and server-owned controls.
 */
export function ImageGenerationComposer({ sharedCharacterClient, onDraftMutation, onDraftReadinessChange, characterCatalogProjectId, characterCatalogApiClient, projectScopeKey, imageCatalogRefreshKey = 0, assistantDraftRef, pendingStyleTags, onStyleTagsConsumed, styleTuningDraftRef, apiClient, assets, prompt, setPrompt, onJobCreated, onOpenLibrary, onOpenMaterials, onOpenSettings, loadAssetMedia, promptAssistant, assistantArtifact, assistantEditingEnabled = false, activeCreationArtifact, creationArtifactRestoreEpoch, creationArtifactSaveTransition, previewOutput, previewOutputIsExplicit = true, onCreationArtifactSave, variationProgramApiClient, activePresetIds, presetItems = EMPTY_PRESET_ITEMS, presetApiClient, onPresetStackChange, onSaveAsPreset, onOpenHelp, pendingPromptComponent, onPromptComponentConsumed, hidePrimaryGenerate = false, primaryGenerateRef, consolidatedPrimary = false, openVariationRef, onCurrentCreationStateChange, onAssetChange, onPrimaryGenerateStateChange, mediaFirst = false, inpaintBridgeRef, onInpaintBridgeChange, referencePickerRef, onReferenceRolesChange, tagDictionaryApiClient, imageToolsApiClient, canvasApiClient, mossCaptionApiClient, repairSequenceApiClient, repairSequenceSnapshot: externalRepairSequenceSnapshot, onRepairSequenceSnapshotChange, pendingMetadataRestore, onMetadataRestoreConsumed, metadataRestoreIsCurrent, onMetadataRestoreApplied, pendingBatchPrompts, onBatchPromptsConsumed }: ImageGenerationComposerProps) {
  const imageWorkspaceLayout = useImageWorkspaceLayout();
  const explicitPreviewOutput = previewOutputIsExplicit ? previewOutput : undefined;
  const { t } = useLocale();
  const presetItemsRef = useRef(presetItems);
  presetItemsRef.current = presetItems;
  const presetItemsSignature = presetItems.map((item) => `${item.presetId}:${item.revision}:${item.revisionId}:${item.checksum}`).join("|");
  const [capabilities, setCapabilities] = useState<ImageGenerationCapabilities>(fallbackCapabilities);
  const [capabilitiesLoaded, setCapabilitiesLoaded] = useState(false);
  const [catalog, setCatalog] = useState<ImageGenerationCatalog>(fallbackCatalog);
  const [catalogLoaded, setCatalogLoaded] = useState(false);
  const [catalogRefreshToken, setCatalogRefreshToken] = useState(0);
  const [catalogReadPending, setCatalogReadPending] = useState(false);
  const [loraRefreshPending, setLoraRefreshPending] = useState(false);
  const loraRefreshInFlightRef = useRef(false);
  const catalogEpochRef = useRef(0);
  const catalogFetchedAtRef = useRef(0);
  const composerRef = useRef<HTMLElement>(null);
  const [catalogReadError, setCatalogReadError] = useState(false);
  const [selectedImageModelId, setSelectedImageModelId] = useState("");
  const selectedImageModelIdRef = useRef("");
  const modelRevisionRef = useRef(0);
  if (selectedImageModelIdRef.current !== selectedImageModelId) modelRevisionRef.current += 1;
  selectedImageModelIdRef.current = selectedImageModelId;
  const [generationSettings, setGenerationSettings] = useState<Record<string, string | number | boolean>>({});
  // Per-model draft memory for explicit Image Model switches, keyed by
  // imageModelSelectionId. Component lifetime only; a Project/creation
  // artifact boundary clears it. This generalizes the earlier PH3-only
  // memory, keeping its shape and restore order.
  const imageModelDraftSettingsRef = useRef<Record<string, Record<string, string | number | boolean>>>({});
  const [imageSave, setImageSave] = useState<ImageSaveSettings>(DEFAULT_IMAGE_SAVE_SETTINGS);
  const imageSaveQualityExplicitRef = useRef(false);
  const [recommendationSwitches, setRecommendationSwitches] = useState<ImageRecommendationSwitches>({ model: {}, loras: {} });
  const [recommendationModelSwitchesById, setRecommendationModelSwitchesById] = useState<Record<string, ImageRecommendationSwitches["model"]>>({});
  const [recommendationEdits, setRecommendationEdits] = useState<Record<string, RecommendationEditPatch>>({});
  const [savedRecommendationResourceKeys, setSavedRecommendationResourceKeys] = useState<Record<string, boolean>>({});
  const [recommendationPresetRefs, setRecommendationPresetRefs] = useState<ImageRecommendationPresetRef[]>([]);
  // The shared pin DTO intentionally contains only immutable Preset identity.
  // Keep resource ownership in a UI-side map so a pin created for model A is
  // retained for reload/reselect but filtered from model B's request.
  const [recommendationPresetRefResources, setRecommendationPresetRefResources] = useState<Record<string, string[]>>({});
  const [imageSemantics, setImageSemantics] = useState<ImageGenerationSemantics>({ ...EMPTY_IMAGE_GENERATION_SEMANTICS });
  const restoredMaskAssetIdRef = useRef<string>();
  const appliedSelectionId = useRef<string>();
  const explicitImageModelTransitionRef = useRef<{ fromId: string; toId: string }>();
  const [selectedAssetIds, setSelectedAssetIds] = useState<string[]>([]);
  // 一覧未取得は削除の証拠ではない。保存/選択時のpinを保持し、利用可否は別に検証する。
  const historyReferenceIdsRef = useRef(new Set<string>());
  const referencePinsRef = useRef<Record<string, { checksum: string; label?: string; scopeKey?: string; artifactKey?: string; ownerScope?: { workspaceId?: string; projectId?: string }; scopeConflict?: boolean }>>({});
  const [, setReferencePinScopeEpoch] = useState(0);
  // 保存参照pinのscopeキーはartifact自身のworkspace/projectから一箇所で導出する。
  // 初回読込でshellのscopeがまだ ":" の場合でもartifactのscopeでpinを作ることで、
  // scope確定後の早期returnで古いscopeのpinが残る不具合を防ぐ。legacy artifact
  // （workspaceId/projectIdなし）のときだけ従来のprojectScopeKeyへfallbackする。
  const referenceOwnerScope = useMemo(() => {
    if (!activeCreationArtifact?.workspaceId && !activeCreationArtifact?.projectId) return undefined;
    return { workspaceId: activeCreationArtifact.workspaceId, projectId: activeCreationArtifact.projectId };
  }, [activeCreationArtifact?.workspaceId, activeCreationArtifact?.projectId]);
  const referenceScopeKey = useMemo(() => referenceOwnerScope
    ? `${referenceOwnerScope.workspaceId ?? ""}:${referenceOwnerScope.projectId ?? ""}`
    : projectScopeKey, [referenceOwnerScope, projectScopeKey]);
  // Inline IDs reserve a position before their asynchronous upload completes.
  const [referenceOrder, setReferenceOrder] = useState<string[]>([]);
  const preserveReferenceDraftRef = useRef(false);
  /** Role overrides for Library/inline assets.  The map is intentionally
   * local UI state; semantic payloads are still built from imageSemantics and
   * the server-owned generic reference contract at submit time. */
  const [posePreview, setPosePreview] = useState<LibraryAsset | undefined>();
  const [posePreviewBusy, setPosePreviewBusy] = useState(false);
  const [inputAssetRoles, setInputAssetRoles] = useState<Record<string, ImageAttachmentRole>>({});
  const [imageContextByAsset, setImageContextByAsset] = useState<Record<string, ImageContextRequestState>>({});
  const [taggerModelByAsset, setTaggerModelByAsset] = useState<Record<string, "cl-tagger-v2-v2_01a" | "wd-eva02-tagger-2026-canary">>({});
  const [imageContextEngineByAsset, setImageContextEngineByAsset] = useState<Record<string, "tagger" | "vision">>({});
  const [pendingPurposeFiles, setPendingPurposeFiles] = useState<File[] | null>(null);
  const [mossCaptionCapabilities, setMossCaptionCapabilities] = useState<MossCaptionCapabilities | null>(null);
  const [componentRefreshEpoch, setComponentRefreshEpoch] = useState(0);
  const componentRefreshRef = useRef(0);
  const initialComponentsRef = useRef<Promise<void>>(Promise.resolve());
  useEffect(() => {
    const refresh = () => { componentRefreshRef.current += 1; setComponentRefreshEpoch(componentRefreshRef.current); };
    window.addEventListener("studio:components-changed", refresh);
    return () => window.removeEventListener("studio:components-changed", refresh);
  }, []);

  useEffect(() => {
    if (!mossCaptionApiClient?.capabilities) {
      setMossCaptionCapabilities(null);
      return;
    }
    let active = true;
    void mossCaptionApiClient.capabilities().then((caps) => {
      if (active) setMossCaptionCapabilities(caps);
    }).catch(() => {
      if (active) setMossCaptionCapabilities(null);
    });
    return () => { active = false; };
  }, [mossCaptionApiClient]);
  const imageContextByAssetRef = useRef(imageContextByAsset);
  imageContextByAssetRef.current = imageContextByAsset;
  const imageContextMountedRef = useRef(false);
  const imageContextStatusRefreshesRef = useRef(new Set<string>());
  useEffect(() => {
    const statusRefreshes = imageContextStatusRefreshesRef.current;
    imageContextMountedRef.current = true;
    return () => {
      imageContextMountedRef.current = false;
      statusRefreshes.clear();
    };
  }, []);
  const [taggerLicenseAcknowledged, setTaggerLicenseAcknowledged] = useState(false);
  const [taggerLicensePanelOpen, setTaggerLicensePanelOpen] = useState(false);
  const [savedAssetTagRevisions, setSavedAssetTagRevisions] = useState<Record<string, string>>({});
  const [savedAssetTags, setSavedAssetTags] = useState<Record<string, string[]>>({});
  const [imageContextTagSelections, setImageContextTagSelections] = useState<Record<string, Record<string, string[]>>>({});
  const [imageContextTagDrafts, setImageContextTagDrafts] = useState<Record<string, Record<string, string>>>({});
  const [inlineAttachments, setInlineAttachments] = useState<InlineImageAttachment[]>([]);
  const [renamingInlineId, setRenamingInlineId] = useState<string>();
  const [renameInlineValue, setRenameInlineValue] = useState("");
  const [renameInlineBusy, setRenameInlineBusy] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [pendingFixedSlotRole, setPendingFixedSlotRole] = useState<string>();
  const [instruction, setInstruction] = useState(prompt);
  const [positivePrompt, setPositivePrompt] = useState(prompt);
  const [negativePrompt, setNegativePrompt] = useState("");
  const [assistantResult, setAssistantResult] = useState<ImagePromptAssistantResult>();
  const [assistantEditing, setAssistantEditing] = useState(false);
  const [promptProfileRulesEnabled, setPromptProfileRulesEnabled] = useState(false);
  const instructionDirtyRef = useRef(false);
  const positiveDirtyRef = useRef(false);
  const negativeDirtyRef = useRef(false);
  // 復元された空のNegative promptも保存済みの明示値です。dirtyフラグとは
  // 別に由来を保持し、未編集の下書きだけへモデル既定値を適用します。
  const negativePromptRestoredRef = useRef(false);
  const generationSettingsDirtyRef = useRef(false);
  const loraStackEditedRef = useRef(false);
  const imageSettingsDirtyRef = useRef(false);
  const modelDirtyRef = useRef(false);
  const assetsDirtyRef = useRef(false);
  const draftMutationEpochRef = useRef(0);
  const [draftMutationSignal, setDraftMutationSignal] = useState(0);
  const markDraftMutation = useCallback(() => {
    draftMutationEpochRef.current += 1;
    onDraftMutation?.();
    setDraftMutationSignal((current) => current + 1);
  }, [onDraftMutation]);
  const resetMeteredConfirmation = useCallback(() => {
    markDraftMutation();
    generationSettingsDirtyRef.current = true;
    setMeteredConfirmed(false);
    setGenerationSettings((current) => ({ ...current, accept_metered_generation: false }));
  }, [markDraftMutation]);
  const updateCommandDraft = (next: ImageCommandDraft | ((current: ImageCommandDraft) => ImageCommandDraft)) => {
    markDraftMutation();
    setCommandDraft(next);
  };
  const pendingPromptMutationRef = useRef<{ value: string; source: "instruction" | "positive" }>();
  const assistantResultRef = useRef<ImagePromptAssistantResult>();
  const assistantResultKeyRef = useRef<string>();
  const assistantResultAwaitingRef = useRef(false);
  const hydratedAssistantRevisionRef = useRef<string>();
  const metadataRestoreAppliedRef = useRef<{ key: string; prompt?: string }>();
  const inlineAttachmentsRef = useRef<InlineImageAttachment[]>([]);
  const [aspectRatio, setAspectRatio] = useState("");
  const [sizePresetId, setSizePresetId] = useState("normal_square");
  const [customWidth, setCustomWidth] = useState("1024");
  const [customHeight, setCustomHeight] = useState("1024");
  const [meteredConfirmed, setMeteredConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [activeGenerationJob, setActiveGenerationJob] = useState<Job>();
  const [imageSubmode, setImageSubmode] = useState<"manual" | "variations">(() => variationProgramApiClient?.styleComparisons && styleComparisonIdFromLocation() ? "variations" : "manual");
  const [loraOpen, setLoraOpen] = useState(false);
  useEffect(() => { const open = () => setLoraOpen(true); window.addEventListener("studio:open-lora", open); return () => window.removeEventListener("studio:open-lora", open); }, []);
  const [mediaInspectorTab, setMediaInspectorTab] = useState<"model" | "inputs" | "settings" | "advanced">("model");
  const [suggestedMaterialAssetId, setSuggestedMaterialAssetId] = useState<string>();
  const [materialBindings, setMaterialBindings] = useState<MaterialBinding[]>([]);
  const [instructionBindings, setInstructionBindings] = useState<MaterialBinding[]>([]);
  // binding の配列 identity ではなく内容で再取得を判定する（打鍵ごとの再取得と、
  // 取得完了による下書き fingerprint の揺れを防ぐ）。
  const materialBindingsKey = materialBindings.map((binding) => `${binding.component_id}:${binding.component_revision_id}:${binding.checksum}`).join("|");
  const materialBindingsRef = useRef(materialBindings);
  materialBindingsRef.current = materialBindings;
  useEffect(() => {
    const materialBindings = materialBindingsRef.current;
    if (!variationProgramApiClient || !materialBindings.length) return;
    let active = true;
    void Promise.all(materialBindings.map(async (binding): Promise<PromptComponent | undefined> => {
      const component = await variationProgramApiClient.getComponent(binding.component_id);
      const revision = [component.latestRevision, ...(component.revisions ?? [])].find((item) => item?.componentRevisionId === binding.component_revision_id && item.checksum === binding.checksum);
      return revision ? { ...component, latestRevisionId: revision.componentRevisionId, latestRevision: revision } : undefined;
    })).then((components) => {
      if (active) setCommandComponents((current) => [...current.filter((item) => !materialBindings.some((binding) => binding.component_id === item.componentId)), ...components.filter((item): item is PromptComponent => Boolean(item))]);
    }).catch(() => { if (active) setError("素材を読み込めませんでした。"); });
    return () => { active = false; };
  }, [materialBindingsKey, variationProgramApiClient]);
  const [materialDraft, setMaterialDraft] = useState<{ asset?: LibraryAsset; component?: PromptComponent; category: "character" | "style" | "outfit" }>();
  const [commandDraft, setCommandDraft] = useState<ImageCommandDraft>({ ...EMPTY_IMAGE_COMMAND_DRAFT });
  const commandDraftRef = useRef(commandDraft);
  commandDraftRef.current = commandDraft;
  // 要求モデルの正本は現在のCreation/Assistant/Preset/Metadataイベントに属する。
  // カタログ障害時もserver defaultや先頭行へ置き換えない。
  const requestedImageModelIdRef = useRef<string>();
  const [catalogTarget, setCatalogTarget] = useState<{ slotIndex: number; scope: string }>();
  const [openWorkbenchPicker, setOpenWorkbenchPicker] = useState<string>();
  const [wildcardBatchOpen, setWildcardBatchOpen] = useState(false);
  const [duplicateWarning, setDuplicateWarning] = useState(false);
  const [batchPrompts, setBatchPrompts] = useState<string[]>();
  useEffect(() => {
    if (!pendingBatchPrompts?.length) return;
    setBatchPrompts(pendingBatchPrompts);
    setWildcardBatchOpen(true);
    onBatchPromptsConsumed?.();
  }, [onBatchPromptsConsumed, pendingBatchPrompts]);
  const lastSubmittedRef = useRef<SubmittedGeneration & { jobId?: string }>();
  const allowDuplicateOnceRef = useRef(false);
  // Focus Inpaint: the enlarged crop replaces the source only inside this
  // composer's inpaint semantics; the original output is never modified.
  const [focusPlan, setFocusPlan] = useState<FocusInpaintPreparation & { feather: number; maskExpand: number; maskChecksum?: string }>();
  const focusPlanRef = useRef(focusPlan);
  focusPlanRef.current = focusPlan;
  const [pendingFocusComposite, setPendingFocusComposite] = useState<{ jobId: string; plan: FocusInpaintPreparation & { feather: number; maskExpand: number; maskChecksum?: string } }>();
  const [restoredFocusSourceOutput, setRestoredFocusSourceOutput] = useState<ServerAuthoritativeReadyImageOutput>();
  const [restoredFocusSourceError, setRestoredFocusSourceError] = useState<string>();
  const [repairSequenceEnabled, setRepairSequenceEnabled] = useState(false);
  const [localRepairSequenceSnapshot, setLocalRepairSequenceSnapshot] = useState<RepairSequenceSnapshot>();
  const [repairSequenceError, setRepairSequenceError] = useState<string>();
  const [repairSequenceCancellationBusy, setRepairSequenceCancellationBusy] = useState(false);
  const [repairSequenceCancellationError, setRepairSequenceCancellationError] = useState<string>();
  const [repairSequenceLateCancellationError, setRepairSequenceLateCancellationError] = useState<string>();
  const [repairSequenceResumeBusy, setRepairSequenceResumeBusy] = useState(false);
  const [maskPresets, setMaskPresets] = useState<RepairMaskPresetCatalog>();
  const repairSequenceAbortRef = useRef<AbortController>();
  const repairSequenceCancellationEpochRef = useRef(0);
  const repairSequenceRunIdsRef = useRef<{ focusRunId?: string; focusCompositeRunId?: string; bodyRepairRunId?: string; bodyRepairPlanId?: string; bodyRepairPlanRevision?: number }>({});
  // Only IDs observed from this session's API responses or a server-verified
  // sequence response may be sent to the shared cancel route. Restored
  // snapshot IDs remain display/recovery metadata until re-attested.
  const repairSequenceSessionRunIdsRef = useRef(new Set<string>());
  // A composite created after the sequence was cancelled is never promoted to
  // the normal run set. Keep its observed ID separately so a failed late
  // cancel can be retried without treating the stale Run as current work.
  const repairSequenceLateCompositeRunIdsRef = useRef(new Set<string>());
  // 遅着Runの取消先はCreation変更後も元clientと結び付けて保持する。
  const repairSequenceLateCancellationTargetsRef = useRef(new Map<string, LateCompositeCancellationTarget>());
  const repairSequenceIdempotencyRef = useRef<string>();
  const repairSequenceCancellationStateRef = useRef<RepairSequenceCancellationState>();
  const repairSequenceSourceKeyRef = useRef<string>();
  const repairSequenceSourceOutputRef = useRef<ServerAuthoritativeReadyImageOutput>();
  const repairSequenceSourceBoundaryRef = useRef<string>();
  const repairSequenceRestoredLatestOutputKeyRef = useRef<string>();
  const repairSequenceGuardCancellationKeyRef = useRef<string>();
  const repairSequenceGuardCancelRef = useRef<() => void>();
  const repairSequenceCompositeStartedKeysRef = useRef(new Set<string>());
  const repairSequenceStartedKeyRef = useRef<string>();
  const repairSequenceResumeBusyRef = useRef(false);
  const repairSequenceResumeOwnerRef = useRef(0);
  const cancelRepairSequenceRef = useRef<() => void>();
  const repairSequenceRestoreRunIdRef = useRef<string>();
  const repairSequenceSnapshot = externalRepairSequenceSnapshot ?? localRepairSequenceSnapshot;
  const repairSequenceSnapshotRef = useRef<RepairSequenceSnapshot>();
  repairSequenceSnapshotRef.current = repairSequenceSnapshot;
  const clearFocusIfAssetRemoved = useCallback((assetId: string | undefined) => {
    if (!assetId || !focusPlan) return;
    if ([focusPlan.maskAssetId, focusPlan.cropAsset.assetId, focusPlan.cropMaskAsset.assetId].includes(assetId)) cancelRepairSequenceRef.current?.();
  }, [focusPlan]);
  useEffect(() => {
    let active = true;
    const listMaskPresets = repairSequenceApiClient?.listMaskPresets;
    setMaskPresets(undefined);
    if (!listMaskPresets) return () => { active = false; };
    void listMaskPresets().then((catalog) => {
      if (active) setMaskPresets(catalog);
    }).catch(() => {
      // Do not synthesize phrase data when the server catalog cannot be read.
      // The unavailable projection keeps the real endpoint failure visible.
      if (active) setMaskPresets({ available: false, reason: "missing", presets: [] });
    });
    return () => { active = false; };
  }, [repairSequenceApiClient]);
  const [workbenchPickerQuery, setWorkbenchPickerQuery] = useState("");
  const [commandComponents, setCommandComponents] = useState<PromptComponent[]>([]);
  const [directProgram, setDirectProgram] = useState<PromptProgram>();
  const [directSchema, setDirectSchema] = useState<PromptSchema>();
  const [directServiceError, setDirectServiceError] = useState<string>();
  const [savePresetOpen, setSavePresetOpen] = useState(false);
  const [savePresetName, setSavePresetName] = useState("");
  const [savePresetDescription, setSavePresetDescription] = useState("");
  const [savePresetBusy, setSavePresetBusy] = useState(false);
  const [presetNotice, setPresetNotice] = useState<string>();
  const [presetError, setPresetError] = useState<string>();
  const [resolvedPresetPositiveContribution, setResolvedPresetPositiveContribution] = useState("");
  const [appliedPresetStack, setAppliedPresetStack] = useState("");
  const resolvedPresetModelIdRef = useRef<string>();
  const resolvedPresetGenerationSettingsRef = useRef<Record<string, string | number | boolean>>();
  const resolvedPresetImageSettingsRef = useRef<Record<string, unknown>>({});
  const resolvedPresetSemanticsRef = useRef<ImageGenerationSemantics>();
  const savePresetTriggerRef = useRef<HTMLButtonElement>(null);
  const positivePromptRef = useRef<HTMLTextAreaElement>(null);
  const negativePromptRef = useRef<HTMLTextAreaElement>(null);
  const customWidthRef = useRef<HTMLInputElement>(null);
  const currentCreationStateRef = useRef<ImageCurrentCreationState>();
  const artifactBaselineRef = useRef<{ key: string; prompt: string; negative: string }>();
  const projectHydrationBoundaryRef = useRef<string>();
  const projectPromptHydrationRef = useRef<{ key: string; skipPromptSync: boolean }>();
  const persistedProjectSettingsRef = useRef<{ key: string; settings: Record<string, string | number | boolean> }>();
  const pendingPrimaryGenerateRef = useRef<{
    fromArtifactKey?: string;
    previousRevisionId: string;
    previousRevisionChecksum: string;
    artifactKey: string;
    pin: CreationArtifactPin;
    focus?: { sourceOutputVersionId: string; sourceAssetId: string; sourceChecksum: string; maskAssetId: string; maskChecksum: string };
    draftContentFingerprint: string;
    /** Direct Composeの部品指定。保存版の切替で失われたら生成しない。 */
    commandDraftKey: string;
    generationInputFingerprint?: string;
    draftEpoch: number;
    ownerBoundaryTimer?: number;
    resolve: () => void;
  }>();
  const [pendingPrimaryGenerateKey, setPendingPrimaryGenerateKey] = useState<string>();
  const [hydratedProjectArtifactKey, setHydratedProjectArtifactKey] = useState<string>();
  const [hydratedProjectRepairSequenceKey, setHydratedProjectRepairSequenceKey] = useState<string>();
  const restoredFocusSourceReadyKeyRef = useRef<string>();
  const primaryGenerateInFlightRef = useRef(false);
  const primaryGenerateStateChangeRef = useRef(onPrimaryGenerateStateChange);
  primaryGenerateStateChangeRef.current = onPrimaryGenerateStateChange;
  const imageAssistantArtifact = assistantArtifact?.media === "image" ? assistantArtifact : undefined;
  const durableArtifactActive = assistantEditingEnabled && Boolean(imageAssistantArtifact);
  const projectArtifactKey = projectArtifactIdentity(activeCreationArtifact);
  const creationArtifactSaveTransitionRef = useRef(creationArtifactSaveTransition);
  creationArtifactSaveTransitionRef.current = creationArtifactSaveTransition;
  const projectArtifactKeyRef = useRef(projectArtifactKey);
  projectArtifactKeyRef.current = projectArtifactKey;

  const cancelPendingPrimaryGenerate = useCallback((message: string) => {
    const pending = pendingPrimaryGenerateRef.current;
    if (!pending) return false;
    pendingPrimaryGenerateRef.current = undefined;
    if (pending.ownerBoundaryTimer !== undefined) window.clearTimeout(pending.ownerBoundaryTimer);
    setPendingPrimaryGenerateKey(undefined);
    primaryGenerateInFlightRef.current = false;
    setNotice(message);
    pending.resolve();
    return true;
  }, []);

  inlineAttachmentsRef.current = inlineAttachments;
  assistantResultRef.current = assistantResult;

  // A Project artifact may be hydrated before its Assistant revision GET
  // resolves. Establish a conservative baseline immediately, then replace it
  // with the canonical revision when available. This lets a shell-level prompt
  // edit participate in CAS auto-save even when it bypasses this component's
  // legacy Positive Prompt textarea handler.
  useEffect(() => {
    if (!activeCreationArtifact) {
      // Project文書を離れるときだけProject由来を消します。通常のPrompt編集では
      // 解決済みPresetのNegative promptをリセットしません。
      if (projectHydrationBoundaryRef.current) negativePromptRestoredRef.current = false;
      artifactBaselineRef.current = undefined;
      loraStackEditedRef.current = false;
      return;
    }
    const key = projectArtifactIdentity(activeCreationArtifact)!;
    const assistantMatchesArtifact = imageAssistantArtifact?.artifactId === activeCreationArtifact.id
      && imageAssistantArtifact.currentRevisionId === activeCreationArtifact.revisionId;
    const canonical = assistantMatchesArtifact ? objectValue(imageAssistantArtifact?.currentRevision.canonicalPrompt) : {};
    const canonicalPrompt = typeof activeCreationArtifact.prompt === "string" && activeCreationArtifact.prompt.trim()
      ? activeCreationArtifact.prompt
      : typeof canonical.positive === "string" ? canonical.positive : prompt;
    const canonicalNegative = typeof activeCreationArtifact.negative === "string"
      ? activeCreationArtifact.negative
      : typeof canonical.negative === "string" ? canonical.negative : "";
    if (artifactBaselineRef.current?.key !== key) {
      artifactBaselineRef.current = { key, prompt: canonicalPrompt.trim(), negative: canonicalNegative.trim() };
      // Selection/hydration is a new document boundary; do not carry dirty
      // markers from the previous Project artifact into the next Generate.
      instructionDirtyRef.current = false;
      positiveDirtyRef.current = false;
      negativeDirtyRef.current = false;
      negativePromptRestoredRef.current = false;
      generationSettingsDirtyRef.current = false;
      imageSettingsDirtyRef.current = false;
      modelDirtyRef.current = false;
      assetsDirtyRef.current = false;
    } else if (assistantMatchesArtifact && canonicalPrompt.trim() && artifactBaselineRef.current.prompt !== canonicalPrompt.trim()) {
      artifactBaselineRef.current = { ...artifactBaselineRef.current, prompt: canonicalPrompt.trim(), negative: canonicalNegative.trim() };
    }
  }, [activeCreationArtifact, imageAssistantArtifact, imageAssistantArtifact?.currentRevision.canonicalPrompt, imageAssistantArtifact?.currentRevisionId, prompt]);

  /**
   * A Project Creation switch is a document boundary, not a cosmetic prop
   * update.  Reset local semantic state first and hydrate only from the
   * selected artifact projection.  The explicit key is published only after
   * those setters have been scheduled, so readiness stays false for the old
   * document during the transition.
   */
  useEffect(() => {
    const resetRepairSequenceForCreationBoundary = () => {
      setRepairSequenceEnabled(false);
      setFocusPlan(undefined);
      setPendingFocusComposite(undefined);
      setRestoredFocusSourceOutput(undefined);
      setRestoredFocusSourceError(undefined);
      setLocalRepairSequenceSnapshot(undefined);
      repairSequenceSnapshotRef.current = undefined;
      setRepairSequenceError(undefined);
      repairSequenceAbortRef.current?.abort();
      repairSequenceAbortRef.current = undefined;
      repairSequenceResumeOwnerRef.current += 1;
      repairSequenceResumeBusyRef.current = false;
      setRepairSequenceResumeBusy(false);
      repairSequenceIdempotencyRef.current = undefined;
      repairSequenceCancellationEpochRef.current += 1;
      repairSequenceRunIdsRef.current = {};
      repairSequenceSessionRunIdsRef.current.clear();
      repairSequenceLateCompositeRunIdsRef.current.clear();
      repairSequenceSourceKeyRef.current = undefined;
      repairSequenceSourceOutputRef.current = undefined;
      repairSequenceSourceBoundaryRef.current = undefined;
      repairSequenceRestoredLatestOutputKeyRef.current = undefined;
      repairSequenceStartedKeyRef.current = undefined;
      restoredFocusSourceReadyKeyRef.current = undefined;
    };
    if (!activeCreationArtifact || !projectArtifactKey) {
      const leavingCreationBoundary = projectHydrationBoundaryRef.current !== undefined;
      if (leavingCreationBoundary) {
        resetRepairSequenceForCreationBoundary();
        requestedImageModelIdRef.current = undefined;
        imageModelDraftSettingsRef.current = {};
      }
      projectHydrationBoundaryRef.current = undefined;
      projectPromptHydrationRef.current = undefined;
      persistedProjectSettingsRef.current = undefined;
      loraStackEditedRef.current = false;
      metadataRestoreAppliedRef.current = undefined;
      hydratedAssistantRevisionRef.current = undefined;
      setHydratedProjectArtifactKey(undefined);
      setHydratedProjectRepairSequenceKey(undefined);
      assistantResultKeyRef.current = undefined;
      return;
    }
    const metadataRestoreApplied = metadataRestoreAppliedRef.current;
    if (metadataRestoreApplied?.key === projectArtifactKey && metadataRestoreApplied.prompt !== undefined) {
      if (metadataRestoreApplied.prompt === prompt) return;
      metadataRestoreAppliedRef.current = undefined;
    }
    if (projectHydrationBoundaryRef.current === projectArtifactKey && hydratedProjectArtifactKey === projectArtifactKey && hydratedProjectRepairSequenceKey === projectArtifactKey) return;
    const previousBoundary = projectHydrationBoundaryRef.current;
    const boundaryChanged = previousBoundary !== projectArtifactKey;
    // 自分の保存で同じProjectの新しい版へ移る時は、保存版に含まれない
    // Direct Composeの部品指定（キャラ部品など）を保持する。
    const savePending = pendingPrimaryGenerateRef.current;
    const saveTransition = creationArtifactSaveTransitionRef.current;
    const ownSaveBoundary = Boolean(previousBoundary && (
      (savePending && savePending.fromArtifactKey === previousBoundary && savePending.artifactKey === projectArtifactKey)
      || (saveTransition && previousBoundary === `${saveTransition.artifactId}:${saveTransition.previousRevisionId}:${saveTransition.previousRevisionChecksum}`
        && projectArtifactKey === `${saveTransition.artifactId}:${saveTransition.nextRevisionId}:${saveTransition.nextRevisionChecksum}`)
    ));
    projectHydrationBoundaryRef.current = projectArtifactKey;
    if (boundaryChanged) {
      setHydratedProjectArtifactKey(undefined);
      setHydratedProjectRepairSequenceKey(undefined);
      hydratedAssistantRevisionRef.current = undefined;
      assistantResultKeyRef.current = undefined;
      instructionDirtyRef.current = false;
      positiveDirtyRef.current = false;
      negativeDirtyRef.current = false;
      negativePromptRestoredRef.current = false;
      generationSettingsDirtyRef.current = false;
      loraStackEditedRef.current = false;
      imageSettingsDirtyRef.current = false;
      modelDirtyRef.current = false;
      assetsDirtyRef.current = false;
      appliedSelectionId.current = undefined;
      explicitImageModelTransitionRef.current = undefined;
      requestedImageModelIdRef.current = undefined;
      persistedProjectSettingsRef.current = undefined;
      metadataRestoreAppliedRef.current = undefined;
      setAssistantResult(undefined);
      if (!ownSaveBoundary) setCommandDraft({ partySize: 1, directives: [], fragments: [] });
      inlineAttachmentsRef.current.forEach((attachment) => revokeInlinePreviewUrl(attachment.previewUrl));
      inlineAttachmentsRef.current = [];
      setInlineAttachments([]);
      setRenamingInlineId(undefined);
      setRenameInlineValue("");
      setSelectedAssetIds([]);
      referencePinsRef.current = {};
      historyReferenceIdsRef.current.clear();
      setReferenceOrder([]);
      preserveReferenceDraftRef.current = false;
      setInputAssetRoles({});
      setSelectedImageModelId("");
      setGenerationSettings({});
      imageModelDraftSettingsRef.current = {};
      setImageSave(DEFAULT_IMAGE_SAVE_SETTINGS);
      setRecommendationSwitches({ model: {}, loras: {} });
      setRecommendationModelSwitchesById({});
      setRecommendationEdits({});
      setSavedRecommendationResourceKeys({});
      setRecommendationPresetRefs([]);
      setRecommendationPresetRefResources({});
      resetRepairSequenceForCreationBoundary();
      setImageSemantics({ ...EMPTY_IMAGE_GENERATION_SEMANTICS, characters: [], vibes: [] });
      restoredMaskAssetIdRef.current = undefined;
      setAspectRatio("");
      setSizePresetId("");
      setCustomWidth("1024");
      setCustomHeight("1024");
      // Consent is never inherited across a Project document/revision.
      setMeteredConfirmed(false);
      projectPromptHydrationRef.current = { key: projectArtifactKey, skipPromptSync: true };
    }

    const canonical = imageAssistantArtifact
      && imageAssistantArtifact.artifactId === activeCreationArtifact.id
      && imageAssistantArtifact.currentRevisionId === activeCreationArtifact.revisionId
      ? objectValue(imageAssistantArtifact.currentRevision.canonicalPrompt)
      : {};
    const nextPrompt = typeof activeCreationArtifact.prompt === "string" && activeCreationArtifact.prompt.trim()
      ? activeCreationArtifact.prompt
      : typeof canonical.positive === "string" ? canonical.positive : prompt;
    const nextNegative = typeof activeCreationArtifact.negative === "string"
      ? activeCreationArtifact.negative
      : typeof canonical.negative === "string" ? canonical.negative : "";
    pendingPromptMutationRef.current = undefined;
    setInstruction(nextPrompt);
    setPositivePrompt(nextPrompt);
    negativePromptRestoredRef.current = true;
    setNegativePrompt(nextNegative);

    const references = activeCreationArtifact.references ?? [];
    const referenceAssetIds = references
      .filter((item) => item.source_type === "asset" && item.role !== "source_asset" && item.reference_id && item.checksum)
      .map((item) => item.reference_id)
      .filter((id, index, all) => all.indexOf(id) === index);
    referencePinsRef.current = Object.fromEntries(references
      .filter((item) => item.source_type === "asset" && item.role !== "source_asset" && item.reference_id && item.checksum)
      .map((item) => [item.reference_id, { checksum: item.checksum, scopeKey: referenceScopeKey, artifactKey: projectArtifactKey, ownerScope: referenceOwnerScope }]));
    setSelectedAssetIds(referenceAssetIds);
    setReferenceOrder(referenceAssetIds.map((id) => `asset:${id}`));
    setInputAssetRoles(Object.fromEntries(references
      .filter((item) => item.source_type === "asset" && item.role !== "source_asset" && item.reference_id && item.checksum)
      .map((item) => [item.reference_id, canonicalImageAttachmentRole(item.role)])));

    const savedSettings = objectValue(activeCreationArtifact.settings);
    setMaterialBindings(readSavedMaterialBindings(savedSettings.material_bindings));
    const modelSelectionId = savedSettings.image_model_selection_id ?? savedSettings.imageModelSelectionId;
    if (boundaryChanged || !requestedImageModelIdRef.current) {
      requestedImageModelIdRef.current = typeof modelSelectionId === "string" && modelSelectionId.trim() ? modelSelectionId : undefined;
    }
    if (typeof modelSelectionId === "string") setSelectedImageModelId(modelSelectionId);
    const persistedSemanticSettings = semanticSettings(savedSettings);
    const persistedImageSave = normalizeImageSaveSettings(savedSettings.image_save ?? savedSettings.imageSave);
    imageSaveQualityExplicitRef.current = Boolean(persistedImageSave);
    delete persistedSemanticSettings.image_model_selection_id;
    delete persistedSemanticSettings.imageModelSelectionId;
    delete persistedSemanticSettings.provider_id;
    delete persistedSemanticSettings.providerId;
    delete persistedSemanticSettings.model_id;
    delete persistedSemanticSettings.modelId;
    delete persistedSemanticSettings.workflow_version_id;
    delete persistedSemanticSettings.workflowVersionId;
    delete persistedSemanticSettings.render_profile_id;
    delete persistedSemanticSettings.renderProfileId;
    // Persisted consent is evidence of an old request, not a new click.
    persistedSemanticSettings.accept_metered_generation = false;
    persistedProjectSettingsRef.current = { key: projectArtifactKey, settings: { ...persistedSemanticSettings } };
    setGenerationSettings(persistedSemanticSettings);
    setImageSave(persistedImageSave ?? DEFAULT_IMAGE_SAVE_SETTINGS);
    const persistedRecommendationSwitches = objectValue(savedSettings.recommendation_switches ?? savedSettings.recommendationSwitches);
    const persistedModelSwitch = objectValue(persistedRecommendationSwitches.model);
    const persistedLoraSwitches = objectValue(persistedRecommendationSwitches.loras);
    setRecommendationSwitches({
      model: {
        ...(typeof persistedModelSwitch.settingsEnabled === "boolean" ? { settingsEnabled: persistedModelSwitch.settingsEnabled } : {}),
        ...(typeof persistedModelSwitch.promptEnabled === "boolean" ? { promptEnabled: persistedModelSwitch.promptEnabled } : {}),
      },
      loras: Object.fromEntries(Object.entries(persistedLoraSwitches).map(([id, raw]) => {
        const value = objectValue(raw);
        return [id, {
          ...(typeof value.settingsEnabled === "boolean" ? { settingsEnabled: value.settingsEnabled } : {}),
          ...(typeof value.promptEnabled === "boolean" ? { promptEnabled: value.promptEnabled } : {}),
        }];
      })),
    });
    setRecommendationModelSwitchesById(parseRecommendationModelSwitchesById(savedSettings.recommendation_model_switches_by_id ?? savedSettings.recommendationModelSwitchesById));
    const persistedRecommendationEdits = objectValue(savedSettings.recommendation_edits ?? savedSettings.recommendationEdits);
    setRecommendationEdits(Object.fromEntries(Object.entries(persistedRecommendationEdits).map(([id, raw]) => {
      const value = objectValue(raw);
      const settings = value.settings && typeof value.settings === "object" && !Array.isArray(value.settings) ? Object.fromEntries(Object.entries(value.settings as Record<string, unknown>).filter(([, item]) => typeof item === "string" || typeof item === "number" && Number.isFinite(item) || typeof item === "boolean")) as Record<string, RecommendationScalar> : undefined;
      return [id, {
        ...(typeof value.positivePrompt === "string" ? { positivePrompt: value.positivePrompt } : {}),
        ...(typeof value.negativePrompt === "string" ? { negativePrompt: value.negativePrompt } : {}),
        ...(typeof value.sourceRef === "string" ? { sourceRef: value.sourceRef } : {}),
        ...(settings && Object.keys(settings).length ? { settings } : {}),
      }];
    })));
    const persistedRepairSequence = objectValue(savedSettings.repair_sequence ?? savedSettings.repairSequence);
    setRepairSequenceEnabled(persistedRepairSequence.enabled === true);
    repairSequenceIdempotencyRef.current = typeof persistedRepairSequence.idempotencyKey === "string" ? persistedRepairSequence.idempotencyKey : undefined;
    const persistedBodyRepairPlanRevision = persistedRepairSequence.bodyRepairPlanRevision;
    if (typeof persistedBodyRepairPlanRevision === "number" && Number.isInteger(persistedBodyRepairPlanRevision) && persistedBodyRepairPlanRevision > 0) repairSequenceRunIdsRef.current.bodyRepairPlanRevision = persistedBodyRepairPlanRevision;
    const persistedFocusPlan = persistedRepairSequence.focusPlan;
    if (persistedFocusPlan && typeof persistedFocusPlan === "object" && !Array.isArray(persistedFocusPlan)) setFocusPlan(persistedFocusPlan as FocusInpaintPreparation & { feather: number; maskExpand: number; maskChecksum?: string });
    const persistedRepairSnapshot = persistedRepairSequence.snapshot;
    if (persistedRepairSnapshot && typeof persistedRepairSnapshot === "object" && !Array.isArray(persistedRepairSnapshot)) setLocalRepairSequenceSnapshot(persistedRepairSnapshot as RepairSequenceSnapshot);
    const persistedRecommendationRefs = savedSettings.recommendation_preset_refs ?? savedSettings.recommendationPresetRefs;
    setRecommendationPresetRefs(Array.isArray(persistedRecommendationRefs) ? persistedRecommendationRefs.flatMap((raw) => {
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
      const value = raw as Record<string, unknown>;
      const presetId = typeof value.presetId === "string" ? value.presetId : typeof value.preset_id === "string" ? value.preset_id : "";
      if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId)) return [];
      const revisionId = typeof value.presetRevisionId === "string" ? value.presetRevisionId : typeof value.preset_revision_id === "string" ? value.preset_revision_id : undefined;
      const revision = typeof value.presetRevision === "number" ? value.presetRevision : typeof value.preset_revision === "number" ? value.preset_revision : undefined;
      const checksum = typeof value.presetChecksum === "string" ? value.presetChecksum : typeof value.preset_checksum === "string" ? value.preset_checksum : undefined;
      return [{ presetId, ...(revisionId ? { presetRevisionId: revisionId } : {}), ...(revision ? { presetRevision: revision } : {}), ...(checksum ? { presetChecksum: checksum } : {}) }];
    }) : []);
    const persistedRecommendationRefResources = objectValue(savedSettings.recommendation_preset_ref_resources ?? savedSettings.recommendationPresetRefResources);
    setRecommendationPresetRefResources(Object.fromEntries(Object.entries(persistedRecommendationRefResources).flatMap(([presetId, raw]) => {
      if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) || !Array.isArray(raw)) return [];
      const resources = raw.filter((item): item is string => typeof item === "string" && /^(?:model|lora):[A-Za-z0-9_.:-]{8,199}$/.test(item));
      return resources.length ? [[presetId, resources]] as const : [];
    })));
    const savedAspect = savedSettings.aspect_ratio ?? savedSettings.aspectRatio;
    const savedSize = savedSettings.size_preset_id ?? savedSettings.sizePresetId;
    setAspectRatio(typeof savedAspect === "string" ? savedAspect : "");
    setSizePresetId(typeof savedSize === "string" ? savedSize : "");
    const savedWidth = savedSettings.width;
    const savedHeight = savedSettings.height;
    setCustomWidth(typeof savedWidth === "number" && Number.isFinite(savedWidth) ? String(Math.floor(savedWidth)) : "1024");
    setCustomHeight(typeof savedHeight === "number" && Number.isFinite(savedHeight) ? String(Math.floor(savedHeight)) : "1024");
    const savedSemantics = readPersistedImageSemantics(savedSettings.image_semantics ?? savedSettings.imageSemantics);
    const savedInpaint = objectValue(objectValue(savedSettings.image_semantics ?? savedSettings.imageSemantics).inpaint);
    const savedMaskAssetId = savedInpaint.maskAssetId ?? savedInpaint.mask_asset_id;
    restoredMaskAssetIdRef.current = savedSemantics?.inpaint?.maskAssetId ?? (typeof savedMaskAssetId === "string" ? savedMaskAssetId : undefined);
    if (savedSemantics) {
      setImageSemantics(savedSemantics);
    } else {
      // Older Project revisions stored only role-labelled references. Bridge
      // those identities into the typed semantic contract without copying any
      // label/text into the prompt.
      const base = references.find((item) => item.source_type === "asset" && ["image-to-image", "image_to_image", "img2img", "base"].includes(item.role) && item.reference_id);
      const vibes = references.filter((item) => item.source_type === "asset" && ["vibe", "style", "style-vibe", "style_vibe"].includes(item.role) && item.reference_id).map((item) => ({ assetId: item.reference_id, informationExtracted: 1, strength: 1 }));
      if (base || vibes.length) setImageSemantics((current) => ({ ...current, imageToImage: base ? { assetId: base.reference_id, strength: 0.7, noise: 0 } : current.imageToImage, vibes: vibes.length ? vibes : current.vibes }));
    }
    setMeteredConfirmed(false);
    setHydratedProjectArtifactKey(projectArtifactKey);
    setHydratedProjectRepairSequenceKey(projectArtifactKey);
  }, [activeCreationArtifact, hydratedProjectArtifactKey, hydratedProjectRepairSequenceKey, imageAssistantArtifact, imageAssistantArtifact?.artifactId, imageAssistantArtifact?.currentRevision.canonicalPrompt, imageAssistantArtifact?.currentRevisionId, projectArtifactKey, referenceOwnerScope, referenceScopeKey, prompt]);

  // Ownership may arrive after an ownerless list row for the same immutable revision.
  // Enrich only these pins; never bind them to the current UI scope or restore draft edits.
  useEffect(() => {
    if (!projectArtifactKey || !referenceOwnerScope) return;
    let changed = false;
    Object.values(referencePinsRef.current).forEach((pin) => {
      if (pin.artifactKey !== projectArtifactKey) return;
      const previous = pin.ownerScope;
      const conflict = Boolean(
        (previous?.workspaceId && referenceOwnerScope.workspaceId && previous.workspaceId !== referenceOwnerScope.workspaceId)
        || (previous?.projectId && referenceOwnerScope.projectId && previous.projectId !== referenceOwnerScope.projectId)
      );
      const next = {
        workspaceId: previous?.workspaceId ?? referenceOwnerScope.workspaceId,
        projectId: previous?.projectId ?? referenceOwnerScope.projectId,
      };
      const nextConflict = Boolean(pin.scopeConflict || conflict);
      const scopeKey = `${next.workspaceId ?? ""}:${next.projectId ?? ""}`;
      if (pin.scopeKey !== scopeKey || previous?.workspaceId !== next.workspaceId || previous?.projectId !== next.projectId || Boolean(pin.scopeConflict) !== nextConflict) {
        pin.ownerScope = next;
        pin.scopeKey = scopeKey;
        pin.scopeConflict = nextConflict;
        changed = true;
      }
    });
    if (changed) setReferencePinScopeEpoch((value) => value + 1);
  }, [projectArtifactKey, referenceOwnerScope]);

  // The parent prompt remains the canonical text for existing shortcuts and
  // Assistant planning.  Hydrate the composer when that value changes from
  // outside, but never clobber a manual Positive/Negative edit.
  useEffect(() => {
    const pending = pendingPromptMutationRef.current;
    pendingPromptMutationRef.current = undefined;
    const projectPromptHydration = projectPromptHydrationRef.current;
    if (projectPromptHydration?.skipPromptSync && projectPromptHydration.key === projectArtifactKey) {
      projectPromptHydration.skipPromptSync = false;
      return;
    }
    // Positive edits update the legacy canonical prompt for app-level
    // planning, but must not rewrite the user-owned Instruction column.
    if (pending?.value === prompt && pending.source === "positive") return;
    if (pending?.source !== "instruction") instructionDirtyRef.current = false;
    setInstruction(prompt);
    if (!positiveDirtyRef.current) setPositivePrompt(prompt);
  }, [projectArtifactKey, prompt]);

  // The durable Assistant artifact is the source of truth after hydration or
  // Apply.  Reconcile both visible prompt fields even when the user had
  // previously edited the legacy local copies; otherwise an Apply could leave
  // a stale Negative Prompt (or Positive Prompt) on screen and in the next
  // Generate request.  The revision key makes this effect idempotent across
  // parent re-renders while still allowing each new server revision through.
  useEffect(() => {
    if (!assistantEditingEnabled || !imageAssistantArtifact) return;
    if (activeCreationArtifact && (imageAssistantArtifact.artifactId !== activeCreationArtifact.id || imageAssistantArtifact.currentRevisionId !== activeCreationArtifact.revisionId)) return;
    const revision = imageAssistantArtifact.currentRevision;
    const hydrationKey = `${imageAssistantArtifact.artifactId}:${revision.revisionId}:${revision.checksum}`;
    if (hydratedAssistantRevisionRef.current === hydrationKey) return;
    // A late Assistant read of the displayed Project revision is hydration,
    // while a different revision is an explicit Apply or Project restore.
    if (activeCreationArtifact?.revisionChecksum === revision.checksum && projectPromptHydrationRef.current?.key === projectArtifactKey
        && (positiveDirtyRef.current || negativeDirtyRef.current || generationSettingsDirtyRef.current || imageSettingsDirtyRef.current || assetsDirtyRef.current || modelDirtyRef.current)) {
      hydratedAssistantRevisionRef.current = hydrationKey;
      return;
    }
    const canonical = objectValue(revision.canonicalPrompt);
    const positive = typeof canonical.positive === "string" ? canonical.positive : undefined;
    if (positive === undefined) return;
    hydratedAssistantRevisionRef.current = hydrationKey;
    const negative = typeof canonical.negative === "string" ? canonical.negative : "";
    positiveDirtyRef.current = false;
    negativeDirtyRef.current = false;
    negativePromptRestoredRef.current = true;
    instructionDirtyRef.current = false;
    pendingPromptMutationRef.current = undefined;
    setPositivePrompt(positive);
    setNegativePrompt(negative);
    setInstruction(positive);
    setAssistantResult(revision.referencePlan?.length ? { positive, negative, revisionId: revision.revisionId, referencePlan: revision.referencePlan } : undefined);
    const savedSettings = imageAssistantArtifact.currentRevision.settings;
    if (!activeCreationArtifact) setMaterialBindings(readSavedMaterialBindings(savedSettings?.material_bindings));
    if (savedSettings && typeof savedSettings === "object") {
      const modelSelectionId = savedSettings.image_model_selection_id ?? savedSettings.imageModelSelectionId;
      if (typeof modelSelectionId === "string" && modelSelectionId.trim()) {
        requestedImageModelIdRef.current = modelSelectionId;
        setSelectedImageModelId(modelSelectionId);
      }
      const persistedRepairSequence = objectValue(savedSettings.repair_sequence ?? savedSettings.repairSequence);
      const persistedBodyRepairPlanRevision = persistedRepairSequence.bodyRepairPlanRevision;
      if (typeof persistedBodyRepairPlanRevision === "number" && Number.isInteger(persistedBodyRepairPlanRevision) && persistedBodyRepairPlanRevision > 0) repairSequenceRunIdsRef.current.bodyRepairPlanRevision = persistedBodyRepairPlanRevision;
      const persistedRevisionSettings = semanticSettings(savedSettings);
      const persistedImageSave = normalizeImageSaveSettings(savedSettings.image_save ?? savedSettings.imageSave);
      imageSaveQualityExplicitRef.current = Boolean(persistedImageSave);
      delete persistedRevisionSettings.image_model_selection_id;
      delete persistedRevisionSettings.imageModelSelectionId;
      delete persistedRevisionSettings.provider_id;
      delete persistedRevisionSettings.providerId;
      delete persistedRevisionSettings.model_id;
      delete persistedRevisionSettings.modelId;
      delete persistedRevisionSettings.workflow_version_id;
      delete persistedRevisionSettings.workflowVersionId;
      delete persistedRevisionSettings.render_profile_id;
      delete persistedRevisionSettings.renderProfileId;
      setGenerationSettings((current) => ({ ...current, ...persistedRevisionSettings }));
      if (persistedImageSave) setImageSave(persistedImageSave);
      const persistedRecommendationSwitches = objectValue(savedSettings.recommendation_switches ?? savedSettings.recommendationSwitches);
      const persistedModelSwitch = objectValue(persistedRecommendationSwitches.model);
      const persistedLoraSwitches = objectValue(persistedRecommendationSwitches.loras);
      setRecommendationSwitches({
        model: {
          ...(typeof persistedModelSwitch.settingsEnabled === "boolean" ? { settingsEnabled: persistedModelSwitch.settingsEnabled } : {}),
          ...(typeof persistedModelSwitch.promptEnabled === "boolean" ? { promptEnabled: persistedModelSwitch.promptEnabled } : {}),
        },
        loras: Object.fromEntries(Object.entries(persistedLoraSwitches).map(([id, raw]) => {
          const value = objectValue(raw);
          return [id, {
            ...(typeof value.settingsEnabled === "boolean" ? { settingsEnabled: value.settingsEnabled } : {}),
            ...(typeof value.promptEnabled === "boolean" ? { promptEnabled: value.promptEnabled } : {}),
          }];
        })),
      });
      setRecommendationModelSwitchesById(parseRecommendationModelSwitchesById(savedSettings.recommendation_model_switches_by_id ?? savedSettings.recommendationModelSwitchesById));
      const persistedRecommendationEdits = objectValue(savedSettings.recommendation_edits ?? savedSettings.recommendationEdits);
      setRecommendationEdits(Object.fromEntries(Object.entries(persistedRecommendationEdits).map(([id, raw]) => {
        const value = objectValue(raw);
        const settings = value.settings && typeof value.settings === "object" && !Array.isArray(value.settings) ? Object.fromEntries(Object.entries(value.settings as Record<string, unknown>).filter(([, item]) => typeof item === "string" || typeof item === "number" && Number.isFinite(item) || typeof item === "boolean")) as Record<string, RecommendationScalar> : undefined;
        return [id, {
          ...(typeof value.positivePrompt === "string" ? { positivePrompt: value.positivePrompt } : {}),
          ...(typeof value.negativePrompt === "string" ? { negativePrompt: value.negativePrompt } : {}),
          ...(typeof value.sourceRef === "string" ? { sourceRef: value.sourceRef } : {}),
          ...(settings && Object.keys(settings).length ? { settings } : {}),
        }];
      })));
      const persistedRecommendationRefs = savedSettings.recommendation_preset_refs ?? savedSettings.recommendationPresetRefs;
      setRecommendationPresetRefs(Array.isArray(persistedRecommendationRefs) ? persistedRecommendationRefs.flatMap((raw) => {
        if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
        const value = raw as Record<string, unknown>;
        const presetId = typeof value.presetId === "string" ? value.presetId : typeof value.preset_id === "string" ? value.preset_id : "";
        if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId)) return [];
        const revisionId = typeof value.presetRevisionId === "string" ? value.presetRevisionId : typeof value.preset_revision_id === "string" ? value.preset_revision_id : undefined;
        const revision = typeof value.presetRevision === "number" ? value.presetRevision : typeof value.preset_revision === "number" ? value.preset_revision : undefined;
        const checksum = typeof value.presetChecksum === "string" ? value.presetChecksum : typeof value.preset_checksum === "string" ? value.preset_checksum : undefined;
        return [{ presetId, ...(revisionId ? { presetRevisionId: revisionId } : {}), ...(revision ? { presetRevision: revision } : {}), ...(checksum ? { presetChecksum: checksum } : {}) }];
      }) : []);
      const persistedRecommendationRefResources = objectValue(savedSettings.recommendation_preset_ref_resources ?? savedSettings.recommendationPresetRefResources);
      setRecommendationPresetRefResources(Object.fromEntries(Object.entries(persistedRecommendationRefResources).flatMap(([presetId, raw]) => {
        if (!/^pst_[A-Za-z0-9_-]{8,160}$/.test(presetId) || !Array.isArray(raw)) return [];
        const resources = raw.filter((item): item is string => typeof item === "string" && /^(?:model|lora):[A-Za-z0-9_.:-]{8,199}$/.test(item));
        return resources.length ? [[presetId, resources]] as const : [];
      })));
      const savedAspect = savedSettings.aspect_ratio;
      const savedSize = savedSettings.size_preset_id;
      if (typeof savedAspect === "string") setAspectRatio(savedAspect);
      if (typeof savedSize === "string") setSizePresetId(savedSize);
      if (typeof savedSettings.width === "number") setCustomWidth(String(Math.floor(savedSettings.width)));
      if (typeof savedSettings.height === "number") setCustomHeight(String(Math.floor(savedSettings.height)));
    }
  }, [activeCreationArtifact, assistantEditingEnabled, imageAssistantArtifact, projectArtifactKey]);

  // Resolve App-owned preset layers. The free-text Positive Prompt is always
  // a user-owned layer and is never overwritten by Preset hydration. The
  // resolved Preset positive contribution stays separate here and is merged
  // by the canonical server prepare path at submit/Preview time.
  //
  // Other untouched/default fields may still hydrate from the resolved Preset
  // so the existing visible settings/model/negative-prompt UX remains intact.
  // The local resolver remains only a migration fallback for hosts that
  // already hydrate revisions.
  const savedPresetIds = activeCreationArtifact?.settings.preset_ids;
  const savedPresetStackActive = Array.isArray(savedPresetIds) && savedPresetIds.length === activePresetIds?.length
    && savedPresetIds.every((id, index) => id === activePresetIds[index]);
  const presetStackSignature = [savedPresetStackActive ? "saved" : "selected", ...(activePresetIds ?? [])].join("\u001f");
  const saveBlockReason = activePresetIds?.length && !savedPresetStackActive && presetStackSignature !== appliedPresetStack
    ? presetError ?? "Waiting for the selected generation presets."
    : undefined;
  useEffect(() => {
    const ids = activePresetIds ? [...activePresetIds] : [];
    if (!ids.length || savedPresetStackActive) {
      resolvedPresetModelIdRef.current = undefined;
      resolvedPresetGenerationSettingsRef.current = undefined;
      resolvedPresetImageSettingsRef.current = {};
      resolvedPresetSemanticsRef.current = undefined;
    }
    if (!ids.length) {
      if (appliedPresetStack) setAppliedPresetStack("");
      setResolvedPresetPositiveContribution("");
      setPresetNotice(undefined);
      setPresetError(undefined);
      return;
    }
    if (appliedPresetStack === presetStackSignature) return;

    // Do not let a previous stack temporarily satisfy a prompt requirement
    // while a newly selected stack is still being resolved.
    setResolvedPresetPositiveContribution("");
    setPresetError(undefined);

    let active = true;
    const applyResolved = (resolved: ResolvedPreset) => {
      if (!active) return;
      const promptObject = objectValue(resolved.prompt);
      const nextPrompt = typeof resolved.prompt === "string" ? resolved.prompt : typeof promptObject.positive === "string" ? promptObject.positive : "";
      setResolvedPresetPositiveContribution(nextPrompt);
      if (savedPresetStackActive) {
        // The Project already stores the user's settings after applying this
        // stack. Resolve the prompt layer without reapplying preset defaults.
        setAppliedPresetStack(presetStackSignature);
        setPresetError(undefined);
        setPresetNotice(undefined);
        return;
      }
      if (typeof promptObject.negative === "string" && !negativeDirtyRef.current) {
        negativePromptRestoredRef.current = true;
        setNegativePrompt(promptObject.negative);
      }
      const image = objectValue(resolved.imageSettings);
      const resolvedImageSave = normalizeImageSaveSettings(image.image_save ?? image.imageSave);
      const generation = semanticSettings(objectValue(resolved.generationSettings));
      resolvedPresetGenerationSettingsRef.current = generation;
      resolvedPresetImageSettingsRef.current = image;
      // Recommendation definitions live in the existing Preset metadata. On
      // reload, discover them from the immutable revisions in the active
      // stack and hydrate the per-resource editor/switch state without
      // treating recommendation text as the user's free prompt.
      const activePresetRevisions = ids.map((id) => presetItems.find((item) => item.presetId === id)).filter((item): item is PresetRevision => Boolean(item));
      const metadataSources = [resolved.metadata, ...activePresetRevisions.map((item) => item.metadata)];
      const recommendationDefinitions = metadataSources.flatMap((metadata) => {
        const source = objectValue(metadata);
        const raw = source.catalog_recommendations ?? source.catalogRecommendations;
        return Array.isArray(raw) ? raw : [];
      }).map((raw) => objectValue(raw)).filter((item) => item.resource_kind === "model" || item.resource_kind === "lora" || item.resourceKind === "model" || item.resourceKind === "lora");
      if (recommendationDefinitions.length) {
        const hydratedEdits = Object.fromEntries(recommendationDefinitions.flatMap((definition) => {
          const resourceId = typeof definition.resource_id === "string" ? definition.resource_id : typeof definition.resourceId === "string" ? definition.resourceId : "";
          if (!resourceId) return [];
          const settingsSource = objectValue(definition.settings);
          const settings = Object.fromEntries(Object.entries(settingsSource).filter(([, value]) => typeof value === "string" || typeof value === "number" && Number.isFinite(value) || typeof value === "boolean")) as Record<string, RecommendationScalar>;
          const resourceKind = definition.resource_kind === "model" || definition.resourceKind === "model" ? "model" : "lora";
          return [[`${resourceKind}:${resourceId}`, {
            ...(typeof definition.positive_prompt === "string" ? { positivePrompt: definition.positive_prompt } : typeof definition.positivePrompt === "string" ? { positivePrompt: definition.positivePrompt } : {}),
            ...(typeof definition.negative_prompt === "string" ? { negativePrompt: definition.negative_prompt } : typeof definition.negativePrompt === "string" ? { negativePrompt: definition.negativePrompt } : {}),
            ...(typeof definition.source_ref === "string" ? { sourceRef: definition.source_ref } : typeof definition.sourceRef === "string" ? { sourceRef: definition.sourceRef } : {}),
            ...(Object.keys(settings).length ? { settings } : {}),
          } satisfies RecommendationEditPatch]] as const;
        }));
        setRecommendationEdits((current) => ({ ...current, ...hydratedEdits }));
        setSavedRecommendationResourceKeys((current) => ({
          ...current,
          ...Object.fromEntries(recommendationDefinitions.flatMap((definition) => {
            const resourceId = typeof definition.resource_id === "string" ? definition.resource_id : typeof definition.resourceId === "string" ? definition.resourceId : "";
            const resourceKind = definition.resource_kind === "model" || definition.resourceKind === "model" ? "model" : definition.resource_kind === "lora" || definition.resourceKind === "lora" ? "lora" : undefined;
            return resourceKind && resourceId ? [[`${resourceKind}:${resourceId}`, true]] as const : [];
          })),
        }));
      }
      const switchMetadata = metadataSources.map((metadata) => {
        const source = objectValue(metadata);
        return objectValue(source.catalog_recommendation_switches ?? source.catalogRecommendationSwitches ?? source.recommendation_switches ?? source.recommendationSwitches);
      }).find((source) => Object.keys(source).length > 0);
      if (switchMetadata) {
        const modelSwitch = objectValue(switchMetadata.model);
        const loraSwitches = objectValue(switchMetadata.loras);
        setRecommendationSwitches((current) => ({
          model: {
            ...current.model,
            ...(typeof modelSwitch.settingsEnabled === "boolean" ? { settingsEnabled: modelSwitch.settingsEnabled } : typeof modelSwitch.settings_enabled === "boolean" ? { settingsEnabled: modelSwitch.settings_enabled } : {}),
            ...(typeof modelSwitch.promptEnabled === "boolean" ? { promptEnabled: modelSwitch.promptEnabled } : typeof modelSwitch.prompt_enabled === "boolean" ? { promptEnabled: modelSwitch.prompt_enabled } : {}),
          },
          loras: {
            ...current.loras,
            ...Object.fromEntries(Object.entries(loraSwitches).map(([resourceId, raw]) => {
              const state = objectValue(raw);
              return [resourceId, {
                ...(typeof state.settingsEnabled === "boolean" ? { settingsEnabled: state.settingsEnabled } : typeof state.settings_enabled === "boolean" ? { settingsEnabled: state.settings_enabled } : {}),
                ...(typeof state.promptEnabled === "boolean" ? { promptEnabled: state.promptEnabled } : typeof state.prompt_enabled === "boolean" ? { promptEnabled: state.prompt_enabled } : {}),
              }];
            })),
          },
        }));
      }
      const discoveredRefs = activePresetRevisions.flatMap((item) => {
        const source = objectValue(item.metadata);
        const definitions = source.catalog_recommendations ?? source.catalogRecommendations;
        if (!Array.isArray(definitions) || !definitions.some((raw) => objectValue(raw).resource_kind === "model" || objectValue(raw).resourceKind === "model" || objectValue(raw).resource_kind === "lora" || objectValue(raw).resourceKind === "lora")) return [];
        return [{ presetId: item.presetId, presetRevision: item.revision, presetRevisionId: item.revisionId, presetChecksum: item.checksum }];
      });
      if (discoveredRefs.length) setRecommendationPresetRefs((current) => {
        const merged = [...current, ...discoveredRefs];
        return Array.from(new Map(merged.map((item) => [item.presetId, item])).values());
      });
      if (discoveredRefs.length) setRecommendationPresetRefResources((current) => {
        const next = { ...current };
        activePresetRevisions.forEach((item) => {
          const source = objectValue(item.metadata);
          const definitions = source.catalog_recommendations ?? source.catalogRecommendations;
          if (!Array.isArray(definitions)) return;
          const resources = definitions.flatMap((raw) => {
            const definition = objectValue(raw);
            const kind = definition.resource_kind === "model" || definition.resourceKind === "model" ? "model" : definition.resource_kind === "lora" || definition.resourceKind === "lora" ? "lora" : undefined;
            const resourceId = typeof definition.resource_id === "string" ? definition.resource_id : typeof definition.resourceId === "string" ? definition.resourceId : undefined;
            return kind && resourceId ? [`${kind}:${resourceId}`] : [];
          });
          if (resources.length) next[item.presetId] = Array.from(new Set(resources));
        });
        return next;
      });
      const presetModel = catalog.selections.find((item) => item.imageModelSelectionId === resolved.modelId || item.modelId === resolved.modelId)
        ?? catalog.selections.find((item) => item.imageModelSelectionId === selectedImageModelId);
      if (!generationSettingsDirtyRef.current) setGenerationSettings((current) => ({ ...current, ...presetGenerationSettings(generation, image, presetModel) }));
      const semantic = image.image_semantics ?? image.imageSemantics;
      if (!imageSettingsDirtyRef.current && semantic && typeof semantic === "object" && !Array.isArray(semantic)) {
        resolvedPresetSemanticsRef.current = semantic as ImageGenerationSemantics;
        const semanticSelection = catalog.selections.find((item) => item.imageModelSelectionId === resolved.modelId || item.modelId === resolved.modelId);
        setImageSemantics(clampImageSemantics(semantic as ImageGenerationSemantics, semanticSelection?.structuredCapabilities));
      }
      const size = image.size_preset_id ?? image.sizePresetId;
      if (typeof size === "string" && size && !imageSettingsDirtyRef.current) setSizePresetId(size);
      const ratio = image.aspect_ratio ?? image.aspectRatio;
      if (typeof ratio === "string" && !imageSettingsDirtyRef.current) setAspectRatio(ratio);
      const width = image.width; const height = image.height;
      if (!imageSettingsDirtyRef.current && typeof width === "number" && Number.isFinite(width)) setCustomWidth(String(Math.floor(width)));
      if (!imageSettingsDirtyRef.current && typeof height === "number" && Number.isFinite(height)) setCustomHeight(String(Math.floor(height)));
      if (!imageSettingsDirtyRef.current && resolvedImageSave) {
        imageSaveQualityExplicitRef.current = true;
        setImageSave(resolvedImageSave);
      }
      const modelId = resolved.modelId;
      resolvedPresetModelIdRef.current = modelId ?? undefined;
      if (modelId) {
        const modelSelection = catalog.selections.find((item) => item.imageModelSelectionId === modelId || item.modelId === modelId || item.engineId === modelId || item.familyId === modelId);
        if (modelSelection && !modelDirtyRef.current) {
          requestedImageModelIdRef.current = modelSelection.imageModelSelectionId;
          setSelectedImageModelId(modelSelection.imageModelSelectionId);
        }
      }
      const attachmentIds = resolved.attachments.map((item) => item.assetId).filter((value): value is string => Boolean(value));
      if (attachmentIds.length && !assetsDirtyRef.current) {
        setSelectedAssetIds(Array.from(new Set(attachmentIds)));
        setInputAssetRoles(Object.fromEntries(resolved.attachments.filter((item) => item.assetId).map((item) => [item.assetId!, canonicalImageAttachmentRole(item.role ?? "reference")])));
        resolved.attachments.forEach((item) => { if (item.assetId && item.checksum) referencePinsRef.current[item.assetId] = { checksum: item.checksum, scopeKey: referenceScopeKey, artifactKey: projectArtifactKey, ownerScope: referenceOwnerScope }; });
      }
      setAppliedPresetStack(presetStackSignature);
      setPresetError(undefined); setPresetNotice(`Applied ${ids.length} generation preset${ids.length === 1 ? "" : "s"}.`);
    };
    const localResolved = (): ResolvedPreset => {
      const merged: ResolvedPreset = { prompt: "", imageSettings: {}, generationSettings: {}, attachments: [], modelId: null, modelFamily: null, metadata: {}, layers: [], checksum: "" };
      ids.forEach((id) => {
        const item = presetItems.find((candidate) => candidate.presetId === id);
        if (!item) return;
        if (typeof item.prompt === "string" || objectValue(item.prompt).positive) merged.prompt = item.prompt;
        merged.imageSettings = { ...merged.imageSettings, ...item.imageSettings };
        merged.generationSettings = { ...merged.generationSettings, ...item.generationSettings };
        merged.attachments = [...merged.attachments, ...item.attachments];
        if (item.modelId !== undefined) merged.modelId = item.modelId;
        if (item.modelFamily !== undefined) merged.modelFamily = item.modelFamily;
        merged.metadata = { ...merged.metadata, ...item.metadata };
        merged.layers.push(item.presetId);
      });
      merged.attachments = Array.from(new Map(merged.attachments.map((item) => [`${item.assetId ?? ""}:${item.outputVersionId ?? ""}:${item.checksum ?? ""}`, item])).values());
      return merged;
    };
    if (presetApiClient) {
      void presetApiClient.resolve({ presetIds: ids }).then(applyResolved).catch(() => {
        if (!active) return;
        setResolvedPresetPositiveContribution("");
        setPresetError("Unable to resolve the active generation presets.");
      });
    } else if (presetItems.length) {
      applyResolved(localResolved());
    }
    return () => { active = false; };
  }, [activePresetIds, appliedPresetStack, catalog, presetApiClient, presetItems, presetStackSignature, projectArtifactKey, referenceOwnerScope, referenceScopeKey, savedPresetStackActive, selectedImageModelId]);

  // Preset exports may contain a provider-neutral model id while the image
  // endpoint accepts only a live catalog selection id.  Resolve that display
  // reference after the catalog hydrates; never send an unknown string as a
  // selector.
  useEffect(() => {
    if (savedPresetStackActive || !activePresetIds?.length || !catalog.selections.length) return;
    const last = [...activePresetIds].reverse().map((id) => presetItems.find((item) => item.presetId === id)).find(Boolean);
    const modelId = resolvedPresetModelIdRef.current ?? last?.modelId;
    if (!modelId || modelDirtyRef.current) return;
    const match = catalog.selections.find((item) => item.imageModelSelectionId === modelId || item.modelId === modelId || item.engineId === modelId || item.familyId === modelId);
    if (match && match.imageModelSelectionId !== selectedImageModelId) {
      requestedImageModelIdRef.current = match.imageModelSelectionId;
      setSelectedImageModelId(match.imageModelSelectionId);
    }
  }, [activePresetIds, catalog.selections, presetItems, savedPresetStackActive, selectedImageModelId]);

  // Recommendation pins may refer to a Preset outside the active stack. Load
  // only the exact immutable revision recorded by the pin; never substitute a
  // newer revision just because the Preset ID still exists.
  useEffect(() => {
    const pinnedRefs = recommendationPresetRefs.filter((reference): reference is ImageRecommendationPresetRef & { presetRevision: number; presetRevisionId: string; presetChecksum: string } => (
      typeof reference.presetRevision === "number"
      && Number.isInteger(reference.presetRevision)
      && reference.presetRevision > 0
      && typeof reference.presetRevisionId === "string"
      && typeof reference.presetChecksum === "string"
    ));
    if (!pinnedRefs.length) return;
    let active = true;
    const loadPinnedDefinitions = async () => {
      const revisions = await Promise.all(pinnedRefs.map(async (reference) => {
        const local = presetItemsRef.current.find((item) => item.presetId === reference.presetId && item.revision === reference.presetRevision && item.revisionId === reference.presetRevisionId && item.checksum === reference.presetChecksum);
        if (local) return local;
        if (!presetApiClient?.getRevision) return undefined;
        try {
          const fetched = await presetApiClient.getRevision(reference.presetId, reference.presetRevision);
          return fetched.revision === reference.presetRevision && fetched.revisionId === reference.presetRevisionId && fetched.checksum === reference.presetChecksum ? fetched : undefined;
        } catch {
          return undefined;
        }
      }));
      if (!active) return;
      const hydratedEdits: Record<string, RecommendationEditPatch> = {};
      const hydratedSavedKeys: Record<string, boolean> = {};
      const hydratedResources: Record<string, string[]> = {};
      revisions.forEach((revision, index) => {
        if (!revision) return;
        const reference = pinnedRefs[index];
        const metadata = objectValue(revision.metadata);
        const definitions = metadata.catalog_recommendations ?? metadata.catalogRecommendations;
        if (!Array.isArray(definitions)) return;
        const definitionResources = definitions.flatMap((raw) => {
          const definition = objectValue(raw);
          const kind = definition.resource_kind === "model" || definition.resourceKind === "model" ? "model" : definition.resource_kind === "lora" || definition.resourceKind === "lora" ? "lora" : undefined;
          const resourceId = typeof definition.resource_id === "string" ? definition.resource_id : typeof definition.resourceId === "string" ? definition.resourceId : undefined;
          return kind && resourceId && /^(?:ims|imd|wad)_[A-Za-z0-9_.:-]{8,199}$/.test(resourceId) ? [`${kind}:${resourceId}`] : [];
        });
        const ownedResources = new Set(definitionResources);
        if (ownedResources.size) hydratedResources[reference.presetId] = Array.from(ownedResources);
        definitions.forEach((raw) => {
          const definition = objectValue(raw);
          const kind = definition.resource_kind === "model" || definition.resourceKind === "model" ? "model" : definition.resource_kind === "lora" || definition.resourceKind === "lora" ? "lora" : undefined;
          const resourceId = typeof definition.resource_id === "string" ? definition.resource_id : typeof definition.resourceId === "string" ? definition.resourceId : undefined;
          if (!kind || !resourceId || !ownedResources.has(`${kind}:${resourceId}`)) return;
          const settingsSource = objectValue(definition.settings);
          const settings = Object.fromEntries(Object.entries(settingsSource).filter(([, value]) => typeof value === "string" || typeof value === "number" && Number.isFinite(value) || typeof value === "boolean")) as Record<string, RecommendationScalar>;
          hydratedEdits[`${kind}:${resourceId}`] = {
            ...(typeof definition.source_ref === "string" ? { sourceRef: definition.source_ref } : typeof definition.sourceRef === "string" ? { sourceRef: definition.sourceRef } : {}),
            ...(typeof definition.positive_prompt === "string" ? { positivePrompt: definition.positive_prompt } : typeof definition.positivePrompt === "string" ? { positivePrompt: definition.positivePrompt } : {}),
            ...(typeof definition.negative_prompt === "string" ? { negativePrompt: definition.negative_prompt } : typeof definition.negativePrompt === "string" ? { negativePrompt: definition.negativePrompt } : {}),
            ...(Object.keys(settings).length ? { settings } : {}),
          };
          hydratedSavedKeys[`${kind}:${resourceId}`] = true;
        });
      });
      if (Object.keys(hydratedResources).length) setRecommendationPresetRefResources((current) => {
        const next = { ...current };
        let changed = false;
        Object.entries(hydratedResources).forEach(([presetId, resources]) => {
          if (JSON.stringify(next[presetId] ?? []) === JSON.stringify(resources)) return;
          next[presetId] = resources;
          changed = true;
        });
        return changed ? next : current;
      });
      if (Object.keys(hydratedEdits).length) setRecommendationEdits((current) => ({ ...current, ...hydratedEdits }));
      if (Object.keys(hydratedSavedKeys).length) setSavedRecommendationResourceKeys((current) => ({ ...current, ...hydratedSavedKeys }));
    };
    void loadPinnedDefinitions();
    return () => { active = false; };
  }, [presetApiClient, presetItemsSignature, recommendationPresetRefResources, recommendationPresetRefs]);

  useEffect(() => {
    if (!pendingPromptComponent) return;
    markDraftMutation();
    if (pendingPromptComponent.componentKind === "fragment") {
      const fragment = toImageCommandFragmentRef(pendingPromptComponent);
      if (fragment) setCommandDraft((current) => addImageCommandFragment(current, fragment));
    } else if (pendingPromptComponent.roleId && isImageCommandRole(pendingPromptComponent.roleId)) {
      const component = toImageCommandComponentRef(pendingPromptComponent, pendingPromptComponent.roleId);
      if (component) setCommandDraft((current) => upsertImageCommandDirective(current, { roleId: component.roleId, component }));
    }
    onPromptComponentConsumed?.();
  }, [markDraftMutation, onPromptComponentConsumed, pendingPromptComponent]);

  useEffect(() => () => {
    inlineAttachmentsRef.current.forEach((attachment) => revokeInlinePreviewUrl(attachment.previewUrl));
  }, []);

  useEffect(() => {
    const result = promptAssistant?.result;
    if (!result) return;
    const key = `${result.revisionId ?? ""}:${result.positive}:${result.negative}`;
    if (assistantResultKeyRef.current === key) return;
    const hadPreviousResult = assistantResultKeyRef.current !== undefined;
    const completedAssistantTurn = hadPreviousResult || assistantResultAwaitingRef.current;
    assistantResultAwaitingRef.current = false;
    assistantResultKeyRef.current = key;
    setAssistantResult(result);
    // The first projection is hydration of the existing Assistant state. A
    // later revision is a completed Assistant turn and therefore updates the
    // final prompt without another user approval click.
    if (completedAssistantTurn) {
      markDraftMutation();
      positiveDirtyRef.current = true;
      negativeDirtyRef.current = true;
      negativePromptRestoredRef.current = true;
      setPositivePrompt(result.positive);
      setNegativePrompt(result.negative);
      pendingPromptMutationRef.current = { value: result.positive, source: "positive" };
      setPrompt(result.positive);
      setNotice("Assistant updated the final prompt. Generate when ready.");
    }
  }, [markDraftMutation, promptAssistant?.result, setPrompt]);

  // Direct Compose is an additive controller over the existing Prompt
  // Program/Schema/Component APIs.  Load the immutable projections lazily
  // when that client is present; a missing program never prevents plain
  // Positive Prompt generation or the existing Variations tab.
  useEffect(() => {
    let active = true;
    if (!variationProgramApiClient) {
      setCommandComponents([]);
      setDirectProgram(undefined);
      setDirectSchema(undefined);
      setDirectServiceError(undefined);
      return () => { active = false; };
    }
    setDirectServiceError(undefined);
    initialComponentsRef.current = variationProgramApiClient.listComponents({ status: "active", includeRevisions: true }).then((components) => {
      if (!active) return;
      setCommandComponents(components.filter((item) => item.status === "active" && Boolean(item.latestRevision)).map((item) => item.latestRevision ? ({
        ...item,
        latestRevision: { ...item.latestRevision, templateSource: "", positiveSegments: [], negativeTemplateSource: "", parameters: {}, exports: {} },
        revisions: undefined,
      }) : item));
    }).catch(() => {
      if (!active) return;
      setCommandComponents([]);
      setDirectServiceError("Prompt Component service is unavailable; plain prompt generation remains available.");
    });
    void Promise.all([
      variationProgramApiClient.listPrograms(),
      variationProgramApiClient.listPromptSchemas(),
    ]).then(([programs, schemas]) => {
      if (!active) return;
      const direct = programs.find((item) => item.programId === CANONICAL_DIRECT_PROGRAM_ID && item.latestRevisionId === CANONICAL_DIRECT_PROGRAM_REVISION_ID && isCompatibleDirectComposeProgram(item))
        ?? programs.find(isCompatibleDirectComposeProgram);
      const schema = schemas.find((item) => item.promptSchemaId === CANONICAL_PROMPT_SCHEMA_ID && item.latestRevisionId === CANONICAL_PROMPT_SCHEMA_REVISION_ID && isCompatiblePromptSchema(item))
        ?? schemas.find(isCompatiblePromptSchema);
      setDirectProgram(direct);
      setDirectSchema(schema);
      if (!direct || !schema) setDirectServiceError("Direct Compose is unavailable until the server provisions its Prompt Program and Schema.");
    }).catch(() => {
      if (!active) return;
      setDirectProgram(undefined);
      setDirectSchema(undefined);
      setDirectServiceError("Direct Compose is unavailable until the server provisions its Prompt Program and Schema.");
    });
    return () => { active = false; };
  }, [variationProgramApiClient]);

  useEffect(() => {
    if (!componentRefreshEpoch || !variationProgramApiClient?.listComponentCatalog) return;
    let active = true;
    void initialComponentsRef.current.then(() => {
      if (!active) return undefined;
      return Promise.all([variationProgramApiClient.listComponentCatalog?.(), variationProgramApiClient.listComponents({status: "active", roleId: "character", includeRevisions: true}), variationProgramApiClient.listComponents({status: "active", roleId: "outfit", includeRevisions: true})]).then(([catalogRows, characters, outfits]) => { const wardrobe = new Map([...characters, ...outfits].filter(item => item.latestRevision?.referenceAssets?.length).map(item => [item.componentId, item])); return catalogRows?.map(item => wardrobe.get(item.componentId) ?? item); });
    }).then((components) => {
      if (active && components) setCommandComponents((current) => components.filter((item) => item.status === "active" && Boolean(item.latestRevision)).map((item) => item.latestRevision?.referenceAssets?.length ? item : current.find((existing) => existing.componentId === item.componentId && existing.latestRevisionId === item.latestRevisionId) ?? item));
    }).catch(() => {
      if (active) setDirectServiceError("Prompt Component service is unavailable; plain prompt generation remains available.");
    });
    return () => { active = false; };
  }, [variationProgramApiClient, componentRefreshEpoch]);

  useEffect(() => {
    let active = true;
    catalogEpochRef.current += 1;
    setLoraRefreshPending(false);
    setCapabilitiesLoaded(false);
    setCatalogLoaded(false);
    setCatalogReadPending(false);
    setCatalogReadError(false);
    void apiClient.getCapabilities().then((next) => {
      if (!active) return;
      setCapabilities(next);
      setCapabilitiesLoaded(true);
      setAspectRatio((current) => current && next.aspectRatios.some((option) => option.value === current) ? current : "");
      setSizePresetId((current) => current && (current === "custom" || next.sizePresets.some((option) => option.id === current)) ? current : (next.sizePresets[0]?.id ?? "normal_square"));
    }).catch((reason: unknown) => {
      if (active) { setCapabilitiesLoaded(true); setError(generationError(reason)); }
    });
    // Catalog is the canonical model-selection surface.  Keep the optional
    // method guard so narrow legacy clients/fakes can still render using the
    // capability projection during the migration window.
    const catalogRequest = apiClient.getImageGenerationCatalog?.();
    if (!catalogRequest) {
      setCatalogReadError(true);
      return () => { active = false; };
    }
    setCatalogReadPending(true);
    void catalogRequest.then((next) => {
      if (!active) return;
      setCatalog(next);
      catalogFetchedAtRef.current = Date.now();
      setCatalogLoaded(true);
      setCatalogReadPending(false);
      setCatalogReadError(false);
      const requestedModelId = requestedImageModelIdRef.current;
      const requestedSelection = requestedModelId
        ? next.selections.find((item) => item.imageModelSelectionId === requestedModelId)
        : undefined;
      if (requestedModelId) {
        // 部分カタログや現在利用不可の行でも、正本の要求を表示し続ける。
        setSelectedImageModelId(requestedModelId);
        if (requestedSelection?.available && requestedSelection.issues.length === 0) {
          setGenerationSettings((current) => ({ ...requestedSelection.defaults, ...current }));
        }
        return;
      }
      const catalogDefault = typeof next.defaults.image_model_selection_id === "string" ? next.defaults.image_model_selection_id : "";
      const preferredFamily = next.preferredProviderFamily === "chatgpt_browser" || next.preferredProviderFamily === "openai"
        ? "chatgpt"
        : next.preferredProviderFamily === "gemini_browser" || next.preferredProviderFamily === "google"
          ? "gemini"
          : next.preferredProviderFamily;
      const preferredDefault = preferredFamily
        ? next.providerDefaults?.[preferredFamily]
          ?? next.selections.find((item) => item.providerFamily === preferredFamily && item.transport === "browser" && item.defaultForProvider === true)?.imageModelSelectionId
        : undefined;
      const serverDefault = preferredDefault || catalogDefault;
      setSelectedImageModelId((current) => current && next.selections.some((item) => item.imageModelSelectionId === current)
        ? current
        : (serverDefault && next.selections.some((item) => item.imageModelSelectionId === serverDefault) ? serverDefault : next.selections.find((item) => item.available)?.imageModelSelectionId ?? next.selections[0]?.imageModelSelectionId ?? ""));
      setGenerationSettings((current) => {
        const selection = next.selections.find((item) => item.imageModelSelectionId === selectedImageModelIdRef.current) ?? next.selections.find((item) => item.available) ?? next.selections[0];
        return selection ? { ...selection.defaults, ...current } : current;
      });
    }).catch(() => {
      // 旧serverの404では、正本の要求モデルがない場合だけcapabilityへfallbackする。
      if (active) {
        setCatalogLoaded(false);
        setCatalogReadPending(false);
        setCatalogReadError(true);
      }
    });
    return () => { active = false; catalogEpochRef.current += 1; };
  }, [apiClient, catalogRefreshToken, imageCatalogRefreshKey]);

  const refreshLoraCatalog = useCallback(async (options?: { refresh?: boolean }) => {
    if (!catalogLoaded || loraRefreshInFlightRef.current || !apiClient.getImageGenerationCatalog) return;
    const epoch = catalogEpochRef.current;
    loraRefreshInFlightRef.current = true;
    setLoraRefreshPending(true);
    try {
      const next = await apiClient.getImageGenerationCatalog(options);
      if (catalogEpochRef.current === epoch) {
        setCatalog(next);
        catalogFetchedAtRef.current = Date.now();
      }
    } catch {
      // 既存のカタログと編集状態を保持する。
    } finally {
      loraRefreshInFlightRef.current = false;
      if (catalogEpochRef.current === epoch) setLoraRefreshPending(false);
    }
  }, [apiClient, catalogLoaded]);

  useEffect(() => {
    const refreshWhenVisible = () => {
      const element = composerRef.current;
      if (document.visibilityState !== "visible" || !element || Date.now() - catalogFetchedAtRef.current < 15_000) return;
      for (let node: HTMLElement | null = element; node; node = node.parentElement) {
        const style = window.getComputedStyle(node);
        if (node.hidden || style.display === "none" || style.visibility === "hidden") return;
      }
      void refreshLoraCatalog();
    };
    window.addEventListener("focus", refreshWhenVisible);
    document.addEventListener("visibilitychange", refreshWhenVisible);
    return () => {
      window.removeEventListener("focus", refreshWhenVisible);
      document.removeEventListener("visibilitychange", refreshWhenVisible);
    };
  }, [refreshLoraCatalog]);

  const [wardrobeResolvedAssets, setWardrobeResolvedAssets] = useState<{scope?: string; assets: LibraryAsset[]}>();
  const wardrobeSelectionEpoch = useRef(0);
  const resolvedWardrobeAssets = useMemo(() => wardrobeResolvedAssets?.scope === referenceScopeKey ? wardrobeResolvedAssets?.assets ?? [] : [], [wardrobeResolvedAssets, referenceScopeKey]);
  const readyImageAssets = useMemo(() => [...assets, ...resolvedWardrobeAssets.filter(item => !assets.some(asset => asset.assetId === item.assetId))].filter((asset) => asset.state === "ready" && asset.mediaType === "picture" && (!asset.mimeType || asset.mimeType.toLowerCase().startsWith("image/"))), [assets, resolvedWardrobeAssets]);
  const selectedAssets = useMemo(() => selectedAssetIds.map((id) => readyImageAssets.find((asset) => asset.assetId === id)).filter((asset): asset is LibraryAsset => Boolean(asset)), [readyImageAssets, selectedAssetIds]);
  useEffect(() => {
    selectedAssets.forEach((asset) => {
      if (!referencePinsRef.current[asset.assetId] && hasAssetChecksum(asset)) {
        referencePinsRef.current[asset.assetId] = { checksum: asset.checksum, label: asset.label, scopeKey: referenceScopeKey, artifactKey: projectArtifactKey, ownerScope: referenceOwnerScope };
      }
    });
  }, [selectedAssets, projectArtifactKey, referenceOwnerScope, referenceScopeKey]);
  const imageContextPollingSignature = mossCaptionApiClient
    ? Object.entries(imageContextByAsset).filter(([, state]) => state.requestStatus === "requested"
      && state.result?.vision.status === "queued"
      && Boolean(state.result.vision.jobId)
      && !state.visionPollError
      && (!state.visionJob || isMossCaptionJobActive(state.visionJob.status)))
      .map(([key, state]) => `${key}:${state.result?.vision.jobId ?? ""}`).sort().join("|")
    : "";
  useEffect(() => {
    if (!mossCaptionApiClient || !imageContextPollingSignature) return;
    let active = true;
    let timer: number | undefined;
    const poll = async () => {
      const targets = Object.entries(imageContextByAssetRef.current).filter(([, state]) => state.requestStatus === "requested"
        && state.result?.vision.status === "queued"
        && Boolean(state.result.vision.jobId)
        && !state.visionPollError
        && (!state.visionJob || isMossCaptionJobActive(state.visionJob.status)));
      const outcomes = await Promise.all(targets.map(async ([key, state]) => {
        const jobId = state.result?.vision.jobId;
        if (!jobId) return { key, sourceId: state.sourceId, checksum: state.checksum, jobId, error: true as const };
        try {
          return { key, sourceId: state.sourceId, checksum: state.checksum, jobId, job: await mossCaptionApiClient.getJob(jobId) };
        } catch {
          return { key, sourceId: state.sourceId, checksum: state.checksum, jobId, error: true as const };
        }
      }));
      if (!active) return;
      const hasActiveJobs = outcomes.some((outcome) => "job" in outcome && outcome.job !== undefined && isMossCaptionJobActive(outcome.job.status));
      setImageContextByAsset((current) => {
        let changed = false;
        const next = { ...current };
        outcomes.forEach((outcome) => {
          const existing = next[outcome.key];
          if (!existing || existing.sourceId !== outcome.sourceId || existing.checksum !== outcome.checksum || existing.result?.vision.jobId !== outcome.jobId) return;
          if ("error" in outcome) {
            next[outcome.key] = { ...existing, visionPollError: "Vision job status could not be confirmed." };
          } else {
            next[outcome.key] = { ...existing, visionJob: outcome.job, visionPollError: undefined };
          }
          changed = true;
        });
        return changed ? next : current;
      });
      if (hasActiveJobs) timer = window.setTimeout(() => { void poll(); }, 1500);
    };
    void poll();
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [imageContextPollingSignature, mossCaptionApiClient]);
  const inlineAssetIds = useMemo(() => inlineAttachments.filter((attachment) => attachment.role !== "analysis").map((attachment) => attachment.assetId).filter((value): value is string => Boolean(value)), [inlineAttachments]);
  const inlineRoleByAssetId = useMemo(() => Object.fromEntries(inlineAttachments.filter((attachment): attachment is InlineImageAttachment & { assetId: string } => Boolean(attachment.assetId)).map((attachment) => [attachment.assetId, attachment.role ?? "reference"])), [inlineAttachments]);
  const pendingInlineAttachments = inlineAttachments.some((attachment) => attachment.role !== "analysis" && (attachment.uploading || !attachment.assetId || (consolidatedPrimary && !attachment.checksum) || Boolean(attachment.error)));
  // The legacy capability endpoint is NovelAI-first; keep its provider gate
  // unchanged for remote selections.  Local ComfyUI selections are instead
  // proven by the server-owned catalog below, so an unconfigured NovelAI
  // credential must not disable an otherwise live ComfyUI model.
  const capabilityReady = capabilities.enabled && capabilities.available && capabilities.configured !== false;
  const legacySelections = useMemo<ImageModelSelection[]>(() => capabilities.capabilities.map((item) => ({
    imageModelSelectionId: item.capabilityId,
    label: item.label,
    group: "Server default",
    available: item.enabled && item.configured !== false,
    issues: item.enabled && item.configured !== false ? [] : [{ code: item.verification, message: item.configured === false ? "This image model is not configured." : "This image model is unavailable." }],
    controls: [],
    defaults: {},
    maxReferenceAssets: item.maxReferenceAssets,
    supportedAttachmentRoles: item.supportedAttachmentRoles,
    inputRoles: item.inputRoles,
    structuredCapabilities: item.structuredCapabilities,
  })), [capabilities.capabilities]);
  const selections = catalog.selections.length > 0 ? catalog.selections : legacySelections;
  // Keep an explicitly selected unavailable browser entry visible so its
  // connection/login issue is actionable. Falling through to an available
  // API row here would silently violate the browser-default policy.
  const selectedImageModel = selections.find((item) => item.imageModelSelectionId === selectedImageModelId)
    ?? (!selectedImageModelId ? selections.find((item) => item.available) ?? selections[0] : undefined);
  const ph3Selected = isPh3ImageSelection(selectedImageModel);
  // Native Qwen-Image-2.1 ComfyUI: providerFamily qwen + executorKind comfy
  // + transport local. Existing Diffusers Qwen (executorKind remote_image)
  // and AnyAngle recipes keep their current behavior.
  const qwenComfy21Selected = selectedImageModel?.providerFamily === "qwen"
    && selectedImageModel?.executorKind === "comfy"
    && selectedImageModel?.transport === "local";
  if (ph3Selected) preserveReferenceDraftRef.current = true;
  const ph3MaskAssetId = imageSemantics.inpaint?.maskAssetId ?? restoredMaskAssetIdRef.current;
  const unavailableReferences = selectedAssetIds.flatMap((assetId, index) => {
    if (ph3Selected && assetId === ph3MaskAssetId) return [];
    const asset = assets.find((item) => item.assetId === assetId) ?? resolvedWardrobeAssets.find(item => item.assetId === assetId);
    const pin = referencePinsRef.current[assetId];
    const reason = projectScopeKey === ":" || pin?.scopeConflict || (pin && pin.scopeKey !== projectScopeKey) ? "参照のProjectが一致しません。"
      : !asset ? "Libraryで参照を読み込んでください。"
      : asset.state !== "ready" || asset.mediaType !== "picture" || (asset.mimeType && !asset.mimeType.toLowerCase().startsWith("image/")) ? "参照画像は利用できません。"
      : !hasAssetChecksum(asset) || (pin && pin.checksum.toLowerCase() !== asset.checksum.toLowerCase()) ? "保存した参照とchecksumが一致しません。"
      : undefined;
    return reason ? [{ assetId, label: asset?.label ?? pin?.label ?? `参照画像 ${index + 1}`, reason }] : [];
  });
  const referenceKeys = useMemo(() => [...selectedAssetIds.filter((id) => !ph3Selected || id !== ph3MaskAssetId).map((id) => `asset:${id}`), ...inlineAttachments.filter((item) => item.role !== "analysis" && (!ph3Selected || !item.assetId || item.assetId !== ph3MaskAssetId)).map((item) => `inline:${item.id}`)], [selectedAssetIds, inlineAttachments, ph3Selected, ph3MaskAssetId]);
  const orderedReferenceKeys = useMemo(() => {
    const keys = [...referenceOrder.filter((key) => referenceKeys.includes(key)), ...referenceKeys.filter((key) => !referenceOrder.includes(key))];
    if (!ph3Selected) return keys;
    const seen = new Set<string>();
    return keys.filter((key) => {
      const id = key.startsWith("asset:") ? key.slice(6) : inlineAttachments.find((item) => `inline:${item.id}` === key)?.assetId;
      if (!id) return true;
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    });
  }, [referenceOrder, referenceKeys, ph3Selected, inlineAttachments]);
  useEffect(() => {
    setReferenceOrder((current) => current.length === orderedReferenceKeys.length && current.every((key, index) => key === orderedReferenceKeys[index]) ? current : orderedReferenceKeys);
  }, [orderedReferenceKeys]);
  const orderedReferenceIds = useMemo(() => orderedReferenceKeys.map((key) => key.startsWith("asset:") ? key.slice(6) : inlineAttachments.find((item) => `inline:${item.id}` === key)?.assetId).filter((id): id is string => Boolean(id)), [orderedReferenceKeys, inlineAttachments]);
  const selectedInputAssetIds = useMemo(() => ph3Selected ? Array.from(new Set(orderedReferenceIds)) : Array.from(new Set([...selectedAssetIds, ...inlineAssetIds])), [ph3Selected, orderedReferenceIds, selectedAssetIds, inlineAssetIds]);
  const kaloscopeReferenceSelection = selections.find((item) => item.workflowKey === "builtin_moss_kaloscope_reference");
  const [pendingKaloscopeReference, setPendingKaloscopeReference] = useState<{ assetId: string; strength: number; prepared: boolean }>();
  const flux3KleinSelected = isFlux3KleinImageSelection(selectedImageModel);
  const flux3KleinPresets = useMemo(
    () => flux3KleinSizePresets(selectedImageModel),
    [selectedImageModel],
  );
  /** Recipe UI is gated only by catalog metadata — never by model label/id/provider. */
  const fixedRecipe: ImageFixedRecipe | null | undefined = ph3Selected ? undefined : selectedImageModel?.fixedRecipe;
  const usesFixedRecipe = Boolean(fixedRecipe);
  const inheritedPromptAssist = usePromptAssistSettings();
  const promptAssistSettings = useMemo<PromptAssistSettings>(() => ({ tagDictionary: tagDictionaryApiClient ?? inheritedPromptAssist.tagDictionary, weightSyntax: promptWeightSyntaxFor(selectedImageModel?.providerFamily) }), [inheritedPromptAssist.tagDictionary, selectedImageModel?.providerFamily, tagDictionaryApiClient]);
  const selectedLoraStack = useMemo(() => readImageLoraStack(generationSettings), [generationSettings]);
  const selectedLoraIds = useMemo(() => new Set(selectedLoraStack.map((item) => item.adapterId)), [selectedLoraStack]);
  const availableLoraOptions = useMemo(() => selectedImageModel?.loraOptions ?? [], [selectedImageModel?.loraOptions]);
  const maxLoras = Math.max(0, Math.min(IMAGE_LORA_MAX_COUNT, selectedImageModel?.maxLoras ?? 0));
  const recommendationModel = useMemo(() => modelRecommendation(selectedImageModel), [selectedImageModel]);
  const recommendationLoras = useMemo(() => selectedLoraStack.map((row) => availableLoraOptions.find((option) => option.adapterId === row.adapterId) ?? ({ adapterId: row.adapterId, label: "Unavailable LoRA" } as ImageLoraOption)), [availableLoraOptions, selectedLoraStack]);
  useEffect(() => {
    if (!selectedImageModelId) return;
    setRecommendationModelSwitchesById((current) => ({ ...current, [selectedImageModelId]: recommendationSwitches.model }));
  }, [recommendationSwitches.model, selectedImageModelId]);
  const activeRecommendationResourceKeys = useMemo(() => new Set([
    ...(selectedImageModelId ? [`model:${selectedImageModelId}`] : []),
    ...selectedLoraStack.map((row) => `lora:${row.adapterId}`),
  ]), [selectedImageModelId, selectedLoraStack]);
  const activeRecommendationPresetRefs = useMemo(() => recommendationPresetRefs.filter((reference) => {
    const resources = recommendationPresetRefResources[reference.presetId];
    return Boolean(resources?.length && resources.some((resource) => activeRecommendationResourceKeys.has(resource)));
  }), [activeRecommendationResourceKeys, recommendationPresetRefResources, recommendationPresetRefs]);
  const unscopedRecommendationPresetRefs = useMemo(() => recommendationPresetRefs.filter((reference) => !recommendationPresetRefResources[reference.presetId]?.length), [recommendationPresetRefResources, recommendationPresetRefs]);
  useEffect(() => {
    const derived = recommendationResourceKeysFromPresetRefs(recommendationPresetRefs, recommendationPresetRefResources);
    if (!Object.keys(derived).length) return;
    setSavedRecommendationResourceKeys((current) => ({ ...current, ...derived }));
  }, [recommendationPresetRefResources, recommendationPresetRefs]);
  useEffect(() => {
    setRecommendationSwitches((current) => initialRecommendationSwitches(recommendationModel, recommendationLoras.map(loraRecommendation), current));
  }, [recommendationLoras, recommendationModel]);
  const updateLoraStack = useCallback((rows: ImageLoraStackEntry[]) => {
    markDraftMutation();
    loraStackEditedRef.current = true;
    generationSettingsDirtyRef.current = true;
    setGenerationSettings((current) => writeImageLoraStack(current, rows));
    setError(undefined);
  }, [markDraftMutation]);
  const preciseReferenceSupported = !ph3Selected && isMeteredNovelAIReferenceSelection(selectedImageModel);
  const imageAttachmentRoleOptions = useMemo<ImageAttachmentRoleOption[]>(() => {
    if (ph3Selected) return [{ value: "reference", label: "Visual / reference", description: "順序付きの画像入力として使用します。" }];
    const options: ImageAttachmentRoleOption[] = [];
    if (selectedImageModel?.structuredCapabilities?.imageToImage) options.push({ value: "image-to-image", label: "Base / img2img", description: "Use as the base image for image-to-image generation." });
    const selectionRecord = selectedImageModel as (ImageModelSelection & Record<string, unknown>) | undefined;
    const declaredRaw = selectionRecord?.supportedAttachmentRoles
      ?? selectionRecord?.inputRoles
      ?? selectionRecord?.supported_attachment_roles
      ?? selectionRecord?.input_roles;
    const declared = declaredImageAttachmentRoles(selectedImageModel);
    const referenceDeclared = declared.some((option) => canonicalImageAttachmentRole(option.value) === "reference");
    // A zero-capacity model (for example NovelAI V5) must not expose a
    // generic reference lane that the API will reject.  When the server has
    // explicitly declared roles, only those roles are offered; legacy
    // responses without a declaration retain the stable reference default.
    const referenceCapacity = selectedImageModel?.maxReferenceAssets;
    const referenceAllowed = referenceCapacity === undefined
      ? declaredRaw === undefined || referenceDeclared
      : referenceCapacity > 0 && (declaredRaw === undefined || referenceDeclared);
    if (referenceAllowed) options.push({ value: "reference", label: selectedImageModel?.genericReferenceRequiresMeteredConfirmation ? "精密参照 · キャラクター＋スタイル" : "Visual / reference", description: "選択したモデルの参照画像として使用します。" });
    if (selectedImageModel?.structuredCapabilities?.vibeTransfer) options.push({ value: "vibe", label: "Style / vibe", description: "Transfer style or visual vibe." });
    const seen = new Set(options.map((option) => option.value));
    declaredImageAttachmentRoles(selectedImageModel).forEach((option) => {
      const value = canonicalImageAttachmentRole(option.value);
      if (seen.has(value)) return;
      seen.add(value);
      options.push({ ...option, value, label: value === option.value ? option.label : imageAttachmentRoleLabel(value) });
    });
    return options;
  }, [ph3Selected, selectedImageModel]);
  const attachmentRoleForAsset = useCallback((assetId: string, fallback?: ImageAttachmentRole): ImageAttachmentRole => {
    const explicit = inputAssetRoles[assetId] ?? inlineRoleByAssetId[assetId];
    if (explicit) return canonicalImageAttachmentRole(explicit);
    if (imageSemantics.imageToImage?.assetId === assetId) return "image-to-image";
    if (imageSemantics.vibes.some((vibe) => vibe.assetId === assetId)) return "vibe";
    return fallback ?? "reference";
  }, [imageSemantics.imageToImage?.assetId, imageSemantics.vibes, inlineRoleByAssetId, inputAssetRoles]);

  const requestImageContextForAsset = async (asset: Pick<LibraryAsset, "assetId" | "checksum">) => {
    const client = canvasApiClient;
    const request = client?.requestImageContext;
    const libraryAsset = readyImageAssets.find((item) => item.assetId === asset.assetId && selectedAssetIds.includes(item.assetId));
    const inlineAsset = inlineAttachments.find((item) => item.assetId === asset.assetId && !item.uploading && !item.error && item.checksum);
    const currentAsset = libraryAsset ?? inlineAsset;
    const checksum = currentAsset?.checksum;
    if (!client || !request || !currentAsset || !checksum || !/^[a-f0-9]{64}$/i.test(checksum) || checksum.toLowerCase() !== asset.checksum.toLowerCase()) return;
    const key = imageContextKey(asset.assetId, checksum);
    const engine = imageContextEngineByAsset[asset.assetId];
    const requestInstruction = imageContextInstruction(engine);
    const previous = imageContextByAssetRef.current[key];
    if (imageContextRequestIsPending(previous, requestInstruction)) return;
    const retryingAmbiguousRequest = previous?.requestStatus === "error" && previous.userInstruction === requestInstruction;
    const licenseAcknowledgedForRequest = retryingAmbiguousRequest
      ? previous?.taggerLicenseAcknowledged === true
      : taggerLicenseAcknowledged;
    setTaggerLicenseAcknowledged(false);
    setTaggerLicensePanelOpen(false);
    const idempotencyKey = previous?.requestStatus === "error" && previous.userInstruction === requestInstruction
      ? previous.idempotencyKey
      : `canvas-image-context-${globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`}`;
    setImageContextByAsset((current) => ({
      ...current,
      [key]: {
        sourceId: asset.assetId,
        checksum,
        userInstruction: requestInstruction,
        taggerLicenseAcknowledged: licenseAcknowledgedForRequest,
        idempotencyKey,
        requestStatus: "requesting",
      },
    }));
    try {
      const result = await request.call(client, {
        sourceType: "asset",
        sourceId: asset.assetId,
        checksum,
        imageContextEngine: engine ?? "auto",
        ...(taggerModelByAsset[asset.assetId] ? { taggerModelId: taggerModelByAsset[asset.assetId] } : {}),
        userInstruction: requestInstruction,
        userOptIn: true,
        taggerLicenseAcknowledged: licenseAcknowledgedForRequest,
        idempotencyKey,
      });
      setImageContextByAsset((current) => {
        const existing = current[key];
        if (!existing || existing.sourceId !== asset.assetId || existing.checksum !== checksum) return current;
        return {
          ...current,
          [key]: {
            ...existing,
            requestStatus: imageContextHasNoRequestedWork(result) ? "error" : "requested",
            result,
            visionJob: undefined,
            visionPollError: undefined,
          },
        };
      });
    } catch {
      setImageContextByAsset((current) => {
        const existing = current[key];
        if (!existing || existing.sourceId !== asset.assetId || existing.checksum !== checksum) return current;
        return { ...current, [key]: { ...existing, requestStatus: "error" } };
      });
    }
  };

  const refreshImageContextJobStatus = async (asset: Pick<LibraryAsset, "assetId" | "checksum">) => {
    const client = mossCaptionApiClient;
    const key = imageContextKey(asset.assetId, asset.checksum);
    const previous = imageContextByAssetRef.current[key];
    const jobId = previous?.result?.vision.status === "queued" ? previous.result.vision.jobId : undefined;
    if (!client || !previous?.visionPollError || !jobId || imageContextStatusRefreshesRef.current.has(key)) return;

    imageContextStatusRefreshesRef.current.add(key);
    setImageContextByAsset((current) => {
      const existing = current[key];
      if (!existing || existing.sourceId !== asset.assetId || existing.checksum.toLowerCase() !== asset.checksum.toLowerCase() || existing.result?.vision.jobId !== jobId) return current;
      return { ...current, [key]: { ...existing, visionStatusRefreshPending: true } };
    });
    try {
      const job = await client.getJob(jobId);
      if (job.jobId !== jobId) throw new Error("Caption status refresh returned a different job.");
      if (!imageContextMountedRef.current) return;
      setImageContextByAsset((current) => {
        const existing = current[key];
        if (!existing || existing.sourceId !== asset.assetId || existing.checksum.toLowerCase() !== asset.checksum.toLowerCase() || existing.result?.vision.jobId !== jobId) return current;
        return { ...current, [key]: { ...existing, visionJob: job, visionPollError: undefined, visionStatusRefreshPending: false } };
      });
    } catch {
      if (!imageContextMountedRef.current) return;
      setImageContextByAsset((current) => {
        const existing = current[key];
        if (!existing || existing.sourceId !== asset.assetId || existing.checksum.toLowerCase() !== asset.checksum.toLowerCase() || existing.result?.vision.jobId !== jobId) return current;
        return { ...current, [key]: { ...existing, visionPollError: "Vision job status could not be confirmed.", visionStatusRefreshPending: false } };
      });
    } finally {
      imageContextStatusRefreshesRef.current.delete(key);
    }
  };

  const applyImageContextCaption = (asset: Pick<LibraryAsset, "assetId" | "checksum">) => {
    const state = imageContextByAsset[imageContextKey(asset.assetId, asset.checksum)];
    const caption = successfulImageContextCaption(state);
    if (!caption) return;
    const next = appendReferenceCaptionToPrompt(positivePrompt, caption);
    if (next === positivePrompt.trim()) {
      setNotice("このキャプションはプロンプトに反映済みです。");
      return;
    }
    if (next.length > IMAGE_GENERATION_PROMPT_MAX_LENGTH) {
      setNotice("キャプションを追加するとPositive Promptの文字数上限を超えます。先にプロンプトを短くしてください。");
      return;
    }
    updatePositivePrompt(next);
    setNotice("成功した汎用MOSS Captionの短い説明をPositive Promptへ反映しました。Generateは実行していません。");
  };

  const toggleImageContextTag = (key: string, family: string, tag: string, checked: boolean) => {
    setImageContextTagSelections((current) => {
      const byFamily = current[key] ?? {};
      const tags = byFamily[family] ?? [];
      const nextTags = checked
        ? (tags.includes(tag) ? tags : [...tags, tag])
        : tags.filter((item) => item !== tag);
      setImageContextTagDrafts((drafts) => ({
        ...drafts,
        [key]: { ...(drafts[key] ?? {}), [family]: nextTags.join(", ") },
      }));
      return { ...current, [key]: { ...byFamily, [family]: nextTags } };
    });
  };

  const applyImageContextTags = (assetId: string, checksum: string) => {
    const key = imageContextKey(assetId, checksum);
    const families = imageContextByAsset[key]?.result?.requestedFamilies ?? [];
    const selected = families.flatMap((family) => {
      const draft = imageContextTagDrafts[key]?.[family]
        ?? (imageContextTagSelections[key]?.[family] ?? []).join(", ");
      return draft.split(",").map((tag) => tag.trim()).filter(Boolean);
    });
    const unique = Array.from(new Set(selected));
    if (!unique.length) return;
    const next = appendReferenceCaptionToPrompt(positivePrompt, unique.join(", "));
    if (next.length > IMAGE_GENERATION_PROMPT_MAX_LENGTH) {
      setNotice("タグ候補を追加するとPositive Promptの文字数上限を超えます。候補を減らしてください。");
      return;
    }
    updatePositivePrompt(next);
    setNotice("選択したCL Tagger候補をPositive Promptへ反映しました。Generateは実行していません。");
  };

  const renderImageContextAction = (assetId: string, checksum: string) => {
    if (!canvasApiClient?.requestImageContext || !/^[a-f0-9]{64}$/i.test(checksum)) return null;
    const key = imageContextKey(assetId, checksum);
    const state = imageContextByAsset[key];
    const caption = successfulImageContextCaption(state);
    const statusId = `image-context-status-${assetId}`;
    const engine = imageContextEngineByAsset[assetId];
    const requestInstruction = imageContextInstruction(engine);
    const retry = imageContextRequestCanRetry(state, requestInstruction);
    const taggerTags = state?.result?.tagger.tags ?? [];
    const requestedFamilies = state?.result?.requestedFamilies ?? [];
    const actionLabel = retry
      ? "再試行"
      : engine === "vision"
        ? "キャプション抽出"
        : engine === "tagger"
          ? "タグ抽出"
          : "タグ・キャプション抽出";
    return <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: ".35rem", minWidth: 0 }}>
      <button type="button" className="text-button tiny" onClick={() => void requestImageContextForAsset({ assetId, checksum })} disabled={imageContextRequestIsPending(state, requestInstruction)} aria-describedby={state ? statusId : undefined}>{actionLabel}</button>
      <label className="form-hint">Taggerモデル <select aria-label="Taggerモデル" value={taggerModelByAsset[assetId] ?? "cl-tagger-v2-v2_01a"} disabled={state?.requestStatus === "requesting" || (state?.result?.vision.status === "queued" && imageContextRequestIsPending(state, requestInstruction))} onChange={(event) => { setTaggerModelByAsset((current) => ({ ...current, [assetId]: event.target.value as "cl-tagger-v2-v2_01a" | "wd-eva02-tagger-2026-canary" })); setImageContextByAsset((current) => { const next = { ...current }; delete next[imageContextKey(assetId, checksum)]; return next; }); setImageContextTagSelections((current) => { const next = { ...current }; delete next[imageContextKey(assetId, checksum)]; return next; }); setImageContextTagDrafts((current) => { const next = { ...current }; delete next[imageContextKey(assetId, checksum)]; return next; }); setTaggerLicenseAcknowledged(false); }}><option value="cl-tagger-v2-v2_01a">CL Tagger v2</option><option value="wd-eva02-tagger-2026-canary">WD EVA02 2026 Canary</option></select></label>
      {(taggerModelByAsset[assetId] ?? "cl-tagger-v2-v2_01a") === "cl-tagger-v2-v2_01a" && <button type="button" className="text-button tiny" aria-expanded={taggerLicensePanelOpen} onClick={() => setTaggerLicensePanelOpen((open) => !open)}>
        CL Tagger v2のlicenseを確認して、この依頼で同意
      </button>}
      {taggerLicensePanelOpen && (taggerModelByAsset[assetId] ?? "cl-tagger-v2-v2_01a") === "cl-tagger-v2-v2_01a" && <div style={{ flexBasis: "100%", minWidth: 0 }}>
        <label className="form-hint" style={{ display: "inline-flex", alignItems: "center", gap: ".25rem", margin: 0, minHeight: "44px", paddingBlock: ".35rem" }}>
          <input type="checkbox" checked={taggerLicenseAcknowledged} onChange={(event) => setTaggerLicenseAcknowledged(event.target.checked)} aria-label="CL Tagger v2 licenseへの同意" />
          <span><a href="https://huggingface.co/cella110n/cl_tagger_v2/blob/main/LICENSE.md" target="_blank" rel="noreferrer">公式license全文</a>を確認し、この依頼で同意</span>
        </label>
      </div>}
      {canvasApiClient?.getAssetTags && <button type="button" className="text-button tiny" onClick={() => { void canvasApiClient.getAssetTags!(assetId).then((result) => { if (result.checksum !== checksum) throw new Error("checksum mismatch"); setSavedAssetTags((current) => ({ ...current, [imageContextKey(assetId, checksum)]: result.tags })); setSavedAssetTagRevisions((current) => ({ ...current, [imageContextKey(assetId, checksum)]: result.revision })); }).catch(() => setNotice("保存済みタグを読み込めません。")); }}>保存タグを表示</button>}
      {savedAssetTags[imageContextKey(assetId, checksum)] && <span className="form-hint">保存タグ: {savedAssetTags[imageContextKey(assetId, checksum)].join(", ")} <button type="button" className="text-button tiny" onClick={() => { if (!navigator.clipboard?.writeText) { setNotice("コピーできません。表示中のタグを選択してコピーしてください。"); return; } void navigator.clipboard.writeText(savedAssetTags[imageContextKey(assetId, checksum)].join(", ")).then(() => setNotice("保存タグをコピーしました。")).catch(() => setNotice("コピーできません。表示中のタグを選択してコピーしてください。")); }}>タグをコピー</button></span>}
      {state && <span id={statusId} className="form-hint" role="status" style={{ margin: 0, overflowWrap: "anywhere" }}>{imageContextStatusText(state, Boolean(mossCaptionApiClient))}</span>}
      {state?.visionPollError && state.result?.vision.status === "queued" && state.result.vision.jobId && mossCaptionApiClient && <button type="button" className="text-button tiny" onClick={() => void refreshImageContextJobStatus({ assetId, checksum })} disabled={state.visionStatusRefreshPending} aria-describedby={statusId}>{state.visionStatusRefreshPending ? "再確認中…" : "Vision状態を再確認"}</button>}
      {caption && <>
        <span className="form-hint" role="note" style={{ margin: 0, overflowWrap: "anywhere" }}>
          <strong>全体caption（選択family別ではありません）:</strong> {caption}
        </span>
        <button type="button" className="text-button tiny" onClick={() => applyImageContextCaption({ assetId, checksum })}>全体captionをプロンプトに反映</button>
      </>}
      {taggerTags.length > 0 && requestedFamilies.length > 0 && <details style={{ flexBasis: "100%", minWidth: 0 }}>
        <summary>CL Tagger候補をfamily別に選択・微調整（{taggerTags.length}件）</summary>
        <p className="form-hint">confidenceとTaggerの語彙groupを保持します。各family欄にconfidence上位24件を表示します。候補を選び、必要なら編集してから反映してください。</p>
        {requestedFamilies.map((family) => {
          const key = imageContextKey(assetId, checksum);
          const familyLabel = IMAGE_CONTEXT_FAMILY_LABELS.find((item) => item.id === family)?.label ?? family;
          const selected = imageContextTagSelections[key]?.[family] ?? [];
          const draft = imageContextTagDrafts[key]?.[family] ?? selected.join(", ");
          return <fieldset key={family} style={{ display: "grid", gap: ".25rem", minWidth: 0, margin: ".4rem 0", border: "1px solid var(--studio-border, #8886)", borderRadius: ".4rem", padding: ".4rem" }}>
            <legend>{familyLabel}</legend>
            <div style={{ display: "flex", flexWrap: "wrap", gap: ".25rem .6rem" }}>
              {taggerTags.slice(0, 24).map((candidate) => <label key={`${family}:${candidate.tag}`} className="form-hint" style={{ display: "inline-flex", alignItems: "center", gap: ".2rem", margin: 0, minHeight: "44px", paddingInline: ".15rem" }}>
                <input type="checkbox" checked={selected.includes(candidate.tag)} onChange={(event) => toggleImageContextTag(key, family, candidate.tag, event.target.checked)} />
                <span>{candidate.tag} ({candidate.confidence.toFixed(2)}){candidate.group ? ` · ${candidate.group}` : ""}</span>
              </label>)}
            </div>
            <label className="form-hint">微調整<input aria-label={`${familyLabel} tag候補を微調整`} value={draft} onChange={(event) => setImageContextTagDrafts((current) => ({ ...current, [key]: { ...(current[key] ?? {}), [family]: event.target.value } }))} /></label>
          </fieldset>;
        })}
        <button type="button" className="text-button tiny" onClick={() => applyImageContextTags(assetId, checksum)}>選択したTagger候補をPositive Promptに反映</button>
        {canvasApiClient?.saveAssetTags && <button type="button" className="text-button tiny" disabled={!savedAssetTagRevisions[key]} title={!savedAssetTagRevisions[key] ? "保存タグを先に表示してください" : undefined} onClick={() => { const tags = Array.from(new Set(requestedFamilies.flatMap((family) => (imageContextTagDrafts[key]?.[family] ?? (imageContextTagSelections[key]?.[family] ?? []).join(", ")).split(",").map((tag) => tag.trim()).filter(Boolean)))); void canvasApiClient.saveAssetTags!(assetId, checksum, tags, savedAssetTagRevisions[key]).then((result) => { setSavedAssetTagRevisions((current) => ({ ...current, [key]: result.revision })); setSavedAssetTags((current) => ({ ...current, [key]: tags })); setNotice("選択したタグをAssetに保存しました。"); }).catch(() => setNotice("タグの保存に失敗しました。")); }}>選択タグをAssetに保存</button>}
      </details>}
    </div>;
  };
  const fixedSlotAssetByRole = useMemo(() => {
    const map = new Map<string, string>();
    if (!fixedRecipe) return map;
    const candidates = Array.from(new Set([...selectedAssetIds, ...inlineAssetIds]));
    for (const assetId of candidates) {
      const role = attachmentRoleForAsset(assetId);
      if (fixedRecipe.inputSlots.some((slot) => slot.role === role) && !map.has(role)) map.set(role, assetId);
    }
    return map;
  }, [attachmentRoleForAsset, fixedRecipe, inlineAssetIds, selectedAssetIds]);
  const missingFixedSlots = useMemo(
    () => (fixedRecipe ? fixedRecipe.inputSlots.filter((slot) => slot.required && !fixedSlotAssetByRole.get(slot.role)) : []),
    [fixedRecipe, fixedSlotAssetByRole],
  );
  const clearFixedSlot = useCallback((role: string) => {
    const assetId = fixedSlotAssetByRole.get(role);
    if (!assetId) return;
    markDraftMutation();
    assetsDirtyRef.current = true;
    setSelectedAssetIds((current) => current.filter((id) => id !== assetId));
    setInputAssetRoles((current) => {
      const next = { ...current };
      delete next[assetId];
      return next;
    });
    setInlineAttachments((current) => {
      const removed = current.filter((attachment) => attachment.assetId === assetId || attachment.role === role);
      removed.forEach((attachment) => revokeInlinePreviewUrl(attachment.previewUrl));
      return current.filter((attachment) => attachment.assetId !== assetId && attachment.role !== role);
    });
    setError(undefined);
  }, [fixedSlotAssetByRole, markDraftMutation]);
  const assignFixedSlot = useCallback((role: string, assetId: string) => {
    if (!fixedRecipe?.inputSlots.some((slot) => slot.role === role)) return;
    for (const [existingRole, existingId] of fixedSlotAssetByRole) {
      if (existingId === assetId && existingRole !== role) {
        setError("The same image cannot fill both fixed recipe slots.");
        return;
      }
    }
    const previous = fixedSlotAssetByRole.get(role);
    markDraftMutation();
    assetsDirtyRef.current = true;
    setSelectedAssetIds((current) => {
      const keep = new Set<string>();
      for (const [slotRole, id] of fixedSlotAssetByRole) {
        if (slotRole === role) continue;
        keep.add(id);
      }
      keep.add(assetId);
      const next = [...keep];
      if (previous && previous !== assetId) {
        // drop previous occupant
      }
      // Preserve unrelated selected assets outside the recipe roles when switching back later.
      for (const id of current) {
        const existingRole = inputAssetRoles[id] ?? inlineRoleByAssetId[id];
        if (!fixedRecipe.inputSlots.some((slot) => slot.role === existingRole) && id !== previous && !next.includes(id)) next.push(id);
      }
      return next;
    });
    setInputAssetRoles((current) => {
      const next = { ...current };
      if (previous && previous !== assetId) delete next[previous];
      for (const [id, value] of Object.entries(next)) {
        if (value === role && id !== assetId) delete next[id];
      }
      next[assetId] = role;
      return next;
    });
    setInlineAttachments((current) => current.map((attachment) => {
      if (attachment.assetId === assetId) return { ...attachment, role };
      if (attachment.role === role && attachment.assetId !== assetId) return { ...attachment, role: undefined };
      return attachment;
    }));
    setPendingFixedSlotRole(undefined);
    setError(undefined);
  }, [fixedRecipe, fixedSlotAssetByRole, inlineRoleByAssetId, inputAssetRoles, markDraftMutation]);
  const swapFixedSlots = useCallback(() => {
    if (!fixedRecipe || fixedRecipe.inputSlots.length < 2) return;
    const primary = fixedRecipe.inputSlots[0];
    const secondary = fixedRecipe.inputSlots[1];
    const primaryId = fixedSlotAssetByRole.get(primary.role);
    const secondaryId = fixedSlotAssetByRole.get(secondary.role);
    if (!primaryId && !secondaryId) return;
    markDraftMutation();
    assetsDirtyRef.current = true;
    setInputAssetRoles((current) => {
      const next = { ...current };
      if (primaryId) next[primaryId] = secondary.role;
      if (secondaryId) next[secondaryId] = primary.role;
      return next;
    });
    setInlineAttachments((current) => current.map((attachment) => {
      if (attachment.assetId === primaryId) return { ...attachment, role: secondary.role };
      if (attachment.assetId === secondaryId) return { ...attachment, role: primary.role };
      return attachment;
    }));
    setError(undefined);
  }, [fixedRecipe, fixedSlotAssetByRole, markDraftMutation]);
  const selectedReferenceAssetIds = useMemo(() => selectedInputAssetIds.filter((assetId) => attachmentRoleForAsset(assetId) === "reference"), [attachmentRoleForAsset, selectedInputAssetIds]);
  const applyAttachmentRole = useCallback((assetId: string, requestedRole: ImageAttachmentRole) => {
    if (!assetId) return;
    markDraftMutation();
    clearFocusIfAssetRemoved(assetId);
    const role = canonicalImageAttachmentRole(requestedRole);
    if (ph3Selected && role === "reference" && restoredMaskAssetIdRef.current === assetId) restoredMaskAssetIdRef.current = undefined;
    const capabilitiesForModel = selectedImageModel?.structuredCapabilities;
    imageSettingsDirtyRef.current = true;
    assetsDirtyRef.current = true;
    if (role === "vibe" && capabilitiesForModel?.vibeTransfer && !imageSemantics.vibes.some((vibe) => vibe.assetId === assetId) && imageSemantics.vibes.length >= capabilitiesForModel.maxVibes) {
      setError(`Choose up to ${capabilitiesForModel.maxVibes} style / vibe images.`);
      return;
    }
    setInputAssetRoles((current) => {
      const next = { ...current, [assetId]: role };
      const currentBase = imageSemantics.imageToImage?.assetId;
      if (role === "image-to-image" && currentBase && currentBase !== assetId) next[currentBase] = "reference";
      return next;
    });
    // Keep inline cards and the role map in sync.  Library assets have no
    // local card state, so their role lives only in inputAssetRoles.
    setInlineAttachments((current) => current.map((attachment) => attachment.assetId === assetId ? { ...attachment, role } : attachment));
      setImageSemantics((current) => {
      const currentBase = current.imageToImage?.assetId;
      const nextVibes = current.vibes.filter((vibe) => vibe.assetId !== assetId);
      if (role === "image-to-image") {
        const previous = currentBase === assetId ? current.imageToImage : undefined;
        return {
          ...current,
          imageToImage: previous ?? { assetId, strength: 0.7, noise: 0 },
          vibes: nextVibes,
        };
      }
      if (role === "inpaint") {
        return {
          ...current,
          imageToImage: currentBase === assetId ? undefined : current.imageToImage,
          inpaint: {
            assetId,
            maskAssetId: current.inpaint?.assetId === assetId ? current.inpaint.maskAssetId : "",
            addOriginalImage: true,
          },
          vibes: nextVibes,
        };
      }
      if (role === "vibe" && capabilitiesForModel?.vibeTransfer) {
        if (current.vibes.some((vibe) => vibe.assetId === assetId)) return current;
        return {
          ...current,
          imageToImage: currentBase === assetId ? undefined : current.imageToImage,
          inpaint: current.inpaint && (current.inpaint.assetId === assetId || current.inpaint.maskAssetId === assetId) ? undefined : current.inpaint,
          vibes: [...nextVibes, { assetId, informationExtracted: 1, strength: 1 }],
        };
      }
      // Generic reference and any future server-declared role do not invent a
      // provider semantic.  Clear an existing structured binding for this
      // asset and let the server validate its declared attachment role.
      return {
        ...current,
        imageToImage: currentBase === assetId ? undefined : current.imageToImage,
        inpaint: current.inpaint && (current.inpaint.assetId === assetId || current.inpaint.maskAssetId === assetId) ? undefined : current.inpaint,
        vibes: nextVibes,
      };
    });
    setError(undefined);
    resetMeteredConfirmation();
  }, [clearFocusIfAssetRemoved, imageSemantics.imageToImage?.assetId, imageSemantics.vibes, markDraftMutation, ph3Selected, resetMeteredConfirmation, selectedImageModel?.structuredCapabilities]);
  useEffect(() => {
    const pending = resolvedPresetSemanticsRef.current;
    if (ph3Selected || !pending || imageSettingsDirtyRef.current || !selectedImageModel?.structuredCapabilities || (requestedImageModelIdRef.current && (catalogReadPending || catalogReadError || !catalogLoaded || !selectedImageModel.available || selectedImageModel.issues.length > 0))) return;
    setImageSemantics(clampImageSemantics(pending, selectedImageModel.structuredCapabilities));
  }, [catalogLoaded, catalogReadError, catalogReadPending, ph3Selected, selectedImageModel, selectedImageModel?.imageModelSelectionId, selectedImageModel?.structuredCapabilities]);
  useEffect(() => {
    // Keep persisted semantics while the catalog is still hydrating. Once a
    // concrete selection is known, clamp only to that server projection.
    if (ph3Selected || !selectedImageModel || !catalogLoaded || (requestedImageModelIdRef.current && (catalogReadPending || catalogReadError || !selectedImageModel.available || selectedImageModel.issues.length > 0))) return;
    setImageSemantics((current) => clampImageSemantics(current, selectedImageModel.structuredCapabilities));
  }, [catalogLoaded, catalogReadError, catalogReadPending, ph3Selected, selectedImageModel, selectedImageModel?.imageModelSelectionId, selectedImageModel?.structuredCapabilities]);
  useEffect(() => {
    // A model switch may clamp a previously selected typed semantic.  Do not
    // leave its UI role behind and accidentally serialize it as an unknown
    // generic attachment role on the next Generate.
    setInputAssetRoles((current) => {
      const next = { ...current };
      let changed = false;
      Object.entries(next).forEach(([assetId, role]) => {
        if (role === "image-to-image" && imageSemantics.imageToImage?.assetId !== assetId) { next[assetId] = "reference"; changed = true; }
        if (role === "vibe" && !imageSemantics.vibes.some((vibe) => vibe.assetId === assetId)) { next[assetId] = "reference"; changed = true; }
      });
      return changed ? next : current;
    });
  }, [imageSemantics.imageToImage?.assetId, imageSemantics.vibes]);
  // Generic Reference Images and structured semantic assets have separate
  // capacities. The picker must never consume slots intended for img2img,
  // inpaint, or Vibe Transfer assets.
  const localDiffusersSelected = selectedImageModel?.transport === "local" && selectedImageModel.executorKind === "remote_image";
  const regionControlsSelected = !ph3Selected && Boolean(selectedImageModel?.structuredCapabilities?.regionLayout || selectedImageModel?.structuredCapabilities?.regionEdit);
  // Comfy/local寸法はmodel controlが正本。NovelAI共通presetでは変更できない。
  const dimensionControlsSelected = ph3Selected || localDiffusersSelected || selectedImageModel?.executorKind === "comfy";
  const selectionSizePresets = dimensionControlsSelected || regionControlsSelected ? [] : capabilities.sizePresets;
  const roleRefMode = String(generationSettings.reference_mode ?? "");
  const roleRefModes = ["anima_role_ref_kv_v2", "anima_role_ref_kv_v3", "anima_role_ref_kv_sdpose"];
  const roleRefActive = roleRefModes.includes(roleRefMode);
  const mossSnapRefSelected = selectedImageModel?.controls?.some((control) => control.id === "moss_ref_fidelity") === true;
  const canUseRegisteredCharacterReference = roleRefActive || mossSnapRefSelected;
  const roleRefOptions = selectedImageModel?.controls?.find((control) => control.id === "reference_mode")?.options ?? [];
  const roleRefCatalog = roleRefOptions.some((option) => roleRefModes.includes(option.value));
  const catalogReferenceLimit = ph3Selected ? Math.min(8, selectedImageModel?.maxReferenceAssets ?? 8) : selectedImageModel?.maxReferenceAssets
    ?? (selectedImageModel?.maxInputAssets !== undefined
      ? Math.max(0, Math.min(IMAGE_GENERATION_MAX_GENERIC_REFERENCES, selectedImageModel.maxInputAssets))
      : catalogLoaded ? 0 : IMAGE_GENERATION_MAX_GENERIC_REFERENCES);
  const maxReferenceAssets = roleRefCatalog && roleRefMode !== "anima_snapref_v2s" ? Math.min(catalogReferenceLimit, roleRefMode === "anima_role_ref_kv_v3" || roleRefMode === "anima_role_ref_kv_sdpose" ? 2 : 1) : catalogReferenceLimit;
  const characterDetailScope = JSON.stringify([referenceScopeKey, projectArtifactKey]);
  const characterRevisionKey = commandDraft.directives.filter((item) => item.roleId === "character").map((item) => `${item.component.componentId}:${item.component.componentRevisionId}`).join("|");
  const [characterReferenceDetails, setCharacterReferenceDetails] = useState<Record<string, { status: "loading" | "ready" | "unavailable"; revision?: PromptComponent["latestRevision"] }>>({});
  useEffect(() => {
    let current = true;
    const directives = commandDraftRef.current.directives.filter((item) => item.roleId === "character");
    if (!canUseRegisteredCharacterReference || !variationProgramApiClient || !directives.length) { setCharacterReferenceDetails({}); return () => { current = false; }; }
    const entries = directives.map((item) => ({ componentId: item.component.componentId, revisionId: item.component.componentRevisionId, key: `${characterDetailScope}:${item.component.componentId}:${item.component.componentRevisionId}` }));
    setCharacterReferenceDetails(Object.fromEntries(entries.map((entry) => [entry.key, { status: "loading" as const }])));
    void Promise.all(entries.map(async (entry) => {
      try {
        const component = await variationProgramApiClient.getComponent(entry.componentId);
        const revision = component.componentId === entry.componentId ? component.revisions?.find((item) => item.componentRevisionId === entry.revisionId) ?? (component.latestRevisionId === entry.revisionId ? component.latestRevision : undefined) : undefined;
        return [entry.key, revision ? { status: "ready" as const, revision } : { status: "unavailable" as const }] as const;
      } catch { return [entry.key, { status: "unavailable" as const }] as const; }
    })).then((results) => { if (current) setCharacterReferenceDetails(Object.fromEntries(results)); });
    return () => { current = false; };
  }, [canUseRegisteredCharacterReference, characterRevisionKey, variationProgramApiClient, characterDetailScope]);
  const maxInputAssets = ph3Selected ? Math.min(8, selectedImageModel?.maxInputAssets ?? 8) : selectedImageModel?.maxInputAssets !== undefined
    ? Math.max(0, Math.min(18, selectedImageModel.maxInputAssets))
    : Math.max(0, Math.min(18, Number.isFinite(capabilities.maxInputAssets) ? capabilities.maxInputAssets : 18));
  const [inspectedInpaintOutput, setInspectedInpaintOutput] = useState<CreationArtifactOutput>();
  const selectedInpaintOutput = explicitPreviewOutput ?? activeCreationArtifact?.latestOutput;
  useEffect(() => {
    let current = true;
    setInspectedInpaintOutput(undefined);
    const output = selectedInpaintOutput;
    if (imageToolsApiClient && output?.media === "image" && output.status === "succeeded" && output.outputVersionId && output.assetId && output.runId && output.assetRoute === `/api/v1/assets/${output.assetId}/content` && /^[a-f0-9]{64}$/i.test(output.checksum ?? "") && !isServerAuthoritativeReadyImageOutput(output)) {
      void imageToolsApiClient.inspect({ sourceType: "output_version", sourceId: output.outputVersionId }).then(metadata => {
        const resolved = { ...output, width: Number(metadata.metadata.width), height: Number(metadata.metadata.height) };
        if (current && metadata.assetId === output.assetId && metadata.checksum === output.checksum && isServerAuthoritativeReadyImageOutput(resolved)) setInspectedInpaintOutput(resolved);
      }).catch(() => { /* 検証不能な選択は生成gateで拒否する。 */ });
    }
    return () => { current = false; };
  }, [selectedInpaintOutput, imageToolsApiClient]);
  const restoredFocusSourceIdentity = `${projectArtifactKey ?? ""}:${sourceRunIdForSnapshot(repairSequenceSnapshot) ?? ""}:${repairSequenceSnapshot?.sourceOutputVersionId ?? ""}:${repairSequenceSnapshot?.sourceAssetId ?? ""}:${repairSequenceSnapshot?.sourceChecksum ?? ""}`;
  useEffect(() => {
    let active = true;
    setRestoredFocusSourceOutput(undefined);
    setRestoredFocusSourceError(undefined);
    const snapshot = repairSequenceSnapshotRef.current;
    const sourceRunId = sourceRunIdForSnapshot(snapshot);
    const sourceOutputVersionId = snapshot?.sourceOutputVersionId;
    const sourceAssetId = snapshot?.sourceAssetId;
    const sourceChecksum = snapshot?.sourceChecksum;
    const requestArtifactKey = projectArtifactKey;
    const requestSourceIdentity = restoredFocusSourceIdentity;
    const currentSourceIdentity = () => {
      const current = repairSequenceSnapshotRef.current;
      return `${projectArtifactKeyRef.current ?? ""}:${sourceRunIdForSnapshot(current) ?? ""}:${current?.sourceOutputVersionId ?? ""}:${current?.sourceAssetId ?? ""}:${current?.sourceChecksum ?? ""}`;
    };
    const isCurrentRequest = () => active
      && projectArtifactKeyRef.current === requestArtifactKey
      && currentSourceIdentity() === requestSourceIdentity;
    if (activeCreationArtifact && hydratedProjectRepairSequenceKey !== projectArtifactKey) return () => { active = false; };
    const latestOutput = activeCreationArtifact?.latestOutput;
    const hasPersistedFocusSourceFields = Boolean(sourceOutputVersionId && sourceAssetId && sourceChecksum);
    const hasPersistedFocusSource = Boolean(sourceRunId && hasPersistedFocusSourceFields);
    const latestMatchesPersistedSource = Boolean(latestOutput
      && latestOutput.status === "succeeded"
      && sourceRunId
      && latestOutput.runId === sourceRunId
      && latestOutput.outputVersionId === sourceOutputVersionId
      && latestOutput.assetId === sourceAssetId
      && latestOutput.checksum === sourceChecksum
      && latestOutput.assetRoute === `/api/v1/assets/${sourceAssetId}/content`);
    const persistedSourceIdentity: OutputLineageIdentity | undefined = hasPersistedFocusSource
      ? {
        runId: sourceRunId,
        outputVersionId: sourceOutputVersionId,
        assetId: sourceAssetId,
        checksum: sourceChecksum,
      }
      : undefined;
    repairSequenceRestoredLatestOutputKeyRef.current = hasPersistedFocusSource && latestOutput && !latestMatchesPersistedSource
      ? restoredLatestOutputKey(requestArtifactKey, persistedSourceIdentity, latestOutput)
      : undefined;
    if (hasPersistedFocusSourceFields && !sourceRunId) {
      if (focusPlan || repairSequenceEnabled || pendingFocusComposite) cancelRepairSequenceRef.current?.();
      if (isCurrentRequest()) setRestoredFocusSourceError("The saved Focus source Run could not be verified after reload. Select the original image again before generating.");
      return () => { active = false; };
    }
    if (hasPersistedFocusSource && explicitPreviewOutput && !latestMatchesPersistedSource) {
      if (focusPlan || repairSequenceEnabled || pendingFocusComposite) cancelRepairSequenceRef.current?.();
      return () => { active = false; };
    }
    if (latestMatchesPersistedSource || !sourceRunId || !sourceOutputVersionId || !sourceAssetId || !sourceChecksum || !apiClient.getGeneration || !imageToolsApiClient?.inspect) return () => { active = false; };
    if (!isCurrentRequest()) return () => { active = false; };
    void apiClient.getGeneration(sourceRunId).then(async (job) => {
      if (!isCurrentRequest()) return;
      if (job.status !== "succeeded" || job.id !== sourceRunId || job.outputVersionId !== sourceOutputVersionId || job.assetId !== sourceAssetId || job.output?.assetRoute !== `/api/v1/assets/${sourceAssetId}/content`) {
        if (isCurrentRequest()) setRestoredFocusSourceError("The saved Focus source could not be verified after reload. Select the original image again before generating.");
        return;
      }
      const metadata = await imageToolsApiClient.inspect!({ sourceType: "output_version", sourceId: sourceOutputVersionId });
      if (!isCurrentRequest()) return;
      if (metadata.assetId !== sourceAssetId || metadata.checksum !== sourceChecksum) {
        if (isCurrentRequest()) setRestoredFocusSourceError("The saved Focus source could not be verified after reload. Select the original image again before generating.");
        return;
      }
      const width = Number(metadata.metadata.width);
      const height = Number(metadata.metadata.height);
      if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
        if (isCurrentRequest()) setRestoredFocusSourceError("The saved Focus source could not be verified after reload. Select the original image again before generating.");
        return;
      }
      if (!isCurrentRequest()) return;
      setRestoredFocusSourceOutput({
        runId: job.id,
        outputVersionId: sourceOutputVersionId,
        assetId: sourceAssetId,
        checksum: sourceChecksum,
        media: "image",
        status: "succeeded",
        assetRoute: `/api/v1/assets/${sourceAssetId}/content`,
        width,
        height,
        createdAt: job.createdAt,
        updatedAt: job.createdAt,
        label: job.output?.label,
      });
    }).catch(() => { if (isCurrentRequest()) setRestoredFocusSourceError("The saved Focus source could not be verified after reload. Select the original image again before generating."); });
    return () => { active = false; };
    // The attestation request is keyed by the active artifact/source identity;
    // Focus state transitions must not restart it mid-flight.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeCreationArtifact, activeCreationArtifact?.latestOutput, apiClient, explicitPreviewOutput, hydratedProjectArtifactKey, hydratedProjectRepairSequenceKey, imageToolsApiClient, projectArtifactKey, restoredFocusSourceIdentity]);
  const serverAuthoritativeReadyOutput = useMemo(
    () => {
      const pinnedRepairSource = focusPlan && repairSequenceSourceBoundaryRef.current === projectArtifactKey
        ? repairSequenceSourceOutputRef.current
        : undefined;
      const restoredSource = focusPlan
        && isServerAuthoritativeReadyImageOutput(restoredFocusSourceOutput)
        && restoredFocusSourceOutput.outputVersionId === focusPlan.sourceId
        && restoredFocusSourceOutput.assetId === focusPlan.sourceAssetId
        && restoredFocusSourceOutput.checksum === focusPlan.sourceChecksum
        ? restoredFocusSourceOutput
        : undefined;
      const persistedSource = repairSequenceSnapshotRef.current;
      const latestOutput = activeCreationArtifact?.latestOutput;
      const persistedSourceRunId = sourceRunIdForSnapshot(persistedSource);
      const latestMatchesPersistedSource = Boolean(latestOutput
        && latestOutput.status === "succeeded"
        && persistedSource
        && persistedSourceRunId
        && latestOutput.runId === persistedSourceRunId
        && latestOutput.outputVersionId === persistedSource.sourceOutputVersionId
        && latestOutput.assetId === persistedSource.sourceAssetId
        && latestOutput.checksum === persistedSource.sourceChecksum
        && latestOutput.assetRoute === `/api/v1/assets/${latestOutput.assetId}/content`);
      const latestAllowedDuringRestore = !persistedSource?.sourceOutputVersionId || !persistedSource.sourceAssetId || !persistedSource.sourceChecksum
        ? true
        : Boolean(persistedSourceRunId && (!latestOutput || latestMatchesPersistedSource));
      const output = pinnedRepairSource ?? explicitPreviewOutput ?? restoredSource ?? (latestAllowedDuringRestore ? latestOutput : undefined);
      if (isServerAuthoritativeReadyImageOutput(output)) return output;
      if (sameImmutableOutput(inspectedInpaintOutput, output) && isServerAuthoritativeReadyImageOutput(inspectedInpaintOutput)) return inspectedInpaintOutput;
      const frame = videoFramePreview(activeCreationArtifact, assets);
      return frame && (!explicitPreviewOutput || explicitPreviewOutput.assetId === frame.assetId && explicitPreviewOutput.checksum === frame.checksum) && isVerifiedVideoFrameReadyImageOutput(frame) ? frame : undefined;
    },
    [activeCreationArtifact, assets, explicitPreviewOutput, focusPlan, inspectedInpaintOutput, projectArtifactKey, restoredFocusSourceOutput],
  );
  const serverAuthoritativeReadyOutputRef = useRef<typeof serverAuthoritativeReadyOutput>();
  serverAuthoritativeReadyOutputRef.current = serverAuthoritativeReadyOutput;
  useEffect(() => {
    if (!activeCreationArtifact || hydratedProjectRepairSequenceKey !== projectArtifactKey) return;
    const focus = persistedFocusContinuationIdentity(activeCreationArtifact.settings);
    const source = serverAuthoritativeReadyOutput;
    const persistedSourceRunId = sourceRunIdForSnapshot(repairSequenceSnapshotRef.current);
    if (!focus || !source || source.outputVersionId !== focus.sourceOutputVersionId || source.assetId !== focus.sourceAssetId || source.checksum !== focus.sourceChecksum || (persistedSourceRunId && source.runId !== persistedSourceRunId)) return;
    restoredFocusSourceReadyKeyRef.current = `${projectArtifactKey}:${focus.sourceOutputVersionId}:${focus.sourceAssetId}:${focus.sourceChecksum}`;
  }, [activeCreationArtifact, hydratedProjectRepairSequenceKey, projectArtifactKey, serverAuthoritativeReadyOutput]);
  useEffect(() => {
    if (!focusPlan || repairSequenceSourceBoundaryRef.current === projectArtifactKey && repairSequenceSourceOutputRef.current) return;
    const source = restoredFocusSourceOutput ?? serverAuthoritativeReadyOutput;
    const persistedSourceRunId = sourceRunIdForSnapshot(repairSequenceSnapshotRef.current);
    if (!isServerAuthoritativeReadyImageOutput(source) || focusPlan.sourceType !== "output_version" || source.outputVersionId !== focusPlan.sourceId || source.assetId !== focusPlan.sourceAssetId || source.checksum !== focusPlan.sourceChecksum || (persistedSourceRunId && source.runId !== persistedSourceRunId)) return;
    repairSequenceSourceOutputRef.current = source;
    repairSequenceSourceBoundaryRef.current = projectArtifactKey;
  }, [focusPlan, projectArtifactKey, restoredFocusSourceOutput, serverAuthoritativeReadyOutput]);
  useEffect(() => {
    const pinned = repairSequenceSourceOutputRef.current;
    const snapshot = repairSequenceSnapshotRef.current;
    const hasLiveFocusSequence = Boolean(focusPlan
      || repairSequenceEnabled
      || pendingFocusComposite);
    if (!hasLiveFocusSequence) {
      repairSequenceGuardCancellationKeyRef.current = undefined;
      return;
    }
    const persistedSource = snapshot
      ? {
        runId: sourceRunIdForSnapshot(snapshot),
        outputVersionId: snapshot.sourceOutputVersionId,
        assetId: snapshot.sourceAssetId,
        checksum: snapshot.sourceChecksum,
      }
      : undefined;
    const source = pinned && repairSequenceSourceBoundaryRef.current === projectArtifactKey ? pinned : persistedSource;
    if (!source) return;
    const preview = explicitPreviewOutput;
    const latest = activeCreationArtifact?.latestOutput;
    const activeJobIdentity = activeGenerationJob
      ? { runId: activeGenerationJob.id, outputVersionId: activeGenerationJob.outputVersionId, assetId: activeGenerationJob.assetId }
      : undefined;
    const guardCancellationKey = [
      projectArtifactKey ?? "",
      source.runId ?? "", source.outputVersionId ?? "", source.assetId ?? "", source.checksum ?? "",
      latest?.runId ?? "", latest?.outputVersionId ?? "", latest?.assetId ?? "", latest?.checksum ?? "",
      preview?.runId ?? "", preview?.outputVersionId ?? "", preview?.assetId ?? "", preview?.checksum ?? "",
      activeJobIdentity?.runId ?? "", activeJobIdentity?.outputVersionId ?? "", activeJobIdentity?.assetId ?? "",
    ].join(":");
    const cancelForGuard = () => {
      if (repairSequenceGuardCancellationKeyRef.current === guardCancellationKey) return;
      repairSequenceGuardCancellationKeyRef.current = guardCancellationKey;
      repairSequenceGuardCancelRef.current?.();
    };
    const hasLineageContradiction = [
      [source, latest],
      [source, preview],
      [source, activeJobIdentity],
      [pinned, persistedSource],
      [activeJobIdentity, latest],
      [activeJobIdentity, preview],
    ].some(([left, right]) => contradictsOutputLineage(left, right));
    if (hasLineageContradiction) {
      cancelForGuard();
      return;
    }
    if (preview && (!isServerAuthoritativeReadyImageOutput(preview)
      || preview.outputVersionId !== source.outputVersionId
      || preview.assetId !== source.assetId
      || preview.checksum !== source.checksum)) {
      cancelForGuard();
      return;
    }
    if (!latest || (latest.outputVersionId === source.outputVersionId && latest.assetId === source.assetId && latest.checksum === source.checksum)) return;
    const runIds = repairSequenceRunIdsRef.current;
    const ownedRunIds = new Set([
      ...repairSequenceSessionRunIdsRef.current,
      runIds.focusRunId,
      runIds.focusCompositeRunId,
      runIds.bodyRepairRunId,
    ].filter((id): id is string => Boolean(id)));
    const ownedOutputVersionIds = new Set([snapshot?.focusOutputVersionId, snapshot?.resultOutputVersionId, activeGenerationJob?.outputVersionId].filter((id): id is string => Boolean(id)));
    const snapshotIdentityMismatch = Boolean(latest.runId && latest.outputVersionId && [
      [snapshot?.focusCompositeRunId, snapshot?.focusOutputVersionId],
      [snapshot?.bodyRepairRunId, snapshot?.resultOutputVersionId],
    ].some(([runId, outputVersionId]) => (
      runId && outputVersionId
      && ((runId === latest.runId && outputVersionId !== latest.outputVersionId)
        || (outputVersionId === latest.outputVersionId && runId !== latest.runId))
    )));
    if (snapshotIdentityMismatch) {
      cancelForGuard();
      return;
    }
    if ((latest.runId && ownedRunIds.has(latest.runId)) || (latest.outputVersionId && ownedOutputVersionIds.has(latest.outputVersionId))) return;
    if (restoredLatestOutputKey(projectArtifactKey, source, latest) === repairSequenceRestoredLatestOutputKeyRef.current) return;
    cancelForGuard();
  }, [activeCreationArtifact?.latestOutput, activeGenerationJob, explicitPreviewOutput, focusPlan, pendingFocusComposite, projectArtifactKey, repairSequenceEnabled, repairSequenceSnapshot, serverAuthoritativeReadyOutput]);
  const publishRepairSequenceSnapshot = useCallback((snapshot: RepairSequenceSnapshot | undefined) => {
    const previous = repairSequenceSnapshotRef.current;
    const sameSource = Boolean(snapshot && previous
      && snapshot.sourceOutputVersionId === previous.sourceOutputVersionId
      && snapshot.sourceAssetId === previous.sourceAssetId
      && snapshot.sourceChecksum === previous.sourceChecksum);
    const preservedSourceRunId = snapshot && !snapshot.sourceRunId && sameSource
      ? sourceRunIdForSnapshot(previous)
      : undefined;
    const next = snapshot && preservedSourceRunId
      ? { ...snapshot, sourceRunId: preservedSourceRunId }
      : snapshot;
    repairSequenceSnapshotRef.current = next;
    setLocalRepairSequenceSnapshot(next);
    onRepairSequenceSnapshotChange?.(next);
  }, [onRepairSequenceSnapshotChange]);
  const createRepairSequenceSnapshot = useCallback((status: RepairSequenceSnapshot["status"], planOverride?: FocusInpaintPreparation & { feather: number; maskExpand: number; maskChecksum?: string }, focusRunId?: string, focusCompositeRunId?: string, focusOutputVersionId?: string): RepairSequenceSnapshot | undefined => {
    const source = serverAuthoritativeReadyOutputRef.current;
    const plan = planOverride ?? focusPlan;
    if (!source || !source.outputVersionId || !source.assetId || !source.checksum || !plan?.maskAssetId || !plan.maskChecksum) return undefined;
    return {
      schemaVersion: "1.0",
      status,
      sourceOutputVersionId: source.outputVersionId,
      sourceRunId: source.runId,
      sourceAssetId: source.assetId,
      sourceChecksum: source.checksum,
      maskAssetId: plan.maskAssetId,
      maskChecksum: plan.maskChecksum,
      ...(focusRunId ? { focusRunId } : {}),
      ...(focusCompositeRunId ? { focusCompositeRunId } : {}),
      ...(focusOutputVersionId ? { focusOutputVersionId } : {}),
    };
  }, [focusPlan]);
  useEffect(() => {
    const source = serverAuthoritativeReadyOutput;
    const maskAssetId = focusPlan?.maskAssetId;
    const key = source && maskAssetId ? `${source.outputVersionId}:${maskAssetId}` : "";
    if (!key) {
      if (repairSequenceSourceKeyRef.current) {
        repairSequenceAbortRef.current?.abort();
        repairSequenceCancellationEpochRef.current += 1;
        repairSequenceResumeOwnerRef.current += 1;
        repairSequenceResumeBusyRef.current = false;
        setRepairSequenceResumeBusy(false);
        repairSequenceRunIdsRef.current = {};
        repairSequenceSessionRunIdsRef.current.clear();
        repairSequenceLateCompositeRunIdsRef.current.clear();
        repairSequenceSourceKeyRef.current = undefined;
        repairSequenceRestoredLatestOutputKeyRef.current = undefined;
      }
      return;
    }
    if (repairSequenceSourceKeyRef.current !== key) {
      repairSequenceAbortRef.current?.abort();
      repairSequenceCancellationEpochRef.current += 1;
      repairSequenceResumeOwnerRef.current += 1;
      repairSequenceResumeBusyRef.current = false;
      setRepairSequenceResumeBusy(false);
      repairSequenceRunIdsRef.current = {};
      repairSequenceSessionRunIdsRef.current.clear();
      repairSequenceLateCompositeRunIdsRef.current.clear();
      repairSequenceSourceKeyRef.current = key;
      if (!externalRepairSequenceSnapshot && !localRepairSequenceSnapshot) repairSequenceIdempotencyRef.current = createRepairSequenceIdempotencyKey();
      else if (!repairSequenceIdempotencyRef.current) repairSequenceIdempotencyRef.current = createRepairSequenceIdempotencyKey();
      repairSequenceStartedKeyRef.current = undefined;
      setRepairSequenceError(undefined);
      if (!externalRepairSequenceSnapshot && !localRepairSequenceSnapshot) publishRepairSequenceSnapshot(undefined);
    }
  }, [externalRepairSequenceSnapshot, focusPlan?.maskAssetId, localRepairSequenceSnapshot, publishRepairSequenceSnapshot, serverAuthoritativeReadyOutput]);
  const inpaintBindingIdentity = `${projectArtifactKey}:${selectedImageModelId}:${serverAuthoritativeReadyOutput?.outputVersionId}:${serverAuthoritativeReadyOutput?.runId}:${serverAuthoritativeReadyOutput?.assetId}:${serverAuthoritativeReadyOutput?.checksum}`;
  const inpaintBindingIdentityRef = useRef(inpaintBindingIdentity);
  inpaintBindingIdentityRef.current = inpaintBindingIdentity;
  const restoredFocusInputAssetIds = useMemo(() => focusPlan
    && imageSemantics.inpaint?.assetId === focusPlan.cropAsset.assetId
    && imageSemantics.inpaint.maskAssetId === focusPlan.cropMaskAsset.assetId
    ? [focusPlan.cropAsset.assetId, focusPlan.cropMaskAsset.assetId]
    : [], [focusPlan, imageSemantics.inpaint?.assetId, imageSemantics.inpaint?.maskAssetId]);
  const readyInputAssetIds = useMemo(() => new Set([
    ...readyImageAssets.map((asset) => asset.assetId),
    ...inlineAttachments.filter((attachment) => Boolean(attachment.assetId && !attachment.uploading && !attachment.error)).map((attachment) => attachment.assetId as string),
    // The latest successful Project output is a server-authoritative source
    // even when its backing Asset has not been hydrated into Library yet.
    ...(serverAuthoritativeReadyOutput ? [serverAuthoritativeReadyOutput.assetId] : []),
    // Saved Creation settings are editable draft metadata. Only the exact
    // checksum-bound Focus crop identities are admitted here; backend source
    // and checksum validation remains authoritative before a Run is accepted.
    ...restoredFocusInputAssetIds,
  ]), [inlineAttachments, readyImageAssets, restoredFocusInputAssetIds, serverAuthoritativeReadyOutput]);
  const semanticAssetIds = useMemo(() => {
    const ids: string[] = [];
    const add = (id: string | undefined) => { if (id && !ids.includes(id)) ids.push(id); };
    add(imageSemantics.imageToImage?.assetId);
    add(imageSemantics.inpaint?.assetId);
    add(imageSemantics.inpaint?.maskAssetId);
    imageSemantics.vibes.forEach((vibe) => add(vibe.assetId));
    imageSemantics.regionPlan?.regions.forEach((region) => add(region.sourceAssetId));
    return ids;
  }, [imageSemantics]);
  // ``input_asset_ids`` is the generic attachment lane.  Typed semantic
  // assets (Base/img2img, Inpaint, Vibe) are sent only through
  // ``imageSemantics``; the server derives their total input capacity from
  // that field.  Any non-semantic role declared by the live catalog remains
  // in the generic lane and is preserved in attachmentRoles.
  const selectedGenericInputAssetIds = useMemo(() => ph3Selected ? selectedInputAssetIds : selectedInputAssetIds.filter((assetId) => !semanticAssetIds.includes(assetId)), [ph3Selected, selectedInputAssetIds, semanticAssetIds]);
  // Native Qwen edit mode follows the first reference: the server decides the
  // output size from the actual reference bytes, so the draft width/height
  // stay untouched and their controls are disabled until the last reference
  // is removed.
  const qwenComfy21EditMode = Boolean(qwenComfy21Selected
    && (selectedGenericInputAssetIds.length > 0
      || inlineAttachments.some((attachment) => attachment.role !== "analysis")));
  // Track manual CFG edits per selection so switching operation never replaces them.
  const qwenCfgEditedRef = useRef<Record<string, boolean>>({});
  const qwenCfgInitializedRef = useRef<Record<string, boolean>>({});
  useEffect(() => {
    qwenCfgEditedRef.current = {};
    qwenCfgInitializedRef.current = {};
  }, [projectScopeKey]);
  useEffect(() => {
    if (!qwenComfy21Selected || !selectedImageModel) return;
    const id = selectedImageModel.imageModelSelectionId;
    if (qwenCfgEditedRef.current[id]) return;
    const defaultCfg = selectedImageModel.defaults.cfg;
    const editCfg = selectedImageModel.operationDefaults?.image_edit?.cfg;
    const cfg = qwenComfy21EditMode ? editCfg : defaultCfg;
    if (typeof cfg !== "number") return;
    setGenerationSettings((current) => {
      if (!qwenCfgInitializedRef.current[id]) {
        qwenCfgInitializedRef.current[id] = true;
        // A restored draft with a non-default CFG is already user-owned.
        if (typeof current.cfg === "number" && current.cfg !== defaultCfg && current.cfg !== editCfg) {
          qwenCfgEditedRef.current[id] = true;
          return current;
        }
      }
      return current.cfg === cfg ? current : { ...current, cfg };
    });
  }, [projectScopeKey, qwenComfy21Selected, qwenComfy21EditMode, selectedImageModel]);
  const previousPreciseAssetIds = useRef<string[]>([]);
  useEffect(() => {
    const removed = previousPreciseAssetIds.current.filter((id) => !selectedGenericInputAssetIds.includes(id));
    previousPreciseAssetIds.current = selectedGenericInputAssetIds;
    if (removed.length) setImageSemantics((current) => current.preciseReferences?.some((item) => removed.includes(item.assetId))
      ? { ...current, preciseReferences: current.preciseReferences.filter((item) => !removed.includes(item.assetId)) } : current);
  }, [selectedGenericInputAssetIds]);
  const referenceNumberByAssetId = useMemo(() => new Map(selectedGenericInputAssetIds.map((assetId, index) => [assetId, index + 1] as const)), [selectedGenericInputAssetIds]);
  const allInputAssetIds = useMemo(() => ph3Selected ? selectedInputAssetIds : Array.from(new Set([...selectedInputAssetIds, ...semanticAssetIds])), [ph3Selected, selectedInputAssetIds, semanticAssetIds]);
  const semanticInputsReady = useMemo(() => {
    if (imageSemantics.characters.some((character) => !character.prompt.trim())) return false;
    if (imageSemantics.imageToImage && !readyInputAssetIds.has(imageSemantics.imageToImage.assetId)) return false;
    if (imageSemantics.inpaint) {
      // Inpaint source identity is the current Project output, not merely a
      // Library asset with a matching opaque ID.  This keeps stale,
      // dimensionless, or partially projected outputs out of the final gate.
      const focusCrop = focusPlan && imageSemantics.inpaint.assetId === focusPlan.cropAsset.assetId && imageSemantics.inpaint.maskAssetId === focusPlan.cropMaskAsset.assetId;
      if (!serverAuthoritativeReadyOutput) return false;
      if (focusCrop) {
        // Focus Inpaint: the crop was derived server-side from this exact output.
        if (focusPlan.sourceAssetId !== serverAuthoritativeReadyOutput.assetId) return false;
      } else if (imageSemantics.inpaint.assetId !== serverAuthoritativeReadyOutput.assetId) return false;
      if (!readyInputAssetIds.has(imageSemantics.inpaint.assetId) || !readyInputAssetIds.has(imageSemantics.inpaint.maskAssetId)) return false;
      if (imageSemantics.inpaint.assetId === imageSemantics.inpaint.maskAssetId) return false;
    }
    const vibeIds = imageSemantics.vibes.map((vibe) => vibe.assetId);
    return vibeIds.every((assetId) => readyInputAssetIds.has(assetId)) && new Set(vibeIds).size === vibeIds.length;
  }, [focusPlan, imageSemantics, readyInputAssetIds, serverAuthoritativeReadyOutput]);
  const requestedImageModelId = requestedImageModelIdRef.current;
  const requestedCatalogSelection = requestedImageModelId
    ? catalog.selections.find((item) => item.imageModelSelectionId === requestedImageModelId)
    : undefined;
  const catalogSelectionNeedsRecovery = Boolean(requestedImageModelId && (
    !catalogLoaded
    || catalogReadPending
    || catalogReadError
    || (catalogLoaded && (!requestedCatalogSelection || !requestedCatalogSelection.available || requestedCatalogSelection.issues.length > 0))
  ));
  // 読取の復旧中に欠けたLoRAを削除せず、再確認か明示的な解除を待つ。
  // 明示モデル切替は既存の一回限りの正規化を使う。
  const explicitModelTransition = explicitImageModelTransitionRef.current;
  const loraSelectionRequired = selectedImageModel?.loraSelectionRequired === true;
  const loraSelectionMissing = loraSelectionRequired && selectedLoraStack.length === 0;
  const catalogLoraNeedsRecovery = !usesFixedRecipe && catalogLoaded && Boolean(selectedImageModel?.available)
    && explicitModelTransition?.toId !== selectedImageModel?.imageModelSelectionId
    && (selectedLoraStack.length > maxLoras || selectedLoraStack.some((row) => row.enabled !== false && !availableLoraOptions.some((option) => option.adapterId === row.adapterId)));
  const catalogRecoveryMessage = requestedImageModelId && catalogReadPending
    ? "画像モデルカタログを確認しています。下書きは保持しています。"
    : requestedImageModelId && catalogReadError
    ? "画像モデルカタログを確認できません。下書きは保持しています。"
    : requestedImageModelId && catalogLoaded && (!requestedCatalogSelection || !requestedCatalogSelection.available || requestedCatalogSelection.issues.length > 0)
      ? "保存した画像モデルを確認できません。下書きは保持しています。"
      : catalogLoraNeedsRecovery
        ? "選択したLoRAを確認できません。下書きは保持しています。"
        : undefined;
  const preserveRequestedModelState = catalogLoraNeedsRecovery || Boolean(requestedImageModelId && (catalogSelectionNeedsRecovery || !selectedImageModel?.available || selectedImageModel.issues.length > 0));
  const selectedImageModelIssues: ImageAvailabilityIssue[] = selectedImageModel?.issues ?? (catalog.issues.length ? catalog.issues : []);
  const selectedImageModelReady = catalogSelectionNeedsRecovery || catalogLoraNeedsRecovery
    ? false
    : !catalogLoaded && selections.length === 0
    ? capabilityReady
    : Boolean(selectedImageModel?.available) && selectedImageModelIssues.length === 0;
  const browserTransportSelected = selectedImageModel?.transport === "browser";
  const negativePromptSupported = !ph3Selected && !browserTransportSelected && (!regionControlsSelected || Boolean(selectedImageModel?.controls.some((control) => control.id === "negative_prompt")));
  const seedSupported = !browserTransportSelected && (!regionControlsSelected || Boolean(selectedImageModel?.controls.some((control) => control.id === "seed")));
  const effectiveNegativePrompt = negativePromptSupported ? negativePrompt.trim() : "";
  const retiredReferenceSelected = hasRetiredImageReference(generationSettings);
  const modelReady = (ph3Selected || !retiredReferenceSelected) && (ph3Selected || regionControlsSelected || localDiffusersSelected || selectedImageModel?.executorKind === "comfy"
    ? selectedImageModelReady
    : browserTransportSelected
      ? selectedImageModelReady
      : capabilityReady && selectedImageModelReady);
  const modelReason = retiredReferenceSelected ? RETIRED_IMAGE_REFERENCE_REASON : catalogRecoveryMessage || selectedImageModelIssues[0]?.message || (selectedImageModel && !selectedImageModel.available ? "This image model is currently unavailable." : "");
  const modelControls = useMemo<ImageControlSpec[]>(() => {
    // A selection's controls are authoritative for that model. The catalog
    // projection is only a legacy fallback when a selection has no controls;
    // mixing both projections duplicates fields such as Guidance.
    const ph3Controls: ImageControlSpec[] = [
      { id: "width", label: "幅", type: "number", defaultValue: 2048, min: 64, max: 8192, step: 32 },
      { id: "height", label: "高さ", type: "number", defaultValue: 2048, min: 64, max: 8192, step: 32 },
      { id: "seed", label: "Seed", type: "number", defaultValue: 0, min: 0, step: 1 },
      { id: "prompt_upsampling_enabled", label: "プロンプト拡張", type: "boolean", defaultValue: true },
      { id: "auto_mosaic_enabled", label: "自動モザイク", type: "boolean", defaultValue: false },
    ];
    const merged = ph3Selected ? ph3Controls : selectedImageModel?.controls?.length ? selectedImageModel.controls : (catalog.controls ?? []);
    const declaredControls = browserTransportSelected ? merged.filter((item) => item.id === "aspect_ratio") : merged;
    // Identity is already flattened into the single Image Model selector. Do
    // not accidentally resurrect mandatory Engine/Family/Checkpoint dropdowns
    // if an older catalog response still advertises those as controls.
    return Array.from(new Map(declaredControls
      .filter((item) => !/^(engine|family|model|checkpoint)([_-]|$)/i.test(item.id) && !/^(engine|family|model|checkpoint)$/i.test(item.label.trim()) && !/^(size_preset_id|accept_metered_generation)$/i.test(item.id))
      // Width/Height belong to the single semantic Size surface when the
      // capability advertises presets. Rendering both sources would expose
      // duplicate controls and let them drift apart.
      .filter((item) => !(selectionSizePresets.length > 0 && selectedImageModel?.executorKind === "remote_image" && /^(width|height)$/i.test(item.id)))
      // Fixed-recipe models lock LoRA/CFG/alpha in the recipe card instead of
      // exposing ordinary editable controls.
      .filter((item) => !(usesFixedRecipe && /^(alpha_output|cfg|cfg_scale|guidance|scale|lora)/i.test(item.id)))
      .filter((item) => ph3Selected || !IMAGE_QUALITY_CONTROL_IDS.has(item.id))
      .map((item) => [item.id, item])).values());
  }, [browserTransportSelected, catalog.controls, ph3Selected, selectedImageModel, selectionSizePresets.length, usesFixedRecipe]);
  const browserAspectOptions = useMemo(
    () => browserTransportSelected || regionControlsSelected
      ? (selectedImageModel?.controls.find((control) => control.id === "aspect_ratio")?.options ?? [])
      : [],
    [browserTransportSelected, regionControlsSelected, selectedImageModel],
  );
  // Browser-operated providers intentionally receive only the controls they
  // declare (currently aspect ratio). This drops stale API quality/size/seed
  // values when a project or preset previously used an API selection.
  const effectiveGenerationSettings = useMemo<Record<string, string | number | boolean>>(
    () => browserTransportSelected
      ? Object.fromEntries(Object.entries(generationSettings).filter(([key]) => key === "aspect_ratio" && modelControls.some((control) => control.id === key))) as Record<string, string | number | boolean>
      : ph3Selected ? Object.fromEntries(Object.entries(generationSettings).filter(([key]) => modelControls.some((control) => control.id === key))) : executableImageSettings(generationSettings, [...modelControls, ...(selectedImageModel?.controls?.length ? selectedImageModel.controls : catalog.controls ?? []).filter((control) => IMAGE_QUALITY_CONTROL_IDS.has(control.id))]),
    [browserTransportSelected, catalog.controls, generationSettings, modelControls, ph3Selected, selectedImageModel],
  );
  const normalizedSelectionDefaults = useMemo(
    () => normalizeImageSettings(selectedImageModel?.defaults ?? {}, modelControls),
    [modelControls, selectedImageModel],
  );
  useEffect(() => {
    if (!selectedImageModelId && selectedImageModel && !requestedImageModelId) setSelectedImageModelId(selectedImageModel.imageModelSelectionId);
  }, [requestedImageModelId, selectedImageModelId, selectedImageModel]);
  useEffect(() => {
    if (!selectedImageModel) return;
    const selectionId = selectedImageModel.imageModelSelectionId;
    const preserveUnverifiedModelSettings = catalogLoraNeedsRecovery || Boolean(requestedImageModelId && (catalogSelectionNeedsRecovery || !selectedImageModel.available || selectedImageModel.issues.length > 0));
    if (appliedSelectionId.current !== selectionId) {
      const transition = explicitImageModelTransitionRef.current;
      explicitImageModelTransitionRef.current = undefined;
      const previousSelection = transition?.toId === selectionId && transition.fromId === appliedSelectionId.current
        ? selections.find((item) => item.imageModelSelectionId === transition.fromId)
        : undefined;
      const preserveLoras = previousSelection?.executorKind === "comfy"
        && selectedImageModel.executorKind === "comfy"
        && Boolean(previousSelection.familyId)
        && previousSelection.familyId === selectedImageModel.familyId;
      // Switching the unified model selector must not carry provider-specific
      // settings (for example SDXL Guidance 7) into another model's defaults.
      appliedSelectionId.current = selectionId;
      if (preserveUnverifiedModelSettings) return;
      const presetSettings = generationSettingsDirtyRef.current ? {} : presetGenerationSettings(resolvedPresetGenerationSettingsRef.current ?? {}, resolvedPresetImageSettingsRef.current, selectedImageModel);
      const projectSettings = !generationSettingsDirtyRef.current && Boolean(projectArtifactKey) && persistedProjectSettingsRef.current?.key === projectArtifactKey
        ? persistedProjectSettingsRef.current?.settings ?? {}
        : {};
      setGenerationSettings((current) => {
        const remembered = transition?.toId === selectionId ? imageModelDraftSettingsRef.current[selectionId] : undefined;
        const defaults = normalizeImageSettings({ ...normalizedSelectionDefaults, ...projectSettings, ...presetSettings, ...remembered }, modelControls);
        // A saved draft owns its LoRA stack: the same-family carry-over
        // must not wipe it with the (possibly empty) current stack when
        // returning to a visited model.
        const carryLoras = preserveLoras && remembered === undefined;
        return normalizeImageLoraSettings(carryLoras ? writeImageLoraStack(defaults, readImageLoraStack(current)) : defaults, selectedImageModel);
      });
      if (!negativeDirtyRef.current && !negativePromptRestoredRef.current) {
        const selectionDefaultNegative = selectedImageModel.defaults.negative_prompt ?? selectedImageModel.defaults.negativePrompt;
        setNegativePrompt(typeof selectionDefaultNegative === "string" ? selectionDefaultNegative : "");
      }
      if (browserTransportSelected) {
        const defaultAspect = normalizedSelectionDefaults.aspect_ratio;
        setAspectRatio(typeof defaultAspect === "string" ? defaultAspect : "");
      }
      return;
    }
    if (preserveUnverifiedModelSettings) return;
    setGenerationSettings((current) => normalizeImageSettings(current, modelControls));
  }, [browserTransportSelected, catalogLoraNeedsRecovery, catalogSelectionNeedsRecovery, modelControls, normalizedSelectionDefaults, projectArtifactKey, requestedImageModelId, selectedImageModel, selections]);
  const capabilityReason = !capabilities.enabled
    ? t("image.reasonDisabled", "Image generation is not enabled on the server.")
    : !capabilities.available
      ? t("image.reasonUnavailable", "The image provider is currently unavailable. Check Settings and the connection.")
      : capabilities.configured === false
        ? t("image.reasonUnconfigured", "The image provider is not configured yet. Check the connection in Settings.")
        : "";
  const customSizeSelected = !dimensionControlsSelected && !regionControlsSelected && sizePresetId === "custom";
  const parsedCustomWidth = Number(customWidth);
  const parsedCustomHeight = Number(customHeight);
  const customDimensionsValid = !customSizeSelected || (
    Number.isInteger(parsedCustomWidth) && Number.isInteger(parsedCustomHeight) &&
    parsedCustomWidth >= capabilities.minWidth && parsedCustomWidth <= capabilities.maxWidth &&
    parsedCustomHeight >= capabilities.minHeight && parsedCustomHeight <= capabilities.maxHeight &&
    (capabilities.sizeAlignment <= 1 || (parsedCustomWidth % capabilities.sizeAlignment === 0 && parsedCustomHeight % capabilities.sizeAlignment === 0)) &&
    parsedCustomWidth * parsedCustomHeight <= capabilities.maxPixels
  );
  const localWidthControl = modelControls.find((control) => control.id.toLowerCase() === "width");
  const localHeightControl = modelControls.find((control) => control.id.toLowerCase() === "height");
  const localDimensionsValid = localDimensionValueValid(effectiveGenerationSettings.width ?? 1024, localWidthControl)
    && localDimensionValueValid(effectiveGenerationSettings.height ?? 1024, localHeightControl);
  const flux3KleinSizePresetId = flux3KleinSelected
    ? (typeof effectiveGenerationSettings.size_preset_id === "string"
      && flux3KleinPresets.some((item) => item.id === effectiveGenerationSettings.size_preset_id)
      ? effectiveGenerationSettings.size_preset_id
      : (() => {
        const width = effectiveGenerationSettings.width;
        const height = effectiveGenerationSettings.height;
        return flux3KleinPresets.find((item) => item.width === width && item.height === height)?.id ?? "";
      })())
    : "";
  const ph3DimensionsValid = localDimensionsValid && Number(effectiveGenerationSettings.width ?? 2048) * Number(effectiveGenerationSettings.height ?? 2048) <= 8_500_000;
  const customDimensionsValidForSelection = ph3Selected ? ph3DimensionsValid : localDiffusersSelected ? localDimensionsValid : browserTransportSelected || customDimensionsValid;
  const meteredReferenceSelected = selectedReferenceAssetIds.length > 0 && isMeteredNovelAIReferenceSelection(selectedImageModel);
  const meteredConfirmationRequired = !browserTransportSelected && (selectedImageModel?.requiresMeteredConfirmation === true || !dimensionControlsSelected && capabilities.requiresMeteredConfirmation && (customSizeSelected || meteredReferenceSelected));
  const localDimensionAspect = dimensionControlsSelected && regionControlsSelected
    ? imageAspectRatioForDimensions(effectiveGenerationSettings.width, effectiveGenerationSettings.height)
    : undefined;
  const regionOutputAspect = localDimensionAspect ?? (String(effectiveGenerationSettings.aspect_ratio ?? aspectRatio ?? "1:1") || "1:1");
  const regionPlanIssue = ph3Selected ? undefined : imageSemantics.regionPlan && !selectedImageModel?.structuredCapabilities ? "The selected model does not support region plans. Choose a supported model or remove the plan." : imageRegionPlanIssue(imageSemantics.regionPlan, { capabilities: selectedImageModel?.structuredCapabilities, aspectRatio: regionOutputAspect, semantics: imageSemantics });

  const updateMeteredConfirmation = (confirmed: boolean) => {
    markDraftMutation();
    imageSettingsDirtyRef.current = true;
    generationSettingsDirtyRef.current = true;
    setMeteredConfirmed(confirmed);
    setGenerationSettings((current) => ({ ...current, accept_metered_generation: confirmed }));
  };

  const updateImageSave = (patch: Partial<ImageSaveSettings>) => {
    markDraftMutation();
    imageSettingsDirtyRef.current = true;
    if (typeof patch.quality === "number" && Number.isFinite(patch.quality)) imageSaveQualityExplicitRef.current = true;
    setImageSave((current) => {
      const next = { ...current, ...patch };
      if (patch.format && patch.format !== current.format && !imageSaveQualityExplicitRef.current) next.quality = defaultImageSaveQuality(patch.format);
      if (typeof patch.quality === "number" && Number.isFinite(patch.quality)) next.quality = Math.max(1, Math.min(100, Math.round(patch.quality)));
      return normalizeImageSaveSettings(next) ?? current;
    });
    setError(undefined);
  };

  const updateFlux3KleinSize = (presetId: string) => {
    if (!flux3KleinSelected) return;
    const preset = flux3KleinPresets.find((item) => item.id === presetId);
    if (!preset) return;
    markDraftMutation();
    imageSettingsDirtyRef.current = true;
    generationSettingsDirtyRef.current = true;
    setGenerationSettings((current) => ({
      ...current,
      width: preset.width,
      height: preset.height,
    }));
    setError(undefined);
  };

  const uploadedMaskPinRef = useRef<GenerationReferencePin>();
  const semanticMaskAttemptRef = useRef<{ key: string; idempotencyKey: string; runId?: string }>();
  const currentCreationState = useCallback((): ImageCurrentCreationState => {
    const selectedReferences = selectedAssetIds.flatMap<GenerationReferencePin>((assetId) => {
      const asset = selectedAssets.find((item) => item.assetId === assetId);
      const checksum = referencePinsRef.current[assetId]?.checksum ?? asset?.checksum;
      if (!checksum) return [];
      // 未解決pinはSaveで失わない。Generateの利用可否判定は別途fail-closedにする。
      return [{ reference_id: assetId, checksum, role: attachmentRoleForAsset(assetId), source_type: "asset" }];
    });
    const inlineReferences = inlineAttachments
      .filter((attachment): attachment is InlineImageAttachment & { assetId: string; checksum: string } => Boolean(attachment.assetId && attachment.checksum))
      .map((attachment) => ({ reference_id: attachment.assetId, checksum: attachment.checksum, role: attachmentRoleForAsset(attachment.assetId, attachment.role), source_type: "asset" as const }));
    const existingReferences = activeCreationArtifact?.references ?? imageAssistantArtifact?.references ?? [];
    const orderedReferences = ph3Selected ? orderedReferenceIds.flatMap((id) => [...selectedReferences, ...inlineReferences].filter((item) => item.reference_id === id).slice(0, 1).map((item) => ({ ...item, role: "reference" }))) : [...selectedReferences, ...inlineReferences];
    const references = assetsDirtyRef.current || ph3Selected
      ? [
          ...existingReferences.filter((item) => item.source_type !== "asset" || item.role === "source_asset"),
          ...orderedReferences,
        ].filter((item, index, all) => all.findIndex((candidate) => candidate.source_type === item.source_type && candidate.reference_id === item.reference_id && candidate.role === item.role) === index)
      : existingReferences.length ? [...existingReferences] : orderedReferences;
    const inpaint = ph3Selected ? undefined : imageSemantics.inpaint;
    const maskPin = uploadedMaskPinRef.current?.reference_id === inpaint?.maskAssetId ? uploadedMaskPinRef.current : undefined;
    if (maskPin && !references.some(pin => pin.reference_id === maskPin.reference_id && pin.source_type === "asset")) references.push(maskPin);
    const source = serverAuthoritativeReadyOutput;
    const maskedSource = inpaint && source && inpaint.assetId === source.assetId && !focusPlan;
    const sourcePin: GenerationReferencePin | undefined = maskedSource ? { reference_id: source.assetId, checksum: source.checksum, source_type: "asset", role: "inpaint" } : undefined;
    if (sourcePin && !references.some(pin => pin.reference_id === sourcePin.reference_id && pin.source_type === "asset")) references.push(sourcePin);
    const settings = projectCurrentImageSettings(
      activeCreationArtifact?.settings ?? imageAssistantArtifact?.settings ?? {},
      effectiveGenerationSettings,
      {
        browserTransportSelected,
        dimensionControlsSelected,
        preserveSizePreset: preserveRequestedModelState,
        hasSizePresets: selectionSizePresets.length > 0,
        sizePresetId,
        aspectRatio,
        customSizeSelected,
        customWidth: parsedCustomWidth,
        customHeight: parsedCustomHeight,
        meteredConfirmed,
        imageSave,
        loraStackEdited: loraStackEditedRef.current,
      },
    );
    return {
      negative: effectiveNegativePrompt,
      references,
      settings: {
        ...settings,
        material_bindings: materialBindings,
        ...(typeof generationSettings.seed === "number" ? { seed: generationSettings.seed } : {}),
        recommendation_switches: recommendationSwitches,
        ...(Object.keys(recommendationModelSwitchesById).length ? { recommendation_model_switches_by_id: recommendationModelSwitchesById } : {}),
        ...(Object.keys(recommendationEdits).length ? {
          recommendation_edits: Object.fromEntries(Object.entries(recommendationEdits).map(([key, edit]) => {
            return [key, Object.fromEntries(Object.entries(edit).filter(([editKey]) => editKey !== "sourceRef"))];
          })),
        } : {}),
        ...(recommendationPresetRefs.length ? { recommendation_preset_refs: recommendationPresetRefs } : {}),
        ...(Object.keys(recommendationPresetRefResources).length ? { recommendation_preset_ref_resources: recommendationPresetRefResources } : {}),
        ...(!ph3Selected && focusPlan ? {
          repair_sequence: {
            enabled: repairSequenceEnabled,
            idempotencyKey: repairSequenceIdempotencyRef.current,
            sourceOutputVersionId: focusPlan.sourceType === "output_version" ? focusPlan.sourceId : serverAuthoritativeReadyOutput?.outputVersionId ?? "",
            sourceAssetId: focusPlan.sourceAssetId,
            sourceChecksum: focusPlan.sourceChecksum,
            maskAssetId: focusPlan.maskAssetId,
            maskChecksum: focusPlan.maskChecksum,
            focusRunId: repairSequenceSnapshot?.focusRunId,
            focusCompositeRunId: repairSequenceSnapshot?.focusCompositeRunId,
            focusOutputVersionId: repairSequenceSnapshot?.focusOutputVersionId,
            ...(repairSequenceRunIdsRef.current.bodyRepairPlanRevision === undefined ? {} : { bodyRepairPlanRevision: repairSequenceRunIdsRef.current.bodyRepairPlanRevision }),
            focusPlan,
            snapshot: repairSequenceSnapshot,
          },
        } : {}),
        image_model_selection_id: selectedImageModelId || undefined,
        ...(activePresetIds ? { preset_ids: [...activePresetIds] } : {}),
        ...((commandDraft.fragments?.length ?? 0) > 0 ? { prompt_fragments: (commandDraft.fragments ?? []).map((fragment) => ({ component_id: fragment.componentId, component_revision_id: fragment.componentRevisionId, label: fragment.label, namespace_path: fragment.namespacePath })) } : {}),
        ...(sourcePin ? { preview_conversation_context: { ...((activeCreationArtifact?.settings.preview_conversation_context as object | undefined) ?? {}), kind: "image", edit_scope: "masked", target_reference: sourcePin }, width: source!.width, height: source!.height } : {}),
        image_semantics: ph3Selected ? { ...EMPTY_IMAGE_GENERATION_SEMANTICS, characters: [], vibes: [] } : preserveRequestedModelState ? imageSemantics : clampImageSemantics(imageSemantics, selectedImageModel?.structuredCapabilities),
      },
    };
  }, [materialBindings, serverAuthoritativeReadyOutput, focusPlan, activeCreationArtifact?.references, activeCreationArtifact?.settings, activePresetIds, aspectRatio, attachmentRoleForAsset, browserTransportSelected, dimensionControlsSelected, selectionSizePresets.length, commandDraft.fragments, customSizeSelected, effectiveGenerationSettings, effectiveNegativePrompt, generationSettings.seed, imageAssistantArtifact?.references, imageAssistantArtifact?.settings, imageSave, imageSemantics, inlineAttachments, meteredConfirmed, orderedReferenceIds, ph3Selected, parsedCustomHeight, parsedCustomWidth, preserveRequestedModelState, recommendationEdits, recommendationModelSwitchesById, recommendationPresetRefResources, recommendationPresetRefs, recommendationSwitches, repairSequenceEnabled, repairSequenceSnapshot, selectedAssetIds, selectedAssets, selectedImageModel?.structuredCapabilities, selectedImageModelId, sizePresetId]);
  useEffect(() => {
    const state = currentCreationState();
    currentCreationStateRef.current = state;
    onCurrentCreationStateChange?.(state);
  }, [currentCreationState, onCurrentCreationStateChange]);
  const currentDraftFingerprint = creationDraftFingerprint(positivePrompt, currentCreationState());
  const currentDraftContentFingerprint = creationDraftContentFingerprint(positivePrompt, currentCreationState());
  const currentDraftFingerprintRef = useRef<string>();
  currentDraftFingerprintRef.current = currentDraftFingerprint;
  const characterSlots = useMemo<CharacterSlotComponents[]>(() => {
    const slotRoles = ["character", "outfit", "expression", "pose"] as const;
    const slots = new Map<number, CharacterSlotComponents>();
    for (const directive of commandDraft.directives) {
      if (!(slotRoles as readonly string[]).includes(directive.roleId)) continue;
      const slotIndex = directive.slotIndex ?? 0;
      const slot = slots.get(slotIndex) ?? { slotIndex, items: [] };
      slot.items.push({ role: directive.roleId, roleLabel: imageCommandWorkbenchSlotLabel(directive.roleId as never), label: directive.component.label });
      slots.set(slotIndex, slot);
    }
    return [...slots.values()].sort((left, right) => left.slotIndex - right.slotIndex);
  }, [commandDraft.directives]);
  const executablePrompt = positivePrompt.trim() || (!durableArtifactActive ? instruction.trim() : "");
  const draftPromptReady = Boolean(positivePrompt.trim());
  useEffect(() => { onDraftReadinessChange?.({ promptReady: draftPromptReady, saveBlockReason }); }, [draftPromptReady, onDraftReadinessChange, saveBlockReason]);
  const activeBindings = positivePrompt.trim() ? materialBindings : instructionBindings;
  const boundByHandle = new Map(activeBindings.map((binding) => [foldMaterialHandle(binding.handle), binding]));
  const usedBindings = new Map<string, MaterialBinding>();
  stripPromptComments(executablePrompt).replace(/@([\p{L}\p{N}_-]+)/gu, (match, handle: string) => {
    const key = foldMaterialHandle(handle);
    const binding = boundByHandle.get(key);
    if (!binding) return match;
    usedBindings.set(key, binding);
    return match;
  });
  const sharedCharacterComponentKey = commandDraft.directives.filter((item) => item.roleId === "character").map((item) => item.component.componentId).sort().join(",");
  const [sharedCharacterRefs, setSharedCharacterRefs] = useState<Record<string, AdoptedCharacter[]>>({});
  useEffect(() => {
    if (!sharedCharacterClient || !sharedCharacterComponentKey) return;
    let active = true;
    void sharedCharacterClient.reverseAll().then((result) => {
      if (!active) return;
      const grouped: Record<string, AdoptedCharacter[]> = {};
      result.items.filter((item) => item.asset_type === "prompt_component").forEach((item) => { (grouped[item.asset_id] ??= []).push(item.character); });
      setSharedCharacterRefs(grouped);
    }).catch(() => { if (active) setSharedCharacterRefs({}); });
    return () => { active = false; };
  }, [sharedCharacterClient, sharedCharacterComponentKey, projectScopeKey]);
  const submittedCommandDraft = { ...commandDraft, directives: commandDraft.directives.filter((directive) => ![...usedBindings.values()].some((binding) => binding.component_id === directive.component.componentId && binding.component_revision_id === directive.component.componentRevisionId)) };
  const directModeActive = submittedCommandDraft.partySize !== 1 || submittedCommandDraft.directives.length > 0 || (submittedCommandDraft.fragments?.length ?? 0) > 0;
  // Fixed-recipe models (AnyAngle) keep the Direct Compose draft intact but
  // must not route Generate through preview/submitPreview or block readiness.
  const effectiveDirectModeActive = !ph3Selected && !usesFixedRecipe && directModeActive;
  const directProgramRevision: PromptProgramRevision | undefined = directProgram?.latestRevision;
  const directSchemaRevision: PromptSchemaRevision | undefined = directSchema?.latestRevision;
  const directCharacterConflict = effectiveDirectModeActive
    && submittedCommandDraft.directives.some((item) => item.roleId === "character")
    && imageSemantics.characters.length > 0;
  const directReady = !effectiveDirectModeActive || Boolean(variationProgramApiClient && directProgramRevision && directSchemaRevision);
  if (assistantDraftRef) assistantDraftRef.current = () => ({ prompt: executablePrompt, state: currentCreationState(), saveBlockReason, roles: usesFixedRecipe ? [] : [...imageAttachmentRoleOptions.map(item => item.value), ...(!ph3Selected && selectedImageModel?.structuredCapabilities?.inpaintMode && selectedImageModel.structuredCapabilities.inpaintMode !== "unsupported" ? ["inpaint"] : [])] });
  const hasPromptSource = usesFixedRecipe
    ? Boolean(fixedRecipe?.prompt.trim())
    : executablePrompt.length > 0
    || resolvedPresetPositiveContribution.trim().length > 0
    || commandDraft.directives.length > 0
    || (commandDraft.fragments?.length ?? 0) > 0;
  const assistantArtifactCanonical = imageAssistantArtifact ? objectValue(imageAssistantArtifact.currentRevision.canonicalPrompt) : undefined;
  const assistantArtifactPromptMatches = !assistantArtifactCanonical
    || (typeof assistantArtifactCanonical.positive === "string" && assistantArtifactCanonical.positive.trim() === positivePrompt.trim()
      && typeof assistantArtifactCanonical.negative === "string" && assistantArtifactCanonical.negative.trim() === effectiveNegativePrompt);
  const promptFragments: PromptFragmentIdentity[] = (commandDraft.fragments ?? []).map((fragment) => ({ componentId: fragment.componentId, componentRevisionId: fragment.componentRevisionId, label: fragment.label, namespacePath: fragment.namespacePath }));
  const hasPromptAugmentations = Boolean(activePresetIds?.length) || promptFragments.length > 0;
  // A manual prompt edit intentionally leaves the durable artifact untouched.
  // In that case Generate falls back to the explicit semantic input instead
  // of silently discarding the edit behind an old revision pin.
  const assistantArtifactMatchesProject = !activeCreationArtifact
    || Boolean(imageAssistantArtifact
      && imageAssistantArtifact.artifactId === activeCreationArtifact.id
      && imageAssistantArtifact.currentRevisionId === activeCreationArtifact.revisionId);
  const assistantGenerationArtifact = assistantArtifactMatchesProject && assistantArtifactPromptMatches && !hasPromptAugmentations ? imageAssistantArtifact : undefined;
  const assistantPinnedAssetIds = assistantGenerationArtifact?.references.filter((item) => item.source_type === "asset" && item.reference_id).map((item) => item.reference_id) ?? [];
  const effectiveInputAssetCount = new Set([...allInputAssetIds, ...assistantPinnedAssetIds]).size;
  const assistantPinnedInputsFit = !assistantGenerationArtifact || effectiveInputAssetCount <= maxInputAssets;
  const fixedRecipeInputAssetIds = usesFixedRecipe && fixedRecipe
    ? Array.from(new Set(
      fixedRecipe.inputSlots
        .map((slot) => fixedSlotAssetByRole.get(slot.role))
        .filter((assetId): assetId is string => Boolean(assetId)),
    ))
    : [];
  // Fixed recipes keep ordinary model state so it can be restored when the
  // user switches back, but that hidden state must not participate in the
  // active recipe's readiness/capacity contract.
  const effectiveAllInputAssetIds = usesFixedRecipe ? fixedRecipeInputAssetIds : allInputAssetIds;
  const effectiveGenericInputAssetIds = usesFixedRecipe ? fixedRecipeInputAssetIds : selectedGenericInputAssetIds;
  const effectiveSemanticInputsReady = ph3Selected || usesFixedRecipe || semanticInputsReady;
  const effectiveAssistantPinnedInputsFit = usesFixedRecipe || assistantPinnedInputsFit;
  const projectArtifactHydrationReady = !activeCreationArtifact || (hydratedProjectArtifactKey === projectArtifactKey && hydratedProjectRepairSequenceKey === projectArtifactKey);
  const repairSequenceCancellationBlocksCurrentSource = Boolean(repairSequenceCancellationBusy
    || repairSequenceCancellationError
    || repairSequenceCancellationStateRef.current?.failed
    || repairSequenceLateCancellationTargetsRef.current.size);
  // Fixed-recipe Runs are not Project-owned; do not wait on Project hydration.
  const maskedIssue = ph3Selected ? undefined : maskedEditIssue(currentCreationState().settings ?? {}, currentCreationState().references ?? []);
  const roleRefRoles = selectedGenericInputAssetIds.map((id) => attachmentRoleForAsset(id));
  const incompatiblePose = selectedGenericInputAssetIds.some((id) => attachmentRoleForAsset(id) === "pose_structure") && (!imageAttachmentRoleOptions.some((option) => option.value === "pose_structure") || (roleRefCatalog && !roleRefActive));
  const unsupportedRoleRef = roleRefActive && !roleRefOptions.some((option) => option.value === roleRefMode && option.enabled !== false);
  let roleRefIssue: string | undefined;
  if (unsupportedRoleRef) {
    roleRefIssue = "The selected model does not support this reference mode.";
  } else if (incompatiblePose) {
    roleRefIssue = "The selected model does not support the pose image role.";
  } else if (roleRefActive) {
    const identityCount = roleRefRoles.filter((role) => role === "reference").length;
    const poseCount = roleRefRoles.filter((role) => role === "pose_structure").length;
    if (identityCount !== 1) roleRefIssue = "Select exactly one character reference image.";
    else if (identityCount + poseCount !== roleRefRoles.length) roleRefIssue = "Remove incompatible image roles.";
    else if (poseCount > 1) roleRefIssue = "Select at most one pose image.";
    else if (roleRefMode === "anima_role_ref_kv_v2" && poseCount) roleRefIssue = "v2 does not support a pose image.";
    else if (roleRefMode === "anima_role_ref_kv_sdpose" && !poseCount) roleRefIssue = "Select an SDPose pose image.";
  } else if (mossSnapRefSelected && !effectiveGenericInputAssetIds.length) {
    roleRefIssue = "SnapRef Mossで生成するには、キャラクターの参照画像を追加してください。";
  }
  const presetGenerationBlock = activeCreationArtifact && !usesFixedRecipe ? saveBlockReason : undefined;
  const canGenerate = !presetGenerationBlock && !roleRefIssue && (usesFixedRecipe || unavailableReferences.length === 0) && !maskedIssue && !restoredFocusSourceError && !repairSequenceCancellationBlocksCurrentSource && (usesFixedRecipe || projectArtifactHydrationReady) && modelReady && !loraSelectionMissing && !regionPlanIssue && hasPromptSource && !busy && !pendingInlineAttachments && effectiveSemanticInputsReady && effectiveAllInputAssetIds.length <= maxInputAssets && effectiveGenericInputAssetIds.length <= maxReferenceAssets && effectiveAssistantPinnedInputsFit && !unscopedRecommendationPresetRefs.length && customDimensionsValidForSelection && (!meteredConfirmationRequired || meteredConfirmed) && (!catalogLoaded || Boolean(selectedImageModelId)) && (!mediaFirst || capabilitiesLoaded) && directReady && !directCharacterConflict && (!usesFixedRecipe || missingFixedSlots.length === 0);
  const primaryGenerateReason = presetGenerationBlock ?? roleRefIssue ?? (!usesFixedRecipe && unavailableReferences.length ? "参照画像をLibraryで確認するか、選択から外してください。" : maskedIssue ? maskedIssue : regionPlanIssue ? regionPlanIssue : !usesFixedRecipe && !projectArtifactHydrationReady
    ? "Checking generation readiness for this Project revision."
    : repairSequenceCancellationBlocksCurrentSource
      ? "Confirm Focus cancellation before generating from this source."
    : !modelReady
    ? modelReason || capabilityReason || "Image generation is unavailable; choose an available model or check Settings."
     : loraSelectionMissing
       ? "Select one DMD LoRA variant before generating."
    : busy
      ? "Image generation is already being prepared."
      : !hasPromptSource
        ? "Enter a prompt or add a prompt component before generating."
        : pendingInlineAttachments
          ? "Wait for image attachments to finish uploading before generating."
          : !effectiveSemanticInputsReady
            ? "Complete the required image references before generating."
            : usesFixedRecipe && missingFixedSlots.length > 0
              ? `Add required images: ${missingFixedSlots.map((slot) => slot.label).join(", ")}.`
              : effectiveAllInputAssetIds.length > maxInputAssets
              ? `Choose no more than ${maxInputAssets} total image inputs.`
              : effectiveGenericInputAssetIds.length > maxReferenceAssets
                ? `Choose no more than ${maxReferenceAssets} reference images for this model.`
                : !effectiveAssistantPinnedInputsFit
                  ? "The current Assistant revision pins more image inputs than this model allows."
                : unscopedRecommendationPresetRefs.length > 0
                  ? "Resolve the withheld recommendation Preset pins before generating."
                  : !customDimensionsValidForSelection
                    ? "Choose valid image dimensions before generating."
                    : meteredConfirmationRequired && !meteredConfirmed
                      ? regionControlsSelected ? "Confirm metered generation before generating." : "Confirm Anlas metered generation before generating."
                      : catalogLoaded && !selectedImageModelId
                        ? "Choose a verified Image Model before generating."
                        : !directReady
                          ? directServiceError || "Direct Compose is unavailable until its server contract is ready."
                          : directCharacterConflict
                            ? "Character is specified both by slash commands and Advanced Characters. Clear one source before generating."
                            : "Image generation is not ready yet.");
  const primaryGenerateState = useMemo<PrimaryGenerateState>(() => ({
    ready: canGenerate,
    reason: canGenerate ? undefined : primaryGenerateReason,
    artifactId: activeCreationArtifact?.id,
    revisionId: activeCreationArtifact?.revisionId,
    revisionChecksum: activeCreationArtifact?.revisionChecksum,
  }), [activeCreationArtifact?.id, activeCreationArtifact?.revisionChecksum, activeCreationArtifact?.revisionId, canGenerate, primaryGenerateReason]);

  useLayoutEffect(() => {
    primaryGenerateStateChangeRef.current?.(primaryGenerateState);
    return () => {
      // The parent keeps the last projection while this composer unmounts
      // (for example Image → Video → Image). Invalidate only the exact
      // instance-owned revision so a remounted composer cannot inherit a
      // previous ready=true state before its own hydration completes.
      primaryGenerateStateChangeRef.current?.({
        ready: false,
        reason: "Image generation readiness is reloading.",
        artifactId: activeCreationArtifact?.id,
        revisionId: activeCreationArtifact?.revisionId,
        revisionChecksum: activeCreationArtifact?.revisionChecksum,
      });
    };
  }, [activeCreationArtifact?.id, activeCreationArtifact?.revisionChecksum, activeCreationArtifact?.revisionId, primaryGenerateState]);

  const projectArtifactPin = (artifact: CreationArtifact | undefined): CreationArtifactPin | undefined => {
    if (!artifact?.id || !artifact.revisionId || !artifact.revisionChecksum) return undefined;
    return { artifactId: artifact.id, revisionId: artifact.revisionId, revisionChecksum: artifact.revisionChecksum };
  };

  const artifactNeedsSave = Boolean(activeCreationArtifact && (
    instructionDirtyRef.current
    || positiveDirtyRef.current
    || negativeDirtyRef.current
    || generationSettingsDirtyRef.current
    || imageSettingsDirtyRef.current
    || modelDirtyRef.current
    || assetsDirtyRef.current
    || (artifactBaselineRef.current && artifactBaselineRef.current.prompt !== positivePrompt.trim())
    || (artifactBaselineRef.current && artifactBaselineRef.current.negative !== effectiveNegativePrompt)
  ));

  useEffect(() => {
    // Keep selections valid after Library hydration or a server limit change.
    setSelectedAssetIds((current) => {
      const next = current.filter((id) => referencePinsRef.current[id] || historyReferenceIdsRef.current.has(id) || readyImageAssets.some((asset) => asset.assetId === id));
      return next.length === current.length && next.every((id, index) => id === current[index]) ? current : next;
    });
    if (roleRefCatalog || roleRefActive || selectedAssetIds.some((id) => inputAssetRoles[id] === "pose_structure") || inlineAttachments.some((item) => item.role === "pose_structure")) return;
    // Generic reference capacity must not evict a selected Base/img2img or
    // Vibe semantic asset. Trim only inline entries that are currently bound
    // to the generic reference role, preserving insertion order for the
    // semantic bindings.
    if (preserveReferenceDraftRef.current) {
      if (!ph3Selected && selectedAssetIds.length + inlineAttachments.filter((item) => item.role !== "analysis").length <= maxReferenceAssets) preserveReferenceDraftRef.current = false;
      return;
    }
    setInlineAttachments((current) => {
      const semanticIds = new Set([
        imageSemantics.imageToImage?.assetId,
        imageSemantics.inpaint?.assetId,
        imageSemantics.inpaint?.maskAssetId,
        ...imageSemantics.vibes.map((vibe) => vibe.assetId),
      ].filter((id): id is string => Boolean(id)));
      const selectedGenericCount = selectedAssetIds.filter((assetId) => !semanticIds.has(assetId)).length;
      let remaining = Math.max(0, maxReferenceAssets - selectedGenericCount);
      let trimmed = false;
      const next = current.filter((attachment) => {
        if (attachment.role === "analysis") return true;
        if (!attachment.assetId && ["image-to-image", "inpaint", "vibe"].includes(attachment.role ?? "")) return true;
        const semantic = Boolean(attachment.assetId && semanticIds.has(attachment.assetId));
        if (semantic) return true;
        if (remaining > 0) { remaining -= 1; return true; }
        trimmed = true;
        revokeInlinePreviewUrl(attachment.previewUrl);
        return false;
      });
      return trimmed ? next : current;
    });
  }, [imageSemantics, inlineAttachments, maxReferenceAssets, ph3Selected, readyImageAssets, selectedAssetIds, roleRefActive, roleRefCatalog, inputAssetRoles]);

  const toggleAsset = (assetId: string) => {
    const selectedAsset = readyImageAssets.find((asset) => asset.assetId === assetId);
    if (!selectedAssetIds.includes(assetId) && selectedAsset && hasAssetChecksum(selectedAsset)) {
      referencePinsRef.current[assetId] = { checksum: selectedAsset.checksum, label: selectedAsset.label, scopeKey: referenceScopeKey, artifactKey: projectArtifactKey, ownerScope: referenceOwnerScope };
    }
    markDraftMutation();
    assetsDirtyRef.current = true;
    resetMeteredConfirmation();
    setError(undefined);
    const supportsImageToImage = !ph3Selected && Boolean(selectedImageModel?.structuredCapabilities?.imageToImage);
    setSelectedAssetIds((current) => {
      if (current.includes(assetId)) {
        historyReferenceIdsRef.current.delete(assetId);
        clearFocusIfAssetRemoved(assetId);
        setInputAssetRoles((roles) => {
          const next = { ...roles };
          delete next[assetId];
          return next;
        });
        setImageSemantics((semantic) => ({
          ...semantic,
          imageToImage: semantic.imageToImage?.assetId === assetId ? undefined : semantic.imageToImage,
          inpaint: semantic.inpaint && (semantic.inpaint.assetId === assetId || semantic.inpaint.maskAssetId === assetId) ? undefined : semantic.inpaint,
          vibes: semantic.vibes.filter((vibe) => vibe.assetId !== assetId),
        }));
        return current.filter((id) => id !== assetId);
      }
      const semanticIds = new Set([
        imageSemantics.imageToImage?.assetId,
        imageSemantics.inpaint?.assetId,
        imageSemantics.inpaint?.maskAssetId,
        ...imageSemantics.vibes.map((vibe) => vibe.assetId),
      ].filter((id): id is string => Boolean(id)));
      const genericCount = ph3Selected ? orderedReferenceKeys.length : current.filter((id) => !semanticIds.has(id)).length
        + inlineAttachmentsRef.current.filter((attachment) => Boolean(attachment.role !== "analysis" && attachment.assetId && !semanticIds.has(attachment.assetId))).length;
      if (genericCount >= maxReferenceAssets) {
        // Some server models expose Img2Img as the only accepted image input
        // and therefore declare zero generic reference slots. A first
        // Library selection should still follow the same Base/img2img
        // default as a dropped file.
        if (supportsImageToImage && !imageSemantics.imageToImage && current.length === 0 && !inlineAttachmentsRef.current.some((attachment) => attachment.role !== "analysis")) {
          setInputAssetRoles((roles) => ({ ...roles, [assetId]: "image-to-image" }));
          setImageSemantics((semantic) => ({ ...semantic, imageToImage: { assetId, strength: 0.7, noise: 0 }, vibes: semantic.vibes.filter((vibe) => vibe.assetId !== assetId) }));
          return [...current, assetId];
        }
        setError(`Choose up to ${maxReferenceAssets} reference images.`);
        return current;
      }
      setInputAssetRoles((roles) => ({ ...roles, [assetId]: "reference" }));
      return [...current, assetId];
    });
  };

  useEffect(() => {
    if (!pendingKaloscopeReference || selectedImageModel?.workflowKey !== "builtin_moss_kaloscope_reference") return;
    const { assetId, strength, prepared } = pendingKaloscopeReference;
    if (!prepared) {
      selectedGenericInputAssetIds.filter((id) => id !== assetId && selectedAssetIds.includes(id)).forEach(toggleAsset);
      setInlineAttachments((current) => {
        const removed = current.filter((entry) => entry.role !== "analysis" && (!entry.assetId || !semanticAssetIds.includes(entry.assetId)));
        removed.forEach((entry) => revokeInlinePreviewUrl(entry.previewUrl));
        return current.filter((entry) => !removed.includes(entry));
      });
      setPendingKaloscopeReference({ assetId, strength, prepared: true });
      return;
    }
    if (selectedAssetIds.includes(assetId) && !selectedGenericInputAssetIds.includes(assetId)) applyAttachmentRole(assetId, "reference");
    else if (!selectedAssetIds.includes(assetId)) toggleAsset(assetId);
    updateGenerationSetting("style_strength", strength);
    setPendingKaloscopeReference(undefined);
  }, [pendingKaloscopeReference, selectedImageModel, selectedAssetIds, selectedGenericInputAssetIds, semanticAssetIds, inlineAttachments]);

  const trackGenerationJob = useCallback((job: Job) => {
    setActiveGenerationJob(job);
    onJobCreated(job);
  }, [onJobCreated]);

  useEffect(() => {
    const runId = activeGenerationJob?.id;
    const getGeneration = apiClient.getGeneration;
    if (!runId || !getGeneration || ["succeeded", "failed", "cancelled", "quarantined"].includes(activeGenerationJob.status)) return;
    let stopped = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const next = await getGeneration(runId);
        if (stopped) return;
        setActiveGenerationJob(next);
        onJobCreated(next);
        if (!["succeeded", "failed", "cancelled", "quarantined"].includes(next.status)) {
          timer = window.setTimeout(() => { void poll(); }, 750);
        }
      } catch {
        if (!stopped) timer = window.setTimeout(() => { void poll(); }, 1500);
      }
    };
    timer = window.setTimeout(() => { void poll(); }, 500);
    return () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [activeGenerationJob?.id, activeGenerationJob?.status, apiClient, onJobCreated]);

  // A saved Focus sequence has no local pendingFocusComposite after reload.
  // Reattach its existing Run to the normal status observer so an external
  // terminal result is projected durably without creating a composite or
  // Body Repair operation.
  useEffect(() => {
    const snapshot = repairSequenceSnapshotRef.current;
    const runId = snapshot?.focusRunId;
    const getGeneration = apiClient.getGeneration?.bind(apiClient);
    if (!repairSequenceEnabled || snapshot?.status !== "focus_generation" || !runId || !focusPlan || !getGeneration) return;
    if (activeGenerationJob?.id === runId) return;
    if (repairSequenceRestoreRunIdRef.current === runId) return;
    if (repairSequenceSourceBoundaryRef.current !== projectArtifactKey) return;
    const requestArtifactKey = projectArtifactKey;
    const requestIdentity = [
      runId,
      snapshot.sourceOutputVersionId,
      snapshot.sourceAssetId,
      snapshot.sourceChecksum,
      snapshot.maskAssetId,
      snapshot.maskChecksum,
    ].join(":");
    let stopped = false;
    let timer: number | undefined;
    const isCurrent = () => !stopped
      && projectArtifactKeyRef.current === requestArtifactKey
      && repairSequenceSourceBoundaryRef.current === requestArtifactKey
      && repairSequenceSnapshotRef.current?.status === "focus_generation"
      && repairSequenceSnapshotRef.current?.focusRunId === runId
      && [
        repairSequenceSnapshotRef.current?.focusRunId ?? "",
        repairSequenceSnapshotRef.current?.sourceOutputVersionId ?? "",
        repairSequenceSnapshotRef.current?.sourceAssetId ?? "",
        repairSequenceSnapshotRef.current?.sourceChecksum ?? "",
        repairSequenceSnapshotRef.current?.maskAssetId ?? "",
        repairSequenceSnapshotRef.current?.maskChecksum ?? "",
      ].join(":") === requestIdentity;
    repairSequenceRestoreRunIdRef.current = runId;
    const read = async () => {
      try {
        const job = await getGeneration(runId);
        if (!isCurrent() || job.id !== runId) return;
        trackGenerationJob(job);
      } catch (reason: unknown) {
        const definitiveStatus = reason instanceof StudioApiError
          && [401, 403, 404, 409, 422].includes(reason.status);
        if (reason instanceof StudioApiError && (definitiveStatus || !reason.retryable)) {
          if (!isCurrent()) return;
          setRepairSequenceError(reason.code === "not_found"
            ? "The saved Focus Run could not be found; select the original image again before generating."
            : "The saved Focus Run status could not be read; reopen the source to retry.");
          setNotice("Focus Inpaint status could not be confirmed; the original output is unchanged.");
          return;
        }
        // Keep the saved snapshot intact when a transient status read fails,
        // then retry through the same cleanup/context fence.
        if (isCurrent()) timer = window.setTimeout(() => { void read(); }, 1500);
      }
    };
    void read();
    return () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
      if (repairSequenceRestoreRunIdRef.current === runId) repairSequenceRestoreRunIdRef.current = undefined;
    };
  }, [activeGenerationJob?.id, apiClient, focusPlan, projectArtifactKey, repairSequenceEnabled, repairSequenceSnapshot, serverAuthoritativeReadyOutput, trackGenerationJob]);

  // Status reads attached during restore may return a terminal Focus Run
  // directly. The same identity fence as the submit path prevents a stale
  // response from changing another Creation or saved sequence.
  useEffect(() => {
    const snapshot = repairSequenceSnapshotRef.current;
    const job = activeGenerationJob;
    if (!repairSequenceEnabled || !job || !focusPlan || repairSequenceSourceBoundaryRef.current !== projectArtifactKey) return;
    if (!ownsFocusGenerationSnapshot(snapshot, focusPlan, job.id)) return;
    const terminalSnapshot = snapshot ? terminalFocusRepairSequenceSnapshot(snapshot, job) : undefined;
    if (!terminalSnapshot) return;
    publishRepairSequenceSnapshot(terminalSnapshot);
    setNotice("Focus Inpaint generation did not finish; the original output is unchanged.");
  }, [activeGenerationJob, focusPlan, projectArtifactKey, publishRepairSequenceSnapshot, repairSequenceEnabled, repairSequenceSnapshot]);

  type ImageRequestBuildMode = "manual" | "variation" | "direct";
  const catalogSelectionReadyForInput = Boolean(catalog.selections.length > 0 && selectedImageModelId && selectedImageModel?.imageModelSelectionId === selectedImageModelId);
  const buildImageBaseInput = (mode: ImageRequestBuildMode, ownershipPin?: CreationArtifactPin, suppressAssistantPin = false): ExtendedSemanticInput => {
    const forVariation = mode === "variation";
    const persistedSeed = qwenComfy21Selected && generationSettings.seed === "" ? undefined : objectValue(activeCreationArtifact?.settings).seed;
    const seedValue = Object.entries(generationSettings).find(([key, value]) => /^seed$/i.test(key) && typeof value === "number" && Number.isFinite(value))?.[1]
      ?? (typeof persistedSeed === "number" && Number.isFinite(persistedSeed) ? persistedSeed : undefined);
    const inputGenerationSettings = typeof effectiveGenerationSettings.seed === "number"
      ? effectiveGenerationSettings
      : typeof persistedSeed === "number" && Number.isFinite(persistedSeed)
        ? { ...effectiveGenerationSettings, seed: persistedSeed }
        : effectiveGenerationSettings;
    const sanitizedInputSettings = qwenComfy21Selected && typeof inputGenerationSettings.seed !== "number"
      ? Object.fromEntries(Object.entries(inputGenerationSettings).filter(([key]) => key !== "seed"))
      : inputGenerationSettings;
    const semanticSettings = catalogSelectionReadyForInput
      ? (forVariation
        ? { ...Object.fromEntries(Object.entries(sanitizedInputSettings).filter(([key]) => !/^seed$/i.test(key))), ...(!browserTransportSelected && selectionSizePresets.length > 0 ? { accept_metered_generation: meteredConfirmed } : {}) }
        : { ...sanitizedInputSettings, ...(!browserTransportSelected && selectionSizePresets.length > 0 ? { accept_metered_generation: meteredConfirmed } : {}) })
      : undefined;
    if (usesFixedRecipe && fixedRecipe) {
      const orderedAssetIds = fixedRecipe.inputSlots
        .map((slot) => fixedSlotAssetByRole.get(slot.role))
        .filter((assetId): assetId is string => Boolean(assetId));
      const attachmentRoles = Object.fromEntries(
        fixedRecipe.inputSlots
          .map((slot) => {
            const assetId = fixedSlotAssetByRole.get(slot.role);
            return assetId ? [assetId, slot.role] as const : undefined;
          })
          .filter((entry): entry is readonly [string, string] => Boolean(entry)),
      );
      const hasScaleControl = (selectedImageModel?.controls ?? []).some((control) => control.id === "scale");
      const fixedSettings = {
        ...(semanticSettings ?? {}),
        ...(hasScaleControl ? { scale: fixedRecipe.fixedParameters.scale } : {}),
      };
      return {
        prompt: fixedRecipe.prompt,
        inputAssetIds: orderedAssetIds,
        attachmentRoles,
        ...(catalogSelectionReadyForInput ? { imageModelSelectionId: selectedImageModelId, generationSettings: fixedSettings } : {}),
        imageSave,
        ...(seedSupported && !forVariation && typeof seedValue === "number" ? { seed: Math.max(0, Math.floor(seedValue)) } : {}),
        ...(regionControlsSelected ? { aspectRatio: regionOutputAspect, acceptMeteredGeneration: meteredConfirmed } : !dimensionControlsSelected && aspectRatio ? { aspectRatio } : {}),
        // Fixed-recipe Runs stay outside Project ownership; never attach a pin.
      };
    }
    return {
      // Prompt Tools comment lines (`// ...`) stay in the editable draft and
      // Creation document but are never sent to a provider.
      prompt: stripPromptComments(executablePrompt).trim(),
      ...(activeBindings.length ? { materialBindings: activeBindings } : {}),
      ...(negativePromptSupported ? { negativePrompt: stripPromptComments(effectiveNegativePrompt).trim() } : {}),
      // Keep the public legacy reference field separate from structured
      // semantic assets. The API collects the semantic asset IDs from
      // imageSemantics into the immutable input union.
      inputAssetIds: [...selectedGenericInputAssetIds],
      // Generic Canvas/Library selections are all server-owned reference
      // attachments. Keep the role map explicit so the NovelAI V4.5 Precise
      // Reference bridge can fail closed rather than guessing a provider-
      // specific meaning from opaque asset IDs.
      attachmentRoles: preciseReferenceSupported ? {} : Object.fromEntries(selectedGenericInputAssetIds.map((assetId) => [assetId, ph3Selected ? "reference" : attachmentRoleForAsset(assetId)])),
      ...(!ph3Selected ? { imageSemantics: executableImageSemantics({ ...clampImageSemantics(imageSemantics, selectedImageModel?.structuredCapabilities), preciseReferences: preciseReferenceSupported && selectedGenericInputAssetIds.length ? selectedGenericInputAssetIds.map((assetId) => clampImageSemantics(imageSemantics, selectedImageModel?.structuredCapabilities).preciseReferences?.find((item) => item.assetId === assetId) ?? { assetId, mode: "character_and_style", strength: 1, fidelity: 1 }) : undefined }) } : {}),
      ...(seedSupported && !forVariation && typeof seedValue === "number" ? { seed: Math.max(0, Math.floor(seedValue)) } : {}),
      ...(catalogSelectionReadyForInput ? { imageModelSelectionId: selectedImageModelId, generationSettings: semanticSettings ?? {} } : {}),
      imageSave,
      recommendationSwitches,
      ...(activeRecommendationPresetRefs.length ? { recommendationPresetRefs: activeRecommendationPresetRefs } : {}),
      ...(!browserTransportSelected && selectionSizePresets.length > 0 ? {
        sizePresetId,
        ...(customSizeSelected ? { width: parsedCustomWidth, height: parsedCustomHeight } : {}),
        acceptMeteredGeneration: meteredConfirmed,
      } : {}),
      // Local model dimensions use generationSettings, not the legacy custom-size envelope.
      ...(regionControlsSelected ? { aspectRatio: regionOutputAspect, acceptMeteredGeneration: meteredConfirmed } : !dimensionControlsSelected && aspectRatio ? { aspectRatio } : {}),
      ...(promptFragments.length ? { promptFragments } : {}),
      ...(activePresetIds?.length ? { presetIds: [...activePresetIds] } : {}),
      ...(!suppressAssistantPin && !activeCreationArtifact && assistantGenerationArtifact ? { assistantArtifactId: assistantGenerationArtifact.artifactId, assistantRevisionId: assistantGenerationArtifact.currentRevisionId, assistantRevisionChecksum: assistantGenerationArtifact.currentRevisionChecksum } : {}),
      ...(ownershipPin ? { creationArtifactPin: ownershipPin } : {}),
    };
  };

  const canonicalSizePresetId = typeof selectedImageModel?.defaults.size_preset_id === "string"
    ? selectedImageModel.defaults.size_preset_id
    : typeof selectedImageModel?.defaults.sizePresetId === "string"
      ? selectedImageModel.defaults.sizePresetId
      : selectionSizePresets[0]?.id ?? capabilities.sizePresets[0]?.id;
  const currentGenerationInput: Record<string, unknown> | undefined = catalogSelectionReadyForInput
    ? {
      ...(buildImageBaseInput(effectiveDirectModeActive ? "direct" : "manual", undefined, true) as unknown as Record<string, unknown>),
      ...(effectiveDirectModeActive ? { directCompose: commandDraft } : {}),
    }
    : undefined;
  if (currentGenerationInput?.sizePresetId === "" && canonicalSizePresetId) currentGenerationInput.sizePresetId = canonicalSizePresetId;
  const currentGenerationInputFingerprint = currentGenerationInput ? generationInputFingerprint(currentGenerationInput) : undefined;
  const currentGenerationInputFingerprintRef = useRef<string>();
  currentGenerationInputFingerprintRef.current = currentGenerationInputFingerprint;

  // 最新のCreate draftを明示的に開いた時だけ取得する。生成関数は渡さない。
  useLayoutEffect(() => {
    if (!styleTuningDraftRef) return;
    const getter = (): StyleTuningDraft => ({
      imageRequest: buildImageBaseInput("manual", undefined, true),
      selection: selectedImageModel,
      blockedReason: usesFixedRecipe ? "固定RecipeではStyle tuningを開始できません。" : commandDraft.directives.length ? "Direct Compose素材を外してから開始してください。" : !modelReady ? "利用可能なNovelAI APIモデルを選択してください。" : undefined,
      costNotice: meteredConfirmationRequired ? "現在の設定はAnlasを消費する場合があります。次の2枚ごとに費用同意を確認します。" : undefined,
    });
    styleTuningDraftRef.current = getter;
    return () => { if (styleTuningDraftRef.current === getter) styleTuningDraftRef.current = undefined; };
  });

  /** Queue one ordinary Run per expanded wildcard prompt. Runs are not pinned
   * to the Project revision because each prompt differs from the saved one. */
  const submitWildcardBatch = async (items: WildcardBatchItem[]) => {
    const batchKey = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    let queued = 0;
    try {
      for (const [index, item] of items.entries()) {
        const base = buildImageBaseInput("manual", undefined, true);
        const settings = { ...(base.generationSettings ?? {}) } as Record<string, string | number | boolean>;
        const seedKey = Object.keys(settings).find((key) => /^seed$/i.test(key));
        if (seedKey) {
          if (item.seed === undefined) delete settings[seedKey];
          else settings[seedKey] = item.seed;
        }
        const { seed: _baseSeed, ...withoutSeed } = base;
        void _baseSeed;
        const input: ExtendedImageGenerationInput = {
          ...withoutSeed,
          ...(base.generationSettings ? { generationSettings: settings } : {}),
          prompt: item.prompt,
          ...(item.seed !== undefined && seedSupported ? { seed: item.seed } : {}),
          idempotencyKey: `image-wildcard-${batchKey}-${index}`,
        };
        const job = await apiClient.createGeneration(input);
        trackGenerationJob(job);
        queued += 1;
      }
      setNotice(`Queued ${queued} image${queued === 1 ? "" : "s"} from wildcard batch`);
    } catch (reason) {
      if (queued) setNotice(`Queued ${queued} of ${items.length} images before an error`);
      throw reason;
    }
  };

  const submit = async (ownershipPin?: CreationArtifactPin, suppressAssistantPin = false) => {
    if (!canGenerate) {
      setError(modelReady ? "Finish the required image settings and references before generating." : "Choose a verified Image Model before generating.");
      return;
    }
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    const input: ExtendedImageGenerationInput = {
      ...buildImageBaseInput(effectiveDirectModeActive ? "direct" : "manual", ownershipPin, suppressAssistantPin),
      idempotencyKey: `image-ui-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    };
    // Same request + same fixed seed while the previous one is pending or
    // was just queued: likely a double click. Warn, never block.
    const fingerprintSource = { ...input, directCompose: effectiveDirectModeActive ? commandDraft : undefined } as unknown as Record<string, unknown>;
    if (!allowDuplicateOnceRef.current && shouldWarnDuplicate(lastSubmittedRef.current, fingerprintSource)) {
      setBusy(false);
      setDuplicateWarning(true);
      return;
    }
    allowDuplicateOnceRef.current = false;
    setDuplicateWarning(false);
    const submittedFingerprint = generationFingerprint(fingerprintSource);
    try {
      if (effectiveDirectModeActive) {
        if (!variationProgramApiClient || !directProgramRevision || !directSchemaRevision) {
          throw new Error("Direct Compose is unavailable until its Prompt Program and Schema are provisioned.");
        }
        const preview = await variationProgramApiClient.createPreview({
            imageRequest: buildImageBaseInput("direct", ownershipPin, suppressAssistantPin),
          programRevisionId: directProgramRevision.programRevisionId,
          promptSchemaRevisionId: directSchemaRevision.promptSchemaRevisionId,
          sampleCount: 1,
          requestedPartySize: commandDraft.partySize,
          stageOverrides: buildDirectComposeStageOverrides(submittedCommandDraft, directProgramRevision.stages),
          idempotencyKey: `direct-compose-preview-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        });
        if (preview.combinations.length !== 1) throw new Error("Direct Compose must produce exactly one combination.");
        const result = await variationProgramApiClient.submitPreview(preview.previewId, {
          combinationIds: [preview.combinations[0].combinationId],
          idempotencyKey: `direct-compose-submit-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        });
        if (result.items.length !== 1 || !result.items[0]?.job) throw new Error("Direct Compose must enqueue exactly one image.");
        trackGenerationJob(result.items[0].job);
        lastSubmittedRef.current = { fingerprint: submittedFingerprint, submittedAt: Date.now(), status: result.items[0].job.status, jobId: result.items[0].job.id };
        setNotice(selectedAssetIds.length ? "Direct Compose reference generation added to the queue" : "Direct Compose generation added to the queue");
      } else {
        const job = await apiClient.createGeneration(input);
        trackGenerationJob(job);
        lastSubmittedRef.current = { fingerprint: submittedFingerprint, submittedAt: Date.now(), status: job.status, jobId: job.id };
        if (!ph3Selected && focusPlan && imageSemantics.inpaint?.assetId === focusPlan.cropAsset.assetId) {
          repairSequenceRunIdsRef.current.focusRunId = job.id;
          repairSequenceSessionRunIdsRef.current.add(job.id);
          if (repairSequenceEnabled) {
            const snapshot = createRepairSequenceSnapshot("focus_generation", focusPlan, job.id);
            if (snapshot) publishRepairSequenceSnapshot(snapshot);
          }
          setPendingFocusComposite({ jobId: job.id, plan: focusPlan });
          setNotice("Focus Inpaint added to the queue. The result is composited into a new version of the original when it finishes.");
        } else {
          setNotice(selectedAssetIds.length ? "Reference image generation added to the queue" : "Image generation added to the queue");
        }
      }
    } catch (reason: unknown) {
      setError(reason instanceof Error && !(reason instanceof StudioApiError) ? reason.message : generationError(reason));
    } finally {
      setBusy(false);
    }
  };

  const submitLatestRef = useRef<typeof submit>();
  submitLatestRef.current = submit;
  useEffect(() => {
    const pending = pendingPrimaryGenerateRef.current;
    if (!pending) return;
    const currentKey = projectArtifactKey;
    // A save callback may publish the returned revision on a later render.
    // Wait on the exact returned pin, but discard a manual document/revision
    // switch rather than treating any same-creation revision as our save.
    if (currentKey !== pending.artifactKey && currentKey !== pending.fromArtifactKey) {
      cancelPendingPrimaryGenerate("The saved Project revision is no longer active; Generate was not queued.");
      return;
    }
    // The owner may publish the returned revision on a later render. While
    // that boundary is still on the original revision, the local draft is
    // stable and a user edit is already terminal for this continuation.
    if (currentKey === pending.fromArtifactKey) {
      if (currentDraftContentFingerprint !== pending.draftContentFingerprint || draftMutationEpochRef.current !== pending.draftEpoch) {
        cancelPendingPrimaryGenerate("The Project draft changed while the saved revision was loading; Generate was not queued.");
      }
      return;
    }
    if (currentKey !== pending.artifactKey || hydratedProjectArtifactKey !== pending.artifactKey || hydratedProjectRepairSequenceKey !== pending.artifactKey || !activeCreationArtifact) {
      return;
    }
    if (currentDraftContentFingerprint !== pending.draftContentFingerprint || draftMutationEpochRef.current !== pending.draftEpoch) {
      cancelPendingPrimaryGenerate("The Project draft changed while the saved revision was loading; Generate was not queued.");
      return;
    }
    if (JSON.stringify(commandDraft) !== pending.commandDraftKey) {
      cancelPendingPrimaryGenerate("The Project draft changed while the saved revision was loading; Generate was not queued.");
      return;
    }
    if (pending.generationInputFingerprint && !currentGenerationInputFingerprintRef.current) return;
    if (pending.generationInputFingerprint && currentGenerationInputFingerprintRef.current !== pending.generationInputFingerprint) {
      cancelPendingPrimaryGenerate("The Project draft changed while the saved revision was loading; Generate was not queued.");
      return;
    }
    const transition = creationArtifactSaveTransition;
    const restoreEpoch = creationArtifactRestoreEpoch;
    const restoreKey = restoreEpoch === undefined
      ? undefined
      : `${activeCreationArtifact.id}:${activeCreationArtifact.revisionId}:${activeCreationArtifact.revisionChecksum}:${restoreEpoch}`;
    if (!transition
      || transition.artifactId !== pending.pin.artifactId
      || transition.previousRevisionId !== pending.previousRevisionId
      || transition.previousRevisionChecksum !== pending.previousRevisionChecksum
      || transition.nextRevisionId !== pending.pin.revisionId
      || transition.nextRevisionChecksum !== pending.pin.revisionChecksum
      || restoreEpoch !== transition.expectedRestoreEpoch
      || transition.expectedRestoreKey !== restoreKey) {
      cancelPendingPrimaryGenerate("The saved Project revision has no matching owner restore receipt; Generate was not queued.");
      return;
    }
    const focus = pending.focus;
    const persistedFocus = focus ? persistedFocusContinuationIdentity(activeCreationArtifact.settings) : undefined;
    const persistedFocusMatches = !focus || Boolean(persistedFocus
      && persistedFocus.sourceOutputVersionId === focus.sourceOutputVersionId
      && persistedFocus.sourceAssetId === focus.sourceAssetId
      && persistedFocus.sourceChecksum === focus.sourceChecksum
      && persistedFocus.maskAssetId === focus.maskAssetId
      && persistedFocus.maskChecksum === focus.maskChecksum);
    const focusPlanMatches = !focus || !focusPlan || (
      focusPlan.maskAssetId === focus.maskAssetId
      && focusPlan.maskChecksum === focus.maskChecksum
      && focusPlan.sourceAssetId === focus.sourceAssetId
      && focusPlan.sourceType === "output_version"
      && focusPlan.sourceId === focus.sourceOutputVersionId
    );
    const sourceOutputMatches = !focus || !serverAuthoritativeReadyOutput || (
      serverAuthoritativeReadyOutput.outputVersionId === focus.sourceOutputVersionId
      && serverAuthoritativeReadyOutput.assetId === focus.sourceAssetId
      && serverAuthoritativeReadyOutput.checksum === focus.sourceChecksum
    );
    const snapshotMatches = !focus || !repairSequenceSnapshot || (
      repairSequenceSnapshot.sourceOutputVersionId === focus.sourceOutputVersionId
      && repairSequenceSnapshot.sourceAssetId === focus.sourceAssetId
      && repairSequenceSnapshot.sourceChecksum === focus.sourceChecksum
      && repairSequenceSnapshot.maskAssetId === focus.maskAssetId
      && repairSequenceSnapshot.maskChecksum === focus.maskChecksum
    );
    if (focus && (restoredFocusSourceError || !persistedFocusMatches || !focusPlanMatches || !snapshotMatches || !sourceOutputMatches)) {
      cancelPendingPrimaryGenerate("The saved Focus source or mask changed while the revision was loading; Generate was not queued.");
      return;
    }
    if (focus && (!repairSequenceEnabled || !focusPlan)) {
      cancelPendingPrimaryGenerate("The Focus source or mask was cleared while the saved revision was loading; Generate was not queued.");
      return;
    }
    const expectedSourceReadyKey = focus
      ? `${pending.artifactKey}:${focus.sourceOutputVersionId}:${focus.sourceAssetId}:${focus.sourceChecksum}`
      : undefined;
    if (focus && !serverAuthoritativeReadyOutput && restoredFocusSourceReadyKeyRef.current === expectedSourceReadyKey) {
      cancelPendingPrimaryGenerate("The saved Focus source is no longer available; Generate was not queued.");
      return;
    }
    const currentOutput = explicitPreviewOutput ?? activeCreationArtifact.latestOutput;
    if (focus && !serverAuthoritativeReadyOutput && currentOutput && currentOutput.status !== "succeeded") {
      cancelPendingPrimaryGenerate("The saved Focus source is no longer available; Generate was not queued.");
      return;
    }
    const focusReady = !focus || (
      repairSequenceEnabled
      && focusPlan?.maskAssetId === focus.maskAssetId
      && focusPlan.maskChecksum === focus.maskChecksum
      && focusPlan.sourceAssetId === focus.sourceAssetId
      && focusPlan.sourceType === "output_version"
      && focusPlan.sourceId === focus.sourceOutputVersionId
      && serverAuthoritativeReadyOutput?.outputVersionId === focus.sourceOutputVersionId
      && serverAuthoritativeReadyOutput.assetId === focus.sourceAssetId
      && serverAuthoritativeReadyOutput.checksum === focus.sourceChecksum
      && imageSemantics.inpaint?.assetId === focusPlan.cropAsset.assetId
      && imageSemantics.inpaint.maskAssetId === focusPlan.cropMaskAsset.assetId
    );
    if (!focusReady || !canGenerate) {
      return;
    }
    pendingPrimaryGenerateRef.current = undefined;
    setPendingPrimaryGenerateKey(undefined);
    void (async () => {
      try {
        await submitLatestRef.current?.(pending.pin, true);
      } finally {
        pending.resolve();
      }
    })();
  }, [activeCreationArtifact, canGenerate, cancelPendingPrimaryGenerate, commandDraft, creationArtifactRestoreEpoch, creationArtifactSaveTransition, currentDraftContentFingerprint, currentGenerationInputFingerprint, draftMutationSignal, explicitPreviewOutput, focusPlan, hydratedProjectArtifactKey, hydratedProjectRepairSequenceKey, imageSemantics.inpaint, pendingPrimaryGenerateKey, projectArtifactKey, repairSequenceEnabled, repairSequenceSnapshot, restoredFocusSourceError, serverAuthoritativeReadyOutput]);

  /** Unified Project Generate boundary. Dirty semantic fields must be
   * committed through the artifact CAS endpoint before the Run is submitted;
   * a stale revision therefore fails closed without creating an artifact-
   * external Run. Clean Generate reuses the current revision pin directly. */
  const generatePrimary = async () => {
    if (primaryGenerateInFlightRef.current) return;
    primaryGenerateInFlightRef.current = true;
    try {
    if (!canGenerate) {
      setError(presetGenerationBlock ?? (modelReady ? "Complete the required image settings before generating." : (modelReason || "Image generation is unavailable; choose an available model or check Settings.")));
      return;
    }
    // Fixed-recipe Generate never saves or pins a Project revision.
    if (usesFixedRecipe) {
      await submit(undefined, true);
      return;
    }
    let ownershipPin = projectArtifactPin(activeCreationArtifact);
    if (activeCreationArtifact && artifactNeedsSave && onCreationArtifactSave) {
      const fromArtifactKey = projectArtifactKey;
      const saveDraftState = currentCreationState();
      const saveDraftFingerprint = creationDraftFingerprint(positivePrompt, saveDraftState);
      const saveDraftEpoch = draftMutationEpochRef.current;
      const savedFocus = repairSequenceEnabled && focusPlan?.maskChecksum ? {
        sourceOutputVersionId: focusPlan.sourceType === "output_version" ? focusPlan.sourceId : serverAuthoritativeReadyOutput?.outputVersionId ?? "",
        sourceAssetId: focusPlan.sourceAssetId,
        sourceChecksum: focusPlan.sourceChecksum,
        maskAssetId: focusPlan.maskAssetId,
        maskChecksum: focusPlan.maskChecksum,
      } satisfies FocusContinuationIdentity : undefined;
      let savedRevisionKey: string | undefined;
      setBusy(true);
      setError(undefined);
      setNotice("Saving the current Project revision before Generate…");
      try {
        const updated = await onCreationArtifactSave(activeCreationArtifact, positivePrompt.trim(), saveDraftState);
        ownershipPin = projectArtifactPin(updated);
        if (!ownershipPin) throw new Error("The saved Project revision did not return an ownership pin.");
        const key = projectArtifactIdentity(updated);
        if (!key) throw new Error("The saved Project revision did not return an ownership pin.");
        if (currentDraftFingerprintRef.current !== saveDraftFingerprint || draftMutationEpochRef.current !== saveDraftEpoch) {
          setNotice("The Project draft changed while saving; Generate was not queued. Review the latest draft and Generate again.");
          return;
        }
        if (savedFocus) {
          const returnedFocus = persistedFocusContinuationIdentity(updated.settings);
          const focusMatches = returnedFocus
            && returnedFocus.sourceOutputVersionId === savedFocus.sourceOutputVersionId
            && returnedFocus.sourceAssetId === savedFocus.sourceAssetId
            && returnedFocus.sourceChecksum === savedFocus.sourceChecksum
            && returnedFocus.maskAssetId === savedFocus.maskAssetId
            && returnedFocus.maskChecksum === savedFocus.maskChecksum;
          if (!focusMatches && key !== projectArtifactKey) {
            setNotice("The saved Project revision did not preserve the current Focus sequence; Generate was not queued.");
            return;
          }
        }
        artifactBaselineRef.current = { key, prompt: positivePrompt.trim(), negative: effectiveNegativePrompt };
        instructionDirtyRef.current = false;
        positiveDirtyRef.current = false;
        negativeDirtyRef.current = false;
        negativePromptRestoredRef.current = true;
        generationSettingsDirtyRef.current = false;
        imageSettingsDirtyRef.current = false;
        modelDirtyRef.current = false;
        // 旧revisionの表示中は編集中の参照を保持する。新revisionの
        // hydration境界が切り替わってからdirty状態を解除する。
        savedRevisionKey = key;
      } catch (reason: unknown) {
        if (reason instanceof StudioApiError && reason.status === 409) {
          setNotice("This Project revision changed elsewhere. Reload the creation before generating.");
        } else {
          setNotice(reason instanceof Error ? reason.message : "The Project revision could not be saved; Generate was not queued.");
        }
        return;
      } finally {
        setBusy(false);
      }
      if (savedRevisionKey) {
        // A save adapter may echo the already-active pin when no new CAS
        // revision was created.  There is no boundary to hydrate in that
        // case, so submit immediately instead of leaving a pending click
        // indistinguishable from a same-pin manual restore.
        if (savedRevisionKey === fromArtifactKey) {
          await submit(ownershipPin, true);
          return;
        }
        const pendingCompletion = new Promise<void>((resolve) => {
          const pending = {
            fromArtifactKey,
            previousRevisionId: activeCreationArtifact.revisionId,
            previousRevisionChecksum: activeCreationArtifact.revisionChecksum,
            artifactKey: savedRevisionKey!,
            pin: ownershipPin!,
            focus: savedFocus,
            draftContentFingerprint: creationDraftContentFingerprint(positivePrompt, saveDraftState),
            commandDraftKey: JSON.stringify(commandDraft),
            generationInputFingerprint: currentGenerationInputFingerprint,
            draftEpoch: saveDraftEpoch,
            ownerBoundaryTimer: undefined as number | undefined,
            resolve,
          };
          pendingPrimaryGenerateRef.current = pending;
          setPendingPrimaryGenerateKey(savedRevisionKey);
          // The owner normally publishes the returned revision in the same
          // save turn. Keep a short bounded wait for that render, then fail
          // closed if a legacy save bridge returned no owner boundary/receipt.
          pending.ownerBoundaryTimer = window.setTimeout(() => {
            if (pendingPrimaryGenerateRef.current === pending) {
              cancelPendingPrimaryGenerate("The saved Project revision was not selected by the owner; Generate was not queued.");
            }
          }, 5000);
        });
        setNotice("Waiting for the saved Project revision before Generate…");
        await pendingCompletion;
        return;
      }
    }
    if (activeCreationArtifact && !ownershipPin) {
      setNotice("The selected Project revision is unavailable; reload before generating.");
      return;
    }
    await submit(ownershipPin, false);
    } finally {
      primaryGenerateInFlightRef.current = false;
    }
  };
  const generatePrimaryLatestRef = useRef<() => void | Promise<void>>();
  generatePrimaryLatestRef.current = generatePrimary;

  const updateGenerationSetting = (id: string, value: string | number | boolean) => {
    markDraftMutation();
    generationSettingsDirtyRef.current = true;
    if (qwenComfy21Selected && id === "cfg" && selectedImageModel) qwenCfgEditedRef.current[selectedImageModel.imageModelSelectionId] = true;
    setGenerationSettings((current) => ({ ...current, [id]: value }));
    setError(undefined);
  };

  const updateRecommendationSwitches = (next: ImageRecommendationSwitches) => {
    markDraftMutation();
    generationSettingsDirtyRef.current = true;
    setRecommendationSwitches(next);
    setError(undefined);
  };

  const updateInstruction = (value: string) => {
    markDraftMutation();
    instructionDirtyRef.current = true;
    setInstruction(value);
    // The Assistant brief is intentionally independent from the final
    // generation prompt.  Only a successful Assistant turn updates the final
    // prompt; users can still edit that final prompt directly at any time.
    setError(undefined);
  };

  const applyMaskPhrasePreset = (phrase: string) => {
    const value = phrase.trim();
    if (!value) return;
    // Presets only paste into the existing natural-language instruction. They
    // do not create a mask, mutate the source, or submit a generation.
    updateInstruction(value);
    setNotice("Mask phrase pasted into Prompt / Instruction. Review it before continuing.");
  };

  const updatePositivePrompt = (value: string) => {
    markDraftMutation();
    positiveDirtyRef.current = true;
    setPositivePrompt(value);
    pendingPromptMutationRef.current = { value, source: "positive" };
    setPrompt(value);
    setError(undefined);
  };

  const appliedStyleTagsRef = useRef<string>();
  useEffect(() => {
    if (!pendingStyleTags || appliedStyleTagsRef.current === pendingStyleTags.id) return;
    appliedStyleTagsRef.current = pendingStyleTags.id;
    markDraftMutation();
    const value = [positivePrompt.trim(), pendingStyleTags.tags].filter(Boolean).join(", ");
    positiveDirtyRef.current = true;
    setPositivePrompt(value);
    pendingPromptMutationRef.current = { value, source: "positive" };
    setPrompt(value);
    if (pendingStyleTags.negativeTags) {
      negativeDirtyRef.current = true;
      setNegativePrompt(current => [current.trim(), pendingStyleTags.negativeTags].filter(Boolean).join(", "));
    }
    setError(undefined);
    setNotice("Style tuningのタグをCreateへ追加しました。生成は手動で行ってください。");
    onStyleTagsConsumed?.();
  }, [markDraftMutation, onStyleTagsConsumed, pendingStyleTags, positivePrompt, setPrompt]);

  const updateNegativePrompt = (value: string) => {
    markDraftMutation();
    negativeDirtyRef.current = true;
    setNegativePrompt(value);
    setError(undefined);
  };

  // Load settings restored from image metadata once the model catalog is
  // known, so only controls the selected model really exposes are applied.
  const metadataRestoreRef = useRef<{ payload: ImageMetadataProjection; modelSelectionId?: string; applied: boolean }>();
  useEffect(() => {
    if (!pendingMetadataRestore) return;
    if (metadataRestoreIsCurrent && !metadataRestoreIsCurrent(pendingMetadataRestore)) {
      metadataRestoreRef.current = { payload: pendingMetadataRestore, applied: true };
      onMetadataRestoreConsumed?.();
      return;
    }
    if (!capabilitiesLoaded && !catalogLoaded) return;
    const controls = selectedImageModel?.controls?.length ? selectedImageModel.controls : catalog.controls ?? [];
    const plan = planMetadataRestore(pendingMetadataRestore, { controls, capabilities: selectedImageModel?.structuredCapabilities, sizePresets: flux3KleinPresets.length ? flux3KleinPresets : capabilities.sizePresets, loraOptions: selectedImageModel?.loraOptions });
    const targetModelId = plan.modelSelectionId;
    if (metadataRestoreRef.current?.payload !== pendingMetadataRestore) metadataRestoreAppliedRef.current = undefined;
    // An explicit server model identity is fail-closed until the live catalog
    // has confirmed the exact available selection.  Never apply another
    // model's controls, prompt, negative, or preset snapshot as a fallback.
    if (targetModelId && !catalogLoaded) return;
    const targetModel = targetModelId ? catalog.selections.find(item => item.imageModelSelectionId === targetModelId) : undefined;
    const targetModelReady = Boolean(targetModel && targetModel.available && targetModel.issues.length === 0);
    const selectedModelId = selectedImageModel?.imageModelSelectionId;
    const previous = metadataRestoreRef.current;
    if (previous?.payload === pendingMetadataRestore && previous.applied) return;
    if (targetModelId && !targetModelReady) {
      metadataRestoreRef.current = { payload: pendingMetadataRestore, modelSelectionId: targetModelId, applied: true };
      setError(`The saved model selection ${targetModelId} is unavailable; Project settings were left unchanged.`);
      onMetadataRestoreConsumed?.();
      return;
    }
    if (targetModelReady && targetModelId && selectedModelId !== targetModelId) {
      metadataRestoreRef.current = { payload: pendingMetadataRestore, modelSelectionId: targetModelId, applied: false };
      modelDirtyRef.current = true;
      generationSettingsDirtyRef.current = true;
      requestedImageModelIdRef.current = targetModelId;
      setSelectedImageModelId(targetModelId);
      setError(undefined);
      return;
    }
    if (targetModelReady && targetModelId) requestedImageModelIdRef.current = targetModelId;
    const assistantHydrationKey = imageAssistantArtifact
      ? `${imageAssistantArtifact.artifactId}:${imageAssistantArtifact.currentRevisionId}:${imageAssistantArtifact.currentRevisionChecksum}`
      : activeCreationArtifact
        ? `${activeCreationArtifact.id}:${activeCreationArtifact.revisionId}:${activeCreationArtifact.revisionChecksum}`
        : undefined;
    if (plan.prompt !== undefined && projectArtifactKey) metadataRestoreAppliedRef.current = { key: projectArtifactKey, prompt: plan.prompt };
    if (assistantHydrationKey) hydratedAssistantRevisionRef.current = assistantHydrationKey;
    metadataRestoreRef.current = { payload: pendingMetadataRestore, modelSelectionId: targetModelId, applied: true };
    markDraftMutation();
    const historyIds = pendingMetadataRestore.input_asset_ids;
    const historyRoles = objectValue(pendingMetadataRestore.attachment_roles);
    const historyChecksums = objectValue(pendingMetadataRestore.input_asset_checksums);
    if ((pendingMetadataRestore as ImageMetadataProjection & { [TRUSTED_IMAGE_HISTORY]?: boolean })[TRUSTED_IMAGE_HISTORY] === true && Array.isArray(historyIds) && historyIds.every((id) => typeof id === "string" && (historyRoles[id] === "reference" || historyRoles[id] === "pose_structure") && typeof historyChecksums[id] === "string" && /^[a-f0-9]{64}$/i.test(historyChecksums[id] as string))) {
      assetsDirtyRef.current = true;
      setSelectedAssetIds(historyIds);
      setInputAssetRoles(Object.fromEntries(historyIds.map((id) => [id, String(historyRoles[id])])));
      setReferenceOrder(historyIds.map((id) => `asset:${id}`));
      referencePinsRef.current = Object.fromEntries(historyIds.map((id) => [id, { checksum: historyChecksums[id] as string, scopeKey: referenceScopeKey, artifactKey: projectArtifactKey, ownerScope: referenceOwnerScope }]));
      historyReferenceIdsRef.current = new Set(historyIds);
    }
    if (plan.prompt !== undefined) updatePositivePrompt(plan.prompt);
    if (plan.negativePrompt !== undefined) updateNegativePrompt(plan.negativePrompt);
    if (Object.keys(plan.settings).length || plan.sizePresetId) {
      generationSettingsDirtyRef.current = true;
      const restoredFluxPreset = plan.sizePresetId && flux3KleinPresets.find((item) => item.id === plan.sizePresetId);
      setGenerationSettings((current) => ({
        ...current,
        ...plan.settings,
        ...(plan.sizePresetId && !flux3KleinSelected ? { size_preset_id: plan.sizePresetId } : {}),
        ...(restoredFluxPreset ? { width: restoredFluxPreset.width, height: restoredFluxPreset.height } : {}),
      }));
    }
    if (plan.imageSave) {
      imageSettingsDirtyRef.current = true;
      imageSaveQualityExplicitRef.current = true;
      setImageSave(plan.imageSave);
    }
    if (plan.loras) {
      loraStackEditedRef.current = true;
      generationSettingsDirtyRef.current = true;
      setGenerationSettings((current) => writeImageLoraStack(current, plan.loras ?? []));
    }
    if (plan.recommendationSwitches) {
      generationSettingsDirtyRef.current = true;
      setRecommendationSwitches(plan.recommendationSwitches);
    }
    if (plan.recommendationPresetRefs) {
      generationSettingsDirtyRef.current = true;
      setRecommendationPresetRefs(plan.recommendationPresetRefs);
    }
    if (plan.recommendationPresetRefResources) {
      generationSettingsDirtyRef.current = true;
      setRecommendationPresetRefResources(plan.recommendationPresetRefResources);
    }
    if (plan.sizePresetId) {
      imageSettingsDirtyRef.current = true;
      setSizePresetId(plan.sizePresetId);
    }
    if (plan.imageSemantics !== undefined) {
      imageSettingsDirtyRef.current = true;
      const restoredInpaint = plan.imageSemantics.inpaint;
      const currentFocusBindingMatches = Boolean(focusPlan && restoredInpaint
        && restoredInpaint.assetId === focusPlan.cropAsset.assetId
        && restoredInpaint.maskAssetId === focusPlan.cropMaskAsset.assetId);
      // Metadata may carry a complete semantic envelope while the current
      // composer still owns a stale Focus/Body Repair macro-state.  Keep that
      // state only when the restored semantic inpaint binding proves the same
      // crop and crop-mask; the restored semantics themselves remain intact.
      const currentFocusState = Boolean(focusPlan || repairSequenceEnabled || repairSequenceSnapshotRef.current);
      if (currentFocusState && !currentFocusBindingMatches) cancelRepairSequenceRef.current?.();
      setImageSemantics(plan.imageSemantics);
    } else if (plan.characters) {
      imageSettingsDirtyRef.current = true;
      setImageSemantics((current) => ({ ...current, characters: plan.characters ?? [] }));
    }
    const skipped = [...plan.skipped];
    if (targetModelId && !targetModelReady) skipped.push(`Model selection ${targetModelId} (not available for this catalog)`);
    setNotice(`Loaded from image metadata: ${plan.restored.length ? plan.restored.join(", ") : "nothing"}.${skipped.length ? ` Not restored: ${skipped.join("; ")}.` : ""}`);
    onMetadataRestoreApplied?.({
      payload: pendingMetadataRestore,
      applied: true,
      modelSelectionId: targetModelId,
      artifactId: activeCreationArtifact?.id,
      revisionId: activeCreationArtifact?.revisionId,
      revisionChecksum: activeCreationArtifact?.revisionChecksum,
      assistantHydrationKey,
    });
    onMetadataRestoreConsumed?.();
  // eslint-disable-next-line react-hooks/exhaustive-deps -- apply once per restore payload
  }, [pendingMetadataRestore, capabilitiesLoaded, catalogLoaded, catalog, selectedImageModel]);

  const inlineUploadClient = apiClient as UploadCapableImageGenerationApiClient;
  const addInlineFiles = (
    files: File[],
    replaceId?: string,
    fixedRole?: string,
    preferredRole?: ImageAttachmentRole | "analysis",
    targetEngine?: "tagger" | "vision",
    referenceSubtype?: ImageReferenceSubtype,
    targetModelId?: string,
  ) => {
    const uploadModelId = selectedImageModelIdRef.current;
    const uploadModelRevision = modelRevisionRef.current;
    const uploadIsPh3 = ph3Selected;
    markDraftMutation();
    assetsDirtyRef.current = true;
    const images = files.filter((file) => file && typeof file.type === "string" && file.type.toLowerCase().startsWith("image/"));
    if (!images.length) {
      setError("画像ファイルのみ添付できます。");
      return;
    }
    const replacedAttachment = replaceId ? inlineAttachmentsRef.current.find((attachment) => attachment.id === replaceId) : undefined;
    const isAnalysis = preferredRole === "analysis" || replacedAttachment?.role === "analysis";
    const analysisEngine = targetEngine ?? (isAnalysis && replacedAttachment?.assetId ? imageContextEngineByAsset[replacedAttachment.assetId] : undefined);
    const isVibe = preferredRole === "vibe";
    const maxVibes = selectedImageModel?.structuredCapabilities?.maxVibes ?? 0;
    const availableVibeSlots = Math.max(0, maxVibes - imageSemantics.vibes.length);

    const recipeRole = !isAnalysis && usesFixedRecipe && fixedRecipe
      ? (fixedRole
        ?? pendingFixedSlotRole
        ?? (replaceId ? inlineAttachmentsRef.current.find((attachment) => attachment.id === replaceId)?.role : undefined)
        ?? fixedRecipe.inputSlots.find((slot) => !fixedSlotAssetByRole.get(slot.role))?.role)
      : undefined;
    if (usesFixedRecipe && !recipeRole && !isAnalysis) {
      setError("固定Recipeの枠は既に埋まっています。先に解除または差し替えてください。");
      return;
    }
    const supportsImageToImage = !ph3Selected && Boolean(selectedImageModel?.structuredCapabilities?.imageToImage) && !usesFixedRecipe;
    const replacing = replaceId ? inlineAttachmentsRef.current.find((attachment) => attachment.id === replaceId) : undefined;
    const replacingRole = recipeRole ?? (replacing?.assetId ? attachmentRoleForAsset(replacing.assetId, replacing.role) : replacing?.role);
    const replacingGeneric = replacingRole !== "image-to-image" && replacingRole !== "vibe";
    const availableGenericSlots = usesFixedRecipe
      ? 1
      : Math.max(0, maxReferenceAssets - (ph3Selected ? orderedReferenceKeys.length : selectedGenericInputAssetIds.length) + (replaceId && replacingGeneric ? 1 : 0));
    const existingBase = Boolean(imageSemantics.imageToImage);
    // A single dropped image naturally becomes Base/img2img when supported.
    // Additional files use the generic reference lane and therefore remain
    // bounded by the model's declared generic capacity.
    const availableSlots = isAnalysis
      ? images.length
      : isVibe
        ? availableVibeSlots
        : replaceId || usesFixedRecipe
          ? 1
          : Math.max(0, (supportsImageToImage && !existingBase ? 1 : 0) + availableGenericSlots);
    if (!isAnalysis && availableSlots <= 0) {
      if (isVibe) {
        setError(`スタイル / Vibe 画像は最大 ${maxVibes} 枚まで選択できます。`);
      } else {
        setError(supportsImageToImage ? `参照画像は最大 ${maxReferenceAssets} 枚まで選択できます。` : "選択中のモデルは参照画像に対応していません。");
      }
      return;
    }
    if (!isAnalysis && !replaceId && images.length > availableSlots) {
      setError(isVibe
        ? `このモデルではスタイル / Vibe 画像を最大 ${availableSlots} 枚まで指定できます。`
        : `このモデルでは画像を最大 ${availableSlots} 枚まで指定できます。`);
      return;
    }
    const accepted = isAnalysis ? images : images.slice(0, replaceId || usesFixedRecipe ? 1 : availableSlots);
    resetMeteredConfirmation();
    if (recipeRole && !isAnalysis) {
      const previousForRole = fixedSlotAssetByRole.get(recipeRole);
      if (previousForRole && previousForRole !== replacing?.assetId) {
        setSelectedAssetIds((current) => current.filter((id) => id !== previousForRole));
        setInputAssetRoles((roles) => {
          const next = { ...roles };
          delete next[previousForRole];
          return next;
        });
        setInlineAttachments((current) => {
          const removed = current.filter((item) => item.assetId === previousForRole || (item.role === recipeRole && item.id !== replaceId));
          removed.forEach((item) => revokeInlinePreviewUrl(item.previewUrl));
          return current.filter((item) => item.assetId !== previousForRole && !(item.role === recipeRole && item.id !== replaceId));
        });
      }
      setPendingFixedSlotRole(undefined);
    }
    const entries = accepted.map((file, index): InlineImageAttachment => ({
      id: replaceId && index === 0 ? replaceId : `inline-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      label: file.name || "Inline image",
      previewUrl: createInlinePreviewUrl(file),
      file,
      role: isAnalysis
        ? "analysis"
        : (recipeRole
          ?? (replaceId
            ? replacingRole ?? "reference"
            : preferredRole ?? (supportsImageToImage && !existingBase && index === 0 ? "image-to-image" : "reference"))),
      uploading: true,
    }));
    inlineAttachmentsRef.current = replaceId
      ? inlineAttachmentsRef.current.map((item) => item.id === replaceId ? entries[0] : item)
      : [...inlineAttachmentsRef.current, ...entries];
    if (replacing?.assetId) {
      clearFocusIfAssetRemoved(replacing.assetId);
      // Replacing a bound inline asset must not leave the old typed semantic
      // reference active while the new file is uploading.
      setInputAssetRoles((roles) => {
        const next = { ...roles };
        delete next[replacing.assetId!];
        return next;
      });
      setImageSemantics((current) => ({
        ...current,
        imageToImage: current.imageToImage?.assetId === replacing.assetId ? undefined : current.imageToImage,
        inpaint: current.inpaint && (current.inpaint.assetId === replacing.assetId || current.inpaint.maskAssetId === replacing.assetId) ? undefined : current.inpaint,
        vibes: current.vibes.filter((vibe) => vibe.assetId !== replacing.assetId),
      }));
    }
    setInlineAttachments((current) => {
      if (!replaceId) return [...current, ...entries];
      const old = current.find((item) => item.id === replaceId);
      if (old) revokeInlinePreviewUrl(old.previewUrl);
      return current.map((item) => item.id === replaceId ? entries[0] : item);
    });
    entries.forEach((entry) => {
      const uploadWithMetadata = inlineUploadClient.uploadAssetWithMetadata;
      const upload = inlineUploadClient.uploadAsset;
      if (!uploadWithMetadata && !upload) {
        setInlineAttachments((current) => current.map((item) => item.id === entry.id ? { ...item, uploading: false, error: "アップロード機能を利用できません。ライブラリから画像を選択してください。" } : item));
        return;
      }
      const uploadPromise = uploadWithMetadata
        ? uploadWithMetadata(entry.file!, entry.label)
        : upload!(entry.file!, entry.label).then((assetId) => ({ assetId, checksum: undefined, label: entry.label }));
      void uploadPromise.then(({ assetId, checksum, label }) => {
        if (!inlineAttachmentsRef.current.some((item) => item === entry)) return;
        if (!uploadIsPh3 && (selectedImageModelIdRef.current !== uploadModelId || modelRevisionRef.current !== uploadModelRevision)) {
          setInlineAttachments((current) => current.map((item) => item === entry ? { ...item, uploading: false, error: "モデルが変更されました。画像を選び直してください。" } : item));
          return;
        }
        if (!isAnalysis && recipeRole) {
          for (const [existingRole, existingId] of fixedSlotAssetByRole) {
            if (existingId === assetId && existingRole !== recipeRole) {
              setInlineAttachments((current) => current.map((item) => item.id === entry.id ? { ...item, uploading: false, error: "同じ画像を両方の固定Recipe枠に設定することはできません。" } : item));
              return;
            }
          }
        }
        setInlineAttachments((current) => current.map((item) => item.id === entry.id ? { ...item, assetId, checksum, label: label?.trim() || item.label, uploading: false, error: undefined, role: isAnalysis ? "analysis" : (recipeRole ?? item.role) } : item));
        onAssetChange?.({
          assetId,
          label: label?.trim() || entry.label,
          mediaType: "picture",
          mimeType: entry.file?.type || "image/*",
          state: "ready",
          checksum: checksum || "",
          contentUrl: /^ast_[A-Za-z0-9_-]+$/.test(assetId) ? `/api/v1/assets/${assetId}/content` : "",
        });
        if (entry.role === "analysis") {
          if (analysisEngine) {
            setImageContextEngineByAsset((current) => ({ ...current, [assetId]: analysisEngine }));
          }
        } else if (recipeRole) {
          assignFixedSlot(recipeRole, assetId);
        } else {
          setInputAssetRoles((current) => ({ ...current, [assetId]: canonicalImageAttachmentRole(entry.role ?? "reference") }));
          applyAttachmentRole(assetId, entry.role ?? "reference");
          if (referenceSubtype && targetModelId && targetModelId === selectedImageModelIdRef.current) {
            applyReferenceSubtypeSettings(referenceSubtype);
          }
        }
      }).catch(() => {
        setInlineAttachments((current) => current.map((item) => item.id === entry.id ? { ...item, uploading: false, error: "画像のアップロードに失敗しました。" } : item));
      });
    });
    setError(undefined);
  };

  const moveInlineAttachment = (id: string, direction: -1 | 1) => {
    markDraftMutation();
    assetsDirtyRef.current = true;
    const index = inlineAttachments.findIndex((item) => item.id === id);
    const neighbor = inlineAttachments[index + direction];
    if (index >= 0 && neighbor) {
      const next = [...orderedReferenceKeys];
      const from = next.indexOf(`inline:${id}`);
      const to = next.indexOf(`inline:${neighbor.id}`);
      if (from >= 0 && to >= 0) { [next[from], next[to]] = [next[to], next[from]]; setReferenceOrder(next); }
    }
    setInlineAttachments((current) => {
      const index = current.findIndex((item) => item.id === id);
      const target = index + direction;
      if (index < 0 || target < 0 || target >= current.length) return current;
      const next = [...current];
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
    setError(undefined);
  };

  const moveOrderedReference = (key: string, direction: -1 | 1) => {
    const index = orderedReferenceKeys.indexOf(key);
    const target = index + direction;
    if (index < 0 || target < 0 || target >= orderedReferenceKeys.length) return;
    const next = [...orderedReferenceKeys];
    [next[index], next[target]] = [next[target], next[index]];
    markDraftMutation();
    assetsDirtyRef.current = true;
    setReferenceOrder(next);
  };

  const removeInlineAttachment = (id: string) => {
    markDraftMutation();
    assetsDirtyRef.current = true;
    resetMeteredConfirmation();
    const removed = inlineAttachmentsRef.current.find((attachment) => attachment.id === id);
    inlineAttachmentsRef.current = inlineAttachmentsRef.current.filter((attachment) => attachment.id !== id);
    if (removed?.assetId) {
      clearFocusIfAssetRemoved(removed.assetId);
      setInputAssetRoles((roles) => {
        const next = { ...roles };
        delete next[removed.assetId!];
        return next;
      });
      setImageSemantics((current) => ({
        ...current,
        imageToImage: current.imageToImage?.assetId === removed.assetId ? undefined : current.imageToImage,
        inpaint: current.inpaint && (current.inpaint.assetId === removed.assetId || current.inpaint.maskAssetId === removed.assetId) ? undefined : current.inpaint,
        vibes: current.vibes.filter((vibe) => vibe.assetId !== removed.assetId),
      }));
    }
    setInlineAttachments((current) => {
      const entry = current.find((item) => item.id === id);
      if (entry) revokeInlinePreviewUrl(entry.previewUrl);
      return current.filter((item) => item.id !== id);
    });
    setError(undefined);
  };

  const renameInlineAttachment = async (attachment: InlineImageAttachment) => {
    const nextLabel = renameInlineValue.trim();
    if (!attachment.assetId || !nextLabel || renameInlineBusy) return;
    markDraftMutation();
    const rename = inlineUploadClient.renameAsset;
    if (!rename) {
      setError("Asset renaming is unavailable on this server; rename it from Library.");
      return;
    }
    setRenameInlineBusy(true);
    setError(undefined);
    try {
      const updated = await rename(attachment.assetId, nextLabel);
      setInlineAttachments((current) => current.map((item) => item.id === attachment.id ? { ...item, label: updated.label } : item));
      const existing = assets.find((item) => item.assetId === updated.assetId);
      if (existing) onAssetChange?.({ ...existing, label: updated.label, ...(updated.checksum ? { checksum: updated.checksum } : {}) });
      setRenamingInlineId(undefined);
      setNotice(`Asset renamed to ${updated.label}`);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "The asset name could not be saved.");
    } finally {
      setRenameInlineBusy(false);
    }
  };

  const applyReferenceSubtypeSettings = (subtype: ImageReferenceSubtype) => {
    markDraftMutation();
    generationSettingsDirtyRef.current = true;
    setGenerationSettings((current) => {
      const next: Record<string, unknown> = { ...current };
      if (subtype === "snapref") {
        next.reference_mode = modelControls.find((control) => control.id === "reference_mode")?.options?.some((option) => option.value === "anima_snapref_v2s" && option.enabled !== false) && current.reference_mode !== "anima_snapref_char"
          ? "anima_snapref_v2s" : "anima_snapref_char";
        delete next.reference_patch_id;
      } else if (subtype === "anima_adapter_v2") {
        next.reference_mode = "anima_ref_adapter_v2";
        delete next.reference_patch_id;
      } else if (subtype === "animaref") {
        next.reference_mode = "anima_lllite";
        next.reference_patch_id = "anima_kawai_inpaint_lllite";
      } else if (subtype === "anytest") {
        next.reference_mode = "anima_lllite";
        next.reference_patch_id = "anima_lllite_v1";
      } else if (subtype === "reference" || subtype === "vibe") {
        if (next.reference_mode === "anima_snapref_char" || next.reference_mode === "anima_snapref_v2s" || next.reference_mode === "anima_lllite" || next.reference_mode === "anima_ref_adapter_v2") {
          delete next.reference_mode;
        }
        delete next.reference_patch_id;
      }
      return normalizeImageSettings(next as Record<string, string | number | boolean>, modelControls);
    });
  };

  const handleInitiateImageInput = (files: File[]) => {
    const images = files.filter((file) => file && typeof file.type === "string" && file.type.toLowerCase().startsWith("image/"));
    if (!images.length) {
      if (files.length > 0) {
        setError("画像ファイルのみ添付できます。");
      }
      return;
    }
    if (ph3Selected) { addInlineFiles(images, undefined, undefined, "reference"); return; }
    setPendingPurposeFiles(images);
  };

  const handleApplyDropPurpose = (decision: ImageDropPurposeDecision) => {
    const files = pendingPurposeFiles;
    setPendingPurposeFiles(null);
    if (!files || !files.length) return;

    if (decision.purpose === "material") {
      if (!variationProgramApiClient || !inlineUploadClient.uploadAssetWithMetadata) { setError("素材登録には Asset のアップロードと checksum が必要です。"); return; }
      if (files.length !== 1) { setError("素材の初期画像は1枚選択してください。追加画像は編集画面で指定できます。"); return; }
      const file = files[0];
      void inlineUploadClient.uploadAssetWithMetadata(file, file.name).then(({ assetId, checksum, label }) => {
        if (!checksum) throw new Error("画像の checksum を取得できませんでした。");
        const asset: LibraryAsset = { assetId, checksum, label: label || file.name, mediaType: "picture", mimeType: file.type, state: "ready", contentUrl: `/api/v1/assets/${encodeURIComponent(assetId)}/content` };
        onAssetChange?.(asset);
        setMaterialDraft({ asset, category: decision.materialCategory ?? "character" });
      }).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "画像をアップロードできませんでした。"));
      return;
    }

    if ((decision.purpose === "image-to-image" || decision.purpose === "inpaint") && files.length !== 1) {
      setError("元画像は1枚だけ選択してください。");
      return;
    }

    if (decision.purpose === "tag-estimation") {
      const targetEngine = decision.tagEstimationEngine ?? "tagger";
      addInlineFiles(files, undefined, undefined, "analysis", targetEngine);
      setNotice(targetEngine === "vision"
        ? "画像を登録しました。「キャプション抽出」から解析できます。"
        : "画像を登録しました。「タグ抽出」から解析できます。");
      return;
    }

    if (decision.purpose === "reference") {
      const subtype = decision.referenceSubtype ?? "reference";
      const isVibe = subtype === "vibe";
      const targetRole = isVibe ? "vibe" : "reference";
      const targetModelId = selectedImageModel?.imageModelSelectionId;

      if (isVibe) {
        const maxVibes = selectedImageModel?.structuredCapabilities?.maxVibes ?? 0;
        const availableVibeSlots = Math.max(0, maxVibes - imageSemantics.vibes.length);
        if (availableVibeSlots <= 0) {
          setError(`スタイル / Vibe 画像は最大 ${maxVibes} 枚まで選択できます。`);
          return;
        }
        if (files.length > availableVibeSlots) {
          setError(`スタイル / Vibe 画像は最大 ${availableVibeSlots} 枚まで指定できます。`);
          return;
        }
      } else {
        const availableGenericSlots = usesFixedRecipe
          ? 1
          : Math.max(0, maxReferenceAssets - selectedGenericInputAssetIds.length);
        if (availableGenericSlots <= 0) {
          setError(maxReferenceAssets > 0
            ? `参照画像は最大 ${maxReferenceAssets} 枚まで選択できます。`
            : "選択中のモデルは参照画像に対応していません。");
          return;
        }
        if (files.length > availableGenericSlots) {
          setError(`このモデルでは参照画像を最大 ${availableGenericSlots} 枚まで指定できます。`);
          return;
        }
      }

      addInlineFiles(files, undefined, undefined, targetRole, undefined, subtype, targetModelId);
      return;
    }

    if (decision.purpose === "image-to-image") {
      addInlineFiles(files, undefined, undefined, "image-to-image");
      return;
    }

    if (decision.purpose === "inpaint") {
      addInlineFiles(files, undefined, undefined, "inpaint");
      return;
    }
  };

  const onPasteAttachment = (event: React.ClipboardEvent<HTMLElement>) => {
    const clipboard = event.clipboardData;
    const itemFiles = Array.from(clipboard?.items ?? []).map((item) => item.kind === "file" ? item.getAsFile() : null).filter((file): file is File => Boolean(file));
    const clipboardFiles = Array.from(clipboard?.files ?? []);
    const files = clipboardFiles.length ? clipboardFiles : itemFiles;
    if (!files.length) return;
    event.preventDefault();
    event.stopPropagation();
    handleInitiateImageInput(files);
  };

  const onDropAttachment = (event: React.DragEvent<HTMLElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(false);
    const files = Array.from(event.dataTransfer.files);
    if (!files.length && Array.from(event.dataTransfer.types ?? []).some((type) => type === "text/uri-list" || type === "text/plain")) {
      setError("External URLs are not accepted as image attachments. Drop an image file or paste image pixels.");
      return;
    }
    handleInitiateImageInput(files);
  };

  /** A successful Assistant turn is itself the commit point for the final
   * prompt.  Generate remains a separate explicit action; there is no
   * proposal/apply/discard step in the image composer. */
  const updateFinalPromptFromAssistant = (result: ImagePromptAssistantResult) => {
    markDraftMutation();
    positiveDirtyRef.current = true;
    negativeDirtyRef.current = true;
    setPositivePrompt(result.positive);
    setNegativePrompt(result.negative);
    pendingPromptMutationRef.current = { value: result.positive, source: "positive" };
    setPrompt(result.positive);
    setNotice("Assistant updated the final prompt. Generate when ready.");
  };

  const runPromptAssistant = async () => {
    const optimize = promptAssistant?.onOptimize;
    if (!optimize) return;
    setAssistantEditing(true);
    assistantResultAwaitingRef.current = true;
    setError(undefined);
    try {
      const targetPromptProfileId = promptProfileRulesEnabled && selectedImageModel ? resolveImagePromptProfileId(selectedImageModel) : undefined;
      const referenceModeControl = modelControls.find((control) => control.id === "reference_mode");
      const referenceMode = referenceModeControl ? String(resolveImageControlValue(referenceModeControl, generationSettings.reference_mode ?? referenceModeControl.defaultValue ?? "")) : "";
      const referencePatchControl = modelControls.find((control) => control.id === "reference_patch_id");
      const referencePatch = referencePatchControl ? String(resolveImageControlValue(referencePatchControl, generationSettings.reference_patch_id ?? referencePatchControl.defaultValue ?? "")) : "";
      const activeReferenceModes = [referenceMode, referenceMode === "anima_lllite" && referencePatch === "anima_kawai_inpaint_lllite" ? referencePatch : "", preciseReferenceSupported ? "nai_precise_reference" : "", kaloscopeReferenceSelection && selectedImageModel?.workflowKey?.startsWith("builtin_moss_") ? "kaloscope_style" : ""].filter(Boolean);
      const result = await optimize({ instruction: instruction.trim(), positive: positivePrompt, negative: effectiveNegativePrompt, imageModelSelectionId: selectedImageModelId || undefined, ...(targetPromptProfileId ? { targetPromptProfileId } : {}), reOptimize: Boolean(assistantResultRef.current), materialBindings: [...materialBindings, ...instructionBindings.filter((binding) => !materialBindings.some((item) => item.component_id === binding.component_id))], activeReferenceModes });
      if (result) {
        assistantResultKeyRef.current = `${result.revisionId ?? ""}:${result.positive}:${result.negative}`;
        assistantResultAwaitingRef.current = false;
        setAssistantResult(result);
        updateFinalPromptFromAssistant(result);
      }
    } catch {
      assistantResultAwaitingRef.current = false;
      setError("Prompt Assistant could not optimize this prompt yet.");
    } finally {
      setAssistantEditing(false);
    }
  };

  useLayoutEffect(() => {
    if (!primaryGenerateRef) return;
    const handler = () => generatePrimaryLatestRef.current?.();
    primaryGenerateRef.current = handler;
    return () => {
      // A parent may rebind the same ref while a sibling composer mounts. Do
      // not clear the newer owner when this instance unmounts.
      if (primaryGenerateRef.current === handler) primaryGenerateRef.current = undefined;
    };
  }, [primaryGenerateRef]);
  useLayoutEffect(() => {
    if (!inpaintBridgeRef && !onInpaintBridgeChange) return;
    const browserTransport = selectedImageModel?.transport === "browser";
    const inpaintMode = ph3Selected ? "unsupported" : selectedImageModel?.structuredCapabilities?.inpaintMode;
    const uploadAvailable = typeof inlineUploadClient.uploadAsset === "function" || typeof inlineUploadClient.uploadAssetWithMetadata === "function";
    const supported = Boolean(selectedImageModel && !browserTransport && inpaintMode && inpaintMode !== "unsupported" && uploadAvailable && serverAuthoritativeReadyOutput);
    const reason = !selectedImageModel
      ? "Choose an Image Model before Inpaint."
      : browserTransport
        ? "Native mask editing is unavailable for browser image generation."
        : !inpaintMode || inpaintMode === "unsupported"
          ? "The selected model does not support inpaint."
          : uploadAvailable
            ? serverAuthoritativeReadyOutput
              ? undefined
              : "A current succeeded image output with canonical identity, dimensions, checksum, and protected media route is required before Inpaint."
            : "Mask upload is unavailable; Inpaint cannot change the semantic request.";
    const applyMask = async (file: File, sourceAssetId: string) => {
      if (!supported) throw new Error(reason || "Inpaint is unavailable for the selected model.");
      markDraftMutation();
      const currentOutput = serverAuthoritativeReadyOutputRef.current;
      if ((!isServerAuthoritativeReadyImageOutput(currentOutput) && !isVerifiedVideoFrameReadyImageOutput(currentOutput)) || sourceAssetId !== currentOutput?.assetId) throw new Error("The current succeeded image output is unavailable or stale.");
      if (!sourceAssetId) throw new Error("The source output has no Asset identity.");
      const bindingIdentity = inpaintBindingIdentityRef.current;
      const uploadWithMetadata = inlineUploadClient.uploadAssetWithMetadata;
      const upload = inlineUploadClient.uploadAsset;
      const uploaded = uploadWithMetadata
        ? await uploadWithMetadata(file, "Inpaint mask")
        : { assetId: await upload!(file, "Inpaint mask"), checksum: "", label: "Inpaint mask" };
      if (inpaintBindingIdentityRef.current !== bindingIdentity || serverAuthoritativeReadyOutputRef.current?.outputVersionId !== currentOutput.outputVersionId || serverAuthoritativeReadyOutputRef.current?.runId !== currentOutput.runId || serverAuthoritativeReadyOutputRef.current?.assetId !== currentOutput.assetId || serverAuthoritativeReadyOutputRef.current?.checksum !== currentOutput.checksum) throw new Error("マスク保存中に作品・モデル・選択画像が変わりました。現在の画像で指定し直してください。");
      if (!/^[a-f0-9]{64}$/i.test(uploaded.checksum)) throw new Error("マスクのchecksumが確認できません。保存し直してください。");
      uploadedMaskPinRef.current = { reference_id: uploaded.assetId, checksum: uploaded.checksum, role: "mask", source_type: "asset" };
      if (dimensionControlsSelected) {
        generationSettingsDirtyRef.current = true;
        setGenerationSettings(current => ({ ...current, width: currentOutput.width, height: currentOutput.height }));
      }
      onAssetChange?.({
        assetId: uploaded.assetId,
        label: uploaded.label?.trim() || "Inpaint mask",
        mediaType: "picture",
        mimeType: file.type || "image/png",
        state: "ready",
        checksum: uploaded.checksum || "",
        width: currentOutput.width, height: currentOutput.height,
        contentUrl: /^ast_[A-Za-z0-9_-]+$/.test(uploaded.assetId) ? `/api/v1/assets/${uploaded.assetId}/content` : "",
      });
      imageSettingsDirtyRef.current = true;
      assetsDirtyRef.current = true;
      setImageSemantics((current) => ({
        ...current,
        imageToImage: undefined,
        inpaint: { assetId: sourceAssetId, maskAssetId: uploaded.assetId, addOriginalImage: true },
      }));
    };
    const detectMask = async (instruction: string, signal?: AbortSignal): Promise<CreationArtifactDraftState> => {
      const target = segmentationTarget(instruction);
      const state = currentCreationStateRef.current;
      if (!state) throw new Error("現在の制作設定を準備しています。もう一度送信してください。");
      if (!target) return state; // 「選択範囲」は手動の明示マスクを尊重する。
      markDraftMutation();
      if (!supported || !imageToolsApiClient?.getRun || !apiClient.cancelGeneration) throw new Error(reason || "このモデルでは自然言語の領域認識を利用できません。Inpaint対応モデルを選んでください。");
      const source = serverAuthoritativeReadyOutputRef.current;
      if (!source) throw new Error("領域認識する画像を選択してください。");
      const settings = state.settings ?? {};
      const previous = settings.preview_conversation_context as { semantic_target?: string } | undefined;
      const existing = (settings.image_semantics as ImageGenerationSemantics | undefined)?.inpaint;
      if (previous?.semantic_target === target && existing?.assetId === source.assetId && state.references?.some(pin => pin.reference_id === existing.maskAssetId && pin.role === "mask")) return state;
      const identity = inpaintBindingIdentityRef.current;
      const key = `${identity}:${target}`;
      if (semanticMaskAttemptRef.current?.key !== key) semanticMaskAttemptRef.current = { key, idempotencyKey: `semantic-mask-${crypto.randomUUID()}` };
      const attempt = semanticMaskAttemptRef.current;
      const ensureCurrent = () => { if (signal?.aborted || identity !== inpaintBindingIdentityRef.current) throw new Error("領域認識が停止されたか、画像・作品・モデルが変更されました。"); };
      ensureCurrent();
      if (!attempt.runId) attempt.runId = (await imageToolsApiClient.createRun({ sourceType: "asset", sourceId: source.assetId, sourceChecksum: source.checksum, operation: "semantic_mask", parameters: { target }, idempotencyKey: attempt.idempotencyKey })).runId;
      const cancel = () => { void apiClient.cancelGeneration!(attempt.runId!).catch(() => undefined); };
      signal?.addEventListener("abort", cancel, { once: true });
      try {
        for (let count = 0; count < 240; count++) {
          ensureCurrent();
          const run = await imageToolsApiClient.getRun(attempt.runId);
          if (["failed", "cancelled", "quarantined"].includes(run.status)) { semanticMaskAttemptRef.current = undefined; throw new Error("指定対象の領域認識に失敗しました。対象を具体的に指定するか手動マスクで補助してください。"); }
          if (run.status === "succeeded") {
            const assetId = run.outputAssetIds[0];
            if (!assetId) throw new Error("領域認識のマスクAssetがありません。");
            const metadata = await imageToolsApiClient.inspect({ sourceType: "asset", sourceId: assetId });
            ensureCurrent();
            if (metadata.assetId !== assetId || !/^[a-f0-9]{64}$/i.test(metadata.checksum) || Number(metadata.metadata.width) !== source.width || Number(metadata.metadata.height) !== source.height) throw new Error("領域認識のマスク参照・寸法が一致しません。");
            const pin: GenerationReferencePin = { source_type: "asset", reference_id: assetId, checksum: metadata.checksum, role: "mask" };
            const sourcePin: GenerationReferencePin = { source_type: "asset", reference_id: source.assetId, checksum: source.checksum, role: "inpaint" };
            uploadedMaskPinRef.current = pin;
            const inpaint = { assetId: source.assetId, maskAssetId: assetId, addOriginalImage: true };
            imageSettingsDirtyRef.current = true; assetsDirtyRef.current = true; generationSettingsDirtyRef.current = true;
            setImageSemantics(current => ({ ...current, imageToImage: undefined, inpaint }));
            setGenerationSettings(current => ({ ...current, width: source.width, height: source.height }));
            onAssetChange?.({ assetId, checksum: metadata.checksum, label: `認識マスク · ${target}`, mediaType: "picture", mimeType: "image/png", state: "ready", width: source.width, height: source.height, contentUrl: `/api/v1/assets/${assetId}/content` });
            return { ...state, references: [...(state.references ?? []).filter(ref => ref.reference_id !== source.assetId && ref.role !== "mask"), sourcePin, pin], settings: { ...settings, width: source.width, height: source.height, image_semantics: { ...(settings.image_semantics as object), imageToImage: undefined, inpaint }, preview_conversation_context: { kind: "image", edit_scope: "masked", semantic_target: target, target_reference: sourcePin } } };
          }
          await new Promise(resolve => setTimeout(resolve, 1000));
        }
        throw new Error("領域認識が時間内に完了しませんでした。");
      } catch (error) { cancel(); throw error; }
      finally { signal?.removeEventListener("abort", cancel); }
    };
    const focusAvailable = supported && Boolean(serverAuthoritativeReadyOutput?.outputVersionId) && typeof imageToolsApiClient?.prepareFocusInpaint === "function" && typeof imageToolsApiClient?.createRun === "function";
    const applyFocusMask = async (file: File, sourceAssetId: string, settings: FocusInpaintSettings) => {
      if (!focusAvailable || !imageToolsApiClient?.prepareFocusInpaint) throw new Error(reason || "Focus Inpaint is unavailable for the selected model.");
      markDraftMutation();
      const currentOutput = serverAuthoritativeReadyOutputRef.current;
      if (!isServerAuthoritativeReadyImageOutput(currentOutput) || sourceAssetId !== currentOutput.assetId) throw new Error("The current succeeded image output is unavailable or stale.");
      const bindingIdentity = inpaintBindingIdentityRef.current;
      setRestoredFocusSourceError(undefined);
      const uploadWithMetadata = inlineUploadClient.uploadAssetWithMetadata;
      const upload = inlineUploadClient.uploadAsset;
      const uploaded = uploadWithMetadata
        ? await uploadWithMetadata(file, "Focus Inpaint mask")
        : { assetId: await upload!(file, "Focus Inpaint mask"), checksum: "", label: "Focus Inpaint mask" };
      if (inpaintBindingIdentityRef.current !== bindingIdentity || serverAuthoritativeReadyOutputRef.current?.outputVersionId !== currentOutput.outputVersionId || serverAuthoritativeReadyOutputRef.current?.runId !== currentOutput.runId || serverAuthoritativeReadyOutputRef.current?.assetId !== currentOutput.assetId || serverAuthoritativeReadyOutputRef.current?.checksum !== currentOutput.checksum) throw new Error("マスク保存中に作品・モデル・選択画像が変わりました。現在の画像で指定し直してください。");
      if (!/^[a-f0-9]{64}$/i.test(uploaded.checksum)) throw new Error("マスクのchecksumが確認できません。保存し直してください。");
      const prepared = await imageToolsApiClient.prepareFocusInpaint({
        sourceType: "output_version",
        sourceId: currentOutput.outputVersionId!,
        maskAssetId: uploaded.assetId,
        contextMargin: settings.contextMargin,
        targetMegapixels: settings.targetMegapixels,
        ...(settings.scaleFactor === undefined ? {} : { scaleFactor: settings.scaleFactor }),
        maskExpand: settings.maskExpand,
      });
      const latestOutput = serverAuthoritativeReadyOutputRef.current;
      if (inpaintBindingIdentityRef.current !== bindingIdentity || !isServerAuthoritativeReadyImageOutput(latestOutput) || latestOutput.outputVersionId !== currentOutput.outputVersionId || latestOutput.runId !== currentOutput.runId || latestOutput.assetId !== currentOutput.assetId || latestOutput.checksum !== currentOutput.checksum) throw new Error("The current succeeded image output changed while Focus Inpaint was preparing.");
      if (prepared.sourceType !== "output_version" || prepared.sourceId !== currentOutput.outputVersionId || prepared.sourceAssetId !== currentOutput.assetId || prepared.sourceChecksum !== currentOutput.checksum) throw new Error("The Focus Inpaint crop does not belong to the current output.");
      if (dimensionControlsSelected && (!localDimensionValueValid(prepared.targetWidth, localWidthControl) || !localDimensionValueValid(prepared.targetHeight, localHeightControl) || (selectedImageModel?.transport === "local" && (prepared.targetWidth % 8 !== 0 || prepared.targetHeight % 8 !== 0)))) {
        throw new Error("Focus dimensions exceed the selected model's size or alignment constraints.");
      }
      repairSequenceSourceOutputRef.current = currentOutput;
      repairSequenceSourceBoundaryRef.current = projectArtifactKeyRef.current;
      for (const [asset, label] of [[prepared.cropAsset, "Focus Inpaint crop"], [prepared.cropMaskAsset, "Focus Inpaint crop mask"]] as const) {
        onAssetChange?.({ assetId: asset.assetId, label, mediaType: "picture", mimeType: "image/png", state: "ready", checksum: asset.checksum, width: asset.width, height: asset.height, contentUrl: `/api/v1/assets/${asset.assetId}/content` });
      }
      imageSettingsDirtyRef.current = true;
      assetsDirtyRef.current = true;
      const nextFocusPlan = { ...prepared, requestedSettings: { ...settings }, feather: settings.feather, maskExpand: settings.maskExpand, maskChecksum: uploaded.checksum || undefined };
      setFocusPlan(nextFocusPlan);
      if (repairSequenceEnabled) {
        const snapshot = createRepairSequenceSnapshot("focus_prepare", nextFocusPlan);
        if (snapshot) publishRepairSequenceSnapshot(snapshot);
      }
      setImageSemantics((current) => ({
        ...current,
        imageToImage: undefined,
        inpaint: { assetId: prepared.cropAsset.assetId, maskAssetId: prepared.cropMaskAsset.assetId, addOriginalImage: true, ...(selectedImageModel?.structuredCapabilities?.inpaintStrength && settings.strength !== undefined ? { strength: settings.strength } : {}) },
      }));
      // Generate the enlarged crop at its prepared dimensions.
      const matchingPreset = capabilities.sizePresets.find((preset) => preset.width === prepared.targetWidth && preset.height === prepared.targetHeight);
      if (dimensionControlsSelected) {
        generationSettingsDirtyRef.current = true;
        setGenerationSettings((current) => ({ ...current, width: prepared.targetWidth, height: prepared.targetHeight }));
      } else if (matchingPreset && selectedImageModel?.transport !== "browser") {
        generationSettingsDirtyRef.current = true;
        setSizePresetId(matchingPreset.id);
        setGenerationSettings((current) => ({ ...current, size_preset_id: matchingPreset.id }));
      } else if (capabilities.customSize && selectedImageModel?.transport !== "browser" && !dimensionControlsSelected) {
        // A custom size may be metered; the existing confirmation gate applies.
        generationSettingsDirtyRef.current = true;
        setSizePresetId("custom");
        setCustomWidth(String(prepared.targetWidth));
        setCustomHeight(String(prepared.targetHeight));
        setGenerationSettings((current) => ({ ...current, size_preset_id: "custom", accept_metered_generation: false }));
        setMeteredConfirmed(false);
      }
    };
    const bridge: MediaFirstInpaintBridge = { supported, focusStrengthSupported: selectedImageModel?.structuredCapabilities?.inpaintStrength === true, sourceOutput: serverAuthoritativeReadyOutput, reason, applyMask, detectMask, ...(focusAvailable ? { applyFocusMask } : { focusReason: supported ? "Focus Inpaint needs the Image Tools service and a canonical OutputVersion." : reason }) };
    if (inpaintBridgeRef) inpaintBridgeRef.current = bridge;
    onInpaintBridgeChange?.(bridge);
    return () => {
      if (inpaintBridgeRef && inpaintBridgeRef.current === bridge) inpaintBridgeRef.current = undefined;
      onInpaintBridgeChange?.(undefined);
    };
  }, [apiClient, capabilities.customSize, capabilities.sizePresets, createRepairSequenceSnapshot, imageToolsApiClient, inpaintBridgeRef, inlineUploadClient.uploadAsset, inlineUploadClient.uploadAssetWithMetadata, dimensionControlsSelected, markDraftMutation, onAssetChange, onInpaintBridgeChange, ph3Selected, publishRepairSequenceSnapshot, repairSequenceEnabled, selectedImageModel, serverAuthoritativeReadyOutput, localWidthControl, localHeightControl]);
  // A different inpaint source (manual reference edit, clear) ends Focus mode.
  useEffect(() => {
    // During a Project reload the semantic state hydrates after the persisted
    // Focus plan. An as-yet-unset inpaint asset is not a source change.
    if (focusPlan && imageSemantics.inpaint?.assetId && imageSemantics.inpaint.assetId !== focusPlan.cropAsset.assetId) cancelRepairSequenceRef.current?.();
  }, [focusPlan, imageSemantics.inpaint?.assetId]);
  useEffect(() => {
    if (activeGenerationJob && lastSubmittedRef.current?.jobId === activeGenerationJob.id) lastSubmittedRef.current = { ...lastSubmittedRef.current, status: activeGenerationJob.status };
  }, [activeGenerationJob]);
  const waitForCompositeRun = useCallback(async (runId: string, signal: AbortSignal) => {
    if (!imageToolsApiClient?.getRun) throw new Error("Image Tools cannot verify the Focus composite Run.");
    for (let attempt = 0; attempt < 240; attempt += 1) {
      if (signal.aborted) throw new DOMException("The repair sequence was cancelled.", "AbortError");
      const run = await imageToolsApiClient.getRun(runId);
      if (["succeeded", "failed", "cancelled", "quarantined"].includes(run.status)) return run;
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(resolve, 750);
        signal.addEventListener("abort", () => { window.clearTimeout(timer); reject(new DOMException("The repair sequence was cancelled.", "AbortError")); }, { once: true });
      });
    }
    throw new Error("Focus composite did not finish in time.");
  }, [imageToolsApiClient]);

  const startRepairSequenceAfterComposite = useCallback(async ({ plan, focusRunId, focusCompositeRunId, resumePlan }: { plan: FocusInpaintPreparation & { feather: number; maskExpand: number; maskChecksum?: string }; focusRunId?: string; focusCompositeRunId: string; resumePlan?: BodyRepairPlan }) => {
    if (!repairSequenceEnabled || !repairSequenceApiClient || !serverAuthoritativeReadyOutput?.outputVersionId || !plan.maskChecksum || !apiClient.generateBodyRepair) return;
    const sourceOutputVersionId = serverAuthoritativeReadyOutput.outputVersionId;
    const idempotencyKey = repairSequenceIdempotencyRef.current ?? createRepairSequenceIdempotencyKey();
    const startedKey = `${idempotencyKey}:${focusCompositeRunId}`;
    if (repairSequenceStartedKeyRef.current === startedKey) return;
    repairSequenceStartedKeyRef.current = startedKey;
    const trustedFocusRunId = focusRunId && repairSequenceSessionRunIdsRef.current.has(focusRunId) ? focusRunId : undefined;
    const trustedFocusCompositeRunId = repairSequenceSessionRunIdsRef.current.has(focusCompositeRunId) ? focusCompositeRunId : undefined;
    repairSequenceRunIdsRef.current = {
      ...repairSequenceRunIdsRef.current,
      ...(trustedFocusRunId ? { focusRunId: trustedFocusRunId } : {}),
      ...(trustedFocusCompositeRunId ? { focusCompositeRunId: trustedFocusCompositeRunId } : {}),
    };
    const operationEpoch = repairSequenceCancellationEpochRef.current;
    const sourceKey = repairSequenceSnapshotRef.current?.sourceOutputVersionId && focusPlan?.maskAssetId
      ? `${repairSequenceSnapshotRef.current.sourceOutputVersionId}:${focusPlan.maskAssetId}`
      : repairSequenceSourceKeyRef.current ?? projectArtifactKey;
    const isCurrent = () => operationEpoch === repairSequenceCancellationEpochRef.current && sourceKey === repairSequenceSourceKeyRef.current;
    const publishCancellationFailure = (message: string, patch: Partial<RepairSequenceSnapshot> = {}) => {
      if (sourceKey !== repairSequenceSourceKeyRef.current) {
        setNotice("A previous repair sequence cancellation could not be confirmed; reopen its source to retry with the same durable key.");
        return;
      }
      setRepairSequenceError(message);
      const latestSnapshot = repairSequenceSnapshotRef.current;
      if (!latestSnapshot) return;
      publishRepairSequenceSnapshot({
        ...latestSnapshot,
        ...patch,
        status: isRepairSequenceActiveStatus(latestSnapshot.status) ? latestSnapshot.status : "failed",
        errorCode: "cancel_failed",
        errorMessage: message,
      });
    };
    const lateGenerationCancelAttempted = new Set<string>();
    const cancelLateGeneration = async (runId: string) => {
      if (lateGenerationCancelAttempted.has(runId)) return true;
      lateGenerationCancelAttempted.add(runId);
      if (!apiClient.cancelGeneration) {
        publishCancellationFailure("The late Body Repair Run could not be cancelled because the image cancel route is unavailable.", { bodyRepairRunId: runId });
        return false;
      }
      try {
        await apiClient.cancelGeneration(runId);
        return true;
      } catch {
        publishCancellationFailure("The late Body Repair Run could not be cancelled; retry cancellation with the same durable key.", { bodyRepairRunId: runId });
        return false;
      }
    };
    const cancelLatePlan = async (planId: string, revision?: number) => {
      if (sourceKey === repairSequenceSourceKeyRef.current) {
        repairSequenceRunIdsRef.current = { ...repairSequenceRunIdsRef.current, bodyRepairPlanId: planId, ...(revision === undefined ? {} : { bodyRepairPlanRevision: revision }) };
      }
      if (!repairSequenceApiClient.cancelSequence) {
        publishCancellationFailure("The late Body Repair plan could not be cancelled because the durable cancel route is unavailable.", { bodyRepairPlanId: planId, bodyRepairStatus: "cancel_failed" });
        return false;
      }
      try {
        await repairSequenceApiClient.cancelSequence({ planId, idempotencyKey, ...(revision === undefined ? {} : { expectedRevision: revision }) });
        return true;
      } catch {
        publishCancellationFailure("The late Body Repair plan could not be cancelled; retry cancellation with the same durable key.", { bodyRepairPlanId: planId, bodyRepairStatus: "cancel_failed" });
        return false;
      }
    };
    const abort = new AbortController();
    repairSequenceAbortRef.current?.abort();
    repairSequenceAbortRef.current = abort;
    repairSequenceIdempotencyRef.current = idempotencyKey;
    setRepairSequenceError(undefined);
    try {
      const continuation = createRepairSequenceContinuation();
      const response = resumePlan
        ? {
          sequence: {
            ...(repairSequenceSnapshot as RepairSequenceSnapshot),
            status: "body_repair" as const,
            bodyRepairPlanId: resumePlan.planId,
            bodyRepairStatus: resumePlan.status,
          },
          plan: resumePlan,
        }
        : await continuation({
          api: repairSequenceApiClient,
          getCompositeRun: (runId) => waitForCompositeRun(runId, abort.signal),
          sourceOutputVersionId,
          sourceChecksum: serverAuthoritativeReadyOutput.checksum,
          maskAssetId: plan.maskAssetId,
          maskChecksum: plan.maskChecksum,
          idempotencyKey,
          ...(trustedFocusRunId ? { focusRunId: trustedFocusRunId } : {}),
          focusCompositeRunId,
        });
      if (!isCurrent()) {
        if (response?.plan?.planId) await cancelLatePlan(response.plan.planId, response.plan.revision);
        return;
      }
      if (!response) return;
      [response.sequence.focusRunId, response.sequence.focusCompositeRunId].forEach((runId) => { if (runId) repairSequenceSessionRunIdsRef.current.add(runId); });
      repairSequenceRunIdsRef.current = { ...repairSequenceRunIdsRef.current, bodyRepairPlanId: response.plan.planId, bodyRepairPlanRevision: response.plan.revision };
      publishRepairSequenceSnapshot(response.sequence);
      let continuationPlanId = response.plan.planId;
      let continuationPlanRevision = response.plan.revision;
      const generation: BodyRepairGenerateSettings = {
        prompt: stripPromptComments(positivePrompt).trim() || "Repair the selected body",
        negativePrompt: stripPromptComments(effectiveNegativePrompt).trim(),
        denoise: 0.65,
        repairStrength: 1,
        featherPx: plan.feather,
        structureGuideEnabled: false,
        structureStrength: 0.55,
        ...(typeof generationSettings.seed === "number" ? { seed: generationSettings.seed } : {}),
      };
      const generated = await autoStartBodyRepair({
        api: repairSequenceApiClient,
        plan: response.plan,
        maskAssetId: plan.maskAssetId,
        generation,
        signal: abort.signal,
        generateBodyRepair: async (planId, revision, settings) => {
          const result = await apiClient.generateBodyRepair!(planId, revision, settings);
          continuationPlanId = planId;
          continuationPlanRevision = revision;
          if (sourceKey === repairSequenceSourceKeyRef.current) {
            repairSequenceRunIdsRef.current = { ...repairSequenceRunIdsRef.current, bodyRepairPlanId: planId, bodyRepairPlanRevision: revision, bodyRepairRunId: result.job.id };
            repairSequenceSessionRunIdsRef.current.add(result.job.id);
          }
          if (!isCurrent()) await cancelLateGeneration(result.job.id);
          return result;
        },
        onPlan: (nextPlan: BodyRepairPlan) => {
          continuationPlanId = nextPlan.planId;
          continuationPlanRevision = nextPlan.revision;
          if (sourceKey !== repairSequenceSourceKeyRef.current) return;
          repairSequenceRunIdsRef.current = { ...repairSequenceRunIdsRef.current, bodyRepairPlanId: nextPlan.planId, bodyRepairPlanRevision: nextPlan.revision, bodyRepairRunId: nextPlan.repairRunId };
          if (nextPlan.repairRunId) repairSequenceSessionRunIdsRef.current.add(nextPlan.repairRunId);
          if (!isCurrent()) return;
          publishRepairSequenceSnapshot({
            ...response.sequence,
            status: nextPlan.status === "completed" ? "completed" : "body_repair",
            bodyRepairPlanId: nextPlan.planId,
            bodyRepairStatus: nextPlan.status,
            bodyRepairRunId: nextPlan.repairRunId,
            resultOutputVersionId: nextPlan.resultOutputVersionId,
            errorMessage: nextPlan.errorMessage,
          });
        },
      });
      if (!isCurrent()) {
        if (generated?.job?.id) await cancelLateGeneration(generated.job.id);
        if (continuationPlanId) await cancelLatePlan(continuationPlanId, continuationPlanRevision);
        return;
      }
      if (generated) {
        trackGenerationJob(generated.job);
        setNotice("Focus Inpaint composite succeeded; Body Repair was started automatically.");
      }
    } catch (reason: unknown) {
      if (!isCurrent() || reason instanceof DOMException && reason.name === "AbortError") return;
      repairSequenceStartedKeyRef.current = undefined;
      setRepairSequenceError(reason instanceof Error ? reason.message : "Body Repair continuation failed.");
      const latestSnapshot = repairSequenceSnapshotRef.current;
      publishRepairSequenceSnapshot(latestSnapshot ? { ...latestSnapshot, status: "failed", errorMessage: reason instanceof Error ? reason.message : "Body Repair continuation failed." } : undefined);
    } finally {
      if (repairSequenceAbortRef.current === abort) repairSequenceAbortRef.current = undefined;
    }
  }, [apiClient, effectiveNegativePrompt, focusPlan?.maskAssetId, generationSettings.seed, positivePrompt, projectArtifactKey, publishRepairSequenceSnapshot, repairSequenceApiClient, repairSequenceEnabled, repairSequenceSnapshot, serverAuthoritativeReadyOutput, trackGenerationJob, waitForCompositeRun]);

  const resumeRepairSequence = useCallback(async () => {
    if (repairSequenceResumeBusyRef.current) return;
    repairSequenceResumeBusyRef.current = true;
    const resumeOwner = repairSequenceResumeOwnerRef.current + 1;
    repairSequenceResumeOwnerRef.current = resumeOwner;
    setRepairSequenceResumeBusy(true);
    setRepairSequenceError(undefined);
    const snapshot = repairSequenceSnapshot;
    const source = serverAuthoritativeReadyOutputRef.current;
    const plan = focusPlan;
    const idempotencyKey = repairSequenceIdempotencyRef.current;
    const planId = snapshot?.bodyRepairPlanId;
    const focusCompositeRunId = snapshot?.focusCompositeRunId;
    const operationEpoch = repairSequenceCancellationEpochRef.current;
    const sourceKey = repairSequenceSnapshotRef.current?.sourceOutputVersionId && focusPlan?.maskAssetId
      ? `${repairSequenceSnapshotRef.current.sourceOutputVersionId}:${focusPlan.maskAssetId}`
      : repairSequenceSourceKeyRef.current ?? projectArtifactKey;
    const sourceOutputVersionId = source?.outputVersionId;
    const sourceAssetId = source?.assetId;
    const sourceChecksum = source?.checksum;
    const maskAssetId = plan?.maskAssetId;
    const maskChecksum = plan?.maskChecksum;
    const isCurrent = () => operationEpoch === repairSequenceCancellationEpochRef.current
      && sourceKey === repairSequenceSourceKeyRef.current
      && serverAuthoritativeReadyOutputRef.current?.outputVersionId === sourceOutputVersionId
      && serverAuthoritativeReadyOutputRef.current?.assetId === sourceAssetId
      && serverAuthoritativeReadyOutputRef.current?.checksum === sourceChecksum
      && focusPlan?.maskAssetId === maskAssetId
      && focusPlan?.maskChecksum === maskChecksum;
    const stop = (message: string, next?: Partial<RepairSequenceSnapshot>) => {
      if (!isCurrent()) return;
      setRepairSequenceError(message);
      const latestSnapshot = repairSequenceSnapshotRef.current ?? snapshot;
      if (latestSnapshot) publishRepairSequenceSnapshot({ ...latestSnapshot, ...next, status: "failed", errorCode: "resume_failed", errorMessage: message });
    };
    try {
      const startedKey = idempotencyKey && focusCompositeRunId ? `${idempotencyKey}:${focusCompositeRunId}` : undefined;
      if (!repairSequenceApiClient?.getBodyRepairPlan || !snapshot || snapshot.status !== "failed" || !planId || !idempotencyKey || !focusCompositeRunId || !snapshot.focusOutputVersionId || !sourceOutputVersionId || !sourceAssetId || !sourceChecksum || !maskAssetId || !maskChecksum || !sourceKey || !isCurrent()) {
        stop("このBody Repair sequenceは再開に必要な既存plan identityを確認できません。Focus Inpaintを再実行せず、現在のsourceを確認してください。");
        return;
      }
      if (startedKey && repairSequenceStartedKeyRef.current === startedKey) {
        setNotice("このBody Repair sequenceは既に再開処理中です。");
        return;
      }
      if (snapshot.sourceOutputVersionId !== sourceOutputVersionId || snapshot.sourceAssetId !== sourceAssetId || snapshot.sourceChecksum !== sourceChecksum || snapshot.maskAssetId !== maskAssetId || snapshot.maskChecksum !== maskChecksum) {
        stop("保存済みBody Repair sequenceのsourceまたはmaskが現在の選択と一致しないため、再開を停止しました。");
        return;
      }
      const latest = await repairSequenceApiClient.getBodyRepairPlan(planId);
      if (!isCurrent()) return;
      if (latest.planId !== planId || latest.sourceOutputVersionId !== snapshot.focusOutputVersionId) {
        stop("保存済みBody Repair planのsource identityを確認できないため、再開を停止しました。");
        return;
      }
      if (latest.status === "completed") {
        if (!isCurrent()) return;
        publishRepairSequenceSnapshot({ ...snapshot, status: "completed", bodyRepairPlanId: latest.planId, bodyRepairStatus: latest.status, resultOutputVersionId: latest.resultOutputVersionId });
        setNotice("Body Repairは既に完了しています。新しい生成は開始しません。");
        return;
      }
      if (latest.status === "failed") {
        const message = latest.errorCode === "cancelled" ? "このBody Repair planはキャンセル済みです。新しいFocus Inpaintは開始しません。" : latest.errorMessage || "Body Repair planがterminal failureのため再開できません。";
        stop(message, { bodyRepairPlanId: latest.planId, bodyRepairStatus: latest.status });
        return;
      }
      if (!["detect_queued", "detecting", "awaiting_target", "analyze_queued", "analyzing", "ready", "generating"].includes(latest.status)) {
        stop(`Body Repair planの状態 ${latest.status} は安全に再開できません。`);
        return;
      }
      if (!isCurrent()) return;
      publishRepairSequenceSnapshot({ ...snapshot, status: "body_repair", bodyRepairPlanId: latest.planId, bodyRepairStatus: latest.status, errorCode: undefined, errorMessage: undefined });
      if (!isCurrent()) return;
      await startRepairSequenceAfterComposite({ plan, focusRunId: snapshot.focusRunId, focusCompositeRunId, resumePlan: latest });
    } catch (reason: unknown) {
      stop(reason instanceof Error ? reason.message : "Body Repair sequenceを再開できませんでした。plan状態を確認してください。");
    } finally {
      if (repairSequenceResumeOwnerRef.current === resumeOwner) {
        repairSequenceResumeBusyRef.current = false;
        setRepairSequenceResumeBusy(false);
      }
    }
  }, [focusPlan, projectArtifactKey, publishRepairSequenceSnapshot, repairSequenceApiClient, repairSequenceSnapshot, startRepairSequenceAfterComposite]);

  const releaseCancelledFocus = useCallback((cancelledPlan: typeof focusPlan) => {
    setFocusPlan(undefined);
    setPendingFocusComposite(undefined);
    setRepairSequenceEnabled(false);
    setRestoredFocusSourceError(undefined);
    setImageSemantics((current) => current.inpaint
      && cancelledPlan
      && current.inpaint.assetId === cancelledPlan.cropAsset.assetId
      && current.inpaint.maskAssetId === cancelledPlan.cropMaskAsset.assetId
      ? { ...current, inpaint: undefined }
      : current);
    repairSequenceSourceOutputRef.current = undefined;
    repairSequenceSourceBoundaryRef.current = undefined;
    repairSequenceRestoredLatestOutputKeyRef.current = undefined;
  }, []);
  const cancelRepairSequence = useCallback((clearFocus = false): Promise<void> => {
    const existing = repairSequenceCancellationStateRef.current;
    if (existing?.promise) {
      existing.clearFocus ||= clearFocus;
      return existing.promise;
    }
    if (!existing && repairSequenceSnapshotRef.current?.status === "cancelled"
      && !pendingFocusComposite
      && repairSequenceSessionRunIdsRef.current.size === 0
      && repairSequenceLateCompositeRunIdsRef.current.size === 0
      && repairSequenceLateCancellationTargetsRef.current.size === 0) {
      if (clearFocus && projectArtifactKeyRef.current === projectArtifactKey && focusPlanRef.current === focusPlan) releaseCancelledFocus(focusPlan);
      return Promise.resolve();
    }
    // 取消対象は開始時に固定する。生成側のsource/epoch変更で取消結果を捨てない。
    let cancellation = existing?.failed ? existing : undefined;
    if (!cancellation) {
      const refs = repairSequenceRunIdsRef.current;
      const runIds = [...new Set([...repairSequenceSessionRunIdsRef.current, ...repairSequenceLateCompositeRunIdsRef.current])];
      const lateTargets = runIds.map((id) => repairSequenceLateCancellationTargetsRef.current.get(id)).filter((target): target is LateCompositeCancellationTarget => Boolean(target));
      const planId = refs.bodyRepairPlanId;
      const revision = refs.bodyRepairPlanRevision;
      const idempotencyKey = repairSequenceIdempotencyRef.current ?? createRepairSequenceIdempotencyKey();
      const cancelGeneration = apiClient.cancelGeneration?.bind(apiClient);
      const cancelSequence = repairSequenceApiClient?.cancelSequence?.bind(repairSequenceApiClient);
      const operations: Array<() => Promise<unknown>> = runIds.map((runId) => repairSequenceLateCancellationTargetsRef.current.get(runId)?.cancel ?? (cancelGeneration
        ? () => cancelGeneration(runId)
        : () => Promise.reject(new Error("Image cancellation is unavailable."))));
      if (repairSequenceApiClient) operations.push(cancelSequence
        ? () => cancelSequence(planId
          ? { planId, idempotencyKey, ...(revision === undefined ? {} : { expectedRevision: revision }) }
          : { idempotencyKey })
        : () => Promise.reject(new Error("Repair sequence cancellation is unavailable.")));
      cancellation = {
        artifactKey: projectArtifactKey,
        sourceKey: repairSequenceSourceKeyRef.current,
        runIds,
        bodyRepairPlanId: planId,
        bodyRepairPlanRevision: revision,
        idempotencyKey,
        snapshot: repairSequenceSnapshotRef.current,
        focusPlan,
        clearFocus,
        failed: false,
        operations,
        lateTargets,
      };
      repairSequenceCancellationStateRef.current = cancellation;
    }
    const operation = cancellation;
    operation.clearFocus ||= clearFocus;
    operation.failed = false;
    repairSequenceCancellationEpochRef.current += 1;
    repairSequenceAbortRef.current?.abort();
    repairSequenceResumeOwnerRef.current += 1;
    repairSequenceResumeBusyRef.current = false;
    setRepairSequenceResumeBusy(false);
    repairSequenceStartedKeyRef.current = undefined;
    setPendingFocusComposite(undefined);
    setRepairSequenceCancellationBusy(true);
    setRepairSequenceCancellationError(undefined);
    setNotice("Repair sequence cancellation requested…");
    operation.promise = (async () => {
      const results = await Promise.allSettled(operation.operations.map((cancel) => Promise.resolve().then(cancel)));
      // 同じ操作の完了だけがbusy/errorを更新する。世代epochとは独立させる。
      if (repairSequenceCancellationStateRef.current !== operation) return;
      const cancellationFailed = (result: PromiseSettledResult<unknown>) => result.status === "rejected"
        && (result.reason as { status?: number } | undefined)?.status !== 404
        && (result.reason as { code?: string } | undefined)?.code !== "not_found";
      operation.lateTargets.forEach((target) => {
        const result = results[operation.operations.indexOf(target.cancel)];
        target.pending = false;
        if (result && !cancellationFailed(result) && repairSequenceLateCancellationTargetsRef.current.get(target.runId) === target) {
          repairSequenceLateCancellationTargetsRef.current.delete(target.runId);
          repairSequenceLateCompositeRunIdsRef.current.delete(target.runId);
        }
      });
      const failed = results.some(cancellationFailed);
      operation.failed = failed;
      operation.promise = undefined;
      setRepairSequenceCancellationBusy(false);
      const ownsFocus = projectArtifactKeyRef.current === operation.artifactKey
        && focusPlanRef.current === operation.focusPlan;
      if (failed) {
        setRepairSequenceCancellationError("Cancellation could not be confirmed; check the queue status.");
        setNotice("Repair sequence cancellation needs attention.");
        return;
      }
      repairSequenceCancellationStateRef.current = undefined;
      const remainingLateTargets = repairSequenceLateCancellationTargetsRef.current.size > 0;
      setRepairSequenceCancellationError(undefined);
      if (!remainingLateTargets) setRepairSequenceLateCancellationError(undefined);
      setNotice(remainingLateTargets ? "A previous Focus composite cancellation still needs confirmation." : "Repair sequence cancelled.");
      if (!ownsFocus) return;
      if (operation.snapshot) publishRepairSequenceSnapshot({
        ...operation.snapshot,
        status: "cancelled",
        errorCode: undefined,
        errorMessage: undefined,
      });
      setRepairSequenceError(undefined);
      setRepairSequenceEnabled(false);
      repairSequenceAbortRef.current = undefined;
      repairSequenceRunIdsRef.current = {};
      operation.runIds.forEach((id) => {
        repairSequenceSessionRunIdsRef.current.delete(id);
        repairSequenceLateCompositeRunIdsRef.current.delete(id);
      });
      if (!operation.clearFocus) return;
      releaseCancelledFocus(operation.focusPlan);
    })();
    return operation.promise;
  }, [apiClient, focusPlan, pendingFocusComposite, projectArtifactKey, publishRepairSequenceSnapshot, releaseCancelledFocus, repairSequenceApiClient]);
  repairSequenceGuardCancelRef.current = () => { void cancelRepairSequence(true); };

  const clearFocusSequence = useCallback(() => {
    cancelPendingPrimaryGenerate("The Focus source or mask was cleared while the saved revision was loading; Generate was not queued.");
    const snapshot = repairSequenceSnapshotRef.current;
    const hasLiveSequence = repairSequenceEnabled
      || Boolean(focusPlan)
      || Boolean(pendingFocusComposite)
      || Boolean(repairSequenceAbortRef.current)
      || Boolean(snapshot && isRepairSequenceActiveStatus(snapshot.status))
      || Boolean(repairSequenceCancellationStateRef.current);
    if (hasLiveSequence) void cancelRepairSequence(true);
  }, [cancelPendingPrimaryGenerate, cancelRepairSequence, focusPlan, pendingFocusComposite, repairSequenceEnabled]);
  cancelRepairSequenceRef.current = clearFocusSequence;

  const retryLateCompositeCancellations = useCallback(async () => {
    const targets = [...repairSequenceLateCancellationTargetsRef.current.values()].filter((target) => !target.pending);
    if (!targets.length) return;
    targets.forEach((target) => { target.pending = true; });
    setNotice("Cancelling a previous Focus composite…");
    await Promise.all(targets.map(async (target) => {
      try {
        await target.cancel();
        if (repairSequenceLateCancellationTargetsRef.current.get(target.runId) === target) repairSequenceLateCancellationTargetsRef.current.delete(target.runId);
        repairSequenceLateCompositeRunIdsRef.current.delete(target.runId);
      } catch {
        // 成功を確認するまで、元clientに結び付いた取消先を保持する。
      } finally {
        target.pending = false;
      }
    }));
    const remaining = repairSequenceLateCancellationTargetsRef.current.size > 0;
    setRepairSequenceLateCancellationError(remaining ? "The late Focus Inpaint composite could not be cancelled; retry cancellation with the same durable key." : undefined);
    setNotice(remaining ? "Previous Focus composite cancellation needs attention." : "Previous Focus composite cancellation confirmed.");
  }, []);

  useEffect(() => {
    const snapshot = repairSequenceSnapshot;
    if (!repairSequenceEnabled || !repairSequenceApiClient || !focusPlan || snapshot?.status !== "focus_composite" || !snapshot.focusCompositeRunId) return;
    void startRepairSequenceAfterComposite({ plan: focusPlan, focusRunId: snapshot.focusRunId, focusCompositeRunId: snapshot.focusCompositeRunId });
  }, [focusPlan, repairSequenceApiClient, repairSequenceEnabled, repairSequenceSnapshot, startRepairSequenceAfterComposite]);

  // Composite the finished crop into a new OutputVersion of the original.
  useEffect(() => {
    if (!pendingFocusComposite || !activeGenerationJob || activeGenerationJob.id !== pendingFocusComposite.jobId) return;
    if (["failed", "cancelled", "quarantined"].includes(activeGenerationJob.status)) {
      const { plan, jobId } = pendingFocusComposite;
      const snapshot = repairSequenceSnapshotRef.current;
      // A Focus generation can be cancelled or quarantined outside this
      // component. Project that terminal Run state into the same durable
      // sequence snapshot so the controls and a later reload do not keep
      // presenting an in-flight Focus stage. The identity fence is required:
      // a late poll from another Creation/Run must never overwrite its state.
      const ownsFocusSnapshot = repairSequenceEnabled
        && repairSequenceSourceBoundaryRef.current === projectArtifactKey
        && ownsFocusGenerationSnapshot(snapshot, plan, jobId);
      const terminalSnapshot = ownsFocusSnapshot && snapshot
        ? terminalFocusRepairSequenceSnapshot(snapshot, activeGenerationJob)
        : undefined;
      if (terminalSnapshot) publishRepairSequenceSnapshot(terminalSnapshot);
      setPendingFocusComposite(undefined);
      setNotice("Focus Inpaint generation did not finish; the original output is unchanged.");
      return;
    }
    if (activeGenerationJob.status !== "succeeded") return;
    const patchAssetId = activeGenerationJob.assetId;
    const { plan, jobId } = pendingFocusComposite;
    const compositeStartedKey = `${projectArtifactKey ?? ""}:${jobId}`;
    if (repairSequenceCompositeStartedKeysRef.current.has(compositeStartedKey)) return;
    repairSequenceCompositeStartedKeysRef.current.add(compositeStartedKey);
    setPendingFocusComposite(undefined);
    if (!patchAssetId || !imageToolsApiClient) {
      repairSequenceCompositeStartedKeysRef.current.delete(compositeStartedKey);
      setNotice("Focus Inpaint finished, but the patch output is unavailable for compositing.");
      return;
    }
    const operationEpoch = repairSequenceCancellationEpochRef.current;
    const sourceKey = repairSequenceSourceKeyRef.current;
    const publishLateCompositeCancellationFailure = (message: string) => {
      setRepairSequenceLateCancellationError(message);
      setNotice("Focus Inpaint composite cancellation needs attention.");
    };
    const cancelLateComposite = async (runId: string) => {
      let target = repairSequenceLateCancellationTargetsRef.current.get(runId);
      if (!target) {
        const cancelGeneration = apiClient.cancelGeneration?.bind(apiClient);
        target = {
          runId,
          pending: true,
          cancel: cancelGeneration ? () => cancelGeneration(runId) : () => Promise.reject(new Error("Image cancellation is unavailable.")),
        };
        repairSequenceLateCancellationTargetsRef.current.set(runId, target);
      }
      target.pending = true;
      setNotice("Cancelling a previous Focus composite…");
      try {
        await target.cancel();
        target.pending = false;
        if (repairSequenceLateCancellationTargetsRef.current.get(runId) === target) repairSequenceLateCancellationTargetsRef.current.delete(runId);
        if (sourceKey === repairSequenceSourceKeyRef.current) repairSequenceLateCompositeRunIdsRef.current.delete(runId);
        if (repairSequenceLateCancellationTargetsRef.current.size === 0) setRepairSequenceLateCancellationError(undefined);
        setNotice("Previous Focus composite cancellation confirmed.");
        return true;
      } catch {
        target.pending = false;
        if (repairSequenceLateCancellationTargetsRef.current.get(runId) !== target) return true;
        publishLateCompositeCancellationFailure("The late Focus Inpaint composite could not be cancelled; retry cancellation with the same durable key.");
        return false;
      }
    };
    void imageToolsApiClient.createRun({
      sourceType: plan.sourceType,
      sourceId: plan.sourceId,
      sourceChecksum: plan.sourceChecksum,
      operation: "focus_composite",
      maskAssetId: plan.maskAssetId,
      overlayAssetId: patchAssetId,
      parameters: { box: plan.box, feather: plan.feather, mask_expand: plan.maskExpand },
      // One composite per finished crop Run, even if this effect re-runs.
      idempotencyKey: `focus-composite-${jobId}`,
    }).then(async (compositeRun) => {
      const current = operationEpoch === repairSequenceCancellationEpochRef.current && sourceKey === repairSequenceSourceKeyRef.current;
      if (!current) {
        if (sourceKey === repairSequenceSourceKeyRef.current) repairSequenceLateCompositeRunIdsRef.current.add(compositeRun.runId);
        await cancelLateComposite(compositeRun.runId);
        return;
      }
      repairSequenceRunIdsRef.current.focusCompositeRunId = compositeRun.runId;
      repairSequenceSessionRunIdsRef.current.add(compositeRun.runId);
      if (repairSequenceEnabled) {
        const snapshot = createRepairSequenceSnapshot("focus_composite", plan, jobId, compositeRun.runId);
        if (snapshot) publishRepairSequenceSnapshot(snapshot);
      }
      setNotice("Focus Inpaint composite queued. The new version appears in History; the original output is unchanged.");
      if (repairSequenceEnabled) void startRepairSequenceAfterComposite({ plan, focusRunId: jobId, focusCompositeRunId: compositeRun.runId });
      else if (apiClient.getGeneration && imageToolsApiClient.getRun) {
        // Only publish a verified terminal composite to the normal history callback.
        try {
          for (let attempt = 0; attempt < 240; attempt += 1) {
            if (operationEpoch !== repairSequenceCancellationEpochRef.current || sourceKey !== repairSequenceSourceKeyRef.current) return;
            const result = await imageToolsApiClient.getRun(compositeRun.runId);
            if (operationEpoch !== repairSequenceCancellationEpochRef.current || sourceKey !== repairSequenceSourceKeyRef.current) return;
            if (["failed", "cancelled", "quarantined"].includes(result.status)) { setNotice("Focus composite did not finish; the original output is unchanged."); return; }
            if (result.status === "succeeded") {
              const compositeJob = await apiClient.getGeneration(compositeRun.runId);
              if (operationEpoch !== repairSequenceCancellationEpochRef.current || sourceKey !== repairSequenceSourceKeyRef.current) return;
              if (compositeJob.id === compositeRun.runId && compositeJob.status === "succeeded" && compositeJob.outputVersionId && result.outputVersionIds.includes(compositeJob.outputVersionId) && compositeJob.assetId && result.outputAssetIds.includes(compositeJob.assetId)) onJobCreated(compositeJob);
              else setNotice("Focus composite output could not be verified. Check History.");
              return;
            }
            await new Promise<void>((resolve) => window.setTimeout(resolve, 750));
          }
          if (operationEpoch === repairSequenceCancellationEpochRef.current && sourceKey === repairSequenceSourceKeyRef.current) setNotice("Focus composite status timed out. Check History.");
        } catch {
          if (operationEpoch === repairSequenceCancellationEpochRef.current && sourceKey === repairSequenceSourceKeyRef.current) setNotice("Focus composite was queued, but its status could not be read. Check History.");
        }
      }
    })
      .catch((reason: unknown) => {
        repairSequenceCompositeStartedKeysRef.current.delete(compositeStartedKey);
        if (operationEpoch !== repairSequenceCancellationEpochRef.current || sourceKey !== repairSequenceSourceKeyRef.current) return;
        setNotice(reason instanceof Error ? `Focus Inpaint composite failed: ${reason.message}` : "Focus Inpaint composite failed.");
      });
  }, [activeGenerationJob, apiClient, createRepairSequenceSnapshot, imageToolsApiClient, pendingFocusComposite, projectArtifactKey, publishRepairSequenceSnapshot, repairSequenceEnabled, repairSequenceSnapshot, startRepairSequenceAfterComposite, onJobCreated]);
  useLayoutEffect(() => {
    if (!openVariationRef) return;
    const handler = () => setImageSubmode("variations");
    openVariationRef.current = handler;
    return () => {
      if (openVariationRef.current === handler) openVariationRef.current = undefined;
    };
  }, [openVariationRef]);

  const activePresetStack = activePresetIds ? [...activePresetIds] : [];
  const activePresetLabels = activePresetStack.map((id) => presetItems.find((item) => item.presetId === id)?.name ?? "Preset");
  const presetOptions = presetItems.map((item) => ({ id: item.presetId, value: item.presetId, label: item.name, description: [item.description, `Revision ${item.revision}`].filter(Boolean).join(" · "), disabled: false }));
  const selectPresetFromPalette = (option: { id: string; value?: string }) => {
    if (!onPresetStackChange) return;
    const id = option.value ?? option.id;
    if (!id || activePresetStack.includes(id)) return;
    markDraftMutation();
    onPresetStackChange([...activePresetStack, id]);
  };
  const removePreset = (index: number) => {
    if (!onPresetStackChange) return;
    markDraftMutation();
    onPresetStackChange(activePresetStack.filter((_, itemIndex) => itemIndex !== index));
  };
  const movePreset = (index: number, direction: -1 | 1) => {
    if (!onPresetStackChange) return;
    const target = index + direction;
    if (target < 0 || target >= activePresetStack.length) return;
    markDraftMutation();
    const next = [...activePresetStack]; [next[index], next[target]] = [next[target], next[index]]; onPresetStackChange(next);
  };
  const saveCurrentPreset = async () => {
    if (!onSaveAsPreset || !savePresetName.trim()) return;
    setSavePresetBusy(true); setPresetError(undefined); setPresetNotice(undefined);
    const attachments: PresetAttachment[] = selectedInputAssetIds.map((assetId) => ({ assetId, role: attachmentRoleForAsset(assetId), checksum: referencePinsRef.current[assetId]?.checksum ?? readyImageAssets.find((asset) => asset.assetId === assetId)?.checksum, kind: "image" }));
    const imageSettings: Record<string, unknown> = {
      ...(!dimensionControlsSelected && sizePresetId ? { size_preset_id: sizePresetId } : {}),
      ...(!dimensionControlsSelected && aspectRatio ? { aspect_ratio: aspectRatio } : {}),
      ...(customSizeSelected ? { width: parsedCustomWidth, height: parsedCustomHeight } : {}),
      image_save: imageSaveToWire(imageSave),
      image_semantics: imageSemantics,
    };
    const catalogRecommendations = [recommendationModel, ...recommendationLoras.map(loraRecommendation)]
      .filter((resource): resource is NonNullable<typeof recommendationModel> => Boolean(resource && (resource.recommendation.available || resource.recommendation.sourceRef || recommendationEdits[`${resource.kind}:${resource.id}`]?.positivePrompt || recommendationEdits[`${resource.kind}:${resource.id}`]?.negativePrompt || recommendationEdits[`${resource.kind}:${resource.id}`]?.settings)))
      .map((resource) => ({
        kind: "catalog_recommendation",
        resource_kind: resource.kind,
        resource_id: resource.id,
        ...(recommendationEdits[`${resource.kind}:${resource.id}`]?.sourceRef ?? resource.recommendation.sourceRef ? { source_ref: recommendationEdits[`${resource.kind}:${resource.id}`]?.sourceRef ?? resource.recommendation.sourceRef } : {}),
        ...(resource.recommendation.revision ? { revision: resource.recommendation.revision } : {}),
        settings: recommendationEdits[`${resource.kind}:${resource.id}`]?.settings ?? resource.recommendation.settings,
        positive_prompt: recommendationEdits[`${resource.kind}:${resource.id}`]?.positivePrompt ?? resource.recommendation.positivePrompt,
        negative_prompt: recommendationEdits[`${resource.kind}:${resource.id}`]?.negativePrompt ?? resource.recommendation.negativePrompt,
        ...(resource.recommendation.baseModelLabel ? { base_model_label: resource.recommendation.baseModelLabel } : {}),
        default_settings_enabled: resource.kind === "model" ? recommendationSwitches.model.settingsEnabled === true : recommendationSwitches.loras[resource.id]?.settingsEnabled === true,
        default_prompt_enabled: resource.kind === "model" ? recommendationSwitches.model.promptEnabled === true : recommendationSwitches.loras[resource.id]?.promptEnabled === true,
      }));
    const payload: PresetInput = {
      name: savePresetName.trim(),
      description: savePresetDescription.trim(),
      prompt: { positive: positivePrompt.trim(), negative: effectiveNegativePrompt },
      imageSettings,
      generationSettings: Object.fromEntries(Object.entries(effectiveGenerationSettings).filter(([key]) => !unsafePresetSetting.test(key))),
      attachments,
      modelId: selectedImageModelId || null,
      modelFamily: selectedImageModel?.familyLabel ?? selectedImageModel?.group ?? null,
      metadata: { source: "create", ...(catalogRecommendations.length ? { catalog_recommendations: catalogRecommendations } : {}), catalog_recommendation_switches: recommendationSwitches },
    };
    try {
      const created = await onSaveAsPreset(payload);
      if (created?.presetId && catalogRecommendations.length) {
        setRecommendationPresetRefs((current) => [...current.filter((item) => item.presetId !== created.presetId), { presetId: created.presetId, presetRevision: created.revision, presetRevisionId: created.revisionId, presetChecksum: created.checksum }]);
        setRecommendationPresetRefResources((current) => ({ ...current, [created.presetId]: catalogRecommendations.map((item) => `${item.resource_kind}:${item.resource_id}`) }));
      }
      setSavePresetOpen(false); setSavePresetName(""); setSavePresetDescription(""); setPresetNotice("Current Create settings saved as a generation preset.");
    } catch (reason: unknown) { setPresetError(reason instanceof Error ? reason.message : "Unable to save the generation preset."); }
    finally { setSavePresetBusy(false); }
  };
  const closeSavePreset = () => {
    if (savePresetBusy) return;
    setSavePresetOpen(false);
    window.requestAnimationFrame(() => savePresetTriggerRef.current?.focus());
  };

  const saveRecommendationResource = async (resource: RecommendationResource, patch: RecommendationEditPatch) => {
    if (!onSaveAsPreset) throw new Error("Preset persistence is unavailable.");
    const recommendation = resource.recommendation;
    const definition = {
      kind: "catalog_recommendation",
      resource_kind: resource.kind,
      resource_id: resource.id,
      ...(patch.sourceRef ?? recommendation.sourceRef ? { source_ref: patch.sourceRef ?? recommendation.sourceRef } : {}),
      ...(recommendation.revision ? { revision: recommendation.revision } : {}),
      settings: patch.settings ?? recommendation.settings,
      positive_prompt: patch.positivePrompt ?? recommendation.positivePrompt,
      negative_prompt: patch.negativePrompt ?? recommendation.negativePrompt,
      ...(recommendation.baseModelLabel ? { base_model_label: recommendation.baseModelLabel } : {}),
      default_settings_enabled: resource.kind === "model" ? recommendationSwitches.model.settingsEnabled === true : recommendationSwitches.loras[resource.id]?.settingsEnabled === true,
      default_prompt_enabled: resource.kind === "model" ? recommendationSwitches.model.promptEnabled === true : recommendationSwitches.loras[resource.id]?.promptEnabled === true,
    };
    const created = await onSaveAsPreset({
      name: `Recommendation · ${resource.label}`,
      description: "Catalog recommendation definition",
      prompt: { positive: positivePrompt.trim(), negative: effectiveNegativePrompt },
      imageSettings: { image_save: imageSaveToWire(imageSave) },
      generationSettings: Object.fromEntries(Object.entries(effectiveGenerationSettings).filter(([key]) => !unsafePresetSetting.test(key))),
      attachments: [],
      modelId: selectedImageModelId || null,
      modelFamily: selectedImageModel?.familyLabel ?? selectedImageModel?.group ?? null,
      metadata: { source: "catalog_recommendation_editor", catalog_recommendations: [definition] },
    });
    if (created?.presetId) {
      const resourceKey = `${resource.kind}:${resource.id}`;
      setRecommendationPresetRefs((current) => [...current.filter((item) => item.presetId === created.presetId || !(recommendationPresetRefResources[item.presetId] ?? []).includes(resourceKey)), { presetId: created.presetId, presetRevision: created.revision, presetRevisionId: created.revisionId, presetChecksum: created.checksum }]);
      setRecommendationPresetRefResources((current) => {
        const next: Record<string, string[]> = {};
        Object.entries(current).forEach(([presetId, resources]) => {
          const remaining = presetId === created.presetId ? [] : resources.filter((item) => item !== resourceKey);
          if (remaining.length) next[presetId] = remaining;
        });
        next[created.presetId] = [resourceKey];
        return next;
      });
      setSavedRecommendationResourceKeys((current) => ({ ...current, [resourceKey]: true }));
    }
    setPresetNotice(`${resource.label} recommendation saved as a Preset revision.`);
  };

  const retryCatalog = () => {
    setCatalogLoaded(false);
    setCatalogRefreshToken((value) => value + 1);
    setError(undefined);
  };
  const selectionIssueAction = (issue: ImageAvailabilityIssue) => {
    const action = `${issue.action ?? ""} ${issue.code}`.toLowerCase();
    if (onOpenSettings && /(setting|credential|connect|configure|api.?key)/.test(action)) return <button type="button" className="secondary-button tiny" onClick={onOpenSettings}>Open Settings</button>;
    return issue.retryable ? <button type="button" className="secondary-button tiny" onClick={retryCatalog} disabled={catalogReadPending}>Retry catalog</button> : null;
  };

  const posePreviewIdentity = JSON.stringify([projectArtifactKey, referenceScopeKey, selectedImageModelId, roleRefMode, selectedGenericInputAssetIds.map((id) => [id, attachmentRoleForAsset(id), readyImageAssets.find((asset) => asset.assetId === id)?.checksum ?? inlineAttachments.find((item) => item.assetId === id)?.checksum])]);
  const posePreviewFence = useRef({ identity: posePreviewIdentity, sequence: 0 });
  if (posePreviewFence.current.identity !== posePreviewIdentity) posePreviewFence.current = { identity: posePreviewIdentity, sequence: posePreviewFence.current.sequence + 1 };
  useEffect(() => { setPosePreview(undefined); setPosePreviewBusy(false); }, [posePreviewIdentity]);
  const previewPose = async (asset: LibraryAsset) => {
    if (!imageToolsApiClient?.getRun || !asset.checksum) return;
    const sequence = ++posePreviewFence.current.sequence;
    const isCurrent = () => posePreviewFence.current.sequence === sequence;
    setPosePreviewBusy(true); setPosePreview(undefined); setError(undefined);
    try {
      const created = await imageToolsApiClient.createRun({ sourceType: "asset", sourceId: asset.assetId, sourceChecksum: asset.checksum, operation: "sdpose_extract", parameters: {}, idempotencyKey: `sdpose-${crypto.randomUUID()}` });
      for (let count = 0; count < 120; count++) {
        if (!isCurrent()) return;
        const run = await imageToolsApiClient.getRun(created.runId);
        if (!isCurrent()) return;
        if (["failed", "cancelled", "quarantined"].includes(run.status)) throw new Error("SDPose preview failed.");
        if (run.status === "succeeded") {
          const assetId = run.outputAssetIds[0];
          if (run.outputAssetIds.length !== 1 || !assetId) throw new Error("SDPose preview must have exactly one output image.");
          const metadata = await imageToolsApiClient.inspect({ sourceType: "asset", sourceId: assetId });
          if (!isCurrent()) return;
          if (metadata.assetId !== assetId || !/^[a-f0-9]{64}$/i.test(metadata.checksum)) throw new Error("SDPose preview output identity is invalid.");
          setPosePreview({ assetId, checksum: metadata.checksum, label: "SDPose preview", mediaType: "picture", mimeType: "image/png", state: "ready", contentUrl: `/api/v1/assets/${assetId}/content` });
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
      throw new Error("SDPose preview timed out.");
    } catch (reason) { if (isCurrent()) setError(reason instanceof Error ? reason.message : "SDPose preview failed."); }
    finally { if (isCurrent()) setPosePreviewBusy(false); }
  };
  const attachmentRoleControl = (assetId: string | undefined, label: string, fallback?: ImageAttachmentRole) => {
    if (!assetId || imageAttachmentRoleOptions.length < 2) return null;
    const role = attachmentRoleForAsset(assetId, fallback);
    return <label className="image-attachment-role"><span className="sr-only">Image role for {label}</span>{mediaFirst ? <SelectMenu ariaLabel={`Image role for ${label}`} value={role} onValueChange={(nextRole) => applyAttachmentRole(assetId, nextRole)} options={imageAttachmentRoleOptions.map((option) => ({ value: option.value, label: option.label, description: option.description }))} className="image-attachment-role-menu" /> : <select className="studio-select" style={{ width: "auto", minWidth: "8.5rem", maxWidth: "11rem", minHeight: "2rem", fontSize: ".75rem" }} aria-label={`Image role for ${label}`} value={role} onChange={(event) => applyAttachmentRole(assetId, event.target.value)}>{imageAttachmentRoleOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}</select>}</label>;
  };
  const inputSummary = imageSemantics.imageToImage
    ? "Base / img2img"
    : imageSemantics.vibes.length
      ? `${imageSemantics.vibes.length} style / vibe image${imageSemantics.vibes.length === 1 ? "" : "s"}`
    : selectedGenericInputAssetIds.length
      ? `${selectedGenericInputAssetIds.length} reference image${selectedGenericInputAssetIds.length === 1 ? "" : "s"}`
      : "Text to image";

  const applyWorkbenchCandidate = (candidate: ImageCommandCandidateProjection, roleId?: ImageCommandRole, slotIndex?: number) => {
    if (candidate.componentKind === "fragment") {
      updateCommandDraft((current) => addImageCommandFragment(current, {
        componentId: candidate.componentId,
        componentRevisionId: candidate.componentRevisionId,
        label: candidate.label,
        namespacePath: candidate.namespacePath ?? "",
        componentKind: "fragment",
        ...(candidate.metadata ? { metadata: { ...candidate.metadata } } : {}),
      }));
      setOpenWorkbenchPicker(undefined);
      return;
    }
    const resolvedRole = roleId ?? (isImageCommandRole(candidate.roleId ?? "") ? candidate.roleId as ImageCommandRole : undefined);
    if (!resolvedRole) return;
    const partySizes = imageCommandCandidatePartySizes(candidate);
    updateCommandDraft((current) => upsertImageCommandDirective(current, {
      roleId: resolvedRole,
      ...(slotIndex === undefined ? {} : { slotIndex }),
      component: {
        roleId: resolvedRole,
        componentId: candidate.componentId,
        componentRevisionId: candidate.componentRevisionId,
        label: candidate.label,
        namespacePath: candidate.namespacePath ?? "",
        ...(partySizes.length ? { partySizes } : {}),
        ...(candidate.metadata ? { metadata: { ...candidate.metadata } } : {}),
      },
    }));
    setOpenWorkbenchPicker(undefined);
  };
  // Wardrobe is a view of the existing revisioned Prompt Components and Assets,
  // not a second catalog. Only character images are sent to SnapRef.
  const replaceWardrobeReferences = (references: LibraryAsset[]) => {
    markDraftMutation();
    assetsDirtyRef.current = true;
    imageSettingsDirtyRef.current = true;
    resetMeteredConfirmation();
    setError(undefined);
    const ids = references.map(asset => asset.assetId);
    for (const asset of references) {
      referencePinsRef.current[asset.assetId] = { checksum: asset.checksum, label: asset.label, scopeKey: referenceScopeKey, artifactKey: projectArtifactKey, ownerScope: referenceOwnerScope };
    }
    for (const id of selectedAssetIds) {
      if (!ids.includes(id)) { historyReferenceIdsRef.current.delete(id); clearFocusIfAssetRemoved(id); }
    }
    setSelectedAssetIds(ids);
    setInputAssetRoles(Object.fromEntries(ids.map(id => [id, "reference"] as const)));
    setReferenceOrder(ids.map(id => `asset:${id}`));
    setInlineAttachments(current => {
      current.filter(item => item.role !== "analysis").forEach(item => revokeInlinePreviewUrl(item.previewUrl));
      return current.filter(item => item.role === "analysis");
    });
    setImageSemantics(current => ({...current, imageToImage: undefined, inpaint: undefined, vibes: []}));
  };
  const selectWardrobeComponent = async (component: PromptComponent, category: WardrobeCategory) => {
    if (commandDraftRef.current.partySize !== 1 || imageSemantics.characters.length) { setError("着せ替えには単一キャラクターを選んでください。"); return; }
    const reference = toImageCommandComponentRef(component, category);
    if (!reference) { setError("素材の保存版を確認できません。"); return; }
    if (category === "character") {
      const scope = catalogScopeRef.current;
      const epoch = ++wardrobeSelectionEpoch.current;
      const refs = wardrobeReferenceAssets(component);
      try {
        if (!refs.length) throw new Error("キャラクター参照画像がありません。素材を編集してください。");
        const matches = await Promise.all(refs.map(async ref => {
          const current = readyImageAssets.find(asset => asset.assetId === ref.assetId && asset.checksum === ref.checksum);
          if (current) return current;
          if (!imageToolsApiClient) throw new Error("登録済み参照画像の取得サービスを利用できません。");
          const inspected = await imageToolsApiClient.inspect({sourceType: "asset", sourceId: ref.assetId});
          if (inspected.assetId !== ref.assetId || inspected.checksum !== ref.checksum) throw new Error("保存した参照画像のchecksumが一致しません。");
          const width = Number(inspected.metadata.width), height = Number(inspected.metadata.height);
          if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) throw new Error("参照画像の寸法を確認できません。");
          const format = String(inspected.metadata.format ?? "").toLowerCase();
          const mimeType = typeof inspected.metadata.mime_type === "string" && inspected.metadata.mime_type.startsWith("image/") ? inspected.metadata.mime_type : `image/${format === "jpg" ? "jpeg" : format || "unknown"}`;
          return {assetId: ref.assetId, checksum: ref.checksum, label: ref.label || component.latestRevision?.label || "キャラクター参照", mediaType: "picture" as const, mimeType, state: "ready" as const, width, height, contentUrl: `/api/v1/assets/${encodeURIComponent(ref.assetId)}/content`};
        }));
        if (scope !== catalogScopeRef.current || epoch !== wardrobeSelectionEpoch.current) return;
        setWardrobeResolvedAssets({scope: referenceScopeKey, assets: matches});
        matches.filter(asset => !readyImageAssets.some(item => item.assetId === asset.assetId)).forEach(asset => onAssetChange?.(asset));
        replaceWardrobeReferences(matches);
      } catch (reason) {
        if (scope === catalogScopeRef.current && epoch === wardrobeSelectionEpoch.current) setError(reason instanceof Error ? reason.message : "キャラクター参照画像を読み込めません。");
        return;
      }
    }
    updateCommandDraft(current => upsertImageCommandDirective(current, {roleId: category, slotIndex: 0, component: reference}));
  };
  const clearWardrobeSelection = (category: WardrobeCategory) => {
    updateCommandDraft(current => removeImageCommandDirective(current, category, 0));
    if (category === "character") { ++wardrobeSelectionEpoch.current; replaceWardrobeReferences([]); }
  };
  const registerWardrobeFile = async (file: File, category: WardrobeCategory) => {
    const scope = catalogScopeRef.current;
    const checkScope = () => { if (scope !== catalogScopeRef.current) throw new Error("制作対象が変わったため登録を中止しました。"); };
    const upload = inlineUploadClient.uploadAssetWithMetadata;
    if (!variationProgramApiClient || !upload) throw new Error("素材登録サービスが利用できません。");
    const uploaded = await upload(file, file.name);
    checkScope();
    if (!uploaded.checksum) throw new Error("画像のchecksumが取得できません。");
    const asset: LibraryAsset = {assetId: uploaded.assetId, checksum: uploaded.checksum, label: uploaded.label || file.name, mediaType: "picture", mimeType: file.type, state: "ready", contentUrl: `/api/v1/assets/${encodeURIComponent(uploaded.assetId)}/content`};
    onAssetChange?.(asset);
    let tags = "single character";
    if (category === "outfit") {
      try {
        if (!canvasApiClient?.analyzeAssetTags) throw new Error("ローカルタグ抽出が利用できません。");
        const result = await canvasApiClient.analyzeAssetTags(asset.assetId, {checksum: asset.checksum, threshold: 0.35, modelId: "wd-eva02-tagger-2026-canary", licenseAcknowledged: false});
        tags = extractWardrobeTags(result.tags);
        if (!tags) throw new Error("衣装タグを抽出できません。");
      } catch {
        checkScope();
        setMaterialDraft({asset, category: "outfit"});
        throw new Error("衣装の自動解析ができなかったため、編集画面で特徴を入力して保存してください。");
      }
    }
    checkScope();
    const label = wardrobeFileLabel(file);
    const id = crypto.randomUUID();
    const saved = await variationProgramApiClient.createComponent({label, templateSource: tags, naturalText: tags, defaultCategory: "positive", materialCategory: category, componentKind: "selectable", roleId: category, namespacePath: `materials/${id}`, handle: `${category}_${id.slice(0, 12)}`, referenceAssets: [{assetId: asset.assetId, checksum: asset.checksum, role: "primary"}], provenance: {source: "wardrobe_drop", ...(category === "outfit" ? {tagger: {model_id: "wd-eva02-tagger-2026-canary", threshold: 0.35, filter: "clothing_only"}} : {})}});
    checkScope();
    setCommandComponents(current => [...current.filter(item => item.componentId !== saved.componentId), saved]);
  };
  const editWardrobeComponent = (component: PromptComponent) => {
    if (!variationProgramApiClient) return;
    const scope = catalogScopeRef.current;
    void variationProgramApiClient.getComponent(component.componentId).then(full => {
      if (scope !== catalogScopeRef.current) return;
      if (!full.latestRevision || (full.roleId !== "character" && full.roleId !== "outfit")) throw new Error("素材を読み込めません。");
      setMaterialDraft({component: full, category: full.roleId});
    }).catch(error => setError(error instanceof Error ? error.message : "素材を読み込めません。"));
  };
  const selectMaterialMention = (mention: MaterialMention) => {
    if (!variationProgramApiClient) return;
    void variationProgramApiClient.getComponent(mention.componentId).then((component) => {
      if (component.latestRevisionId !== mention.latestRevisionId || component.latestRevision?.checksum !== mention.checksum) return;
      setCommandComponents((current) => [...current.filter((item) => item.componentId !== component.componentId), component]);
      if (mention.materialCategory === "character" && !materialBindings.some((binding) => binding.component_id !== mention.componentId) && !commandDraftRef.current.directives.some((directive) => directive.roleId === "character")) {
        updateCommandDraft((current) => current.directives.some((directive) => directive.roleId === "character") ? current : applyCatalogCharacterToSlot(current, component, 0));
        if (mention.primaryAssetId) setSuggestedMaterialAssetId(mention.primaryAssetId);
      }
    }).catch(() => setError("素材を読み込めませんでした。"));
  };
  const nextSlotIndexForRole = (roleId: ImageCommandWorkbenchSlot, draft: ImageCommandDraft): number | undefined => {
    if (roleId === "snippet" || !isImageCommandSlotRole(roleId) || draft.partySize <= 1) return undefined;
    const used = new Set(draft.directives.filter((item) => item.roleId === roleId).map((item) => item.slotIndex ?? 0));
    for (let index = 0; index < draft.partySize; index += 1) if (!used.has(index)) return index;
    return 0;
  };
  useEffect(() => { setWorkbenchPickerQuery(""); }, [openWorkbenchPicker]);
  const workbenchCandidatesFor = (slot: ImageCommandWorkbenchSlot, filterText?: string) => {
    const eligibility = slot === "snippet"
      ? { componentKind: "fragment" as const, partySize: commandDraft.partySize, ...(filterText?.trim() ? { filterText } : {}) }
      : { componentKind: "selectable" as const, roleId: slot, partySize: commandDraft.partySize, ...(filterText?.trim() ? { filterText } : {}) };
    return selectEligibleImageCommandCandidates(commandComponents, eligibility);
  };
  const availablePresetPicks = presetOptions.filter((option) => !option.disabled);
  const seedValue = generationSettings.seed;
  const frameWidthControl = modelControls.find(control => control.id === "width" && (control.type === "number" || control.type === "range"));
  const frameHeightControl = modelControls.find(control => control.id === "height" && (control.type === "number" || control.type === "range"));
  const runPrimaryAction = () => { void (mediaFirst ? generatePrimary() : submit()); };
  const applyImageModelSelection = (nextId: string) => {
    const next = selections.find((item) => item.imageModelSelectionId === nextId);
    if (!next) return;
    // Remember the draft of the model being left so an explicit switch back restores it (normalized to the destination controls on return). Every model is remembered, not just P-H3.
    if (selectedImageModel && nextId !== selectedImageModel.imageModelSelectionId) imageModelDraftSettingsRef.current[selectedImageModel.imageModelSelectionId] = generationSettings;
    markDraftMutation();
    // 旧capabilityだけの選択をcanonical catalog IDとして要求しない。
    requestedImageModelIdRef.current = catalog.selections.some((item) => item.imageModelSelectionId === nextId) ? nextId : undefined;
    modelDirtyRef.current = true;
    generationSettingsDirtyRef.current = true;
    explicitImageModelTransitionRef.current = selectedImageModel && nextId !== selectedImageModel.imageModelSelectionId
      ? { fromId: selectedImageModel.imageModelSelectionId, toId: nextId }
      : undefined;
    setSelectedImageModelId(nextId);
    const rememberedModelSwitches = recommendationModelSwitchesById[nextId] ?? initialRecommendationSwitches(modelRecommendation(next), recommendationLoras.map(loraRecommendation)).model;
    setRecommendationSwitches((current) => ({
      model: rememberedModelSwitches,
      loras: current.loras,
    }));
    setMeteredConfirmed(false);
    setError(undefined);
  };
  const imageModelMenuOptions = selections
    .slice()
    .sort((left, right) => (left.group ?? "").localeCompare(right.group ?? "") || Number(right.defaultForProvider === true) - Number(left.defaultForProvider === true) || left.label.localeCompare(right.label))
    .map((item) => ({
      value: item.imageModelSelectionId,
      label: item.label,
      group: item.group || "Image models",
      disabled: !item.available || item.issues.length > 0,
      description: item.issues[0]?.message ?? ([item.engineLabel, item.familyLabel, item.modelLabel].filter(Boolean).join(" · ") || undefined),
    }));

  useEffect(() => { onReferenceRolesChange?.(imageAttachmentRoleOptions.map(({ value, label }) => ({ value, label }))); }, [imageAttachmentRoleOptions, onReferenceRolesChange]);
  if (referencePickerRef) referencePickerRef.current = (assetId, role) => {
    if (!assetId || !readyImageAssets.some(asset => asset.assetId === assetId)) return;
    if (usesFixedRecipe && fixedRecipe) {
      const selectedRole = pendingFixedSlotRole
        ?? (role && fixedRecipe.inputSlots.some((slot) => slot.role === role) ? role : undefined)
        ?? fixedRecipe.inputSlots.find((slot) => !fixedSlotAssetByRole.get(slot.role))?.role;
      if (!selectedRole) {
        setError("Both fixed recipe slots are already filled. Clear or replace one first.");
        return;
      }
      assignFixedSlot(selectedRole, assetId);
      if (mediaFirst) setMediaInspectorTab("inputs");
      return;
    }
    const selectedRole = role ?? imageAttachmentRoleOptions[0]?.value;
    if (!selectedRole || !imageAttachmentRoleOptions.some(option => option.value === selectedRole)) return;
    if (selectedRole !== "image-to-image" && selectedRole !== "vibe") {
      if (ph3Selected && inlineAssetIds.includes(assetId)) return;
      if (!selectedGenericInputAssetIds.includes(assetId) && selectedGenericInputAssetIds.length >= maxReferenceAssets) {
        setError(`Choose up to ${maxReferenceAssets} reference images.`); return;
      }
      setSelectedAssetIds(current => current.includes(assetId) ? current : [...current, assetId]);
    }
    applyAttachmentRole(assetId, selectedRole);
    if (mediaFirst) setMediaInspectorTab("model");
    window.setTimeout(() => openImageWorkbenchSection(selectedRole === "image-to-image" || selectedRole === "inpaint" ? "guidance" : selectedRole === "vibe" ? "vibe" : "references"), 0);
  };
  const catalogScope = `${characterCatalogProjectId ?? ""}:${projectScopeKey ?? ""}:${activeCreationArtifact?.id ?? ""}:${usesFixedRecipe ? "fixed" : "editable"}`;
  const catalogAdvancedCharactersRef = useRef(imageSemantics.characters);
  catalogAdvancedCharactersRef.current = imageSemantics.characters;
  const catalogScopeRef = useRef(catalogScope);
  catalogScopeRef.current = catalogScope;
  useEffect(() => { setCatalogTarget(undefined); }, [catalogScope, characterCatalogApiClient, commandDraft.partySize]);
  const openCharacterSlot = (slotIndex: number) => {
    setOpenWorkbenchPicker(undefined);
    setCatalogTarget({ slotIndex, scope: catalogScope });
  };
  const wildcardBatchAvailable = Boolean(variationProgramApiClient?.expandTemplate) && hasWildcardSyntax(positivePrompt) && !usesFixedRecipe;
  const wildcardBatchButton = wildcardBatchAvailable ? <div className="prompt-assist-actions"><button type="button" className="text-button tiny" onClick={() => setWildcardBatchOpen(true)}>Wildcard batch…</button></div> : null;
  const wildcardSeed = Object.entries(generationSettings).find(([key, value]) => /^seed$/i.test(key) && typeof value === "number" && Number.isFinite(value) && value >= 0)?.[1] as number | undefined;
  const wildcardBlockedReason = effectiveDirectModeActive
    ? "Wildcard batch uses the Positive Prompt text; clear Direct Compose components (slash commands) first or use Variations."
    : !canGenerate ? (modelReason || "Finish the required image settings before queueing a batch.") : undefined;
  const imageGenerationHelp = <InlineHelp label={t("ui.image", "Image")}>
    <p>{t("image.helpIntro", "Enter a prompt and optionally add reference images from the Library.")}</p>
    <ul>
      <li>{t("image.helpModel", "Choose an available image model before generating.")}</li>
      <li>{t("image.helpPrompt", "Edit the prompt directly; slash commands preserve its structure.")}</li>
      <li>{t("image.helpPreset", "Presets apply in order; later settings take precedence.")}</li>
      <li>{t("image.helpLlm", "The prompt LLM changes text only; generation uses the selected image model.")}</li>
      {usesFixedRecipe && fixedRecipe && <li>{t("image.helpRecipe", "AnyAngle camera transfer keeps the fixed instruction read-only. Fill each named Image slot from Library or upload before generating.")}</li>}
    </ul>
  </InlineHelp>;
  // LLM が参照方式を決められなかった場合（Text only のまま Optimize した等で "none" や汎用値）、
  // 選択中モデルが提供するキャラ参照方式を優先順で選ぶ。
  const resolvePlanMode = (mode: string): string => {
    const concrete = ["anima_ref_adapter_v2", "anima_snapref_v2s", "anima_snapref_char", "anima_lllite", "anima_kawai_inpaint_lllite", "nai_precise_reference", "kaloscope_style", "kaloscope"];
    if (concrete.includes(mode)) return mode;
    const control = modelControls.find((candidate) => candidate.id === "reference_mode");
    const options = new Set((control?.options ?? []).map((option) => option.value));
    const preferred = ["anima_ref_adapter_v2", "anima_snapref_char", "anima_lllite"].find((candidate) => options.has(candidate));
    if (preferred) return preferred;
    return preciseReferenceSupported ? "nai_precise_reference" : mode;
  };
  const referencePlanSection = assistantResult?.referencePlan?.length ? <section aria-label="参照計画"><h3>参照計画</h3>{assistantResult.referencePlan.map((item) => <div key={`${item.componentRevisionId}:${item.assetId}:${item.mode}`}><span>@{item.handle} · {resolvePlanMode(item.mode)}{item.strength != null ? ` · ${item.strength}` : ""}</span><button type="button" className="secondary-button" disabled={!readyImageAssets.some((asset) => asset.assetId === item.assetId) || (["kaloscope_style", "kaloscope"].includes(item.mode) ? !kaloscopeReferenceSelection : (selectedAssetIds.includes(item.assetId) && !selectedGenericInputAssetIds.includes(item.assetId)) || (!selectedAssetIds.includes(item.assetId) && selectedGenericInputAssetIds.length >= maxReferenceAssets))} onClick={() => {
      if (["kaloscope_style", "kaloscope"].includes(item.mode)) {
        if (!kaloscopeReferenceSelection) return;
        if (selectedImageModel?.imageModelSelectionId !== kaloscopeReferenceSelection.imageModelSelectionId) applyImageModelSelection(kaloscopeReferenceSelection.imageModelSelectionId);
        setPendingKaloscopeReference({ assetId: item.assetId, strength: item.strength ?? 1, prepared: false });
        return;
      }
      if (!selectedAssetIds.includes(item.assetId)) toggleAsset(item.assetId);
      const mode = resolvePlanMode(item.mode);
      if (["anima_ref_adapter_v2", "anima_snapref_v2s", "anima_snapref_char", "anima_lllite", "anima_kawai_inpaint_lllite"].includes(mode)) {
        updateGenerationSetting("reference_mode", mode === "anima_kawai_inpaint_lllite" ? "anima_lllite" : mode);
        if (mode === "anima_kawai_inpaint_lllite") updateGenerationSetting("reference_patch_id", mode);
        if (item.strength != null) updateGenerationSetting(mode === "anima_ref_adapter_v2" ? "reference_v2_strength" : mode === "anima_snapref_v2s" ? "snapref_strength_1" : "reference_strength", item.strength);
      } else if (mode === "nai_precise_reference" && preciseReferenceSupported) {
        markDraftMutation();
        imageSettingsDirtyRef.current = true;
        setImageSemantics((current) => ({ ...current, preciseReferences: [...(current.preciseReferences ?? []).filter((ref) => ref.assetId !== item.assetId), { assetId: item.assetId, mode: "character_and_style", strength: item.strength ?? 1, fidelity: 1 }] }));
      }
    }}>参照画像に適用</button></div>)}</section> : null;

  const loraSection = !usesFixedRecipe && !qwenComfy21Selected && selectedImageModel?.executorKind === "comfy" && <section className="image-lora-stack" aria-label="LoRA stack">
        <div className="image-lora-stack-heading"><span className="field-label">LoRA</span><span className="form-hint">{selectedLoraStack.length}/{maxLoras || IMAGE_LORA_MAX_COUNT}</span>{availableLoraOptions.length > 0 && maxLoras > 0 ? <div className="image-lora-add"><button type="button" className="secondary-button" aria-label="Add LoRA" onClick={() => { setLoraOpen(true); void refreshLoraCatalog(); }}>Browse LoRA</button></div>
          : availableLoraOptions.length === 0 ? <p className="form-hint">設定済みのAIモデルフォルダ（対象モデルのLoRA用）に .safetensors を置くと、この画面に戻った時に自動で一覧へ追加されます。</p> : null}<button type="button" className="secondary-button tiny" aria-label="LoRA一覧を再読込" disabled={loraRefreshPending || !catalogLoaded} onClick={() => { void refreshLoraCatalog({ refresh: true }); }}>{loraRefreshPending ? "読込中…" : "LoRA一覧を再読込"}</button></div>
        {loraSelectionMissing && <p className="form-error" role="status">Select one DMD LoRA variant before generating.</p>}
        {selectedLoraStack.length > 0 && <div className="image-lora-stack-list">{selectedLoraStack.map((row, index) => {
          const option = availableLoraOptions.find((item) => item.adapterId === row.adapterId);
          return <div className="image-lora-stack-row" key={row.adapterId + "-" + index}>
            <div className="image-lora-stack-name" title={option?.label ?? row.adapterId}>{option?.label ?? "Unavailable LoRA"}</div>
            <label className="checkbox-label"><input className="studio-checkbox" type="checkbox" aria-label={`Enable LoRA ${index + 1}`} checked={row.enabled !== false} onChange={(event) => {
              updateLoraStack(selectedLoraStack.map((item, rowIndex) => rowIndex === index ? { ...item, enabled: event.target.checked } : item));
            }} /> Enabled</label>
            <label className="image-lora-strength"><span>Strength</span>{imageWorkspaceLayout && <input className="image-setting-slider" type="range" min={-2} max={2} step={0.05} aria-label={"LoRA " + (index + 1) + " strength slider"} style={{ "--image-slider-progress": `${Math.max(0, Math.min(100, ((Number(row.strength) + 2) / 4) * 100))}%` } as CSSProperties} value={row.strength} onChange={(event) => {
              const value = Number(event.target.value);
              if (!Number.isFinite(value)) return;
              updateLoraStack(selectedLoraStack.map((item, rowIndex) => rowIndex === index ? { ...item, strength: value } : item));
            }} />}<input className="studio-number-input" type="number" min={-2} max={2} step={0.05} aria-label={"LoRA " + (index + 1) + " strength"} value={row.strength} onChange={(event) => {
              const value = Number(event.target.value);
              if (!Number.isFinite(value)) return;
              updateLoraStack(selectedLoraStack.map((item, rowIndex) => rowIndex === index ? { ...item, strength: value } : item));
            }} /></label>
            <button type="button" className="icon-button" aria-label={"Remove LoRA " + (option?.label ?? (index + 1))} onClick={() => updateLoraStack(selectedLoraStack.filter((_, rowIndex) => rowIndex !== index))}>×</button>
          </div>;
        })}</div>}

      </section>;
  const imageSaveSection = <ImageWorkspaceSlot name="settings">     <div className="image-generation-options image-save-options" data-inspector-section="settings" aria-label="Image save settings">
       <label htmlFor="image-save-format">保存形式 / Save format
         {mediaFirst
           ? <SelectMenu id="image-save-format" ariaLabel="Image save format" value={imageSave.format} options={[{ value: "png", label: "PNG" }, { value: "jpeg", label: "JPEG" }, { value: "webp", label: "WebP" }]} onValueChange={(value) => updateImageSave({ format: value as ImageSaveSettings["format"] })} />
           : <select id="image-save-format" className="studio-select" aria-label="Image save format" value={imageSave.format} onChange={(event) => updateImageSave({ format: event.target.value as ImageSaveSettings["format"] })}><option value="png">PNG</option><option value="jpeg">JPEG</option><option value="webp">WebP</option></select>}
       </label>
       {imageSave.format !== "png" && <>
         <label htmlFor="image-save-quality">{`${imageSave.format === "webp" ? "WebP" : "JPEG"} ${t("image.quality", "quality")}`}<input id="image-save-quality" className="studio-number-input" aria-label={`${imageSave.format === "webp" ? "WebP" : "JPEG"} quality`} type="number" min={1} max={100} step={1} value={imageSave.quality} onChange={(event) => { const value = Number(event.target.value); if (Number.isFinite(value)) updateImageSave({ quality: value }); }} /></label>
         {imageSave.format === "webp" && <p className="form-hint image-save-warning" role="note">{t("image.webpWarning", "WebP is lossy even at quality 100.")} <InlineHelp label="WebP"><p>{t("image.webpHelp", "WebP is lossy even at quality 100. Depending on the image and metadata, it may be larger than the source; the selected format is saved and the size difference recorded.")}</p></InlineHelp></p>}
       </>}
       {imageSave.format === "jpeg" && <>
         <label htmlFor="image-save-background">{t("image.jpegBackground", "JPEG background")}<input id="image-save-background" aria-label="JPEG background color" type="color" value={imageSave.jpegBackground} onChange={(event) => updateImageSave({ jpegBackground: event.target.value })} /></label>
         <p className="form-hint image-save-warning" role="note">{t("image.jpegWarning", "JPEG is lossy and does not preserve transparency.")} <InlineHelp label="JPEG"><p>{t("image.jpegHelp", "JPEG is lossy and does not preserve alpha. Transparent pixels are composited onto the selected background.")}</p></InlineHelp></p>
       </>}
     </div>
</ImageWorkspaceSlot>;

  return <PromptAssistProvider value={promptAssistSettings}>{materialDraft && variationProgramApiClient && <MaterialEditor component={materialDraft.component} canvasApiClient={canvasApiClient} category={materialDraft.category} initialAsset={materialDraft.asset} assets={assets} apiClient={variationProgramApiClient} mossCaptionApiClient={mossCaptionApiClient} uploadAsset={inlineUploadClient.uploadAssetWithMetadata ? async (file) => { const uploaded = await inlineUploadClient.uploadAssetWithMetadata!(file, file.name); if (!uploaded.checksum) throw new Error("画像の checksum を取得できませんでした。"); const asset: LibraryAsset = { assetId: uploaded.assetId, checksum: uploaded.checksum, label: uploaded.label || file.name, mediaType: "picture", mimeType: file.type, state: "ready", contentUrl: `/api/v1/assets/${encodeURIComponent(uploaded.assetId)}/content` }; onAssetChange?.(asset); return asset; } : undefined} onClose={() => setMaterialDraft(undefined)} onSaved={(component) => { setCommandComponents(current => [...current.filter(item => item.componentId !== component.componentId), component]); setMaterialDraft(undefined); setNotice("素材を保存しました。"); }} />}{characterCatalogApiClient && catalogTarget && catalogTarget.scope === catalogScope && catalogTarget.slotIndex < commandDraft.partySize && !usesFixedRecipe && <CharacterCatalogPicker key={`${catalogTarget.scope}:${catalogTarget.slotIndex}`} apiClient={characterCatalogApiClient} projectId={characterCatalogProjectId ?? ""} slotIndex={catalogTarget.slotIndex} selectionBlockedReason={!characterCatalogProjectId ? "Projectを確認してからキャラクターを選択してください。" : imageSemantics.characters.length ? "Advancedのキャラクタープロンプトと同時には使えません。既存の内容を確認して解除してから選択してください。" : undefined} onClose={() => setCatalogTarget(undefined)} onSelect={(component, slotIndex) => {
    if (catalogScopeRef.current !== catalogTarget.scope) throw new Error("制作対象が変更されました。もう一度キャラクターを選択してください。");
    if (catalogAdvancedCharactersRef.current.length) throw new Error("Advancedのキャラクタープロンプトを解除してから選択してください。");
    const next = applyCatalogCharacterToSlot(commandDraftRef.current, component, slotIndex);
    updateCommandDraft(next);
    setCommandComponents(current => [...current.filter(item => item.componentId !== component.componentId), component]);
  }} />}<ImageDropPurposeModal
    open={Boolean(pendingPurposeFiles && pendingPurposeFiles.length > 0)}
    files={pendingPurposeFiles ?? []}
    selectedImageModel={selectedImageModel}
    modelControls={modelControls}
    generationSettings={generationSettings}
    hasExistingBase={Boolean(imageSemantics.imageToImage)}
    hasExistingInpaint={Boolean(imageSemantics.inpaint)}
    existingReferenceCount={selectedGenericInputAssetIds.length}
    maxReferenceAssets={maxReferenceAssets}
    taggerAvailable={Boolean(canvasApiClient?.requestImageContext)}
    visionAvailable={Boolean(canvasApiClient?.requestImageContext && mossCaptionApiClient && mossCaptionCapabilities?.enabled && (mossCaptionCapabilities.profiles?.length ?? 0) > 0)}
    onClose={() => setPendingPurposeFiles(null)}
    onApply={handleApplyDropPurpose}
  /><LoraBrowser apiClient={apiClient} open={loraOpen && !usesFixedRecipe && !qwenComfy21Selected} onClose={() => setLoraOpen(false)} options={availableLoraOptions} selected={selectedLoraIds} limit={maxLoras} onAdd={adapterId => { if (!selectedLoraIds.has(adapterId) && selectedLoraStack.length < maxLoras) { const option = availableLoraOptions.find((item) => item.adapterId === adapterId); updateLoraStack([...selectedLoraStack, { adapterId, strength: option?.defaultStrength ?? 1, enabled: true }]); } }} />{wildcardBatchOpen && <WildcardBatchDialog apiClient={variationProgramApiClient ?? {}} prompt={positivePrompt} initialPrompts={batchPrompts} modelLabel={selectedImageModel?.label} baseSeed={wildcardSeed} blockedReason={wildcardBlockedReason} metered={Boolean(selectedImageModel?.executorKind === "remote_image" && !browserTransportSelected)} onSubmit={submitWildcardBatch} onClose={() => { setWildcardBatchOpen(false); setBatchPrompts(undefined); window.requestAnimationFrame(() => positivePromptRef.current?.focus()); }} />}<section ref={composerRef} className={`image-generation-composer panel-card${mediaFirst ? " media-first" : ""}${usesFixedRecipe ? " fixed-recipe" : ""}`} data-split-layout={Boolean(imageWorkspaceLayout)} data-testid="image-generation-composer" data-inspector-tab={mediaFirst ? mediaInspectorTab : undefined} aria-label="Image generation"
    onDragEnter={(event) => { event.preventDefault(); setDragActive(true); }}
    onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; setDragActive(true); }}
    onDragLeave={(event) => { if (event.currentTarget === event.target) setDragActive(false); }}
    onDrop={onDropAttachment}
    onPaste={(event) => { if (!(event.target instanceof HTMLInputElement)) onPasteAttachment(event); }}
  >
    {!mediaFirst && <div className="llm-card-heading image-generation-heading"><div><p className="eyebrow">{t("create.imageEyebrow", "CREATE / IMAGE GENERATION")}</p><h2>{t("create.imageTitle", "Make an image")} {imageGenerationHelp}</h2></div><div className="image-generation-heading-actions"><span className={modelReady ? "status-badge ready" : "status-badge quiet"}>{modelReady ? t("status.ready", "Ready") : t("status.unavailable", "Unavailable")}</span>{onSaveAsPreset && <button ref={savePresetTriggerRef} type="button" className="secondary-button tiny" onClick={() => { setSavePresetName(""); setSavePresetDescription(""); setSavePresetOpen(true); }}>{t("image.savePreset", "Save as preset")}</button>}{onOpenHelp && <button type="button" className="text-button tiny" onClick={() => onOpenHelp("slash-commands")}>{t("ui.help", "Help")}</button>}</div></div>}
    <div style={{ display: "contents" }}>
    {!mediaFirst && activePresetStack.length > 0 && <section className="image-generation-preset-stack" aria-label="Active generation presets"><div className="llm-field-heading"><span>Active preset stack</span></div><div className="image-command-chips">{activePresetLabels.map((label, index) => <span className="image-command-chip" key={`${label}-${index}`}><span>{label}</span>{onPresetStackChange && <><button type="button" className="icon-button" aria-label={`Move ${label} up`} onClick={() => movePreset(index, -1)} disabled={index === 0}>↑</button><button type="button" className="icon-button" aria-label={`Move ${label} down`} onClick={() => movePreset(index, 1)} disabled={index === activePresetStack.length - 1}>↓</button><button type="button" className="icon-button" aria-label={`Remove ${label}`} onClick={() => removePreset(index)}>×</button></>}</span>)}</div>{presetError && <p className="form-error" role="alert">{presetError}</p>}{presetNotice && <p className="form-hint" role="status">{presetNotice}</p>}</section>}
    {savePresetOpen && <div className="preset-save-dialog panel-card" role="dialog" aria-modal="true" aria-label={t("image.savePreset", "Save as preset")} onKeyDown={(event) => { if (event.key === "Escape" || event.code === "Escape") { event.preventDefault(); event.stopPropagation(); closeSavePreset(); } }}><h3>{t("image.savePreset", "Save as preset")} <InlineHelp label={t("image.savePreset", "Save as preset")}><p>{t("image.presetHelp", "Only semantic prompt, model, generation settings, and safe asset references are saved.")}</p></InlineHelp></h3><label>{t("image.name", "Name")}<input autoFocus value={savePresetName} onChange={(event) => setSavePresetName(event.target.value)} placeholder="e.g. Soft editorial portrait" /></label><label>{t("image.description", "Description (optional)")}<textarea value={savePresetDescription} onChange={(event) => setSavePresetDescription(event.target.value)} rows={2} /></label><div className="preset-save-dialog__actions"><button type="button" onClick={closeSavePreset} disabled={savePresetBusy}>{t("image.cancel", "Cancel")}</button><button type="button" onClick={() => void saveCurrentPreset()} disabled={savePresetBusy || !savePresetName.trim()}>{savePresetBusy ? t("image.saving", "Saving…") : t("image.save", "Save preset")}</button></div></div>}
    {!mediaFirst && !activePresetStack.length && presetError && <p className="form-error" role="alert">{presetError}</p>}{!mediaFirst && !activePresetStack.length && presetNotice && <p className="form-hint" role="status">{presetNotice}</p>}
    </div>
    <div className={mediaFirst ? "media-first-inspector" : undefined} id={mediaFirst ? "media-create-inspector-slot" : undefined} style={mediaFirst ? undefined : { display: "contents" }}>
    {mediaFirst && !usesFixedRecipe && <div className="image-guidance-modes" role="group" aria-label="Image mode">{[{ value: "none", label: t("ui.textImage", "Text to Image") }, ...(selectedImageModel?.structuredCapabilities?.imageToImage ? [{ value: "image-to-image", label: t("ui.imageImage", "Image to Image") }] : []), ...(selectedImageModel?.structuredCapabilities && selectedImageModel.structuredCapabilities.inpaintMode !== "unsupported" ? [{ value: "inpaint", label: t("image.inpaint", "Inpaint") }] : [])].map(mode => <button key={mode.value} type="button" aria-pressed={mode.value === (imageSemantics.inpaint ? "inpaint" : imageSemantics.imageToImage ? "image-to-image" : "none")} onClick={() => { markDraftMutation(); imageSettingsDirtyRef.current = true; if (mode.value !== "inpaint") cancelRepairSequenceRef.current?.(); changeImageGuidanceMode(imageSemantics, mode.value, readyImageAssets, setImageSemantics); setMediaInspectorTab("model"); }}>{mode.label}</button>)}</div>}
    {mediaFirst && <div className="image-generation-heading-actions"><span className={modelReady ? "status-badge ready" : "status-badge quiet"}>{modelReady ? t("status.ready", "Ready") : t("status.unavailable", "Unavailable")}</span>{onSaveAsPreset && <button ref={savePresetTriggerRef} type="button" className="secondary-button tiny" onClick={() => { setSavePresetName(""); setSavePresetDescription(""); setSavePresetOpen(true); }}>{t("image.savePreset", "Save as preset")}</button>}{onOpenHelp && <button type="button" className="text-button tiny" onClick={() => onOpenHelp("slash-commands")}>{t("ui.help", "Help")}</button>}</div>}
    {variationProgramApiClient && !consolidatedPrimary && <div className="image-generation-submode" role="tablist" aria-label="Image generation mode"><button type="button" role="tab" aria-selected={imageSubmode === "manual"} className={imageSubmode === "manual" ? "active" : ""} onClick={() => setImageSubmode("manual")}>Manual</button><button type="button" role="tab" aria-selected={imageSubmode === "variations"} className={imageSubmode === "variations" ? "active" : ""} onClick={() => setImageSubmode("variations")}>Variations</button></div>}
    <div className="image-model-selector" data-testid="image-model-selector" data-inspector-section="model">
      {mediaFirst ? <div className="llm-field-heading"><label className="field-label" htmlFor="image-model-selection">{t("ui.imageModel", "Image Model")}</label>{imageGenerationHelp}</div> : <label className="field-label" htmlFor="image-model-selection">{t("ui.imageModel", "Image Model")}</label>}
      {mediaFirst ? <SelectMenu
        id="image-model-selection"
        ariaLabel={t("ui.imageModel", "Image Model")}
        value={selectedImageModelId}
        placeholder={t("image.selectModel", "Select an image model")}
        options={catalogReadPending ? [...imageModelMenuOptions, { value: "__catalog_loading__", label: t("image.catalogLoadingOption", "読み込み中…（他のモデルは取得後に表示）"), disabled: true, group: imageModelMenuOptions.at(-1)?.group }] : imageModelMenuOptions}
        disabled={!selections.length}
        onValueChange={applyImageModelSelection}
        className="image-model-select-menu"
      /> : <select id="image-model-selection" className="studio-select" aria-label="Image Model" value={selectedImageModelId} onChange={(event) => applyImageModelSelection(event.target.value)} disabled={!selections.length}>
        {!selectedImageModelId && <option value="" disabled>{t("image.selectModel", "Select an image model")}</option>}
        {Array.from(new Map(selections.map((item) => [item.group || "Image models", item.group || "Image models"])).entries()).map(([group, label]) => {
          const options = selections.filter((item) => (item.group || "Image models") === group);
          const orderedOptions = [...options].sort((left, right) => Number(right.defaultForProvider === true) - Number(left.defaultForProvider === true));
          return <optgroup key={group} label={label}>{orderedOptions.map((item) => {
            const issue = item.issues[0];
            const suffix = item.available && !issue ? "" : ` · ${issue?.message ?? "Unavailable"}`;
            return <option key={item.imageModelSelectionId} value={item.imageModelSelectionId} disabled={!item.available || item.issues.length > 0}>{item.label}{suffix}</option>;
          })}</optgroup>;
        })}
        {catalogReadPending && <option value="__catalog_loading__" disabled>{t("image.catalogLoadingOption", "読み込み中…（他のモデルは取得後に表示）")}</option>}
      </select>}
      {catalogReadPending && !catalogRecoveryMessage && <p className="form-hint" role="status">{t("image.catalogLoading", "画像モデル一覧を読み込んでいます…")}</p>}
      {selectedImageModel && <p className="form-hint image-model-meta">{[selectedImageModel.engineLabel, selectedImageModel.familyLabel, selectedImageModel.modelLabel].filter(Boolean).join(" · ") || selectedImageModel.group || "Server catalog selection"}</p>}
      {selectedImageModel?.transport === "browser" && <InlineHelp label={t("ui.imageModel", "Image Model")}><p>{t("ui.browserHelp", "Browser generation uses the signed-in Web session. Aspect ratio and up to 3 visual references are supported; native mask editing is unavailable.")}</p></InlineHelp>}
      {usesFixedRecipe && fixedRecipe && <section className="image-fixed-recipe-params" aria-label="Fixed recipe parameters" data-inspector-section="settings">
        <div className="image-fixed-recipe-params-heading"><span className="field-label">AnyAngle LoRA</span><span className="form-hint">locked</span></div>
        <ul className="image-fixed-recipe-params-list">
          <li>Strength {fixedRecipe.fixedParameters.loraStrength.toFixed(1)} · locked</li>
          <li>CFG 3.0 · locked</li>
          <li>Steps 20+</li>
          <li>Local / no external API</li>
        </ul>
        {fixedRecipe.notices.map((notice) => <p className="form-hint" role="note" key={notice}>{notice}</p>)}
      </section>}
      {!imageWorkspaceLayout && loraSection}
      {catalogRecoveryMessage && <div className="image-model-issues" role="status" aria-label="Image model catalog status"><strong>{catalogRecoveryMessage}</strong><button type="button" className="secondary-button tiny" onClick={retryCatalog} disabled={catalogReadPending}>Retry catalog</button></div>}
      {selectedImageModelIssues.length > 0 && <div className="image-model-issues" role="status" aria-label="Image model availability">{!catalogRecoveryMessage && !selectedImageModelIssues.some(issue => issue.message === modelReason) && <strong>{modelReason || "Image model unavailable"}</strong>}{selectedImageModelIssues.map((issue, index) => <div className="image-model-issue" key={`${issue.code}-${index}`}><span>{issue.message}</span>{issue.action && <small>{issue.action}</small>}{selectionIssueAction(issue)}</div>)}</div>}
    </div>
    {mediaFirst && !imageWorkspaceLayout && <ImageInspectorTabs value={mediaInspectorTab} onChange={setMediaInspectorTab} />}
    <div className={mediaFirst ? "image-inspector-content" : undefined} style={mediaFirst ? undefined : { display: "contents" }} role={mediaFirst && !imageWorkspaceLayout ? "tabpanel" : undefined} id={mediaFirst ? `image-inspector-panel-${mediaInspectorTab}` : undefined} aria-labelledby={mediaFirst && !imageWorkspaceLayout ? `image-inspector-tab-${mediaInspectorTab}` : undefined}>
    {mediaFirst && <div className="media-first-dock prompt-workbench" data-testid="prompt-workbench" data-library-count={commandComponents.length}>
      {usesFixedRecipe && fixedRecipe ? <section className="image-fixed-recipe-prompt" aria-label="Fixed recipe prompt">
        <div className="llm-field-heading"><span>固定指示</span><span className="status-badge quiet">read-only</span></div>
        <div className="image-fixed-recipe-card" role="group" aria-label="Fixed recipe prompt card">
          <p className="image-fixed-recipe-card-prompt">{fixedRecipe.prompt}</p>
        </div>
        {fixedRecipe.notices.map((notice) => <p className="form-hint" role="note" key={`prompt-notice-${notice}`}>{notice}</p>)}
      </section> : <>
      <ImageWorkspaceSlot name="tools">{mossSnapRefSelected && variationProgramApiClient && <WardrobeCatalog key={characterDetailScope} components={commandComponents} selectedCharacter={commandDraft.directives.find(item => item.roleId === "character" && (item.slotIndex ?? 0) === 0)?.component.componentId} selectedOutfit={commandDraft.directives.find(item => item.roleId === "outfit" && (item.slotIndex ?? 0) === 0)?.component.componentId} loadAssetMedia={loadAssetMedia} onSelect={selectWardrobeComponent} onClear={clearWardrobeSelection} onRegister={registerWardrobeFile} onEdit={editWardrobeComponent} onOpenCharacters={characterCatalogApiClient ? () => openCharacterSlot(0) : undefined} disabledReason={commandDraft.partySize !== 1 ? "SnapRefの着せ替えは1キャラクターで利用してください。" : imageSemantics.characters.length ? "Advancedのキャラクタープロンプトを解除してください。" : undefined} />}<details className="prompt-workbench-composition" aria-label="Composition Strip" open={mediaInspectorTab === "inputs" || mediaInspectorTab === "advanced"}><summary>Prompt Tools / Presets</summary>
        <section className="prompt-workbench-presets" aria-label="Active generation presets">
          <div className="llm-field-heading"><span>Active Generation Presets</span></div>
          <div className="image-command-chips prompt-workbench-preset-stack">{commandDraft.partySize > 1 && <span className="image-command-chip party-chip">Party: {commandDraft.partySize}</span>}{activePresetStack.length === 0 && <span className="prompt-workbench-slot is-ghost" data-empty="true">No active presets</span>}{activePresetLabels.map((label, index) => <span className="image-command-chip prompt-workbench-preset-chip" data-preset-id={activePresetStack[index]} key={`${activePresetStack[index]}-${index}`}><span>{label}</span>{onPresetStackChange && <><button type="button" className="icon-button" aria-label={`Move ${label} up`} onClick={() => movePreset(index, -1)} disabled={index === 0}>↑</button><button type="button" className="icon-button" aria-label={`Move ${label} down`} onClick={() => movePreset(index, 1)} disabled={index === activePresetStack.length - 1}>↓</button><button type="button" className="icon-button" aria-label={`Remove ${label}`} onClick={() => removePreset(index)}>×</button></>}</span>)}</div>
          {presetError && <p className="form-error" role="alert">{presetError}</p>}{presetNotice && <p className="form-hint" role="status">{presetNotice}</p>}
        </section>
        <section className="prompt-workbench-roles" aria-label="Prompt Library roles">
          {IMAGE_COMMAND_WORKBENCH_SLOTS.map((slot) => {
            const label = imageCommandWorkbenchSlotLabel(slot);
            const candidates = workbenchCandidatesFor(slot);
            const compact = candidates.slice(0, PROMPT_WORKBENCH_COMPACT_PICKS);
            const pickerOpen = openWorkbenchPicker === slot || Boolean(openWorkbenchPicker?.startsWith(`${slot}:`));
            const filteredCandidates = pickerOpen ? workbenchCandidatesFor(slot, workbenchPickerQuery) : [];
            const groupedCandidates = groupWorkbenchPickerCandidates(filteredCandidates);
            const slotCount = slot !== "snippet" && isImageCommandSlotRole(slot) && commandDraft.partySize > 1 ? commandDraft.partySize : 1;
            return <div className="prompt-workbench-role" data-role={slot} key={slot}>
              <span className="prompt-workbench-role-label">{label}</span>
              <div className="prompt-workbench-role-slots">
                {slot === "snippet"
                  ? ((commandDraft.fragments ?? []).length === 0
                    ? <button type="button" className="prompt-workbench-slot is-ghost" data-role="snippet" data-empty="true" aria-label="Add Snippet" onClick={() => setOpenWorkbenchPicker("snippet")}>Empty Snippet</button>
                    : (commandDraft.fragments ?? []).map((fragment, index) => <div className="prompt-workbench-slot is-selected" data-role="snippet" data-empty="false" data-component-id={fragment.componentId} data-component-revision-id={fragment.componentRevisionId} key={`${fragment.componentId}-${fragment.componentRevisionId}-${index}`}><span>{fragment.label}</span><button type="button" className="icon-button" aria-label={`Remove Snippet: ${fragment.label}`} onClick={() => updateCommandDraft((current) => removeImageCommandFragment(current, fragment.componentId, fragment.componentRevisionId))}>×</button></div>))
                  : Array.from({ length: slotCount }, (_, slotIndex) => {
                    const directive = commandDraft.directives.find((item) => item.roleId === slot && (slotCount === 1 || item.slotIndex === slotIndex || (item.slotIndex === undefined && slotIndex === 0)));
                    const pickerKey = slotCount === 1 ? slot : `${slot}:${slotIndex}`;
                    if (!directive) return <button type="button" className="prompt-workbench-slot is-ghost" data-role={slot} data-empty="true" data-slot-index={slotCount > 1 ? String(slotIndex) : undefined} aria-label={`Add ${label}${slotCount > 1 ? ` ${slotIndex + 1}` : ""}`} onClick={() => slot === "character" && characterCatalogApiClient ? openCharacterSlot(slotIndex) : setOpenWorkbenchPicker(pickerKey)} key={pickerKey}>Empty {label}{slotCount > 1 ? ` ${slotIndex + 1}` : ""}</button>;
                    return <div className="prompt-workbench-slot is-selected" data-role={slot} data-empty="false" data-component-id={directive.component.componentId} data-component-revision-id={directive.component.componentRevisionId} key={pickerKey}><span>{directive.component.label}</span>{slot === "character" && canUseRegisteredCharacterReference && (() => {
                      const detail = characterReferenceDetails[`${characterDetailScope}:${directive.component.componentId}:${directive.component.componentRevisionId}`];
                      if (!variationProgramApiClient) return <small role="status">Registered revision unavailable.</small>;
                      if (!detail || detail.status === "loading") return <small role="status">Loading registered reference...</small>;
                      if (detail.status === "unavailable") return <small role="status">Registered revision unavailable.</small>;
                      const reference = detail.revision?.referenceAssets?.find((item) => item.role === "primary") ?? detail.revision?.referenceAssets?.[0];
                      const asset = readyImageAssets.find((item) => item.assetId === reference?.assetId && item.checksum === reference.checksum);
                      return reference ? <button type="button" className="text-button tiny" disabled={!asset || (!selectedAssetIds.includes(reference.assetId) && selectedGenericInputAssetIds.length >= maxReferenceAssets)} onClick={() => { if (!asset) return; if (!selectedAssetIds.includes(asset.assetId)) toggleAsset(asset.assetId); applyAttachmentRole(asset.assetId, "reference"); }}>Use registered reference</button> : <small role="status">No registered reference.</small>;
                    })()}{slot === "character" && (sharedCharacterRefs[directive.component.componentId] ?? []).map((item) => <small className="prompt-workbench-shared-character" key={`${item.connection_id}:${item.shared_id}`} title="41の共有キャラクターの採用版を生成に記録します">共有: {item.profile.management_name || item.profile.name} · 採用版 {item.revision}</small>)}<button type="button" className="icon-button" aria-label={`Remove ${label}: ${directive.component.label}`} onClick={() => updateCommandDraft((current) => removeImageCommandDirective(current, slot, slotCount > 1 ? slotIndex : undefined))}>×</button><button type="button" className="text-button tiny" aria-label={`Replace ${label}${slotCount > 1 ? ` ${slotIndex + 1}` : ""}`} onClick={() => slot === "character" && characterCatalogApiClient ? openCharacterSlot(slotIndex) : setOpenWorkbenchPicker(pickerKey)}>Replace</button></div>;
                  })}
              </div>
              <div className="prompt-workbench-quick-picks" data-category={slot} aria-label={`${label} Quick Picks`}>
                {compact.map((candidate) => <button type="button" className="secondary-button tiny" key={`${candidate.componentId}-${candidate.componentRevisionId}`} data-component-id={candidate.componentId} data-component-revision-id={candidate.componentRevisionId} onClick={() => applyWorkbenchCandidate(candidate, slot === "snippet" ? undefined : slot, slot === "snippet" ? undefined : nextSlotIndexForRole(slot, commandDraft))}>{candidate.label}</button>)}
                <button type="button" className="secondary-button tiny" aria-label={`Add ${label}`} onClick={() => setOpenWorkbenchPicker(slot)}>+</button>
                {slot === "character" && characterCatalogApiClient && <button type="button" className="secondary-button tiny" onClick={() => openCharacterSlot(openWorkbenchPicker?.startsWith("character:") ? Number(openWorkbenchPicker.split(":")[1]) : nextSlotIndexForRole("character", commandDraft) ?? 0)}>作品から選ぶ</button>}
                {pickerOpen && <div className="prompt-workbench-picker" role="listbox" aria-label={`${label} components`}>
                  <Input className="prompt-workbench-picker-search" aria-label={`Filter ${label} components`} value={workbenchPickerQuery} onChange={(event) => setWorkbenchPickerQuery(event.target.value)} placeholder="検索" />
                  {filteredCandidates.length === 0 && <div className="image-command-status" role="status">No matching components.</div>}
                  {groupedCandidates.map(([category, items]) => <div className="prompt-workbench-picker-group" key={category} data-category={category}><div className="prompt-workbench-picker-heading">{category}</div>{items.map((candidate) => <button type="button" role="option" className="prompt-workbench-picker-option" key={`${candidate.componentId}-${candidate.componentRevisionId}`} data-component-id={candidate.componentId} data-component-revision-id={candidate.componentRevisionId} onClick={() => { const rawSlot = openWorkbenchPicker?.includes(":") ? Number(openWorkbenchPicker.split(":")[1]) : nextSlotIndexForRole(slot === "snippet" ? "character" : slot, commandDraft); applyWorkbenchCandidate(candidate, slot === "snippet" ? undefined : slot, slot === "snippet" ? undefined : rawSlot); }}>{candidate.label}</button>)}</div>)}
                </div>}
              </div>
            </div>;
          })}
        </section>
        <section className="prompt-workbench-preset-picks" aria-label="Generation Preset Quick Picks">
          <span className="prompt-workbench-role-label">Generation Presets</span>
          <div className="prompt-workbench-quick-picks" data-category="preset">
            {availablePresetPicks.slice(0, PROMPT_WORKBENCH_COMPACT_PICKS).map((option) => <button type="button" className={activePresetStack.includes(option.id) ? "secondary-button tiny is-active-preset" : "secondary-button tiny"} key={option.id} data-preset-id={option.id} aria-pressed={activePresetStack.includes(option.id)} onClick={() => selectPresetFromPalette(option)}>{option.label}</button>)}
            <button type="button" className="secondary-button tiny" aria-label="Add Generation Preset" onClick={() => setOpenWorkbenchPicker("preset")}>+</button>
            {openWorkbenchPicker === "preset" && <div className="prompt-workbench-picker" role="listbox" aria-label="Generation preset options">
              <Input className="prompt-workbench-picker-search" aria-label="Filter generation presets" value={workbenchPickerQuery} onChange={(event) => setWorkbenchPickerQuery(event.target.value)} placeholder="検索" />
              {availablePresetPicks.filter((option) => !workbenchPickerQuery.trim() || `${option.label} ${option.id}`.toLocaleLowerCase().includes(workbenchPickerQuery.trim().toLocaleLowerCase())).length === 0 && <div className="image-command-status" role="status">No generation presets available.</div>}
              {availablePresetPicks.filter((option) => !workbenchPickerQuery.trim() || `${option.label} ${option.id}`.toLocaleLowerCase().includes(workbenchPickerQuery.trim().toLocaleLowerCase())).map((option) => <button type="button" role="option" className="prompt-workbench-picker-option" key={`picker-${option.id}`} data-preset-id={option.id} onClick={() => { selectPresetFromPalette(option); setOpenWorkbenchPicker(undefined); }}>{option.label}</button>)}
            </div>}
          </div>
        </section>
        {variationProgramApiClient?.listPromptBundles && <PromptBundleQuickSelect apiClient={variationProgramApiClient} onApply={(draft) => {
          // A bundle is an identity-only patch. Preserve the user's free
          // prompt and roles/fragments that the bundle did not define; only
          // the explicitly supplied role/slot is replaced.
          updateCommandDraft((current) => {
            let next = { ...current, partySize: draft.partySize };
            draft.directives.forEach((directive) => { next = upsertImageCommandDirective(next, directive); });
            (draft.fragments ?? []).forEach((fragment) => {
              if (!(next.fragments ?? []).some((existing) => existing.componentId === fragment.componentId && existing.componentRevisionId === fragment.componentRevisionId)) next = addImageCommandFragment(next, fragment);
            });
            return next;
          });
          setOpenWorkbenchPicker(undefined); setWorkbenchPickerQuery("");
        }} disabled={busy || assistantEditing} />}
      </details></ImageWorkspaceSlot>
      <div className="prompt-workbench-editor">
        <div className="prompt-workbench-positive">
          <label htmlFor="image-positive-prompt">{t("ui.positive", "Positive Prompt")}</label>
          <ImageCommandComposer
            loadAssetMedia={loadAssetMedia}
            materialBindings={materialBindings} onMaterialBindingsChange={setMaterialBindings} onMentionSelected={selectMaterialMention} searchMentions={variationProgramApiClient ? (query) => variationProgramApiClient.searchMentions(query) : undefined}
            id="image-positive-prompt"
            ariaLabel="Positive Prompt"
            positivePrompt={positivePrompt}
            onPositivePromptChange={updatePositivePrompt}
            draft={commandDraft}
            onDraftChange={updateCommandDraft}
            components={commandComponents}
            loading={Boolean(variationProgramApiClient) && !directProgram && !directServiceError}
            serviceUnavailable={directServiceError}
            textareaRef={positivePromptRef}
            maxLength={IMAGE_GENERATION_PROMPT_MAX_LENGTH}
            rows={6}
            onPaste={onPasteAttachment}
            onGenerate={runPrimaryAction}
            onFocusNegative={() => window.requestAnimationFrame(() => negativePromptRef.current?.focus())}
            onFocusPositive={() => window.requestAnimationFrame(() => positivePromptRef.current?.focus())}
            modelOptions={[...selections].sort((left, right) => Number(right.defaultForProvider === true) - Number(left.defaultForProvider === true)).map((item) => ({ id: item.imageModelSelectionId, value: item.imageModelSelectionId, label: item.label, disabled: !item.available || item.issues.length > 0 }))}
            aspectOptions={dimensionControlsSelected ? [] : (browserTransportSelected || regionControlsSelected ? browserAspectOptions.map((item) => ({ id: item.value, value: item.value, label: item.label, disabled: item.enabled === false })) : capabilities.aspectRatios.map((item) => ({ id: item.value, value: item.value, label: item.label, disabled: item.enabled === false })))}
            sizeOptions={browserTransportSelected || dimensionControlsSelected || regionControlsSelected ? [] : [...selectionSizePresets.map((item) => ({ id: item.id, value: item.id, label: item.label })), ...(capabilities.customSize ? [{ id: "custom", value: "custom", label: "Custom size" }] : [])]}
            referenceOptions={readyImageAssets.map((item) => ({ id: item.assetId, value: item.assetId, label: item.label }))}
            presetOptions={presetOptions}
            onPresetSelect={selectPresetFromPalette}
            onOpenHelp={onOpenHelp}
            onModelChange={(item) => { const nextId = item.value ?? item.id; applyImageModelSelection(nextId); }}
            onAspectChange={(item) => { const next = item.value ?? item.id; markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setAspectRatio(next); setGenerationSettings((current) => ({ ...current, aspect_ratio: next })); }}
            onSizeChange={(item) => { const next = item.value ?? item.id; markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; const typedNext = next; setSizePresetId(typedNext); setGenerationSettings((current) => ({ ...current, size_preset_id: typedNext, accept_metered_generation: false })); setMeteredConfirmed(false); if (typedNext === "custom") window.requestAnimationFrame(() => customWidthRef.current?.focus()); }}
            onSeedChange={(seed) => { markDraftMutation(); generationSettingsDirtyRef.current = true; setGenerationSettings((current) => ({ ...current, seed })); setError(undefined); }}
            onReferenceChange={(item) => { markDraftMutation(); assetsDirtyRef.current = true; if (item === "clear") { cancelRepairSequenceRef.current?.(); resetMeteredConfirmation(); setInputAssetRoles({}); setImageSemantics((current) => ({ ...current, imageToImage: undefined, inpaint: undefined, vibes: [] })); setSelectedAssetIds([]); setInlineAttachments((current) => { current.forEach((entry) => revokeInlinePreviewUrl(entry.previewUrl)); return []; }); return; } const assetId = item.value ?? item.id; if (typeof assetId === "string") toggleAsset(assetId); }}
          />
          {wildcardBatchButton}
        </div>
        <div className="prompt-workbench-negative">
          {negativePromptSupported && <><label htmlFor="image-negative-prompt">Negative prompt</label><PromptAssistTextarea textareaRef={negativePromptRef} id="image-negative-prompt" aria-label="Negative prompt" label="Negative prompt" value={negativePrompt} onPaste={onPasteAttachment} onValueChange={updateNegativePrompt} rows={6} maxLength={IMAGE_GENERATION_PROMPT_MAX_LENGTH} placeholder="What should be avoided?" /></>}
          {browserTransportSelected && <InlineHelp label={t("ui.negative", "Negative prompt")}><p>{t("ui.negativeHelp", "Negative prompts are unavailable for browser image generation.")}</p></InlineHelp>}
        </div>
      </div>
      {promptAssistant && <details className="image-prompt-assistant media-first-prompt-llm" aria-label="Image Prompt LLM controls"><summary>Prompt assistant</summary>
        <div className="llm-field-heading"><span>Prompt LLM{promptAssistant.modelLabel || assistantResult?.modelLabel ? ` · ${promptAssistant.modelLabel ?? assistantResult?.modelLabel}` : ""}</span><InlineHelp label="Prompt LLM"><p>{t("image.llmHelp", "Prompt LLM is separate from Image Model. Optimize changes prompt text only; Generate still uses the selected image model.")}</p></InlineHelp></div>
        {promptAssistant.options?.length ? <label className="field-label">Prompt LLM<SelectMenu ariaLabel="Image Prompt LLM" value={promptAssistant.selectedKey ?? ""} onValueChange={(value) => promptAssistant.onSelectionChange?.(value)} placeholder="Select a Prompt LLM" options={promptAssistant.options.map((item) => ({ value: item.key, label: `${item.label} · ${item.providerLabel}${item.verification === "configured" ? " · configured" : item.verification === "fake" ? " · simulation" : ""}`, disabled: !item.available }))} /></label> : <p className="form-hint">{t("image.noLlm", "No Prompt LLM is currently available for image prompting.")}</p>}
        {promptAssistant.options?.find((item) => item.key === promptAssistant.selectedKey)?.requiresExternalEgress && <label className="assistant-egress-consent"><input type="checkbox" checked={promptAssistant.externalEgressApproved === true} onChange={(event) => promptAssistant.onExternalEgressApprovedChange?.(event.target.checked)} />Allow this Prompt LLM request to use the configured remote provider{(() => { const budget = promptAssistant.options?.find((item) => item.key === promptAssistant.selectedKey)?.defaultMaxCostMicros; return budget ? ` · max ${(budget / 1_000_000).toFixed(2)}` : ""; })()}</label>}
        <button type="button" className="secondary-button tiny" onClick={() => void runPromptAssistant()} disabled={!promptAssistant.onOptimize || promptAssistant.busy || assistantEditing || promptAssistant.available === false}>{promptAssistant.busy || assistantEditing ? "Optimizing…" : assistantResult ? "Re-optimize" : "Optimize prompt"}</button>
        {promptAssistant.error && <p className="form-error" role="alert">{promptAssistant.error}</p>}
        {assistantResult && <p className="form-hint" role="status">Prompt LLM updated the editable image prompt. Review it before Generate.</p>}
        {referencePlanSection}
      </details>}
      </>}
    </div>}
    {(selectedImageModel?.structuredCapabilities?.regionLayout || imageSemantics.regionPlan) && <div data-inspector-section="advanced" className="image-region-layout-section">
      <label className="checkbox-label"><input type="checkbox" checked={Boolean(imageSemantics.regionPlan)} onChange={(event) => { markDraftMutation(); imageSettingsDirtyRef.current = true; setImageSemantics((current) => ({ ...current, regionPlan: event.target.checked ? emptyImageRegionPlan("layout", regionOutputAspect) : undefined })); resetMeteredConfirmation(); }} /> Use region layout</label>
      {imageSemantics.regionPlan && <>
        <ImageRegionEditor key={`${projectArtifactKey ?? "new"}:${selectedImageModelId}`} value={imageSemantics.regionPlan} onChange={(regionPlan) => { markDraftMutation(); imageSettingsDirtyRef.current = true; setImageSemantics((current) => ({ ...current, regionPlan })); }} supportedOperations={selectedImageModel?.structuredCapabilities?.regionOperations ?? []} disabled={busy || !(imageSemantics.regionPlan.kind === "layout" ? selectedImageModel?.structuredCapabilities?.regionLayout : selectedImageModel?.structuredCapabilities?.regionEdit)} />
        {imageSemantics.regionPlan.targetAspectRatio !== regionOutputAspect && <button type="button" className="secondary-button" onClick={() => { markDraftMutation(); imageSettingsDirtyRef.current = true; setImageSemantics((current) => current.regionPlan ? { ...current, regionPlan: { ...current.regionPlan, targetAspectRatio: regionOutputAspect } } : current); }}>Use {regionOutputAspect} output frame</button>}
        {regionPlanIssue && <p className="form-error" role="alert">{regionPlanIssue}</p>}
      </>}
    </div>}
    {!ph3Selected && !usesFixedRecipe && selectedImageModel?.structuredCapabilities && <div data-inspector-section="advanced"><NovelAIAdvancedControls preciseReferenceAssetIds={preciseReferenceSupported ? selectedGenericInputAssetIds : undefined} characterSlots={characterSlots} onEditCharacterSlot={mediaFirst ? (role, slotIndex) => { setMediaInspectorTab("inputs"); setOpenWorkbenchPicker(commandDraft.partySize > 1 ? `${role}:${slotIndex}` : role); setWorkbenchPickerQuery(""); } : undefined} showAlphaOutput={!mediaFirst} showModeSelector={!mediaFirst} capabilities={selectedImageModel.structuredCapabilities} providerFamily={selectedImageModel.providerFamily} assets={readyImageAssets} value={imageSemantics} onChange={(next) => { markDraftMutation(); imageSettingsDirtyRef.current = true; setImageSemantics(next); }} uploadAsset={typeof inlineUploadClient.uploadAsset === "function" ? inlineUploadClient.uploadAsset : undefined} /></div>}
    {usesFixedRecipe && fixedRecipe && !mediaFirst ? <section className="image-fixed-recipe-prompt" aria-label="Fixed recipe prompt" data-inspector-section="inputs">
      <div className="llm-field-heading"><span>固定指示</span><span className="status-badge quiet">read-only</span></div>
      <div className="image-fixed-recipe-card" role="group" aria-label="Fixed recipe prompt card">
        <p className="image-fixed-recipe-card-prompt">{fixedRecipe.prompt}</p>
      </div>
    </section> : !usesFixedRecipe ? <div className="image-prompt-columns" aria-label="Image prompt composer">
      <div className="image-instruction-panel">
        <div className="llm-field-heading"><span>{durableArtifactActive ? "Current Prompt" : "Instruction"}</span><InlineHelp label={durableArtifactActive ? "Current Prompt" : "Instruction"}><p>{durableArtifactActive ? "The final prompt is server-owned. Use the Assistant sheet (Alt+A) to update it; this field follows the latest revision." : "Assistant instruction is a separate brief. A successful Assistant turn updates the final prompt; direct final-prompt edits stay local."}</p></InlineHelp>{!durableArtifactActive && <span className="shortcut-hint">Ctrl / Cmd + J</span>}</div>
        <label className="sr-only" htmlFor="prompt">Prompt / Instruction</label>
        <MaterialMentionTextarea loadAssetMedia={loadAssetMedia} id="prompt" aria-label="Prompt" className="llm-manual-input image-generation-prompt studio-textarea" value={instruction} onPaste={onPasteAttachment} onValueChange={updateInstruction} bindings={instructionBindings} onBindingsChange={setInstructionBindings} onMentionSelected={selectMaterialMention} searchMentions={(query) => variationProgramApiClient?.searchMentions(query) ?? Promise.resolve([])} rows={6} maxLength={IMAGE_GENERATION_PROMPT_MAX_LENGTH} placeholder="Describe the scene, mood, subject, or moment you want to explore…" disabled={durableArtifactActive} />
        <div className="image-generation-meta"><span>{instruction.length.toLocaleString()} / {IMAGE_GENERATION_PROMPT_MAX_LENGTH.toLocaleString()}</span><span>{inputSummary}</span></div>
      </div>
      {!mediaFirst && <div className="image-positive-negative-panel">
        <div className="llm-field-heading"><span>Final prompt</span><span className="status-badge quiet">Positive / Negative</span>{onOpenHelp && <button type="button" className="text-button tiny" onClick={() => onOpenHelp("slash-commands")}>/ commands · Help</button>}</div>
        <label htmlFor="image-positive-prompt">Final Prompt / Command Composer</label>
        <ImageCommandComposer
            loadAssetMedia={loadAssetMedia}
            materialBindings={materialBindings} onMaterialBindingsChange={setMaterialBindings} onMentionSelected={selectMaterialMention} searchMentions={variationProgramApiClient ? (query) => variationProgramApiClient.searchMentions(query) : undefined}
          positivePrompt={positivePrompt}
          onPositivePromptChange={updatePositivePrompt}
          draft={commandDraft}
          onDraftChange={updateCommandDraft}
          components={commandComponents}
          loading={Boolean(variationProgramApiClient) && !directProgram && !directServiceError}
          serviceUnavailable={directServiceError}
          textareaRef={positivePromptRef}
          maxLength={IMAGE_GENERATION_PROMPT_MAX_LENGTH}
          rows={4}
          onPaste={onPasteAttachment}
          onGenerate={runPrimaryAction}
          onFocusNegative={() => window.requestAnimationFrame(() => negativePromptRef.current?.focus())}
          onFocusPositive={() => window.requestAnimationFrame(() => positivePromptRef.current?.focus())}
          modelOptions={[...selections].sort((left, right) => Number(right.defaultForProvider === true) - Number(left.defaultForProvider === true)).map((item) => ({ id: item.imageModelSelectionId, value: item.imageModelSelectionId, label: item.label, disabled: !item.available || item.issues.length > 0 }))}
          aspectOptions={dimensionControlsSelected ? [] : (browserTransportSelected || regionControlsSelected ? browserAspectOptions.map((item) => ({ id: item.value, value: item.value, label: item.label, disabled: item.enabled === false })) : capabilities.aspectRatios.map((item) => ({ id: item.value, value: item.value, label: item.label, disabled: item.enabled === false })))}
          sizeOptions={browserTransportSelected || dimensionControlsSelected || regionControlsSelected ? [] : [...selectionSizePresets.map((item) => ({ id: item.id, value: item.id, label: item.label })), ...(capabilities.customSize ? [{ id: "custom", value: "custom", label: "Custom size" }] : [])]}
          referenceOptions={readyImageAssets.map((item) => ({ id: item.assetId, value: item.assetId, label: item.label }))}
          presetOptions={presetOptions}
          onPresetSelect={selectPresetFromPalette}
          onOpenHelp={onOpenHelp}
          onModelChange={(item) => { const nextId = item.value ?? item.id; applyImageModelSelection(nextId); }}
          onAspectChange={(item) => { const next = item.value ?? item.id; markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setAspectRatio(next); setGenerationSettings((current) => ({ ...current, aspect_ratio: next })); }}
          onSizeChange={(item) => { const next = item.value ?? item.id; markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; const typedNext = next; setSizePresetId(typedNext); setGenerationSettings((current) => ({ ...current, size_preset_id: typedNext, accept_metered_generation: false })); setMeteredConfirmed(false); if (typedNext === "custom") window.requestAnimationFrame(() => customWidthRef.current?.focus()); }}
          onSeedChange={(seed) => { markDraftMutation(); generationSettingsDirtyRef.current = true; setGenerationSettings((current) => ({ ...current, seed })); setError(undefined); }}
          onReferenceChange={(item) => { markDraftMutation(); assetsDirtyRef.current = true; if (item === "clear") { cancelRepairSequenceRef.current?.(); resetMeteredConfirmation(); setInputAssetRoles({}); setImageSemantics((current) => ({ ...current, imageToImage: undefined, inpaint: undefined, vibes: [] })); setSelectedAssetIds([]); setInlineAttachments((current) => { current.forEach((entry) => revokeInlinePreviewUrl(entry.previewUrl)); return []; }); return; } const assetId = item.value ?? item.id; if (typeof assetId === "string") toggleAsset(assetId); }}
        />
        {wildcardBatchButton}
        {negativePromptSupported && <><label htmlFor="image-negative-prompt">Negative prompt</label>
        <PromptAssistTextarea textareaRef={negativePromptRef} id="image-negative-prompt" aria-label="Negative prompt" label="Negative prompt" value={browserTransportSelected ? "" : negativePrompt} onPaste={onPasteAttachment} onValueChange={updateNegativePrompt} rows={3} maxLength={IMAGE_GENERATION_PROMPT_MAX_LENGTH} placeholder="What should be avoided?" disabled={browserTransportSelected} /></>}
        {browserTransportSelected && <InlineHelp label={t("ui.negative", "Negative prompt")}><p>{t("ui.negativeHelp", "Negative prompts are unavailable for browser image generation.")}</p></InlineHelp>}
        {promptAssistant && <section className="image-prompt-assistant" aria-label="Prompt Assistant result">
          <div className="llm-field-heading"><span>Prompt LLM{promptAssistant.modelLabel || assistantResult?.modelLabel ? ` · ${promptAssistant.modelLabel ?? assistantResult?.modelLabel}` : ""}</span><InlineHelp label="Prompt LLM"><p>{t("image.llmHelp", "Prompt LLM is separate from Image Model. Optimize changes prompt text only; Generate still uses the selected image model.")}</p></InlineHelp><button type="button" className="secondary-button tiny" onClick={() => void runPromptAssistant()} disabled={!promptAssistant.onOptimize || promptAssistant.busy || assistantEditing || promptAssistant.available === false}>{promptAssistant.busy || assistantEditing ? "Optimizing…" : assistantResult ? "Re-optimize" : "Optimize prompt"}</button></div>
          {promptAssistant.options?.length ? <label className="field-label">Prompt LLM<SelectMenu ariaLabel="Image Prompt LLM" value={promptAssistant.selectedKey ?? ""} onValueChange={(value) => promptAssistant.onSelectionChange?.(value)} placeholder="Select a Prompt LLM" options={promptAssistant.options.map((item) => ({ value: item.key, label: `${item.label} · ${item.providerLabel}${item.verification === "configured" ? " · configured" : item.verification === "fake" ? " · simulation" : ""}`, disabled: !item.available }))} /></label> : null}
          {promptAssistant.options?.find((item) => item.key === promptAssistant.selectedKey)?.requiresExternalEgress && <label className="assistant-egress-consent"><input type="checkbox" checked={promptAssistant.externalEgressApproved === true} onChange={(event) => promptAssistant.onExternalEgressApprovedChange?.(event.target.checked)} />Allow this Prompt LLM request to use the configured remote provider{(() => { const budget = promptAssistant.options?.find((item) => item.key === promptAssistant.selectedKey)?.defaultMaxCostMicros; return budget ? ` · max ${(budget / 1_000_000).toFixed(2)}` : ""; })()}</label>}
          {assistantResult && <p className="form-hint" role="status">Assistant updated the final prompt directly. Edit the Final Prompt above, then Generate when ready.</p>}
          {promptAssistant.error && <p className="form-error" role="alert">{promptAssistant.error}</p>}
        </section>}
      </div>}
    </div> : null}

    {!mediaFirst && referencePlanSection}
    {suggestedMaterialAssetId && <div><span>素材の参照画像を使用できます。</span><button type="button" className="secondary-button" disabled={!readyImageAssets.some((asset) => asset.assetId === suggestedMaterialAssetId) || selectedGenericInputAssetIds.length >= maxReferenceAssets} onClick={() => { if (!selectedAssetIds.includes(suggestedMaterialAssetId)) toggleAsset(suggestedMaterialAssetId); setSuggestedMaterialAssetId(undefined); }}>参照画像に追加</button><button type="button" className="text-button" onClick={() => setSuggestedMaterialAssetId(undefined)}>閉じる</button></div>}
    {usesFixedRecipe && fixedRecipe ? <ImageWorkbenchSection name="references" title="AnyAngle camera transfer" enabled={mediaFirst} expanded>
    <fieldset className="image-reference-picker image-fixed-recipe-slots" data-inspector-section="inputs" aria-label="AnyAngle camera transfer">
      <legend>AnyAngle camera transfer</legend>
      <div className="image-fixed-recipe-slot-grid">
        {fixedRecipe.inputSlots.map((slot) => {
          const assetId = fixedSlotAssetByRole.get(slot.role);
          const libraryAsset = assetId ? readyImageAssets.find((asset) => asset.assetId === assetId) : undefined;
          const inline = assetId ? inlineAttachments.find((attachment) => attachment.assetId === assetId) : inlineAttachments.find((attachment) => attachment.role === slot.role);
          const label = libraryAsset?.label ?? inline?.label ?? slot.label;
          const filled = Boolean(assetId);
          return <div className={filled ? "image-fixed-recipe-slot is-filled" : "image-fixed-recipe-slot"} key={slot.role} data-role={slot.role}>
            <div className="image-fixed-recipe-slot-heading">
              <b className="reference-order-badge" aria-label={`Image ${slot.imageNumber}`}>Image {slot.imageNumber}</b>
              <strong>{slot.label}</strong><InlineHelp label={slot.label}><p>{slot.description}</p></InlineHelp>
            </div>
            <div className="image-fixed-recipe-slot-preview">
              {libraryAsset ? <ProtectedAssetImage asset={libraryAsset} alt={label} loadAssetMedia={loadAssetMedia} /> : inline?.previewUrl ? <img src={inline.previewUrl} alt={label} /> : <span className="image-fixed-recipe-slot-empty" aria-hidden="true" />}
            </div>
            {filled && <span className="image-fixed-recipe-slot-label">{label}</span>}
            <div className="image-fixed-recipe-slot-actions">
              <button type="button" className="secondary-button" aria-label={`Select ${slot.label} from Library`} onClick={() => { setPendingFixedSlotRole(slot.role); onOpenLibrary(); }}>{filled ? "Replace from Library" : "Library"}</button>
              <label className="secondary-button image-fixed-recipe-upload" aria-label={`${filled ? "Replace" : "Upload"} ${slot.label}`}>
                {filled ? "Replace" : "Upload"}
                <input type="file" accept="image/*" className="sr-only" onChange={(event) => { const file = event.target.files?.[0]; if (file) addInlineFiles([file], inline && !assetId ? inline.id : undefined, slot.role); event.target.value = ""; }} />
              </label>
              {filled && <button type="button" className="icon-button" aria-label={`Clear ${slot.label}`} onClick={() => clearFixedSlot(slot.role)}>×</button>}
            </div>
          </div>;
        })}
      </div>
      <div className="image-fixed-recipe-slot-toolbar">
        <button type="button" className="secondary-button" aria-label="Swap fixed recipe images" onClick={swapFixedSlots} disabled={fixedSlotAssetByRole.size < 1}>Swap</button>
      </div>
      {missingFixedSlots.length > 0 && <p className="form-error" role="alert">Missing required slots: {missingFixedSlots.map((slot) => slot.label).join(", ")}</p>}
      {inlineAttachments.filter((item) => item.role === "analysis").length > 0 && <div className="selected-reference-list inline-attachment-list" aria-label="Analysis image attachments">{inlineAttachments.filter((item) => item.role === "analysis").map((attachment) => <div key={attachment.id} style={{ display: "grid", gap: ".35rem", alignContent: "start", maxWidth: "28rem", minWidth: 0 }}>
        <div className={attachment.error ? "selected-reference inline-attachment invalid" : "selected-reference inline-attachment"}>
          <img src={attachment.previewUrl} alt={attachment.label} />
          <span>{attachment.label}{attachment.uploading ? " · アップロード中" : attachment.error ? ` · ${attachment.error}` : ""}</span>
          <button type="button" className="icon-button" aria-label={`画像を削除 ${attachment.label}`} onClick={() => removeInlineAttachment(attachment.id)}>×</button>
        </div>
        {attachment.assetId && attachment.checksum && !attachment.uploading && !attachment.error && renderImageContextAction(attachment.assetId, attachment.checksum)}
          {roleRefMode === "anima_role_ref_kv_sdpose" && attachment.assetId && attachment.checksum && !attachment.uploading && !attachment.error && attachmentRoleForAsset(attachment.assetId, attachment.role) === "pose_structure" && imageToolsApiClient?.getRun && <button type="button" className="secondary-button tiny" disabled={posePreviewBusy} onClick={() => void previewPose({ assetId: attachment.assetId!, checksum: attachment.checksum!, label: attachment.label, mediaType: "picture", mimeType: "image/png", state: "ready", contentUrl: `/api/v1/assets/${attachment.assetId}/content` })}>Preview SDPose</button>}
      </div>)}</div>}
    </fieldset>
    </ImageWorkbenchSection> : <ImageWorkbenchSection name="references" title={mediaFirst ? "画像入力" : preciseReferenceSupported ? "精密参照" : "参照画像"} enabled={mediaFirst} expanded={selectedAssets.length > 0 || inlineAttachments.length > 0}>
    {preciseReferenceSupported && <InlineHelp label={t("image.reference", "Reference images")}><p>{t("image.preciseHelp", "Precise references retain character appearance and style. Generation consumes Anlas.")}</p></InlineHelp>}
    <fieldset className="image-reference-picker" data-inspector-section="inputs"><legend>{preciseReferenceSupported ? (() => { const modes = new Set(selectedGenericInputAssetIds.map((id) => imageSemantics.preciseReferences?.find((item) => item.assetId === id)?.mode ?? "character_and_style")); return modes.size > 1 ? "精密参照（複数モード）" : modes.has("character") ? "キャラクター参照" : modes.has("style") ? "スタイル参照" : modes.has("costume") ? "衣装参照" : "キャラクター＋スタイル参照"; })() : t("image.reference", "Reference images")} <InlineHelp label="Reference images"><p>{t("image.referenceHelp", "Choose ready Library images, or drop/paste an image here. A dropped image defaults to Base / img2img when supported; use the role control to change it.")}</p>{selectedImageModel?.providerFamily === "qwen" && (qwenComfy21Selected ? <><p>{t("image.qwenComfy21Help", "Qwenは参照画像を表示された順に使います。編集内容はプロンプトで指定してください。")}</p></> : <><p>{t("image.qwenHelp", "Qwen receives references in the numbered order shown below. Specify edits in the prompt; enable transparent background for transparent assets.")}</p></>)}</InlineHelp> <span className="optional">{mossSnapRefSelected ? "必須" : t("image.optional", "optional")} · {selectedGenericInputAssetIds.length}/{maxReferenceAssets} {t("image.referenceSlots", "reference slots")} · {allInputAssetIds.length}/{maxInputAssets} {t("image.total", "total")}</span></legend>
      {ph3Selected && <p className="form-hint">MiniMax-H3: 画像なしでテキストから生成できます。画像を使う場合、1枚目が編集元、2枚目以降が参照画像です（合計8枚まで）。矢印で順序を変更できます。</p>}
      {mossSnapRefSelected && <p className="form-hint">同じキャラクターの画像を1〜4枚追加し、着せ替える衣装をプロンプトに書いてください。</p>}
      {unavailableReferences.length > 0 && <div className="image-reference-unavailable" role="group" aria-label="利用できない参照画像">
        <p className="form-error" role="alert">参照画像をLibraryで確認するか、選択から外してください。未解決の参照は生成に使用しません。</p>
        {unavailableReferences.map((item) => <div key={item.assetId}><span>{item.label}: {item.reason}</span><button type="button" className="text-button tiny" aria-label={`Remove ${item.label}`} onClick={() => toggleAsset(item.assetId)}>Remove</button></div>)}
        <button type="button" className="text-button" onClick={onOpenLibrary}>Open Library</button>
      </div>}
      {ph3Selected && orderedReferenceKeys.length > 0 && <div className="selected-reference-list" aria-label="順序付き参照画像">{orderedReferenceKeys.map((key, index) => {
        const asset = key.startsWith("asset:") && !unavailableReferences.some((item) => item.assetId === key.slice(6)) ? selectedAssets.find((item) => item.assetId === key.slice(6)) : undefined;
        const inline = key.startsWith("inline:") ? inlineAttachments.find((item) => `inline:${item.id}` === key) : undefined;
        if (!asset && !inline) return null;
        const label = asset?.label ?? inline!.label;
        return <div className="selected-reference" key={key} style={{ minWidth: 0 }}>
          {asset ? <ProtectedAssetImage asset={asset} alt={label} loadAssetMedia={loadAssetMedia} /> : <img src={inline!.previewUrl} alt={label} />}
          <b className="reference-order-badge">Image {index + 1}</b><span>{label}{inline?.uploading ? " · アップロード中" : inline?.error ? ` · ${inline.error}` : ""}</span>
          <button type="button" className="icon-button" aria-label={`Move ${label} earlier`} disabled={index === 0} onClick={() => moveOrderedReference(key, -1)}>↑</button>
          <button type="button" className="icon-button" aria-label={`Move ${label} later`} disabled={index === orderedReferenceKeys.length - 1} onClick={() => moveOrderedReference(key, 1)}>↓</button>
          {inline && <label className="icon-button" aria-label={`Replace inline image ${label}`}><input type="file" accept="image/*" aria-label={`Replace inline image ${label}`} className="sr-only" onChange={(event) => { const file = event.target.files?.[0]; if (file) addInlineFiles([file], inline.id); event.target.value = ""; }} />↻</label>}
          <button type="button" className="icon-button" aria-label={`Remove ${label}`} onClick={() => { const id = asset?.assetId ?? inline?.assetId; if (id && selectedAssetIds.includes(id)) toggleAsset(id); inlineAttachments.filter((item) => item.id === inline?.id || (id && item.assetId === id)).forEach((item) => removeInlineAttachment(item.id)); }}>×</button>
        </div>;
      })}</div>}
      {!ph3Selected && selectedAssets.length > 0 && <div className="selected-reference-list" aria-label="Selected reference images">{selectedAssets.map((asset) => <div key={asset.assetId} style={{ display: "grid", gap: ".35rem", alignContent: "start", maxWidth: "16rem", minWidth: 0 }}>
        <div className="selected-reference"><ProtectedAssetImage asset={asset} alt={asset.label} loadAssetMedia={loadAssetMedia} />{referenceNumberByAssetId.get(asset.assetId) && <b className="reference-order-badge">Image {referenceNumberByAssetId.get(asset.assetId)}</b>}<span>{asset.label}</span>{attachmentRoleControl(asset.assetId, asset.label)}<button type="button" className="icon-button" aria-label={`Clear selected reference ${asset.label}`} onClick={() => toggleAsset(asset.assetId)}>×</button></div>
        {renderImageContextAction(asset.assetId, asset.checksum)}
        {roleRefMode === "anima_role_ref_kv_sdpose" && attachmentRoleForAsset(asset.assetId) === "pose_structure" && imageToolsApiClient?.getRun && <button type="button" className="secondary-button tiny" disabled={posePreviewBusy} onClick={() => void previewPose(asset)}>{posePreviewBusy ? "Preparing SDPose preview..." : "Preview SDPose"}</button>}
      </div>)}</div>}
      {posePreview && <div className="selected-reference" role="status"><ProtectedAssetImage asset={posePreview} alt="SDPose preview" loadAssetMedia={loadAssetMedia} /><span>SDPose preview</span><button type="button" className="icon-button" aria-label="Close SDPose preview" onClick={() => setPosePreview(undefined)}>Close</button></div>}
      {!ph3Selected && inlineAttachments.length > 0 && <div className="selected-reference-list inline-attachment-list" aria-label="Inline image attachments">{inlineAttachments.map((attachment, inlineIndex) => {
        const renaming = renamingInlineId === attachment.id;
        const referenceNumber = attachment.assetId ? referenceNumberByAssetId.get(attachment.assetId) : (selectedImageModel?.providerFamily === "qwen" ? selectedAssets.length + inlineIndex + 1 : undefined);
        return <div key={attachment.id} style={{ display: "grid", gap: ".35rem", alignContent: "start", maxWidth: "28rem", minWidth: 0 }}>
          <div className={attachment.error ? "selected-reference inline-attachment invalid" : "selected-reference inline-attachment"}>
            <img src={attachment.previewUrl} alt={attachment.label} />
            {referenceNumber && <b className="reference-order-badge">Image {referenceNumber}</b>}
            <span>{attachment.label}{attachment.uploading ? " · uploading" : attachment.error ? ` · ${attachment.error}` : ""}</span>
            {attachmentRoleControl(attachment.assetId, attachment.label, attachment.role)}
            {attachment.assetId && (renaming ? <form className="inline-asset-rename" aria-label={`Rename ${attachment.label}`} onSubmit={(event) => { event.preventDefault(); void renameInlineAttachment(attachment); }} onClick={(event) => event.stopPropagation()}>
              <input aria-label="Inline asset name" value={renameInlineValue} maxLength={160} autoFocus onChange={(event) => setRenameInlineValue(event.target.value)} />
              <button type="submit" className="text-button tiny" disabled={renameInlineBusy || !renameInlineValue.trim()}>Save</button>
              <button type="button" className="text-button tiny" onClick={() => setRenamingInlineId(undefined)} disabled={renameInlineBusy}>Cancel</button>
            </form> : <button type="button" className="text-button tiny" onClick={(event) => { event.stopPropagation(); setRenamingInlineId(attachment.id); setRenameInlineValue(attachment.label); }}>Rename</button>)}
            {selectedImageModel?.providerFamily === "qwen" && <button type="button" className="icon-button" aria-label={`Move ${attachment.label} earlier`} disabled={inlineIndex === 0} onClick={() => moveInlineAttachment(attachment.id, -1)}>↑</button>}
            {selectedImageModel?.providerFamily === "qwen" && <button type="button" className="icon-button" aria-label={`Move ${attachment.label} later`} disabled={inlineIndex === inlineAttachments.length - 1} onClick={() => moveInlineAttachment(attachment.id, 1)}>↓</button>}
            <label className="icon-button" aria-label={`Replace inline image ${attachment.label}`}><input type="file" accept="image/*" aria-label={`Replace inline image ${attachment.label}`} className="sr-only" onChange={(event) => { const file = event.target.files?.[0]; if (file) addInlineFiles([file], attachment.id); event.target.value = ""; }} />↻</label>
            <button type="button" className="icon-button" aria-label={`Remove inline image ${attachment.label}`} onClick={() => removeInlineAttachment(attachment.id)}>×</button>
          </div>
          {attachment.assetId && attachment.checksum && !attachment.uploading && !attachment.error && renderImageContextAction(attachment.assetId, attachment.checksum)}
          {roleRefMode === "anima_role_ref_kv_sdpose" && attachment.assetId && attachment.checksum && !attachment.uploading && !attachment.error && attachmentRoleForAsset(attachment.assetId, attachment.role) === "pose_structure" && imageToolsApiClient?.getRun && <button type="button" className="secondary-button tiny" disabled={posePreviewBusy} onClick={() => void previewPose({ assetId: attachment.assetId!, checksum: attachment.checksum!, label: attachment.label, mediaType: "picture", mimeType: "image/png", state: "ready", contentUrl: `/api/v1/assets/${attachment.assetId}/content` })}>Preview SDPose</button>}
        </div>;
      })}</div>}
      <div className={dragActive ? "inline-attachment-dropzone active" : "inline-attachment-dropzone"} role="button" tabIndex={0} aria-label="Drop or paste image attachment" onDragEnter={(event) => { event.preventDefault(); setDragActive(true); }} onDragOver={(event) => { event.preventDefault(); setDragActive(true); }} onDragLeave={(event) => { event.preventDefault(); setDragActive(false); }} onDrop={onDropAttachment} onPaste={onPasteAttachment} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); (event.currentTarget.querySelector("input[type=file]") as HTMLInputElement | null)?.click(); } }}><span>{dragActive ? t("image.release", "Release to attach image") : t("image.drop", "Drop or paste an image")}</span><label className="text-button">{t("image.browse", "Browse")}<input type="file" accept="image/*" multiple className="sr-only" onChange={(event) => { handleInitiateImageInput(Array.from(event.target.files ?? [])); event.target.value = ""; }} /></label></div>
      {readyImageAssets.length === 0 ? <div className="image-reference-empty"><p>{t("image.noAssets", "No ready image assets yet.")}</p><button type="button" className="text-button" onClick={onOpenLibrary}>{t("image.openLibrary", "Open Library →")}</button></div> : <div className="reference-asset-grid" role="list">{readyImageAssets.map((asset) => { const selected = selectedAssetIds.includes(asset.assetId) && (!ph3Selected || asset.assetId !== ph3MaskAssetId); const inline = ph3Selected ? inlineAttachments.find((item) => item.role !== "analysis" && item.assetId === asset.assetId) : undefined; const semantic = semanticAssetIds.includes(asset.assetId); const active = selected || Boolean(inline) || (!ph3Selected && semantic); const disabled = !active && (ph3Selected ? orderedReferenceKeys.length : selectedGenericInputAssetIds.length) >= maxReferenceAssets; return <ReferenceAssetPickerCard key={asset.assetId} asset={asset} active={active} disabled={disabled} loadAssetMedia={loadAssetMedia} onSelect={() => { if (inline) removeInlineAttachment(inline.id); if (selected) toggleAsset(asset.assetId); else if (!inline && (semantic || (ph3Selected && asset.assetId === ph3MaskAssetId))) applyAttachmentRole(asset.assetId, "reference"); else if (!inline) toggleAsset(asset.assetId); }} />; })}</div>}
    </fieldset>
    </ImageWorkbenchSection>}
    <ImageWorkspaceSlot name="bottom"><ImageWorkbenchSection name="basic" title="サイズ・Seed" expanded={mediaInspectorTab === "settings"} enabled={mediaFirst}>
    {qwenComfy21EditMode && <p className="form-hint" role="note">参照画像は表示された順に使います。編集サイズは1枚目の画像の向きと縦横比を基準に、約100万画素・32px単位でサーバーが決定します。</p>}
    {imageWorkspaceLayout && frameWidthControl && frameHeightControl && <ImageAspectChoices width={frameWidthControl} height={frameHeightControl} currentWidth={Number(generationSettings.width ?? frameWidthControl.defaultValue ?? 1024)} currentHeight={Number(generationSettings.height ?? frameHeightControl.defaultValue ?? 1024)} disabled={!selectedImageModel?.available || usesFixedRecipe || qwenComfy21EditMode} isValid={(width, height) => (!(localDiffusersSelected || ph3Selected) || (localDimensionValueValid(width, localWidthControl) && localDimensionValueValid(height, localHeightControl))) && (!ph3Selected || width * height <= 8_500_000)} onChange={(width, height) => { markDraftMutation(); generationSettingsDirtyRef.current = true; setGenerationSettings(current => ({ ...current, width, height })); setError(undefined); }} />}
    {flux3KleinSelected && flux3KleinPresets.length > 0 && <div className="image-generation-options image-size-presets" data-inspector-section="settings" aria-label="FLUX3 2K output size">
      <label htmlFor="flux3-klein-size-preset">2K output frame
        {mediaFirst
          ? <SelectMenu id="flux3-klein-size-preset" ariaLabel="FLUX3 2K output frame" value={flux3KleinSizePresetId} placeholder="Select a 2K frame" options={flux3KleinPresets.map((item) => ({ value: item.id, label: item.label }))} onValueChange={updateFlux3KleinSize} />
          : <select id="flux3-klein-size-preset" className="studio-select" aria-label="FLUX3 2K output frame" value={flux3KleinSizePresetId} onChange={(event) => updateFlux3KleinSize(event.target.value)}><option value="">{t("image.customDimensions", "Custom dimensions")}</option>{flux3KleinPresets.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select>}
      </label>
      <p className="form-hint" role="note">FLUX3の通常生成・参照編集で共有する長辺2048pxの明示フレームです。</p>
    </div>}
    {!browserTransportSelected && selectionSizePresets.length > 0 ? <div className="image-generation-options" data-inspector-section="settings"><label htmlFor="image-size-preset">{t("image.size", "Image size")}</label>{mediaFirst ? <SelectMenu id="image-size-preset" ariaLabel="Image size" value={sizePresetId} placeholder={t("image.selectSize", "Select a size")} disabled={!selectionSizePresets.length} options={[...selectionSizePresets.map((option) => ({ value: option.id, label: option.label })), ...(capabilities.customSize ? [{ value: "custom", label: t("image.customSize", "Custom size (metered)") }] : [])]} onValueChange={(nextValue) => { markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setSizePresetId(nextValue); setGenerationSettings((current) => ({ ...current, size_preset_id: nextValue, accept_metered_generation: false })); setMeteredConfirmed(false); setError(undefined); }} /> : <select id="image-size-preset" aria-label="Image size" value={sizePresetId} onChange={(event) => { markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setSizePresetId(event.target.value); setGenerationSettings((current) => ({ ...current, size_preset_id: event.target.value, accept_metered_generation: false })); setMeteredConfirmed(false); setError(undefined); }} disabled={!selectionSizePresets.length}><option value="" disabled>{t("image.selectSize", "Select a size")}</option>{selectionSizePresets.map((option) => <option key={option.id} value={option.id}>{option.label}</option>)}{capabilities.customSize && <option value="custom">{t("image.customSize", "Custom size (metered)")}</option>}</select>}
      {customSizeSelected && <div className="image-custom-size-fields"><div><label htmlFor="image-custom-width">{t("image.width", "Width")}</label><input ref={customWidthRef} id="image-custom-width" aria-label="Custom width" type="number" min={capabilities.minWidth} max={capabilities.maxWidth} step={capabilities.sizeAlignment} value={customWidth} onChange={(event) => { markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setCustomWidth(event.target.value); setGenerationSettings((current) => ({ ...current, width: Number(event.target.value) })); }} /></div><div><label htmlFor="image-custom-height">{t("image.height", "Height")}</label><input id="image-custom-height" aria-label="Custom height" type="number" min={capabilities.minHeight} max={capabilities.maxHeight} step={capabilities.sizeAlignment} value={customHeight} onChange={(event) => { markDraftMutation(); imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setCustomHeight(event.target.value); setGenerationSettings((current) => ({ ...current, height: Number(event.target.value) })); }} /></div></div>}
      {customSizeSelected && <p className="form-hint" role="status">Custom dimensions can consume Anlas. Use multiples of {capabilities.sizeAlignment} up to {capabilities.maxWidth} × {capabilities.maxHeight}.</p>}
    </div> : dimensionControlsSelected || regionControlsSelected ? null : <div className="image-generation-options" data-inspector-section="settings"><label htmlFor="image-aspect-ratio">{t("image.aspect", "Aspect ratio")} <span className="optional">{t("image.optional", "optional")}</span></label>{mediaFirst ? <SelectMenu id="image-aspect-ratio" ariaLabel="Aspect ratio" value={aspectRatio} placeholder="Auto" disabled={!selectedImageModel?.available || (browserTransportSelected ? !browserAspectOptions.length : !capabilities.aspectRatios.length)} options={[{ value: "__auto__", label: "Auto" }, ...(browserTransportSelected ? browserAspectOptions : capabilities.aspectRatios).map((option) => ({ value: option.value, label: option.label, disabled: option.enabled === false }))]} onValueChange={(nextValue) => { const normalized = nextValue === "__auto__" ? "" : nextValue; imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setAspectRatio(normalized); setGenerationSettings((current) => ({ ...current, aspect_ratio: normalized })); }} /> : <select id="image-aspect-ratio" aria-label="Aspect ratio" value={aspectRatio} onChange={(event) => { imageSettingsDirtyRef.current = true; generationSettingsDirtyRef.current = true; setAspectRatio(event.target.value); setGenerationSettings((current) => ({ ...current, aspect_ratio: event.target.value })); }} disabled={!selectedImageModel?.available || (browserTransportSelected ? !browserAspectOptions.length : !capabilities.aspectRatios.length)}><option value="">Auto</option>{(browserTransportSelected ? browserAspectOptions : capabilities.aspectRatios).map((option) => <option key={option.value} value={option.value} disabled={option.enabled === false}>{option.label}</option>)}</select>}</div>}
    {mediaFirst && seedSupported && <ImageWorkspaceSlot name={imageWorkspaceLayout ? "bottom" : "inline"}><div className="image-generation-options image-seed-control" data-inspector-section="settings"><label htmlFor="image-seed">{imageWorkspaceLayout ? "シード" : <>Seed <span className="optional">optional</span></>}</label><span className="image-seed-field"><input id="image-seed" className="studio-number-input" aria-label="Seed" type="number" min={0} placeholder={imageWorkspaceLayout ? "ランダム" : undefined} value={typeof seedValue === "number" ? seedValue : ""} onChange={(event) => { markDraftMutation(); generationSettingsDirtyRef.current = true; setGenerationSettings((current) => ({ ...current, seed: event.target.value ? Number(event.target.value) : "" })); setError(undefined); }} />{imageWorkspaceLayout && typeof seedValue === "number" && <button type="button" className="image-seed-clear" aria-label="シードをクリア（毎回ランダム）" title="クリア（毎回ランダム）" onClick={() => { markDraftMutation(); generationSettingsDirtyRef.current = true; setGenerationSettings((current) => ({ ...current, seed: "" })); setError(undefined); }}>×</button>}</span>{imageWorkspaceLayout && <button type="button" className="icon-button image-seed-random" aria-label="ランダムなシードを入れる" title="ランダムなシードを入れる" onClick={() => { markDraftMutation(); generationSettingsDirtyRef.current = true; setGenerationSettings((current) => ({ ...current, seed: Math.floor(Math.random() * 2_147_483_647) })); setError(undefined); }}><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5" /></svg></button>}</div></ImageWorkspaceSlot>}
    {!imageWorkspaceLayout && imageSaveSection}
    </ImageWorkbenchSection></ImageWorkspaceSlot>
    {variationProgramApiClient && <PromptProfileSettings key={projectScopeKey} apiClient={variationProgramApiClient} scopeKey={projectScopeKey} onEnabledChange={setPromptProfileRulesEnabled} />}
    {variationProgramApiClient && <details className="image-workbench-section" data-image-section="continuous" open={imageSubmode === "variations"} onToggle={event => { const open = event.currentTarget.open; setImageSubmode(open ? "variations" : "manual"); }}><summary>連続生成</summary><div className="image-workbench-section-body">
    {imageSubmode === "variations" && <VariationProgramComposer onOpenMaterials={onOpenMaterials ?? onOpenLibrary} apiClient={variationProgramApiClient} imageRequest={buildImageBaseInput("variation", projectArtifactPin(activeCreationArtifact))} imageRequestFingerprint={JSON.stringify({ prompt: positivePrompt, negativePrompt, inputAssetIds: allInputAssetIds, imageSemantics, imageModelSelectionId: selectedImageModelId, generationSettings, sizePresetId, customWidth, customHeight, meteredConfirmed, aspectRatio, presetIds: activePresetStack, promptFragments: commandDraft.fragments ?? [], creationArtifactPin: projectArtifactPin(activeCreationArtifact) })} onJobCreated={onJobCreated} imageModelLabel={selectedImageModel?.label} styleSourceBlockedReason={usesFixedRecipe ? "固定RecipeではStyle比較の共通条件を作成できません。" : commandDraft.directives.length ? "共通Prompt比較ではDirect Compose素材を外してください。素材を使う場合は通常VariationでPreviewしてください。" : !modelReady ? "利用可能なImage Modelを選択してください。" : undefined} assets={assets} presets={presetItems} models={selections} loadAssetMedia={loadAssetMedia} />}</div></details>}
    <ImageWorkspaceSlot name="settings"><ImageWorkbenchSection name="advanced" title={<><span>生成パラメーター</span>{mediaFirst && selectedImageModel?.structuredCapabilities?.alphaOutput && selectedImageModel.providerFamily !== "qwen" && <InlineHelp label="Alpha output"><p>{t("image.alphaHelp", "Alpha PNG is supported. Add “transparent background”, “has alpha”, or “alpha transparency” to the Prompt.")}</p></InlineHelp>}</>} expanded={mediaInspectorTab === "settings"} enabled={mediaFirst}>
    {ph3Selected && <p className="form-hint" role="note">MiniMax-H3 の固定 8 step Euler レシピを使用します。幅・高さは64〜8192、32の倍数、合計850万画素以下です。ネガティブプロンプト、CFG、ステップ・スケジューラー、強度、インペイント、Vibe、キャラクター・領域指定には対応していません。</p>}
    {ph3Selected && !ph3DimensionsValid && <p className="form-error" role="alert">幅・高さを32の倍数（64〜8192）、合計850万画素以下にしてください。</p>}
    {selectedImageModel?.providerFamily === "qwen" && <p className="form-hint" role="note">Qwen Research License: 研究・評価目的の非商用利用向けです。商用利用には別途ライセンスが必要です。参照画像は最大10枚。{qwenComfy21Selected && modelControls.some((control) => control.id === "lora_strength") ? " 追加LoRAのライセンスは未確認です。" : ""}</p>}
    {modelControls.length > 0 && <div className="image-generation-options image-model-controls" data-inspector-section="settings" aria-label="Image model settings"><p className="field-label">{t("image.settings", "Image settings")}</p>{modelControls.filter((control) => {
      if (mediaFirst && !browserTransportSelected && control.id.toLowerCase() === "seed") return false;
      const isV2 = generationSettings.reference_mode === "anima_ref_adapter_v2";
      const isSnaprefV2s = generationSettings.reference_mode === "anima_snapref_v2s";
      if (control.id.startsWith("snapref_")) {
        const strengthSlot = /^snapref_strength_(\d+)$/.exec(control.id);
        return isSnaprefV2s && (!strengthSlot || Number(strengthSlot[1]) <= selectedGenericInputAssetIds.length);
      }
      const mossWeightSlot = /^moss_ref_weight_(\d+)$/.exec(control.id);
      if (mossWeightSlot) return Number(mossWeightSlot[1]) <= effectiveGenericInputAssetIds.length;
      if (control.id.startsWith("reference_v2_")) return isV2;
      if (control.id === "reference_role_ref_kv_strength") return roleRefActive;
      if ((isV2 || isSnaprefV2s || roleRefActive) && ["reference_patch_id", "reference_strength", "reference_start_percent", "reference_end_percent"].includes(control.id)) return false;
      return true;
    }).sort((a, b) => {
      if (!imageWorkspaceLayout) return 0;
      const priority = (id: string) => /^(sampler|sampler_name)$/i.test(id) ? 0 : /^(scheduler|scheduler_name)$/i.test(id) ? 1 : /^(cfg|cfg_scale|guidance|guidance_scale|scale)$/i.test(id) ? 2 : /^(steps|step_count|num_inference_steps)$/i.test(id) ? 3 : 4;
      return priority(a.id) - priority(b.id);
    }).map((control) => {
      const value = resolveImageControlValue(control, generationSettings[control.id] ?? control.defaultValue ?? "");
      const retiredReference = control.id === "reference_patch_id" && value === RETIRED_ANIMA_INPAINT_REFERENCE_ID;
      const controlOptions = retiredReference ? [{ value: RETIRED_ANIMA_INPAINT_REFERENCE_ID, label: `${RETIRED_ANIMA_INPAINT_REFERENCE_ID} · Retired`, enabled: false }, ...(control.options ?? []).filter((option) => option.value !== RETIRED_ANIMA_INPAINT_REFERENCE_ID)] : control.options ?? [];
      const disabled = control.enabled === false || !selectedImageModel?.available
        || (qwenComfy21EditMode && /^(width|height)$/i.test(control.id));
      const fixedNumeric = (control.type === "number" || control.type === "range")
        && typeof control.min === "number"
        && typeof control.max === "number"
        && control.min === control.max;
      const descriptionHelp = control.description ? <InlineHelp label={control.label}><p>{control.description}</p></InlineHelp> : null;
      const isNumeric = control.type === "number" || control.type === "range";
      const controlLayout = isNumeric ? "numeric" : "fullwidth";
      if (control.type === "select") return <label key={control.id} htmlFor={`image-control-${control.id}`} data-control-id={control.id} data-control-type="select" data-control-layout={controlLayout}>{control.label}{descriptionHelp}{mediaFirst ? <SelectMenu id={`image-control-${control.id}`} ariaLabel={control.label} value={String(value)} placeholder={`Select ${control.label}`} disabled={disabled} options={controlOptions.map((option) => ({ value: option.value, label: option.label, disabled: option.enabled === false, description: option.enabled === false ? option.issues?.[0]?.message : undefined }))} onValueChange={(nextValue) => updateGenerationSetting(control.id, nextValue)} /> : <select id={`image-control-${control.id}`} className="studio-select" aria-label={control.label} value={String(value)} disabled={disabled} onChange={(event) => updateGenerationSetting(control.id, event.target.value)}><option value="" disabled>Select {control.label}</option>{controlOptions.map((option) => <option key={option.value} value={option.value} disabled={option.enabled === false}>{option.label}{option.enabled === false && option.issues?.[0] ? ` · ${option.issues[0].message}` : ""}</option>)}</select>}</label>;
      if (control.type === "boolean") return <label className="checkbox-label" key={control.id} data-control-id={control.id} data-control-type="boolean" data-control-layout={controlLayout}><input id={`image-control-${control.id}`} className="studio-checkbox" type="checkbox" aria-label={control.label} checked={value === true || value === "true"} disabled={disabled} onChange={(event) => updateGenerationSetting(control.id, event.target.checked)} /> {control.label}{descriptionHelp}</label>;
      if (control.type === "number" || control.type === "range") return <ImageWorkspaceSlot key={control.id} name={imageWorkspaceLayout && (control.id === "width" || control.id === "height") ? "bottom" : "inline"}><label htmlFor={`image-control-${control.id}`} data-control-id={control.id} data-control-type={control.type} data-control-layout={controlLayout}>{imageWorkspaceLayout && (control.id === "width" || control.id === "height") ? <span className="image-dimension-prefix" aria-hidden="true">{control.id === "width" ? "W" : "H"}</span> : control.label}{imageWorkspaceLayout && (control.id === "width" || control.id === "height") ? null : descriptionHelp}{imageWorkspaceLayout && !/^(width|height|seed)$/i.test(control.id) && !fixedNumeric && typeof control.min === "number" && typeof control.max === "number" && <input className="image-setting-slider" style={{ "--image-slider-progress": `${Math.max(0, Math.min(100, (Number.isFinite(Number(value)) && control.max > control.min ? (Number(value) - control.min) / (control.max - control.min) : 0) * 100))}%` } as CSSProperties} type="range" aria-label={`${control.label} slider`} min={control.min} max={control.max} step={control.step} value={String(value)} disabled={disabled} onChange={(event) => updateGenerationSetting(control.id, Number(event.target.value))} />}<input id={`image-control-${control.id}`} className={control.type === "range" ? "" : "studio-number-input"} aria-label={control.label} type="number" min={control.min} max={control.max} step={control.step} value={String(value)} disabled={disabled} readOnly={fixedNumeric} aria-readonly={fixedNumeric || undefined} onChange={fixedNumeric ? undefined : (event) => updateGenerationSetting(control.id, qwenComfy21Selected && control.id === "seed" && event.target.value === "" ? "" : Number(event.target.value))} /></label></ImageWorkspaceSlot>;
      return <label key={control.id} htmlFor={`image-control-${control.id}`} data-control-id={control.id} data-control-type={control.type || "text"} data-control-layout={controlLayout}>{control.label}{descriptionHelp}<input id={`image-control-${control.id}`} className="studio-input" aria-label={control.label} type="text" value={String(value)} disabled={disabled} onChange={(event) => updateGenerationSetting(control.id, event.target.value)} /></label>;
    })}</div>}
    {imageWorkspaceLayout && loraSection}
    <ImageRecommendationsPanel key={`${selectedImageModelId}:${selectedLoraStack.map((item) => item.adapterId).join(",")}`} model={selectedImageModel} loras={recommendationLoras} draftPositivePrompt={positivePrompt} draftNegativePrompt={effectiveNegativePrompt} draftSettings={generationSettings} serverSnapshot={activeGenerationJob?.status === "succeeded" ? activeGenerationJob.generationSnapshot : undefined} persistedSwitches={recommendationSwitches} persistedEdits={recommendationEdits} savedRecommendationResourceKeys={savedRecommendationResourceKeys} onSwitchesChange={updateRecommendationSwitches} onRecommendationEdit={(resource, patch) => { markDraftMutation(); setRecommendationEdits((current) => ({ ...current, [`${resource.kind}:${resource.id}`]: { ...current[`${resource.kind}:${resource.id}`], ...patch } })); generationSettingsDirtyRef.current = true; }} onSaveRecommendation={saveRecommendationResource} disabled={!selectedImageModel?.available} />
    {unscopedRecommendationPresetRefs.length > 0 && <p className="form-error" role="alert">{unscopedRecommendationPresetRefs.length} recommendation Preset pin(s) remain in the draft but are withheld until their model/LoRA resource ownership is confirmed. <button type="button" className="text-button tiny" onClick={() => { markDraftMutation(); generationSettingsDirtyRef.current = true; setRecommendationPresetRefs((current) => current.filter((reference) => Boolean(recommendationPresetRefResources[reference.presetId]?.length))); setRecommendationPresetRefResources((current) => Object.fromEntries(Object.entries(current).filter(([, resources]) => resources.length > 0))); setError(undefined); setNotice("保存済み推奨参照を外しました。下書きPromptと通常設定は保持されています。"); }}>保存済み推奨参照を外す</button></p>}
    {!ph3Selected && <ImageQualityControls controls={selectedImageModel?.controls?.length ? selectedImageModel.controls : catalog.controls ?? []} qualityAvailability={selectedImageModel?.qualityAvailability} values={generationSettings} onChange={updateGenerationSetting} mediaFirst={mediaFirst} disabled={!selectedImageModel?.available} />}
    </ImageWorkbenchSection></ImageWorkspaceSlot>
    {imageWorkspaceLayout && imageSaveSection}
    {meteredConfirmationRequired && <label className="checkbox-label"><input type="checkbox" checked={meteredConfirmed} onChange={(event) => updateMeteredConfirmation(event.target.checked)} /> {regionControlsSelected ? "I understand this uses paid generation." : "I understand this may consume Anlas."}</label>}
    {!browserTransportSelected && customSizeSelected && !customDimensionsValid && <p className="form-error" role="alert">Choose valid dimensions aligned to {capabilities.sizeAlignment}px and within the server limits.</p>}


    {mediaFirst && selectedImageModel?.executorKind === "remote_image" && selectedImageModel.structuredCapabilities?.multiCharacter && !preciseReferenceSupported && <ImageWorkbenchSection name="precise-unavailable" title="精密参照"><p className="form-hint">このモデルは精密参照に対応していません。キャラクター画像の精密参照には対応するモデルを選択してください。</p>{selections.find(selection => selection.genericReferenceRequiresMeteredConfirmation && selection.available) && <button type="button" className="secondary-button" onClick={() => { const selection = selections.find(item => item.genericReferenceRequiresMeteredConfirmation && item.available); if (selection) { applyImageModelSelection(selection.imageModelSelectionId); window.setTimeout(() => openImageWorkbenchSection("references"), 0); } }}>精密参照対応モデルに切り替える</button>}</ImageWorkbenchSection>}
    {effectiveDirectModeActive && !directReady && directServiceError && <p className="form-error" role="alert">{directServiceError}</p>}
    {duplicateWarning && <div className="duplicate-generation-warning" role="alert">
      <span>This is the same prompt, model, settings, references and seed as the image you just queued.</span>
      <button type="button" className="secondary-button tiny" onClick={() => { allowDuplicateOnceRef.current = true; setDuplicateWarning(false); runPrimaryAction(); }}>Generate again anyway</button>
      <button type="button" className="text-button tiny" onClick={() => setDuplicateWarning(false)}>Cancel</button>
    </div>}
    {directCharacterConflict && <p className="form-error" role="alert">Character is specified both by slash commands and Advanced Characters. Clear one source before generating.</p>}
    {!usesFixedRecipe && durableArtifactActive && assistantGenerationArtifact && !assistantPinnedInputsFit && <p className="form-error" role="alert">The current revision pins more image inputs than this model allows. Remove extra references before generating.</p>}
    {!modelReady && <div className="image-generation-unavailable" role="status"><strong>{t("image.unavailable", "Image generation is unavailable")}</strong><span>{modelReason || capabilityReason || t("status.preparingReason", "Checking server capability information.")}</span>{onOpenSettings && !selectedImageModelIssues.length && <button type="button" className="secondary-button tiny" onClick={onOpenSettings}>{t("image.openSettings", "Check connection in Settings")}</button>}</div>}
    {activeGenerationJob && <section className="image-generation-live-progress" aria-label="Current image generation progress" aria-live="polite">
      <div className="image-generation-live-progress-heading"><strong>{activeGenerationJob.status === "succeeded" ? "Generation complete" : activeGenerationJob.status === "failed" || activeGenerationJob.status === "quarantined" ? "Generation needs attention" : activeGenerationJob.status === "cancelled" ? "Generation cancelled" : activeGenerationJob.status === "queued" || activeGenerationJob.status === "claimed" ? "Waiting for worker" : activeGenerationJob.status === "output_pending" ? "Saving output" : "Generating"}</strong><span>{Math.max(0, Math.min(100, activeGenerationJob.progress))}%</span></div>
      <div className="queue-progress" aria-label={`Image generation progress: ${Math.max(0, Math.min(100, activeGenerationJob.progress))}%`}><span style={{ width: `${Math.max(0, Math.min(100, activeGenerationJob.progress))}%` }} /></div>
      <p className="form-hint">{activeGenerationJob.status === "running" ? "Qwen denoising progress is reported from the actual inference steps." : activeGenerationJob.status === "output_pending" ? "Inference finished; the generated image is being committed to the Library." : activeGenerationJob.status === "queued" || activeGenerationJob.status === "claimed" ? "The run is queued and will start when the worker claims it." : activeGenerationJob.status === "succeeded" ? "The generated image is saved and available in the project history." : ""}</p>
      {!mediaFirst && imageGenerationErrorMessage(activeGenerationJob.errorCode) && <p className="form-error" role="alert">{imageGenerationErrorMessage(activeGenerationJob.errorCode)}</p>}
    </section>}
    {error && <p className="form-error" role="alert">{error}</p>}
    {notice && <p className="form-hint" role="status">{notice}</p>}
    {repairSequenceApiClient && <RepairSequenceControls
      sourceOutput={serverAuthoritativeReadyOutput?.outputVersionId ? { outputVersionId: serverAuthoritativeReadyOutput.outputVersionId, assetId: serverAuthoritativeReadyOutput.assetId, checksum: serverAuthoritativeReadyOutput.checksum } : undefined}
      maskAssetId={focusPlan?.maskAssetId}
      maskChecksum={focusPlan?.maskChecksum}
      idempotencyKey={repairSequenceIdempotencyRef.current ?? ""}
      focusOutputVersionId={repairSequenceSnapshot?.focusOutputVersionId}
      enabled={repairSequenceEnabled}
      onEnabledChange={(enabled) => {
        markDraftMutation();
        setRepairSequenceEnabled(enabled);
        generationSettingsDirtyRef.current = true;
        if (enabled) {
          setNotice(undefined);
          if (repairSequenceSnapshotRef.current?.status === "cancelled") repairSequenceIdempotencyRef.current = createRepairSequenceIdempotencyKey();
          const snapshot = createRepairSequenceSnapshot("focus_prepare");
          if (snapshot) publishRepairSequenceSnapshot(snapshot);
        } else {
          cancelPendingPrimaryGenerate("The Focus sequence was cleared while the saved revision was loading; Generate was not queued.");
          void cancelRepairSequence();
        }
      }}
      onCancel={() => {
        if (!repairSequenceCancellationStateRef.current?.failed && repairSequenceLateCancellationTargetsRef.current.size) void retryLateCompositeCancellations();
        else void cancelRepairSequence();
      }}
      cancellationPending={repairSequenceCancellationBusy || [...repairSequenceLateCancellationTargetsRef.current.values()].some((target) => target.pending)}
      cancellationError={repairSequenceCancellationError ?? repairSequenceLateCancellationError}
      onResume={() => void resumeRepairSequence()}
      resumeBusy={repairSequenceResumeBusy}
      maskPresets={maskPresets}
      onApplyMaskPreset={applyMaskPhrasePreset}
      snapshot={repairSequenceSnapshot}
      error={restoredFocusSourceError ?? repairSequenceError}
      disabled={busy || !focusPlan || !serverAuthoritativeReadyOutput}
      resumeHelp={<InlineHelp label="修正を再開"><p>{t("image.resumeHelp", "Refresh the existing Body Repair plan and continue with the same source, mask, and idempotency key without recreating Focus Inpaint or the composite.")}</p></InlineHelp>}
      help={<InlineHelp label="Focus Inpaint → Body Repair"><p>{t("image.repairHelp", "The source output remains unchanged. After the focused composite is verified, Body Repair continues automatically with the same idempotency key.")}</p></InlineHelp>}
    />}
    {!mediaFirst && imageSubmode === "manual" && <div className="submit-row image-generation-submit"><span className="submit-note">{inputSummary} · shared queue</span>{!hidePrimaryGenerate && <button className="primary-button" type="button" data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" onClick={() => void submit()} disabled={!canGenerate}>{busy ? "Adding…" : consolidatedPrimary ? "Generate" : "Generate preview"}<span aria-hidden="true">→</span></button>}</div>}
    </div>
    </div>

    {mediaFirst && <ImageWorkspaceSlot name="bottom"><div className="prompt-workbench-actions">
          {!hidePrimaryGenerate && <button className="primary-button" type="button" data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" onClick={runPrimaryAction} disabled={!canGenerate}>{imageWorkspaceLayout && <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="9" cy="9" r="2" /><path d="m21 15-5-5L5 21" /></svg>}{busy ? "Adding…" : "Generate"}</button>}
          <span className={modelReady ? "status-badge ready" : "status-badge quiet"}>{modelReady ? t("status.ready", "Ready") : t("status.unavailable", "Unavailable")}</span>
          <span className="submit-note">{inputSummary} · shared queue</span>
          <details className="generate-auxiliary"><summary aria-label="Generation tools">•••</summary><div>
          {onSaveAsPreset && <button ref={savePresetTriggerRef} type="button" className="secondary-button tiny" onClick={() => { setSavePresetName(""); setSavePresetDescription(""); setSavePresetOpen(true); }}>{t("image.savePreset", "Save as preset")}</button>}
          {onOpenHelp && <button type="button" className="text-button tiny" onClick={() => onOpenHelp("slash-commands")}>/ commands</button>}
          {promptAssistant && <button type="button" className="secondary-button tiny" onClick={() => void runPromptAssistant()} disabled={!promptAssistant.onOptimize || promptAssistant.busy || assistantEditing || promptAssistant.available === false}>{promptAssistant.busy || assistantEditing ? "Optimizing…" : assistantResult ? "Re-optimize" : "Optimize prompt"}</button>}
          {promptAssistant?.error && <p className="form-error" role="alert">{promptAssistant.error}</p>}
          </div></details>
        </div></ImageWorkspaceSlot>}

  </section></PromptAssistProvider>;
}

function ReferenceAssetPickerCard({ asset, active, disabled, onSelect, loadAssetMedia }: { asset: LibraryAsset; active: boolean; disabled: boolean; onSelect: () => void; loadAssetMedia?: ProtectedMediaLoader }) {
  const media = useProtectedMedia(canonicalAssetPreview(asset) || undefined, loadAssetMedia);
  return <div className="reference-asset-card" role="listitem">
    <button type="button" className={active ? "reference-asset selected" : "reference-asset"} aria-pressed={active} aria-label={`${active ? "Remove from references" : "Select reference"} ${asset.label}`} disabled={disabled} onClick={onSelect}>
      {media.url ? <img src={media.url} alt="" loading="lazy" decoding="async" /> : <span className="reference-asset-placeholder" role="img" aria-label={media.error ? `${asset.label} unavailable` : `Loading ${asset.label}`} />}
      <span>{asset.label}</span>{active && <b aria-hidden="true">✓</b>}
    </button>
    {media.error && <button type="button" className="secondary-button tiny" aria-label={`Retry media ${asset.label}`} onClick={media.retry}>Retry media</button>}
  </div>;
}

function ProtectedAssetImage({ asset, alt, loadAssetMedia }: { asset: LibraryAsset; alt: string; loadAssetMedia?: ProtectedMediaLoader }) {
  const route = canonicalAssetPreview(asset);
  const [src, setSrc] = useState<string>();
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    let objectUrl: string | undefined;
    setError(false);
    if (!route || !loadAssetMedia) {
      setSrc(route || undefined);
      return () => { active = false; };
    }
    setSrc(undefined);
    loadAssetMedia(route).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setSrc(objectUrl);
    }).catch(() => { if (active) setError(true); });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [route, loadAssetMedia, attempt]);
  if (error) return <span role="img" aria-label={`${asset.label} unavailable`}><button type="button" className="secondary-button tiny" onClick={(event) => { event.stopPropagation(); setAttempt((value) => value + 1); }}>Retry media</button></span>;
  if (!src) return <span className="image-reference-loading" role="img" aria-label={`Loading ${asset.label}`} />;
  return <img src={src} alt={alt} loading="lazy" decoding="async" />;
}
