import { TRUSTED_IMAGE_HISTORY } from "./metadataRestore";
import type { CharacterCatalogApiClient } from "./api/characterCatalogClient";
import type { SharedCharacterClient } from "./api/sharedCharacterClient";
import type { DrawingPlanApiClient } from "./api/drawingPlanClient";
import type { PreviewConversationBinding } from "./conversation/previewAdapter";
import { StyleTuningPanel } from "./StyleTuningPanel";
import type { StyleTuningApiClient, StyleTuningDraft } from "./api/styleTuningTypes";
import type { ImageJobChangeMeta } from "./useImageGenerationStage";
import { useMobileCreate } from "./CreateDock";
import { resolveGalleryMedia } from "./galleryMediaProjection";
import type { OutputVisibilityApiClient } from "./api/outputVisibilityClient";
import { PromptAssistProvider } from "./PromptAssist";
import type { TagDictionaryApiClient } from "./api/tagDictionaryClient";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ComponentProps, ReactNode } from "react";
import { StudioApiError } from "./api/client";
import { IMAGE_REFERENCE_SETTING_IDS } from "./api/imageReferenceSettings";
import { snakeImageSemantics } from "./api/imageGenerationSemantics";
import type { AssistantEditingApiClient, AssistantArtifact } from "./api/assistantEditingClient";
import type { CreationArtifact, CreationArtifactDraftState, CreationArtifactSaveTransitionReceipt, CreationArtifactsApiClient, CreationArtifactOutput, CreationMedia } from "./api/creationArtifactsClient";
import { videoFrameDraftInput, type VideoFrameCapture } from "./conversation/videoFrame";
import { mergeVideoJobs as mergeVideoJobHistory, resolveVideoPlanId, sameVideoHistoryIdentity } from "./videoHistoryResolver";
import { AssistantRevisionSheet } from "./AssistantRevisionSheet";
import { imageGenerationErrorMessage, isCapabilityReady } from "./api/types";
import type { Capability, ComfyDependencyState, ImageGenerationSnapshot, Job, JobStatus, StudioApiClient } from "./api/types";
import type { CompareSourceSnapshot, CoreCursorPage, CoreGalleryItem, CoreSession, CoreStudioApiClient, EvaluationInput, IdentityAssetInput, IdentityPack, LibraryAsset, PatternDefinition, EvaluationDecision } from "./api/coreTypes";
import { CoreImageWorkspace, defaultPatterns, EvaluationControls, PatternEditor, evaluationSummary } from "./CoreImage";
import type { CoreJobMeta, CoreRenderProfile } from "./CoreImage";
import type { LLMApiClient } from "./api/llmTypes";
import type { LLMProviderSettingsApiClient } from "./api/llmSettingsTypes";
import { LLMProviderSettings } from "./LLMProviderSettings";
import type { H3ApiClient, H3Application, H3GalleryContext } from "./api/h3Types";
import { LLMWorkspace } from "./LLMWorkspace";
import type { ImageMetadataRestoreOutcome } from "./ImageGenerationComposer";
import type { CurrentCreationOutputAction } from "./CurrentCreation";
import type { AssistantPanelState } from "./LLMWorkspace";
import type { PipelineApiClient, PipelinePlan, PipelineRun } from "./api/pipelineTypes";
import { PipelineWorkspace } from "./PipelineWorkspace";
import type { PipelineCompositionSourceItem, PipelineLibraryItem, PipelineRunChangeMeta } from "./PipelineWorkspace";
import type { VideoApiClient, VideoJob, VideoHistoryPage, VideoPlan } from "./api/videoTypes";
import type { PrevisVideoApiClient } from "./api/previsVideoTypes";
import { ProtectedVideo } from "./VideoWorkspace";
import type { VideoJobChangeMeta } from "./VideoWorkspace";
import type { ImageGenerationApiClient } from "./api/imageGenerationTypes";
import { FLUX3_KLEIN_WORKFLOW_KEY, imageSaveToWire } from "./api/imageGenerationTypes";
import type { ImageTransformApiClient } from "./api/imageTransformTypes";
import { ImageTransformDialog, imageTransformSource, type ImageTransformSource } from "./ImageTransformDialog";
import type { ImageToolsApiClient } from "./api/imageToolsClient";
import type { MossCaptionApiClient } from "./api/mossCaptionTypes";
import type { VariationProgramApiClient } from "./api/variationProgramTypes";
import type { StoryboardAutomationClient } from "./api/storyboardAutomationClient";
import type { SequenceApiClient, SequenceChangeAuthority, SequenceItem, SequenceSnapshot, SequenceTemplate } from "./api/sequenceTypes";
import { StoryboardWorkspace, type StoryboardAdmissionState, type StoryboardAssetOption, type StoryboardOutputTarget } from "./StoryboardWorkspace";
import type { DrawingPlanExecutionScope } from "./drawingPlanLogic";
import type { PresetApiClient, PresetInput, PresetRevision } from "./api/presetTypes";
import type { RepairSequenceApiClient } from "./api/repairSequenceClient";
import { LibraryWorkspace, type LibraryCollectionItem } from "./LibraryWorkspace";
import { AdvancedWorkspace } from "./AdvancedWorkspace";
import { QueueHistoryPanel, type QueueHistoryItem, type QueueHistoryTab } from "./QueueHistoryPanel";
import type { RetrievalApiClient, RetrievalScope } from "./api/retrievalTypes";
import { RetrievalWorkspace } from "./RetrievalWorkspace";
import { HandoffDrawer } from "./HandoffDrawer";
import type { HandoffApiClient, HandoffImportRecord, HandoffReceipt, HandoffScope, HandoffSource } from "./api/handoffTypes";
import { CaseBundleWorkspace } from "./CaseBundleWorkspace";
import type { CaseApiClient, CaseReceipt, CaseScope, CaseSourceRef, ImportedCaseRecord } from "./api/caseTypes";
import { AssetMediaPreview, GalleryMediaCard, VirtualizedGalleryGrid, imageHistoryDetail as galleryImageHistoryDetail, scopedMediaRoute, clearGalleryViewedState } from "./Gallery";
import type { GalleryMediaItem, ProtectedMediaLoader } from "./Gallery";
import { CompareEvaluationPanel, galleryItemToCompareSource } from "./CompareEvaluation";
import { CreativeMemoryWorkspace } from "./CreativeMemoryPanel";
import type { CreativeMemoryApiClient, CreativeMemoryGoal } from "./api/creativeMemoryTypes";
import type { IibApiClient } from "./api/iibClient";
import { BodyRepairWorkspace } from "./BodyRepairWorkspace";
import type { CanvasApiClient, CanvasGroupStoryboardConversion, CanvasHydration, CanvasNode } from "./api/canvasTypes";
import { CanvasWorkspace } from "./CanvasWorkspace";
import { projectCanvasMaterials, type CanvasMaterial } from "./canvas/canvasMaterials";
import type { CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability } from "./canvas/CanvasSelectionToolbar";
import type { AdvancedSubtab, CoreMode, CreateSubtab, CreateSurface, LibrarySection, View, VideoSubtab } from "./studioNavigation";
import { ShortcutsHelpDialog } from "./ShortcutsHelpDialog";
import { StudioHelpDialog, normalizeStudioHelpTopic, type StudioHelpTopic } from "./StudioHelpDialog";
import type { PromptComponent } from "./api/variationProgramTypes";
import { handleTablistKeydown, hasOpenAriaModal, resolveStudioShortcut } from "./studioKeyboardShortcuts";
import { LocaleProvider, useLocale } from "./i18n";
import { ProjectShell, ProjectsLanding, type ProjectActivitySummary, type ProjectScopePresentation, type ProjectSurface } from "./ProjectShell";
import type { ProjectApiClient, ProjectSummary } from "./api/projectClient";
import { IconButton, Notice, Tooltip } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import { StudioIcon, type StudioIconName } from "./StudioIcon";
import "./MediaCreateWorkspace.css";
import {
  buildCompletionObservations,
  completionObservationForJob,
  completionObservationForPipelineRun,
  completionObservationForVideoJob,
  createCompletionObserver,
  createCompletionSoundPlayer,
  readCompletionSoundEnabled,
  writeCompletionSoundEnabled,
} from "./completionSound";
import type { CompletionObserver, CompletionSoundPlayer } from "./completionSound";
import "./styles.css";
import "./Workbench.css";
import "./H3Workbench.css";
import "./CreateDock.css";
import "./MobileNavigation.css";
import "./GeneratedGallery.css";
import "./LoraBrowser.css";
import "./conversation/Conversation.css";

const ACTIVE_POLL_JOB_STATUSES = new Set<string>(["queued", "claimed", "running", "output_pending"]);
const JOB_POLL_BASE_DELAY_MS = 1100;
const JOB_POLL_MAX_DELAY_MS = 15000;

type DataSourceState = { status: "ready" | "stale" | "error"; message?: string };
type H3QueueState = NonNullable<NonNullable<AssistantPanelState["h3"]>["queue"]>;
type StoryboardAssistantTarget = {
  storyboardId: string;
  itemId: string;
  artifactId: string;
  media: "image" | "video";
  currentPrompt: string;
};
/** One same-URL history entry keeps browser/Android Back inside App overlays. */
const STUDIO_OVERLAY_HISTORY_KEY = "__generationStudioOverlay";
// History traversal is asynchronous.  Keep the close-origin bit outside the
// component so an App remount cannot mistake a previous instance's pending
// history.back() for the user's Back gesture.
let pendingStudioOverlayHistoryBack = false;

function hasStudioOverlayHistorySentinel(value: unknown): boolean {
  return Boolean(value && typeof value === "object" && (value as Record<string, unknown>)[STUDIO_OVERLAY_HISTORY_KEY] === true);
}

type IconName =
  | "spark"
  | "compose"
  | "gallery"
  | "lab"
  | "library"
  | "workspace"
  | "inspector"
  | "queue"
  | "settings"
  | "plus"
  | "arrow"
  | "more"
  | "clock"
  | "check"
  | "x"
  | "refresh"
  | "menu";

const statusCopy: Record<JobStatus, { label: string; tone: "active" | "ready" | "quiet" | "warning" }> = {
  draft: { label: "Draft", tone: "quiet" },
  queued: { label: "In queue", tone: "active" },
  claimed: { label: "Preparing", tone: "active" },
  running: { label: "Rendering", tone: "active" },
  output_pending: { label: "Finishing", tone: "active" },
  succeeded: { label: "Ready", tone: "ready" },
  cancelled: { label: "Cancelled", tone: "quiet" },
  failed: { label: "Needs attention", tone: "warning" },
  quarantined: { label: "Quarantined", tone: "warning" },
};

/** Collect cursor pages without retaining transport envelopes in React state. */
export async function collectCursorPages<T>(loadPage: (cursor?: string) => Promise<CoreCursorPage<T>>, maxPages = 100): Promise<T[]> {
  const items: T[] = [];
  let cursor: string | undefined;
  for (let page = 0; page < maxPages; page += 1) {
    const result = await loadPage(cursor);
    items.push(...result.items);
    const next = result.nextCursor;
    if (!next || next === cursor || result.hasMore === false) break;
    cursor = next;
  }
  return items;
}

function isVideoJob(value: unknown): value is VideoJob {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<VideoJob>;
  return typeof candidate.id === "string" && typeof candidate.status === "string" && typeof candidate.progress === "number" && typeof candidate.label === "string";
}

/** scoped APIで取得した未所属planを、書換えないHistory編集viewへ投影する。 */
function immutableVideoCreation(plan: VideoPlan, output?: CreationArtifactOutput): CreationArtifact {
  if (!plan.planChecksum || !plan.selection) throw new Error("Saved video settings are unavailable.");
  return {
    id: plan.id, media: "video", label: plan.label, prompt: plan.prompt, status: output?.status ?? plan.status,
    revisionId: plan.id, revisionChecksum: plan.planChecksum, revision: 1,
    references: plan.bindings.flatMap(binding => {
      const sourceType = binding.sourceType ?? (binding.outputVersionId ? "output_version" : "asset");
      const sourceId = binding.sourceId ?? (sourceType === "output_version" ? binding.outputVersionId : binding.assetId);
      return sourceId && binding.sourceChecksum
        ? [{ reference_id: sourceId, checksum: binding.sourceChecksum, role: binding.role, source_type: sourceType }]
        : [];
    }),
    settings: {}, outputIds: output?.outputVersionId ? [output.outputVersionId] : [], outputCount: output ? 1 : 0,
    latestOutput: output, createdAt: plan.createdAt, updatedAt: plan.updatedAt,
  };
}

type CreationArtifactSelectOptions = { restoreOutputSettings?: boolean; creationArtifactSaveTransition?: { previous: CreationArtifact } };

function savedImagePresetIds(artifact?: CreationArtifact): string[] {
  const ids = artifact?.settings.preset_ids;
  return Array.isArray(ids) ? Array.from(new Set(ids.filter((id): id is string => typeof id === "string" && id.length > 0))) : [];
}

/** Convert the server-owned completed image snapshot into the existing
 * allowlisted metadata-restore contract.  No request/manifest/provider
 * internals are copied into the editor. */
export function imageSnapshotToMetadata(snapshot: ImageGenerationSnapshot): Record<string, unknown> {
  const settings = snapshot.settings;
  const metadata: Record<string, unknown> = {};
  Object.defineProperty(metadata, TRUSTED_IMAGE_HISTORY, { value: true });
  const promptOverlayApplied = snapshot.recommendationTrace?.some((trace) => trace.effectivePromptEnabled === true && Boolean(trace.positiveOverlay || trace.negativeOverlay)) ?? false;
  const embeddedRecommendationWithoutPins = Boolean(
    snapshot.presetIds?.length
      && (snapshot.recommendationTrace?.length ?? 0) > 0
      && !(snapshot.recommendationPresetRefs?.length),
  );
  const flux3History = snapshot.workflowKey === FLUX3_KLEIN_WORKFLOW_KEY
    || snapshot.originalPrompt !== undefined
    || snapshot.expandedPrompt !== undefined
    || snapshot.promptUpsamplingEnabled !== undefined
    || snapshot.promptUpsamplerModel !== undefined;
  if (flux3History) {
    // A FLUX3 receipt keeps the user's source prompt authoritative. The
    // worker-expanded text is metadata for review only and must never become
    // the next request prompt, otherwise replay would upsample twice.
    const sourcePrompt = snapshot.originalPrompt ?? snapshot.draftPrompt ?? snapshot.prompt;
    if (sourcePrompt !== undefined) {
      metadata.prompt = sourcePrompt;
      metadata.original_prompt = sourcePrompt;
    }
    if (snapshot.expandedPrompt !== undefined) metadata.expanded_prompt = snapshot.expandedPrompt;
    if (snapshot.promptUpsamplingEnabled !== undefined) metadata.prompt_upsampling_enabled = snapshot.promptUpsamplingEnabled;
    if (snapshot.promptUpsamplerModel !== undefined) metadata.prompt_upsampler_model = snapshot.promptUpsamplerModel;
    metadata.history_projection = true;
    metadata.workflow_key = snapshot.workflowKey ?? FLUX3_KLEIN_WORKFLOW_KEY;
    if (snapshot.workflowVersionId !== undefined) metadata.workflow_version_id = snapshot.workflowVersionId;
    if (snapshot.draftNegativePrompt !== undefined) metadata.negative_prompt = snapshot.draftNegativePrompt;
    else if (snapshot.negativePrompt !== undefined) metadata.negative_prompt = snapshot.negativePrompt;
  } else if (embeddedRecommendationWithoutPins) {
    if (snapshot.prompt !== undefined) metadata.actual_prompt = snapshot.prompt;
    if (snapshot.negativePrompt !== undefined) metadata.actual_negative_prompt = snapshot.negativePrompt;
  } else {
    if (snapshot.draftPrompt !== undefined) metadata.prompt = snapshot.draftPrompt;
    else if (snapshot.prompt !== undefined && promptOverlayApplied) metadata.actual_prompt = snapshot.prompt;
    else if (snapshot.prompt !== undefined) metadata.prompt = snapshot.prompt;
    if (snapshot.draftNegativePrompt !== undefined) metadata.negative_prompt = snapshot.draftNegativePrompt;
    else if (snapshot.negativePrompt !== undefined && promptOverlayApplied) metadata.actual_negative_prompt = snapshot.negativePrompt;
    else if (snapshot.negativePrompt !== undefined) metadata.negative_prompt = snapshot.negativePrompt;
  }
  if (snapshot.inputAssetIds && snapshot.attachmentRoles && snapshot.inputAssetChecksums) {
    metadata.input_asset_ids = [...snapshot.inputAssetIds];
    metadata.attachment_roles = { ...snapshot.attachmentRoles };
    metadata.input_asset_checksums = { ...snapshot.inputAssetChecksums };
  }
  if (snapshot.imageSemantics) {
    const projected = snakeImageSemantics(snapshot.imageSemantics);
    if (projected) metadata.image_semantics = projected;
  }
  if (snapshot.recommendationPresetRefs !== undefined) metadata.recommendation_preset_refs = snapshot.recommendationPresetRefs.map((reference) => ({
    preset_id: reference.presetId,
    ...(reference.revision === undefined ? {} : { preset_revision: reference.revision }),
    ...(reference.revisionId ? { preset_revision_id: reference.revisionId } : {}),
    ...(reference.checksum ? { checksum: reference.checksum } : {}),
  }));
  if (snapshot.recommendationPresetRefResources !== undefined) metadata.recommendation_preset_ref_resources = Object.fromEntries(Object.entries(snapshot.recommendationPresetRefResources).map(([presetId, resources]) => [presetId, resources.filter((resource) => /^(?:model|lora):[A-Za-z0-9_.:-]{8,199}$/.test(resource))]));
  if (snapshot.modelSelectionId) metadata.model_selection_id = snapshot.modelSelectionId;
  if (snapshot.imageSave) metadata.image_save = imageSaveToWire(snapshot.imageSave);
  const copy = (target: string, ...keys: string[]) => {
    const key = keys.find(candidate => settings[candidate] !== undefined);
    if (key) metadata[target] = settings[key];
  };
  copy("seed", "seed");
  copy("steps", "steps");
  copy("cfg_scale", "cfg", "cfg_scale", "guidance", "scale");
  copy("sampler", "sampler_name", "sampler");
  copy("scheduler", "scheduler");
  copy("width", "width");
  copy("height", "height");
  copy("denoise", "denoise");
  copy("size_preset_id", "size_preset_id");
  copy("aspect_ratio", "aspect_ratio");
  copy("resolution", "resolution");
  copy("grounding", "grounding");
  copy("safety_tolerance", "safety_tolerance");
  copy("version", "version");
  copy("quality", "quality");
  copy("output_format", "output_format");
  for (const id of [
    "hires_enabled", "hires_scale_by", "hires_upscale_method", "hires_steps", "hires_cfg", "hires_sampler_name", "hires_scheduler", "hires_denoise",
    "regional_local_refine_enabled", "regional_local_refine_denoise",
    "face_detailer_enabled", "hand_detailer_enabled", "controlnet_enabled", "controlnet_model_id", "controlnet_preprocessor", "controlnet_strength", "controlnet_start_percent", "controlnet_end_percent", "auto_mosaic_enabled",
    "prompt_upsampling_enabled", "face_refine_enabled", "hand_refine_enabled", "style_strength",
  ]) copy(id, id);
  if (snapshot.recommendationSwitches !== undefined) metadata.recommendation_switches = {
    model: { ...snapshot.recommendationSwitches.model },
    loras: Object.fromEntries(Object.entries(snapshot.recommendationSwitches.loras).map(([id, switches]) => [id, { ...switches }])),
  };
  if (snapshot.loraSelections !== undefined) {
    metadata.loras = snapshot.loraSelections.map((item) => ({
      adapter_id: item.adapterId,
      ...(item.strength === undefined ? {} : { strength: item.strength }),
      ...(item.enabled === false ? { enabled: false } : {}),
    }));
    const loraSwitches = Object.fromEntries(snapshot.loraSelections.flatMap((item) => {
      if (item.settingsEnabled === undefined && item.promptEnabled === undefined) return [];
      return [[item.adapterId, {
        ...(item.settingsEnabled === undefined ? {} : { settingsEnabled: item.settingsEnabled }),
        ...(item.promptEnabled === undefined ? {} : { promptEnabled: item.promptEnabled }),
      }]] as const;
    }));
    const modelTrace = snapshot.recommendationTrace?.find((item) => item.resourceKind === "model");
    if (snapshot.recommendationSwitches === undefined && (Object.keys(loraSwitches).length || modelTrace)) metadata.recommendation_switches = {
      model: modelTrace ? {
        ...(modelTrace.settingsEnabled === undefined ? {} : { settingsEnabled: modelTrace.settingsEnabled }),
        ...(modelTrace.promptEnabled === undefined ? {} : { promptEnabled: modelTrace.promptEnabled }),
      } : {},
      loras: loraSwitches,
    };
  }
  for (const id of IMAGE_REFERENCE_SETTING_IDS) copy(id, id);
  return metadata;
}

type ImageSnapshotRestoreProjection = {
  metadata: Record<string, unknown>;
  /** A trusted draft prompt is already post-preset and owns the next input. */
  prompt?: string;
  /** Keep the immutable snapshot lineage separate from the active UI stack. */
  activePresetIds?: string[];
};

type PendingImageSnapshotRestore = ImageSnapshotRestoreProjection & {
  draftIntent: number;
  artifactId?: string;
  revisionId?: string;
  revisionChecksum?: string;
};

function imageSnapshotRestoreProjection(snapshot: ImageGenerationSnapshot): ImageSnapshotRestoreProjection {
  const metadata = imageSnapshotToMetadata(snapshot);
  const prompt = typeof metadata.prompt === "string" ? metadata.prompt : undefined;
  return {
    metadata,
    ...(prompt !== undefined
      ? { prompt, activePresetIds: [] }
      : snapshot.presetIds
        ? { activePresetIds: [...snapshot.presetIds] }
        : {}),
  };
}

/** Compact, safe History copy for image Runs. Only server-projected catalog
 * labels and allowlisted scalar settings are rendered; opaque IDs, graphs,
 * paths, and provider/credential payloads stay inside the adapter boundary. */
function imageHistoryDetail(job: Job): string | undefined {
  const parts: string[] = [];
  const detail = galleryImageHistoryDetail(job.generationSnapshot);
  if (detail) parts.push(detail);
  const error = imageGenerationErrorMessage(job.errorCode);
  if (error) parts.push(error);
  return parts.length ? parts.join(" · ") : undefined;
}

/** A raw History output may share its backing Asset with another Run.  Only
 * the complete immutable identity is allowed to hydrate the existing restore
 * plan; the browser never chooses a sibling OutputVersion by Asset alone. */
export function resolveImageHistorySnapshot(output: CreationArtifactOutput, job: Job): ImageGenerationSnapshot | undefined {
  const checksum = output.checksum;
  if (output.media !== "image" || output.status !== "succeeded" || !output.runId || !output.outputVersionId || !output.assetId || typeof checksum !== "string" || !/^[a-f0-9]{64}$/i.test(checksum)) return undefined;
  if (job.id !== output.runId || job.status !== "succeeded" || job.outputKind === "video" || job.outputVersionId !== output.outputVersionId || job.assetId !== output.assetId) return undefined;
  const snapshot = job.generationSnapshot;
  if (!snapshot) return undefined;
  const recordedChecksum = snapshot.postprocess?.outputChecksum;
  if (recordedChecksum && recordedChecksum.toLowerCase() !== checksum.toLowerCase()) return undefined;
  return snapshot;
}

function resolveCreationImageSnapshot(output: CreationArtifactOutput | undefined, job: Job): ImageGenerationSnapshot | undefined {
  if (!output || output.media !== "image" || output.status !== "succeeded") return undefined;
  if (output.runId && output.runId !== job.id) return undefined;
  if (output.outputVersionId && output.outputVersionId !== job.outputVersionId) return undefined;
  if (output.assetId && output.assetId !== job.assetId) return undefined;
  const snapshot = job.generationSnapshot;
  if (!snapshot) return undefined;
  const recordedChecksum = snapshot.postprocess?.outputChecksum;
  if (output.checksum && recordedChecksum && output.checksum.toLowerCase() !== recordedChecksum.toLowerCase()) return undefined;
  return snapshot;
}

type ImageHistoryIdentity = { outputVersionId?: string; runId?: string; assetId?: string; checksum?: string };

function sameImageHistoryIdentity(left: ImageHistoryIdentity | undefined, right: ImageHistoryIdentity | undefined): boolean {
  if (!left || !right) return false;
  for (const field of ["outputVersionId", "runId", "assetId", "checksum"] as const) {
    if (left[field] && right[field] && left[field] !== right[field]) return false;
  }
  if (left.outputVersionId || right.outputVersionId) return Boolean(left.outputVersionId && right.outputVersionId);
  if (left.runId || right.runId) return Boolean(left.runId && right.runId && left.assetId && right.assetId);
  return Boolean(left.assetId && right.assetId);
}

async function collectVideoHistory(loadPage: (cursor?: string) => Promise<VideoHistoryPage>, maxPages = 100): Promise<VideoJob[]> {
  const items: VideoJob[] = [];
  let cursor: string | undefined;
  for (let page = 0; page < maxPages; page += 1) {
    const result = await loadPage(cursor);
    result.items.forEach((item) => { if (isVideoJob(item)) items.push(item); });
    if (!result.nextCursor || result.nextCursor === cursor) break;
    cursor = result.nextCursor;
  }
  return items;
}

function mergeVideoJobs(current: VideoJob[], incoming: VideoJob[]): VideoJob[] {
  return mergeVideoJobHistory(current, incoming);
}

export function retainSelectedCreationArtifact(current: readonly CreationArtifact[], incoming: readonly CreationArtifact[], selectedId: string | undefined): CreationArtifact[] {
  const selected = selectedId ? current.find((item) => item.id === selectedId) : undefined;
  const incomingSelected = selected ? incoming.find((item) => item.id === selected.id) : undefined;
  if (!selected) return [...incoming];
  if (!incomingSelected) return [selected, ...incoming];
  // revision が同じ場合も、名前変更などの更新日時を比較する。
  const preferCurrent = incomingSelected.revision < selected.revision || (incomingSelected.revision === selected.revision && incomingSelected.updatedAt < selected.updatedAt);
  const winner = preferCurrent ? selected : incomingSelected;
  const other = preferCurrent ? incomingSelected : selected;
  // A compact list may omit ownership that a detail response already proved.
  // Preserve it only within the same immutable revision and consistent scope.
  const sameRevision = selected.revision === incomingSelected.revision
    && selected.revisionId === incomingSelected.revisionId
    && selected.revisionChecksum === incomingSelected.revisionChecksum;
  const consistentOwner = !(selected.workspaceId && incomingSelected.workspaceId && selected.workspaceId !== incomingSelected.workspaceId)
    && !(selected.projectId && incomingSelected.projectId && selected.projectId !== incomingSelected.projectId);
  if (sameRevision && consistentOwner && ((!winner.workspaceId && other.workspaceId) || (!winner.projectId && other.projectId))) {
    const workspaceId = winner.workspaceId ?? other.workspaceId;
    const projectId = winner.projectId ?? other.projectId;
    const enriched = { ...winner, ...(workspaceId ? { workspaceId } : {}), ...(projectId ? { projectId } : {}) };
    return incoming.map((item) => item.id === selected.id ? enriched : item);
  }
  if (preferCurrent) return incoming.map((item) => item.id === selected.id ? selected : item);
  return [...incoming];
}

function newerSelectedCreationPrompt(current: CreationArtifact | undefined, next: CreationArtifact | undefined, localPrompt: string): string | undefined {
  if (!current || !next || current.id !== next.id || next.revision <= current.revision || localPrompt !== (current.prompt ?? "") || next.prompt === undefined || next.prompt === localPrompt) return undefined;
  return next.prompt;
}

function videoOutputIdentity(videoJob: VideoJob): { runId?: string; outputVersionId?: string; assetId?: string } {
  return {
    runId: videoJob.output?.runId,
    outputVersionId: videoJob.output?.outputVersionId,
    assetId: videoJob.output?.assetId,
  };
}

function videoCompareSource(videoJob: VideoJob, scope?: { workspaceId?: string; projectId?: string }): CompareSourceSnapshot | undefined {
  const output = videoJob.output;
  const outputVersionId = output?.outputVersionId;
  const assetId = output?.assetId;
  const sourceId = outputVersionId ?? assetId;
  const checksum = output?.checksum;
  if (!sourceId || !checksum) return undefined;
  return {
    galleryId: outputVersionId ?? assetId ?? videoJob.id,
    sourceType: outputVersionId ? "output_version" : "asset",
    sourceId,
    checksum,
    ...(assetId ? { backingAssetId: assetId } : {}),
    ...(outputVersionId ? { outputVersionId } : {}),
    ...(output.runId ? { runId: output.runId } : {}),
    ...(scope?.workspaceId ? { workspaceId: scope.workspaceId } : {}),
    ...(scope?.projectId ? { projectId: scope.projectId } : {}),
    mediaType: "video",
    mimeType: output.mimeType,
    label: output.label || videoJob.label,
    posterUrl: output.posterRoute,
    contentUrl: output.assetRoute,
    width: output.width,
    height: output.height,
    durationMs: output.durationMs,
  };
}

function gallerySourceForEvaluation(jobId: string, sourceJob: Job | undefined, videoJob: VideoJob | undefined, coreGallery: readonly CoreGalleryItem[]): CoreGalleryItem | undefined {
  const videoOutput = videoJob?.output;
  const outputVersionId = sourceJob?.outputVersionId ?? videoOutput?.outputVersionId;
  if (outputVersionId) return coreGallery.find((item) => item.outputVersionId === outputVersionId);
  const runId = sourceJob ? jobId : videoOutput?.runId;
  if (runId) return coreGallery.find((item) => item.runId === runId);
  const assetId = sourceJob?.assetId ?? videoOutput?.assetId;
  if (assetId) return coreGallery.find((item) => item.assetId === assetId);
  return undefined;
}

export function resolveEvaluationSourceSnapshot(jobId: string, sourceJob: Job | undefined, videoJob: VideoJob | undefined, coreGallery: readonly CoreGalleryItem[], scope?: { workspaceId?: string; projectId?: string }): CompareSourceSnapshot | undefined {
  const gallerySource = gallerySourceForEvaluation(jobId, sourceJob, videoJob, coreGallery);
  return gallerySource ? galleryItemToCompareSource(gallerySource) : videoJob ? videoCompareSource(videoJob, scope) : undefined;
}

function evaluationMatchesVideo(evaluation: EvaluationInput, videoJob: VideoJob): boolean {
  const identity = videoOutputIdentity(videoJob);
  const keys = [videoJob.id, identity.runId, identity.outputVersionId, identity.assetId].filter((value): value is string => Boolean(value));
  if (keys.includes(evaluation.jobId) && !evaluation.sourceSnapshot) return true;
  const source = evaluation.sourceSnapshot;
  if (!source) return false;
  if (identity.outputVersionId && (source.outputVersionId || source.sourceId.startsWith("outv_"))) {
    return source.outputVersionId === identity.outputVersionId || source.sourceId === identity.outputVersionId;
  }
  return Boolean(
    (identity.runId && (source.runId === identity.runId || source.sourceId === identity.runId))
    || (identity.outputVersionId && (source.outputVersionId === identity.outputVersionId || source.sourceId === identity.outputVersionId))
    || (identity.assetId && (source.backingAssetId === identity.assetId || source.sourceId === identity.assetId)),
  );
}

export function evaluationForVideo(videoJob: VideoJob, evaluations: Record<string, EvaluationInput>): EvaluationInput | undefined {
  const direct = evaluations[videoJob.id];
  if (direct && evaluationMatchesVideo(direct, videoJob)) return direct;
  return Object.values(evaluations).find((evaluation) => evaluationMatchesVideo(evaluation, videoJob));
}

function evaluationMatchesImage(evaluation: EvaluationInput, job: Job): boolean {
  if (evaluation.jobId === job.id && !evaluation.sourceSnapshot) return true;
  const source = evaluation.sourceSnapshot;
  if (!source) return false;
  if (job.outputVersionId && (source.outputVersionId || source.sourceId.startsWith("outv_"))) return source.outputVersionId === job.outputVersionId || source.sourceId === job.outputVersionId;
  if (source.runId) return source.runId === job.id;
  return Boolean(job.assetId && (source.backingAssetId === job.assetId || source.sourceId === job.assetId));
}

export function evaluationForImage(job: Job, evaluations: Record<string, EvaluationInput>): EvaluationInput | undefined {
  const direct = evaluations[job.id];
  if (direct && evaluationMatchesImage(direct, job)) return direct;
  return Object.values(evaluations).find((evaluation) => evaluationMatchesImage(evaluation, job));
}

function evaluationForImageOutput(outputVersionId: string | undefined, runId: string | undefined, assetId: string | undefined, evaluations: Record<string, EvaluationInput>): EvaluationInput | undefined {
  if (outputVersionId) return Object.values(evaluations).find((evaluation) => evaluation.sourceSnapshot?.outputVersionId === outputVersionId || evaluation.sourceSnapshot?.sourceId === outputVersionId);
  if (runId) return evaluations[runId] ?? Object.values(evaluations).find((evaluation) => evaluation.sourceSnapshot?.runId === runId);
  if (assetId) return Object.values(evaluations).find((evaluation) => evaluation.sourceSnapshot?.backingAssetId === assetId || evaluation.sourceSnapshot?.sourceId === assetId);
  return undefined;
}

function indexImageEvaluationAliases(evaluations: Record<string, EvaluationInput>, jobs: readonly Job[]): Record<string, EvaluationInput> {
  let next = evaluations;
  jobs.forEach((job) => {
    const evaluation = evaluationForImage(job, next);
    if (evaluation && next[job.id] !== evaluation) next = { ...next, [job.id]: evaluation };
  });
  return next;
}

function indexVideoEvaluationAliases(evaluations: Record<string, EvaluationInput>, videoJobs: readonly VideoJob[]): Record<string, EvaluationInput> {
  let next = evaluations;
  videoJobs.forEach((videoJob) => {
    const evaluation = evaluationForVideo(videoJob, next);
    if (evaluation && next[videoJob.id] !== evaluation) next = { ...next, [videoJob.id]: evaluation };
  });
  return next;
}

function videoJobIsActive(job: VideoJob): boolean {
  return !["succeeded", "failed", "cancelled", "quarantined"].includes(job.status);
}

/** Project a canonical Core video Run into the typed General Video view. */
function videoJobFromCoreJob(job: Job): VideoJob | undefined {
  if (job.outputKind !== "video" || job.purpose === "h3_base" || job.purpose === "h3_reference") return undefined;
  return {
    id: job.id,
    status: job.status === "output_pending" ? "output_pending" : job.status,
    progress: job.progress,
    label: job.profile.replace(/-/g, " ") || "General Video",
    prompt: job.prompt,
    workflow: job.profile,
    createdAt: job.createdAt,
    updatedAt: job.createdAt,
    output: job.output ? { assetRoute: job.output.assetRoute, posterRoute: job.output.posterRoute ?? job.output.thumbnailRoute, width: job.output.width, height: job.output.height, label: job.output.label, assetId: job.assetId, outputVersionId: job.outputVersionId, runId: job.id, mimeType: "video/mp4", immutable: true } : undefined,
    provenance: ["Canonical Core Run", "Shared Asset history"],
  };
}

function readOpaqueHint(key: string, prefix: string): string | undefined {
  try {
    const value = sessionStorage.getItem(key) ?? undefined;
    if (value?.startsWith(prefix)) return value;
    if (value) sessionStorage.removeItem(key);
  } catch { /* session storage is optional */ }
  return undefined;
}

function writeOpaqueHint(key: string, value: string, prefix: string) {
  if (!value.startsWith(prefix)) return;
  try { sessionStorage.setItem(key, value); } catch { /* session storage is optional */ }
}

function clearHint(key: string) {
  try { sessionStorage.removeItem(key); } catch { /* session storage is optional */ }
}

function isReadyH3VideoJob(job: Job | undefined): job is Job & { assetId: string; outputVersionId: string; h3ApplicationId: string; h3RevisionId: string; h3PlanId: string; purpose: "h3_base" | "h3_reference"; outputKind: "video"; output: NonNullable<Job["output"]> } {
  return Boolean(job && job.status === "succeeded" && job.outputKind === "video" && (job.purpose === "h3_base" || job.purpose === "h3_reference") && job.assetId && job.outputVersionId && job.h3ApplicationId && job.h3RevisionId && job.h3PlanId && job.output?.assetRoute);
}


interface ParsedStudioLocation {
  view: View;
  coreMode?: CoreMode;
  createSubtab?: CreateSubtab;
  createSurface?: CreateSurface;
  videoSubtab?: VideoSubtab;
  previsSessionId?: string;
  advancedSubtab?: AdvancedSubtab;
  librarySection?: LibrarySection;
  storyboard?: boolean;
  storyboardId?: string;
  canvasId?: string;
  projects?: boolean;
  creationArtifactId?: string;
  /** The address was not part of the current Studio URL contract. */
  unsupported?: boolean;
  unsupportedReason?: string;
}

type AppNavigationTarget = {
  view: View;
  coreMode?: CoreMode;
  createSubtab?: CreateSubtab;
  createSurface?: CreateSurface;
  videoSubtab?: VideoSubtab;
  previsSessionId?: string;
  advancedSubtab?: AdvancedSubtab;
  librarySection?: LibrarySection;
  utility?: "settings" | "queue" | "history";
  /** Same Project surface mutation; replace rather than add history. */
  history?: "push" | "replace";
  /** Opaque URL state only; Primary UI continues to render the human label. */
  creationArtifactId?: string;
  storyboardId?: string;
  canvasId?: string;
};

function stableOperationKey(prefix: string, ...parts: string[]): string {
  const value = parts.join(":");
  let first = 2166136261;
  let second = 2246822519;
  for (const character of value) {
    const code = character.charCodeAt(0);
    first = Math.imul(first ^ code, 16777619);
    second = Math.imul(second ^ code, 3266489917);
  }
  return `${prefix}-${(first >>> 0).toString(16).padStart(8, "0")}${(second >>> 0).toString(16).padStart(8, "0")}`;
}

const locationLibrarySections = ["generated", "assets", "browser", "presets", "materials", "templates", "memory"] as const;
const locationCreateSurfaces = ["image-generate", "video-generate", "video-director"] as const;
const locationAdvancedSurfaces = ["production-graph", "pipeline", "identity", "retrieval", "diagnostics"] as const;

const studioOwnedQueryKeys = new Set(["studio", "surface", "artifact", "storyboard", "canvas", "section", "advanced", "tab", "video", "mode", "previs"]);

function unsupportedStudioLocation(reason: string): ParsedStudioLocation {
  return { view: "create", unsupported: true, unsupportedReason: reason };
}

function hasOnlyStudioKeys(params: URLSearchParams, allowed: readonly string[]): boolean {
  const allowedKeys = new Set(allowed);
  for (const key of params.keys()) {
    if (studioOwnedQueryKeys.has(key) && !allowedKeys.has(key)) return false;
  }
  for (const key of allowedKeys) {
    if (params.getAll(key).length > 1) return false;
  }
  return true;
}

function optionalOpaqueParam(params: URLSearchParams, key: string, pattern: RegExp): { value?: string; invalid: boolean } {
  if (!params.has(key)) return { invalid: false };
  const values = params.getAll(key);
  const value = values.length === 1 ? values[0] : undefined;
  return value && pattern.test(value) ? { value, invalid: false } : { invalid: true };
}

function requiredEnumParam<T extends string>(params: URLSearchParams, key: string, allowed: readonly T[]): T | undefined {
  const values = params.getAll(key);
  if (values.length !== 1) return undefined;
  const value = values[0];
  return (allowed as readonly string[]).includes(value) ? value as T : undefined;
}

function canonicalCreateLocation(surface: Exclude<CreateSurface, "image-sequence">, creationArtifactId?: string): string {
  return `create&surface=${encodeURIComponent(surface)}${creationArtifactId ? `&artifact=${encodeURIComponent(creationArtifactId)}` : ""}`;
}

function canonicalLibraryLocation(section: LibrarySection): string {
  return `library${section !== "generated" ? `&section=${encodeURIComponent(section)}` : ""}`;
}

/** URL is the production source of truth for the current shell surface. */
function readStudioLocation(): ParsedStudioLocation {
  if (typeof window === "undefined") return { view: "create" };
  try {
    const params = new URL(window.location.href).searchParams;
    const studio = params.get("studio");
    if (!studio) {
      return Array.from(params.keys()).some((key) => studioOwnedQueryKeys.has(key))
        ? unsupportedStudioLocation("Studio URL parameters require a supported studio route.")
        : { view: "create" };
    }
    if (studio === "projects") {
      return hasOnlyStudioKeys(params, ["studio"])
        ? { view: "create", projects: true }
        : unsupportedStudioLocation("Project landing URL contains unsupported Studio parameters.");
    }
    if (studio === "library") {
      if (!hasOnlyStudioKeys(params, ["studio", "section"])) return unsupportedStudioLocation("Library URL contains unsupported Studio parameters.");
      const section = params.has("section") ? requiredEnumParam(params, "section", locationLibrarySections) : "generated";
      return section ? { view: "core", coreMode: "library", librarySection: section } : unsupportedStudioLocation("Library section is not supported.");
    }
    if (studio === "canvas") {
      if (!hasOnlyStudioKeys(params, ["studio", "canvas"])) return unsupportedStudioLocation("Canvas URL contains unsupported Studio parameters.");
      const canvas = optionalOpaqueParam(params, "canvas", /^cvs_[A-Za-z0-9_-]{8,160}$/);
      return canvas.invalid ? unsupportedStudioLocation("Canvas identifier is invalid.") : { view: "canvas", canvasId: canvas.value };
    }
    if (studio === "advanced") {
      if (!hasOnlyStudioKeys(params, ["studio", "advanced", "canvas"])) return unsupportedStudioLocation("Advanced URL contains unsupported Studio parameters.");
      const advancedSubtab = requiredEnumParam(params, "advanced", locationAdvancedSurfaces);
      if (!advancedSubtab) return unsupportedStudioLocation("Advanced surface is not supported.");
      const canvas = optionalOpaqueParam(params, "canvas", /^cvs_[A-Za-z0-9_-]{8,160}$/);
      if (canvas.invalid || (params.has("canvas") && advancedSubtab !== "production-graph")) return unsupportedStudioLocation("Advanced Canvas state is invalid.");
      return { view: "advanced", advancedSubtab, canvasId: canvas.value };
    }
    if (studio === "settings") return hasOnlyStudioKeys(params, ["studio"]) ? { view: "settings" } : unsupportedStudioLocation("Settings URL contains unsupported Studio parameters.");
    if (studio === "storyboard") {
      if (!hasOnlyStudioKeys(params, ["studio", "storyboard"])) return unsupportedStudioLocation("Storyboard URL contains unsupported Studio parameters.");
      const storyboard = optionalOpaqueParam(params, "storyboard", /^seq_[A-Za-z0-9_-]{1,160}$/);
      return storyboard.invalid ? unsupportedStudioLocation("Storyboard identifier is invalid.") : { view: "create", storyboard: true, storyboardId: storyboard.value };
    }
    if (studio === "case") return hasOnlyStudioKeys(params, ["studio"]) ? { view: "case" } : unsupportedStudioLocation("Case URL contains unsupported Studio parameters.");
    if (studio === "create") {
      if (!hasOnlyStudioKeys(params, ["studio", "surface", "artifact", "video", "previs"])) return unsupportedStudioLocation("Create URL contains stale or unsupported parameters.");
      const surface = requiredEnumParam(params, "surface", locationCreateSurfaces);
      if (!surface) return unsupportedStudioLocation("Create surface is not supported.");
      if (params.has("video") || params.has("previs")) {
        const mode = requiredEnumParam(params, "video", ["previs"] as const);
        const previs = optionalOpaqueParam(params, "previs", /^pvp_[A-Za-z0-9_-]{8,160}$/);
        if (surface !== "video-generate" || mode !== "previs" || previs.invalid || params.has("artifact")) return unsupportedStudioLocation("Previs Video URL is invalid.");
        return { view: "create", createSubtab: "video", createSurface: "video-generate", videoSubtab: "previs", previsSessionId: previs.value };
      }
      const artifact = optionalOpaqueParam(params, "artifact", surface === "video-generate" ? /^(?:pdr|vpl)_[A-Za-z0-9_-]{8,160}$/ : /^pdr_[A-Za-z0-9_-]{8,160}$/);
      if (artifact.invalid) return unsupportedStudioLocation("Creation artifact identifier is invalid.");
      const isVideo = surface.startsWith("video");
      return { view: "create", createSubtab: isVideo ? "video" : "compose", createSurface: surface, videoSubtab: surface === "video-director" ? "h3" : "general", creationArtifactId: artifact.value };
    }
    return unsupportedStudioLocation("Studio route is not supported.");
  } catch { /* location is optional in embedded test environments */ }
  return { view: "create" };
}

/** Serialize canonical shell targets only. */
function studioLocationFor(target: { view: View; coreMode?: CoreMode; createSubtab?: CreateSubtab; createSurface?: CreateSurface; videoSubtab?: VideoSubtab; previsSessionId?: string; advancedSubtab?: AdvancedSubtab; librarySection?: LibrarySection; storyboard?: boolean; storyboardId?: string; canvasId?: string; creationArtifactId?: string }): string | undefined {
  if (target.storyboard) return `storyboard${target.storyboardId ? `&storyboard=${encodeURIComponent(target.storyboardId)}` : ""}`;
  if (target.view === "settings") return "settings";
  if (target.view === "case") return "case";
  if (target.view === "core") {
    return canonicalLibraryLocation(target.librarySection ?? "generated");
  }
  if (target.view === "canvas") return `canvas${target.canvasId ? `&canvas=${encodeURIComponent(target.canvasId)}` : ""}`;
  if (target.view === "advanced") {
    const advancedSubtab = target.advancedSubtab ?? "production-graph";
    return `advanced&advanced=${encodeURIComponent(advancedSubtab)}${target.canvasId ? `&canvas=${encodeURIComponent(target.canvasId)}` : ""}`;
  }
  if (target.view === "create") {
    const surface = target.createSurface ?? (target.createSubtab === "video" ? (target.videoSubtab === "h3" ? "video-director" : "video-generate") : "image-generate");
    if (surface === "image-sequence") return `storyboard${target.storyboardId ? `&storyboard=${encodeURIComponent(target.storyboardId)}` : ""}`;
    if (surface === "video-generate" && target.videoSubtab === "previs") return `create&surface=video-generate&video=previs${target.previsSessionId ? `&previs=${encodeURIComponent(target.previsSessionId)}` : ""}`;
    return canonicalCreateLocation(surface, target.creationArtifactId);
  }
  return undefined;
}

function writeStudioLocation(serialized: string, replace = false): void {
  if (typeof window === "undefined") return;
  try {
    const url = new URL(window.location.href);
    ["studio", "surface", "tab", "video", "artifact", "storyboard", "canvas", "section", "advanced", "mode", "style_session", "previs"].forEach((key) => url.searchParams.delete(key));
    const [studio, ...pairs] = serialized.split("&");
    url.searchParams.set("studio", studio);
    pairs.forEach((pair) => {
      const [key, value] = pair.split("=");
      if (key && value !== undefined) url.searchParams.set(key, decodeURIComponent(value));
    });
    const next = `${url.pathname}${url.search}${url.hash}`;
    const current = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (next === current) return;
    const currentState = window.history.state && typeof window.history.state === "object" && !Array.isArray(window.history.state) ? window.history.state : {};
    const nextState: Record<string, unknown> = { ...(currentState as Record<string, unknown>), __generationStudioView: true };
    if (replace) {
      delete nextState[STUDIO_OVERLAY_HISTORY_KEY];
      window.history.replaceState(nextState, "", next);
    }
    else window.history.pushState(nextState, "", next);
  } catch { /* history is optional in embedded webviews */ }
}

function isBodyRepairSourceJob(job: Job | undefined): job is Job & { outputVersionId: string; outputKind: "image" } {
  return Boolean(job && job.status === "succeeded" && job.outputKind === "image" && job.outputVersionId);
}

type BodyRepairSourceResolution = {
  runId?: string;
  outputVersionId?: string;
  status: "idle" | "resolving" | "resolved" | "unavailable";
  jobId?: string;
  reason?: string;
};

type BodyRepairActiveSelection = {
  artifactId?: string;
  runId?: string;
  outputVersionId?: string;
};

function bodyRepairSourceJobReason(job: Job | undefined, expectedOutputVersionId?: string): string {
  if (!job) return "A canonical image Run is required before Body Repair can open.";
  if (job.status !== "succeeded") return "Body Repair requires a succeeded image output.";
  if (job.outputKind !== "image") return "Body Repair is only available for image outputs.";
  if (!job.outputVersionId) return "Body Repair requires an immutable output version.";
  if (expectedOutputVersionId && job.outputVersionId !== expectedOutputVersionId) return "The selected output version does not match the canonical Run; refresh this output before using Body Repair.";
  return "";
}

function h3GalleryContextForJob(job: Job): H3GalleryContext | undefined {
  if (!isReadyH3VideoJob(job)) return undefined;
  return {
    applicationId: job.h3ApplicationId,
    revisionId: job.h3RevisionId,
    runId: job.id,
    outputVersionId: job.outputVersionId,
    assetId: job.assetId,
    assetRoute: job.output.assetRoute,
    outputReady: true,
    purpose: job.purpose,
    createdAt: job.createdAt,
  };
}

function newestH3Job(jobs: Job[]): Job | undefined {
  return jobs
    .filter((job) => job.h3ApplicationId && job.h3RevisionId && job.h3PlanId && job.outputKind === "video" && job.purpose?.startsWith("h3_"))
    .sort((left, right) => right.createdAt.localeCompare(left.createdAt))[0];
}

function h3JobForApplication(jobs: Job[], application: H3Application): Job | undefined {
  if (!application.runId) return undefined;
  return jobs.find((job) => job.id === application.runId && job.h3ApplicationId === application.id && job.h3RevisionId === application.revisionId && job.outputKind === "video" && job.purpose?.startsWith("h3_"));
}

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", "aria-hidden": true };
  const paths: Record<IconName, ReactNode> = {
    spark: <><path d="m12 2 1.45 6.55L20 10l-6.55 1.45L12 18l-1.45-6.55L4 10l6.55-1.45L12 2Z" /><path d="m19 16 .62 2.38L22 19l-2.38.62L19 22l-.62-2.38L16 19l2.38-.62L19 16Z" /></>,
    compose: <><path d="M4 20h4l10.5-10.5a2.12 2.12 0 0 0-3-3L5 17v3Z" /><path d="m14 8 3 3" /><path d="M19 20h2" /></>,
    gallery: <><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="8.5" cy="9" r="1.5" /><path d="m4 17 4.5-4.5 3.5 3 2.5-2.5L20 18" /></>,
    lab: <><path d="M9 3v5l-4.5 8.2A3.2 3.2 0 0 0 7.3 21h9.4a3.2 3.2 0 0 0 2.8-4.8L15 8V3" /><path d="M8 3h8M8 14h8" /></>,
    library: <><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2V5Z" /><path d="M4 19a2 2 0 0 1 2-2h13M8 7h7M8 11h5" /></>,
    workspace: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="m3 9 9 5 9-5M12 14v6" /></>,
    inspector: <><path d="M4 5h16M4 12h16M4 19h16" /><circle cx="9" cy="5" r="2" fill="currentColor" /><circle cx="15" cy="12" r="2" fill="currentColor" /><circle cx="11" cy="19" r="2" fill="currentColor" /></>,
    queue: <><path d="M5 5h14M5 12h14M5 19h14" /><path d="m3 5 1 1 2-2M3 12l1 1 2-2M3 19l1 1 2-2" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06-1.7 1.7-.06-.06a1.7 1.7 0 0 0-1.88-.34 1.7 1.7 0 0 0-1.03 1.56V20h-2.4v-.2a1.7 1.7 0 0 0-1.03-1.56 1.7 1.7 0 0 0-1.88.34l-.06.06-1.7-1.7.06-.06A1.7 1.7 0 0 0 8.46 15a1.7 1.7 0 0 0-1.56-1.03H6v-2.4h.9A1.7 1.7 0 0 0 8.46 10a1.7 1.7 0 0 0-.34-1.88l-.06-.06 1.7-1.7.06.06a1.7 1.7 0 0 0 1.88.34A1.7 1.7 0 0 0 12.73 5V4h2.4v1a1.7 1.7 0 0 0 1.03 1.56 1.7 1.7 0 0 0 1.88-.34l.06-.06 1.7 1.7-.06.06A1.7 1.7 0 0 0 19.4 10c.2.63.79 1.03 1.46 1.03h.14v2.4h-.14A1.7 1.7 0 0 0 19.4 15Z" /></>,
    plus: <><path d="M12 5v14M5 12h14" /></>,
    arrow: <><path d="M5 12h13M13 6l6 6-6 6" /></>,
    more: <><circle cx="5" cy="12" r="1" fill="currentColor" /><circle cx="12" cy="12" r="1" fill="currentColor" /><circle cx="19" cy="12" r="1" fill="currentColor" /></>,
    clock: <><circle cx="12" cy="12" r="8.5" /><path d="M12 7v5l3.5 2" /></>,
    check: <><path d="m5 12 4.5 4.5L19 7" /></>,
    x: <><path d="m6 6 12 12M18 6 6 18" /></>,
    refresh: <><path d="M20 11a8 8 0 0 0-14.7-3L4 10" /><path d="M4 5v5h5M4 13a8 8 0 0 0 14.7 3L20 14" /><path d="M20 19v-5h-5" /></>,
    menu: <><path d="M4 7h16M4 12h16M4 17h16" /></>,
  };
  return <svg {...common} stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>;
}

function GlobalNavigationButton({
  label,
  icon,
  onClick,
  current,
  pressed,
  shortcut,
  badge,
  disabled,
}: {
  label: string;
  icon: StudioIconName;
  onClick: () => void;
  current?: boolean;
  pressed?: boolean;
  shortcut?: string;
  badge?: number;
  disabled?: boolean;
}) {
  return (
    <Tooltip label={label}>
      <IconButton
        aria-label={label}
        aria-current={current ? "page" : undefined}
        aria-pressed={pressed}
        aria-keyshortcuts={shortcut}
        className="studio-navigation-button"
        onClick={onClick}
        disabled={disabled}
      >
        <StudioIcon name={icon} /><span className="studio-navigation-label">{label}</span>
        {badge != null && badge > 0 && <span className="studio-navigation-badge" aria-hidden="true">{badge}</span>}
      </IconButton>
    </Tooltip>
  );
}

function StudioTopNavigation({
  activePrimary,
  videoActive,
  projectLabel,
  onOpenVideo,
  languageControl,
  assistantOpen,
  queueOpen,
  inspectorOpen,
  advancedCurrent,
  settingsCurrent,
  queueCount,
  theme,
  onOpenProjects,
  onOpenCreate,
  onOpenCanvas,
  onOpenStoryboard,
  onOpenLibrary,
  onOpenActivity,
  onOpenAssistant,
  onOpenQueue,
  onOpenInspector,
  onOpenAdvanced,
  onOpenSettings,
  onOpenHelp,
  onThemeChange,
  accountLabel,
  onAccount,
  accountDisabled,
}: {
  videoActive: boolean;
  projectLabel: string;
  onOpenVideo: () => void;
  languageControl: React.ReactNode;
  activePrimary?: "create" | "canvas" | "storyboard" | "library" | "activity";
  assistantOpen?: boolean;
  queueOpen?: boolean;
  inspectorOpen?: boolean;
  advancedCurrent?: boolean;
  settingsCurrent?: boolean;
  queueCount: number;
  theme: "light" | "dark";
  onOpenProjects: () => void;
  onOpenCreate: () => void;
  onOpenCanvas: () => void;
  onOpenStoryboard: () => void;
  onOpenLibrary: () => void;
  onOpenActivity: () => void;
  onOpenAssistant: () => void;
  onOpenQueue: () => void;
  onOpenInspector: () => void;
  onOpenAdvanced: () => void;
  onOpenSettings: () => void;
  onOpenHelp: () => void;
  onThemeChange: (theme: "light" | "dark") => void;
  accountLabel: string;
  onAccount: () => void;
  accountDisabled?: boolean;
}) {
  const mobile = useMobileCreate();
  const { t } = useLocale();
  return (
    <nav className="studio-navigation" aria-label="Global">
      <div className="studio-navigation-primary" role="group" aria-label="Primary destinations" onKeyDown={event => { if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey) return; const buttons = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>(".studio-destination")); const index = buttons.indexOf(event.target as HTMLButtonElement); if (index < 0) return; event.preventDefault(); const next = event.key === "Home" ? 0 : event.key === "End" ? buttons.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length; buttons[next]?.focus(); buttons[next]?.click(); }}>
        <GlobalNavigationButton label={t("ui.projects", "Projects")} icon="studio" onClick={onOpenProjects} />
        <button id="studio-nav-image" className="studio-destination" aria-label={t("ui.image", "Image")} aria-current={activePrimary === "create" && !videoActive ? "page" : undefined} onClick={onOpenCreate}><StudioIcon name="studio" /><span>{t("ui.image", "Image")}</span></button>
        <button id="studio-nav-video" className="studio-destination" aria-label={t("ui.video", "Video")} aria-current={videoActive ? "page" : undefined} onClick={onOpenVideo}><StudioIcon name="video" /><span>{t("ui.video", "Video")}</span></button>
        <button className="studio-destination" aria-label={t("ui.canvas", "Canvas")} aria-current={activePrimary === "canvas" ? "page" : undefined} onClick={onOpenCanvas}><StudioIcon name="canvas" /><span>{t("ui.canvas", "Canvas")}</span></button>
        <button className="studio-destination" aria-label={t("ui.assets", "Library")} aria-current={activePrimary === "library" ? "page" : undefined} onClick={onOpenLibrary}><StudioIcon name="assets" /><span>{t("ui.assets", "Assets")}</span></button>
      </div>
      <button className="studio-project-selector" aria-label="Open Projects" onClick={onOpenProjects}><span>{t("ui.project", "Project")}</span><strong>{projectLabel}</strong><span aria-hidden="true">⌄</span></button>
      <div className="studio-navigation-utilities">
        <button className="studio-queue-indicator" aria-label={t("ui.queue", "Queue")} aria-keyshortcuts="Alt+Q" aria-pressed={queueOpen} onClick={onOpenQueue}><StudioIcon name="queue" /> {t("ui.queue", "Queue")} <span>{queueCount}</span></button>
        <GlobalNavigationButton label={t("ui.assistant", "Assistant")} icon="assistant" shortcut="Alt+A" pressed={assistantOpen} onClick={onOpenAssistant} />
        <details className="studio-navigation-menu" onKeyDown={event => { if (event.key === "Escape") { event.currentTarget.open = false; event.currentTarget.querySelector('summary')?.focus(); } }}>
          <summary aria-label={t("ui.menu", "Studio menu")} title={t("ui.menu", "Studio menu")}><StudioIcon name="settings" /></summary>
          <div className="studio-navigation-menu-content" onClick={event => { const details = event.currentTarget.closest('details'); if ((event.target as HTMLElement).closest('button') && details) details.open = false; }}>
            {mobile && <GlobalNavigationButton label={t("ui.canvas", "Canvas")} icon="canvas" current={activePrimary === "canvas"} onClick={onOpenCanvas} />}
            <GlobalNavigationButton label={t("ui.storyboard", "Storyboard")} icon="storyboard" current={activePrimary === "storyboard"} onClick={onOpenStoryboard} />
            <GlobalNavigationButton label={t("ui.activity", "Activity")} icon="activity" current={activePrimary === "activity"} onClick={onOpenActivity} />
            <GlobalNavigationButton label={t("ui.inspector", "Inspector")} icon="inspector" shortcut="Alt+I" pressed={inspectorOpen} onClick={onOpenInspector} />
            <GlobalNavigationButton label={t("ui.advanced", "Advanced")} icon="advanced" current={advancedCurrent} onClick={onOpenAdvanced} />
            <GlobalNavigationButton label={t("ui.settings", "Settings")} icon="settings" shortcut="Alt+0" current={settingsCurrent} onClick={onOpenSettings} />
            <GlobalNavigationButton label={t("ui.help", "Help")} icon="help" onClick={onOpenHelp} />
            <GlobalNavigationButton label={t("ui.light", "Light")} icon="sun" pressed={theme === "light"} onClick={() => onThemeChange("light")} />
            <GlobalNavigationButton label={t("ui.dark", "Dark")} icon="moon" pressed={theme === "dark"} onClick={() => onThemeChange("dark")} />
            <GlobalNavigationButton label={accountLabel} icon="account" onClick={onAccount} disabled={accountDisabled} />
            {languageControl}
          </div>
        </details>
      </div>
      {mobile && <div className="mobile-bottom-navigation" aria-label="Mobile destinations">
        <button type="button" aria-current={activePrimary === "create" && !videoActive ? "page" : undefined} onClick={() => { onOpenCreate(); window.requestAnimationFrame(() => window.dispatchEvent(new Event("studio:edit-create"))); }}><StudioIcon name="create" /><span>{t("ui.create", "Create")}</span></button>
        <button type="button" onClick={() => { onOpenCreate(); window.requestAnimationFrame(() => window.dispatchEvent(new Event("studio:open-lora"))); }}><StudioIcon name="assets" /><span>LoRA</span></button>
        <button type="button" aria-current={activePrimary === "library" ? "page" : undefined} onClick={onOpenLibrary}><StudioIcon name="history" /><span>{t("ui.assets", "Assets")}</span></button>
        <button type="button" aria-current={videoActive ? "page" : undefined} onClick={onOpenVideo}><StudioIcon name="video" /><span>{t("ui.video", "Video")}</span></button>
        <button type="button" onClick={event => { const menu = event.currentTarget.closest("nav")?.querySelector<HTMLDetailsElement>(".studio-navigation-menu"); if (menu) { menu.open = !menu.open; menu.querySelector<HTMLElement>(menu.open ? "button" : "summary")?.focus(); } }}><StudioIcon name="more" /><span>{t("ui.more", "More")}</span></button>
      </div>}
    </nav>
  );
}

export interface AppProps {
  sharedCharacterClient?: SharedCharacterClient;
  styleTuningApiClient?: StyleTuningApiClient;
  /** Primary clients are always supplied by the selected runtime host. */
  apiClient: StudioApiClient;
  coreApiClient: CoreStudioApiClient;
  llmApiClient: LLMApiClient;
  llmSettingsApiClient: LLMProviderSettingsApiClient;
  pipelineApiClient: PipelineApiClient;
  /** Server-issued Pipeline stage contracts; simulation hosts inject fixtures explicitly. */
  pipelineStageContracts?: PipelinePlan["stageContracts"];
  /** Simulation-only Pipeline library fixtures from the selected host. */
  pipelineSimulationPatterns?: PipelineLibraryItem[];
  /** Simulation-only character identity fixtures from the selected host. */
  pipelineSimulationIdentities?: PipelineLibraryItem[];
  retrievalApiClient: RetrievalApiClient;
  canvasApiClient: CanvasApiClient;
  assistantEditingApiClient?: AssistantEditingApiClient;
  creationArtifactsApiClient?: CreationArtifactsApiClient;
  assistantArtifactId?: string;
  assistantArtifactMedia?: "image" | "video" | "h3";
  h3ApiClient?: H3ApiClient;
  videoApiClient?: VideoApiClient;
  previsVideoApiClient?: PrevisVideoApiClient;
  imageGenerationApiClient?: ImageGenerationApiClient;
  imageTransformApiClient?: ImageTransformApiClient;
  imageToolsApiClient?: ImageToolsApiClient;
  mossCaptionApiClient?: MossCaptionApiClient;
  repairSequenceApiClient?: RepairSequenceApiClient;
  variationProgramApiClient?: VariationProgramApiClient;
  sequenceApiClient?: SequenceApiClient;
  /** Drawing-plan (drawing_plan.v1) client forwarded to the Storyboard surface. */
  drawingPlanApiClient?: DrawingPlanApiClient;
  storyboardAutomationClient?: StoryboardAutomationClient;
  presetApiClient?: PresetApiClient;
  creativeMemoryApiClient?: CreativeMemoryApiClient;
  /** Workspace Tag Dictionary (autocomplete vocabulary, separate from Prompt Library). */
  tagDictionaryApiClient?: TagDictionaryApiClient;
  characterCatalogApiClient?: CharacterCatalogApiClient;
  /** Soft hide/restore of generated outputs in Library. */
  outputVisibilityApiClient?: OutputVisibilityApiClient;
  iibApiClient?: IibApiClient;
  handoffApiClient?: HandoffApiClient;
  caseApiClient?: CaseApiClient;
  /** Server-owned workspace/project listing and scope switch boundary. */
  projectApiClient?: ProjectApiClient;
  /** Production host remounts clients after a server-owned project switch. */
  onProjectScopeChanged?: (session: CoreSession) => void;
  /** Production auth revalidation asks the preserved App to refresh its canonical session projection before unlock. */
  sessionRefreshEpoch?: number;
  onSessionRevalidated?: (session: CoreSession) => boolean;
  onSessionRevalidationFailed?: () => void;
  onSignOut?: () => void;
  signOutBusy?: boolean;
  persistNavigation?: boolean;
}

function AppContent({ sharedCharacterClient, characterCatalogApiClient, styleTuningApiClient, apiClient, assistantEditingApiClient, creationArtifactsApiClient, assistantArtifactId: initialAssistantArtifactId, assistantArtifactMedia: initialAssistantArtifactMedia, coreApiClient, llmApiClient, llmSettingsApiClient, h3ApiClient, videoApiClient, previsVideoApiClient, imageGenerationApiClient, imageTransformApiClient, imageToolsApiClient, mossCaptionApiClient, repairSequenceApiClient, variationProgramApiClient, sequenceApiClient, drawingPlanApiClient, storyboardAutomationClient, presetApiClient, creativeMemoryApiClient, outputVisibilityApiClient, iibApiClient, pipelineApiClient, pipelineStageContracts, pipelineSimulationPatterns, pipelineSimulationIdentities, retrievalApiClient, handoffApiClient, caseApiClient, projectApiClient, onProjectScopeChanged, sessionRefreshEpoch = 0, onSessionRevalidated, onSessionRevalidationFailed, canvasApiClient, onSignOut, signOutBusy, persistNavigation = false }: AppProps) {
  const { locale, setLocale, t } = useLocale();
  const [theme, setThemeState] = useState<"dark" | "light">(() => {
    try {
      const saved = window.localStorage.getItem("generation-studio:theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch { /* optional storage */ }
    return "dark";
  });
  const setTheme = useCallback((next: "dark" | "light") => {
    setThemeState(next);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { window.localStorage.setItem("generation-studio:theme", theme); } catch { /* optional storage */ }
  }, [theme]);
  const [completionSoundEnabled, setCompletionSoundEnabledState] = useState(() => readCompletionSoundEnabled());
  const completionSoundPlayerRef = useRef<CompletionSoundPlayer>();
  if (!completionSoundPlayerRef.current) {
    completionSoundPlayerRef.current = createCompletionSoundPlayer();
  }
  const completionObserverRef = useRef<CompletionObserver>();
  if (!completionObserverRef.current) {
    completionObserverRef.current = createCompletionObserver(completionSoundPlayerRef.current!);
  }
  const setCompletionSoundEnabled = useCallback((enabled: boolean) => {
    setCompletionSoundEnabledState(enabled);
    writeCompletionSoundEnabled(enabled);
    if (enabled) completionSoundPlayerRef.current?.prepare();
  }, []);
  useEffect(() => {
    if (!completionSoundEnabled) return;
    const prepare = () => completionSoundPlayerRef.current?.prepare();
    // Keep the gesture bridge installed while the preference is enabled. A
    // browser may reject the first prepare() while activation is unavailable;
    // subsequent gestures must be able to retry without touching Run state.
    window.addEventListener("pointerdown", prepare, { capture: true });
    window.addEventListener("keydown", prepare, { capture: true });
    return () => {
      window.removeEventListener("pointerdown", prepare, true);
      window.removeEventListener("keydown", prepare, true);
    };
  }, [completionSoundEnabled]);
  // Client construction belongs to the selected runtime host (production or
  // explicit simulation).  App only wires the injected adapters through.
  const client = apiClient;
  const coreClient = coreApiClient;
  const llmClient = llmApiClient;
  const llmSettingsClient = llmSettingsApiClient;
  const h3Client = h3ApiClient;
  const videoClient = videoApiClient;
  const resolvedSequenceClient = sequenceApiClient;
  const resolvedPresetClient = presetApiClient;
  const creativeMemoryClient = creativeMemoryApiClient;
  const pipelineClient = pipelineApiClient;
  const retrievalClient = retrievalApiClient;
  const canvasClient = canvasApiClient;
  const projectClient = projectApiClient;
  const simulationAllowed = pipelineClient.simulation === true;
  const initialLocation = useMemo(() => persistNavigation ? readStudioLocation() : { view: "create" as View }, [persistNavigation]);
  const [view, setView] = useState<View>(initialLocation.view);
  const [createSubtab, setCreateSubtab] = useState<CreateSubtab>(initialLocation.createSubtab ?? "compose");
  const [videoSubtab, setVideoSubtab] = useState<VideoSubtab>(initialLocation.videoSubtab ?? "general");
  const [previsSessionId, setPrevisSessionId] = useState<string | undefined>(initialLocation.previsSessionId);
  const [advancedSubtab, setAdvancedSubtab] = useState<AdvancedSubtab>(initialLocation.advancedSubtab ?? "production-graph");
  const [librarySection, setLibrarySection] = useState<LibrarySection>(initialLocation.librarySection ?? "generated");
  const [projectStoryboardOpen, setProjectStoryboardOpen] = useState(Boolean(initialLocation.storyboard));
  const [selectedStoryboardId, setSelectedStoryboardId] = useState<string | undefined>(initialLocation.storyboardId);
  const [selectedCanvasId, setSelectedCanvasId] = useState<string | undefined>(initialLocation.canvasId);
  const [selectedCanvasHydration, setSelectedCanvasHydration] = useState<CanvasHydration>();
  const [projectsLandingOpen, setProjectsLandingOpen] = useState(Boolean(initialLocation.projects));
  const [queueHistoryTab, setQueueHistoryTab] = useState<QueueHistoryTab>("queue");
  const [shortcutsHelpOpen, setShortcutsHelpOpen] = useState(false);
  const shortcutsHelpRestoreRef = useRef<HTMLElement | null>(null);
  const [studioHelpOpen, setStudioHelpOpen] = useState(false);
  const [studioHelpTopic, setStudioHelpTopic] = useState<StudioHelpTopic>("quick-start");
  const [unsupportedStudioUrl, setUnsupportedStudioUrl] = useState<string | undefined>(initialLocation.unsupported ? initialLocation.unsupportedReason : undefined);
  const studioHelpRestoreRef = useRef<HTMLElement | null>(null);
  const pendingPromptFocusRef = useRef(false);
  const [promptFocusRequest, setPromptFocusRequest] = useState(0);
  const [coreMode, setCoreMode] = useState<CoreMode>(initialLocation.coreMode ?? "library");
  /** Consolidated Create's nested surface is App-owned for global shortcuts. */
  const [createSurface, setCreateSurface] = useState<CreateSurface>(initialLocation.createSurface ?? "image-generate");
  const [prompt, setPrompt] = useState("A quiet studio corner with a linen chair, afternoon light, and one leafy plant");
  const [profile, setProfile] = useState("");
  // The legacy standalone Compose form owned a manual seed input. Canonical
  // Create surfaces manage generation settings in their own workspace; keep
  // the existing empty seed default for shared submit/reroll metadata.
  const [seed] = useState("");
  const [jobs, setJobs] = useState<Job[]>([]);
  const jobActionsInFlight = useRef(new Set<string>());
  /** General Video is a shared Run family, but its typed adapter owns the
   * transport id/status vocabulary. Keep the semantic jobs beside Core jobs
   * so Queue/Gallery survive Create tab unmounts and reloads. */
  const [videoJobs, setVideoJobs] = useState<VideoJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>();
  const [capabilities, setCapabilities] = useState<Capability[]>([]);
  const [comfyui, setComfyui] = useState<ComfyDependencyState>();
  const [imageCatalogRefreshKey, setImageCatalogRefreshKey] = useState(0);
  const [online, setOnline] = useState<boolean | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [coreJobsHydrated, setCoreJobsHydrated] = useState(false);
  const [notice, setNotice] = useState<string>();
  const [identityAssets, setIdentityAssets] = useState<IdentityAssetInput[]>([]);
  const [libraryAssets, setLibraryAssets] = useState<LibraryAsset[]>([]);
  const [libraryPresets, setLibraryPresets] = useState<PresetRevision[]>([]);
  const [activePresetIds, setActivePresetIds] = useState<string[]>([]);
  const [pendingPromptComponent, setPendingPromptComponent] = useState<PromptComponent>();
  const [libraryTemplates, setLibraryTemplates] = useState<SequenceTemplate[]>([]);
  const [creativeMemoryGoals, setCreativeMemoryGoals] = useState<CreativeMemoryGoal[]>([]);
  const [currentCreativeMemoryGoalId, setCurrentCreativeMemoryGoalId] = useState<string>();
  useEffect(() => {
    let active = true;
    if (!creativeMemoryClient) { setCreativeMemoryGoals([]); setCurrentCreativeMemoryGoalId(undefined); return () => { active = false; }; }
    void creativeMemoryClient.listGoals().then((rows) => {
      if (!active) return;
      setCreativeMemoryGoals(rows);
      setCurrentCreativeMemoryGoalId((current) => current && rows.some((goal) => goal.goal_id === current) ? current : rows.find((goal) => goal.status === "active")?.goal_id ?? rows[0]?.goal_id);
    }).catch(() => { if (active) { setCreativeMemoryGoals([]); setCurrentCreativeMemoryGoalId(undefined); } });
    return () => { active = false; };
  }, [creativeMemoryClient]);
  const currentCreativeMemoryGoal = useMemo(() => creativeMemoryGoals.find((goal) => goal.goal_id === currentCreativeMemoryGoalId) ?? creativeMemoryGoals[0], [creativeMemoryGoals, currentCreativeMemoryGoalId]);
  const [activeSequence, setActiveSequence] = useState<SequenceSnapshot>();
  const storyboardAdmissionRef = useRef<{
    epoch: number;
    activeStoryboardId: string | null;
    acceptedById: Map<string, SequenceSnapshot>;
  }>({ epoch: 0, activeStoryboardId: null, acceptedById: new Map() });
  const getAcceptedStoryboardState = useCallback((storyboardId: string): StoryboardAdmissionState => {
    const ledger = storyboardAdmissionRef.current;
    return {
      epoch: ledger.epoch,
      activeStoryboardId: ledger.activeStoryboardId,
      acceptedSnapshot: ledger.acceptedById.get(storyboardId),
    };
  }, []);
  const acceptActiveSequence = useCallback((next: SequenceSnapshot, authority: SequenceChangeAuthority = "canonical"): boolean => {
    const ledger = storyboardAdmissionRef.current;
    const nextRevision = next.revision ?? 0;
    const previous = ledger.acceptedById.get(next.id);
    const previousRevision = previous?.revision ?? 0;
    if (previous && nextRevision < previousRevision) return false;
    if (authority === "draft") {
      setActiveSequence(next);
      return true;
    }
    const identityChanged = ledger.activeStoryboardId !== next.id;
    const revisionAdvanced = !previous || nextRevision > previousRevision;
    ledger.acceptedById.set(next.id, next);
    ledger.activeStoryboardId = next.id;
    if (identityChanged || revisionAdvanced) ledger.epoch += 1;
    setActiveSequence(next);
    return true;
  }, []);
  const clearActiveSequence = useCallback(() => {
    const ledger = storyboardAdmissionRef.current;
    if (ledger.activeStoryboardId !== null) ledger.epoch += 1;
    ledger.activeStoryboardId = null;
    // Keep per-identity canonical snapshots so a late response from a previously selected
    // Storyboard cannot be accepted after a switch away and back.
    setActiveSequence(undefined);
  }, []);
  const templateInstantiateIntentRef = useRef<{ fingerprint: string; key: string }>();
  const sequenceRunSignatureRef = useRef("");
  const [identityPack, setIdentityPack] = useState<IdentityPack>();
  const [identityPacks, setIdentityPacks] = useState<IdentityPack[]>([]);
  const [patterns, setPatterns] = useState<PatternDefinition[]>(defaultPatterns());
  const [coreRenderProfiles, setCoreRenderProfiles] = useState<CoreRenderProfile[]>([]);
  const [selectedCoreProfile, setSelectedCoreProfile] = useState("");
  const [coreSeeds, setCoreSeeds] = useState<[string, string]>(["101", "202"]);
  const [coreBatchJobIds, setCoreBatchJobIds] = useState<string[]>([]);
  const [coreJobMeta, setCoreJobMeta] = useState<Record<string, CoreJobMeta>>({});
  const [evaluations, setEvaluations] = useState<Record<string, EvaluationInput>>({});
  const [pendingMetadataRestore, setPendingMetadataRestore] = useState<Record<string, unknown>>();
  const pendingImageSnapshotRestoreRef = useRef<PendingImageSnapshotRestore>();
  const invalidatedMetadataRestoreRef = useRef(new WeakSet<object>());
  const restoredAssistantHydrationRef = useRef<{ artifactId: string; revisionId: string; revisionChecksum: string }>();
  const [pendingBatchPrompts, setPendingBatchPrompts] = useState<string[]>();
  const [hiddenOutputVersionIds, setHiddenOutputVersionIds] = useState<ReadonlySet<string>>(() => new Set());
  useEffect(() => {
    if (!outputVisibilityApiClient) return undefined;
    let active = true;
    void outputVisibilityApiClient.listHidden().then((ids) => { if (active) setHiddenOutputVersionIds(new Set(ids)); }).catch(() => undefined);
    return () => { active = false; };
  }, [outputVisibilityApiClient]);
  const [rawCoreGallery, setCoreGallery] = useState<CoreGalleryItem[]>([]);
  const coreGallery = useMemo(() => resolveGalleryMedia(rawCoreGallery, libraryAssets, videoJobs), [rawCoreGallery, libraryAssets, videoJobs]);
  const [bodyRepairSourceJob, setBodyRepairSourceJob] = useState<Job>();
  const [bodyRepairSourceResolution, setBodyRepairSourceResolution] = useState<BodyRepairSourceResolution>({ status: "idle" });
  const [patternEditorDraft, setPatternEditorDraft] = useState<PatternDefinition>();
  const [styleTuningOpen, setStyleTuningOpen] = useState(() => Boolean(styleTuningApiClient && persistNavigation && new URL(window.location.href).searchParams.get("style_session")));
  const [styleTuningDraft, setStyleTuningDraft] = useState<StyleTuningDraft>();
  const styleTuningDraftReaderRef = useRef<() => StyleTuningDraft>();
  const [pendingStyleTags, setPendingStyleTags] = useState<{ id: string; tags: string; negativeTags?: string }>();
  const styleTuningSessionRef = useRef<string | undefined>(persistNavigation ? new URL(window.location.href).searchParams.get("style_session") ?? undefined : undefined);
  const [globalSheet, setGlobalSheet] = useState<"assistant" | "inspector" | "queue" | "history">();
  const [globalSheetTab, setGlobalSheetTab] = useState<"assistant" | "inspector">("assistant");
  const [assistantPanel, setAssistantPanel] = useState<AssistantPanelState>();
  // The server-owned artifact list is the source of truth after reload.  An
  // explicitly supplied prop remains a test/embedding seam, but browser
  // storage is never used to select a creation document.
  const [assistantArtifactId, setAssistantArtifactId] = useState<string | undefined>(initialAssistantArtifactId ?? initialLocation.creationArtifactId);
  const [assistantArtifactMedia, setAssistantArtifactMedia] = useState<"image" | "video" | "h3" | undefined>(initialAssistantArtifactMedia);
  const [assistantArtifact, setAssistantArtifact] = useState<AssistantArtifact>();
  const [previewConversation, setPreviewConversation] = useState<PreviewConversationBinding>();
  const [storyboardAssistantTarget, setStoryboardAssistantTarget] = useState<StoryboardAssistantTarget>();
  const assistantArtifactRef = useRef<AssistantArtifact>();
  const assistantArtifactMediaRef = useRef<"image" | "video" | "h3" | undefined>();
  const promptRef = useRef(prompt);
  const [creationArtifacts, setCreationArtifacts] = useState<CreationArtifact[]>([]);
  const [creationArtifactRestoreEpoch, setCreationArtifactRestoreEpoch] = useState(0);
  const creationArtifactRestoreEpochRef = useRef(creationArtifactRestoreEpoch);
  const [creationArtifactSaveTransitionReceipt, setCreationArtifactSaveTransitionReceipt] = useState<CreationArtifactSaveTransitionReceipt>();
  const [creationArtifactsBusy, setCreationArtifactsBusy] = useState(false);
  const [creationArtifactsError, setCreationArtifactsError] = useState<string>();
  const assistantArtifactIdRef = useRef<string>();
  const creationArtifactsRef = useRef<CreationArtifact[]>([]);
  const bodyRepairActiveSelectionRef = useRef<BodyRepairActiveSelection>({});
  const creationHydrationContextRef = useRef("");
  const imageDraftIntentRef = useRef(0);
  const markImageDraftIntent = useCallback(() => { imageDraftIntentRef.current += 1; }, []);
  assistantArtifactRef.current = assistantArtifact;
  assistantArtifactMediaRef.current = assistantArtifactMedia;
  promptRef.current = prompt;
  assistantArtifactIdRef.current = assistantArtifactId;
  creationArtifactsRef.current = creationArtifacts;
  creationArtifactRestoreEpochRef.current = creationArtifactRestoreEpoch;
  creationHydrationContextRef.current = projectStoryboardOpen ? "storyboard" : [view, createSubtab, createSurface, videoSubtab].join("|");
  const [h3GalleryContext, setH3GalleryContext] = useState<H3GalleryContext>();
  const [h3Application, setH3Application] = useState<H3Application>();
  const [h3Queue, setH3Queue] = useState<H3QueueState>();
  const [h3DiscoveryEnabled, setH3DiscoveryEnabled] = useState(true);
  const [pipelineRun, setPipelineRun] = useState<PipelineRun>();
  const pipelineUserStartIdRef = useRef<string>();
  const pipelineRunRef = useRef<PipelineRun>();
  const pipelineStartedRunIdsRef = useRef(new Set<string>());
  const [pipelineStartedRuns, setPipelineStartedRuns] = useState<PipelineRun[]>([]);
  pipelineRunRef.current = pipelineRun;
  const baselineCoreJob = useCallback((job: Pick<Job, "id" | "status">) => {
    completionObserverRef.current?.baseline(completionObservationForJob(job));
  }, []);
  const baselineVideoJob = useCallback((job: Pick<VideoJob, "id" | "status">) => {
    completionObserverRef.current?.baseline(completionObservationForVideoJob(job));
  }, []);
  const baselinePipelineRun = useCallback((run: Pick<PipelineRun, "pipelineRunId" | "runId" | "status">) => {
    completionObserverRef.current?.baseline(completionObservationForPipelineRun(run));
  }, []);
  const armCoreJob = useCallback((job: Pick<Job, "id" | "status">) => {
    const observation = completionObservationForJob(job);
    completionObserverRef.current?.armUserStarted(observation.identity);
  }, []);
  const retryCoreJob = useCallback((job: Pick<Job, "id" | "status">) => {
    completionObserverRef.current?.retryUserStarted(completionObservationForJob(job));
  }, []);
  const armPipelineRun = useCallback((run: Pick<PipelineRun, "pipelineRunId" | "runId" | "status">) => {
    const observation = completionObservationForPipelineRun(run);
    completionObserverRef.current?.armUserStarted(observation.identity);
  }, []);
  const rememberPipelineStartedRun = useCallback((run: PipelineRun) => {
    setPipelineStartedRuns((current) => {
      const next = [run, ...current.filter((item) => item.pipelineRunId !== run.pipelineRunId)];
      // Keep every active user-start identity until its canonical terminal
      // projection is observed. An arbitrary cap could silently drop a Run
      // and suppress its required one-shot notification.
      return next;
    });
  }, []);
  useEffect(() => {
    completionObserverRef.current?.observe(
      buildCompletionObservations({ jobs, videoJobs, pipelineRun, pipelineRuns: pipelineStartedRuns }),
      completionSoundEnabled,
    );
  }, [completionSoundEnabled, jobs, pipelineRun, pipelineStartedRuns, videoJobs]);
  const [retrievalScope, setRetrievalScope] = useState<RetrievalScope>({ workspaceId: "", projectId: "" });
  const [projectSession, setProjectSession] = useState<CoreSession>();
  const [projectScopeStatus, setProjectScopeStatus] = useState<ProjectScopePresentation["status"]>("loading");
  const [projects, setProjects] = useState<ProjectSummary[]>();
  const [projectsLoading, setProjectsLoading] = useState(false);
  const [projectsError, setProjectsError] = useState<string>();
  const projectLoadInFlight = useRef<Promise<void>>();
  // Keep one idempotency key for a create intent while the landing remains
  // open. If the response is lost and the user retries the same label, the
  // server can replay the original project instead of creating a duplicate.
  const projectCreateIntentRef = useRef<{ label: string; key: string }>();
  const [transferScope, setTransferScope] = useState<HandoffScope>();
  const [handoffOpen, setHandoffOpen] = useState(false);
  const [handoffReceiptHint, setHandoffReceiptHint] = useState(() => readOpaqueHint("generation-studio:handoff:receipt", "hrec_"));
  const [handoffImportHint, setHandoffImportHint] = useState(() => readOpaqueHint("generation-studio:handoff:import", "imp_"));
  const [caseReceiptHint, setCaseReceiptHint] = useState(() => readOpaqueHint("generation-studio:case:receipt", "crec_"));
  const [caseImportHint, setCaseImportHint] = useState(() => readOpaqueHint("generation-studio:case:import", "cimp_"));
  const [dataSources, setDataSources] = useState<Record<string, DataSourceState>>({});
  const clientRef = useRef(client);
  const imageGenerationJobIds = useRef(new Set<string>());
  const bodyRepairResolutionRequests = useRef(new Map<string, Promise<Job | undefined>>());
  const locationSyncRef = useRef(false);
  const projectLandingReturnLocationRef = useRef<string>();
  const h3ApplicationRef = useRef(h3Application);
  const assistantPanelRef = useRef(assistantPanel);
  const overlayHistoryActiveRef = useRef(false);
  const overlayHistorySuppressionRef = useRef(false);
  clientRef.current = client;
  h3ApplicationRef.current = h3Application;
  assistantPanelRef.current = assistantPanel;
  const navigationIntentRef = useRef(0);
  const navigateStudio = useCallback((target: AppNavigationTarget) => {
    navigationIntentRef.current += 1;
    if (target.utility === "queue") { setUnsupportedStudioUrl(undefined); setGlobalSheet("queue"); return; }
    if (target.utility === "history") { setUnsupportedStudioUrl(undefined); setQueueHistoryTab("history"); setGlobalSheet("history"); return; }
    setUnsupportedStudioUrl(undefined);
    if (target.view === "create" && target.createSurface === "image-sequence") {
      setView("create");
      setCreateSubtab("compose");
      setProjectStoryboardOpen(true);
      setSelectedStoryboardId(target.storyboardId ?? selectedStoryboardId);
      setGlobalSheet(undefined);
      if (persistNavigation && !locationSyncRef.current) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: target.storyboardId ?? selectedStoryboardId }) ?? "storyboard", target.history === "replace");
      return;
    }
    setProjectStoryboardOpen(false);
    setStoryboardAssistantTarget(undefined);
    if (persistNavigation && !locationSyncRef.current) {
      const serialized = studioLocationFor({
        ...target,
        previsSessionId: target.videoSubtab === "previs" ? target.previsSessionId ?? previsSessionId : undefined,
        canvasId: target.canvasId ?? ((target.view === "canvas" || (target.view === "advanced" && (target.advancedSubtab ?? "production-graph") === "production-graph")) ? selectedCanvasId : undefined),
        creationArtifactId: target.creationArtifactId ?? (target.view === "create" ? assistantArtifactIdRef.current : undefined),
      });
      if (serialized) writeStudioLocation(serialized, target.history === "replace");
    }
    setGlobalSheet(undefined);
    setView(target.view);
    if (target.view === "canvas") setAdvancedSubtab("production-graph");
    if (target.view === "core") setCoreMode("library");
    if (target.coreMode) setCoreMode(target.coreMode);
    const nextCreateSubtab = target.createSubtab ?? (target.createSurface?.startsWith("video") ? "video" : "compose");
    if (target.createSubtab || target.createSurface || target.view === "create") setCreateSubtab(nextCreateSubtab);
    if (target.videoSubtab) setVideoSubtab(target.videoSubtab);
    if (target.previsSessionId !== undefined) setPrevisSessionId(target.previsSessionId || undefined);
    if (target.createSurface) setCreateSurface(target.createSurface);
    else if (target.view === "create" && nextCreateSubtab === "video") setCreateSurface(target.videoSubtab === "h3" ? "video-director" : "video-generate");
    else if (target.view === "create") setCreateSurface("image-generate");
    if (target.advancedSubtab) setAdvancedSubtab(target.advancedSubtab);
    if (target.canvasId !== undefined) setSelectedCanvasId(target.canvasId || undefined);
    if (target.librarySection) setLibrarySection(target.librarySection);
  }, [persistNavigation, previsSessionId, selectedCanvasId, selectedStoryboardId]);
  const navigateStudioRef = useRef(navigateStudio);
  navigateStudioRef.current = navigateStudio;
  const changeCreateSubtab = useCallback((next: CreateSubtab) => {
    const nextSurface = next === "compose" ? "image-generate" as const : next === "video" ? (videoSubtab === "h3" ? "video-director" as const : "video-generate" as const) : createSurface;
    navigateStudio({ view: "create", createSubtab: next, createSurface: nextSurface, videoSubtab, history: "replace" });
  }, [createSurface, navigateStudio, videoSubtab]);
  const changeCreateSurface = useCallback((next: CreateSurface) => {
    if (next === "image-sequence") {
      setProjectStoryboardOpen(true);
      if (persistNavigation) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: selectedStoryboardId }) ?? "storyboard", true);
      return;
    }
    navigateStudio({ view: "create", createSubtab: next.startsWith("video") ? "video" : createSubtab === "video" ? "compose" : createSubtab, createSurface: next, videoSubtab: next === "video-director" ? "h3" : next === "video-generate" ? "general" : videoSubtab, history: "replace" });
  }, [createSubtab, navigateStudio, persistNavigation, selectedStoryboardId, videoSubtab]);
  const changeVideoSubtab = useCallback((next: VideoSubtab) => {
    navigateStudio({ view: "create", createSubtab: "video", createSurface: next === "h3" ? "video-director" : "video-generate", videoSubtab: next, history: "replace" });
  }, [navigateStudio]);
  const changePrevisSession = useCallback((id: string) => {
    if (id === previsSessionId) return;
    navigateStudio({ view: "create", createSubtab: "video", createSurface: "video-generate", videoSubtab: "previs", previsSessionId: id, history: previsSessionId ? "push" : "replace" });
  }, [navigateStudio, previsSessionId]);
  useLayoutEffect(() => {
    if (view !== "create") return;
    const active = document.activeElement;
    if (active !== document.body && active !== document.documentElement) return;
    document.getElementById(createSubtab === "video" ? "studio-nav-video" : "studio-nav-image")?.focus({ preventScroll: true });
  }, [createSubtab, view]);
  const changeAdvancedSurface = useCallback((next: AdvancedSubtab) => {
    navigateStudio({ view: "advanced", advancedSubtab: next, history: "replace" });
  }, [navigateStudio]);
  const changeLibrarySection = useCallback((next: LibrarySection) => {
    navigateStudio({ view: "core", coreMode: "library", librarySection: next, history: "replace" });
  }, [navigateStudio]);
  const removeOverlayHistoryEntry = useCallback(() => {
    if (!overlayHistoryActiveRef.current) return;
    overlayHistoryActiveRef.current = false;
    // A close initiated by Escape/X already dismissed the overlay.  Consume
    // the same-URL sentinel without letting the resulting popstate dismiss a
    // second overlay or navigate the Studio.
    if (!hasStudioOverlayHistorySentinel(window.history.state)) {
      overlayHistorySuppressionRef.current = false;
      return;
    }
    pendingStudioOverlayHistoryBack = true;
    overlayHistorySuppressionRef.current = true;
    try {
      window.history.back();
    } catch {
      pendingStudioOverlayHistoryBack = false;
      overlayHistorySuppressionRef.current = false;
    }
  }, []);
  const pushOverlayHistoryEntry = useCallback(() => {
    if (overlayHistoryActiveRef.current) return;
    // A prior App instance may have been unmounted while its asynchronous
    // history.back() was still traversing.  Reuse that same marker rather
    // than stacking another sentinel entry.
    if (hasStudioOverlayHistorySentinel(window.history.state)) {
      overlayHistoryActiveRef.current = true;
      return;
    }
    try {
      const currentState = window.history.state;
      const nextState = currentState && typeof currentState === "object" && !Array.isArray(currentState)
        ? { ...(currentState as Record<string, unknown>), [STUDIO_OVERLAY_HISTORY_KEY]: true }
        : { [STUDIO_OVERLAY_HISTORY_KEY]: true };
      window.history.pushState(nextState, "", window.location.href);
      overlayHistoryActiveRef.current = true;
    } catch {
      // History is optional in embedded/webview environments.  Overlay
      // Escape/X dismissal still works when pushState is unavailable.
    }
  }, []);
  const openShortcutsHelp = useCallback(() => {
    shortcutsHelpRestoreRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setShortcutsHelpOpen(true);
  }, []);
  const closeShortcutsHelp = useCallback(() => {
    setShortcutsHelpOpen(false);
    const restore = shortcutsHelpRestoreRef.current;
    shortcutsHelpRestoreRef.current = null;
    if (restore) window.requestAnimationFrame(() => restore.focus());
  }, []);
  const openStudioHelp = useCallback((topic?: string) => {
    studioHelpRestoreRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setStudioHelpTopic(normalizeStudioHelpTopic(topic));
    setStudioHelpOpen(true);
  }, []);
  const closeStudioHelp = useCallback(() => {
    setStudioHelpOpen(false);
    const restore = studioHelpRestoreRef.current;
    studioHelpRestoreRef.current = null;
    if (restore) window.requestAnimationFrame(() => restore.focus());
  }, []);
  const dismissTopmostOverlay = useCallback((fromHistory = false) => {
    let dismissed = false;
    let remainingOverlay = false;
    if (styleTuningOpen) {
      setStyleTuningOpen(false);
      if (persistNavigation) { const url = new URL(window.location.href); url.searchParams.delete("style_session"); window.history.replaceState(window.history.state, "", url); }
      dismissed = true;
      remainingOverlay = Boolean(projectsLandingOpen || bodyRepairSourceJob || shortcutsHelpOpen || studioHelpOpen || handoffOpen || globalSheet);
    } else if (projectsLandingOpen) {
      setProjectsLandingOpen(false);
      if (persistNavigation) {
        const serialized = projectLandingReturnLocationRef.current ?? (projectStoryboardOpen ? studioLocationFor({ view: "create", storyboard: true, storyboardId: selectedStoryboardId }) : studioLocationFor({ view, coreMode, createSubtab, createSurface, videoSubtab, previsSessionId, advancedSubtab, librarySection, canvasId: selectedCanvasId }));
        if (serialized) writeStudioLocation(serialized, true);
      }
      projectLandingReturnLocationRef.current = undefined;
      dismissed = true;
      remainingOverlay = Boolean(bodyRepairSourceJob || shortcutsHelpOpen || studioHelpOpen || handoffOpen || globalSheet);
    } else if (bodyRepairSourceJob) {
      setBodyRepairSourceJob(undefined);
      dismissed = true;
      remainingOverlay = Boolean(projectsLandingOpen || shortcutsHelpOpen || studioHelpOpen || handoffOpen || globalSheet);
    } else if (shortcutsHelpOpen) {
      closeShortcutsHelp();
      dismissed = true;
      remainingOverlay = Boolean(projectsLandingOpen || studioHelpOpen || handoffOpen || globalSheet);
    } else if (studioHelpOpen) {
      closeStudioHelp();
      dismissed = true;
      remainingOverlay = Boolean(projectsLandingOpen || handoffOpen || globalSheet);
    } else if (handoffOpen) {
      setHandoffOpen(false);
      dismissed = true;
      remainingOverlay = Boolean(projectsLandingOpen || globalSheet);
    } else if (globalSheet) {
      setGlobalSheet(undefined);
      dismissed = true;
    }
    // Browser/Android Back has already consumed the sentinel.  If another
    // App-owned overlay remains, the history effect below will install one
    // fresh sentinel for it; never call history.back from that path.
    if (dismissed && !fromHistory && !remainingOverlay) removeOverlayHistoryEntry();
    return dismissed;
  }, [styleTuningOpen, advancedSubtab, bodyRepairSourceJob, closeShortcutsHelp, closeStudioHelp, coreMode, createSubtab, createSurface, globalSheet, handoffOpen, librarySection, persistNavigation, previsSessionId, projectStoryboardOpen, projectsLandingOpen, removeOverlayHistoryEntry, selectedCanvasId, selectedStoryboardId, shortcutsHelpOpen, studioHelpOpen, videoSubtab, view]);
  const handleSelectPromptComponent = useCallback((component: PromptComponent) => {
    // Keep the component identity in App state while navigating to Create;
    // ImageGenerationComposer consumes it as an alternate structured
    // controller.  The template is never copied into the text prompt.
    setPendingPromptComponent(component);
    navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" });
  }, [navigateStudio]);
  const handleSignOut = useCallback(() => {
    clearGalleryViewedState();
    onSignOut?.();
  }, [onSignOut]);
  const appOverlayOpen = Boolean(styleTuningOpen || projectsLandingOpen || bodyRepairSourceJob || shortcutsHelpOpen || studioHelpOpen || handoffOpen || globalSheet);
  useEffect(() => {
    if (appOverlayOpen) {
      pushOverlayHistoryEntry();
      return;
    }
    // Direct callers (backdrop/X handlers and project controls) may
    // close an overlay without going through dismissTopmostOverlay.  Reconcile
    // those paths here so they cannot leave a stale sentinel behind.
    removeOverlayHistoryEntry();
  }, [appOverlayOpen, bodyRepairSourceJob, globalSheet, handoffOpen, projectsLandingOpen, pushOverlayHistoryEntry, removeOverlayHistoryEntry, shortcutsHelpOpen, studioHelpOpen]);
  useEffect(() => {
    const onPopState = (_event: PopStateEvent) => {
      if (pendingStudioOverlayHistoryBack) {
        pendingStudioOverlayHistoryBack = false;
        overlayHistorySuppressionRef.current = false;
        overlayHistoryActiveRef.current = false;
        // A new App instance may have opened an overlay before a previous
        // instance's close traversal delivered its popstate event.
        if (appOverlayOpen) pushOverlayHistoryEntry();
        return;
      }
      if (overlayHistorySuppressionRef.current) {
        overlayHistorySuppressionRef.current = false;
        return;
      }
      if (!overlayHistoryActiveRef.current || !appOverlayOpen) return;
      // The same-URL sentinel was consumed by the browser/Android Back
      // traversal.  Close only the topmost App-owned overlay and leave the
      // current Studio view untouched.
      overlayHistoryActiveRef.current = false;
      dismissTopmostOverlay(true);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [appOverlayOpen, dismissTopmostOverlay, pushOverlayHistoryEntry]);
  useEffect(() => {
    if (!persistNavigation) return;
    const syncLocation = () => {
      const next = readStudioLocation();
      locationSyncRef.current = true;
      setUnsupportedStudioUrl(next.unsupported ? next.unsupportedReason : undefined);
      setView(next.view);
      setCoreMode(next.coreMode ?? "library");
      setCreateSubtab(next.createSubtab ?? (next.createSurface?.startsWith("video") ? "video" : "compose"));
      setCreateSurface(next.createSurface ?? "image-generate");
      setVideoSubtab(next.videoSubtab ?? (next.createSurface === "video-director" ? "h3" : "general"));
      setPrevisSessionId(next.previsSessionId);
      setAdvancedSubtab(next.advancedSubtab ?? (next.view === "advanced" ? "production-graph" : "production-graph"));
      setLibrarySection(next.librarySection ?? "generated");
      setProjectStoryboardOpen(Boolean(next.storyboard));
      setProjectsLandingOpen(Boolean(next.projects));
      setSelectedStoryboardId(next.storyboardId);
      setSelectedCanvasId(next.canvasId);
      setSelectedCanvasHydration((current) => current?.canvas.canvasId === next.canvasId ? current : undefined);
      if (next.creationArtifactId && next.creationArtifactId !== assistantArtifactIdRef.current) {
        const artifact = creationArtifactsRef.current.find(item => item.id === next.creationArtifactId);
        if (artifact?.media === "image") setActivePresetIds(savedImagePresetIds(artifact));
        assistantArtifactIdRef.current = next.creationArtifactId;
        setAssistantArtifactId(next.creationArtifactId);
        setAssistantArtifactMedia(undefined);
        setAssistantArtifact(undefined);
        setPrompt("");
      }
      setGlobalSheet(undefined);
      locationSyncRef.current = false;
    };
    window.addEventListener("popstate", syncLocation);
    return () => window.removeEventListener("popstate", syncLocation);
  }, [persistNavigation]);
  useEffect(() => {
    if (!persistNavigation) return;
    setUnsupportedStudioUrl(initialLocation.unsupported ? initialLocation.unsupportedReason : undefined);
  }, [initialLocation, persistNavigation]);
  useEffect(() => {
    // If a previous instance already completed its asynchronous close while
    // no listener was mounted, do not carry that close token into this App.
    if (!hasStudioOverlayHistorySentinel(window.history.state)) pendingStudioOverlayHistoryBack = false;
  }, []);
  useEffect(() => {
    return () => {
      if (!overlayHistoryActiveRef.current) return;
      overlayHistoryActiveRef.current = false;
      if (!hasStudioOverlayHistorySentinel(window.history.state)) return;
      pendingStudioOverlayHistoryBack = true;
      overlayHistorySuppressionRef.current = true;
      try { window.history.back(); } catch { pendingStudioOverlayHistoryBack = false; overlayHistorySuppressionRef.current = false; }
    };
  }, []);
  useEffect(() => {
    if (!pendingPromptFocusRef.current) return;
    let cancelled = false;
    let frame: number | undefined;
    let attempts = 0;
    const focusPrompt = () => {
      if (cancelled) return;
      const target = document.querySelector<HTMLElement>('[data-studio-shortcut-target="prompt"]');
      if (target && !(target as HTMLButtonElement).disabled) {
        target.focus();
        pendingPromptFocusRef.current = false;
        return;
      }
      if (attempts++ >= 60) {
        pendingPromptFocusRef.current = false;
        return;
      }
      frame = window.requestAnimationFrame(focusPrompt);
    };
    frame = window.requestAnimationFrame(focusPrompt);
    return () => { cancelled = true; if (frame !== undefined) window.cancelAnimationFrame(frame); };
  }, [createSubtab, promptFocusRequest, videoSubtab, view]);
  useEffect(() => {
    const isVisibleEnabledAction = (element: HTMLElement): boolean => {
      if (!element.isConnected || element.hidden || element.getAttribute("aria-hidden") === "true") return false;
      if (element.closest("[hidden], [aria-hidden=\"true\"]")) return false;
      if (element.getAttribute("aria-disabled") === "true") return false;
      if ("disabled" in element && Boolean((element as HTMLButtonElement).disabled)) return false;
      const style = window.getComputedStyle(element);
      return style.display !== "none" && style.visibility !== "hidden";
    };
    const clickGenerateAction = () => {
      const action = Array.from(document.querySelectorAll<HTMLElement>('[data-studio-shortcut-action="generate"]')).find(isVisibleEnabledAction);
      if (!action) return false;
      action.click();
      return true;
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      const visibleModalCount = Array.from(document.querySelectorAll<HTMLElement>('[aria-modal="true"]')).filter((element) => !element.hidden && element.getAttribute("aria-hidden") !== "true").length;
      // App-owned panel shortcuts are the explicit close/switch controls for a
      // global sheet.  A nested child-owned dialog still blocks them.
      const globalSheetCanReceivePanelShortcut = Boolean(globalSheet) && !shortcutsHelpOpen && !studioHelpOpen && !handoffOpen && visibleModalCount <= 1;
      const modalOpen = Boolean(shortcutsHelpOpen || studioHelpOpen || handoffOpen || globalSheet || hasOpenAriaModal(document));
      const action = resolveStudioShortcut(event, { view, coreMode, createSubtab, videoSubtab, ariaModalOpen: modalOpen && !globalSheetCanReceivePanelShortcut, modalRoot: globalSheetCanReceivePanelShortcut ? null : document });
      if (!action) {
        const targetInsideModal = event.target instanceof Element && Boolean(event.target.closest('[aria-modal="true"]'));
        if (!modalOpen || targetInsideModal) handleTablistKeydown(event);
        return;
      }
      if (action.type === "close-overlay") {
        // App-owned overlays have a deterministic topmost order. If another
        // surface owns the modal, leave Escape untouched for that surface.
        if (dismissTopmostOverlay()) event.preventDefault();
        return;
      }
      if (modalOpen && !(globalSheetCanReceivePanelShortcut && action.type === "toggle-panel")) return;
      if (action.type === "navigate") {
        event.preventDefault();
        navigateStudio(action.target);
        return;
      }
      if (action.type === "focus-prompt") {
        event.preventDefault();
        pendingPromptFocusRef.current = true;
        setPromptFocusRequest((current) => current + 1);
        if (action.focusAfterNavigation && action.navigationTarget) {
          navigateStudio(action.navigationTarget);
          return;
        }
        return;
      }
      if (action.type === "generate") {
        if (clickGenerateAction()) event.preventDefault();
        return;
      }
      if (action.type === "toggle-panel") {
        event.preventDefault();
        if (action.panel === "queue") {
          if (globalSheet === "queue") dismissTopmostOverlay();
          else setGlobalSheet("queue");
        } else if (globalSheet === action.panel) {
          dismissTopmostOverlay();
        } else {
          setGlobalSheetTab(action.panel);
          setGlobalSheet(action.panel);
        }
        return;
      }
      if (action.type === "toggle-history") {
        event.preventDefault();
        setQueueHistoryTab("history");
        if (globalSheet === "history") dismissTopmostOverlay();
        else setGlobalSheet("history");
        return;
      }
      if (action.type === "open-help") {
        event.preventDefault();
        openShortcutsHelp();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [coreMode, createSubtab, dismissTopmostOverlay, globalSheet, handoffOpen, navigateStudio, openShortcutsHelp, shortcutsHelpOpen, studioHelpOpen, videoSubtab, view]);
  const refreshCreationArtifacts = useCallback(async () => {
    if (!creationArtifactsApiClient) return;
    try {
      const items = await creationArtifactsApiClient.list();
      const selectedId = assistantArtifactIdRef.current;
      const selectedBefore = selectedId ? creationArtifactsRef.current.find((item) => item.id === selectedId) : undefined;
      const reconciledItems = retainSelectedCreationArtifact(creationArtifactsRef.current, items, selectedId);
      const selectedAfter = selectedId ? reconciledItems.find((item) => item.id === selectedId) : undefined;
      const promptToRestore = newerSelectedCreationPrompt(selectedBefore, selectedAfter, promptRef.current);
      creationArtifactsRef.current = reconciledItems;
      setCreationArtifacts(current => retainSelectedCreationArtifact(current, items, assistantArtifactIdRef.current));
      if (promptToRestore !== undefined) setPrompt(promptToRestore);
      setCreationArtifactsError(undefined);
    } catch {
      // Queue polling must remain usable when the optional artifact
      // projection is briefly stale; the last server list stays visible.
    }
  }, [creationArtifactsApiClient]);
  // Only active video Runs belong in the Queue badge/panel; finished ones are
  // listed in History (queueHistoryHistory) instead of being counted as queued.
  const queuedVideoJobs = useMemo(() => videoJobs.filter(videoJobIsActive), [videoJobs]);

  // Failures propagate to the poll loop so it can back off; the only caller
  // is the bounded job poll below, which catches every rejection.
  const refreshJob = useCallback(async (jobId: string) => {
    const coreMeta = coreJobMeta[jobId];
    const next = imageGenerationJobIds.current.has(jobId) && imageGenerationApiClient?.getGeneration
      ? await imageGenerationApiClient.getGeneration(jobId)
      : coreMeta?.batchId
      ? (await coreClient.getBatch(coreMeta.batchId)).jobs.find((job) => job.id === jobId)
      : coreMeta?.coreTransport ? await coreClient.getJob(jobId) : await clientRef.current.getJob(jobId);
    if (!next) return;
    baselineCoreJob(next);
    setJobs((current) => current.map((job) => (job.id === next.id ? mergeJob(job, next) : job)));
    const videoJob = videoJobFromCoreJob(next);
    if (videoJob) setVideoJobs((current) => mergeVideoJobs(current, [videoJob]));
    if (["succeeded", "failed", "cancelled", "quarantined"].includes(next.status)) void refreshCreationArtifacts();
  }, [baselineCoreJob, coreClient, coreJobMeta, imageGenerationApiClient, refreshCreationArtifacts]);

  /** Resolve a Creation output through the canonical image Run projection.
   * CreationArtifactOutput carries a lineage hint only; it must never be
   * promoted into an eligible Job without a matching server response. */
  const resolveBodyRepairJob = useCallback(async (runId: string): Promise<Job | undefined> => {
    const inFlight = bodyRepairResolutionRequests.current.get(runId);
    if (inFlight) return inFlight;
    const projected = jobs.find((job) => job.id === runId);
    if (projected) return projected;
    if (!imageGenerationApiClient?.getGeneration) return undefined;

    imageGenerationJobIds.current.add(runId);
    const request = (async () => {
      try {
        const resolved = await imageGenerationApiClient.getGeneration!(runId);
        // A transport response for another Run cannot satisfy this output's
        // lineage.  In particular, never build a Job from the requested id.
        if (resolved.id !== runId) return undefined;
        baselineCoreJob(resolved);
        setJobs((current) => mergeJobs(current, [resolved]));
        setCoreJobMeta((current) => ({ ...current, [resolved.id]: current[resolved.id] ?? coreMetaForJob(resolved, 0) }));
        return resolved;
      } catch {
        return undefined;
      } finally {
        bodyRepairResolutionRequests.current.delete(runId);
      }
    })();
    bodyRepairResolutionRequests.current.set(runId, request);
    return request;
  }, [baselineCoreJob, imageGenerationApiClient, jobs]);

  // Like refreshJob, failures propagate to the job poll so it can back off.
  const refreshBatch = useCallback(async (batchId: string) => {
    const result = await coreClient.getBatch(batchId);
    result.jobs.forEach((job) => baselineCoreJob(job));
    setJobs((current) => current.map((job) => result.jobs.find((next) => next.id === job.id) ?? job));
    const videoJobs = result.jobs.map(videoJobFromCoreJob).filter((job): job is VideoJob => Boolean(job));
    if (videoJobs.length) setVideoJobs((current) => mergeVideoJobs(current, videoJobs));
  }, [baselineCoreJob, coreClient]);

  useEffect(() => {
    let active = true;
    // Health and capability discovery are independent projections. A broken
    // optional capability endpoint must not make the whole Studio appear
    // offline or hide an otherwise usable queue/gallery.
    void Promise.allSettled([client.health(), client.capabilities()]).then(([healthResult, capabilityResult]) => {
      if (!active) return;
      if (healthResult.status === "fulfilled") setOnline(healthResult.value.ok);
      else {
        setOnline(false);
        if (healthResult.reason instanceof StudioApiError) setNotice(healthResult.reason.message);
      }
      if (capabilityResult.status === "fulfilled") {
        setCapabilities(capabilityResult.value.capabilities);
        setComfyui(capabilityResult.value.comfyui);
      }
      else {
        setCapabilities([]);
        setComfyui({ status: "unreachable", retryable: true, reasonCode: "unreachable", action: "retry" });
        setDataSources((current) => ({ ...current, Capabilities: { status: "stale", message: "Capability discovery is temporarily unavailable; core Studio remains usable." } }));
      }
    });
    return () => {
      active = false;
    };
  }, [client]);

  // Hydrate durable Core state from the canonical list/read endpoints.  The
  // client owns opaque ids; React receives only human-readable semantic DTOs.
  useEffect(() => {
    let active = true;
    setCoreJobsHydrated(false);
    const hydrate = async () => {
      const loadSource = async <T,>(source: string, loader: (() => Promise<T>) | undefined, fallback: T): Promise<{ value: T; ok: boolean }> => {
        if (!loader) {
          if (active) setDataSources((current) => ({ ...current, [source]: { status: "error", message: "Source is unavailable" } }));
          return { value: fallback, ok: false };
        }
        try {
          const value = await loader();
          if (active) setDataSources((current) => ({ ...current, [source]: { status: "ready" } }));
          return { value, ok: true };
        } catch (error: unknown) {
          if (active) setDataSources((current) => ({ ...current, [source]: { status: "stale", message: error instanceof StudioApiError ? error.message : "Refresh failed" } }));
          return { value: fallback, ok: false };
        }
      };
      const loadCursorSource = async <T,>(source: string, pageLoader: ((cursor?: string) => Promise<CoreCursorPage<T>>) | undefined): Promise<{ value: T[]; ok: boolean }> => {
        return loadSource(source, pageLoader ? () => collectCursorPages(pageLoader) : undefined, [] as T[]);
      };
      const loadGallery = coreClient.listGallery
        ? () => collectCursorPages(async (cursor) => await coreClient.listGallery!(cursor))
        : undefined;
      const [packsResult, patternsResult, profilesResult, jobsResult, batchesResult, galleryResult, evaluationsResult, assetsResult] = await Promise.all([
        loadSource("identity packs", coreClient.listIdentityPacks, [] as IdentityPack[]),
        loadSource("patterns", coreClient.listPatterns, [] as PatternDefinition[]),
        loadSource("render profiles", coreClient.listRenderProfiles, [] as CoreRenderProfile[]),
        loadCursorSource("jobs", (cursor) => coreClient.listJobsPage(cursor)),
        loadSource("batches", coreClient.listBatches, [] as Array<{ jobs: Job[]; batchId: string }>),
        loadSource("gallery", loadGallery, [] as CoreGalleryItem[]),
        loadSource("evaluations", coreClient.listEvaluations, [] as EvaluationInput[]),
        loadCursorSource("library assets", (cursor) => coreClient.listAssetsPage(cursor)),
      ]);
      if (!active) return;
      setCoreJobsHydrated(true);
      const packs = packsResult.value;
      setIdentityPacks(packs);
      const loadedPatterns = patternsResult.value;
      const profiles = profilesResult.value;
      const loadedJobs = jobsResult.value;
      const loadedBatches = batchesResult.value;
      const loadedGallery = galleryResult.value;
      const loadedEvaluations = evaluationsResult.value;
      const loadedAssets = assetsResult.value;
      try {
        const published = packs.filter((pack) => pack.status === "published").sort((a, b) => b.version - a.version)[0] ?? packs[0];
        if (published) {
          setIdentityPack(published);
          setIdentityAssets(published.assets);
        }
        if (loadedPatterns.length) setPatterns(loadedPatterns);
        if (profiles.length) {
          const normalized = profiles.map((profile) => ({ ...profile, enabled: profile.enabled && profile.verification === "verified", available: profile.available && profile.verification === "verified" }));
          setCoreRenderProfiles(normalized);
          const firstReady = normalized.find((profile) => profile.enabled && profile.verification === "verified");
          if (firstReady) setSelectedCoreProfile(firstReady.value);
          if (firstReady) setProfile(firstReady.value);
        }
        const batchJobs = loadedBatches.flatMap((batch) => batch.jobs.map((job) => ({ ...job, batchId: job.batchId ?? batch.batchId })));
        const hydratedJobs = [...loadedJobs, ...batchJobs];
        hydratedJobs.forEach((job) => baselineCoreJob(job));
        const hydratedVideoJobs = hydratedJobs.map(videoJobFromCoreJob).filter((job): job is VideoJob => Boolean(job));
        if (hydratedVideoJobs.length) setVideoJobs((current) => mergeVideoJobs(current, hydratedVideoJobs));
        const confirmedH3Job = newestH3Job(hydratedJobs);
        if (confirmedH3Job) {
          const readyContext = h3GalleryContextForJob(confirmedH3Job);
          setH3Queue({ label: "H3 video workflow", status: "confirmed", outputReady: Boolean(readyContext) });
          setH3GalleryContext(readyContext);
        }
        if (hydratedJobs.length) {
          setJobs((current) => mergeJobs(current, hydratedJobs));
          setCoreJobMeta((current) => {
            const next = { ...current };
            hydratedJobs.forEach((job, index) => { next[job.id] = coreMetaForJob(job, index); });
            return next;
          });
        }
        if (loadedGallery.length) setCoreGallery(loadedGallery);
        if (loadedEvaluations.length) setEvaluations(indexImageEvaluationAliases(indexVideoEvaluationAliases(Object.fromEntries(loadedEvaluations.map((evaluation) => [evaluation.jobId, evaluation])), hydratedVideoJobs), hydratedJobs));
        if (loadedAssets.length) setLibraryAssets(loadedAssets);
      } catch (error: unknown) {
        if (active) setNotice(error instanceof StudioApiError ? error.message : "Some workspace sources are stale; retry when online.");
      }
    };
    void hydrate();
    return () => { active = false; };
  }, [baselineCoreJob, coreClient]);

  const refreshProjects = useCallback(async () => {
    if (!projectClient) {
      setProjects(undefined);
      setProjectsError(undefined);
      setProjectsLoading(false);
      return;
    }
    if (projectLoadInFlight.current) return projectLoadInFlight.current;
    setProjectsLoading(true);
    const request = projectClient.listProjects().then((items) => {
      setProjects(items);
      setProjectsError(undefined);
    }).catch((error: unknown) => {
      setProjectsError(error instanceof StudioApiError ? error.message : "Projects could not be loaded. Retry when online.");
    }).finally(() => {
      setProjectsLoading(false);
      projectLoadInFlight.current = undefined;
    });
    projectLoadInFlight.current = request;
    return request;
  }, [projectClient]);

  useEffect(() => {
    // The list endpoint derives workspace membership from the authenticated
    // session. Wait for the initial session hydration before fetching so the
    // workspace transition does not start two overlapping requests (which
    // briefly hid the current-project card behind a second loading state).
    if (!projectClient) {
      void refreshProjects();
      return;
    }
    if (!projectSession?.workspaceId) return;
    void refreshProjects();
  }, [projectClient, projectSession?.workspaceId, refreshProjects]);

  useEffect(() => {
    let active = true;
    if (!coreClient.getSession) {
      if (sessionRefreshEpoch > 0) onSessionRevalidationFailed?.();
      else setProjectScopeStatus("error");
      return () => { active = false; };
    }
    void coreClient.getSession().then((session) => {
      if (!active || !session.workspaceId) {
        if (active) {
          if (sessionRefreshEpoch > 0) onSessionRevalidationFailed?.();
          else setProjectScopeStatus("error");
        }
        return;
      }
      if (sessionRefreshEpoch > 0 && !onSessionRevalidated?.(session)) return;
      setProjectSession(session);
      setProjectScopeStatus(session.projectId ? "ready" : "error");
      setRetrievalScope({ workspaceId: session.workspaceId, projectId: session.projectId ?? "" });
      if (session.projectId && session.principalId) setTransferScope({ workspaceId: session.workspaceId, projectId: session.projectId, principalId: session.principalId });
      else setTransferScope(undefined);
    }).catch(() => {
      if (active) {
        if (sessionRefreshEpoch > 0) onSessionRevalidationFailed?.();
        else {
          setProjectSession(undefined);
          setProjectScopeStatus("error");
        }
      }
    });
    return () => { active = false; };
  }, [coreClient, onSessionRevalidated, onSessionRevalidationFailed, sessionRefreshEpoch]);

  const refreshVideoHistory = useCallback(async (source = "video history") => {
    if (!videoClient?.listHistory) return [] as VideoJob[];
    try {
      const loaded = await collectVideoHistory((cursor) => videoClient.listHistory!(cursor));
      loaded.forEach((job) => baselineVideoJob(job));
      setVideoJobs((current) => mergeVideoJobs(current, loaded));
      setDataSources((current) => ({ ...current, [source]: { status: "ready" } }));
      return loaded;
    } catch (error: unknown) {
      setDataSources((current) => ({ ...current, [source]: { status: "stale", message: error instanceof StudioApiError ? error.message : "Video history is stale" } }));
      return [] as VideoJob[];
    }
  }, [baselineVideoJob, videoClient]);

  const refreshVideoJobs = useCallback(async () => {
    if (!videoClient?.listJobs) return [] as VideoJob[];
    try {
      const loaded = await videoClient.listJobs();
      loaded.forEach((job) => baselineVideoJob(job));
      setVideoJobs((current) => mergeVideoJobs(current, loaded));
      setDataSources((current) => ({ ...current, "video jobs": { status: "ready" } }));
      return loaded;
    } catch (error: unknown) {
      setDataSources((current) => ({ ...current, "video jobs": { status: "stale", message: error instanceof StudioApiError ? error.message : "Video jobs are stale" } }));
      return [] as VideoJob[];
    }
  }, [baselineVideoJob, videoClient]);

  useEffect(() => {
    let active = true;
    void refreshVideoHistory().then((loaded) => {
      if (!active || !loaded.length) return;
      setVideoJobs((current) => mergeVideoJobs(current, loaded));
    });
    return () => { active = false; };
  }, [refreshVideoHistory]);

  useEffect(() => {
    void refreshVideoJobs();
  }, [refreshVideoJobs]);

  useEffect(() => {
    if (!videoJobs.length) return;
    setEvaluations((current) => indexVideoEvaluationAliases(current, videoJobs));
  }, [videoJobs]);

  useEffect(() => {
    if (!jobs.length) return;
    setEvaluations((current) => indexImageEvaluationAliases(current, jobs));
  }, [jobs]);

  // General Video owns its polling when Create/Video is mounted. App-level
  // polling closes the lifecycle gap after navigation or browser reload.
  useEffect(() => {
    const activeJobs = videoJobs.filter(videoJobIsActive);
    if (!activeJobs.length || !videoClient?.getJob) return;
    let active = true;
    const timer = window.setInterval(() => {
      activeJobs.forEach((job) => {
        void videoClient.getJob!(job.id).then((next) => {
          if (active) {
            baselineVideoJob(next);
            setVideoJobs((current) => mergeVideoJobs(current, [next]));
          }
        }).catch(() => undefined);
      });
    }, 1100);
    return () => { active = false; window.clearInterval(timer); };
  }, [baselineVideoJob, videoClient, videoJobs]);

  useEffect(() => {
    let active = true;
    void pipelineClient.listRuns().then((page) => {
      if (!active) return;
      setDataSources((current) => ({ ...current, "pipeline runs": { status: "ready" } }));
      if (page.items[0]) {
        const latestUserStartId = pipelineUserStartIdRef.current;
        if (!latestUserStartId || latestUserStartId === page.items[0].pipelineRunId) {
          baselinePipelineRun(page.items[0]);
          setPipelineRun(page.items[0]);
        }
      }
    }).catch((error: unknown) => {
      if (active) setDataSources((current) => ({ ...current, "pipeline runs": { status: "stale", message: error instanceof StudioApiError ? error.message : "Run history could not be restored" } }));
    });
    return () => { active = false; };
  }, [baselinePipelineRun, pipelineClient]);

  // H3 applications are durable server records.  The component callback is
  // only a live view; this app-level hydration keeps Queue/Gallery continuity
  // when Create is unmounted or a new browser client is created.  The session
  // value is an opaque reload hint only; the GET endpoint remains authoritative.
  useEffect(() => {
    let active = true;
    const hintKey = "generation-studio:h3:application";
    let applicationId: string | undefined;
    try { applicationId = sessionStorage.getItem(hintKey) ?? undefined; } catch { applicationId = undefined; }
    if (!applicationId || !h3Client?.getApplication) return () => { active = false; };
    void h3Client.getApplication(applicationId).then((application) => {
      if (!active || !application.id.startsWith("h3a_")) return;
      setH3Application(application);
      setH3DiscoveryEnabled(true);
      setH3Queue({ label: "H3 video workflow", status: application.status === "confirmed" ? "confirmed" : "awaiting_confirmation", outputReady: false });
      setH3GalleryContext(undefined);
    }).catch(() => {
      try { sessionStorage.removeItem(hintKey); } catch { /* optional storage */ }
    });
    return () => { active = false; };
  }, [h3Client]);

  // A confirmed H3 Run may also be discoverable through the canonical Core
  // jobs page (for example after sessionStorage is unavailable).  Hydrate the
  // application only when the job carries the complete H3 lineage tuple.
  useEffect(() => {
    if (!h3DiscoveryEnabled) return;
    const candidate = h3Application ? h3JobForApplication(jobs, h3Application) : newestH3Job(jobs);
    if (!candidate) return;
    const readyContext = h3GalleryContextForJob(candidate);
    if (h3Application && candidate.h3ApplicationId === h3Application.id) {
      setH3Queue({ label: "H3 video workflow", status: h3Application.status === "confirmed" ? "confirmed" : "awaiting_confirmation", outputReady: Boolean(readyContext) });
      setH3GalleryContext(readyContext);
      return;
    }
    if (!h3Client?.getApplication) return;
    const applicationId = candidate.h3ApplicationId!;
    let active = true;
    void h3Client.getApplication(applicationId).then((application) => {
      if (!active || application.revisionId !== candidate.h3RevisionId) return;
      setH3Application(application);
      setH3DiscoveryEnabled(true);
      setH3Queue({ label: "H3 video workflow", status: application.status === "confirmed" ? "confirmed" : "awaiting_confirmation", outputReady: Boolean(readyContext) });
      setH3GalleryContext(readyContext);
    }).catch(() => undefined);
    return () => { active = false; };
  }, [h3Application, h3Client, h3DiscoveryEnabled, jobs]);

  // Confirmation creates a shared Run asynchronously. Poll the canonical jobs
  // page at App scope so navigation/unmounting H3Workspace cannot lose it.
  useEffect(() => {
    if (h3Application?.status !== "confirmed" || !h3Application.runId) return;
    if (h3GalleryContext?.outputReady) return;
    let active = true;
    let timer: number | undefined;
    let delay = 200;
    let attempts = 0;
    const poll = async () => {
      try {
        const listed = await collectCursorPages((cursor) => coreClient.listJobsPage(cursor));
        if (!active) return;
        const matching = h3JobForApplication(listed, h3Application);
        if (matching) {
          baselineCoreJob(matching);
          setJobs((current) => mergeJobs(current, [matching]));
          setCoreJobMeta((current) => ({ ...current, [matching.id]: coreMetaForJob(matching, 0) }));
          if (isReadyH3VideoJob(matching)) return;
          if (["failed", "cancelled", "quarantined"].includes(matching.status)) return;
        }
      } catch {
        if (active) setDataSources((current) => ({ ...current, "H3 Run": { status: "stale", message: "Video Run status is temporarily unavailable" } }));
      }
      attempts += 1;
      if (!active || attempts >= 15) return;
      delay = Math.min(delay * 2, 2000);
      timer = window.setTimeout(() => void poll(), delay);
    };
    void poll();
    return () => { active = false; if (timer !== undefined) window.clearTimeout(timer); };
  }, [baselineCoreJob, coreClient, h3Application, h3GalleryContext?.outputReady]);

  // Poll active jobs with a single setTimeout chain: the next round is
  // scheduled only after every read of the current round settles (no
  // overlapping requests against a slow API), failures back off
  // exponentially, and the effect restarts only when the set of active job
  // IDs changes rather than on every job/meta update.
  const pollActiveJobKey = jobs
    .filter((job) => ACTIVE_POLL_JOB_STATUSES.has(job.status))
    .map((job) => job.id)
    .sort()
    .join("|");
  const jobPollRef = useRef({ jobs, coreJobMeta, refreshBatch, refreshJob });
  jobPollRef.current = { jobs, coreJobMeta, refreshBatch, refreshJob };
  useEffect(() => {
    if (!pollActiveJobKey) return;
    let stopped = false;
    let timer: number | undefined;
    let delay = JOB_POLL_BASE_DELAY_MS;
    const tick = async () => {
      const { jobs: currentJobs, coreJobMeta: meta, refreshBatch: readBatch, refreshJob: readJob } = jobPollRef.current;
      const activeJobs = currentJobs.filter((job) => ACTIVE_POLL_JOB_STATUSES.has(job.status));
      const coreBatches = new Set(activeJobs.map((job) => meta[job.id]?.batchId).filter((batchId): batchId is string => Boolean(batchId)));
      const results = await Promise.allSettled([
        ...Array.from(coreBatches, (batchId) => readBatch(batchId)),
        ...activeJobs.filter((job) => !meta[job.id]?.batchId).map((job) => readJob(job.id)),
      ]);
      if (stopped) return;
      delay = results.some((result) => result.status === "rejected")
        ? Math.min(delay * 2, JOB_POLL_MAX_DELAY_MS)
        : JOB_POLL_BASE_DELAY_MS;
      timer = window.setTimeout(() => void tick(), delay);
    };
    timer = window.setTimeout(() => void tick(), delay);
    return () => { stopped = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [pollActiveJobKey]);

  const pipelinePollTargets = useMemo(() => {
    const byId = new Map<string, PipelineRun>();
    if (pipelineRun) byId.set(pipelineRun.pipelineRunId, pipelineRun);
    pipelineStartedRuns.forEach((run) => byId.set(run.pipelineRunId, run));
    return Array.from(byId.values()).filter((run) => !["succeeded", "cancelled", "failed", "quarantined"].includes(run.status));
  }, [pipelineRun, pipelineStartedRuns]);

  useEffect(() => {
    if (!pipelinePollTargets.length || !pipelineClient.getRun) return;
    let active = true;
    const timer = window.setInterval(() => {
      pipelinePollTargets.forEach((target) => {
        void pipelineClient.getRun!(target.pipelineRunId).then((next) => {
          if (!active) return;
          baselinePipelineRun(next);
          if (pipelineRunRef.current?.pipelineRunId === next.pipelineRunId) setPipelineRun(next);
          if (pipelineStartedRunIdsRef.current.has(next.pipelineRunId)) rememberPipelineStartedRun(next);
        }).catch(() => undefined);
      });
    }, 1100);
    return () => { active = false; window.clearInterval(timer); };
  }, [baselinePipelineRun, pipelineClient, pipelinePollTargets, rememberPipelineStartedRun]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(undefined), 3600);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const submit = async () => {
    const trimmed = prompt.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    try {
      const job = await client.createJob({
        prompt: trimmed,
        profile,
        seed: seed.trim() ? Number(seed) : null,
      });
      // The stable identity is available only after the create response. Arm
      // it before publishing the job into canonical App state so an immediate
      // response cannot be mistaken for restored history.
      armCoreJob(job);
      setJobs((current) => [job, ...current]);
      setSelectedJobId(job.id);
      setNotice("Added to your generation queue");
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Could not start generation. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async (job: Job) => {
    if (jobActionsInFlight.current.has(job.id)) return;
    jobActionsInFlight.current.add(job.id);
    try {
      const coreMeta = coreJobMeta[job.id];
      const next = imageGenerationJobIds.current.has(job.id) && imageGenerationApiClient?.cancelGeneration
        ? await imageGenerationApiClient.cancelGeneration(job.id)
        : coreMeta?.batchId ? await coreClient.cancelBatchItem(coreMeta.batchId, job.id) : coreMeta?.coreTransport ? await coreClient.cancelJob(job.id) : await client.cancelJob(job.id);
      setJobs((current) => current.map((item) => (item.id === next.id ? mergeJob(item, next) : item)));
      if (next.status === "cancelled") setNotice("Generation cancelled");
      else if (next.cancelRequested && ACTIVE_POLL_JOB_STATUSES.has(next.status)) setNotice("Cancellation requested");
      else setNotice("Generation state updated");
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Unable to cancel this generation");
    } finally {
      jobActionsInFlight.current.delete(job.id);
    }
  };

  const retry = async (job: Job) => {
    if (jobActionsInFlight.current.has(job.id)) return;
    jobActionsInFlight.current.add(job.id);
    try {
      const coreMeta = coreJobMeta[job.id];
      const next = imageGenerationJobIds.current.has(job.id) && imageGenerationApiClient?.retryGeneration
        ? await imageGenerationApiClient.retryGeneration(job.id)
        : coreMeta?.batchId ? await coreClient.retryBatchItem(coreMeta.batchId, job.id) : coreMeta?.coreTransport ? await coreClient.retryJob(job.id) : await client.retryJob(job.id);
      // Core retries keep the same Run identity but are explicit user starts.
      // Re-arm only from this action; polling/reload of a terminal row remains
      // permanently silent.
      retryCoreJob(next);
      setJobs((current) => current.map((item) => (item.id === next.id ? mergeJob(item, next) : item)));
      setNotice("Generation returned to the queue");
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Unable to retry this generation");
    } finally {
      jobActionsInFlight.current.delete(job.id);
    }
  };

  const publishIdentityPack = async (input: Omit<IdentityPack, "id" | "version" | "status" | "createdAt">) => {
    const uploadedAssets = await Promise.all(input.assets.map(async (asset) => {
      if (asset.assetId) return asset;
      if (!asset.file) throw new Error("Reference asset is not uploaded");
      const assetId = await coreClient.uploadAsset(asset.file);
      return { ...asset, assetId };
    }));
    const draft = await coreClient.createIdentityPack({ ...input, assets: uploadedAssets });
    const published = await coreClient.publishIdentityPack(draft.id);
    setIdentityAssets(uploadedAssets);
    setIdentityPack(published);
    try { setLibraryAssets(await collectCursorPages((cursor) => coreClient.listAssetsPage(cursor))); } catch { /* library hydration retries independently */ }
    setNotice(`Published ${published.name} v${published.version}`);
  };

  const uploadLibraryAsset = async (file: File) => {
    try {
      const assetId = await coreClient.uploadAsset(file);
      const updatedAssets = await collectCursorPages((cursor) => coreClient.listAssetsPage(cursor));
      setLibraryAssets(updatedAssets);
      setNotice("Library source uploaded; H3 can bind it by media role");
      return updatedAssets.find((asset) => asset.assetId === assetId);
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Library source could not be uploaded yet.");
      throw error;
    }
  };
  const renameLibraryAsset = async (asset: LibraryAsset, label: string) => {
    if (!coreClient.renameAsset) {
      setNotice("Asset renaming is unavailable on this server.");
      return;
    }
    try {
      const updated = await coreClient.renameAsset(asset.assetId, label);
      setLibraryAssets((current) => current.map((item) => item.assetId === updated.assetId ? updated : item));
      setNotice(`Asset renamed to ${updated.label}`);
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "The asset name could not be saved.");
      throw error;
    }
  };
  const refreshLibraryMedia = useCallback(async (): Promise<boolean> => {
    const [assetsResult, galleryResult] = await Promise.allSettled([
      collectCursorPages((cursor) => coreClient.listAssetsPage(cursor)),
      coreClient.listGallery ? collectCursorPages((cursor) => coreClient.listGallery!(cursor)) : Promise.resolve(undefined),
    ]);
    if (assetsResult.status === "fulfilled") setLibraryAssets(assetsResult.value);
    if (galleryResult.status === "fulfilled" && galleryResult.value !== undefined) setCoreGallery(galleryResult.value);
    if (assetsResult.status === "rejected" || (coreClient.listGallery && galleryResult.status === "rejected")) {
      setNotice("Library refresh is temporarily unavailable.");
      return false;
    }
    return true;
  }, [coreClient]);
  const handleImageTransformCompleted = useCallback(async () => {
    const refreshed = await refreshLibraryMedia();
    setNotice(refreshed ? "Image transform completed" : "Image transform completed, but Library refresh is temporarily unavailable.");
  }, [refreshLibraryMedia]);

  const generateCoreBatch = async (patternIds: string[], seedsForBatch: [number, number]) => {
    if (!identityPack) throw new Error("Identity pack required");
    const profile = coreRenderProfiles.find((item) => item.value === selectedCoreProfile);
    if (!profile || profile.verification !== "verified" || profile.enabled !== true || profile.available === false) throw new Error("Verified profile required");
    if (!identityPack.identityVersionId) throw new Error("A published Identity Pack version is required");
    const resolvedWorkflow = coreClient.resolveWorkflowSelector ? await coreClient.resolveWorkflowSelector(profile.value) : undefined;
    if (resolvedWorkflow && resolvedWorkflow.preflight !== "ready") throw new Error("The selected workflow is not ready");
    const selectedPatterns = patternIds.map((patternId, index) => patterns.find((item) => item.id === patternId) ?? patterns[index % patterns.length]);
    const persistedPatterns = await Promise.all(selectedPatterns.map(async (pattern) => pattern.patternVersionId ? pattern : coreClient.createPattern(pattern)));
    setPatterns((current) => current.map((pattern) => {
      const selectedIndex = selectedPatterns.findIndex((selected) => selected.id === pattern.id);
      return selectedIndex >= 0 ? persistedPatterns[selectedIndex] : pattern;
    }));
    const patternVersionIds = persistedPatterns.map((pattern) => pattern.patternVersionId ?? pattern.id);
    const preview = await coreClient.createComposePreview({ identityVersionId: identityPack.identityVersionId, patternVersionIds, renderProfileId: resolvedWorkflow?.renderProfileId ?? profile.value, seeds: seedsForBatch });
    const batch = await coreClient.createBatch({ composePlanId: preview.composePlanId, identityVersionId: identityPack.identityVersionId, patternVersionIds, seeds: seedsForBatch, profile: profile.value, patternNames: Object.fromEntries(persistedPatterns.map((pattern) => [pattern.patternVersionId ?? pattern.id, pattern.name])) });
    const created = batch.jobs;
    created.forEach((job) => armCoreJob(job));
    setJobs((current) => [...created, ...current]);
    setCoreBatchJobIds(created.map((job) => job.id));
    setCoreJobMeta((current) => {
      const next = { ...current };
      created.forEach((job, index) => {
        const patternIndex = Math.floor(index / seedsForBatch.length);
        const pattern = persistedPatterns[patternIndex] ?? persistedPatterns[index % persistedPatterns.length];
        next[job.id] = { patternId: pattern.id, patternName: pattern.name, seed: job.seed, batchIndex: index, batchId: batch.batchId, batchItemId: batch.itemIds?.[job.id], patternVersionId: pattern.patternVersionId, coreTransport: true };
      });
      return next;
    });
    setNotice("Added a 1 x 3 x 2 preview matrix to the queue");
  };

  const savePattern = async (pattern: PatternDefinition) => {
    try {
      const saved = await coreClient.createPattern(pattern);
      setPatterns((current) => {
        const existing = current.some((item) => item.id === pattern.id);
        return existing ? current.map((item) => item.id === pattern.id ? saved : item) : [...current, saved];
      });
      setPatternEditorDraft(undefined);
      setNotice(`Saved ${saved.name} version ${saved.version}`);
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Pattern could not be saved yet.");
    }
  };

  const openPatternEditor = (job?: Job) => {
    setPatternEditorDraft(job ? {
      ...patterns[0],
      name: `${job.profile.replace(/-/g, " ")} direction`,
      sourceJobId: job.id,
      version: 1,
    } : { ...patterns[0], name: "New semantic direction", sourceJobId: undefined, version: 1 });
    navigateStudio({ view: "advanced", advancedSubtab: "identity" });
  };

  const saveEvaluation = async (jobId: string, patch: Partial<EvaluationInput>) => {
    const sourceJob = jobs.find((job) => job.id === jobId);
    const videoJob = videoJobs.find((job) => job.id === jobId);
    const existing = sourceJob ? evaluationForImage(sourceJob, evaluations) : videoJob ? evaluationForVideo(videoJob, evaluations) : evaluations[jobId];
    const sourceSnapshot = existing?.sourceSnapshot ?? patch.sourceSnapshot ?? resolveEvaluationSourceSnapshot(jobId, sourceJob, videoJob, coreGallery, { workspaceId: projectSession?.workspaceId, projectId: projectSession?.projectId });
    const current = { ...(existing ?? { jobId, decision: "maybe" as EvaluationDecision, notes: "", dimensions: {}, favorite: false, winner: false }), jobId, sourceSnapshot };
    try {
      const candidate = { ...current, ...patch };
      if (!candidate.sourceSnapshot) throw new Error("The selected output has no server-issued source snapshot yet.");
      const saved = await coreClient.saveEvaluation({ ...candidate, sourceSnapshot: candidate.sourceSnapshot, sourceSnapshots: candidate.sourceSnapshots ?? [candidate.sourceSnapshot] });
      setEvaluations((all) => ({ ...all, [jobId]: saved }));
      setNotice("Evaluation saved");
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Evaluation could not be saved yet.");
    }
  };

  const reroll = async (job: Job) => {
    if (job.seed === undefined) {
      setNotice("Seed-only reroll is unavailable because the original seed was not provided.");
      return;
    }
    const nextSeed = job.seed + 1;
    const child = coreJobMeta[job.id]?.coreTransport
      ? await coreClient.rerollJob(job.id, nextSeed)
      : await client.createJob({ prompt: job.prompt, profile: job.profile, seed: nextSeed });
    armCoreJob(child);
    setJobs((current) => [child, ...current]);
    const meta = coreJobMeta[job.id];
    if (meta) {
      setCoreJobMeta((current) => ({ ...current, [child.id]: { ...meta, seed: nextSeed, batchIndex: current[child.id]?.batchIndex ?? meta.batchIndex, parentJobId: job.id, batchId: undefined, batchItemId: undefined, coreTransport: true } }));
    }
    setNotice("Seed-only reroll queued - prompt and profile are unchanged");
  };

  const reloadQueue = async () => {
    let reloadedJobs = jobs;
    let reloadedMeta = coreJobMeta;
    const loadReload = async <T,>(source: string, loader: (() => Promise<T>) | undefined, fallback: T): Promise<{ value: T; ok: boolean }> => {
      if (!loader) {
        setDataSources((current) => ({ ...current, [source]: { status: "error", message: "Source is unavailable" } }));
        return { value: fallback, ok: false };
      }
      try {
        const value = await loader();
        setDataSources((current) => ({ ...current, [source]: { status: "ready" } }));
        return { value, ok: true };
      } catch (error: unknown) {
        setDataSources((current) => ({ ...current, [source]: { status: "stale", message: error instanceof StudioApiError ? error.message : "Refresh failed" } }));
        return { value: fallback, ok: false };
      }
    };
    const reloadJobs = () => collectCursorPages((cursor) => coreClient.listJobsPage(cursor));
    const reloadGallery = coreClient.listGallery
      ? () => collectCursorPages((cursor) => coreClient.listGallery!(cursor))
      : undefined;
    const videoJobsLoader = videoClient?.listJobs ? () => videoClient.listJobs!() : undefined;
    const videoHistoryLoader = videoClient?.listHistory ? () => collectVideoHistory((cursor) => videoClient.listHistory!(cursor)) : undefined;
    const [jobsResult, batchesResult, galleryResult, evaluationsResult, videoJobsResult, videoHistoryResult] = await Promise.all([
      loadReload("jobs", reloadJobs, [] as Job[]),
      loadReload("batches", coreClient.listBatches, [] as Array<{ jobs: Job[]; batchId: string }>),
      loadReload("gallery", reloadGallery, [] as CoreGalleryItem[]),
      loadReload("evaluations", coreClient.listEvaluations, [] as EvaluationInput[]),
      loadReload("video jobs", videoJobsLoader, [] as VideoJob[]),
      loadReload("video history", videoHistoryLoader, [] as VideoJob[]),
    ]);
    const listedJobs = jobsResult.value;
    const listedBatches = batchesResult.value;
    const listedGallery = Array.isArray(galleryResult.value) ? { items: galleryResult.value } : galleryResult.value;
    const listedEvaluations = evaluationsResult.value;
    const reloadedVideoJobs = [...videoJobsResult.value, ...videoHistoryResult.value];
    reloadedVideoJobs.forEach((job) => baselineVideoJob(job));
    if (reloadedVideoJobs.length) setVideoJobs((current) => mergeVideoJobs(current, reloadedVideoJobs));
    if (pipelineRun && pipelineClient.getRun) {
      const requestedPipelineRunId = pipelineRun.pipelineRunId;
      try {
        const refreshedPipelineRun = await pipelineClient.getRun(pipelineRun.pipelineRunId);
        if (pipelineRunRef.current?.pipelineRunId === requestedPipelineRunId) {
          baselinePipelineRun(refreshedPipelineRun);
          setPipelineRun(refreshedPipelineRun);
        }
      } catch (error: unknown) {
        setDataSources((current) => ({ ...current, pipeline: { status: "stale", message: error instanceof StudioApiError ? error.message : "Refresh failed" } }));
      }
    }
    const listedH3Job = h3Application ? h3JobForApplication(listedJobs, h3Application) : newestH3Job(listedJobs);
    if (listedH3Job && h3Client?.getApplication) {
      try {
        const application = await h3Client.getApplication(listedH3Job.h3ApplicationId!);
        if (application.revisionId === listedH3Job.h3RevisionId) {
          const readyContext = h3GalleryContextForJob(listedH3Job);
          setH3Application(application);
          setH3DiscoveryEnabled(true);
          setH3Queue({ label: "H3 video workflow", status: application.status === "confirmed" ? "confirmed" : "awaiting_confirmation", outputReady: Boolean(readyContext) });
          setH3GalleryContext(readyContext);
        }
      } catch (error: unknown) { setDataSources((current) => ({ ...current, "H3 application": { status: "stale", message: error instanceof StudioApiError ? error.message : "Refresh failed" } })); }
    }
    const allSourcesOk = jobsResult.ok && batchesResult.ok && galleryResult.ok && evaluationsResult.ok && videoJobsResult.ok && videoHistoryResult.ok;
    try {
      const batchJobs = listedBatches.flatMap((batch) => batch.jobs.map((job) => ({ ...job, batchId: job.batchId ?? batch.batchId })));
      const listedCoreJobs = [...listedJobs, ...batchJobs];
      if (listedCoreJobs.length) {
        listedCoreJobs.forEach((job) => baselineCoreJob(job));
        const listedVideoJobs = listedCoreJobs.map(videoJobFromCoreJob).filter((job): job is VideoJob => Boolean(job));
        if (listedVideoJobs.length) setVideoJobs((current) => mergeVideoJobs(current, listedVideoJobs));
        reloadedJobs = mergeJobs(jobs, listedCoreJobs);
        reloadedMeta = { ...coreJobMeta, ...Object.fromEntries(listedCoreJobs.map((job, index) => [job.id, coreMetaForJob(job, index)])) };
        setJobs((current) => mergeJobs(current, listedCoreJobs));
        setCoreJobMeta((current) => {
          const next = { ...current };
          listedCoreJobs.forEach((job, index) => { next[job.id] = coreMetaForJob(job, index); });
          return next;
        });
      }
      if (listedGallery.items.length) setCoreGallery(listedGallery.items);
      if (listedEvaluations.length) setEvaluations(indexImageEvaluationAliases(indexVideoEvaluationAliases(Object.fromEntries(listedEvaluations.map((evaluation) => [evaluation.jobId, evaluation])), reloadedVideoJobs), listedCoreJobs));
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Queue data is stale; retry when online.");
    }
    const coreBatches = new Set(reloadedJobs.map((job) => reloadedMeta[job.id]?.batchId).filter((batchId): batchId is string => Boolean(batchId)));
    await Promise.all(Array.from(coreBatches, async (batchId) => {
      try {
        const result = await coreClient.getBatch(batchId);
        result.jobs.forEach((job) => baselineCoreJob(job));
        setJobs((current) => current.map((job) => result.jobs.find((next) => next.id === job.id) ?? job));
      } catch {
        // Keep the batch visible while the next reload retries.
      }
    }));
    await Promise.all(reloadedJobs.filter((job) => !reloadedMeta[job.id]?.batchId).map(async (job) => {
      try {
        const meta = reloadedMeta[job.id];
        const refreshed = meta?.batchId
          ? (await coreClient.getBatch(meta.batchId)).jobs.find((candidate) => candidate.id === job.id)
          : meta?.coreTransport ? await coreClient.getJob(job.id) : await client.getJob(job.id);
        if (!refreshed) return;
        baselineCoreJob(refreshed);
        setJobs((current) => current.map((item) => item.id === refreshed.id ? mergeJob(item, refreshed) : item));
      } catch {
        // Keep stale queue cards visible if one item is temporarily unavailable.
      }
    }));
    // Storyboard generation completes through the shared Run/Asset stores,
    // not through the Create callbacks that normally refresh Library state.
    // Refresh the scoped Asset projection with the queue so a newly completed
    // scene is immediately available as a Library reference and protected
    // Storyboard preview without requiring a full-page reload.
    try { setLibraryAssets(await collectCursorPages((cursor) => coreClient.listAssetsPage(cursor))); } catch {
      // Queue/history remain usable while the independent Library source
      // retries on the next refresh or application hydration.
    }
    setNotice(allSourcesOk ? "Queue refreshed" : "Queue refresh incomplete - some sources are stale");
  };

  // Sequence editing is intentionally local until the server records a new
  // run/status. Keep the callback stable so text edits do not restart the
  // Storyboard poll effect, while completed/queued runs refresh the
  // shared Queue/Gallery projection from the canonical Core endpoints.
  const reloadQueueRef = useRef(reloadQueue);
  reloadQueueRef.current = reloadQueue;
  const handleSequenceChange = useCallback((sequence: SequenceSnapshot, meta: { authority: SequenceChangeAuthority } = { authority: "canonical" }) => {
    if (!acceptActiveSequence(sequence, meta.authority)) return;
    const signature = sequence.items.flatMap((item) => item.runs.map((run) => `${run.runId}:${run.status}`)).sort().join("|");
    if (signature === sequenceRunSignatureRef.current) return;
    sequenceRunSignatureRef.current = signature;
    void reloadQueueRef.current();
  }, [acceptActiveSequence]);
  const handleSequenceRunStarted = useCallback((runId: string) => {
    completionObserverRef.current?.armUserStarted(`run:${runId}`);
  }, []);
  const handleTemplateSaved = useCallback((template: SequenceTemplate) => {
    setLibraryTemplates((current) => [template, ...current.filter((item) => item.id !== template.id)]);
  }, []);
  const instantiateTemplate = useCallback(async (item: LibraryCollectionItem) => {
    if (!resolvedSequenceClient) return;
    const fingerprint = JSON.stringify({ templateId: item.id, title: undefined });
    const previous = templateInstantiateIntentRef.current;
    const key = previous?.fingerprint === fingerprint
      ? previous.key
      : `storyboard-template-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    templateInstantiateIntentRef.current = { fingerprint, key };
    try {
      const next = await resolvedSequenceClient.instantiateTemplate(item.id, { operationIdempotencyKey: key });
      acceptActiveSequence(next);
      setSelectedStoryboardId(next.id);
      setProjectStoryboardOpen(true);
      if (persistNavigation) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: next.id }) ?? "storyboard");
      if (templateInstantiateIntentRef.current?.key === key) templateInstantiateIntentRef.current = undefined;
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Storyboard template could not be opened.");
    }
  }, [acceptActiveSequence, persistNavigation, resolvedSequenceClient]);

  const handleVideoJobChange = useCallback((job: VideoJob | undefined, meta?: VideoJobChangeMeta) => {
    if (!job) return;
    const observation = completionObservationForVideoJob(job);
    if (meta?.origin === "user-start") {
      completionObserverRef.current?.armUserStarted(observation.identity);
    } else if (meta?.origin === "retry") {
      completionObserverRef.current?.retryUserStarted(observation);
    } else {
      completionObserverRef.current?.baseline(observation);
    }
    setVideoJobs((current) => mergeVideoJobs(current, [job]));
    void refreshCreationArtifacts();
  }, [refreshCreationArtifacts]);
  const handlePipelineRunChange = useCallback((run: PipelineRun | undefined, meta?: PipelineRunChangeMeta) => {
    if (!run) {
      setPipelineRun(undefined);
      return;
    }
    if (meta?.origin === "user-start") {
      pipelineUserStartIdRef.current = run.pipelineRunId;
      pipelineStartedRunIdsRef.current.add(run.pipelineRunId);
      armPipelineRun(run);
      rememberPipelineStartedRun(run);
    } else if (meta?.origin === "retry") {
      pipelineUserStartIdRef.current = run.pipelineRunId;
      pipelineStartedRunIdsRef.current.add(run.pipelineRunId);
      completionObserverRef.current?.retryUserStarted(completionObservationForPipelineRun(run));
      rememberPipelineStartedRun(run);
    } else if (meta?.origin === "restore" && pipelineUserStartIdRef.current && pipelineUserStartIdRef.current !== run.pipelineRunId) {
      // A stale restore may still describe a Run already started in this
      // session; keep its background projection fresh without replacing the
      // currently selected user-started Run.
      if (pipelineStartedRunIdsRef.current.has(run.pipelineRunId)) rememberPipelineStartedRun(run);
      return;
    } else {
      baselinePipelineRun(run);
      if (pipelineStartedRunIdsRef.current.has(run.pipelineRunId)) rememberPipelineStartedRun(run);
    }
    setPipelineRun(run);
  }, [armPipelineRun, baselinePipelineRun, rememberPipelineStartedRun]);
  const handleH3RunStarted = useCallback((runId: string) => {
    completionObserverRef.current?.armUserStarted(`run:${runId}`);
  }, []);
  const handleCanvasRunStarted = useCallback((runId: string) => {
    completionObserverRef.current?.armUserStarted(`run:${runId}`);
    // Canvas actions publish only Canvas hydration. Refresh the shared Core
    // projection immediately so the armed Run is observed even when Canvas is
    // the only mounted generation surface.
    void reloadQueueRef.current();
  }, []);

  /** Image generations are canonical Core Runs, so Queue/Gallery/polling use
   * the same projections as every other image job. */
  const imageResultProjectionRefreshes = useRef(new Set<string>());
  const handleImageJobChange = useCallback((job: Job, meta?: ImageJobChangeMeta) => {
    if (meta?.origin !== "poll") armCoreJob(job);
    imageGenerationJobIds.current.add(job.id);
    setJobs((current) => [mergeJob(current.find((item) => item.id === job.id), job), ...current.filter((item) => item.id !== job.id)]);
    setCoreJobMeta((current) => ({ ...current, [job.id]: coreMetaForJob(job, 0) }));
    if (meta?.origin !== "poll") {
      setSelectedJobId(job.id);
      setNotice("Image generation added to the queue");
    } else if (job.status === "succeeded") {
      setNotice((current) => current === "Image generation added to the queue" ? undefined : current);
    }
    if (job.status === "succeeded" && !imageResultProjectionRefreshes.current.has(job.id)) {
      imageResultProjectionRefreshes.current.add(job.id);
      // 次の会話で今の成果物をchecksum付きのAssetとして参照できるようにする。
      void refreshLibraryMedia();
    }
    void refreshCreationArtifacts();
  }, [armCoreJob, refreshCreationArtifacts, refreshLibraryMedia]);

  const openBodyRepair = useCallback((job: Job) => {
    if (!imageGenerationApiClient || !isBodyRepairSourceJob(job)) return;
    setBodyRepairSourceJob(job);
  }, [imageGenerationApiClient]);

  const handleBodyRepairJobCreated = useCallback((job: Job) => {
    handleImageJobChange(job);
    setNotice("Body Repair added to the queue");
  }, [handleImageJobChange]);

  const cancelVideoJob = useCallback(async (job: VideoJob) => {
    if (!videoClient) {
      setNotice("Video generation is unavailable; connect the verified video adapter before cancelling this Run.");
      return;
    }
    try {
      const next = await videoClient.cancelJob(job.id);
      setVideoJobs((current) => mergeVideoJobs(current, [next]));
      setNotice("Video Run cancellation requested");
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "The video Run could not be cancelled.");
    }
  }, [videoClient]);

  const retryVideoJob = useCallback(async (job: VideoJob) => {
    if (!videoClient) {
      setNotice("Video generation is unavailable; connect the verified video adapter before retrying this Run.");
      return;
    }
    try {
      const next = await videoClient.retryJob(job.id);
      // A production retry creates a fresh Video Run identity; a simulation
      // adapter may reuse the same id. Both are explicit user starts, while
      // polling/reload paths never re-arm a terminal identity.
      handleVideoJobChange(next, { origin: "retry" });
      setNotice("Video Run retry requested");
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "The video Run could not be retried.");
    }
  }, [handleVideoJobChange, videoClient]);

  const readyJobs = useMemo(() => jobs.filter((job) => job.status === "succeeded"), [jobs]);
  // History 統合は job ごとに Asset を引くため、配列走査ではなく ID 索引で O(1) にする。
  const libraryAssetById = useMemo(() => new Map(libraryAssets.map((asset) => [asset.assetId, asset])), [libraryAssets]);
  useEffect(() => {
    let active = true;
    if (resolvedPresetClient) void resolvedPresetClient.list().then((page) => { if (active) setLibraryPresets(page.items); }).catch(() => undefined);
    if (resolvedSequenceClient) void resolvedSequenceClient.listTemplates().then((rows) => { if (active) setLibraryTemplates(rows); }).catch(() => undefined);
    return () => { active = false; };
  }, [resolvedPresetClient, resolvedSequenceClient]);
  const activeJobs = jobs.filter((job) => !["succeeded", "cancelled", "failed", "quarantined"].includes(job.status));
  const libraryGenerated = useMemo<GalleryMediaItem[]>(() => [
    ...coreGallery.map((item) => ({
      id: `gallery:${item.id}`,
      outputVersionId: item.outputVersionId,
      parentOutputVersionId: item.parentOutputVersionId,
      assetId: item.assetId,
      checksum: item.checksum ?? item.backingAssetChecksum,
      backingAssetChecksum: item.backingAssetChecksum,
      sourceType: "core" as const,
      title: item.stage ? `Generated · ${item.stage}` : "Generated output",
      eyebrow: item.mediaType === "video" ? "Video" : "Generated",
      status: "Ready",
      stage: item.stage,
      meta: [item.stage, item.width && item.height ? `${item.width} × ${item.height}` : undefined].filter((value): value is string => Boolean(value)),
      mediaType: item.mediaType ?? "picture",
      mimeType: item.mimeType,
      thumbnailUrl: item.thumbnailUrl,
      posterUrl: item.posterUrl,
      contentUrl: item.contentUrl,
      width: item.width,
      height: item.height,
      durationMs: item.durationMs,
      label: item.mediaType === "video" ? "Generated video" : "Generated output",
      createdAt: item.createdAt,
      runId: item.runId,
      favorite: item.favorite || evaluationForImageOutput(item.outputVersionId, item.runId, item.assetId, evaluations)?.decision === "favorite",
      prompt: item.runId ? jobs.find((job) => job.id === item.runId)?.prompt : undefined,
    })),
    ...readyJobs.filter((job) => !coreGallery.some((item) => sameImageHistoryIdentity(item, {
      outputVersionId: job.outputVersionId,
      runId: job.id,
      assetId: job.assetId,
      checksum: libraryAssetById.get(job.assetId ?? "")?.checksum,
    }))).map((job) => ({
      id: job.id,
      outputVersionId: job.outputVersionId,
      assetId: job.assetId,
      checksum: libraryAssetById.get(job.assetId ?? "")?.checksum,
      backingAssetChecksum: libraryAssetById.get(job.assetId ?? "")?.checksum,
      sourceType: "core" as const,
      title: job.prompt,
      eyebrow: job.outputKind === "video" ? "Video" : "Generated",
      status: "Ready",
      stage: "final",
      meta: [...(job.seed === undefined ? [] : [`Seed ${job.seed}`]), job.profile.replace(/-/g, " ")],
      mediaType: job.outputKind === "video" ? "video" as const : "picture" as const,
      mimeType: libraryAssetById.get(job.assetId ?? "")?.mimeType,
      thumbnailUrl: job.output?.thumbnailRoute,
      posterUrl: job.output?.posterRoute,
      contentUrl: job.output?.assetRoute,
      width: job.output?.width,
      height: job.output?.height,
      label: job.outputKind === "video" ? "Generated video" : "Generated output",
      seed: job.seed,
      createdAt: job.createdAt,
      runId: job.id,
      favorite: evaluationForImage(job, evaluations)?.decision === "favorite",
      prompt: job.prompt,
    })),
    ...videoJobs.filter((job) => job.output && !coreGallery.some((item) => item.assetId && item.assetId === job.output?.assetId)).map((job) => ({
      id: `video:${job.id}`,
      assetId: job.output?.assetId,
      outputVersionId: job.output?.outputVersionId,
      checksum: job.output?.checksum,
      sourceType: "video" as const,
      title: job.label,
      eyebrow: "Video",
      status: videoStatusCopy(job.status).label,
      stage: "video",
      meta: [`${job.progress}%`, job.workflow ?? "Video"],
      mediaType: "video" as const,
      mimeType: job.output?.mimeType,
      thumbnailUrl: job.output?.posterRoute,
      posterUrl: job.output?.posterRoute,
      contentUrl: job.output?.assetRoute,
      width: job.output?.width,
      height: job.output?.height,
      durationMs: job.output?.durationMs,
      label: job.output?.label ?? "Generated video",
      createdAt: job.updatedAt || job.createdAt,
    })),
  ], [coreGallery, evaluations, jobs, libraryAssetById, readyJobs, videoJobs]);
  // Create 画面へ渡す History 出力。prompt 入力のたびに App が再描画されても再計算しない。
  const creationHistoryOutputs = useMemo(() => [...videoJobs.filter(job => job.status === "succeeded" && job.output?.assetRoute && !coreGallery.some(item => sameVideoHistoryIdentity(item, job.output))).map(job => ({ ...job.output!, videoPlanId: resolveVideoPlanId({ outputVersionId: job.output?.outputVersionId, runId: job.output?.runId, assetId: job.output?.assetId }, videoJobs), media: "video" as const, status: "succeeded", createdAt: job.createdAt, updatedAt: job.updatedAt })), ...coreGallery.filter(item => item.mediaType !== "audio" && item.assetId && item.contentUrl).map(item => ({ videoPlanId: resolveVideoPlanId(item, videoJobs), media: item.mediaType === "video" ? "video" as const : "image" as const, status: "succeeded", assetId: item.assetId, outputVersionId: item.outputVersionId, runId: item.runId, checksum: item.checksum ?? item.backingAssetChecksum, assetRoute: item.contentUrl, posterRoute: item.thumbnailUrl ?? item.posterUrl, width: item.width, height: item.height, mimeType: item.mimeType, createdAt: item.createdAt, updatedAt: item.createdAt })), ...readyJobs.filter(job => job.output?.assetRoute && (job.outputKind !== "video" ? !coreGallery.some(item => sameImageHistoryIdentity(item, { outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId, checksum: libraryAssetById.get(job.assetId ?? "")?.checksum })) : !coreGallery.some(item => sameVideoHistoryIdentity(item, { outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId })))).map(job => ({ videoPlanId: resolveVideoPlanId({ outputVersionId: job.outputVersionId, runId: job.id, assetId: job.assetId }, videoJobs), media: job.outputKind === "video" ? "video" as const : "image" as const, status: "succeeded", assetId: job.assetId, runId: job.id, outputVersionId: job.outputVersionId, assetRoute: job.output?.assetRoute, posterRoute: job.output?.posterRoute ?? job.output?.thumbnailRoute, checksum: libraryAssetById.get(job.assetId ?? "")?.checksum, width: job.output?.width, height: job.output?.height, createdAt: job.createdAt, updatedAt: job.createdAt }))], [coreGallery, libraryAssetById, readyJobs, videoJobs]);
  const libraryPresetItems = useMemo<LibraryCollectionItem[]>(() => libraryPresets.map((item) => ({ id: item.presetId, label: item.name, description: item.description, meta: [`v${item.revision}`, "Immutable revision"], preset: item })), [libraryPresets]);
  const libraryTemplateItems = useMemo<LibraryCollectionItem[]>(() => libraryTemplates.map((item) => ({ id: item.id, label: item.name, description: item.summary, meta: ["Storyboard template", `${item.items.length} scenes`] })), [libraryTemplates]);
  const canvasMaterials = useMemo<CanvasMaterial[]>(() => {
    const assetsById = new Map(libraryAssets.map((asset) => [asset.assetId, asset]));
    const generated = [
      ...readyJobs.map((job) => {
        const asset = job.assetId ? assetsById.get(job.assetId) : undefined;
        return {
          id: job.id,
          title: job.prompt || job.profile || "Generated output",
          outputVersionId: job.outputVersionId,
          assetId: job.assetId,
          sourceChecksum: asset?.checksum,
          mediaType: job.outputKind === "video" ? "video" as const : job.outputKind === "audio" ? "audio" as const : "picture" as const,
          mimeType: job.outputKind === "video" ? "video/mp4" : "image/png",
          previewUrl: job.output?.assetRoute,
          thumbnailUrl: job.output?.thumbnailRoute,
          createdAt: job.createdAt,
        };
      }),
      ...videoJobs.filter((job) => Boolean(job.output)).map((job) => ({
        id: `video:${job.id}`,
        title: job.label || "Generated video",
        outputVersionId: job.output?.outputVersionId,
        assetId: job.output?.assetId,
        sourceChecksum: job.output?.checksum,
        mediaType: "video" as const,
        mimeType: job.output?.mimeType ?? "video/mp4",
        previewUrl: job.output?.assetRoute,
        thumbnailUrl: job.output?.posterRoute,
        createdAt: job.updatedAt || job.createdAt,
      })),
    ];
    const history = coreGallery.map((item) => {
      const asset = item.assetId ? assetsById.get(item.assetId) : undefined;
      return {
        ...item,
        title: item.stage || "Gallery output",
        sourceChecksum: asset?.checksum,
        previewUrl: item.contentUrl ?? asset?.contentUrl,
        thumbnailUrl: item.thumbnailUrl ?? item.posterUrl ?? asset?.thumbnailUrl ?? asset?.posterUrl,
        mimeType: item.mimeType ?? asset?.mimeType,
        mediaType: item.mediaType ?? asset?.mediaType,
      };
    });
    const storyboard = activeSequence?.items.flatMap((item) => item.runs.flatMap((run) => (run.outputs ?? []).map((output) => {
      const asset = output.assetId ? assetsById.get(output.assetId) : undefined;
      const metadata = output.metadata ?? {};
      const mimeType = typeof metadata.mime_type === "string" ? metadata.mime_type : typeof metadata.mimeType === "string" ? metadata.mimeType : undefined;
      return {
        ...output,
        title: `${activeSequence.title} · ${item.title}`,
        sourceChecksum: asset?.checksum,
        mediaType: item.mediaKind === "video" ? "video" as const : item.mediaKind === "audio" ? "audio" as const : "picture" as const,
        mimeType,
        previewUrl: asset?.contentUrl,
        thumbnailUrl: asset?.thumbnailUrl ?? asset?.posterUrl,
      };
    }))) ?? [];
    const presets = libraryPresets.map((preset) => ({
      presetId: preset.presetId,
      name: preset.name,
      attachments: preset.attachments.flatMap((attachment) => {
        const sourceType = attachment.outputVersionId ? "output_version" as const : attachment.assetId ? "asset" as const : undefined;
        const sourceId = attachment.outputVersionId ?? attachment.assetId;
        return sourceType && sourceId ? [{ sourceType, sourceId, sourceChecksum: attachment.checksum ?? undefined, outputVersionId: attachment.outputVersionId ?? undefined, assetId: attachment.assetId ?? undefined, label: attachment.label ?? undefined }] : [];
      }),
    }));
    const templates = libraryTemplates.map((template) => ({ templateId: template.id, name: template.name, items: template.items.map((item) => ({ title: item.title, referenceBindings: item.referenceBindings, runs: item.runs })) }));
    const projected = projectCanvasMaterials({ assets: libraryAssets, generated, history, storyboard, presets, templates });
    const unique = new Map<string, CanvasMaterial>();
    projected.forEach((material) => unique.set(`${material.origin}:${material.key}`, material));
    return [...unique.values()];
  }, [activeSequence, coreGallery, libraryAssets, libraryPresets, libraryTemplates, readyJobs, videoJobs]);
  const storyboardReferenceOptions = useMemo<StoryboardAssetOption[]>(() => {
    const byAssetId = new Map<string, StoryboardAssetOption>();
    libraryAssets.filter((asset) => asset.state === "ready").forEach((asset) => {
      byAssetId.set(asset.assetId, {
        assetId: asset.assetId,
        label: asset.label,
        checksum: asset.checksum,
        mediaType: asset.mediaType,
        contentUrl: asset.contentUrl,
        thumbnailUrl: asset.thumbnailUrl,
        posterUrl: asset.posterUrl,
      });
    });
    // A current Create output carries both immutable OutputVersion identity
    // and its protected Asset projection. Prefer that typed binding over the
    // asset-only Library row while retaining Library media routes as fallback.
    creationArtifacts.forEach((artifact) => {
      const output = artifact.latestOutput;
      if (!output?.assetId || !output.outputVersionId || !output.checksum) return;
      const existing = byAssetId.get(output.assetId);
      byAssetId.set(output.assetId, {
        ...existing,
        assetId: output.assetId,
        outputVersionId: output.outputVersionId,
        checksum: output.checksum,
        label: `${artifact.label || output.label || "Create output"} · latest output`,
        mediaType: output.media === "video" ? "video" : "picture",
        contentUrl: output.assetRoute ?? existing?.contentUrl,
        thumbnailUrl: output.posterRoute ?? existing?.thumbnailUrl,
        posterUrl: output.posterRoute ?? existing?.posterUrl,
      });
    });
    return [...byAssetId.values()];
  }, [creationArtifacts, libraryAssets]);
  const handlePresetStackChange = useCallback((presetIds: string[]) => {
    markImageDraftIntent();
    setActivePresetIds(Array.from(new Set(presetIds.filter((value) => typeof value === "string" && value.length > 0))));
  }, [markImageDraftIntent]);
  const handleSaveAsPreset = useCallback(async (payload: PresetInput): Promise<PresetRevision> => {
    if (!resolvedPresetClient) throw new Error("Preset persistence is unavailable.");
    const created = await resolvedPresetClient.create(payload);
    setLibraryPresets((current) => [created, ...current.filter((item) => item.presetId !== created.presetId)]);
    setNotice("Current Create settings saved as a generation preset.");
    return created;
  }, [resolvedPresetClient]);
  const handlePresetChanged = useCallback((updated: PresetRevision) => {
    setLibraryPresets((current) => [updated, ...current.filter((item) => item.presetId !== updated.presetId)]);
  }, []);
  const handlePresetDeleted = useCallback((presetId: string) => {
    setLibraryPresets((current) => current.filter((item) => item.presetId !== presetId));
    setActivePresetIds((current) => current.filter((item) => item !== presetId));
  }, []);
  const queueHistoryQueue: QueueHistoryItem[] = [
    // Job.progress is already normalized to a 0–100 percentage by the API
    // adapters. Keep Queue/History consistent with the main queue and avoid a
    // second percentage conversion here.
    ...activeJobs.map((job) => ({ id: job.id, title: job.prompt || job.profile, status: (job.cancelRequested ? "cancelling" : job.status === "running" ? "running" : "queued") as QueueHistoryItem["status"], progress: job.progress, kind: "Image", onCancel: job.cancelRequested ? undefined : () => void cancel(job) })),
    ...queuedVideoJobs.map((job) => ({ id: `video:${job.id}`, title: job.label, status: (job.status === "running" ? "running" : "queued") as QueueHistoryItem["status"], progress: job.progress, kind: "Video", onCancel: () => void cancelVideoJob(job) })),
  ];
  const queueHistoryHistory: QueueHistoryItem[] = [
    ...jobs.filter((job) => ["succeeded", "failed", "cancelled", "quarantined"].includes(job.status)).map((job) => ({ id: job.id, title: job.prompt || job.profile, status: (job.status === "succeeded" ? "succeeded" : job.status === "cancelled" ? "cancelled" : "attention") as QueueHistoryItem["status"], progress: job.status === "succeeded" ? 100 : 0, kind: "Image", detail: imageHistoryDetail(job), referencePatchIdentity: job.generationSnapshot?.referencePatchIdentity, loadReferencePatchIdentity: imageGenerationApiClient?.getGeneration && job.outputKind !== "video" ? async () => (await imageGenerationApiClient.getGeneration!(job.id)).generationSnapshot?.referencePatchIdentity : undefined, onOpen: () => setSelectedJobId(job.id), onRetry: () => void retry(job) })),
    ...videoJobs.filter((job) => !videoJobIsActive(job)).map((job) => ({ id: `video:${job.id}`, title: job.label, status: (job.status === "succeeded" ? "succeeded" : job.status === "cancelled" ? "cancelled" : "attention") as QueueHistoryItem["status"], progress: job.progress, kind: "Video", onRetry: () => void retryVideoJob(job) })),
  ];
  const h3QueueState = assistantPanel?.h3?.queue;
  const activeH3Queue = h3Queue ?? h3QueueState;
  const h3Active = Boolean(activeH3Queue && activeH3Queue.status !== "confirmed");
  const pipelineActive = Boolean(pipelineRun && !["succeeded", "cancelled", "failed", "quarantined"].includes(pipelineRun.status));
  const queueCount = activeJobs.filter(job => job.status !== "draft").length + queuedVideoJobs.length + (h3Active ? 1 : 0) + (pipelineActive ? 1 : 0);
  const activitySummary = useMemo<ProjectActivitySummary>(() => {
    const running = jobs.filter((job) => ["claimed", "running", "output_pending"].includes(job.status)).length
      + videoJobs.filter((job) => ["claimed", "running", "output_pending"].includes(job.status)).length
      + (activeH3Queue?.status === "planning" ? 1 : 0)
      + (pipelineRun?.status === "running" ? 1 : 0);
    const queued = jobs.filter((job) => job.status === "queued").length
      + videoJobs.filter((job) => job.status === "queued").length
      + (pipelineRun?.status === "queued" ? 1 : 0);
    const attention = jobs.filter((job) => ["failed", "quarantined"].includes(job.status)).length
      + videoJobs.filter((job) => ["failed", "quarantined"].includes(job.status)).length
      + (activeH3Queue?.status === "awaiting_confirmation" ? 1 : 0)
      + (pipelineRun && ["failed", "quarantined"].includes(pipelineRun.status) ? 1 : 0);
    const timestamps = [...jobs.map((job) => job.createdAt), ...videoJobs.map((job) => job.updatedAt || job.createdAt)].filter((value): value is string => Boolean(value)).sort();
    return { running, queued, attention, latest: timestamps.at(-1) };
  }, [activeH3Queue?.status, jobs, pipelineRun, videoJobs]);
  const h3Assets = useMemo<IdentityAssetInput[]>(() => {
    const fromLibrary: IdentityAssetInput[] = libraryAssets.filter((asset) => asset.state === "ready").map((asset) => ({ label: asset.label, role: "detail", weight: 1, approved: true, traits: [], assetId: asset.assetId, mediaType: asset.mediaType, mimeType: asset.mimeType, durationMs: asset.durationMs, checksum: asset.checksum }));
    const byId = new Map<string, IdentityAssetInput>();
    [...fromLibrary, ...identityAssets].forEach((asset) => { if (asset.assetId && !byId.has(asset.assetId)) byId.set(asset.assetId, asset); });
    return Array.from(byId.values());
  }, [identityAssets, libraryAssets]);
  const pipelinePatterns = useMemo<PipelineLibraryItem[]>(() => {
    // Simulation fixtures are selected by the explicit runtime host.  An
    // empty array is meaningful (it keeps the simulation surface unavailable),
    // hence the deliberate undefined check rather than a truthiness fallback.
    if (simulationAllowed && pipelineSimulationPatterns !== undefined) return [...pipelineSimulationPatterns];
    return patterns.flatMap((item) => {
      if (!item.patternVersionId || !item.versionChecksum) return [];
      return [{ id: item.patternVersionId, label: item.name, detail: item.composition, checksum: item.versionChecksum }];
    });
  }, [patterns, pipelineSimulationPatterns, simulationAllowed]);
  const pipelineIdentities = useMemo<PipelineLibraryItem[]>(() => {
    if (simulationAllowed && pipelineSimulationIdentities !== undefined) return [...pipelineSimulationIdentities];
    if (!identityPack?.identityVersionId || !identityPack.versionChecksum) return [];
    return [{ id: identityPack.identityVersionId, label: identityPack.name, detail: identityPack.status === "published" ? "Published identity" : "Draft identity", checksum: identityPack.versionChecksum }];
  }, [identityPack, pipelineSimulationIdentities, simulationAllowed]);
  const pipelineCompositionSources = useMemo<PipelineCompositionSourceItem[]>(() => {
    const rows: PipelineCompositionSourceItem[] = [];
    libraryAssets.forEach((asset) => {
      if (asset.state !== "ready" || asset.mediaType !== "picture") return;
      rows.push({
        id: asset.assetId,
        label: `${asset.label} · Asset`,
        sourceType: "asset",
        detail: "Scoped image Asset",
      });
    });
    jobs.forEach((job) => {
      if (job.status !== "succeeded" || job.outputKind !== "image" || !job.outputVersionId) return;
      rows.push({
        id: job.outputVersionId,
        label: `${job.profile || "Generated image"} · Output`,
        sourceType: "output_version",
        detail: "Immutable OutputVersion",
      });
    });
    pipelinePatterns.forEach((pattern) => rows.push({
      id: pattern.id,
      label: `${pattern.label} · Pattern`,
      sourceType: "pattern_version",
      detail: pattern.detail,
    }));
    return Array.from(new Map(rows.map((item) => [`${item.sourceType}:${item.id}`, item])).values());
  }, [jobs, libraryAssets, pipelinePatterns]);
  const transferSources = useMemo<HandoffSource[]>(() => libraryAssets.filter((asset) => asset.state === "ready" && Boolean(asset.checksum)).map((asset) => ({ sourceType: "asset", sourceId: asset.assetId, checksum: asset.checksum, label: asset.label, kind: asset.mediaType === "picture" ? "image" : asset.mediaType, mediaType: asset.mimeType })), [libraryAssets]);
  const caseSources = useMemo<CaseSourceRef[]>(() => transferSources.map((source) => ({ sourceType: source.sourceType, sourceId: source.sourceId, checksum: source.checksum, label: source.label, role: source.role, mediaType: source.mediaType })), [transferSources]);
  const handleHandoffReceipt = useCallback((receipt?: HandoffReceipt, imported?: HandoffImportRecord) => {
    if (receipt?.receiptId.startsWith("hrec_")) { setHandoffReceiptHint(receipt.receiptId); writeOpaqueHint("generation-studio:handoff:receipt", receipt.receiptId, "hrec_"); }
    if (imported?.importId.startsWith("imp_")) { setHandoffImportHint(imported.importId); writeOpaqueHint("generation-studio:handoff:import", imported.importId, "imp_"); }
    if (!receipt && !imported) {
      setHandoffReceiptHint(undefined); setHandoffImportHint(undefined);
      clearHint("generation-studio:handoff:receipt"); clearHint("generation-studio:handoff:import");
    }
  }, []);
  const handleCaseReceipt = useCallback((receipt?: CaseReceipt, imported?: ImportedCaseRecord) => {
    if (receipt?.receiptId.startsWith("crec_")) { setCaseReceiptHint(receipt.receiptId); writeOpaqueHint("generation-studio:case:receipt", receipt.receiptId, "crec_"); }
    const importId = imported?.importId ?? receipt?.importedRecordIds[0];
    if (importId?.startsWith("cimp_")) { setCaseImportHint(importId); writeOpaqueHint("generation-studio:case:import", importId, "cimp_"); }
    if (!receipt && !imported) {
      setCaseReceiptHint(undefined); setCaseImportHint(undefined);
      clearHint("generation-studio:case:receipt"); clearHint("generation-studio:case:import");
    }
  }, []);
  const handleAssistantStateChange = useCallback((panel: AssistantPanelState | undefined) => {
    if (!panel) {
      // Every contextual source owns its cleanup.  LLMWorkspace suppresses
      // generic emissions while H3 is active, so clearing here cannot erase a
      // newer H3 state and prevents stale H3 actions after a tab change.
      setAssistantPanel(undefined);
      return;
    }
    setAssistantPanel(panel);
    if (!panel.h3) return;
    const incomingApplication = panel.h3.application;
    if (incomingApplication) {
      if (h3ApplicationRef.current?.id !== incomingApplication.id) setH3GalleryContext(undefined);
      setH3Application(incomingApplication);
      setH3DiscoveryEnabled(true);
      if (panel.h3.queue) setH3Queue(panel.h3.queue);
      if (incomingApplication.status === "confirmed") void refreshCreationArtifacts();
      return;
    }
    const previousWorkspaceApplication = assistantPanelRef.current?.h3?.application;
    if (panel.h3.queue?.status === "planning" || previousWorkspaceApplication) {
      setH3Application(undefined);
      setH3GalleryContext(undefined);
      setH3DiscoveryEnabled(false);
      setH3Queue(panel.h3.queue);
    } else if (panel.h3.queue) {
      setH3Queue(panel.h3.queue);
    }
  }, [refreshCreationArtifacts]);
  const handleAssistantArtifactChange = useCallback((artifactId: string | undefined, media?: "image" | "video" | "h3") => {
    // Project Create owns the selected creation artifact identity. Child cleanup
    // includes its media; an explicit user clear omits media and must release it.
    if (!artifactId && media && /^(pdr|vpl)_/.test(assistantArtifactIdRef.current ?? "") && creationArtifactsRef.current.some((item) => item.id === assistantArtifactIdRef.current)) return;
    if (!artifactId && media && assistantArtifactMediaRef.current && assistantArtifactMediaRef.current !== media) return;
    // A VideoPlan is a generation execution projection. Keep the selected
    // Project document or immutable History view so generation does not
    // replace the editor identity and invalidate its own in-flight queue.
    if (media === "video" && artifactId?.startsWith("vpl_") && /^(pdr|vpl)_/.test(assistantArtifactIdRef.current ?? "") && creationArtifactsRef.current.some((item) => item.id === assistantArtifactIdRef.current)) return;
    assistantArtifactIdRef.current = artifactId;
    const selectedArtifact = artifactId ? creationArtifactsRef.current.find((item) => item.id === artifactId) : undefined;
    bodyRepairActiveSelectionRef.current = {
      artifactId,
      runId: selectedArtifact?.latestOutput?.runId,
      outputVersionId: selectedArtifact?.latestOutput?.outputVersionId,
    };
    setAssistantArtifactId(artifactId);
    setAssistantArtifactMedia(media);
    if (!artifactId || assistantArtifactRef.current?.artifactId !== artifactId) setAssistantArtifact(undefined);
  }, []);
  const handleMetadataRestoreConsumed = useCallback(() => {
    const pending = pendingImageSnapshotRestoreRef.current;
    if (pending) invalidatedMetadataRestoreRef.current.add(pending.metadata);
    pendingImageSnapshotRestoreRef.current = undefined;
    setPendingMetadataRestore(undefined);
  }, []);
  const handleMetadataRestoreApplied = useCallback((outcome: ImageMetadataRestoreOutcome) => {
    const pending = pendingImageSnapshotRestoreRef.current;
    if (!pending || !outcome.applied || pending.metadata !== outcome.payload) return;
    invalidatedMetadataRestoreRef.current.delete(outcome.payload);
    pendingImageSnapshotRestoreRef.current = undefined;
    if (outcome.artifactId && outcome.revisionId && outcome.revisionChecksum) {
      restoredAssistantHydrationRef.current = {
        artifactId: outcome.artifactId,
        revisionId: outcome.revisionId,
        revisionChecksum: outcome.revisionChecksum,
      };
    }
    if (pending.prompt !== undefined) setPrompt(pending.prompt);
    if (pending.activePresetIds) setActivePresetIds(pending.activePresetIds);
  }, []);
  const metadataRestoreIsCurrent = useCallback((payload: Record<string, unknown>) => {
    if (invalidatedMetadataRestoreRef.current.has(payload)) return false;
    const pending = pendingImageSnapshotRestoreRef.current;
    return !pending || (pending.metadata === payload && pending.draftIntent === imageDraftIntentRef.current);
  }, []);
  const handleAssistantArtifactHydrated = useCallback((next: AssistantArtifact, options?: { preservePrompt?: boolean }) => {
    if (assistantArtifactIdRef.current && assistantArtifactIdRef.current !== next.artifactId) return;
    const current = assistantArtifactRef.current;
    if (current && current.artifactId === next.artifactId && next.currentRevision.revision < current.currentRevision.revision) return;
    const pendingRestore = pendingImageSnapshotRestoreRef.current;
    const pendingRestoreExact = Boolean(
      pendingRestore?.artifactId === next.artifactId
        && (!pendingRestore.revisionId || pendingRestore.revisionId === next.currentRevisionId)
        && (!pendingRestore.revisionChecksum || pendingRestore.revisionChecksum === next.currentRevisionChecksum),
    );
    if (pendingRestore?.artifactId === next.artifactId && !pendingRestoreExact) handleMetadataRestoreConsumed();
    const committedRestore = restoredAssistantHydrationRef.current;
    const committedRestoreExact = Boolean(
      committedRestore?.artifactId === next.artifactId
        && committedRestore.revisionId === next.currentRevisionId
        && committedRestore.revisionChecksum === next.currentRevisionChecksum,
    );
    if (committedRestore?.artifactId === next.artifactId && !committedRestoreExact) restoredAssistantHydrationRef.current = undefined;
    const preservePrompt = Boolean(options?.preservePrompt || pendingRestoreExact || committedRestoreExact);
    if (committedRestoreExact) restoredAssistantHydrationRef.current = undefined;
    setAssistantArtifact(next);
    assistantArtifactIdRef.current = next.artifactId;
    setAssistantArtifactId(next.artifactId);
    setAssistantArtifactMedia(next.media);
    if (next.artifactId.startsWith("vpl_")) {
      // Legacy VideoPlans may be addressable through the Assistant endpoint,
      // but VideoPlan remains the immutable owner of its workflow settings and
      // typed asset bindings. An Assistant projection with empty references or
      // settings must not erase those values from the History Creation view.
      return;
    }
    const canonical = next.currentRevision.canonicalPrompt;
    if ((next.media === "image" || next.media === "video") && canonical && typeof canonical === "object") {
      const row = canonical as Record<string, unknown>;
      const nextPrompt = next.media === "image" ? row.positive : row.scene;
      if (!preservePrompt && typeof nextPrompt === "string" && nextPrompt.trim()) setPrompt(nextPrompt);
    }
    // Assistant適用後もCreationとComposerは同じ正規revisionを使用する。
    if (!preservePrompt && (next.media === "image" || next.media === "video")) {
      const row = next.currentRevision.canonicalPrompt as Record<string, unknown>;
      setCreationArtifacts(items => items.map(item => item.id === next.artifactId && item.revision <= next.currentRevision.revision ? {
        ...item, revisionId: next.currentRevisionId, revisionChecksum: next.currentRevisionChecksum, revision: next.currentRevision.revision,
        prompt: typeof (next.media === "image" ? row.positive : row.scene) === "string" ? (next.media === "image" ? row.positive : row.scene) as string : item.prompt,
        negative: typeof row.negative === "string" ? row.negative : item.negative,
        references: next.references, settings: next.settings,
      } : item));
    }
    // The media workspace hydrates its own visible Prompt pair from the
    // artifact.  Do not push this server read through the legacy shared
    // `setPrompt` invalidation path, which would clear the durable draft that
    // produced the artifact.
  }, [handleMetadataRestoreConsumed]);
  useEffect(() => {
    if (!assistantEditingApiClient || !assistantArtifactId) return;
    let active = true;
    const requestedArtifactId = assistantArtifactId;
    const promptAtRequest = promptRef.current;
    const draftIntentAtRequest = imageDraftIntentRef.current;
    void assistantEditingApiClient.getArtifact(requestedArtifactId).then((next) => {
      if (!active) return;
      handleAssistantArtifactHydrated(next, {
        preservePrompt: assistantArtifactIdRef.current !== requestedArtifactId || promptRef.current !== promptAtRequest
          || (next.media === "image" && imageDraftIntentRef.current !== draftIntentAtRequest),
      });
    }).catch(() => undefined);
    return () => { active = false; };
  }, [assistantArtifactId, assistantEditingApiClient, handleAssistantArtifactHydrated]);
  const activeCreationArtifact = useMemo(() => creationArtifacts.find((item) => item.id === assistantArtifactId), [assistantArtifactId, creationArtifacts]);
  const activeCreationOutput = activeCreationArtifact?.latestOutput;
  bodyRepairActiveSelectionRef.current = {
    artifactId: activeCreationArtifact?.id,
    runId: activeCreationOutput?.runId,
    outputVersionId: activeCreationOutput?.outputVersionId,
  };
  useEffect(() => {
    let active = true;
    const runId = activeCreationOutput?.runId;
    const outputVersionId = activeCreationOutput?.outputVersionId;
    if (!activeCreationArtifact) {
      setBodyRepairSourceResolution({ status: "idle" });
      return () => { active = false; };
    }
    if (activeCreationArtifact.media !== "image") {
      setBodyRepairSourceResolution({ runId, outputVersionId, status: "unavailable", reason: "Body Repair is only available for image outputs." });
      return () => { active = false; };
    }
    if (!activeCreationOutput) {
      setBodyRepairSourceResolution({ status: "unavailable", reason: "A successful image output is required before Body Repair can open." });
      return () => { active = false; };
    }
    if (activeCreationOutput.media !== "image") {
      setBodyRepairSourceResolution({ runId, outputVersionId, status: "unavailable", reason: "Body Repair is only available for image outputs." });
      return () => { active = false; };
    }
    if (!outputVersionId) {
      setBodyRepairSourceResolution({ runId, status: "unavailable", reason: "This output has no immutable output version; Body Repair is unavailable." });
      return () => { active = false; };
    }
    if (!runId) {
      setBodyRepairSourceResolution({ outputVersionId, status: "unavailable", reason: "This output has no canonical Run; Body Repair is unavailable." });
      return () => { active = false; };
    }
    if (!coreJobsHydrated) {
      setBodyRepairSourceResolution({ runId, outputVersionId, status: "resolving", reason: "Checking the canonical Run before Body Repair can open." });
      return () => { active = false; };
    }
    const projected = jobs.find((job) => job.id === runId);
    if (projected) {
      setBodyRepairSourceResolution({ runId, outputVersionId, status: "resolved", jobId: projected.id });
      return () => { active = false; };
    }
    if (!imageGenerationApiClient?.getGeneration) {
      setBodyRepairSourceResolution({ runId, outputVersionId, status: "unavailable", reason: "Body Repair is unavailable until the image-generation adapter is connected." });
      return () => { active = false; };
    }
    setBodyRepairSourceResolution({ runId, outputVersionId, status: "resolving", reason: "Resolving the canonical Run before Body Repair can open." });
    void resolveBodyRepairJob(runId).then((job) => {
      if (!active) return;
      setBodyRepairSourceResolution(job
        ? { runId, outputVersionId, status: "resolved", jobId: job.id }
        : { runId, outputVersionId, status: "unavailable", reason: "The canonical Run could not be resolved; refresh the image output before using Body Repair." });
    });
    return () => { active = false; };
  }, [activeCreationArtifact, activeCreationOutput, activeCreationOutput?.media, activeCreationOutput?.outputVersionId, activeCreationOutput?.runId, coreJobsHydrated, imageGenerationApiClient, jobs, resolveBodyRepairJob]);
  const bodyRepairStageJob = bodyRepairSourceResolution.status === "resolved"
    && bodyRepairSourceResolution.jobId
    && bodyRepairSourceResolution.runId === activeCreationOutput?.runId
    && bodyRepairSourceResolution.outputVersionId === activeCreationOutput?.outputVersionId
    ? jobs.find((job) => job.id === bodyRepairSourceResolution.jobId)
    : undefined;
  const bodyRepairImageSurface = createSubtab === "compose" && createSurface === "image-generate";
  const bodyRepairAvailable = bodyRepairImageSurface && Boolean(imageGenerationApiClient
    && activeCreationOutput?.outputVersionId
    && bodyRepairStageJob
    && isBodyRepairSourceJob(bodyRepairStageJob)
    && bodyRepairStageJob.outputVersionId === activeCreationOutput.outputVersionId);
  const bodyRepairReason = !bodyRepairImageSurface
    ? "Body Repair is only available for image outputs."
    : !activeCreationArtifact
    ? "Select an image creation with a successful output to use Body Repair."
    : activeCreationArtifact.media !== "image"
      ? "Body Repair is only available for image outputs."
      : !activeCreationOutput
        ? "A successful image output is required before Body Repair can open."
          : activeCreationOutput.media !== "image"
            ? "Body Repair is only available for image outputs."
          : !activeCreationOutput.outputVersionId
            ? "This output has no immutable output version; Body Repair is unavailable."
            : !activeCreationOutput.runId
              ? "This output has no canonical Run; Body Repair is unavailable."
              : !imageGenerationApiClient
                ? "Body Repair is unavailable until the image-generation adapter is connected."
            : bodyRepairStageJob
              ? bodyRepairSourceJobReason(bodyRepairStageJob, activeCreationOutput.outputVersionId) || undefined
              : bodyRepairSourceResolution.reason ?? "Resolving the canonical Run before Body Repair can open.";
  const openBodyRepairFromCreationOutput = useCallback(async () => {
    const requestedSelection = { ...bodyRepairActiveSelectionRef.current };
    const { artifactId, runId, outputVersionId } = requestedSelection;
    if (createSubtab !== "compose" || createSurface !== "image-generate") {
      setNotice("Body Repair is only available for image outputs.");
      return;
    }
    if (!imageGenerationApiClient) {
      setNotice("Body Repair is unavailable until the image-generation adapter is connected.");
      return;
    }
    if (!artifactId || !runId || !outputVersionId) {
      setNotice("Body Repair requires a canonical generated Run and immutable output version.");
      return;
    }
    const job = await resolveBodyRepairJob(runId);
    const currentSelection = bodyRepairActiveSelectionRef.current;
    if (
      currentSelection.artifactId !== artifactId
      || currentSelection.runId !== runId
      || currentSelection.outputVersionId !== outputVersionId
    ) return;
    if (!job || !isBodyRepairSourceJob(job) || job.outputVersionId !== outputVersionId) {
      setNotice(bodyRepairSourceJobReason(job, outputVersionId) || "The canonical Run output version does not match the selected output.");
      return;
    }
    openBodyRepair(job);
  }, [createSubtab, createSurface, imageGenerationApiClient, openBodyRepair, resolveBodyRepairJob]);
  const artifactOperationKey = useCallback((prefix: string) => {
    const random = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function" ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    return `${prefix}-${random}`;
  }, []);
  useEffect(() => {
    if (!creationArtifactsApiClient) return;
    let active = true;
    const requestedSelection = assistantArtifactIdRef.current;
    const requestedPrompt = promptRef.current;
    const requestedContext = creationHydrationContextRef.current;
    const requestedNavigation = navigationIntentRef.current;
    const requestedDraftIntent = imageDraftIntentRef.current;
    setCreationArtifactsBusy(true);
    if (requestedSelection?.startsWith("pdr_") && typeof creationArtifactsApiClient.get === "function") {
      void creationArtifactsApiClient.get(requestedSelection).then((artifact) => {
        if (!active || artifact.id !== requestedSelection || assistantArtifactIdRef.current !== requestedSelection) return;
        const incoming = [artifact, ...creationArtifactsRef.current.filter((item) => item.id !== artifact.id)];
        const reconciled = retainSelectedCreationArtifact(creationArtifactsRef.current, incoming, requestedSelection);
        creationArtifactsRef.current = reconciled;
        setCreationArtifacts(reconciled);
        if (imageDraftIntentRef.current !== requestedDraftIntent || navigationIntentRef.current !== requestedNavigation || creationHydrationContextRef.current !== requestedContext || !requestedContext.startsWith("create|") || requestedContext.split("|")[2] === "video-director" || (requestedContext.split("|")[1] === "video" && requestedContext.split("|")[3] === "previs")) return;
        const selected = reconciled.find((item) => item.id === requestedSelection);
        if (!selected) return;
        setAssistantArtifactMedia(selected.media);
        if (selected.media === "image") setActivePresetIds(savedImagePresetIds(selected));
        if (promptRef.current === requestedPrompt && selected.prompt !== undefined) setPrompt(selected.prompt);
        navigateStudioRef.current({ view: "create", createSubtab: selected.media === "video" ? "video" : "compose", createSurface: selected.media === "video" ? "video-generate" : "image-generate", videoSubtab: selected.media === "video" ? "general" : undefined, creationArtifactId: selected.id });
      }).catch(() => undefined);
    }
    void creationArtifactsApiClient.list().then(async (items) => {
      if (!active) return;
      const selectedBefore = requestedSelection ? creationArtifactsRef.current.find((item) => item.id === requestedSelection) : undefined;
      const reconciledItems = retainSelectedCreationArtifact(creationArtifactsRef.current, items, assistantArtifactIdRef.current);
      const selectedAfter = requestedSelection ? reconciledItems.find((item) => item.id === requestedSelection) : undefined;
      const promptToRestore = newerSelectedCreationPrompt(selectedBefore, selectedAfter, promptRef.current);
      creationArtifactsRef.current = reconciledItems;
      setCreationArtifacts(current => retainSelectedCreationArtifact(current, items, assistantArtifactIdRef.current));
      setCreationArtifactsError(undefined);
      // A list response may arrive after an explicit selection, popstate, or
      // navigation.  Populate the switcher, but never let the initial server
      // hydration undo that newer user intent or force the app back to Create.
      if (
        // 一覧の応答前にユーザーが画像下書きを編集していたら、その編集を優先して
        // 自動選択・遷移・prompt 復元をしない（一覧 API は数十秒以上かかることがある）。
        imageDraftIntentRef.current !== requestedDraftIntent
        || assistantArtifactIdRef.current !== requestedSelection
        || navigationIntentRef.current !== requestedNavigation
        || creationHydrationContextRef.current !== requestedContext
        || !requestedContext.startsWith("create|")
        || requestedContext.split("|")[2] === "video-director"
        // PrevisのURLは制作sessionが所有し、既存作品の復元で遷移を上書きしない。
        || (requestedContext.split("|")[1] === "video" && requestedContext.split("|")[3] === "previs")
      ) return;
      let selected = requestedSelection ? reconciledItems.find((item) => item.id === requestedSelection) : undefined;
      if (!selected && requestedSelection?.startsWith("vpl_") && videoClient) {
        // 旧unbound planはProject一覧に無くてもURLから正本を復元する。
        // 一覧の先頭documentへ黙って切り替えない。
        const plan = await videoClient.getPlan(requestedSelection);
        if (!active || assistantArtifactIdRef.current !== requestedSelection || navigationIntentRef.current !== requestedNavigation || creationHydrationContextRef.current !== requestedContext) return;
        if (plan.id !== requestedSelection) throw new Error("Saved video plan identity changed.");
        const restored = immutableVideoCreation(plan);
        selected = restored;
        creationArtifactsRef.current = [restored, ...creationArtifactsRef.current.filter(item => item.id !== restored.id)];
        setCreationArtifacts(current => [restored, ...current.filter(item => item.id !== restored.id)]);
      } else if (!selected && !requestedSelection) {
        const media = requestedContext.split("|")[1] === "video" ? "video" : "image";
        selected = reconciledItems.find((item) => item.media === media);
      }
      if (selected) {
        assistantArtifactIdRef.current = selected.id;
        setAssistantArtifactId(selected.id);
        setAssistantArtifactMedia(selected.media);
        if (selected.media === "image") setActivePresetIds(savedImagePresetIds(selected));
        const initialPrompt = promptToRestore ?? (!selectedBefore && selected.prompt !== undefined && promptRef.current === requestedPrompt ? selected.prompt : undefined);
        if (initialPrompt !== undefined) setPrompt(initialPrompt);
        // Reopen the server-selected document on its media surface after a
        // browser/app restart; never leave a Video document mounted beneath
        // the default Image route while only its identity is hydrated.
        navigateStudioRef.current({
          view: "create",
          createSubtab: selected.media === "video" ? "video" : "compose",
          createSurface: selected.media === "video" ? "video-generate" : "image-generate",
          videoSubtab: selected.media === "video" ? "general" : undefined,
          creationArtifactId: selected.id,
        });
      }
    }).catch(() => { if (active) setCreationArtifactsError("Creation documents are unavailable; retry when the Project is online."); }).finally(() => { if (active) setCreationArtifactsBusy(false); });
    return () => { active = false; };
  // The list is a Project hydration boundary; selection changes are handled by
  // the explicit switcher callback and must not trigger a refetch loop.
  }, [assistantEditingApiClient, creationArtifactsApiClient, handleAssistantArtifactHydrated, videoClient]);
  const videoHistoryLoadEpoch = useRef(0);
  const historySettingsLoadEpoch = useRef(0);
  const [videoHistoryLoading, setVideoHistoryLoading] = useState(false);
  useEffect(() => {
    videoHistoryLoadEpoch.current += 1;
    setVideoHistoryLoading(false);
  }, [view, createSurface, assistantArtifactId]);
  const selectCreationArtifactNow = useCallback((artifact: CreationArtifact, snapshot?: ImageGenerationSnapshot, historyEpoch?: number, saveTransition?: { previous: CreationArtifact }) => {
    const newerAssistantRevision = Boolean(
      snapshot
        && assistantArtifactRef.current?.artifactId === artifact.id
        && (
          assistantArtifactRef.current.currentRevision.revision > artifact.revision
          || (
            assistantArtifactRef.current.currentRevision.revision === artifact.revision
            && assistantArtifactRef.current.currentRevisionChecksum !== artifact.revisionChecksum
          )
        ),
    );
    const sameProductionSurface = view === "create" && assistantArtifactIdRef.current === artifact.id && createSurface === (artifact.media === "video" ? "video-generate" : "image-generate");
    historySettingsLoadEpoch.current = historyEpoch ?? historySettingsLoadEpoch.current + 1;
    videoHistoryLoadEpoch.current += 1;
    setVideoHistoryLoading(false);
    const restoreEpoch = creationArtifactRestoreEpochRef.current + 1;
    creationArtifactRestoreEpochRef.current = restoreEpoch;
    if (saveTransition?.previous.media === artifact.media) {
      setCreationArtifactSaveTransitionReceipt({
        artifactId: artifact.id,
        previousRevisionId: saveTransition.previous.revisionId,
        previousRevisionChecksum: saveTransition.previous.revisionChecksum,
        nextRevisionId: artifact.revisionId,
        nextRevisionChecksum: artifact.revisionChecksum,
        expectedRestoreEpoch: restoreEpoch,
        expectedRestoreKey: `${artifact.id}:${artifact.revisionId}:${artifact.revisionChecksum}:${restoreEpoch}`,
      });
    } else {
      setCreationArtifactSaveTransitionReceipt(undefined);
    }
    setCreationArtifactRestoreEpoch(restoreEpoch);
    // Child workspace cleanup may report an empty Assistant selection before
    // React commits the Project list update below. Keep the owner ref in step
    // synchronously so that cleanup cannot clear a just-selected pdr_/vpl_
    // projection during History restoration or media-surface navigation.
    if (!creationArtifactsRef.current.some(item => item.id === artifact.id)) {
      creationArtifactsRef.current = [artifact, ...creationArtifactsRef.current];
    }
    setCreationArtifacts(current => current.some(item => item.id === artifact.id) ? current : [artifact, ...current]);
    assistantArtifactIdRef.current = artifact.id;
    bodyRepairActiveSelectionRef.current = {
      artifactId: artifact.id,
      runId: artifact.latestOutput?.runId,
      outputVersionId: artifact.latestOutput?.outputVersionId,
    };
    setAssistantArtifactId(artifact.id);
    setAssistantArtifactMedia(artifact.media);
    if (!sameProductionSurface && !newerAssistantRevision) setAssistantArtifact(undefined);
    if (snapshot) {
      const restore = imageSnapshotRestoreProjection(snapshot);
      if (newerAssistantRevision) {
        handleMetadataRestoreConsumed();
      } else {
        restoredAssistantHydrationRef.current = undefined;
        pendingImageSnapshotRestoreRef.current = {
          ...restore,
          draftIntent: imageDraftIntentRef.current,
          artifactId: artifact.id,
          revisionId: artifact.revisionId,
          revisionChecksum: artifact.revisionChecksum,
        };
        setPendingMetadataRestore(restore.metadata);
      }
    } else {
      pendingImageSnapshotRestoreRef.current = undefined;
      restoredAssistantHydrationRef.current = undefined;
      if (artifact.media === "image") setActivePresetIds(savedImagePresetIds(artifact));
      setPrompt(artifact.prompt ?? "");
      setPendingMetadataRestore(undefined);
    }
    setCreationArtifactsError(undefined);
    // 同じ作品の成果物を選び直しても、開いている継続会話を閉じない。
    if (sameProductionSurface) return;
    navigateStudio({
      view: "create",
      createSubtab: artifact.media === "video" ? "video" : "compose",
      createSurface: artifact.media === "video" ? "video-generate" : "image-generate",
      videoSubtab: artifact.media === "video" ? "general" : undefined,
      creationArtifactId: artifact.id,
    });
  }, [createSurface, handleMetadataRestoreConsumed, navigateStudio, view]);
  const selectCreationArtifact = useCallback((artifact: CreationArtifact, options?: CreationArtifactSelectOptions) => {
    if (!options?.restoreOutputSettings || artifact.media !== "image") {
      selectCreationArtifactNow(artifact, undefined, undefined, options?.creationArtifactSaveTransition);
      return;
    }
    const runId = artifact.latestOutput?.runId;
    if (!runId || !imageGenerationApiClient?.getGeneration) {
      setCreationArtifactsError("この履歴には実行時設定snapshotがありません。現在のProject設定は変更しません。");
      return;
    }
    const epoch = ++historySettingsLoadEpoch.current;
    const navigation = navigationIntentRef.current;
    const selectionAtStart = assistantArtifactIdRef.current;
    const draftIntent = imageDraftIntentRef.current;
    const isCurrent = () => epoch === historySettingsLoadEpoch.current && navigation === navigationIntentRef.current
      && assistantArtifactIdRef.current === selectionAtStart && imageDraftIntentRef.current === draftIntent;
    void imageGenerationApiClient.getGeneration(runId).then(async (job) => {
      if (!isCurrent()) return;
      const snapshot = resolveCreationImageSnapshot(artifact.latestOutput, job);
      if (!snapshot) {
        const message = "この履歴には実行時設定snapshotがありません。現在のProject設定は変更しません。";
        setCreationArtifactsError(message);
        setNotice(message);
        return;
      }
      const targetModelId = snapshot.modelSelectionId;
      if (targetModelId) {
        const loadCatalog = imageGenerationApiClient.getImageGenerationCatalog;
        if (!loadCatalog) {
          setCreationArtifactsError("履歴のモデルcatalogを確認できないため、現在のProject設定は変更しません。");
          return;
        }
        const catalog = await loadCatalog();
        if (!isCurrent()) return;
        const target = catalog.selections.find(item => item.imageModelSelectionId === targetModelId);
        if (!target || !target.available || target.issues.length > 0) {
          setCreationArtifactsError(`履歴のモデルselection ${targetModelId} は現在利用できないため、Project設定は変更しません。`);
          return;
        }
      }
      selectCreationArtifactNow(artifact, snapshot, epoch);
    }).catch(() => {
      if (isCurrent()) {
        const message = "実行時設定snapshotを読み込めませんでした。現在のProject設定は変更しません。";
        setCreationArtifactsError(message);
        setNotice(message);
      }
    });
  }, [imageGenerationApiClient, selectCreationArtifactNow]);
  const loadImageOutputSettings = useCallback(async (output: CreationArtifactOutput) => {
    if (output.media !== "image" || !output.runId || !imageGenerationApiClient?.getGeneration) {
      setCreationArtifactsError("この画像履歴には実行時設定snapshotを読み込めません。現在のProject設定は変更しません。");
      return;
    }
    const epoch = ++historySettingsLoadEpoch.current;
    const navigation = navigationIntentRef.current;
    const selectionAtStart = assistantArtifactIdRef.current;
    const draftIntent = imageDraftIntentRef.current;
    const isCurrent = () => epoch === historySettingsLoadEpoch.current && navigation === navigationIntentRef.current
      && assistantArtifactIdRef.current === selectionAtStart && imageDraftIntentRef.current === draftIntent;
    try {
      const job = await imageGenerationApiClient.getGeneration(output.runId);
      if (!isCurrent()) return;
      const snapshot = resolveImageHistorySnapshot(output, job);
      if (!snapshot) throw new Error("画像履歴のRun、OutputVersion、Asset、checksumが一致しないため設定を復元できません。");
      const artifact = creationArtifactsRef.current.find((item) => {
        const latest = item.latestOutput;
        if (item.media !== "image" || !latest) return false;
        return latest.runId === output.runId
          && latest.outputVersionId === output.outputVersionId
          && latest.assetId === output.assetId
          && latest.checksum === output.checksum;
      });
      if (artifact) {
        selectCreationArtifactNow(artifact, snapshot, epoch);
        return;
      }
      // A raw Gallery/History output may have no Creation document. Reuse the
      // existing metadata restore plan in the mounted Image composer rather
      // than manufacturing a second document or local History store.
      const restore = imageSnapshotRestoreProjection(snapshot);
      restoredAssistantHydrationRef.current = undefined;
      const selectedArtifact = assistantArtifactIdRef.current
        ? creationArtifactsRef.current.find((item) => item.id === assistantArtifactIdRef.current)
        : undefined;
      pendingImageSnapshotRestoreRef.current = {
        ...restore,
        draftIntent,
        artifactId: selectedArtifact?.id,
        revisionId: selectedArtifact?.revisionId,
        revisionChecksum: selectedArtifact?.revisionChecksum,
      };
      setPendingMetadataRestore(restore.metadata);
      setCreationArtifactsError(undefined);
      navigateStudio({
        view: "create",
        createSubtab: "compose",
        createSurface: "image-generate",
        creationArtifactId: selectionAtStart,
      });
    } catch (reason) {
      if (isCurrent()) {
        const message = reason instanceof Error ? reason.message : "画像履歴の実行時設定snapshotを読み込めませんでした。現在のProject設定は変更しません。";
        setCreationArtifactsError(message);
        setNotice(message);
      }
    }
  }, [imageGenerationApiClient, navigateStudio, selectCreationArtifactNow]);
  const loadVideoOutputSettings = useCallback(async (output: CreationArtifactOutput) => {
    if (!videoClient || !output.videoPlanId) return;
    const epoch = ++videoHistoryLoadEpoch.current;
    setVideoHistoryLoading(true);
    const navigation = navigationIntentRef.current;
    const selection = assistantArtifactIdRef.current;
    try {
      const plan = await videoClient.getPlan(output.videoPlanId);
      if (epoch !== videoHistoryLoadEpoch.current || navigation !== navigationIntentRef.current || selection !== assistantArtifactIdRef.current) return;
      if (plan.id !== output.videoPlanId) throw new Error("Saved video plan identity changed.");
      selectCreationArtifact(immutableVideoCreation(plan, output));
    } catch (reason) {
      if (epoch === videoHistoryLoadEpoch.current && navigation === navigationIntentRef.current && selection === assistantArtifactIdRef.current) setCreationArtifactsError(reason instanceof Error ? reason.message : "Saved video settings could not be loaded.");
    } finally {
      if (epoch === videoHistoryLoadEpoch.current) setVideoHistoryLoading(false);
    }
  }, [selectCreationArtifact, videoClient]);
  const outputReferencePins = useCallback((output: CreationArtifactOutput | undefined, assetRole = "source_asset"): CreationArtifact["references"] => {
    if (!output?.outputVersionId || !output.assetId || !output.checksum) return [];
    // Keep both canonical lineage identities bound to the new document. The
    // output-version pin is the immutable semantic source; the asset pin is
    // the protected media source resolved by the Asset service.
    return [
      { reference_id: output.outputVersionId, checksum: output.checksum, role: "source", source_type: "output_version" },
      { reference_id: output.assetId, checksum: output.checksum, role: assetRole, source_type: "asset" },
    ];
  }, []);
  const openStoryboardAssistant = useCallback(async ({ storyboard, scene }: { storyboard: SequenceSnapshot; scene: SequenceItem }) => {
    if (!resolvedSequenceClient || !creationArtifactsApiClient || !assistantEditingApiClient) {
      setNotice("Scene Assistant is unavailable until the Project editing services are online.");
      return;
    }
    const rawMedia = String(scene.mediaKind ?? scene.overrides.media_kind ?? scene.overrides.mediaKind ?? "image").toLowerCase();
    if (rawMedia === "audio") {
      setNotice("Scene Assistant currently supports image and video scenes.");
      return;
    }
    const media: CreationMedia = rawMedia === "video" ? "video" : "image";
    try {
      const fresh = await resolvedSequenceClient.getSequence(storyboard.id);
      const freshScene = fresh.items.find((item) => item.itemId === scene.itemId);
      if (!freshScene) throw new StudioApiError(409, "conflict", "The selected scene changed; reopen it before starting Assistant.");
      let artifactId = typeof freshScene.overrides.assistant_artifact_id === "string" ? freshScene.overrides.assistant_artifact_id : undefined;
      if (!artifactId) {
        const references = (freshScene.referenceBindings ?? []).reduce<CreationArtifact["references"]>((current, binding) => {
          if (!binding.sourceChecksum) return current;
          if (binding.sourceType === "asset" && binding.assetId) current.push({ reference_id: binding.assetId, checksum: binding.sourceChecksum, role: "storyboard_reference", source_type: "asset" });
          else if (binding.sourceType === "output_version" && binding.outputVersionId) current.push({ reference_id: binding.outputVersionId, checksum: binding.sourceChecksum, role: "storyboard_reference", source_type: "output_version" });
          return current;
        }, []);
        const artifact = await creationArtifactsApiClient.create({
          media,
          prompt: freshScene.visualPrompt.trim() || freshScene.description.trim() || `Scene ${freshScene.ordinal}`,
          negative: freshScene.negativePrompt,
          label: `${fresh.title} · Scene ${freshScene.ordinal}`,
          references,
          settings: freshScene.durationSeconds ? { duration_seconds: freshScene.durationSeconds } : {},
          idempotencyKey: stableOperationKey("storyboard-assistant", fresh.id, freshScene.itemId),
        });
        artifactId = artifact.id;
        const items = fresh.items.map((item) => item.itemId === freshScene.itemId ? {
          ...item,
          overrides: {
            ...item.overrides,
            assistant_artifact_id: artifact.id,
            assistant_revision_id: artifact.revisionId,
            assistant_revision_checksum: artifact.revisionChecksum,
          },
        } : item);
        const updated = await resolvedSequenceClient.updateSequence(fresh.id, { revision: fresh.revision, items });
        handleSequenceChange(updated);
        setCreationArtifacts((current) => [artifact, ...current.filter((item) => item.id !== artifact.id)]);
      }
      setStoryboardAssistantTarget({ storyboardId: fresh.id, itemId: freshScene.itemId, artifactId, media, currentPrompt: freshScene.visualPrompt });
      setGlobalSheetTab("assistant");
      setGlobalSheet("assistant");
      setNotice(undefined);
    } catch (reason: unknown) {
      setNotice(reason instanceof StudioApiError && reason.status === 409 ? "The Storyboard changed elsewhere; reopen the scene and retry Assistant." : "Scene Assistant could not be opened.");
    }
  }, [assistantEditingApiClient, creationArtifactsApiClient, handleSequenceChange, resolvedSequenceClient]);
  const handleStoryboardAssistantArtifactHydrated = useCallback((next: AssistantArtifact) => {
    const target = storyboardAssistantTarget;
    if (!target || next.artifactId !== target.artifactId || !resolvedSequenceClient) return;
    const canonical = next.currentRevision.canonicalPrompt as Record<string, unknown>;
    const nextPromptValue = target.media === "video" ? canonical.scene : canonical.positive;
    const nextNegativeValue = canonical.negative;
    const nextPrompt = typeof nextPromptValue === "string" && nextPromptValue.trim() ? nextPromptValue.trim() : target.currentPrompt;
    const nextNegative = typeof nextNegativeValue === "string" ? nextNegativeValue : undefined;
    void resolvedSequenceClient.getSequence(target.storyboardId).then(async (fresh) => {
      const scene = fresh.items.find((item) => item.itemId === target.itemId);
      if (!scene || scene.overrides.assistant_artifact_id !== target.artifactId) return;
      const bindingCurrent = scene.overrides.assistant_revision_id === next.currentRevisionId
        && scene.overrides.assistant_revision_checksum === next.currentRevisionChecksum;
      const promptCurrent = scene.visualPrompt === nextPrompt && (nextNegative === undefined || scene.negativePrompt === nextNegative);
      if (bindingCurrent && promptCurrent) {
        if (target.currentPrompt !== nextPrompt) setStoryboardAssistantTarget((current) => current?.artifactId === next.artifactId ? { ...current, currentPrompt: nextPrompt } : current);
        return;
      }
      const items = fresh.items.map((item) => item.itemId === target.itemId ? {
        ...item,
        visualPrompt: nextPrompt,
        ...(nextNegative !== undefined ? { negativePrompt: nextNegative } : {}),
        overrides: {
          ...item.overrides,
          assistant_artifact_id: next.artifactId,
          assistant_revision_id: next.currentRevisionId,
          assistant_revision_checksum: next.currentRevisionChecksum,
        },
      } : item);
      const updated = await resolvedSequenceClient.updateSequence(fresh.id, { revision: fresh.revision, items });
      handleSequenceChange(updated);
      setStoryboardAssistantTarget((current) => current?.artifactId === next.artifactId ? { ...current, currentPrompt: nextPrompt } : current);
      setNotice("Assistant changes were applied to the selected scene.");
    }).catch((reason: unknown) => {
      setNotice(reason instanceof StudioApiError && reason.status === 409 ? "The Storyboard changed while Assistant was applying; reopen the scene to reconcile it." : "Assistant changed the draft, but the Storyboard could not be synchronized.");
    });
  }, [handleSequenceChange, resolvedSequenceClient, storyboardAssistantTarget]);
  const openStoryboardSceneInCreate = useCallback(async (target: StoryboardOutputTarget) => {
    const output = target.output;
    if (!creationArtifactsApiClient || !output?.outputVersionId || !output.assetId) {
      setNotice("This scene output is not ready to open in Create.");
      return;
    }
    try {
      let asset = libraryAssets.find((item) => item.assetId === output.assetId);
      if (!asset) {
        const refreshed = await collectCursorPages((cursor) => coreClient.listAssetsPage(cursor));
        setLibraryAssets(refreshed);
        asset = refreshed.find((item) => item.assetId === output.assetId);
      }
      if (!asset?.checksum) throw new StudioApiError(409, "conflict", "The output Asset binding is not available yet.");
      const rawMedia = String(target.scene.mediaKind ?? target.scene.overrides.media_kind ?? target.scene.overrides.mediaKind ?? "image").toLowerCase();
      if (rawMedia === "audio") {
        setNotice("Audio Storyboard scenes cannot be opened in the Image/Video Create editor.");
        return;
      }
      const media: CreationMedia = rawMedia === "video" ? "video" : "image";
      const references: CreationArtifact["references"] = [
        { reference_id: output.outputVersionId, checksum: asset.checksum, role: "storyboard_output", source_type: "output_version" },
        { reference_id: output.assetId, checksum: asset.checksum, role: "storyboard_output_asset", source_type: "asset" },
      ];
      const artifact = await creationArtifactsApiClient.create({
        media,
        prompt: target.scene.visualPrompt.trim() || target.scene.description.trim() || `Scene ${target.scene.ordinal}`,
        negative: target.scene.negativePrompt,
        label: `${target.storyboard.title} · Scene ${target.scene.ordinal}`,
        references,
        settings: target.scene.durationSeconds ? { duration_seconds: target.scene.durationSeconds } : {},
        idempotencyKey: stableOperationKey("storyboard-create", output.outputVersionId, target.scene.itemId),
      });
      setCreationArtifacts((current) => [artifact, ...current.filter((item) => item.id !== artifact.id)]);
      selectCreationArtifact(artifact);
    } catch (reason: unknown) {
      setNotice(reason instanceof StudioApiError ? reason.message : "The scene output could not be opened in Create.");
    }
  }, [coreClient, creationArtifactsApiClient, libraryAssets, selectCreationArtifact]);
  const openStoryboardOnCanvas = useCallback(async (storyboard: SequenceSnapshot, target?: StoryboardOutputTarget) => {
    try {
      const created = await canvasClient.createCanvas({
        title: target ? `${storyboard.title} · Scene ${target.scene.ordinal}` : storyboard.title,
        brief: target ? target.scene.description || target.scene.visualPrompt : storyboard.summary,
        workspaceId: projectSession?.workspaceId,
        projectId: projectSession?.projectId,
        idempotencyKey: stableOperationKey("storyboard-canvas", storyboard.id, String(storyboard.revision ?? 0), target?.scene.itemId ?? "whole"),
      });
      let hydration: CanvasHydration = "revision" in created ? created : await canvasClient.getCanvas(created.canvasId);
      const beforeNodeIds = new Set(hydration.revision.graph.nodes.map((node) => node.nodeId));
      const scene = target?.scene;
      const rawMedia = String(scene?.mediaKind ?? scene?.overrides.media_kind ?? scene?.overrides.mediaKind ?? "image").toLowerCase();
      const nodeKind = scene ? (rawMedia === "video" ? "video" : rawMedia === "audio" ? "audio" : "image") : "storyboard";
      const semanticPayload = scene ? {
        contract: "storyboard-scene.v1",
        sequence_id: storyboard.id,
        revision: storyboard.revision,
        item_id: scene.itemId,
      } : {
        contract: "storyboard-reference.v1",
        sequence_id: storyboard.id,
        revision: storyboard.revision,
      };
      await canvasClient.createAction(hydration.canvas.canvasId, {
        action: {
          actionType: "add_node",
          payload: {
            kind: nodeKind,
            title: scene?.title || storyboard.title,
            instruction: scene?.visualPrompt || storyboard.summary,
            storyboard_source: {
              sequence_id: storyboard.id,
              revision: storyboard.revision,
              ...(scene ? { item_id: scene.itemId } : {}),
            },
          },
        },
        expectedRevisionId: hydration.revision.revisionId,
        expectedRevisionChecksum: hydration.revision.checksum,
        idempotencyKey: stableOperationKey("storyboard-canvas-node", hydration.canvas.canvasId, storyboard.id, scene?.itemId ?? "whole", String(storyboard.revision ?? 0)),
      });
      hydration = await canvasClient.getCanvas(hydration.canvas.canvasId);
      const addedNode = hydration.revision.graph.nodes.find((node) => !beforeNodeIds.has(node.nodeId))
        ?? hydration.revision.graph.nodes.find((node) => {
          const payload = node.payload;
          if (!payload || payload.contract !== semanticPayload.contract || payload.sequence_id !== semanticPayload.sequence_id || payload.revision !== semanticPayload.revision) return false;
          return scene ? payload.item_id === scene.itemId : payload.item_id === undefined;
        });
      if (!addedNode) throw new StudioApiError(409, "conflict", "Canvas did not return the new semantic node.");
      const output = target?.output;
      if (output?.outputVersionId) {
        await canvasClient.createAction(hydration.canvas.canvasId, {
          action: {
            actionType: "bind",
            nodeId: addedNode.nodeId,
            // OutputVersion is the only browser-owned identity.  Canvas
            // resolves Asset/Run/checksum lineage from its scoped resolver;
            // the browser must not echo stale or forged provenance fields.
            payload: { binding: { sourceType: "output_version", sourceId: output.outputVersionId } },
          },
          expectedRevisionId: hydration.revision.revisionId,
          expectedRevisionChecksum: hydration.revision.checksum,
          idempotencyKey: stableOperationKey("storyboard-canvas-bind", hydration.canvas.canvasId, output.outputVersionId, addedNode.nodeId),
        });
        hydration = await canvasClient.getCanvas(hydration.canvas.canvasId);
      }
      setSelectedCanvasId(hydration.canvas.canvasId);
      setSelectedCanvasHydration(hydration);
      navigateStudio({ view: "canvas", canvasId: hydration.canvas.canvasId });
    } catch (reason: unknown) {
      setNotice(reason instanceof StudioApiError ? reason.message : "The Storyboard could not be placed on Canvas.");
    }
  }, [canvasClient, navigateStudio, projectSession?.projectId, projectSession?.workspaceId]);
  const handleStoryboardSelection = useCallback((next: SequenceSnapshot | undefined) => {
    setSelectedStoryboardId(next?.id);
    if (next) handleSequenceChange(next);
    else clearActiveSequence();
    if (persistNavigation) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: next?.id }) ?? "storyboard");
  }, [clearActiveSequence, handleSequenceChange, persistNavigation]);
  const handleStoryboardAssistantContextChange = useCallback((context: { storyboard: SequenceSnapshot; scene: SequenceItem } | undefined) => {
    if (!storyboardAssistantTarget) return;
    if (context?.storyboard.id === storyboardAssistantTarget.storyboardId && context.scene.itemId === storyboardAssistantTarget.itemId) {
      if (storyboardAssistantTarget.currentPrompt !== context.scene.visualPrompt) {
        setStoryboardAssistantTarget((current) => current?.artifactId === storyboardAssistantTarget.artifactId ? { ...current, currentPrompt: context.scene.visualPrompt } : current);
      }
      return;
    }
    setStoryboardAssistantTarget(undefined);
    if (globalSheet === "assistant") setGlobalSheet(undefined);
  }, [globalSheet, storyboardAssistantTarget]);
  const handleCanvasChange = useCallback((next: CanvasHydration, navigation: { history: "push" | "replace" } = { history: "replace" }) => {
    setSelectedCanvasId(next.canvas.canvasId);
    setSelectedCanvasHydration(next);
    if (persistNavigation) {
      // Keep the current Canvas surface canonical: a primary Canvas hydration
      // must remain ``studio=canvas`` while Advanced production-graph stays
      // ``studio=advanced&advanced=production-graph``.
      const target = view === "advanced"
        ? { view: "advanced" as const, advancedSubtab: "production-graph" as const, canvasId: next.canvas.canvasId }
        : { view: "canvas" as const, canvasId: next.canvas.canvasId };
      writeStudioLocation(studioLocationFor(target) ?? "canvas", navigation.history === "replace");
    }
  }, [persistNavigation, view]);
  const createStoryboardFromCanvasGroup = useCallback(async (conversion: CanvasGroupStoryboardConversion) => {
    if (!resolvedSequenceClient) throw new StudioApiError(503, "request_error", "Storyboard service is unavailable.");
    const hydration = await canvasClient.getCanvas(conversion.canvasId);
    if (hydration.revision.revisionId !== conversion.revisionId || hydration.revision.checksum !== conversion.revisionChecksum) {
      throw new StudioApiError(409, "conflict", "Canvas changed; choose the semantic group again.");
    }
    const group = hydration.revision.graph.groups.find((item) => item.groupId === conversion.groupId);
    if (!group?.nodeIds.length) throw new StudioApiError(422, "invalid_request", "The selected Canvas group is empty.");
    const nodeById = new Map(hydration.revision.graph.nodes.map((node) => [node.nodeId, node]));
    const nodes = group.nodeIds.map((nodeId) => nodeById.get(nodeId)).filter((node): node is NonNullable<typeof node> => Boolean(node));
    if (nodes.length !== group.nodeIds.length) throw new StudioApiError(409, "conflict", "The Canvas group references unavailable semantic nodes.");
    const created = await resolvedSequenceClient.createSequence({
      title: conversion.title.trim() || group.title,
      summary: `Created from Canvas group “${group.title}”.`,
      // Canvas revision/group identity is immutable for this conversion.  A
      // response-loss retry therefore reuses the same key and lets the
      // Project-owned create contract return the original Storyboard instead
      // of creating a duplicate.
      operationIdempotencyKey: stableOperationKey("canvas-storyboard", conversion.canvasId, conversion.revisionId, conversion.groupId),
      items: nodes.map((node, index) => {
        const binding = node.currentOutput;
        const referenceBindings = binding && (binding.sourceType === "asset" || binding.sourceType === "output_version") ? [{ sourceType: binding.sourceType, sourceId: binding.sourceId, sourceChecksum: binding.sourceChecksum ?? undefined, assetId: binding.assetId ?? undefined, outputVersionId: binding.outputVersionId ?? undefined, label: binding.label ?? undefined }] : [];
        return {
          title: node.title || `Scene ${index + 1}`,
          description: node.instruction ?? "",
          visualPrompt: node.instruction ?? "",
          negativePrompt: "",
          speaker: "",
          dialogue: "",
          placement: "bottom",
          presets: {},
          overrides: { media_kind: node.kind === "video" || node.kind === "audio" ? node.kind : "image", canvas_source: { canvas_id: conversion.canvasId, revision_id: conversion.revisionId, revision_checksum: conversion.revisionChecksum, group_id: conversion.groupId, node_id: node.nodeId } },
          referenceBindings,
          durationSeconds: typeof node.payload?.duration_seconds === "number" ? node.payload.duration_seconds : undefined,
        };
      }),
    });
    acceptActiveSequence(created);
    setSelectedStoryboardId(created.id);
    setProjectStoryboardOpen(true);
    if (persistNavigation) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: created.id }) ?? "storyboard");
  }, [acceptActiveSequence, canvasClient, persistNavigation, resolvedSequenceClient]);
  const createCreationArtifact = useCallback((media: CreationMedia, references: CreationArtifact["references"] = [], promptOverride?: string) => {
    if (!creationArtifactsApiClient) return;
    setCreationArtifactsBusy(true);
    const requestedPrompt = promptOverride?.trim() || prompt.trim() || (media === "image" ? "A considered image direction" : "A considered moving scene");
    void creationArtifactsApiClient.create({ media, prompt: requestedPrompt, references, idempotencyKey: artifactOperationKey("artifact-create") }).then((artifact) => {
      setCreationArtifacts((current) => [artifact, ...current.filter((item) => item.id !== artifact.id)]);
      selectCreationArtifact(artifact);
    }).catch(() => setCreationArtifactsError("The new creation could not be saved to the Project."))
      .finally(() => setCreationArtifactsBusy(false));
  }, [artifactOperationKey, creationArtifactsApiClient, prompt, selectCreationArtifact]);
  const editVideoFrame = useCallback(async (capture: VideoFrameCapture, isCurrent: () => boolean) => {
    if (!creationArtifactsApiClient || !coreClient.uploadAssetWithMetadata || !imageToolsApiClient) throw new Error("フレーム編集の保存・画像検証経路が利用できません。");
    if (!isCurrent()) throw new Error("選択動画が変わりました。");
    const source = libraryAssets.find(asset => asset.assetId === capture.source.assetId && asset.mediaType === "video" && asset.state === "ready" && asset.checksum === capture.source.checksum);
    if (!source) throw new Error("元動画のAsset参照が一致しません。再読込してください。");
    setCreationArtifactsBusy(true);
    try {
      const uploaded = await coreClient.uploadAssetWithMetadata(capture.file, capture.file.name);
      if (!isCurrent()) throw new Error("保存中に選択動画が変わりました。現在の動画から選び直してください。");
      const inspected = await imageToolsApiClient.inspect({ sourceType: "asset", sourceId: uploaded.assetId });
      const width = inspected.metadata.width; const height = inspected.metadata.height;
      if (inspected.assetId !== uploaded.assetId || inspected.checksum !== uploaded.checksum || typeof width !== "number" || typeof height !== "number" || width !== capture.width || height !== capture.height) throw new Error("保存PNGのchecksum・実寸法が選択フレームと一致しません。");
      const frame = { ...uploaded, width, height };
      if (!isCurrent()) throw new Error("保存中に選択動画が変わりました。現在の動画から選び直してください。");
      const input = videoFrameDraftInput(capture, frame);
      const artifact = await creationArtifactsApiClient.create(input);
      setLibraryAssets(items => [frame, ...items.filter(item => item.assetId !== frame.assetId)]);
      setCreationArtifacts(items => [artifact, ...items.filter(item => item.id !== artifact.id)]);
      if (!isCurrent()) throw new Error("選択動画が変わりました。保存したフレーム作品は履歴から開けます。");
      selectCreationArtifact(artifact);
      setStoryboardAssistantTarget(undefined);
      setGlobalSheetTab("assistant"); setGlobalSheet("assistant");
      setNotice("選択した1フレームを編集中です。Image のマスクで範囲を限定でき、編集画像から Create Video で新しい動画を作成できます。");
    } finally { setCreationArtifactsBusy(false); }
  }, [coreClient, creationArtifactsApiClient, imageToolsApiClient, libraryAssets, selectCreationArtifact]);
  const galleryReferencePins = useCallback((item: GalleryMediaItem, role: string): CreationArtifact["references"] => {
    if (!item.checksum) return [];
    const references: CreationArtifact["references"] = [];
    if (item.outputVersionId?.startsWith("outv_")) {
      references.push({ reference_id: item.outputVersionId, checksum: item.checksum, role, source_type: "output_version" });
    }
    if (item.assetId?.startsWith("ast_")) {
      references.push({ reference_id: item.assetId, checksum: item.checksum, role: `${role}_asset`, source_type: "asset" });
    }
    return references;
  }, []);

  const canvasSelectionActionCapabilities = useMemo<Partial<Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>>>(() => {
    const unavailable: Partial<Record<CanvasSelectionToolbarAction, CanvasSelectionToolbarActionCapability>> = {};
    if (!creationArtifactsApiClient) {
      const reason = "Create editing service is unavailable in this Project.";
      ["edit", "variation", "create-video", "use-as-reference", "open-in-create"].forEach((action) => { unavailable[action as CanvasSelectionToolbarAction] = { enabled: false, reason }; });
    }
    if (!resolvedSequenceClient || !activeSequence) unavailable["add-to-storyboard"] = { enabled: false, reason: "Open an active Storyboard before adding a Canvas output." };
    return unavailable;
  }, [activeSequence, creationArtifactsApiClient, resolvedSequenceClient]);
  const handleCanvasSelectionAction = useCallback(async (action: CanvasSelectionToolbarAction, nodes: CanvasNode[]) => {
    if (!nodes.length) return;
    const selected = nodes[0];
    const bindings = nodes.map((node) => node.currentOutput).filter((binding): binding is NonNullable<CanvasNode["currentOutput"]> => Boolean(binding && (binding.sourceType === "asset" || binding.sourceType === "output_version")));
    const references = bindings.reduce<CreationArtifact["references"]>((current, binding) => {
      if (!binding.sourceChecksum) return current;
      if (binding.sourceType === "output_version") {
        const outputVersionId = binding.outputVersionId ?? binding.sourceId;
        if (outputVersionId.startsWith("outv_")) current.push({ reference_id: outputVersionId, checksum: binding.sourceChecksum, role: "canvas_output", source_type: "output_version" });
      } else {
        const assetId = binding.assetId ?? binding.sourceId;
        if (assetId.startsWith("ast_")) current.push({ reference_id: assetId, checksum: binding.sourceChecksum, role: "canvas_asset", source_type: "asset" });
      }
      return current;
    }, []);
    if (action === "add-to-storyboard") {
      if (!activeSequence || !resolvedSequenceClient || !selected.currentOutput) {
        setNotice("Add to Storyboard is unavailable until a Storyboard and adopted output are selected.");
        return;
      }
      const binding = selected.currentOutput;
      if (binding.sourceType !== "asset" && binding.sourceType !== "output_version") {
        setNotice("This Canvas output cannot be added to Storyboard.");
        return;
      }
      try {
        const updated = await resolvedSequenceClient.addItem(activeSequence.id, {
          title: selected.title,
          description: selected.instruction ?? "",
          visualPrompt: selected.instruction ?? selected.title,
          negativePrompt: "",
          speaker: "",
          dialogue: "",
          placement: "bottom",
          presets: {},
          overrides: { media_kind: selected.kind === "video" || selected.kind === "audio" ? selected.kind : "image", canvas_source: { canvas_id: selectedCanvasId, node_id: selected.nodeId } },
          referenceBindings: [{ sourceType: binding.sourceType, sourceId: binding.sourceId, sourceChecksum: binding.sourceChecksum ?? undefined, assetId: binding.assetId ?? undefined, outputVersionId: binding.outputVersionId ?? undefined, label: binding.label ?? selected.title }],
          mediaKind: selected.kind === "video" || selected.kind === "audio" ? selected.kind : "image",
        }, undefined, activeSequence.revision);
        handleSequenceChange(updated);
        setSelectedStoryboardId(updated.id);
        setProjectStoryboardOpen(true);
        setView("create");
        if (persistNavigation) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: updated.id }) ?? "storyboard");
        setNotice(`${selected.title} was added to the active Storyboard.`);
      } catch (reason: unknown) {
        setNotice(reason instanceof StudioApiError ? reason.message : "The selected Canvas output could not be added to Storyboard.");
      }
      return;
    }
    if (["create-video", "use-as-reference", "open-in-create", "variation", "edit"].includes(action)) {
      if (action === "edit" && !references.length) {
        navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" });
        return;
      }
      if (!creationArtifactsApiClient || !references.length || references.length !== bindings.length) {
        setNotice("An adopted output with a canonical checksum is required for this Create action.");
        return;
      }
      const media: CreationMedia = action === "create-video" || selected.kind === "video" ? "video" : "image";
      createCreationArtifact(media, references);
      return;
    }
    setNotice("This Canvas selection action is not available in the current Project.");
  }, [activeSequence, creationArtifactsApiClient, createCreationArtifact, handleSequenceChange, navigateStudio, persistNavigation, resolvedSequenceClient, selectedCanvasId]);
  const renameCreationArtifact = useCallback((artifact: CreationArtifact, label: string) => {
    if (!creationArtifactsApiClient) return;
    setCreationArtifactsBusy(true);
    void creationArtifactsApiClient.rename(artifact.id, label).then((updated) => {
      setCreationArtifacts((current) => current.map((item) => item.id === updated.id ? updated : item));
      setCreationArtifactsError(undefined);
    }).catch(() => setCreationArtifactsError("The creation name could not be saved."))
      .finally(() => setCreationArtifactsBusy(false));
  }, [creationArtifactsApiClient]);
  const saveCreationArtifact = useCallback(async (artifact: CreationArtifact, nextPrompt: string, state?: CreationArtifactDraftState, options?: { preserveConversation?: boolean }): Promise<CreationArtifact> => {
    if (!creationArtifactsApiClient || !nextPrompt.trim()) throw new StudioApiError(422, "invalid_request", "A prompt is required to save the creation.");
    const navigation = navigationIntentRef.current;
    const selectedId = assistantArtifactIdRef.current;
    setCreationArtifactsBusy(true);
    try {
      const updated = await creationArtifactsApiClient.save(artifact.id, { prompt: nextPrompt.trim(), negative: state?.negative, references: state?.references, settings: state?.settings, expectedRevisionId: artifact.revisionId, expectedRevisionChecksum: artifact.revisionChecksum, idempotencyKey: artifactOperationKey("artifact-save") });
      // Keep the synchronous projection ahead of a same-batch late list
      // callback. The React updater below remains pure and still reconciles
      // against the commit-time state.
      creationArtifactsRef.current = creationArtifactsRef.current.map((item) => item.id === updated.id ? updated : item);
      setCreationArtifacts((current) => current.map((item) => item.id === updated.id ? updated : item));
      setCreationArtifactsError(undefined);
      if (!options?.preserveConversation && navigation === navigationIntentRef.current && selectedId === assistantArtifactIdRef.current) {
        selectCreationArtifact(updated, { creationArtifactSaveTransition: { previous: artifact } });
      }
      return updated;
    } catch (reason: unknown) {
      setCreationArtifactsError(reason instanceof StudioApiError && reason.status === 409 ? "This creation changed elsewhere; reload it before saving." : "The creation could not be saved.");
      throw reason;
    } finally {
      setCreationArtifactsBusy(false);
    }
  }, [artifactOperationKey, creationArtifactsApiClient, selectCreationArtifact]);
  const h3SurfaceActive = view === "create" && createSubtab === "video" && videoSubtab === "h3";
  useEffect(() => {
    if (h3SurfaceActive) return;
    if (assistantPanelRef.current?.h3) setAssistantPanel(undefined);
    if (assistantArtifactMedia === "h3") {
      // Keep the opaque storage hint for a later return/reload, but remove the
      // in-memory H3 projection so it cannot mask Image/Video Assistant UI.
      setAssistantArtifact(undefined);
      setAssistantArtifactId(undefined);
      setAssistantArtifactMedia(undefined);
    }
  }, [assistantArtifactMedia, h3SurfaceActive]);
  const effectiveAssistantPanel = useMemo<AssistantPanelState | undefined>(() => {
    if (!assistantPanel?.h3 || !h3GalleryContext?.outputReady) return assistantPanel;
    return {
      ...assistantPanel,
      h3: {
        ...assistantPanel.h3,
        outputReady: true,
        queue: { label: "H3 video workflow", status: "confirmed", outputReady: true },
        actions: { ...assistantPanel.h3.actions, openGallery: () => navigateStudio({ view: "core", coreMode: "library", librarySection: "generated" }) },
      },
    };
  }, [assistantPanel, h3GalleryContext?.outputReady, navigateStudio]);
  const protectedMediaLoader = useMemo(() => coreClient.getAssetMedia ? (contentUrl: string) => coreClient.getAssetMedia!(contentUrl) : undefined, [coreClient]);
  const openH3Gallery = useCallback((context?: H3GalleryContext) => {
    setH3GalleryContext((current) => {
      if (!context) return undefined;
      const sameLineage = current?.outputReady
        && (!context.applicationId || context.applicationId === current.applicationId)
        && (!context.revisionId || context.revisionId === current.revisionId)
        && (!context.runId || context.runId === current.runId);
      return sameLineage ? current : context;
    });
    // Gallery is a generated subsection of the consolidated Library surface;
    // keep the primary navigation state and section indicator in sync when an
    // H3 result opens its lineage view.
    navigateStudio({ view: "core", coreMode: "library", librarySection: "generated" });
  }, [navigateStudio]);

  const projectScope: ProjectScopePresentation = useMemo(() => ({
    status: projectScopeStatus,
    workspaceId: projectSession?.workspaceId,
    projectId: projectSession?.projectId,
    projectLabel: projects?.find((project) => project.projectId === projectSession?.projectId)?.label,
    lastUpdated: activitySummary.latest,
  }), [activitySummary.latest, projectScopeStatus, projectSession?.projectId, projectSession?.workspaceId, projects]);
  // 作画計画の実行要求の耐久記録へ束ねる認証 scope。未取得の間は未指定。
  const drawingPlanExecutionScope: DrawingPlanExecutionScope | undefined = useMemo(
    () =>
      projectSession
        ? {
            workspaceId: projectSession.workspaceId,
            projectId: projectSession.projectId,
            principalId: projectSession.principalId,
          }
        : undefined,
    [projectSession],
  );
  const projectSurface: ProjectSurface | undefined = projectStoryboardOpen
    ? "storyboard"
    : view === "settings" ? "settings"
    : view === "core" && coreMode === "library" ? "library"
    : view === "case" ? "activity"
    : view === "advanced" && (advancedSubtab === "diagnostics" || advancedSubtab === "retrieval") ? "activity"
    : view === "canvas" ? "canvas"
    : view === "create" ? "create"
    : undefined;
  const openProjectsLanding = useCallback(() => {
    if (!projectsLandingOpen) {
      projectLandingReturnLocationRef.current = projectStoryboardOpen
        ? studioLocationFor({ view: "create", storyboard: true, storyboardId: selectedStoryboardId })
        : studioLocationFor({ view, coreMode, createSubtab, createSurface, videoSubtab, previsSessionId, advancedSubtab, librarySection, canvasId: selectedCanvasId });
    }
    setProjectsLandingOpen(true);
    if (persistNavigation) writeStudioLocation("projects");
  }, [advancedSubtab, coreMode, createSubtab, createSurface, librarySection, persistNavigation, previsSessionId, projectLandingReturnLocationRef, projectStoryboardOpen, projectsLandingOpen, selectedCanvasId, selectedStoryboardId, videoSubtab, view]);
  const openProjectSurface = useCallback((surface: ProjectSurface) => {
    if (surface === "storyboard") {
      setProjectStoryboardOpen(true);
      if (persistNavigation) writeStudioLocation(studioLocationFor({ view: "create", storyboard: true, storyboardId: selectedStoryboardId }) ?? "storyboard");
      return;
    }
    setProjectStoryboardOpen(false);
    if (surface === "create") navigateStudio({ view: "create" });
    else if (surface === "canvas") navigateStudio({ view: "canvas" });
    else if (surface === "library") navigateStudio({ view: "core", coreMode: "library", librarySection: "generated" });
    else if (surface === "activity") navigateStudio({ view: "advanced", advancedSubtab: "diagnostics" });
    else if (surface === "settings") navigateStudio({ view: "settings" });
  }, [navigateStudio, persistNavigation, selectedStoryboardId]);
  const handleCreationOutputAction = (action: CurrentCreationOutputAction, output?: CreationArtifactOutput) => {
    if (action === "edit") {
      document.getElementById("current-creative-prompt")?.focus();
    } else if (action === "variation") {
      navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" });
    } else if (action === "use-as-reference" || action === "create-video") {
      if (output?.media !== "image") return;
      const createVideo = action === "create-video";
      const references = outputReferencePins(output, createVideo ? "first_frame" : "reference");
      if (!references.length) {
        setCreationArtifactsError("The latest output is unavailable; refresh before using it as a reference.");
        return;
      }
      createCreationArtifact(createVideo ? "video" : "image", references);
    } else if (action === "open-canvas") {
      navigateStudio({ view: "canvas" });
    } else if (action === "add-storyboard") {
      openProjectSurface("storyboard");
    } else if (action === "view-history") {
      setQueueHistoryTab("history");
      setGlobalSheet("history");
    }
  };
  const handleOpenProject = useCallback(async (projectId: string) => {
    if (!projectClient) {
      setProjectsLandingOpen(false);
      if (persistNavigation) writeStudioLocation(projectLandingReturnLocationRef.current ?? "create&surface=image-generate", true);
      projectLandingReturnLocationRef.current = undefined;
      return;
    }
    const previousProjectId = projectSession?.projectId;
    const switchingProject = previousProjectId !== projectId;
    try {
      await projectClient.switchProject(projectId);
      // The switch response is a receipt; hydrate the canonical current
      // session again before any project-scoped client is allowed to render.
      const session = await projectClient.getSession();
      setProjectSession(session);
      setProjectScopeStatus(session.workspaceId && session.projectId ? "ready" : "error");
      setRetrievalScope({ workspaceId: session.workspaceId, projectId: session.projectId ?? "" });
      if (session.projectId && session.principalId) setTransferScope({ workspaceId: session.workspaceId, projectId: session.projectId, principalId: session.principalId });
      else setTransferScope(undefined);
      setProjectsLandingOpen(false);
      // A deep link is project-owned state. Never carry an old project's
      // canvas/storyboard/artifact identity into the newly scoped App. The
      // current-project Open action still restores the captured location.
      const destination = switchingProject
        ? "create&surface=image-generate"
        : projectLandingReturnLocationRef.current ?? "create&surface=image-generate";
      if (persistNavigation) writeStudioLocation(destination, true);
      projectLandingReturnLocationRef.current = undefined;
      // ProductionRuntime remounts App with freshly constructed clients. A
      // simulation/test host may omit this callback and keep the same fake
      // adapters, so the canonical session above still updates the shell.
      onProjectScopeChanged?.(session);
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Project switch failed. Retry when online.");
      throw error;
    }
  }, [onProjectScopeChanged, persistNavigation, projectClient, projectSession?.projectId]);
  const handleCreateProject = useCallback(async (label: string) => {
    if (!projectClient) {
      setNotice("Project creation is unavailable for this session.");
      return;
    }
    const normalizedLabel = label.trim();
    const pending = projectCreateIntentRef.current;
    const idempotencyKey = pending?.label === normalizedLabel
      ? pending.key
      : `project-create-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    projectCreateIntentRef.current = { label: normalizedLabel, key: idempotencyKey };
    try {
      const created = await projectClient.createProject({ label: normalizedLabel, idempotencyKey });
      await refreshProjects();
      await handleOpenProject(created.projectId);
      projectCreateIntentRef.current = undefined;
    } catch (error: unknown) {
      setNotice(error instanceof StudioApiError ? error.message : "Project creation failed. Retry when online.");
      throw error;
    }
  }, [handleOpenProject, projectClient, refreshProjects]);
  const createFocus = !projectStoryboardOpen && (view === "create" || view === "canvas");
  return (
    <div className={`studio-shell theme-${theme}${createFocus ? " create-focus" : ""}${globalSheet === "assistant" && globalSheetTab === "assistant" ? " assistant-docked" : ""}`} data-locale={locale} data-create-focus={createFocus ? "true" : undefined}>
      <a className="skip-link" href="#main-content">Skip to workspace</a>
      <StudioTopNavigation
          activePrimary={projectSurface === "settings" ? undefined : projectSurface}
          videoActive={view === "create" && createSubtab === "video"}
          projectLabel={projectScope.projectLabel ?? "Current Project"}
          onOpenVideo={() => navigateStudio({ view: "create", createSubtab: "video", createSurface: "video-generate" })}
          languageControl={<div className="locale-switcher" role="group" aria-label="Language"><button onClick={() => setLocale("ja")} aria-pressed={locale === "ja"}>日本語</button><button onClick={() => setLocale("en")} aria-pressed={locale === "en"}>EN</button></div>}
          assistantOpen={globalSheet === "assistant"}
          queueOpen={globalSheet === "queue"}
          inspectorOpen={globalSheet === "inspector"}
          queueCount={queueCount}
          theme={theme}
          onOpenProjects={openProjectsLanding}
          onOpenCreate={() => navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" })}
          onOpenCanvas={() => openProjectSurface("canvas")}
          onOpenStoryboard={() => openProjectSurface("storyboard")}
          onOpenLibrary={() => openProjectSurface("library")}
          onOpenActivity={() => openProjectSurface("activity")}
          onOpenAssistant={() => { setGlobalSheetTab("assistant"); setGlobalSheet("assistant"); }}
          onOpenQueue={() => setGlobalSheet("queue")}
          onOpenInspector={() => { setGlobalSheetTab("inspector"); setGlobalSheet("inspector"); }}
          onOpenAdvanced={() => navigateStudio({ view: "advanced", advancedSubtab: "production-graph" })}
          onOpenSettings={() => navigateStudio({ view: "settings" })}
          onOpenHelp={() => openStudioHelp("quick-start")}
          onThemeChange={setTheme}
          accountLabel={onSignOut ? t("ui.signout", "Sign out") : t("ui.account", "Open account menu")}
          onAccount={onSignOut ? handleSignOut : () => navigateStudio({ view: "settings" })}
          accountDisabled={Boolean(onSignOut) && signOutBusy}
      />
      {online === false && <p className="workbench-offline" role="status">Offline · 接続を確認してください。</p>}
      <div className="workspace-frame">
        <main id="main-content" className="main-column">
          <ProjectShell scope={projectScope} activeSurface={projectSurface} activity={activitySummary} onOpenProjects={openProjectsLanding} onSurfaceChange={openProjectSurface} hideChrome>
            {projectStoryboardOpen && (resolvedSequenceClient ? <StoryboardWorkspace
              apiClient={resolvedSequenceClient}
              drawingPlanClient={drawingPlanApiClient}
              drawingPlanExecutionScope={drawingPlanExecutionScope}
              drawingPlanLlmClient={llmApiClient}
              drawingPlanCharacterCatalogClient={characterCatalogApiClient}
              automationClient={storyboardAutomationClient}
              assistantCapabilitiesClient={assistantEditingApiClient}
              imageGenerationApiClient={imageGenerationApiClient}
              variationProgramApiClient={variationProgramApiClient}
              selectedStoryboardId={selectedStoryboardId}
              initialStoryboard={selectedStoryboardId && activeSequence?.id === selectedStoryboardId ? activeSequence : undefined}
              availableAssets={storyboardReferenceOptions}
              loadAssetMedia={protectedMediaLoader}
              onStoryboardSelection={handleStoryboardSelection}
              onStoryboardChange={handleSequenceChange}
              onRunStarted={handleSequenceRunStarted}
              onTemplateSaved={handleTemplateSaved}
              onOpenAssistant={(target) => { void openStoryboardAssistant(target); }}
              onAssistantContextChange={handleStoryboardAssistantContextChange}
              onOpenQueue={() => { setQueueHistoryTab("queue"); setGlobalSheet("queue"); }}
              onOpenCreate={(target) => { void openStoryboardSceneInCreate(target); }}
              onPlaceOnCanvas={(target) => { void openStoryboardOnCanvas(target.storyboard, target); }}
              onOpenStoryboardOnCanvas={(storyboard) => { void openStoryboardOnCanvas(storyboard); }}
              getAcceptedStoryboardState={getAcceptedStoryboardState}
           /> : <section className="project-placeholder panel-card" aria-labelledby="project-storyboard-title"><p className="eyebrow">CURRENT PROJECT / STORYBOARD</p><h1 id="project-storyboard-title">Storyboard</h1><Notice tone="warning">Storyboard is unavailable until the Project API is connected.</Notice></section>)}
           {comfyui && comfyui.status !== "available" && <section className="dependency-banner" role="status" aria-label="ComfyUI dependency status"><details><summary><strong>{t("comfy.unavailable", "ComfyUIは現在利用できません")}</strong></summary><span>{comfyui.status === "starting" ? t("comfy.starting", "ランチャーで起動中です。準備ができるまで再試行してください。") : comfyui.status === "unreachable" ? t("comfy.unreachable", "ComfyUIに接続できません。Studio自体は起動しています。") : t("comfy.notReady", "ComfyUI機能はまだ準備できていません。Studioの認証・ライブラリ・Assistantは利用できます。")}</span></details><button type="button" className="secondary-button tiny" onClick={() => { setImageCatalogRefreshKey((current) => current + 1); void client.capabilities().then((result) => { setCapabilities(result.capabilities); setComfyui(result.comfyui); }).catch(() => setComfyui({ status: "unreachable", retryable: true, reasonCode: "unreachable", action: "retry" })); }}>{t("comfy.retry", "再試行")}</button></section>}
           {unsupportedStudioUrl && <Notice tone="warning" className="unsupported-studio-url-notice">Unsupported Studio URL. Choose a current Studio surface to continue.</Notice>}
           {!projectStoryboardOpen && projectScopeStatus === "error" && <Notice tone="warning" className="project-scope-notice">Current project scope is unavailable. Read-only surfaces may be stale until the authenticated session is restored.</Notice>}
          {!projectStoryboardOpen && <>
           {view === "create" && <LLMWorkspace sharedCharacterClient={sharedCharacterClient} onImageDraftMutation={markImageDraftIntent} characterCatalogProjectId={projectSession?.projectId} characterCatalogApiClient={characterCatalogApiClient} onVideoFrameEdit={editVideoFrame} onPreviewConversationChange={setPreviewConversation} styleTuningDraftRef={styleTuningDraftReaderRef} pendingStyleTags={pendingStyleTags} onStyleTagsConsumed={() => setPendingStyleTags(undefined)} onOpenStyleTuning={styleTuningApiClient ? (draft) => { setStyleTuningDraft(draft); setStyleTuningOpen(true); } : undefined} creationArtifactRestoreEpoch={creationArtifactRestoreEpoch} creationArtifactSaveTransition={creationArtifactSaveTransitionReceipt} projectScopeKey={`${projectSession?.workspaceId ?? ""}:${projectSession?.projectId ?? ""}`} historyOutputs={creationHistoryOutputs} canvasApiClient={canvasApiClient} mossCaptionApiClient={mossCaptionApiClient} apiClient={llmClient} assistantEditingApiClient={assistantEditingApiClient} assistantArtifact={assistantArtifact} onAssistantArtifactChange={handleAssistantArtifactChange} creationArtifactsApiClient={creationArtifactsApiClient} creationArtifacts={creationArtifacts} activeCreationArtifact={activeCreationArtifact} selectedCreationArtifactId={assistantArtifactId} onCreationArtifactSelect={selectCreationArtifact} onLoadVideoOutputSettings={loadVideoOutputSettings} onLoadImageOutputSettings={loadImageOutputSettings} onCreationArtifactCreate={createCreationArtifact} onCreationArtifactRename={renameCreationArtifact} onCreationArtifactSave={saveCreationArtifact} onOpenAssistant={() => { setStoryboardAssistantTarget(undefined); setGlobalSheetTab("assistant"); setGlobalSheet("assistant"); }} onOpenAdvanced={() => activeCreationArtifact?.media === "video" ? navigateStudio({ view: "create", createSubtab: "video", videoSubtab: "h3", createSurface: "video-director" }) : navigateStudio({ view: "advanced", advancedSubtab: "production-graph" })} bodyRepairAvailable={bodyRepairAvailable} bodyRepairReason={bodyRepairReason} onBodyRepair={openBodyRepairFromCreationOutput} onCreationOutputAction={handleCreationOutputAction} creationArtifactsBusy={creationArtifactsBusy || videoHistoryLoading} creationArtifactsError={creationArtifactsError} h3ApiClient={h3Client} videoApiClient={videoClient} previsVideoApiClient={previsVideoApiClient} previsSessionId={previsSessionId} onPrevisSessionChange={changePrevisSession} videoAssets={libraryAssets} imageGenerationApiClient={imageGenerationApiClient} imageCatalogRefreshKey={imageCatalogRefreshKey} imageToolsApiClient={imageToolsApiClient} repairSequenceApiClient={repairSequenceApiClient} pendingMetadataRestore={pendingMetadataRestore} onMetadataRestoreConsumed={handleMetadataRestoreConsumed} metadataRestoreIsCurrent={metadataRestoreIsCurrent} onMetadataRestoreApplied={handleMetadataRestoreApplied} pendingBatchPrompts={pendingBatchPrompts} onBatchPromptsConsumed={() => setPendingBatchPrompts(undefined)} variationProgramApiClient={variationProgramApiClient} activePresetIds={activePresetIds} presetItems={libraryPresets} presetApiClient={resolvedPresetClient} onPresetStackChange={handlePresetStackChange} onSaveAsPreset={handleSaveAsPreset} onOpenHelp={openStudioHelp} pendingPromptComponent={pendingPromptComponent} onPromptComponentConsumed={() => setPendingPromptComponent(undefined)} sequenceApiClient={resolvedSequenceClient} sequence={activeSequence} onSequenceChange={handleSequenceChange} onTemplateSaved={handleTemplateSaved} imageAssets={libraryAssets} onAssetChange={(asset) => setLibraryAssets((current) => { const existing = current.find((item) => item.assetId === asset.assetId); return existing ? current.map((item) => item.assetId === asset.assetId ? { ...item, ...asset, checksum: asset.checksum || item.checksum, contentUrl: asset.contentUrl || item.contentUrl } : item) : [asset, ...current]; })} loadAssetMedia={protectedMediaLoader} onImageJobChange={handleImageJobChange} onVideoJobChange={handleVideoJobChange} onH3RunStarted={handleH3RunStarted} onPrevisRunStarted={handleCanvasRunStarted} pipelineApiClient={pipelineClient} pipelineStageContracts={pipelineStageContracts} pipelinePatterns={pipelinePatterns} pipelineIdentities={pipelineIdentities} pipelineRenderProfileId={coreRenderProfiles.find((item) => item.value === selectedCoreProfile && item.bound && item.enabled)?.value ?? coreRenderProfiles.find((item) => item.bound && item.enabled)?.value} pipelineSimulationOnly={simulationAllowed} onPipelineRunChange={handlePipelineRunChange} identityPack={identityPack} h3Assets={h3Assets} patterns={patterns} renderProfiles={coreRenderProfiles} prompt={prompt} setPrompt={setPrompt} onManualGenerate={submit} onOpenLibrary={() => navigateStudio({ view: "core", coreMode: "library" })} onOpenMaterials={() => navigateStudio({ view: "core", coreMode: "library", librarySection: "materials" })} onOpenGallery={openH3Gallery} onOpenSettings={() => navigateStudio({ view: "settings" })} onAssistantStateChange={handleAssistantStateChange} creativeMemoryApiClient={creativeMemoryClient} creativeMemoryGoals={creativeMemoryGoals} currentCreativeMemoryGoalId={currentCreativeMemoryGoal?.goal_id} onCreativeMemoryGoalsChange={setCreativeMemoryGoals} onCurrentCreativeMemoryGoalChange={setCurrentCreativeMemoryGoalId} onOpenCreativeMemory={() => navigateStudio({ view: "core", coreMode: "library", librarySection: "memory" })} allowSimulation={simulationAllowed} subtab={createSubtab} onSubtabChange={changeCreateSubtab} createSurface={createSurface} onCreateSurfaceChange={changeCreateSurface} videoSubtab={videoSubtab} onVideoSubtabChange={changeVideoSubtab} />}
          {view === "advanced" && <AdvancedWorkspace activeSurface={advancedSubtab} onSurfaceChange={changeAdvancedSurface} onBack={() => navigateStudio({ view: "create" })} content={{
            "production-graph": <CanvasWorkspace capabilityClient={llmClient} onOpenRuns={() => setGlobalSheet("queue")} presentation="production-graph" apiClient={canvasClient} imageGenerationApiClient={imageGenerationApiClient} videoApiClient={videoClient} loadAssetMedia={protectedMediaLoader} materials={canvasMaterials} onSelectionAction={handleCanvasSelectionAction} selectionActionCapabilities={canvasSelectionActionCapabilities} projectScopeReady={projectScopeStatus === "ready"} canvasId={selectedCanvasId} initialHydration={selectedCanvasId && selectedCanvasHydration?.canvas.canvasId === selectedCanvasId ? selectedCanvasHydration : undefined} onCanvasChange={handleCanvasChange} onCanvasExit={(navigation = { history: "push" }) => { setSelectedCanvasId(undefined); setSelectedCanvasHydration(undefined); navigateStudio({ view: "advanced", advancedSubtab: "production-graph", canvasId: "", history: navigation.history }); }} onConvertGroupToStoryboard={createStoryboardFromCanvasGroup} onRunStarted={handleCanvasRunStarted} onOpenProductionGraph={(canvasId) => navigateStudio({ view: "advanced", advancedSubtab: "production-graph", canvasId })} onOpen={(target) => {
              if (target === "image") navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" });
              else if (target === "h3") navigateStudio({ view: "create", createSubtab: "video", videoSubtab: "h3", createSurface: "video-director" });
              else if (target === "video") navigateStudio({ view: "create", createSubtab: "video", videoSubtab: "general", createSurface: "video-generate" });
              else if (target === "pipeline") navigateStudio({ view: "advanced", advancedSubtab: "pipeline" });
              else if (target === "gallery" || target === "asset") navigateStudio({ view: "core", coreMode: "library" });
            }} onHandoff={() => { if (transferScope) setHandoffOpen(true); }} />,
            pipeline: <PipelineWorkspace apiClient={pipelineClient} stageContracts={pipelineStageContracts} patterns={pipelinePatterns} identities={pipelineIdentities} renderProfileId={coreRenderProfiles.find((item) => item.value === selectedCoreProfile && item.bound && item.enabled)?.value ?? coreRenderProfiles.find((item) => item.bound && item.enabled)?.value} compositionSources={pipelineCompositionSources} onRunChange={handlePipelineRunChange} />,
            identity: <><CoreImageWorkspace mode="library" identityPack={identityPack} assets={identityAssets} patterns={patterns} jobs={jobs} jobMeta={coreJobMeta} evaluations={evaluations} batchJobIds={coreBatchJobIds} renderProfiles={coreRenderProfiles} selectedProfile={selectedCoreProfile} seeds={coreSeeds} onModeChange={(mode) => { if (mode === "compose") navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); }} onAssetsChange={setIdentityAssets} onPublishIdentityPack={publishIdentityPack} onUploadLibraryAsset={async (file) => { await uploadLibraryAsset(file); }} onProfileChange={setSelectedCoreProfile} onSeedsChange={setCoreSeeds} onGenerateBatch={generateCoreBatch} onOpenPatternEditor={openPatternEditor} onSavePattern={savePattern} onClosePatternEditor={() => setPatternEditorDraft(undefined)} onOpenGallery={() => navigateStudio({ view: "core", coreMode: "library" })} />{patternEditorDraft && <PatternEditor pattern={patternEditorDraft} onSave={savePattern} onClose={() => setPatternEditorDraft(undefined)} />}</>,
            retrieval: <RetrievalView apiClient={retrievalClient} scope={retrievalScope} simulationOnly={simulationAllowed && !retrievalApiClient} onBack={() => navigateStudio({ view: "core", coreMode: "library" })} />,
             diagnostics: <><LabView capabilities={capabilities} onOpenRetrieval={() => changeAdvancedSurface("retrieval")} /><ActivityView videoJobs={videoJobs} pipelineRun={pipelineRun} onOpenRetrieval={() => changeAdvancedSurface("retrieval")} onOpenHandoff={() => setHandoffOpen(true)} onOpenCase={() => navigateStudio({ view: "case" })} loadAssetMedia={protectedMediaLoader} transferAvailable={Boolean(transferScope)} /></>,
          }} />}
          {view === "canvas" && <CanvasWorkspace capabilityClient={llmClient} onOpenRuns={() => setGlobalSheet("queue")} presentation="primary" apiClient={canvasClient} imageGenerationApiClient={imageGenerationApiClient} imageToolsApiClient={imageToolsApiClient} imageToolAssets={libraryAssets} videoApiClient={videoClient} loadAssetMedia={protectedMediaLoader} materials={canvasMaterials} onSelectionAction={handleCanvasSelectionAction} selectionActionCapabilities={canvasSelectionActionCapabilities} projectScopeReady={projectScopeStatus === "ready"} canvasId={selectedCanvasId} initialHydration={selectedCanvasId && selectedCanvasHydration?.canvas.canvasId === selectedCanvasId ? selectedCanvasHydration : undefined} onCanvasChange={handleCanvasChange} onCanvasExit={(navigation = { history: "push" }) => { setSelectedCanvasId(undefined); setSelectedCanvasHydration(undefined); navigateStudio({ view: "canvas", canvasId: "", history: navigation.history }); }} onConvertGroupToStoryboard={createStoryboardFromCanvasGroup} onRunStarted={handleCanvasRunStarted} onOpenProductionGraph={(canvasId) => navigateStudio({ view: "advanced", advancedSubtab: "production-graph", canvasId })} onOpen={(target) => { if (target === "image") navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); else if (target === "h3") navigateStudio({ view: "create", createSubtab: "video", videoSubtab: "h3", createSurface: "video-director" }); else if (target === "video") navigateStudio({ view: "create", createSubtab: "video", videoSubtab: "general", createSurface: "video-generate" }); else if (target === "pipeline") navigateStudio({ view: "advanced", advancedSubtab: "pipeline" }); else if (target === "gallery" || target === "asset") navigateStudio({ view: "core", coreMode: "library" }); }} onHandoff={() => { if (transferScope) setHandoffOpen(true); else navigateStudio({ view: "advanced", advancedSubtab: "diagnostics" }); }} />}
          {view === "settings" && <LLMProviderSettings apiClient={llmSettingsClient} completionSoundEnabled={completionSoundEnabled} onCompletionSoundEnabledChange={setCompletionSoundEnabled} onClose={() => navigateStudio({ view: "create" })} onProviderSettingsChanged={() => llmClient.invalidateRuntime?.()} />}
          {view === "case" && transferScope && <div className="transfer-host"><div className="page-heading transfer-host-heading"><div><p className="eyebrow">{t("app.case.eyebrow", "ACTIVITY / PORTABLE CASE")}</p><h1>{t("app.case.title", "Move a reviewed case safely.")}</h1><p className="heading-copy">{t("app.case.copy", "Export or import a scoped, checksum-pinned bundle with an explicit receipt.")}</p></div><button className="secondary-button" aria-label="Back to Activity" type="button" onClick={() => navigateStudio({ view: "advanced", advancedSubtab: "diagnostics" })}>{t("app.backActivity", "Back to Activity")}</button></div><CaseBundleWorkspace apiClient={caseApiClient} sources={caseSources} scope={transferScope as CaseScope} initialReceiptId={caseReceiptHint} initialImportId={caseImportHint} onReceiptChange={handleCaseReceipt} /></div>}
          {view === "case" && !transferScope && <TransferUnavailable onBack={() => navigateStudio({ view: "advanced", advancedSubtab: "diagnostics" })} />}
           {view === "core" && coreMode === "library" && <LibraryWorkspace identityPacks={identityPacks} sharedCharacterClient={sharedCharacterClient} assistantEditingApiClient={assistantEditingApiClient} canvasApiClient={canvasApiClient} characterCatalogApiClient={characterCatalogApiClient} projectId={projectSession?.projectId} galleryStatus={dataSources.gallery?.status === "ready" ? "ready" : dataSources.gallery?.status === "error" || dataSources.gallery?.status === "stale" ? "error" : "loading"} sequenceApiClient={resolvedSequenceClient} onOpenStoryboard={(id) => navigateStudio({ view: "create", createSurface: "image-sequence", storyboardId: id })} generated={libraryGenerated} generatedDetail={<GalleryView readyJobs={readyJobs} videoJobs={videoJobs} galleryItems={coreGallery} libraryAssets={libraryAssets} h3GalleryContext={h3GalleryContext} pipelineRun={pipelineRun} loadAssetMedia={protectedMediaLoader} imageGenerationApiClient={imageGenerationApiClient} imageTransformApiClient={imageTransformApiClient} onImageTransformCompleted={handleImageTransformCompleted} onBodyRepair={openBodyRepair} onCompose={() => navigateStudio({ view: "create" })} jobMeta={coreJobMeta} evaluations={evaluations} onEvaluate={saveEvaluation} onSavePattern={openPatternEditor} onReroll={reroll} coreClient={coreClient} creativeMemoryApiClient={creativeMemoryClient} creativeMemoryGoal={currentCreativeMemoryGoal} onEvaluationSaved={(evaluation) => setEvaluations((current) => ({ ...current, [evaluation.jobId]: evaluation }))} />} assets={libraryAssets} presets={presetApiClient ? libraryPresetItems : undefined} templates={resolvedSequenceClient ? libraryTemplateItems : undefined} creativeMemory={creativeMemoryClient ? <CreativeMemoryWorkspace apiClient={creativeMemoryClient} goals={creativeMemoryGoals} currentGoalId={currentCreativeMemoryGoal?.goal_id} onGoalsChange={setCreativeMemoryGoals} onCurrentGoalChange={setCurrentCreativeMemoryGoalId} onOpenHistory={(runId) => { if (runId) setSelectedJobId(runId); setQueueHistoryTab("history"); setGlobalSheet("history"); }} /> : undefined} creativeMemoryCount={creativeMemoryGoals.length} iibApiClient={iibApiClient} activeSection={librarySection} onSectionChange={changeLibrarySection} loadAssetMedia={protectedMediaLoader} onOpenCreate={() => navigateStudio({ view: "create" })} onSelectTemplate={(item) => void instantiateTemplate(item)} onUploadAsset={uploadLibraryAsset} onRenameAsset={renameLibraryAsset} imageTransformApiClient={imageTransformApiClient} transformJobClient={coreClient} onImageTransformCompleted={handleImageTransformCompleted} presetApiClient={resolvedPresetClient} variationProgramApiClient={variationProgramApiClient} activePresetIds={activePresetIds} onPresetStackChange={handlePresetStackChange} onPresetChanged={handlePresetChanged} onPresetDeleted={handlePresetDeleted} onSelectPromptComponent={handleSelectPromptComponent} onSelectPreset={() => navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" })} onOpenHelp={openStudioHelp} imageToolsApiClient={imageToolsApiClient} mossCaptionApiClient={mossCaptionApiClient} imageGenerationApiClient={imageGenerationApiClient} onImageToolRunCreated={(runId) => { setSelectedJobId(runId); void reloadQueue(); setQueueHistoryTab("queue"); setGlobalSheet("queue"); }} onImageToolUsePrompt={(nextPrompt) => { setPrompt(nextPrompt); navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); }} onImageToolLoadSettings={(metadata) => { invalidatedMetadataRestoreRef.current.delete(metadata); pendingImageSnapshotRestoreRef.current = undefined; setPendingMetadataRestore(metadata); navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); }} onImageToolUseAsReference={(item, suggestedPrompt) => { const references = galleryReferencePins(item, "library_reference"); if (!references.length) { setNotice("Reference lineage is unavailable for this output."); return; } createCreationArtifact("image", references, suggestedPrompt); }} onImageToolCreateVariation={(item, suggestedPrompt) => { const references = galleryReferencePins(item, "variation_source"); if (!references.length) { setNotice("Reference lineage is unavailable for this output."); return; } createCreationArtifact("image", references, suggestedPrompt); }} hiddenOutputVersionIds={hiddenOutputVersionIds} onSetOutputsHidden={outputVisibilityApiClient ? async (items, hidden) => { const ids = items.map((item) => item.outputVersionId).filter((id): id is string => Boolean(id)); const affected = await outputVisibilityApiClient.setHidden(ids, hidden); setHiddenOutputVersionIds((current) => { const next = new Set(current); affected.forEach((id) => (hidden ? next.add(id) : next.delete(id))); return next; }); } : undefined} onSetOutputsFavorite={async (items, favorite) => { for (const item of items) { if (item.runId) await saveEvaluation(item.runId, { decision: favorite ? "favorite" : "maybe", favorite }); } }} onUseOutputsAsReference={(items) => { const references = items.flatMap((item) => galleryReferencePins(item, "library_reference")); if (!references.length) { setNotice("Reference lineage is unavailable for the selected outputs."); return; } createCreationArtifact("image", references); }} onQueuePromptBatch={(prompts) => { setPendingBatchPrompts(prompts); navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); }} onUseOutputPrompt={(item) => { if (!item.prompt) return; setPrompt(item.prompt); navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); }} />}
          </>}
          </ProjectShell>
        </main>


      </div>
      {styleTuningOpen && styleTuningApiClient && <StyleTuningPanel apiClient={styleTuningApiClient} draft={styleTuningDraft} onNewSession={() => setStyleTuningDraft(styleTuningDraftReaderRef.current?.())} initialSessionId={styleTuningSessionRef.current} onSessionChange={(id) => { styleTuningSessionRef.current = id; if (persistNavigation) { const url = new URL(window.location.href); url.searchParams.set("style_session", id); window.history.replaceState(window.history.state, "", url); } }} loadAssetMedia={protectedMediaLoader} onClose={() => dismissTopmostOverlay()} onUseTags={(tags, negativeTags) => { setPendingStyleTags({ id: crypto.randomUUID(), tags, negativeTags }); dismissTopmostOverlay(); navigateStudio({ view: "create", createSubtab: "compose", createSurface: "image-generate" }); }} />}
      {shortcutsHelpOpen && <ShortcutsHelpDialog open view={view} createSubtab={createSubtab} onClose={dismissTopmostOverlay} />}
      {studioHelpOpen && <StudioHelpDialog open view={view} createSubtab={createSubtab} topic={studioHelpTopic} onTopicChange={setStudioHelpTopic} onClose={dismissTopmostOverlay} />}
      {projectsLandingOpen && <ProjectsLanding scope={projectScope} activity={activitySummary} projects={projectClient ? projects : undefined} projectsLoading={projectClient ? projectsLoading : undefined} projectsError={projectClient ? projectsError : undefined} onRefreshProjects={projectClient ? refreshProjects : undefined} onClose={dismissTopmostOverlay} onOpenProject={handleOpenProject} onCreateProject={projectClient ? handleCreateProject : undefined} />}
      {globalSheet && <div className={`app-sheet-backdrop ${globalSheet === "assistant" && globalSheetTab === "assistant" ? "assistant-dock-backdrop" : ""} ${globalSheet === "queue" || globalSheet === "history" ? "queue-backdrop" : ""}`} role="presentation" onClick={() => { if (globalSheet !== "assistant" || globalSheetTab !== "assistant") dismissTopmostOverlay(); }}><aside role="dialog" aria-modal={globalSheet === "assistant" && globalSheetTab === "assistant" ? undefined : true} className={`app-global-sheet ${globalSheet === "queue" || globalSheet === "history" ? "queue-sheet" : ""}`} aria-label={globalSheet === "queue" ? "Queue" : globalSheet === "history" ? "Queue and History" : "Assistant and Inspector"} onClick={(event) => event.stopPropagation()}>
          {globalSheet === "queue" ? <><div className="app-sheet-heading"><div><p className="eyebrow">{t("app.queue.eyebrow", "QUEUE")}</p><h2 aria-label="Generation progress">{t("app.queue.progress", "Generation progress")}</h2></div><button className="icon-button" aria-label="Close queue sheet" onClick={() => dismissTopmostOverlay()}>×</button></div><QueuePanel jobs={jobs} videoJobs={queuedVideoJobs} h3Queue={activeH3Queue} pipelineRun={pipelineRun} loadAssetMedia={protectedMediaLoader} onCancel={cancel} onRetry={retry} onVideoCancel={cancelVideoJob} onVideoRetry={retryVideoJob} onSelect={setSelectedJobId} selectedJobId={selectedJobId} onReload={reloadQueue} /></> : globalSheet === "history" ? <QueueHistoryPanel queue={queueHistoryQueue} history={queueHistoryHistory} activeTab={queueHistoryTab} onTabChange={setQueueHistoryTab} onClose={() => dismissTopmostOverlay()} /> : <><div className="app-sheet-tabs" role="tablist" aria-label="Assistant and Inspector"><button role="tab" aria-label="Assistant" aria-keyshortcuts="Alt+A" aria-selected={globalSheetTab === "assistant"} onClick={() => setGlobalSheetTab("assistant")}>{t("app.assistant", "Assistant")}</button><button role="tab" aria-label="Inspector" aria-keyshortcuts="Alt+I" aria-selected={globalSheetTab === "inspector"} onClick={() => setGlobalSheetTab("inspector")}>{t("app.inspector", "Inspector")}</button><button role="tab" aria-label="Settings" aria-keyshortcuts="Alt+0" aria-selected={view === "settings"} className="text-button" onClick={() => { setGlobalSheet(undefined); navigateStudio({ view: "settings" }); }}>{t("app.settings", "Settings")}</button><button className="icon-button" aria-label="Close assistant sheet" onClick={() => dismissTopmostOverlay()}>×</button></div>{globalSheetTab === "assistant" ? (assistantEditingApiClient ? <AssistantRevisionSheet previewBinding={view === "create" && !storyboardAssistantTarget ? previewConversation : undefined} client={assistantEditingApiClient} onOpenGeneration={() => { document.querySelector<HTMLElement>('[data-studio-shortcut-action="generate"]')?.focus(); }} onOpenRuns={() => setGlobalSheet("queue")} capabilityClient={llmClient} artifactId={storyboardAssistantTarget?.artifactId ?? assistantArtifactId} media={storyboardAssistantTarget?.media ?? assistantArtifactMedia} currentPrompt={storyboardAssistantTarget?.currentPrompt ?? prompt} onArtifactChange={storyboardAssistantTarget ? handleStoryboardAssistantArtifactHydrated : handleAssistantArtifactHydrated} loadStartOverCanonicalPrompt={!storyboardAssistantTarget && assistantArtifactMedia === "h3" && assistantArtifactId && h3Client ? async () => { const plan = await h3Client.getPlan(assistantArtifactId); return plan.content as unknown as Record<string, unknown>; } : undefined} onOpenSettings={() => navigateStudio({ view: "settings" })} /> : effectiveAssistantPanel?.h3 ? <H3AssistantSheet panel={effectiveAssistantPanel} /> : <AssistantUnavailable onOpenSettings={() => { setGlobalSheet(undefined); navigateStudio({ view: "settings" }); }} />) : <InspectorSheet identityPack={identityPack} patterns={patterns} jobs={jobs} dataSources={dataSources} onOpenRetrieval={() => { setGlobalSheet(undefined); navigateStudio({ view: "advanced", advancedSubtab: "retrieval" }); }} onOpenHandoff={() => { setGlobalSheet(undefined); setHandoffOpen(true); }} onOpenCase={() => { setGlobalSheet(undefined); navigateStudio({ view: "case" }); }} transferAvailable={Boolean(transferScope)} />}</>}
      </aside></div>}
      {handoffOpen && transferScope && <div className="transfer-drawer-backdrop" role="presentation" onClick={() => dismissTopmostOverlay()}><div className="transfer-drawer-host" role="dialog" aria-modal="true" aria-label="External Handoff" onClick={(event) => event.stopPropagation()}><HandoffDrawer apiClient={handoffApiClient} sources={transferSources} scope={transferScope} open onClose={() => dismissTopmostOverlay()} initialReceiptId={handoffReceiptHint} initialImportId={handoffImportHint} onReceiptChange={handleHandoffReceipt} /></div></div>}
      {bodyRepairSourceJob && imageGenerationApiClient && <BodyRepairWorkspace key={`${bodyRepairSourceJob.id}:${bodyRepairSourceJob.outputVersionId}`} sourceJob={bodyRepairSourceJob} apiClient={imageGenerationApiClient} loadAssetMedia={protectedMediaLoader} onJobCreated={handleBodyRepairJobCreated} onClose={() => dismissTopmostOverlay()} />}

      {notice && <div className="toast" role="status"><Icon name="check" size={16} /> {notice}</div>}
    </div>
  );
}

function H3AssistantSheet({ panel }: { panel: AssistantPanelState }) {
  const { t } = useLocale();
  const h3 = panel.h3;
  if (!h3) return <AssistantUnavailable />;
  const h3StatusLabel = h3.status === "Plan queued" ? t("assistant.h3PlanQueued", "Plan queued") : h3.status === "Planning" ? t("assistant.h3Planning", "Planning") : h3.status === "Plan ready" ? t("assistant.h3PlanReady", "Plan ready") : h3.status === "Cancelled" ? t("assistant.h3Cancelled", "Cancelled") : h3.status;
  return <div className="app-sheet-content assistant-sheet-content">
       <p className="eyebrow">{t("assistant.h3Eyebrow", "CONTEXTUAL ASSISTANT / VIDEO")}</p>
      <h2>{t(h3.kind === "base" ? "assistant.h3Base" : "assistant.h3Reference", h3.kind === "base" ? "H3 Base assistant" : "H3 Reference assistant")}</h2>
      <p>{t("assistant.h3Copy", "Typed H3 content stays in review until validation, immutable revision, and explicit workflow confirmation.")}</p>
      <dl className="assistant-context-list"><dt>{t("assistant.request", "Request")}</dt><dd>{h3.request || t("assistant.noRequest", "No request yet")}</dd><dt>{t("assistant.plan", "Plan")}</dt><dd>{h3StatusLabel}</dd><dt>{t("assistant.validation", "Validation")}</dt><dd>{h3.validationValid ? t("assistant.passed", "Passed") : t("assistant.requiredApply", "Required before Apply")}</dd><dt>{t("assistant.workflow", "Workflow")}</dt><dd>{h3.workflowReady ? t("assistant.verifiedSelector", "Verified selector") : t("assistant.unavailableVerified", "Unavailable until verified")}</dd></dl>
      <div className="assistant-sheet-actions"><button className="primary-button" aria-label="Plan H3" onClick={h3.actions.plan} disabled={h3.planReady || h3.status === "Planning" || h3.status === "Plan queued"}>{t("assistant.planH3", "Plan H3")}</button><button className="secondary-button" aria-label="Validate typed content" onClick={h3.actions.validate} disabled={!h3.planReady || h3.status === "Planning"}>{t("assistant.validateTyped", "Validate typed content")}</button><button className="secondary-button" aria-label="Apply immutable revision" onClick={h3.actions.apply} disabled={!h3.validationValid || h3.revisionReady}>{t("assistant.applyImmutable", "Apply immutable revision")}</button></div>
      {h3.revisionReady && <div className="assistant-sheet-actions"><button className="secondary-button" aria-label="Confirm H3 workflow" onClick={h3.actions.confirm} disabled={!h3.applicationStatus || h3.applicationStatus !== "awaiting_confirmation"}>{t("assistant.confirmH3", "Confirm H3 workflow")}</button>{h3.outputReady && <button className="text-button" aria-label="Open linked video output" onClick={h3.actions.openGallery}>{t("assistant.openVideoOutput", "Open linked video output")}</button>}</div>}
       {h3.status === "Plan queued" || h3.status === "Planning" ? <button className="queue-action-button" onClick={h3.actions.cancel} aria-label="Cancel H3 planning">× {t("assistant.cancelPlanning", "Cancel planning")}</button> : null}
       {h3.notice && <p className="assistant-notice" role="status">{h3.notice}</p>}
     </div>;
}

function AssistantUnavailable({ onOpenSettings }: { onOpenSettings?: () => void } = {}) {
  const { t } = useLocale();
  return <div className="app-sheet-content assistant-sheet-content" role="status" aria-label="Assistant capability unavailable">
    <p className="eyebrow">{t("app.assistant", "CONTEXTUAL ASSISTANT")}</p>
    <h2>{t("assistant.unavailableTitle", "Assistant is unavailable")}</h2>
    <p>{t("assistant.unavailableCopy", "The Project Assistant revision service is not connected for this session. Configure a verified Assistant provider in Settings and retry.")}</p>
    {onOpenSettings && <button type="button" className="secondary-button" onClick={onOpenSettings}>{t("app.settings", "Open Settings")}</button>}
  </div>;
}

function InspectorSheet({ identityPack, patterns, jobs, dataSources, onOpenRetrieval, onOpenHandoff, onOpenCase, transferAvailable = false }: { identityPack?: IdentityPack; patterns: PatternDefinition[]; jobs: Job[]; dataSources: Record<string, DataSourceState>; onOpenRetrieval?: () => void; onOpenHandoff?: () => void; onOpenCase?: () => void; transferAvailable?: boolean }) {
  const { t } = useLocale();
  return <div className="app-sheet-content"><p className="eyebrow">{t("app.inspector", "INSPECTOR")}</p><h2>{t("app.inspector.current", "Current workspace")}</h2><dl><dt>{t("app.inspector.identity", "Identity")}</dt><dd>{identityPack?.name ?? t("app.inspector.noIdentity", "No Identity Pack")}</dd><dt>{t("app.inspector.patterns", "Pattern set")}</dt><dd>{patterns.length} {t("app.inspector.directions", "semantic directions")}</dd><dt>{t("app.inspector.queue", "Queue")}</dt><dd>{jobs.length} {t("app.inspector.savedJobs", "saved jobs")}</dd></dl><div className="source-health"><p className="eyebrow">{t("app.inspector.sourceHealth", "SOURCE HEALTH")}</p>{Object.entries(dataSources).map(([source, state]) => <div key={source}><span>{source}</span><small className={state.status === "ready" ? "source-ready" : "source-stale"}>{state.status === "ready" ? t("app.inspector.ready", "Ready") : state.status === "stale" ? t("app.inspector.stale", "Stale · retry available") : t("app.inspector.unavailable", "Unavailable")}</small></div>)}</div>{onOpenRetrieval && <button className="secondary-button" aria-label="Open Retrieval & Analytics" type="button" onClick={onOpenRetrieval}>{t("app.inspector.openRetrieval", "Open Retrieval & Analytics")}</button>}<div className="transfer-sheet-actions" aria-label="Transfer tools"><button className="secondary-button" aria-label="External Handoff" type="button" onClick={onOpenHandoff} disabled={!transferAvailable}>{t("app.inspector.externalHandoff", "External Handoff")}</button><button className="secondary-button" aria-label="Case Bundle" type="button" onClick={onOpenCase} disabled={!transferAvailable}>{t("app.inspector.caseBundle", "Case Bundle")}</button></div>{!transferAvailable && <p className="transfer-unavailable-copy">{t("app.inspector.transferUnavailable", "Transfer tools require an authenticated project and principal scope.")}</p>}</div>;
}


function QueuePanel({ jobs, videoJobs = [], h3Queue, pipelineRun, loadAssetMedia, onCancel, onRetry, onVideoCancel, onVideoRetry, onSelect, selectedJobId, onReload }: { jobs: Job[]; videoJobs?: VideoJob[]; h3Queue?: H3QueueState; pipelineRun?: PipelineRun; loadAssetMedia?: ProtectedMediaLoader; onCancel: (job: Job) => Promise<void>; onRetry: (job: Job) => Promise<void>; onVideoCancel?: (job: VideoJob) => Promise<void>; onVideoRetry?: (job: VideoJob) => Promise<void>; onSelect: (jobId: string) => void; selectedJobId?: string; onReload: () => Promise<void> }) {
  const active = jobs.filter((job) => !["succeeded", "cancelled", "failed", "quarantined"].includes(job.status));
  const complete = jobs.filter((job) => job.status === "succeeded");
  const h3Active = Boolean(h3Queue && h3Queue.status !== "confirmed");
  const h3Ready = Boolean(h3Queue?.outputReady);
  const pipelineActive = Boolean(pipelineRun && !["succeeded", "cancelled", "failed", "quarantined"].includes(pipelineRun.status));
  const pipelineReady = pipelineRun?.status === "succeeded";
  const videoActive = videoJobs.filter(videoJobIsActive);
  const videoReady = videoJobs.filter((job) => job.status === "succeeded");
  const total = jobs.length + videoJobs.length + (h3Queue ? 1 : 0) + (pipelineRun ? 1 : 0);
  const hasItems = total > 0;
  const h3Status = h3Queue?.status === "planning" ? "Planning" : h3Queue?.status === "awaiting_confirmation" ? "Awaiting confirmation" : h3Ready ? "Video ready" : "Video queued";
  return <div className="queue-panel">
    <div className="queue-heading"><div><p className="eyebrow">WORKSPACE</p><h2>Queue</h2></div><span className="queue-total">{total}</span></div>
    <div className="queue-summary"><span><i className="summary-dot active" /> {active.length + videoActive.length + (h3Active ? 1 : 0) + (pipelineActive ? 1 : 0)} active</span><span><i className="summary-dot ready" /> {complete.length + videoReady.length + (h3Ready ? 1 : 0) + (pipelineReady ? 1 : 0)} ready</span></div>
    {!hasItems ? <div className="queue-empty"><div className="queue-empty-icon"><Icon name="queue" size={19} /></div><p>Your queue is quiet.</p><span>Generated previews will appear here with live progress.</span></div> : <div className="queue-list" aria-live="polite">{pipelineRun && <article className="queue-item pipeline-queue-item"><div className="queue-item-main"><div className="queue-thumb"><div className="queue-thumb-gradient" /><span>3S</span></div><div className="queue-item-copy"><div className="queue-item-top"><strong>Three-stage Pipeline</strong><span className={`status-badge ${pipelineReady ? "ready" : pipelineRun.status === "failed" || pipelineRun.status === "quarantined" ? "warning" : "active"}`}><i /> {pipelineReady ? "Output ready" : pipelineRun.status === "cancelled" ? "Cancelled" : pipelineRun.status === "failed" || pipelineRun.status === "quarantined" ? "Needs attention" : "Run in progress"}</span></div><p>Shared Run state across composition, identity, and repair stages.</p><div className="queue-progress"><span style={{ width: pipelineReady ? "100%" : pipelineActive ? "55%" : "0%" }} /></div><div className="queue-item-bottom"><span>{pipelineReady ? "Output linked" : pipelineActive ? "Three stages" : "Review"}</span><span>Pipeline Run</span></div></div></div></article>}{h3Queue && <article className="queue-item h3-queue-item"><div className="queue-item-main"><div className="queue-thumb"><div className="queue-thumb-gradient" /><span>H3</span></div><div className="queue-item-copy"><div className="queue-item-top"><strong>{h3Queue.label}</strong><span className={`status-badge ${h3Ready ? "ready" : "active"}`}><i /> {h3Status}</span></div><p>Video lineage stays linked to the immutable H3 revision.</p><div className="queue-progress"><span style={{ width: h3Ready ? "100%" : h3Active ? "60%" : "0%" }} /></div><div className="queue-item-bottom"><span>{h3Ready ? "Output linked" : h3Active ? "Review required" : "Waiting"}</span><span>Shared video queue</span></div></div></div></article>}{videoJobs.map((job) => <VideoQueueItem key={`video-${job.id}`} job={job} loadAssetMedia={loadAssetMedia} onCancel={onVideoCancel} onRetry={onVideoRetry} />)}{jobs.map((job) => <QueueItem key={job.id} job={job} selected={job.id === selectedJobId} onCancel={onCancel} onRetry={onRetry} onSelect={onSelect} />)}</div>}
    <div className="queue-footer"><button className="text-button" onClick={() => void onReload()}><Icon name="refresh" size={15} /> Reload queue <Icon name="arrow" size={14} /></button></div>
  </div>;
}

function videoStatusCopy(status: VideoJob["status"]): { label: string; tone: "active" | "ready" | "quiet" | "warning" } {
  if (status === "succeeded") return { label: "Output ready", tone: "ready" };
  if (status === "failed" || status === "quarantined") return { label: "Needs attention", tone: "warning" };
  if (status === "cancelled") return { label: "Cancelled", tone: "quiet" };
  if (status === "queued") return { label: "In queue", tone: "active" };
  if (status === "running") return { label: "Rendering", tone: "active" };
  return { label: "Preparing", tone: "active" };
}

function ProtectedPoster({ route, loadAssetMedia }: { route?: string; loadAssetMedia?: ProtectedMediaLoader }) {
  const safeRoute = scopedMediaRoute(route);
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!safeRoute || !loadAssetMedia) { setUrl(undefined); return; }
    let active = true;
    let objectUrl: string | undefined;
    setUrl(undefined);
    void loadAssetMedia(safeRoute).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setUrl(objectUrl);
    }).catch(() => { if (active) setUrl(undefined); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [loadAssetMedia, safeRoute]);
  if (!safeRoute || !loadAssetMedia) return route ? <img src={route} loading="lazy" decoding="async" alt="" /> : <div className="queue-thumb-gradient" />;
  return url ? <img src={url} loading="lazy" decoding="async" alt="" /> : <div className="queue-thumb-gradient" />;
}

function VideoQueueItem({ job, loadAssetMedia, onCancel, onRetry }: { job: VideoJob; loadAssetMedia?: ProtectedMediaLoader; onCancel?: (job: VideoJob) => Promise<void>; onRetry?: (job: VideoJob) => Promise<void> }) {
  const copy = videoStatusCopy(job.status);
  const active = videoJobIsActive(job);
  const poster = scopedMediaRoute(job.output?.posterRoute);
  return <article className="queue-item video-queue-item" data-video-job={job.id}>
    <div className="queue-item-main">
      <div className="queue-thumb"><ProtectedPoster route={poster} loadAssetMedia={loadAssetMedia} /><span>V</span></div>
      <div className="queue-item-copy"><div className="queue-item-top"><strong>{job.label}</strong><span className={`status-badge ${copy.tone}`}><i /> {copy.label}</span></div><p>{job.prompt ?? job.workflow ?? "General Video output"}</p><div className="queue-progress"><span style={{ width: `${Math.max(0, Math.min(100, job.progress))}%` }} /></div><div className="queue-item-bottom"><span>{job.progress > 0 ? `${job.progress}%` : "Waiting"}</span><span>{job.output?.mimeType ?? "Video"}</span></div></div>
    </div>
    <div className="queue-item-actions">{active && onCancel && <button className="queue-action-button" onClick={() => void onCancel(job)} aria-label="Cancel video generation"><Icon name="x" size={14} /></button>}{job.status === "failed" && onRetry && <button className="queue-action-button" onClick={() => void onRetry(job)} aria-label="Retry video generation"><Icon name="refresh" size={14} /></button>}</div>
  </article>;
}

function QueueItem({ job, selected, onCancel, onRetry, onSelect }: { job: Job; selected: boolean; onCancel: (job: Job) => Promise<void>; onRetry: (job: Job) => Promise<void>; onSelect: (jobId: string) => void }) {
  const isActive = ACTIVE_POLL_JOB_STATUSES.has(job.status);
  const copy = isActive && job.cancelRequested ? { label: "Cancelling", tone: "active" } : statusCopy[job.status];
  return <article className={selected ? "queue-item selected" : "queue-item"}>
    <button className="queue-item-main" onClick={() => onSelect(job.id)} aria-label={`Select ${copy.label.toLowerCase()} generation`}><div className="queue-thumb"><div className="queue-thumb-gradient" /><span>{job.profile.slice(0, 2).toUpperCase()}</span></div><div className="queue-item-copy"><div className="queue-item-top"><strong>{job.profile.replace(/-/g, " ")}</strong><span className={`status-badge ${copy.tone}`}><i /> {copy.label}</span></div><p>{job.prompt}</p>{imageGenerationErrorMessage(job.errorCode) && <p className="form-error" role="alert">{imageGenerationErrorMessage(job.errorCode)}</p>}<div className="queue-progress"><span style={{ width: `${job.progress}%` }} /></div><div className="queue-item-bottom"><span>{job.progress > 0 ? `${job.progress}%` : "Waiting"}</span>{job.seed !== undefined && <span>Seed {job.seed}</span>}</div></div></button>
    <div className="queue-item-actions">{isActive && !job.cancelRequested && <button className="queue-action-button" onClick={() => void onCancel(job)} aria-label="Cancel generation"><Icon name="x" size={14} /></button>}{job.status === "failed" && <button className="queue-action-button" onClick={() => void onRetry(job)} aria-label="Retry generation"><Icon name="refresh" size={14} /></button>}{job.status === "succeeded" && <button className="queue-action-button" onClick={() => onSelect(job.id)} aria-label="Open generated preview"><Icon name="arrow" size={14} /></button>}</div>
  </article>;
}

export function H3VideoOutput({ context, loadAssetMedia }: { context: H3GalleryContext; loadAssetMedia?: (contentUrl: string) => Promise<Blob> }) {
  const [mediaError, setMediaError] = useState(false);
  const [mediaUrl, setMediaUrl] = useState(loadAssetMedia ? "" : context.assetRoute);
  useEffect(() => {
    setMediaError(false);
    // Never retain a prior lineage's playable URL while the new protected
    // asset is resolving. This prevents a one-frame flash of the old output.
    setMediaUrl("");
    if (!loadAssetMedia) { setMediaUrl(context.assetRoute); return; }
    if (!context.assetRoute) { setMediaError(true); return; }
    let active = true;
    let objectUrl: string | undefined;
    void loadAssetMedia(context.assetRoute).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setMediaUrl(objectUrl);
    }).catch(() => { if (active) setMediaError(true); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [context.applicationId, context.runId, context.outputVersionId, context.assetRoute, loadAssetMedia]);
  if (mediaError) return <div className="h3-video-error" role="alert"><strong>Video media is temporarily unavailable.</strong><span>The completed Run remains in Activity; retry after refreshing the scoped output.</span></div>;
  if (!mediaUrl) return <div className="h3-video-error" role="status"><strong>Loading protected video…</strong><span>The scoped media receipt is being resolved.</span></div>;
  return <video controls preload="metadata" src={mediaUrl} aria-label="H3 generated video" onError={() => setMediaError(true)} />;
}

function GalleryView({ readyJobs, videoJobs, galleryItems, libraryAssets, h3GalleryContext, pipelineRun, loadAssetMedia, imageGenerationApiClient, imageTransformApiClient, onImageTransformCompleted, onBodyRepair, onCompose, jobMeta, evaluations, onEvaluate, onSavePattern, onReroll, coreClient, creativeMemoryApiClient, creativeMemoryGoal, onEvaluationSaved }: { readyJobs: Job[]; videoJobs: VideoJob[]; galleryItems: CoreGalleryItem[]; libraryAssets: LibraryAsset[]; h3GalleryContext?: H3GalleryContext; pipelineRun?: PipelineRun; loadAssetMedia?: ProtectedMediaLoader; imageGenerationApiClient?: ImageGenerationApiClient; imageTransformApiClient?: ImageTransformApiClient; onImageTransformCompleted?: () => void | Promise<void>; onBodyRepair: (job: Job) => void; onCompose: () => void; jobMeta: Record<string, CoreJobMeta>; evaluations: Record<string, EvaluationInput>; onEvaluate: (jobId: string, patch: Partial<EvaluationInput>) => Promise<void>; onSavePattern: (job?: Job) => void; onReroll: (job: Job) => Promise<void>; coreClient: CoreStudioApiClient; creativeMemoryApiClient?: CreativeMemoryApiClient; creativeMemoryGoal?: CreativeMemoryGoal; onEvaluationSaved: (evaluation: EvaluationInput) => void }) {
  const groups = Array.from(new Set(readyJobs.map((job) => jobMeta[job.id]?.patternName ?? "Saved previews")));
  const assetsById = useMemo(() => new Map(libraryAssets.map((asset) => [asset.assetId, asset])), [libraryAssets]);
  const [selectedTransformAssetIds, setSelectedTransformAssetIds] = useState<Set<string>>(new Set());
  const [transformSources, setTransformSources] = useState<ImageTransformSource[]>();
  const mediaFor = (job: Job): GalleryMediaItem => {
    const asset = job.assetId ? assetsById.get(job.assetId) : undefined;
    const mediaType = job.outputKind === "image" ? "picture" : job.outputKind ?? asset?.mediaType;
    return { id: job.id, outputVersionId: job.outputVersionId, assetId: job.assetId, sourceType: "core", title: job.prompt, eyebrow: jobMeta[job.id]?.patternName ?? job.profile.replace(/-/g, " "), status: "Ready", stage: "final", meta: [...(job.seed === undefined ? [] : [`Seed ${job.seed}`]), evaluationSummary(evaluationForImage(job, evaluations))], mediaType, mimeType: asset?.mimeType, thumbnailUrl: job.output?.thumbnailRoute ?? asset?.thumbnailUrl, posterUrl: job.output?.posterRoute ?? asset?.posterUrl, contentUrl: job.output?.assetRoute ?? asset?.contentUrl, label: mediaType === "video" ? "Generated video" : "Generated output", seed: job.seed, createdAt: job.createdAt };
  };
  const videoMediaItems = videoJobs.map((job): GalleryMediaItem => ({ id: `video:${job.id}`, sourceType: "video", title: job.label, eyebrow: "General Video", status: videoStatusCopy(job.status).label, stage: "video", meta: [`${job.progress}%`, job.output?.mimeType ?? "video", ...(job.output?.durationMs ? [`${Math.round(job.output.durationMs / 1000)}s`] : []), ...(job.output?.fps ? [`${job.output.fps} fps`] : []), ...(job.output?.codec ? [job.output.codec] : []), ...(job.output?.hasAudio === true ? ["audio"] : job.output?.hasAudio === false ? ["no audio"] : []), ...(job.output?.posterMode ? [`Poster ${job.output.posterMode}`] : [])], mediaType: "video", mimeType: job.output?.mimeType ?? "video/mp4", thumbnailUrl: job.output?.posterRoute, posterUrl: job.output?.posterRoute, contentUrl: job.output?.assetRoute, label: job.output?.label ?? "Generated video", children: <p className="lineage-note">{job.provenance?.join(" ? ") ?? "General Video shared Run output"}</p> }));
  const readyOutputKeys = new Set(readyJobs.flatMap((job) => [job.id, job.outputVersionId, job.assetId].filter((value): value is string => Boolean(value))));
  const historyMediaItems = galleryItems.filter((item) => !readyOutputKeys.has(item.id) && !(item.outputVersionId && readyOutputKeys.has(item.outputVersionId)) && !(item.assetId && readyOutputKeys.has(item.assetId))).map((item) => {
    const asset = item.assetId ? assetsById.get(item.assetId) : undefined;
    return { id: item.id, outputVersionId: item.outputVersionId, assetId: item.assetId, sourceType: "history", title: "Immutable output", eyebrow: "Gallery history", status: item.decision ?? "Not evaluated", stage: item.stage, meta: [item.stage, item.favorite ? "Favorite" : "Review"], mediaType: item.mediaType ?? asset?.mediaType, mimeType: item.mimeType ?? asset?.mimeType, thumbnailUrl: item.thumbnailUrl ?? asset?.thumbnailUrl, posterUrl: item.posterUrl ?? asset?.posterUrl, contentUrl: item.contentUrl ?? asset?.contentUrl, label: item.mediaType === "video" ? "Saved video" : "Saved output" } satisfies GalleryMediaItem;
  });
  // Keep server-backed history visible when a fresh local Run is ready. The
  // previous conditional hid all historical outputs as soon as one ready job
  // existed, which made Library/Gallery appear to lose data after generation.
  const baseMediaItems = [...readyJobs.map(mediaFor), ...historyMediaItems];
  const mediaItems = [...baseMediaItems, ...videoMediaItems];
  const transformableMedia = mediaItems.flatMap((item) => {
    const source = imageTransformSource(item);
    return source ? [{ item, source }] : [];
  });
  const transformSourcesById = new Map(transformableMedia.map(({ source }) => [source.assetId, source]));
  const selectedTransformSources = Array.from(selectedTransformAssetIds).flatMap((assetId) => {
    const source = transformSourcesById.get(assetId);
    return source ? [source] : [];
  });
  const toggleTransformOutput = (assetId: string) => setSelectedTransformAssetIds((current) => {
    const next = new Set(current);
    if (next.has(assetId)) next.delete(assetId); else next.add(assetId);
    return next;
  });
  const transformControls = (source: ImageTransformSource) => <div className="image-transform-card-controls" onClick={(event) => event.stopPropagation()}>
    <label className="image-transform-select"><input type="checkbox" aria-label={"Select " + source.label + " for transform"} checked={selectedTransformAssetIds.has(source.assetId)} onChange={() => toggleTransformOutput(source.assetId)} />Select</label>
    <button type="button" className="secondary-button tiny" onClick={() => setTransformSources([source])}>Transform</button>
  </div>;
  const renderCard = (item: GalleryMediaItem, index: number) => {
    if (item.sourceType !== "core") {
      const videoJob = item.sourceType === "video" ? videoJobs.find((candidate) => `video:${candidate.id}` === item.id) : undefined;
       const videoEvaluation = videoJob ? evaluationForVideo(videoJob, evaluations) : undefined;
      const historyJob = item.mediaType === "picture" && item.outputVersionId ? {
        id: item.id,
        status: "succeeded" as const,
        progress: 100,
        prompt: item.title,
        profile: "Gallery history",
        seed: typeof item.seed === "number" ? item.seed : undefined,
        createdAt: item.createdAt ?? new Date().toISOString(),
        outputVersionId: item.outputVersionId,
        assetId: item.assetId,
        outputKind: "image" as const,
        output: item.contentUrl ? { assetRoute: item.contentUrl, width: item.width ?? 0, height: item.height ?? 0, label: item.label ?? "Saved output" } : undefined,
      } satisfies Job : undefined;
      const bodyRepairEnabled = Boolean(imageGenerationApiClient && historyJob && isBodyRepairSourceJob(historyJob));
      const transformSource = imageTransformApiClient ? imageTransformSource(item) : undefined;
      const videoEvaluationActions = videoJob?.status === "succeeded" ? <div className="gallery-video-evaluation" aria-label="Video evaluation"><div className="gallery-card-meta"><span>{evaluationSummary(videoEvaluation)}</span></div><EvaluationControls evaluation={videoEvaluation} onDecision={(decision) => void onEvaluate(videoJob.id, { decision })} onFavorite={() => void onEvaluate(videoJob.id, { favorite: !videoEvaluation?.favorite })} onWinner={() => void onEvaluate(videoJob.id, { winner: true })} /><EvaluationDimensions evaluation={videoEvaluation} onSave={(dimensions) => void onEvaluate(videoJob.id, { dimensions })} /><EvaluationNotes evaluation={videoEvaluation} onSave={(notes) => void onEvaluate(videoJob.id, { notes })} /></div> : null;
      const historyActions = <>{item.children}{videoEvaluationActions}{transformSource && transformControls(transformSource)}{bodyRepairEnabled && <div className="gallery-card-actions"><button type="button" className="secondary-button tiny" onClick={() => onBodyRepair(historyJob!)}>Body Repair</button></div>}</>;
      const historyItem = { ...item, children: historyActions };
      return <div key={item.id} className={"image-transform-selectable " + (transformSource && selectedTransformAssetIds.has(transformSource.assetId) ? "is-transform-selected" : "")}><GalleryMediaCard item={historyItem} loadAssetMedia={loadAssetMedia} /></div>;
    }
    const job = readyJobs.find((candidate) => candidate.id === item.id);
    if (!job) return null;
    const evaluation = evaluationForImage(job, evaluations);
    const lineage = jobMeta[job.id]?.parentJobId ? readyJobs.find((parent) => parent.id === jobMeta[job.id]?.parentJobId) : undefined;
    const bodyRepairEnabled = Boolean(imageGenerationApiClient && isBodyRepairSourceJob(job));
    const transformSource = imageTransformApiClient ? imageTransformSource(item) : undefined;
    return <article key={job.id} className={`gallery-card panel-card ${transformSource && selectedTransformAssetIds.has(transformSource.assetId) ? "is-transform-selected" : ""}`.trim()} data-gallery-card={job.id}><AssetMediaPreview item={item} className={`gallery-art gallery-tone-${index % 3}`} loadAssetMedia={loadAssetMedia} /><div className="gallery-card-copy"><div><p className="eyebrow">{item.eyebrow}</p><h3>{item.title.slice(0, 52)}{item.title.length > 52 ? "..." : ""}</h3></div><span className="status-badge ready">Ready</span></div><div className="gallery-card-meta">{job.seed !== undefined && <span>Seed {job.seed}</span>}<span>{evaluationSummary(evaluation)}</span></div>{lineage && lineage.seed !== undefined && job.seed !== undefined && <p className="lineage-note">Seed-only child - changed seed {lineage.seed} to {job.seed}; prompt and profile unchanged</p>}<EvaluationControls evaluation={evaluation} onDecision={(decision) => void onEvaluate(job.id, { decision })} onFavorite={() => void onEvaluate(job.id, { favorite: !evaluation?.favorite })} onWinner={() => void onEvaluate(job.id, { winner: true })} /><EvaluationDimensions evaluation={evaluation} onSave={(dimensions) => void onEvaluate(job.id, { dimensions })} /><EvaluationNotes evaluation={evaluation} onSave={(notes) => void onEvaluate(job.id, { notes })} />{transformSource && transformControls(transformSource)}<div className="gallery-card-actions"><button className="secondary-button tiny" onClick={() => onSavePattern(job)}>Save as Pattern</button><button className="secondary-button tiny" disabled={job.seed === undefined} aria-describedby={job.seed === undefined ? `reroll-seed-unavailable-${job.id}` : undefined} onClick={() => void onReroll(job)}>Seed-only reroll</button>{job.seed === undefined && <span id={`reroll-seed-unavailable-${job.id}`} className="form-hint">Seed-only reroll is unavailable because the original seed was not provided.</span>}{bodyRepairEnabled && <button type="button" className="secondary-button tiny" onClick={() => onBodyRepair(job)}>Body Repair</button>}</div></article>;
  };
  return <>
    <section className="page-heading gallery-heading"><div><p className="eyebrow">PERSONAL STUDIO / GALLERY</p><h1>Keep the good directions. <InlineHelp label="Gallery">Review each output as a contact sheet, save a semantic Pattern, and keep the lineage visible in human language.</InlineHelp></h1></div><button className="primary-button small" onClick={onCompose}><Icon name="plus" size={15} /> New preview</button></section>
    <CompareEvaluationPanel galleryItems={galleryItems} apiClient={coreClient} loadAssetMedia={loadAssetMedia} imageGenerationApiClient={imageGenerationApiClient} onEvaluationSaved={onEvaluationSaved} creativeMemoryApiClient={creativeMemoryApiClient} creativeMemoryGoal={creativeMemoryGoal} />
    {h3GalleryContext?.outputReady && h3GalleryContext.assetRoute && <section className="h3-gallery-lineage panel-card" aria-label="Linked H3 video output"><div className="h3-video-output"><H3VideoOutput key={`${h3GalleryContext.applicationId}:${h3GalleryContext.runId}:${h3GalleryContext.outputVersionId}:${h3GalleryContext.assetRoute}`} context={h3GalleryContext} loadAssetMedia={loadAssetMedia} /><div><p className="eyebrow">VIDEO OUTPUT / H3</p><h2>Video output ready <InlineHelp label="Video output ready">The completed media stays linked to its immutable H3 revision, verified workflow application, and shared Run.</InlineHelp></h2></div></div><div className="h3-gallery-lineage-meta"><span className="status-badge ready">Output ready</span><span>{h3GalleryContext.purpose === "h3_reference" ? "Reference assistant" : "Base assistant"}</span><span>Immutable revision</span><span>Verified workflow</span>{h3GalleryContext.createdAt && <span>{new Date(h3GalleryContext.createdAt).toLocaleDateString()}</span>}</div></section>}
    {pipelineRun && <section className="pipeline-gallery-lineage panel-card" aria-label="Linked Pipeline output"><div><p className="eyebrow">OUTPUT / THREE-STAGE PIPELINE</p><h2>{pipelineRun.status === "succeeded" ? "Pipeline output ready" : "Pipeline Run in progress"} <InlineHelp label="Three-stage Pipeline">Composition, identity, and repair remain linked through one shared Run state.</InlineHelp></h2></div><div className="h3-gallery-lineage-meta"><span className={`status-badge ${pipelineRun.status === "succeeded" ? "ready" : pipelineRun.status === "failed" || pipelineRun.status === "quarantined" ? "warning" : "active"}`}>{pipelineRun.status === "succeeded" ? "Output linked" : pipelineRun.status === "cancelled" ? "Cancelled" : "Review stages"}</span><span>Immutable stage receipts</span></div></section>}
    {readyJobs.length > 0 && <section className="contact-sheet-section"><div className="section-heading"><div><p className="eyebrow">PATTERN GROUPS</p><h2>Contact sheets</h2></div><span className="section-meta">{Math.max(readyJobs.length, galleryItems.length)} outputs - {groups.length} pattern{groups.length === 1 ? "" : "s"}</span></div>{groups.map((group) => <article className="contact-sheet panel-card" key={group}><div className="contact-sheet-heading"><div><h3>{group} <InlineHelp label="Contact sheet">Compare the two seeds without changing the source output.</InlineHelp></h3></div><span className="status-badge quiet">Pattern group</span></div><div className="contact-sheet-grid">{readyJobs.filter((job) => (jobMeta[job.id]?.patternName ?? "Saved previews") === group).map((job, index) => <div className="contact-sheet-tile" key={job.id}><div className={`gallery-art gallery-tone-${index % 3}`}>{job.seed !== undefined && <span>Seed {job.seed}</span>}</div><div><strong>{evaluationSummary(evaluationForImage(job, evaluations))}</strong><small>{jobMeta[job.id]?.parentJobId ? "Seed-only child" : "Original preview"}</small></div></div>)}</div></article>)}</section>}
    {imageTransformApiClient && transformableMedia.length > 0 && <div className="image-transform-selection-bar" role="toolbar" aria-label="Generated image transform selection"><strong>{selectedTransformSources.length ? `${selectedTransformSources.length} image${selectedTransformSources.length === 1 ? "" : "s"} selected` : "Select generated images to transform"}</strong><div className="image-transform-selection-actions"><button type="button" className="text-button tiny" onClick={() => setSelectedTransformAssetIds(new Set(transformableMedia.map(({ source }) => source.assetId)))}>Select all images</button>{selectedTransformSources.length > 0 && <><button type="button" className="text-button tiny" onClick={() => setSelectedTransformAssetIds(new Set())}>Clear</button><button type="button" className="secondary-button tiny" onClick={() => setTransformSources(selectedTransformSources)}>Transform selected</button></>}</div></div>}
    {mediaItems.length > 0 && <section className="gallery-virtual-section" aria-label="Gallery outputs"><div className="section-heading"><div><p className="eyebrow">ASSET OUTPUTS</p><h2>{readyJobs.length ? "Ready previews" : "Gallery history"}</h2></div><span className="section-meta">{mediaItems.length} output{mediaItems.length === 1 ? "" : "s"} · thumbnails load on demand</span></div><VirtualizedGalleryGrid items={mediaItems} renderItem={renderCard} /> </section>}
    {mediaItems.length === 0 && <section className="gallery-empty"><div className="empty-icon"><Icon name="gallery" size={19} /></div><h2>No saved previews yet. <InlineHelp label="No saved previews yet">Start with a prompt and your first direction will show up here.</InlineHelp></h2><button className="secondary-button" onClick={onCompose}>Open Compose <Icon name="arrow" size={15} /></button></section>}
    {transformSources && imageTransformApiClient && <ImageTransformDialog key={transformSources.map((source) => source.assetId).join(":")} sources={transformSources} apiClient={imageTransformApiClient} jobClient={coreClient} onCompleted={async () => { await onImageTransformCompleted?.(); setSelectedTransformAssetIds(new Set()); }} onClose={() => setTransformSources(undefined)} />}
  </>;
}

function EvaluationNotes({ evaluation, onSave }: { evaluation?: EvaluationInput; onSave: (notes: string) => void }) {
  const [notes, setNotes] = useState(evaluation?.notes ?? "");
  return <label className="evaluation-notes">Evaluation notes<input aria-label="Evaluation notes for this preview" value={notes} placeholder="Why does this direction work?" onChange={(event) => setNotes(event.target.value)} onBlur={() => onSave(notes)} /></label>;
}

export function EvaluationDimensions({ evaluation, onSave }: { evaluation?: EvaluationInput; onSave: (dimensions: EvaluationInput["dimensions"]) => void }) {
  const dimensions = evaluation?.dimensions ?? {};
  const valueFor = (dimension: "identity" | "composition" | "lighting") => {
    const value = dimensions[dimension];
    return typeof value === "number" && Number.isFinite(value) ? value : 0;
  };
  const hasValue = (dimension: "identity" | "composition" | "lighting") => typeof dimensions[dimension] === "number" && Number.isFinite(dimensions[dimension]);
  return <fieldset className="evaluation-dimensions"><legend>Quality dimensions</legend>{(["identity", "composition", "lighting"] as const).map((dimension) => <label key={dimension}>{dimension}<input aria-label={`${dimension} quality`} type="range" min="0" max="1" step="0.1" value={valueFor(dimension)} onChange={(event) => onSave({ ...dimensions, [dimension]: Number(event.target.value) })} /><output>{hasValue(dimension) ? `${Math.round(valueFor(dimension) * 100)}%` : "未採点"}</output></label>)}</fieldset>;
}

function ActivityView({ videoJobs = [], pipelineRun, onOpenRetrieval, onOpenHandoff, onOpenCase, loadAssetMedia, transferAvailable }: { videoJobs?: VideoJob[]; pipelineRun?: PipelineRun; onOpenRetrieval: () => void; onOpenHandoff: () => void; onOpenCase: () => void; loadAssetMedia?: ProtectedMediaLoader; transferAvailable: boolean }) {
  const { t } = useLocale();
  return <div className="activity-integrated-view">{videoJobs.length > 0 && <section className="integration-card panel-card video-activity-card" aria-label="General Video activity"><div><p className="eyebrow">ACTIVITY / GENERAL VIDEO</p><h2>{t("app.activity.videoTitle", "Video outputs and provenance")} <InlineHelp label={t("app.activity.videoTitle", "Video outputs and provenance")}>{t("app.activity.videoCopy", "Queued and completed General Video Runs remain visible after Create is unmounted.")}</InlineHelp></h2></div><div className="video-activity-list">{videoJobs.slice(0, 5).map((job) => { const copy = videoStatusCopy(job.status); const content = scopedMediaRoute(job.output?.assetRoute); const poster = scopedMediaRoute(job.output?.posterRoute); return <article className="video-activity-item" key={job.id} data-video-job={job.id}><div className="video-activity-summary"><strong>{job.label}</strong><span className={`status-badge ${copy.tone}`}>{copy.label} · {job.progress}%</span><small>{job.workflow ?? "General Video"} · {job.updatedAt}</small></div>{content && <div className="video-activity-output"><ProtectedVideo assetRoute={content} posterRoute={poster} label={`${job.label} output`} loadAssetMedia={loadAssetMedia} /><small>{[job.output?.durationMs && `${Math.round(job.output.durationMs / 1000)}s`, job.output?.fps && `${job.output.fps} fps`, job.output?.codec, job.output?.hasAudio === true ? "Audio" : job.output?.hasAudio === false ? "No audio" : undefined, job.output?.mimeType].filter(Boolean).join(" · ")}</small><small>{job.provenance?.join(" · ") ?? "Shared Run provenance"}</small></div>}</article>; })}</div></section>}<section className="integration-card panel-card" aria-label="Retrieval and pipeline activity"><div><p className="eyebrow">{t("app.activity.eyebrow", "SHARED PROJECTIONS")}</p><h2>{t("app.retrieval.title", "Retrieval & Analytics")}</h2></div><div className="integration-actions"><button className="secondary-button" aria-label="Open Retrieval" type="button" onClick={onOpenRetrieval}>{t("app.openRetrieval", "Open Retrieval")}</button><button className="secondary-button" aria-label="Open Analytics" type="button" onClick={onOpenRetrieval}>{t("app.openAnalytics", "Open Analytics")}</button></div>{pipelineRun && <p className="integration-run-note">{t("app.activity.pipelineCopy", "Three-stage Pipeline activity is linked to the shared Run and appears in Queue / Gallery.")}</p>}</section><section className="integration-card panel-card" aria-label="Transfer and portable case activity"><div><p className="eyebrow">{t("app.activity.transferEyebrow", "REVIEWED TRANSFER")}</p><h2>{t("app.activity.transferTitle", "Handoff & Case Bundle")} <InlineHelp label={t("app.activity.transferTitle", "Handoff & Case Bundle")}>{t("app.activity.transferCopy", "Preview redacted sources, confirm explicitly, then recover receipts and imported records after reload.")}</InlineHelp></h2></div><div className="integration-actions"><button className="secondary-button" aria-label="Open Handoff" type="button" onClick={onOpenHandoff} disabled={!transferAvailable}>{t("app.activity.openHandoff", "Open Handoff")}</button><button className="primary-button" aria-label="Open Case Bundles" type="button" onClick={onOpenCase} disabled={!transferAvailable}>{t("app.activity.openCase", "Open Case Bundles")}</button></div>{!transferAvailable && <p className="integration-run-note">{t("app.activity.scopeUnavailable", "Authenticated transfer scope is unavailable.")}</p>}</section></div>;
}

function TransferUnavailable({ onBack }: { onBack: () => void }) {
  const { t } = useLocale();
  return <section className="page-heading"><div><p className="eyebrow">{t("app.transferUnavailable.eyebrow", "TRANSFER UNAVAILABLE")}</p><h1>{t("app.transferUnavailable.title", "Connect an authenticated project.")}</h1><p className="heading-copy">{t("app.transferUnavailable.copy", "The server must issue workspace, project, and principal scope before Handoff or Case operations can be prepared.")}</p></div><button className="secondary-button" aria-label="Back to Activity" type="button" onClick={onBack}>{t("app.backActivity", "Back to Activity")}</button></section>;
}

function RetrievalView({ apiClient, scope, simulationOnly, onBack }: { apiClient: RetrievalApiClient; scope: RetrievalScope; simulationOnly: boolean; onBack: () => void }) {
  const { t } = useLocale();
  return <div className="retrieval-host"><div className="page-heading retrieval-host-heading"><div><p className="eyebrow">{t("app.retrieval.eyebrow", "ACTIVITY / RETRIEVAL")}</p><h1>{t("app.retrieval.pageTitle", "Learn from evaluated outputs.")} <InlineHelp label={t("app.retrieval.pageTitle", "Learn from evaluated outputs.")}>{t("app.retrieval.pageCopy", "Search and analytics share the same scoped projection as Gallery and Queue.")}</InlineHelp></h1></div><div className="retrieval-host-actions"><span className={simulationOnly ? "simulation-badge" : "verified-badge"}>{simulationOnly ? t("app.simulationOnly", "Simulation only") : t("app.sharedProjection", "Shared API projection")}</span><button className="secondary-button" aria-label="Back to Activity" type="button" onClick={onBack}>{t("app.backActivity", "Back to Activity")}</button></div></div><RetrievalWorkspace apiClient={apiClient} scope={scope} /></div>;
}

function LabView({ capabilities, onOpenRetrieval }: { capabilities: Capability[]; onOpenRetrieval?: () => void }){
  const readyCount = capabilities.filter(isCapabilityReady).length;
  const fallbackCapabilities: Capability[] = [
    { key: "image", label: "Image generation", enabled: false, verification: "unverified" },
    { key: "batch", label: "Batch variations", enabled: false, verification: "unverified" },
    { key: "reference", label: "Reference binding", enabled: false, verification: "unverified" },
    { key: "video", label: "Video generation", enabled: false, verification: "blocked" },
  ];
  const visibleCapabilities = capabilities.length ? capabilities : fallbackCapabilities;
  const overviewTone = readyCount > 0 ? "ready" : "warning";
  return <>
    <section className="page-heading"><div><p className="eyebrow">PERSONAL STUDIO / LAB</p><h1>Know what is ready. <InlineHelp label="Runtime capabilities">Capabilities are reported by the Studio API, so the same truth travels with you from desktop to mobile.</InlineHelp></h1></div></section>
    <section className="lab-overview panel-card"><div className="lab-orb"><Icon name="spark" size={22} /></div><div><p className="eyebrow">RUNTIME CAPABILITIES</p><h2>{readyCount} of {visibleCapabilities.length} tools verified and ready</h2><p>Unverified and simulated runtimes stay out of the picker until evidence is verified.</p></div><span className={`status-badge ${overviewTone}`}><Icon name={readyCount > 0 ? "check" : "x"} size={13} /> {readyCount > 0 ? "Verified evidence" : "Evidence gated"}</span></section>
    <section className="capability-grid">{visibleCapabilities.map((capability) => { const ready = isCapabilityReady(capability); const stateLabel = ready ? "Ready" : capability.verification === "fake" ? "Unavailable - simulation only" : capability.verification === "blocked" ? "Blocked" : "Unavailable"; const stateClass = ready ? "enabled" : capability.verification === "blocked" ? "blocked" : "unavailable"; return <article key={capability.key} className="capability-card panel-card"><div className={ready ? "capability-icon enabled" : "capability-icon"}><Icon name={capability.key === "image" ? "spark" : capability.key === "batch" ? "queue" : capability.key === "reference" ? "gallery" : "lab"} size={18} /></div><div><h3>{capability.label}</h3><p>{capability.note ?? "Capability status is not available."}</p></div><span className={`capability-state ${stateClass}`}>{stateLabel}</span></article>; })}</section>
    <section className="integration-card panel-card" aria-label="Lab retrieval tools"><div><p className="eyebrow">EVALUATION PROJECTION</p><h2>Retrieval &amp; Analytics <InlineHelp label="Evaluation projection">Inspect Good, Maybe, Needs Revision, Reject, and quarantine outcomes without exposing internal transport details.</InlineHelp></h2></div>{onOpenRetrieval && <div className="integration-actions"><button className="secondary-button" type="button" onClick={onOpenRetrieval}>Open Retrieval</button><button className="primary-button" type="button" onClick={onOpenRetrieval}>Open Analytics</button></div>}</section>
  </>;
}

function coreMetaForJob(job: Job, index: number): CoreJobMeta {
  return {
    patternId: job.patternVersionId ?? job.id,
    patternName: job.profile,
    seed: job.seed,
    batchIndex: index,
    batchId: job.batchId,
    batchItemId: job.batchItemId,
    patternVersionId: job.patternVersionId,
    coreTransport: true,
    parentJobId: job.parentJobId,
  };
}

function compareRunTimestamps(left: string, right: string): number {
  const milliseconds = Date.parse(left) - Date.parse(right);
  if (milliseconds !== 0) return milliseconds;
  // The API can publish several changes within one millisecond.
  const fraction = (value: string) => Number(`0.${/\.(\d+)/.exec(value)?.[1] ?? "0"}`);
  return fraction(left) - fraction(right);
}

function mergeJob(current: Job | undefined, incoming: Job): Job {
  if (!current) return incoming;
  if (current.updatedAt && incoming.updatedAt && compareRunTimestamps(incoming.updatedAt, current.updatedAt) < 0) return current;
  const keepPrompt = incoming.promptIsPlaceholder && !current.promptIsPlaceholder;
  return {
    ...current,
    ...incoming,
    prompt: keepPrompt ? current.prompt : incoming.prompt,
    promptIsPlaceholder: keepPrompt ? current.promptIsPlaceholder : incoming.promptIsPlaceholder,
    seed: incoming.seed ?? current.seed,
  };
}

function mergeJobs(current: Job[], incoming: Job[]): Job[] {
  const byId = new Map(current.map((job) => [job.id, job]));
  incoming.forEach((job) => byId.set(job.id, mergeJob(byId.get(job.id), job)));
  return Array.from(byId.values()).sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export function App(props: ComponentProps<typeof AppContent>) {
  return <LocaleProvider><PromptAssistProvider value={{ tagDictionary: props.tagDictionaryApiClient, weightSyntax: "a1111" }}><AppContent {...props} /></PromptAssistProvider></LocaleProvider>;
}

export default App;
