import type { SharedCharacterClient } from "./api/sharedCharacterClient";
import type { CharacterCatalogApiClient } from "./api/characterCatalogClient";
import type { CanvasApiClient } from "./api/canvasTypes";
import type { MossCaptionApiClient } from "./api/mossCaptionTypes";
import { maskedEditIssue, requestsMaskedEdit } from "./conversation/localEdit";
import type { StyleTuningDraft } from "./api/styleTuningTypes";
import { useImageGenerationStage, type ImageJobChangeMeta } from "./useImageGenerationStage";
import { VideoModeNavigation } from "./VideoModeNavigation";
import type { ImageToolsApiClient } from "./api/imageToolsClient";
import { WorkbenchShelf } from "./WorkbenchShelf";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { StudioApiError } from "./api/client";
import type { IdentityAssetInput, IdentityPack, LibraryAsset, PatternDefinition } from "./api/coreTypes";
import type {
  AssistantCapability,
  LLMApiClient,
} from "./api/llmTypes";
import { selectAutomaticAssistantCapability } from "./api/llmClient";
import type { CoreRenderProfile } from "./CoreImage";
import { H3ProductionWorkspace } from "./H3ProductionWorkspace";
import { H3Workspace } from "./H3Workspace";
import type { H3AssistantState } from "./H3Workspace";
import type { H3ApiClient, H3GalleryContext } from "./api/h3Types";
import { PipelineWorkspace } from "./PipelineWorkspace";
import type { PipelineApiClient, PipelinePlan, PipelineRun } from "./api/pipelineTypes";
import type { PipelineLibraryItem, PipelineRunChangeMeta } from "./PipelineWorkspace";
import { VideoWorkspace } from "./VideoWorkspace";
import { PrevisVideoWorkspace } from "./PrevisVideoWorkspace";
import type { PrevisVideoApiClient } from "./api/previsVideoTypes";
import type { VideoApiClient, VideoJob } from "./api/videoTypes";
import type { PrevisH3ProductionHandoff } from "./api/previsH3ProductionHandoff";
import type { VideoJobChangeMeta, VideoSaveTransitionToken } from "./VideoWorkspace";
import type { ImageGenerationApiClient } from "./api/imageGenerationTypes";
import type { RepairSequenceApiClient } from "./api/repairSequenceClient";
import type { PromptComponent, VariationProgramApiClient } from "./api/variationProgramTypes";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import type { ImageAssistantDraft, ImageDraftReadiness, ImageMetadataRestoreOutcome, ImagePromptAssistant, SaveAsPresetPayload } from "./ImageGenerationComposer";
import type { PresetApiClient, PresetRevision } from "./api/presetTypes";
import type { SequenceApiClient, SequenceChangeAuthority, SequenceSnapshot, SequenceTemplate } from "./api/sequenceTypes";
import type { ProtectedMediaLoader } from "./Gallery";
import type { Job } from "./api/types";
import type { CreateSubtab, CreateSurface, VideoSubtab } from "./studioNavigation";
import type { AssistantArtifact, AssistantEditingApiClient } from "./api/assistantEditingClient";
import { CreationArtifactSwitcher } from "./CreationArtifactSwitcher";
import { CurrentCreation } from "./CurrentCreation";
import type { CurrentCreationOutputAction, PrimaryGenerateState } from "./CurrentCreation";
import type { CreationArtifact, CreationArtifactDraftState, CreationArtifactOutput, CreationArtifactSaveTransitionReceipt, CreationArtifactsApiClient, CreationMedia } from "./api/creationArtifactsClient";
import { MediaCreateWorkspace, type MediaFirstInpaintBridge } from "./MediaCreateWorkspace";
import { CreativeMemoryContextPanel } from "./CreativeMemoryPanel";
import type { CreativeMemoryApiClient, CreativeMemoryGoal } from "./api/creativeMemoryTypes";
import { prepareImagePreviewState, previewSelectionKey, samePreviewState, type PreviewConversationBinding } from "./conversation/previewAdapter";
import { videoFramePreview, type VideoFrameContext } from "./conversation/videoFrame";
import type { VideoFrameEditHandler } from "./VideoFrameEditor";
import { sameVideoSaveSnapshot } from "./videoSaveState";
import "./LLMWorkspace.css";

export type PrimaryGenerateHandler = () => void | Promise<void>;

function videoArtifactRestoreKey(artifact: CreationArtifact, restoreEpoch: number): string {
  return `${artifact.id}:${artifact.revisionId}:${artifact.revisionChecksum}:${restoreEpoch}`;
}

function assistantCapabilityReady(capability: AssistantCapability, allowSimulation: boolean): boolean {
  if (!capability.enabled || capability.available === false) return false;
  if (capability.deprecated === true || (typeof capability.deprecated === "string" && capability.deprecated.trim())) return false;
  if (capability.catalog?.status === "unavailable") return false;
  if (capability.verification === "verified") return true;
  if (allowSimulation && capability.verification === "fake") return true;
  return capability.verification === "configured"
    && capability.configured === true
    && capability.available === true
    && capability.status !== "blocked";
}

function capabilitySupportsImagePrompt(capability: AssistantCapability): boolean {
  return Boolean(capability.modelId && capability.models?.some((model) => model.capabilities.includes("image_prompt")));
}

const DEEPINFRA_PROVIDER_ID = "llp_deepinfra_cloud";

function assistantCapabilitySelectionKey(capability: AssistantCapability): string {
  return `${capability.providerId ?? ""}:${capability.modelId ?? ""}`;
}

function promptModelCatalogLabel(capability: AssistantCapability, forcedStatus?: string): string {
  const catalogStatus = forcedStatus ?? capability.catalog?.status;
  const markers: string[] = [];
  if (capability.deprecated === true || (typeof capability.deprecated === "string" && capability.deprecated.trim())) {
    markers.push(capability.replacedBy ? "deprecated · replacement available" : "deprecated");
  }
  if (capability.stale === true || catalogStatus === "stale") markers.push("stale catalog");
  if (catalogStatus === "unavailable") markers.push("catalog unavailable");
  return markers.length ? `${capability.label} · ${markers.join(" · ")}` : capability.label;
}

export interface LLMWorkspaceProps {
  onImageDraftMutation?: () => void;
  onVideoFrameEdit?: VideoFrameEditHandler;
  styleTuningDraftRef?: { current?: () => StyleTuningDraft };
  pendingStyleTags?: { id: string; tags: string; negativeTags?: string };
  onStyleTagsConsumed?: () => void;
  onOpenStyleTuning?: (draft?: StyleTuningDraft) => void;
  historyOutputs?: CreationArtifact["latestOutput"][];
  projectScopeKey?: string;
  creationArtifactRestoreEpoch?: number;
  creationArtifactSaveTransition?: CreationArtifactSaveTransitionReceipt;
  apiClient: LLMApiClient;
  h3ApiClient?: H3ApiClient;
  videoApiClient?: VideoApiClient;
  previsVideoApiClient?: PrevisVideoApiClient;
  previsSessionId?: string;
  onPrevisSessionChange?: (sessionId: string) => void;
  onPrevisRunStarted?: (runId: string) => void;
  videoAssets?: LibraryAsset[];
  /** Semantic image-generation API. When supplied it owns the primary image action. */
  imageGenerationApiClient?: ImageGenerationApiClient;
  imageCatalogRefreshKey?: number;
  /** Image Tools lane used by Focus Inpaint (crop preparation and composite). */
  imageToolsApiClient?: ImageToolsApiClient;
  /** Existing Canvas Agent image-context tool; invoked only on explicit opt-in. */
  canvasApiClient?: Pick<CanvasApiClient, "requestImageContext">;
  /** Existing MOSS Caption client used for the explicitly requested image caption. */
  mossCaptionApiClient?: MossCaptionApiClient;
  repairSequenceApiClient?: RepairSequenceApiClient;
  pendingMetadataRestore?: Record<string, unknown>;
  onMetadataRestoreConsumed?: () => void;
  metadataRestoreIsCurrent?: (payload: Record<string, unknown>) => boolean;
  onMetadataRestoreApplied?: (outcome: ImageMetadataRestoreOutcome) => void;
  pendingBatchPrompts?: string[];
  onBatchPromptsConsumed?: () => void;
  /** Variation is a submode of Image / Generate, never a sibling media tab. */
  /** Generic Prompt Program V2 service; preferred by the Variations surface. */
  variationProgramApiClient?: VariationProgramApiClient;
  characterCatalogApiClient?: CharacterCatalogApiClient;
  sharedCharacterClient?: SharedCharacterClient;
  characterCatalogProjectId?: string;
  /** App-owned ordered Generation Preset stack shared across Create/Library. */
  activePresetIds?: readonly string[];
  presetItems?: readonly PresetRevision[];
  presetApiClient?: PresetApiClient;
  onPresetStackChange?: (presetIds: string[]) => void;
  onSaveAsPreset?: (payload: SaveAsPresetPayload) => Promise<PresetRevision | void> | PresetRevision | void;
  onOpenHelp?: (topic?: string) => void;
  /** Prompt Library → Create handoff; consumed once by Image composer. */
  pendingPromptComponent?: PromptComponent;
  onPromptComponentConsumed?: () => void;
  /** Scenario-backed ordered image sequence API. */
  sequenceApiClient?: SequenceApiClient;
  /** App-owned sequence selection and durable run projection callbacks. */
  sequence?: SequenceSnapshot;
  onSequenceChange?: (sequence: SequenceSnapshot, meta: { authority: SequenceChangeAuthority }) => void;
  onTemplateSaved?: (template: SequenceTemplate) => void;
  imageAssets?: LibraryAsset[];
  /** Keep inline Create uploads/renames reflected in the shared Library. */
  onAssetChange?: (asset: LibraryAsset) => void;
  loadAssetMedia?: ProtectedMediaLoader;
  onImageJobChange?: (job: Job, meta?: ImageJobChangeMeta) => void;
  /** Lift General Video Run updates into the shared App Queue/Gallery projection. */
  onVideoJobChange?: (job: VideoJob | undefined, meta: VideoJobChangeMeta) => void;
  /** Reports an explicitly confirmed H3 Run to the shared App lifecycle. */
  onH3RunStarted?: (runId: string) => void;
  pipelineApiClient?: PipelineApiClient;
  /** Server-issued stage contracts; simulation hosts inject fixtures explicitly. */
  pipelineStageContracts?: PipelinePlan["stageContracts"];
  pipelinePatterns?: readonly PipelineLibraryItem[];
  pipelineIdentities?: readonly PipelineLibraryItem[];
  /** Opaque server-owned Render Profile for production Pipeline runs. */
  pipelineRenderProfileId?: string;
  pipelineSimulationOnly?: boolean;
  onPipelineRunChange?: (run: PipelineRun | undefined, meta: PipelineRunChangeMeta) => void;
  identityPack?: IdentityPack;
  /** Scoped Library assets (including video/audio) for the H3 Reference picker. */
  h3Assets?: IdentityAssetInput[];
  patterns: PatternDefinition[];
  renderProfiles: CoreRenderProfile[];
  /** Create and Video selections are app-owned so global shortcuts can address them. */
  /** Canonical Create tabs are compose/video; the string type keeps this component isolated from shell routing. */
  subtab?: string;
  onSubtabChange?: (subtab: CreateSubtab) => void;
  /** Explicit consolidated Create surface (Image/Sequence/Video/H3). */
  createSurface?: CreateSurface;
  onCreateSurfaceChange?: (surface: CreateSurface) => void;
  videoSubtab?: VideoSubtab;
  onVideoSubtabChange?: (subtab: VideoSubtab) => void;
  prompt: string;
  setPrompt: (value: string) => void;
  onManualGenerate: () => Promise<void>;
  onOpenLibrary: () => void;
  onOpenMaterials?: () => void;
  onOpenGallery: (context?: H3GalleryContext) => void;
  /** Open server-owned provider settings when a credential is required. */
  onOpenSettings?: () => void;
  /** When supplied the app-level Assistant sheet owns the contextual panel. */
  onAssistantStateChange?: (state: AssistantPanelState | undefined) => void;
  onPreviewConversationChange?: (binding: PreviewConversationBinding | undefined) => void;
  /** Fake capability rehearsal is explicitly opt-in for non-test builds. */
  allowSimulation?: boolean;
  /** New durable revision Assistant adapter. When present the app-level
   * Assistant sheet is the only interactive revision surface. */
  assistantEditingApiClient?: AssistantEditingApiClient;
  assistantArtifact?: AssistantArtifact;
  onAssistantArtifactChange?: (artifactId: string | undefined, media?: "image" | "video" | "h3") => void;
  /** Project-scoped Create documents. The App owns the active identity. */
  creationArtifactsApiClient?: CreationArtifactsApiClient;
  creationArtifacts?: CreationArtifact[];
  activeCreationArtifact?: CreationArtifact;
  selectedCreationArtifactId?: string;
  onLoadVideoOutputSettings?: (output: CreationArtifactOutput) => void;
  onLoadImageOutputSettings?: (output: CreationArtifactOutput) => void;
  onCreationArtifactSelect?: (artifact: CreationArtifact) => void;
  onCreationArtifactCreate?: (media: CreationMedia) => void;
  onCreationArtifactRename?: (artifact: CreationArtifact, label: string) => void;
  onCreationArtifactSave?: (artifact: CreationArtifact, prompt: string, state?: CreationArtifactDraftState, options?: { preserveConversation?: boolean }) => Promise<CreationArtifact>;
  onOpenAssistant?: () => void;
  onOpenAdvanced?: () => void;
  /** App-owned Body Repair projection for the active Creation output. */
  bodyRepairAvailable?: boolean;
  bodyRepairReason?: string;
  onBodyRepair?: () => void | Promise<void>;
  onCreationOutputAction?: (action: CurrentCreationOutputAction, output?: CreationArtifact["latestOutput"]) => void;
  creationArtifactsBusy?: boolean;
  creationArtifactsError?: string;
  creativeMemoryApiClient?: CreativeMemoryApiClient;
  creativeMemoryGoals?: CreativeMemoryGoal[];
  currentCreativeMemoryGoalId?: string;
  onCreativeMemoryGoalsChange?: (goals: CreativeMemoryGoal[]) => void;
  onCurrentCreativeMemoryGoalChange?: (goalId?: string) => void;
  onOpenCreativeMemory?: () => void;
}
export interface AssistantPanelState {
  /** Contextual H3 state shown by the app-level Assistant sheet. */
  h3?: H3AssistantState;
}

/**
 * Capability outages must stay visible and actionable.  In particular, this
 * guard prevents a missing production adapter from falling through to a
 * deterministic fake H3/Video client and presenting simulated output as a
 * real Run. The simulation path is available only when the host explicitly
 * opts in via `allowSimulation`.
 */
function MediaCapabilityUnavailable({ label, onOpenSettings }: { label: string; onOpenSettings?: () => void }) {
  return <section className="media-capability-unavailable panel-card" role="status" aria-label={`${label} capability unavailable`}>
    <div>
      <p className="eyebrow">CAPABILITY UNAVAILABLE</p>
      <h2>{label} is unavailable</h2>
      <p>The server did not provide a verified {label.toLowerCase()} adapter for this session. No simulated Run will be created.</p>
    </div>
    {onOpenSettings && <button type="button" className="secondary-button" onClick={onOpenSettings}>Open Settings</button>}
  </section>;
}

export function LLMWorkspace({ sharedCharacterClient, onImageDraftMutation, characterCatalogProjectId, characterCatalogApiClient, styleTuningDraftRef: externalStyleTuningDraftRef, pendingStyleTags, onStyleTagsConsumed, onOpenStyleTuning, historyOutputs = [], creationArtifactRestoreEpoch, creationArtifactSaveTransition, projectScopeKey, apiClient, h3ApiClient, videoApiClient, previsVideoApiClient, previsSessionId, onPrevisSessionChange, onPrevisRunStarted, videoAssets, imageGenerationApiClient, imageCatalogRefreshKey, imageToolsApiClient, canvasApiClient, mossCaptionApiClient, repairSequenceApiClient, pendingMetadataRestore, onMetadataRestoreConsumed, metadataRestoreIsCurrent, onMetadataRestoreApplied, pendingBatchPrompts, onBatchPromptsConsumed, variationProgramApiClient, activePresetIds, presetItems, presetApiClient, onPresetStackChange, onSaveAsPreset, onOpenHelp, pendingPromptComponent, onPromptComponentConsumed, imageAssets = [], onAssetChange, loadAssetMedia, onImageJobChange, onVideoJobChange, onH3RunStarted, pipelineApiClient, pipelineStageContracts, pipelinePatterns, pipelineIdentities, pipelineRenderProfileId, pipelineSimulationOnly = false, onPipelineRunChange, identityPack, h3Assets, patterns: _patterns, renderProfiles: _renderProfiles, subtab = "compose", onSubtabChange, createSurface, videoSubtab = "general", onVideoSubtabChange, prompt, setPrompt, onManualGenerate, onOpenLibrary, onOpenMaterials, onOpenGallery, onOpenSettings, onAssistantStateChange, onPreviewConversationChange, allowSimulation, assistantEditingApiClient, assistantArtifact, onAssistantArtifactChange, creationArtifactsApiClient, creationArtifacts = [], activeCreationArtifact, selectedCreationArtifactId, onCreationArtifactSelect, onLoadVideoOutputSettings, onLoadImageOutputSettings, onCreationArtifactCreate, onCreationArtifactRename, onCreationArtifactSave, onOpenAssistant, onOpenAdvanced, bodyRepairAvailable, bodyRepairReason, onBodyRepair, onCreationOutputAction, onVideoFrameEdit, creationArtifactsBusy = false, creationArtifactsError, creativeMemoryApiClient, creativeMemoryGoals = [], currentCreativeMemoryGoalId, onCreativeMemoryGoalsChange, onCurrentCreativeMemoryGoalChange, onOpenCreativeMemory }: LLMWorkspaceProps) {
  // Simulation is an explicit host decision.  Production components never
  // infer it from build-time environment flags.
  const simulationAllowed = allowSimulation === true;
  // Specialist adapters are host-owned capabilities.  A missing adapter is
  // rendered as an explicit unavailable state by the nested workspace; never
  // create a fake client from inside this production-reachable component.
  const resolvedH3ApiClient = h3ApiClient;
  const [h3Surface, setH3Surface] = useState<"single" | "production">(() =>
    typeof window !== "undefined" && new URLSearchParams(window.location.search).has("h3Production") ? "production" : "single");
  const [previsH3Handoff, setPrevisH3Handoff] = useState<PrevisH3ProductionHandoff>();
  useEffect(() => { setPrevisH3Handoff(undefined); }, [projectScopeKey]);
  const resolvedVideoApiClient = videoApiClient;
  const [notice, setNotice] = useState<string>();
  const [imagePromptCapabilities, setImagePromptCapabilities] = useState<AssistantCapability[]>([]);
  const [imagePromptSelectionKey, setImagePromptSelectionKey] = useState("");
  const [imagePromptEgressApproved, setImagePromptEgressApproved] = useState(false);
  const [imagePromptAssistantBusy, setImagePromptAssistantBusy] = useState(false);
  const [imagePromptAssistantError, setImagePromptAssistantError] = useState<string>();
  const [imagePromptCatalogRefreshing, setImagePromptCatalogRefreshing] = useState(false);
  const [imagePromptCatalogRefreshError, setImagePromptCatalogRefreshError] = useState<string>();
  const [imagePromptCatalogRefreshStatus, setImagePromptCatalogRefreshStatus] = useState<string>();
  const imagePromptSelectionKeyRef = useRef("");
  const selectedImagePromptCapabilityRef = useRef<AssistantCapability>();
  const imageGenerateRef = useRef<PrimaryGenerateHandler>();
  const localStyleTuningDraftRef = useRef<() => StyleTuningDraft>();
  const styleTuningDraftRef = externalStyleTuningDraftRef ?? localStyleTuningDraftRef;
  const imageVariationRef = useRef<PrimaryGenerateHandler>();
  const imageAssistantDraftRef = useRef<() => ImageAssistantDraft>();
  const [imageDraftReadiness, setImageDraftReadiness] = useState<ImageDraftReadiness>({ promptReady: false });
  const [conversationPreview, setConversationPreview] = useState<CreationArtifactOutput>();
  const [imagePrimaryGenerateState, setImagePrimaryGenerateState] = useState<PrimaryGenerateState>({ ready: false, reason: "Checking image generation readiness." });
  const [videoPrimaryGenerateState, setVideoPrimaryGenerateState] = useState<PrimaryGenerateState>({ ready: false, reason: "Checking video generation readiness." });
  const [inpaintBridge, setInpaintBridge] = useState<MediaFirstInpaintBridge>();
  const videoGenerateRef = useRef<PrimaryGenerateHandler>();
  const h3GenerateRef = useRef<PrimaryGenerateHandler>();
  const videoCreationStateRef = useRef<CreationArtifactDraftState>();
  const projectVideoGenerateInFlightRef = useRef(false);
  const [pendingSavedVideoGeneration, setPendingSavedVideoGeneration] = useState<{ artifact: CreationArtifact; epoch: number; previousRevisionId: string; previousRevisionChecksum: string }>();
  const pendingSaveTransitionToken = useMemo<VideoSaveTransitionToken | undefined>(() => {
    if (!pendingSavedVideoGeneration || !creationArtifactSaveTransition) return undefined;
    if (creationArtifactSaveTransition.artifactId !== pendingSavedVideoGeneration.artifact.id
      || creationArtifactSaveTransition.previousRevisionId !== pendingSavedVideoGeneration.previousRevisionId
      || creationArtifactSaveTransition.previousRevisionChecksum !== pendingSavedVideoGeneration.previousRevisionChecksum
      || creationArtifactSaveTransition.nextRevisionId !== pendingSavedVideoGeneration.artifact.revisionId
      || creationArtifactSaveTransition.nextRevisionChecksum !== pendingSavedVideoGeneration.artifact.revisionChecksum) return undefined;
    return { ...creationArtifactSaveTransition, saveEpoch: pendingSavedVideoGeneration.epoch };
  }, [creationArtifactSaveTransition, pendingSavedVideoGeneration]);
  const projectVideoGenerationEpoch = useRef(0);
  const savedVideoGenerationStarted = useRef<string>();
  // The media workspaces own the primary Generate boundary. A semantic
  // adapter is enough to expose that surface; simulation is still enforced
  // by the adapter's own capability/readiness contract.
  const genericVideoPrimaryAvailable = Boolean(resolvedVideoApiClient);
  const effectiveVideoSubtab: VideoSubtab = videoSubtab === "previs" && createSurface !== "video-director"
    ? "previs"
    : createSurface === "video-director"
    ? "h3"
    : createSurface === "video-generate"
      ? "general"
      : videoSubtab;
  const productionActive = subtab === "video" && effectiveVideoSubtab === "h3" && h3Surface === "production" && Boolean(resolvedH3ApiClient?.production);
  const revisionAssistantEnabled = Boolean(assistantEditingApiClient);
  const explicitPrimaryMediaSurface = (createSurface === "image-generate" && Boolean(imageGenerationApiClient || creationArtifactsApiClient))
    || (createSurface === "video-generate" && Boolean(resolvedVideoApiClient))
    || (createSurface === "video-director" && Boolean(resolvedH3ApiClient));
  const mediaAdapterActive = subtab === "compose"
    ? Boolean(imageGenerationApiClient)
    : subtab === "video"
      ? Boolean(resolvedVideoApiClient || resolvedH3ApiClient)
      : false;
  const primaryMediaSurface = explicitPrimaryMediaSurface || mediaAdapterActive;
  const imagePrimarySurface = (createSurface === "image-generate" && Boolean(imageGenerationApiClient || creationArtifactsApiClient))
    || (!createSurface && subtab === "compose" && Boolean(imageGenerationApiClient || creationArtifactsApiClient));
  const videoPrimarySurface = (createSurface === "video-generate" && Boolean(resolvedVideoApiClient)) || (createSurface === "video-director" && Boolean(resolvedH3ApiClient))
    || (!createSurface && subtab === "video" && Boolean(resolvedVideoApiClient || resolvedH3ApiClient));
  const imageConsolidatedPrimary = Boolean(creationArtifactsApiClient || imagePrimarySurface);
  const videoConsolidatedPrimary = Boolean(
    (creationArtifactsApiClient && createSurface !== "video-director")
      || (!creationArtifactsApiClient && videoPrimarySurface && effectiveVideoSubtab === "general"),
  );

  const imageStage = useImageGenerationStage({
    apiClient: imageGenerationApiClient, scopeKey: projectScopeKey,
    artifactId: activeCreationArtifact?.id, artifactOutputVersionId: activeCreationArtifact?.latestOutput?.outputVersionId, surfaceKey: `${subtab}:${createSurface ?? ""}`,
    outputs: historyOutputs, onJobChange: onImageJobChange,
  });
  const activeImageGenerationJob = imageStage.activeJob;
  const handleImageJobUpdate = imageStage.onJobUpdate;
  const setHistoryPreview = imageStage.selectPreview;

  const applyImagePromptCapabilities = useCallback((rows: AssistantCapability[], selectAutomatic: boolean) => {
    setImagePromptCapabilities(rows);
    const candidates = rows.filter(capabilitySupportsImagePrompt);
    const currentKey = imagePromptSelectionKeyRef.current;
    if (currentKey) {
      const currentCapability = candidates.find((capability) => assistantCapabilitySelectionKey(capability) === currentKey);
      if (currentCapability) selectedImagePromptCapabilityRef.current = currentCapability;
      // A refresh must never replace an existing public model ID just because
      // the server temporarily omitted or deprecated it.  The retained row is
      // rendered as unavailable below when it is absent from the new catalog.
      setImagePromptSelectionKey(currentKey);
      return;
    }
    if (!selectAutomatic) return;
    const automatic = selectAutomaticAssistantCapability(candidates, (capability) => assistantCapabilityReady(capability, simulationAllowed));
    const nextKey = automatic?.providerId && automatic.modelId ? assistantCapabilitySelectionKey(automatic) : "";
    imagePromptSelectionKeyRef.current = nextKey;
    if (automatic) selectedImagePromptCapabilityRef.current = automatic;
    setImagePromptSelectionKey(nextKey);
  }, [simulationAllowed]);

  useEffect(() => {
    let active = true;
    const loadCapabilities = assistantEditingApiClient?.getCapabilities ?? apiClient.getAssistantCapabilities;
    void loadCapabilities().then((rows) => {
      if (!active) return;
      applyImagePromptCapabilities(rows, true);
    }).catch(() => {
      if (!active) return;
      if (imagePromptSelectionKeyRef.current) {
        setImagePromptCatalogRefreshStatus("stale");
        setImagePromptCatalogRefreshError("Prompt LLM catalog could not be loaded. Showing the last known list.");
        return;
      }
      setImagePromptCapabilities([]);
      setImagePromptSelectionKey("");
    });
    return () => { active = false; };
  }, [apiClient, assistantEditingApiClient, applyImagePromptCapabilities]);

  useEffect(() => {
    setImagePromptEgressApproved(false);
    setImagePromptAssistantError(undefined);
  }, [activeCreationArtifact?.id]);

  const imagePromptCatalogProvider = imagePromptCapabilities.find((capability) => capability.providerId === DEEPINFRA_PROVIDER_ID && !capability.modelId);
  const imagePromptCatalogRows = imagePromptCapabilities.filter((capability) => capability.providerId === DEEPINFRA_PROVIDER_ID);
  const deepInfraCatalogStatus = imagePromptCatalogRefreshStatus
    ?? imagePromptCatalogProvider?.catalog?.status
    ?? imagePromptCatalogRows.find((capability) => capability.modelId)?.catalog?.status;
  const deepInfraCatalogListed = imagePromptCatalogRows.length > 0 || selectedImagePromptCapabilityRef.current?.providerId === DEEPINFRA_PROVIDER_ID;
  const imagePromptModelCapabilities = imagePromptCapabilities.filter(capabilitySupportsImagePrompt);
  const retainedImagePromptCapability = imagePromptSelectionKey && !imagePromptModelCapabilities.some((capability) => assistantCapabilitySelectionKey(capability) === imagePromptSelectionKey)
    && selectedImagePromptCapabilityRef.current
    && assistantCapabilitySelectionKey(selectedImagePromptCapabilityRef.current) === imagePromptSelectionKey
    ? { ...selectedImagePromptCapabilityRef.current, available: false, stale: true, reason: "This selected model is not present in the latest server catalog." }
    : undefined;
  const imagePromptModelOptions = retainedImagePromptCapability ? [...imagePromptModelCapabilities, retainedImagePromptCapability] : imagePromptModelCapabilities;
  const selectedImagePromptCapability = imagePromptModelOptions.find((capability) => assistantCapabilitySelectionKey(capability) === imagePromptSelectionKey);
  const imagePromptProviderLabel = (providerId: string | undefined) => imagePromptCapabilities.find((capability) => capability.providerId === providerId && !capability.modelId)?.label ?? "Assistant provider";
  const refreshImagePromptCatalog = useCallback(async () => {
    if (imagePromptCatalogRefreshing) return;
    setImagePromptCatalogRefreshing(true);
    setImagePromptCatalogRefreshError(undefined);
    try {
      const refresh = apiClient.refreshAssistantCapabilities
        ?? assistantEditingApiClient?.getCapabilities
        ?? apiClient.getAssistantCapabilities;
      const rows = await refresh();
      applyImagePromptCapabilities(rows, false);
      setImagePromptCatalogRefreshStatus(undefined);
    } catch {
      // Keep the previous rows and selected ID.  A transport failure is a
      // stale catalog state, never permission to pick another model.
      setImagePromptCatalogRefreshStatus("stale");
      setImagePromptCatalogRefreshError("DeepInfra model catalog could not be refreshed. Showing the last known list.");
    } finally {
      setImagePromptCatalogRefreshing(false);
    }
  }, [apiClient, applyImagePromptCapabilities, assistantEditingApiClient, imagePromptCatalogRefreshing]);

  useEffect(() => {
    if (selectedImagePromptCapability) selectedImagePromptCapabilityRef.current = selectedImagePromptCapability;
  }, [selectedImagePromptCapability]);

  const promptLlmCatalogControl = revisionAssistantEnabled && deepInfraCatalogListed
    ? <section className="llm-catalog-refresh" aria-label="Prompt LLM model catalog">
      <div className="llm-field-heading"><span>DeepInfra model list{deepInfraCatalogStatus ? ` · ${deepInfraCatalogStatus}` : ""}</span><button type="button" className="secondary-button tiny" aria-label="Refresh Prompt LLM models" onClick={() => void refreshImagePromptCatalog()} disabled={imagePromptCatalogRefreshing}>{imagePromptCatalogRefreshing ? "Refreshing…" : "Refresh models"}</button></div>
      {deepInfraCatalogStatus === "stale" && <p className="form-hint" role="status">The last known DeepInfra model list is shown while the server catalog is stale.</p>}
      {deepInfraCatalogStatus === "unavailable" && <p className="form-hint" role="status">The DeepInfra model catalog is unavailable. Existing model IDs remain selected until you choose a replacement.</p>}
      {imagePromptCatalogRefreshError && <p className="form-error" role="alert">{imagePromptCatalogRefreshError}</p>}
    </section>
    : null;

  const imagePromptAssistant: ImagePromptAssistant | undefined = assistantEditingApiClient
    ? {
      modelLabel: selectedImagePromptCapability ? `${promptModelCatalogLabel(selectedImagePromptCapability, selectedImagePromptCapability.providerId === DEEPINFRA_PROVIDER_ID ? deepInfraCatalogStatus : undefined)} · ${imagePromptProviderLabel(selectedImagePromptCapability.providerId)}` : undefined,
      busy: imagePromptAssistantBusy,
      available: Boolean(
        selectedImagePromptCapability
        && assistantCapabilityReady(selectedImagePromptCapability, simulationAllowed)
        && (activeCreationArtifact?.media === "image" || Boolean(creationArtifactsApiClient && onCreationArtifactSelect))
        && (selectedImagePromptCapability.requiresExternalEgress !== true || imagePromptEgressApproved),
      ),
      error: imagePromptAssistantError,
      options: imagePromptModelOptions.map((capability) => ({
        key: assistantCapabilitySelectionKey(capability),
        providerId: capability.providerId ?? "",
        modelId: capability.modelId ?? "",
        label: promptModelCatalogLabel(capability, capability.providerId === DEEPINFRA_PROVIDER_ID ? deepInfraCatalogStatus : undefined),
        providerLabel: imagePromptProviderLabel(capability.providerId),
        available: assistantCapabilityReady(capability, simulationAllowed),
        verification: capability.verification,
        requiresExternalEgress: capability.requiresExternalEgress,
        defaultMaxCostMicros: capability.defaultMaxCostMicros,
      })),
      selectedKey: imagePromptSelectionKey,
      onSelectionChange: (key) => {
        imagePromptSelectionKeyRef.current = key;
        setImagePromptSelectionKey(key);
        setImagePromptEgressApproved(false);
        setImagePromptAssistantError(undefined);
      },
      externalEgressApproved: imagePromptEgressApproved,
      onExternalEgressApprovedChange: setImagePromptEgressApproved,
      onOptimize: async (assistantInput) => {
        let creation = activeCreationArtifact;
        const capability = selectedImagePromptCapability;
        if (!capability?.providerId || !capability.modelId) throw new Error("Select an available Prompt LLM.");
        if (!assistantCapabilityReady(capability, simulationAllowed)) throw new Error("Selected Prompt LLM is unavailable.");
        if (capability.requiresExternalEgress && !imagePromptEgressApproved) throw new Error("Approve remote Prompt LLM access for this request.");
        setImagePromptAssistantBusy(true);
        setImagePromptAssistantError(undefined);
        try {
          if (!creation && selectedCreationArtifactId) {
            if (!creationArtifactsApiClient?.get) throw new Error("Image Assistant requires a Project image draft.");
            creation = await creationArtifactsApiClient.get(selectedCreationArtifactId);
            if (creation.id !== selectedCreationArtifactId) throw new Error("Selected draft identity changed.");
          }
          if (creation && creation.media !== "image") throw new Error("Selected draft is not an image draft.");
          if (!creation) {
            if (!creationArtifactsApiClient || !onCreationArtifactSelect) throw new Error("Image Assistant requires a Project image draft.");
            const seedPrompt = assistantInput.positive.trim() || assistantInput.instruction.trim() || prompt.trim() || "A considered image direction";
            creation = await creationArtifactsApiClient.create({
              media: "image",
              prompt: seedPrompt,
              negative: assistantInput.negative,
              idempotencyKey: `image-prompt-draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
            });
            onCreationArtifactSelect(creation);
          }
          const current = await assistantEditingApiClient.getArtifact(creation.id);
          const chat = await assistantEditingApiClient.createSession({
            artifactId: current.artifactId,
            media: "image",
            idempotencyKey: `image-prompt-assistant-${current.artifactId}`,
          });
          const proposal = await assistantEditingApiClient.createProposal({
            sessionId: chat.sessionId,
            materialBindings: assistantInput.materialBindings,
            activeReferenceModes: assistantInput.activeReferenceModes,
            instruction: assistantInput.instruction.trim()
              ? `Turn this image brief into a high-quality generation prompt while preserving its intent, references, and constraints. Improve clarity, composition, lighting, and useful visual detail. User brief: ${assistantInput.instruction.trim()}`
              : "Optimize the current image prompt for high-quality image generation. Preserve the user intent, references, and constraints while improving clarity, composition, lighting, and useful visual detail.",
            baseRevisionId: current.currentRevisionId,
            baseRevisionChecksum: current.currentRevisionChecksum,
            idempotencyKey: `image-prompt-optimize-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
            providerId: capability.providerId,
            modelId: capability.modelId,
            externalEgressApproved: capability.requiresExternalEgress ? imagePromptEgressApproved : false,
            maxCostMicros: capability.requiresExternalEgress && imagePromptEgressApproved ? capability.defaultMaxCostMicros : undefined,
            instructionProfile: window.sessionStorage.getItem("gs.instructionProfile") === "nsfw" ? "nsfw" : "general",
            ...(assistantInput.targetPromptProfileId ? { targetPromptProfileId: assistantInput.targetPromptProfileId } : {}),
          });
          await assistantEditingApiClient.applyProposal(proposal.proposalId, {
            expectedBaseRevisionId: current.currentRevisionId,
            expectedBaseRevisionChecksum: current.currentRevisionChecksum,
            idempotencyKey: `image-prompt-apply-${proposal.proposalId}`,
          });
          const refreshed = await assistantEditingApiClient.getArtifact(current.artifactId);
          const canonical = refreshed.currentRevision.canonicalPrompt as Record<string, unknown>;
          const positive = typeof canonical.positive === "string" ? canonical.positive : "";
          const negative = typeof canonical.negative === "string" ? canonical.negative : "";
          if (!positive.trim()) throw new Error("Prompt LLM did not return a usable image prompt.");
          // 既存の下書きへ proposal を適用すると server の revision が進む。App 側の
          // 下書き一覧も新 revision に更新しないと、Generate が「revision changed elsewhere」で止まる。
          const updatedCreation = creationArtifactsApiClient?.get ? await creationArtifactsApiClient.get(refreshed.artifactId).catch(() => undefined) : undefined;
          if (updatedCreation && onCreationArtifactSelect) onCreationArtifactSelect(updatedCreation);
          else onAssistantArtifactChange?.(refreshed.artifactId, "image");
          setImagePromptEgressApproved(false);
          return { positive, negative, referencePlan: proposal.referencePlan ?? [], modelLabel: `${promptModelCatalogLabel(capability, capability.providerId === DEEPINFRA_PROVIDER_ID ? deepInfraCatalogStatus : undefined)} · ${imagePromptProviderLabel(capability.providerId)}`, revisionId: refreshed.currentRevisionId };
        } catch (cause: unknown) {
          const message = cause instanceof Error ? cause.message : "Prompt LLM could not optimize this prompt.";
          setImagePromptAssistantError(message);
          throw cause;
        } finally {
          setImagePromptAssistantBusy(false);
        }
      },
    }
    : undefined;

  const generateCurrentCreation = async () => {
    if (productionActive || (subtab === "video" && effectiveVideoSubtab === "previs")) return;
    const artifact = activeCreationArtifact;
    if (!artifact) {
      setNotice("Create or select a Project draft before generating.");
      return;
    }
    if (subtab === "compose") {
      const handler = imageGenerateRef.current;
      if (!handler) {
        setNotice("Image generation is still loading; try again when the verified adapter is ready.");
        return;
      }
      await handler();
      return;
    }
    if (projectVideoGenerateInFlightRef.current) return;
    projectVideoGenerateInFlightRef.current = true;
    const epoch = ++projectVideoGenerationEpoch.current;
    const entryContext = videoEntryContext.current;
    let deferredToSavedRevision = false;
    try {
      // Current Creative Prompt is the Project Video source of truth.  Persist
      // it through the same CAS boundary as Image before allocating an H3 or
      // General Video plan; a 409/failed save must create no downstream job.
      const videoState = videoCreationStateRef.current;
      const videoStateChanged = Boolean(videoState && (
        !sameVideoSaveSnapshot(videoState, artifact)
        || (videoState.negative ?? "") !== (artifact.negative ?? "")
      ));
      if (
        onCreationArtifactSave
        // HistoryのVideoPlanはimmutable。変更したformは新規planで保存する。
        && !(effectiveVideoSubtab === "general" && artifact.id.startsWith("vpl_"))
        && (artifact.prompt === undefined || artifact.prompt.trim() !== prompt.trim() || videoStateChanged)
      ) {
        const saved = await onCreationArtifactSave(artifact, prompt, videoState);
        const currentContext = videoEntryContext.current;
        if (epoch !== projectVideoGenerationEpoch.current || currentContext.client !== entryContext.client || currentContext.subtab !== entryContext.subtab || currentContext.videoSubtab !== entryContext.videoSubtab || currentContext.artifactId !== entryContext.artifactId) return;
        if (effectiveVideoSubtab === "general") {
          // AppのCAS保存はrevision/明示復元epochを更新する。保存前のclosureで
          // planを作るとawait中の復元が実行を中断するため、新revisionの準備を待つ。
          deferredToSavedRevision = true;
          setPendingSavedVideoGeneration({ artifact: saved, epoch, previousRevisionId: artifact.revisionId, previousRevisionChecksum: artifact.revisionChecksum });
          return;
        }
      }
      const handler = effectiveVideoSubtab === "general" ? videoGenerateRef.current : h3GenerateRef.current;
      if (!handler) {
        setNotice(`${effectiveVideoSubtab === "general" ? "Video" : "H3 video"} generation is still loading; try again when the verified adapter is ready.`);
        return;
      }
      await handler();
    } catch (error) {
      // The primary action is fire-and-forget from CurrentCreation.  Consume
      // CAS/provider failures here so they become an actionable in-product
      // notice instead of an unhandled browser promise rejection.
      setNotice(error instanceof Error ? error.message : "Video generation could not be started.");
    } finally {
      if (!deferredToSavedRevision && epoch === projectVideoGenerationEpoch.current) projectVideoGenerateInFlightRef.current = false;
    }
  };
  useEffect(() => {
    const pending = pendingSavedVideoGeneration;
    if (!pending) {
      // Keep the one-shot key through the final handler microtask.  A
      // readiness/restore rerender can happen before React commits the
      // pending clear; clearing it in that window would replay the same plan.
      savedVideoGenerationStarted.current = undefined;
      return;
    }
    const { artifact: saved, epoch } = pending;
    const cancel = () => {
      setPendingSavedVideoGeneration(current => current === pending ? undefined : current);
      if (projectVideoGenerationEpoch.current === epoch) { projectVideoGenerationEpoch.current += 1; projectVideoGenerateInFlightRef.current = false; }
    };
    if (subtab !== "video" || effectiveVideoSubtab !== "general" || activeCreationArtifact?.id !== saved.id) {
      cancel();
      return;
    }
    if (activeCreationArtifact.revisionId !== saved.revisionId || activeCreationArtifact.revisionChecksum !== saved.revisionChecksum) {
      setNotice("The saved video revision changed before generation. Review it and Generate again.");
      cancel();
      return;
    }
    if (!creationArtifactSaveTransition) {
      setNotice("The saved video revision has no owner restore receipt. Review it and Generate again.");
      cancel();
      return;
    }
    const transition = pendingSaveTransitionToken;
    if (!transition) {
      setNotice("The saved video revision receipt no longer matches the selected revision. Review it and Generate again.");
      cancel();
      return;
    }
    const currentRestoreEpoch = creationArtifactRestoreEpoch ?? 0;
    const expectedRestoreEpoch = transition.expectedRestoreEpoch;
    const expectedRestoreKey = transition.expectedRestoreKey;
    if (currentRestoreEpoch !== expectedRestoreEpoch || expectedRestoreKey !== videoArtifactRestoreKey(saved, expectedRestoreEpoch)) {
      if (currentRestoreEpoch > expectedRestoreEpoch) {
        setNotice("The saved video revision was restored again before generation. Review it and Generate again.");
        cancel();
      }
      return;
    }
    if (videoPrimaryGenerateState.artifactId !== saved.id
      || videoPrimaryGenerateState.revisionId !== saved.revisionId
      || videoPrimaryGenerateState.revisionChecksum !== saved.revisionChecksum) return;
    const key = `${epoch}:${saved.id}:${saved.revisionId}:${saved.revisionChecksum}`;
    if (!videoPrimaryGenerateState.ready) {
      const reason = videoPrimaryGenerateState.reason;
      if (savedVideoGenerationStarted.current !== key && reason && !/^(Loading saved video settings|Checking video generation readiness)/.test(reason)) {
        setNotice(reason); cancel();
      }
      return;
    }
    if (savedVideoGenerationStarted.current === key) return;
    const handler = videoGenerateRef.current;
    if (!handler) { setNotice("Video generation is still loading; try again."); cancel(); return; }
    savedVideoGenerationStarted.current = key;
    void Promise.resolve(handler()).catch(error => setNotice(error instanceof Error ? error.message : "Video generation could not be started.")).finally(() => {
      if (projectVideoGenerationEpoch.current === epoch) {
        projectVideoGenerateInFlightRef.current = false;
      }
      setPendingSavedVideoGeneration(current => current === pending ? undefined : current);
    });
  }, [pendingSavedVideoGeneration, pendingSaveTransitionToken, creationArtifactSaveTransition, activeCreationArtifact, creationArtifactRestoreEpoch, subtab, effectiveVideoSubtab, videoPrimaryGenerateState]);
  // Do not expose a Generate action when the selected artifact's verified
  // media adapter is absent.  Without this gate CurrentCreation would render
  // a clickable action whose ref is not mounted and silently do nothing.
  const currentCreationGenerationAvailable = Boolean(activeCreationArtifact && (
    activeCreationArtifact.media === "image"
      // The image adapter owns the semantic Generate boundary. Simulation
      // consent alone must never manufacture a clickable Project action.
      ? subtab === "compose" && Boolean(imageGenerationApiClient)
      : subtab === "video" && effectiveVideoSubtab !== "previs" && (effectiveVideoSubtab === "general"
        ? genericVideoPrimaryAvailable && Boolean(resolvedVideoApiClient)
        : Boolean(resolvedH3ApiClient))
  ));
  const [videoDraftCreating, setVideoDraftCreating] = useState(false);
  const [pendingVideoDraft, setPendingVideoDraft] = useState<string>();
  const videoDraftLock = useRef(false);
  const videoEntryMounted = useRef(true);
  useEffect(() => { videoEntryMounted.current = true; return () => { videoEntryMounted.current = false; }; }, []);
  const videoDraftIntent = useRef<{ client: CreationArtifactsApiClient; fingerprint: string; key: string }>();
  const videoEntryContext = useRef({ client: creationArtifactsApiClient, subtab, videoSubtab: effectiveVideoSubtab, artifactId: activeCreationArtifact?.id });
  videoEntryContext.current = { client: creationArtifactsApiClient, subtab, videoSubtab: effectiveVideoSubtab, artifactId: activeCreationArtifact?.id };
  const latestGenerateCurrentCreation = useRef(generateCurrentCreation);
  latestGenerateCurrentCreation.current = generateCurrentCreation;
  useEffect(() => {
    if (!pendingVideoDraft) return;
    if (subtab !== "video" || effectiveVideoSubtab !== "general") { setPendingVideoDraft(undefined); return; }
    if (activeCreationArtifact?.id !== pendingVideoDraft) return;
    if (videoPrimaryGenerateState.artifactId !== pendingVideoDraft
      || videoPrimaryGenerateState.revisionId !== activeCreationArtifact.revisionId
      || videoPrimaryGenerateState.revisionChecksum !== activeCreationArtifact.revisionChecksum) return;
    if (!videoPrimaryGenerateState.ready) {
      const reason = videoPrimaryGenerateState.reason;
      if (reason && !/^(Loading saved video settings|Checking video generation readiness)/.test(reason)) {
        setPendingVideoDraft(undefined); setNotice(reason);
      }
      return;
    }
    setPendingVideoDraft(undefined);
    void latestGenerateCurrentCreation.current();
  }, [pendingVideoDraft, activeCreationArtifact, subtab, effectiveVideoSubtab, videoPrimaryGenerateState]);
  const generateVideoFromSurface = async () => {
    if (effectiveVideoSubtab === "previs") return;
    if (activeCreationArtifact?.media === "video") { await generateCurrentCreation(); return; }
    if (!creationArtifactsApiClient) { await videoGenerateRef.current?.(); return; }
    if (!onCreationArtifactSelect || videoDraftLock.current) return;
    const context = videoEntryContext.current;
    const state = videoCreationStateRef.current;
    const input = { media: "video" as const, prompt, negative: state?.negative, references: state?.references, settings: state?.settings };
    const fingerprint = JSON.stringify(input);
    if (videoDraftIntent.current?.client !== creationArtifactsApiClient || videoDraftIntent.current.fingerprint !== fingerprint) {
      videoDraftIntent.current = { client: creationArtifactsApiClient, fingerprint, key: `video-create-${crypto.randomUUID()}` };
    }
    videoDraftLock.current = true; setVideoDraftCreating(true);
    try {
      const created = await creationArtifactsApiClient.create({ ...input, idempotencyKey: videoDraftIntent.current.key });
      const current = videoEntryContext.current;
      if (!videoEntryMounted.current) return;
      if (current.client !== context.client || current.subtab !== "video" || current.videoSubtab !== "general" || current.artifactId !== context.artifactId) return;
      setPendingVideoDraft(created.id);
      onCreationArtifactSelect(created);
    } catch (error) {
      if (videoEntryMounted.current && videoEntryContext.current.client === context.client) setNotice(error instanceof Error ? error.message : "動画の作業文書を作成できませんでした。");
    } finally { videoDraftLock.current = false; if (videoEntryMounted.current) setVideoDraftCreating(false); }
  };
  const startedVideoJob = useRef<{ id: string; artifactId?: string; client: VideoApiClient }>();
  const imageReferencePickerRef = useRef<{ current?: (assetId?: string, role?: string) => void }>({});
  const [imageReferenceRoles, setImageReferenceRoles] = useState<Array<{ value: string; label: string }>>([]);
  const videoReferencePickerRef = useRef<{ current?: (assetId?: string) => void }>({});
  const mediaFirstImage = Boolean(subtab === "compose" && imagePrimarySurface);
  const mediaFirstVideo = Boolean(subtab === "video" && videoPrimarySurface && effectiveVideoSubtab === "general" && resolvedVideoApiClient
    && (!simulationAllowed || imageGenerationApiClient || creationArtifactsApiClient));
  // General Video owns this live readiness projection. H3 / Video Director
  // must keep CurrentCreation's existing undefined-state Generate gate.
  const currentCreationPrimaryGenerateState = activeCreationArtifact?.media === "image"
    ? imagePrimaryGenerateState
    : activeCreationArtifact?.media === "video" && videoPrimarySurface && effectiveVideoSubtab === "general"
      ? videoPrimaryGenerateState
      : undefined;
  const previousMediaFirstImageRef = useRef(mediaFirstImage);
  const previousMediaFirstVideoRef = useRef(mediaFirstVideo);
  useLayoutEffect(() => {
    if (mediaFirstImage && !previousMediaFirstImageRef.current) {
      setImagePrimaryGenerateState({ ready: false, reason: "Checking image generation readiness." });
    }
    previousMediaFirstImageRef.current = mediaFirstImage;
  }, [mediaFirstImage]);
  useLayoutEffect(() => {
    if (mediaFirstVideo && !previousMediaFirstVideoRef.current) {
      setVideoPrimaryGenerateState({ ready: false, reason: "Checking video generation readiness." });
    }
    previousMediaFirstVideoRef.current = mediaFirstVideo;
  }, [mediaFirstVideo]);
  const frameContext = activeCreationArtifact?.settings.video_frame_context as VideoFrameContext | undefined;
  const conversationKey = `${projectScopeKey ?? ""}:${activeCreationArtifact?.id ?? ""}:${subtab}:${previewSelectionKey(conversationPreview)}`;
  const conversationKeyRef = useRef(conversationKey);
  conversationKeyRef.current = conversationKey;
  const openInpaintRef = useRef<() => void>();
  const prepareConversationRef = useRef<(instruction?: string, signal?: AbortSignal) => Promise<AssistantArtifact>>();
  prepareConversationRef.current = async (instruction, signal) => {
    const key = conversationKeyRef.current;
    const artifact = activeCreationArtifact;
    if (!artifact || !assistantEditingApiClient || !onCreationArtifactSave) throw new Error("会話する作品を作成または選択してください。");
    const imageDraft = subtab === "compose" ? imageAssistantDraftRef.current?.() : undefined;
    if (imageDraft?.saveBlockReason) throw new Error(imageDraft.saveBlockReason);
    let state = subtab === "compose" ? imageDraft?.state : videoCreationStateRef.current;
    const draftPrompt = imageDraft?.prompt ?? prompt;
    if (!state) throw new Error("制作設定を読み込み中です。しばらく待ってください。");
    if (conversationPreview) {
      if (conversationPreview.media === "video") throw new Error("選択動画そのものの直接編集は未対応です。画像参照からの動画生成は既存Video設定で行えます。");
      if (instruction && requestsMaskedEdit(instruction) && inpaintBridge?.detectMask) {
        state = await inpaintBridge.detectMask(instruction, signal);
        if (signal?.aborted || conversationKeyRef.current !== key) throw new Error("領域認識中に選択が変わったか停止されました。");
      }
      state = prepareImagePreviewState(conversationPreview, imageAssets, state, imageDraft?.roles ?? [], instruction);
    }
    const changed = draftPrompt !== artifact.prompt || !samePreviewState(state, artifact);
    if (changed) await onCreationArtifactSave(artifact, draftPrompt, state, { preserveConversation: true });
    if (conversationKeyRef.current !== key) throw new Error("プレビューの選択が変わりました。現在の画像へ指示し直してください。");
    const current = await assistantEditingApiClient.getArtifact(artifact.id);
    if (conversationKeyRef.current !== key) throw new Error("プレビューの選択が変わりました。現在の画像へ指示し直してください。");
    const issue = maskedEditIssue(state.settings ?? {}, state.references ?? []);
    if (issue) throw new Error(issue);
    return current;
  };
  const conversationGenerateRef = useRef<(revision: AssistantArtifact) => Promise<void>>();
  conversationGenerateRef.current = async (revision) => {
    const ready = subtab === "compose" ? imagePrimaryGenerateState : videoPrimaryGenerateState;
    if (!ready.ready) throw new Error(ready.reason ?? "生成設定を確認してください。");
    if (ready.artifactId !== revision.artifactId || ready.revisionId !== revision.currentRevisionId || ready.revisionChecksum !== revision.currentRevisionChecksum) throw new Error("編集revisionと生成設定が一致しません。会話を再接続してから生成してください。");
    if (conversationPreview && !revision.currentRevision.references.some(pin => pin.source_type === "asset" && pin.reference_id === conversationPreview.assetId && pin.checksum === conversationPreview.checksum && ["image-to-image", "inpaint", "reference"].includes(pin.role))) throw new Error("現在のプレビューへ指示を送ってから生成してください。");
    const handler = subtab === "compose" ? imageGenerateRef.current : generateVideoFromSurface;
    if (!handler) throw new Error("生成経路を読み込み中です。");
    await handler();
  };
  const conversationReady = subtab === "compose" ? imagePrimaryGenerateState : videoPrimaryGenerateState;
  const conversationBlocked = conversationPreview?.media === "video" ? "選択動画の直接編集は未対応です。画像参照からの動画生成には既存Video設定を使用してください。" : !activeCreationArtifact ? "会話する作品を作成または選択してください。" : undefined;
  useEffect(() => {
    if (!mediaFirstImage && !mediaFirstVideo) { onPreviewConversationChange?.(undefined); return; }
    const key = conversationKey;
    onPreviewConversationChange?.({ key, label: frameContext && conversationPreview?.sourceKind === "video_frame" ? `動画フレーム · ${(frameContext.timestamp_ms / 1000).toFixed(3)}s · 1フレーム画像 · ${frameContext.width} × ${frameContext.height}` : conversationPreview ? `${conversationPreview.media === "image" ? "選択画像" : "選択動画"} · ${conversationPreview.width ?? "?"} × ${conversationPreview.height ?? "?"}` : "現在の制作設定", blockedReason: conversationBlocked,
      editRegion: subtab === "compose" ? () => openInpaintRef.current?.() : undefined,
      prepare: async (instruction, signal) => { if (conversationKeyRef.current !== key) throw new Error("プレビューの選択が変わりました。"); return prepareConversationRef.current!(instruction, signal); },
      generate: async (revision) => { if (conversationKeyRef.current !== key) throw new Error("プレビューの選択が変わりました。"); await conversationGenerateRef.current?.(revision); },
      generateReady: conversationReady.ready && !conversationBlocked, generateReason: conversationReady.reason,
    });
    return () => onPreviewConversationChange?.(undefined);
    // 実行closureはrefから読む。選択・capabilityの変化だけを親へ通知する。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversationKey, conversationPreview?.width, conversationPreview?.height, conversationBlocked, conversationReady.ready, conversationReady.reason, mediaFirstImage, mediaFirstVideo, onPreviewConversationChange]);
  const imageComposerOwnsPrompt = subtab === "compose" && Boolean(imageGenerationApiClient);
  const videoComposerOwnsPrompt = subtab === "video" && videoPrimarySurface && effectiveVideoSubtab === "general";
  const documentArtifact = activeCreationArtifact?.media === (subtab === "video" ? "video" : "image") ? activeCreationArtifact : undefined;
  const saveCurrentDraft = documentArtifact && !documentArtifact.id.startsWith("vpl_") && onCreationArtifactSave
    ? async () => {
      if (imageComposerOwnsPrompt) {
        const draft = imageAssistantDraftRef.current?.();
        if (draft?.saveBlockReason) throw new Error(draft.saveBlockReason);
        if (draft?.prompt.trim()) await onCreationArtifactSave(documentArtifact, draft.prompt, draft.state);
      } else {
        await onCreationArtifactSave(documentArtifact, prompt, documentArtifact.media === "video" ? videoCreationStateRef.current : undefined);
      }
    }
    : undefined;
  const creationOutputAction = (action: CurrentCreationOutputAction, output?: CreationArtifact["latestOutput"]) => {
    if (action === "edit" && (imageComposerOwnsPrompt || videoComposerOwnsPrompt)) {
      window.dispatchEvent(new Event("studio:edit-create"));
      window.requestAnimationFrame(() => document.getElementById(imageComposerOwnsPrompt ? "image-positive-prompt" : "video-final-prompt")?.focus());
      return;
    }
    if (action === "variation" && subtab === "compose") {
      const handler = imageVariationRef.current;
      if (handler) void handler();
      else setNotice("Image variations are still loading; try again when the verified adapter is ready.");
      return;
    }
    onCreationOutputAction?.(action, output);
  };

  const mediaFirstStageArtifact = mediaFirstImage
    ? (activeCreationArtifact?.media === "image" ? activeCreationArtifact : undefined)
    : mediaFirstVideo && activeCreationArtifact?.media === "video"
      ? activeCreationArtifact
      : undefined;
  const mediaFirstBodyRepairAvailable = mediaFirstImage && bodyRepairAvailable === true;
  const mediaFirstBodyRepairReason = mediaFirstImage
    ? bodyRepairReason
    : "Body Repair is only available for image outputs.";
  const creativeMemoryPanel = creativeMemoryApiClient && onCreativeMemoryGoalsChange && onCurrentCreativeMemoryGoalChange
    ? <CreativeMemoryContextPanel apiClient={creativeMemoryApiClient} goals={creativeMemoryGoals} currentGoalId={currentCreativeMemoryGoalId} onGoalsChange={onCreativeMemoryGoalsChange} onCurrentGoalChange={onCurrentCreativeMemoryGoalChange} prompt={prompt} setPrompt={setPrompt} media={subtab === "video" ? "video" : "image"} artifact={activeCreationArtifact} onOpenMemory={onOpenCreativeMemory} />
    : undefined;


  const videoNavigation = <VideoModeNavigation value={effectiveVideoSubtab === "general" ? "general" : effectiveVideoSubtab === "previs" ? "previs" : h3Surface} generalAvailable={genericVideoPrimaryAvailable} previsAvailable={Boolean(previsVideoApiClient) || effectiveVideoSubtab === "previs"} productionAvailable={Boolean(resolvedH3ApiClient?.production)} onChange={mode => { if (mode === "single" || mode === "production") setH3Surface(mode === "production" ? "production" : "single"); onVideoSubtabChange?.(mode === "previs" ? "previs" : mode === "general" ? "general" : "h3"); }} />;

  // プレビズは既存Video内の制作mode。独自の2操作と承認境界を保つ。
  if (subtab === "video" && effectiveVideoSubtab === "previs") {
    return <div className="llm-shell director-shell">
      {videoNavigation}
      <div id="video-panel-previs" role="tabpanel" aria-labelledby="video-tab-previs" className="video-host">
        {previsVideoApiClient ? <PrevisVideoWorkspace key={projectScopeKey} apiClient={previsVideoApiClient} videoApiClient={resolvedVideoApiClient} creationArtifactsApiClient={creationArtifactsApiClient} assets={[...new Map([...imageAssets, ...(videoAssets ?? [])].map(asset => [asset.assetId, asset])).values()]} loadAssetMedia={loadAssetMedia} onAssetChange={onAssetChange} onRunStarted={onPrevisRunStarted} onOpenLibrary={onOpenLibrary} onOpenGallery={() => onOpenGallery()} onCreationArtifactCreated={artifact => { onCreationArtifactSelect?.(artifact); onVideoSubtabChange?.("general"); }} onH3ProductionHandoff={resolvedH3ApiClient?.production ? handoff => { setPrevisH3Handoff(handoff); setH3Surface("production"); onVideoSubtabChange?.("h3"); } : undefined} sessionId={previsSessionId} onSessionChange={onPrevisSessionChange} /> : <section className="video-controls-unavailable" role="region" aria-label="プレビズからアニメ化"><p>プレビズ制作APIを利用できません。</p></section>}
      </div>
    </div>;
  }

  if (mediaFirstImage || mediaFirstVideo) {
    return <div className="llm-shell media-first-shell">
      <MediaCreateWorkspace
        videoApiClient={mediaFirstVideo ? resolvedVideoApiClient : undefined}
        projectScopeKey={projectScopeKey}
        openInpaintRef={openInpaintRef}
        onOpenStyleTuning={mediaFirstImage && onOpenStyleTuning ? () => onOpenStyleTuning(styleTuningDraftRef.current?.()) : undefined}
        previewOutput={imageStage.previewOutput ?? (mediaFirstImage ? videoFramePreview(activeCreationArtifact, imageAssets) : undefined)}
        onVideoFrameEdit={onVideoFrameEdit}
        onPreviewChange={setConversationPreview}
        shelf={<WorkbenchShelf onLoadOutputSettings={mediaFirstImage ? onLoadImageOutputSettings : onLoadVideoOutputSettings} referenceActions={mediaFirstImage ? imageReferenceRoles.map(role => ({ label: role.label, available: output => output.media === "image" && imageAssets.some(asset => asset.assetId === output.assetId && asset.state === "ready"), apply: output => imageReferencePickerRef.current.current?.(output.assetId, role.value) })) : undefined} key={mediaFirstImage ? "image" : "video"} onPreview={setHistoryPreview} outputs={historyOutputs.filter((item): item is NonNullable<typeof item> => Boolean(item && item.media === (mediaFirstImage ? "image" : "video")))} artifacts={creationArtifacts.filter(item => item.media === (mediaFirstImage ? "image" : "video"))} activeId={activeCreationArtifact?.id} loadAssetMedia={loadAssetMedia} onSelect={onCreationArtifactSelect} onHistory={() => creationOutputAction("view-history")} assets={mediaFirstImage ? imageAssets.filter(asset => asset.mediaType === "picture") : videoAssets} onAssetSelect={assetId => { if (mediaFirstImage) imageReferencePickerRef.current.current?.(assetId); else videoReferencePickerRef.current.current?.(assetId); }} />}
        media={mediaFirstImage ? "image" : "video"}
        subtab={subtab === "video" ? "video" : "compose"}
        onSubtabChange={onSubtabChange}
        artifact={mediaFirstStageArtifact}
        loadAssetMedia={loadAssetMedia}
        primaryGenerateState={mediaFirstImage ? imagePrimaryGenerateState : activeCreationArtifact?.media !== "video" && creationArtifactsApiClient && !onCreationArtifactSelect ? { ready: false, reason: "動画の作成先を選択してください。" } : videoPrimaryGenerateState}
        generationJob={mediaFirstImage ? activeImageGenerationJob : undefined}
        onCancelGeneration={mediaFirstImage && imageGenerationApiClient?.cancelGeneration && activeImageGenerationJob ? async () => { const next = await imageGenerationApiClient.cancelGeneration!(activeImageGenerationJob.id); handleImageJobUpdate(next); } : undefined}
        onOutputAction={creationOutputAction}
        onOpenHelp={onOpenHelp}
        onOpenLibrary={onOpenLibrary}
        onOpenSettings={onOpenSettings}
        inpaintBridge={inpaintBridge}
        bodyRepairAvailable={mediaFirstBodyRepairAvailable}
        bodyRepairReason={mediaFirstBodyRepairReason}
        onBodyRepair={mediaFirstImage ? onBodyRepair : undefined}
        variationAvailable={mediaFirstImage && Boolean(variationProgramApiClient)}
        variationReason={mediaFirstImage && !variationProgramApiClient ? "Variation is unavailable until its canonical V2 adapter is ready." : undefined}
        contextNotice={frameContext ? `元動画 ${ (frameContext.timestamp_ms / 1000).toFixed(3)}s の1フレーム画像 · 全体または指定マスクを編集 · Create Video で新しい動画を作成` : undefined}
        notice={notice}
        onGenerate={mediaFirstVideo ? generateVideoFromSurface : undefined}
        generateBusy={Boolean(creationArtifactsBusy || videoDraftCreating || pendingVideoDraft || pendingSavedVideoGeneration)}
        videoSubtab={effectiveVideoSubtab === "h3" ? "h3" : "general"}
        onVideoSubtabChange={onVideoSubtabChange}
        videoNavigation={videoNavigation}
        showVideoModes={!creationArtifactsApiClient || Boolean(resolvedH3ApiClient?.production) || Boolean(previsVideoApiClient)}
        memoryPanel={creativeMemoryPanel}
        toolstrip={<>
          {creationArtifactsApiClient && !productionActive && <CreationArtifactSwitcher artifacts={creationArtifacts} activeId={activeCreationArtifact?.id} busy={creationArtifactsBusy} error={creationArtifactsError} onSelect={(artifact) => onCreationArtifactSelect?.(artifact)} onCreate={(media) => onCreationArtifactCreate?.(media)} onRename={(artifact, label) => onCreationArtifactRename?.(artifact, label)} />}
          {creationArtifactsApiClient && effectiveVideoSubtab !== "h3" && !productionActive && (subtab === "compose" || subtab === "video") && <CurrentCreation artifact={activeCreationArtifact} prompt={prompt} promptReady={imageComposerOwnsPrompt ? imageDraftReadiness.promptReady : undefined} saveBlockReason={imageComposerOwnsPrompt ? imageDraftReadiness.saveBlockReason : undefined} onPromptChange={imageComposerOwnsPrompt || videoComposerOwnsPrompt ? undefined : setPrompt} primaryGenerateState={currentCreationPrimaryGenerateState} onOpenAdvanced={onOpenAdvanced ?? onOpenSettings} onOpenAssistant={onOpenAssistant} onSave={saveCurrentDraft} onSaveError={(reason) => { if (reason instanceof StudioApiError && reason.status === 409) { setNotice("This Project revision changed elsewhere. Reload the creation before saving."); } else { setNotice(reason instanceof Error ? reason.message : "The Project revision could not be saved."); } }} onOutputAction={creationOutputAction} loadAssetMedia={loadAssetMedia} busy={Boolean(creationArtifactsBusy || !activeCreationArtifact)} />}
        </>}
      >
        {mediaFirstImage ? <>
          {imagePrimarySurface && !imageGenerationApiClient && <MediaCapabilityUnavailable label="Image generation" onOpenSettings={onOpenSettings} />}
          {promptLlmCatalogControl}
          {imageGenerationApiClient && <div id="create-panel-compose" role="tabpanel" aria-label="Image workspace" style={{ display: "contents" }}><ImageGenerationComposer sharedCharacterClient={sharedCharacterClient} onDraftMutation={onImageDraftMutation} onOpenMaterials={onOpenMaterials} characterCatalogProjectId={characterCatalogProjectId} characterCatalogApiClient={characterCatalogApiClient} projectScopeKey={projectScopeKey} previewOutput={conversationPreview} previewOutputIsExplicit={imageStage.hasExplicitPreview} assistantDraftRef={imageAssistantDraftRef} apiClient={imageStage.apiClient!} imageCatalogRefreshKey={imageCatalogRefreshKey} imageToolsApiClient={imageToolsApiClient} canvasApiClient={canvasApiClient} mossCaptionApiClient={mossCaptionApiClient} repairSequenceApiClient={repairSequenceApiClient} pendingMetadataRestore={pendingMetadataRestore} onMetadataRestoreConsumed={onMetadataRestoreConsumed} metadataRestoreIsCurrent={metadataRestoreIsCurrent} onMetadataRestoreApplied={onMetadataRestoreApplied} pendingBatchPrompts={pendingBatchPrompts} onBatchPromptsConsumed={onBatchPromptsConsumed} assets={imageAssets} onAssetChange={onAssetChange} prompt={prompt} promptAssistant={imagePromptAssistant} setPrompt={(value) => { if (!revisionAssistantEnabled || !assistantArtifact) setPrompt(value); }} assistantArtifact={assistantArtifact} activeCreationArtifact={activeCreationArtifact?.media === "image" ? activeCreationArtifact : undefined} creationArtifactRestoreEpoch={creationArtifactRestoreEpoch} creationArtifactSaveTransition={creationArtifactSaveTransition} onCreationArtifactSave={onCreationArtifactSave} onJobCreated={handleImageJobUpdate} onOpenLibrary={onOpenLibrary} onOpenSettings={onOpenSettings} loadAssetMedia={loadAssetMedia} assistantEditingEnabled={revisionAssistantEnabled} variationProgramApiClient={variationProgramApiClient} activePresetIds={activePresetIds} presetItems={presetItems} presetApiClient={presetApiClient} onPresetStackChange={onPresetStackChange} onSaveAsPreset={onSaveAsPreset} onOpenHelp={onOpenHelp} pendingPromptComponent={pendingPromptComponent} onPromptComponentConsumed={onPromptComponentConsumed} hidePrimaryGenerate={false} primaryGenerateRef={imageGenerateRef} styleTuningDraftRef={styleTuningDraftRef} pendingStyleTags={pendingStyleTags} onStyleTagsConsumed={onStyleTagsConsumed} openVariationRef={imageVariationRef} onDraftReadinessChange={setImageDraftReadiness} onPrimaryGenerateStateChange={setImagePrimaryGenerateState} consolidatedPrimary={imageConsolidatedPrimary} referencePickerRef={imageReferencePickerRef.current} onReferenceRolesChange={setImageReferenceRoles} mediaFirst onInpaintBridgeChange={setInpaintBridge} /></div>}
        </> : <div id="create-panel-video" role="tabpanel" aria-label="Video workspace" className="video-host" style={{ display: "contents" }}>{genericVideoPrimaryAvailable && resolvedVideoApiClient
          ? <div id="video-panel-general" role="tabpanel" aria-labelledby="video-tab-general" style={{ display: "contents" }}><VideoWorkspace variationProgramApiClient={variationProgramApiClient} creationArtifactSaving={creationArtifactsBusy} apiClient={resolvedVideoApiClient} assets={videoAssets} assistantArtifact={assistantArtifact} onJobChange={(job, meta) => {
            if (job && (meta.origin === "user-start" || meta.origin === "retry")) startedVideoJob.current = { id: job.id, artifactId: activeCreationArtifact?.id, client: resolvedVideoApiClient };
            const started = startedVideoJob.current;
            if (job?.status === "succeeded" && job.output && started?.id === job.id && started.artifactId === activeCreationArtifact?.id && started.client === resolvedVideoApiClient) {
              setHistoryPreview({ ...job.output, media: "video", status: "succeeded", createdAt: job.createdAt, updatedAt: job.updatedAt });
            }
            onVideoJobChange?.(job, meta);
          }} onAssetChange={onAssetChange} loadAssetMedia={loadAssetMedia} onOpenLibrary={onOpenLibrary} onOpenGallery={() => onOpenGallery()} allowSimulation={allowSimulation} onAssistantArtifactChange={revisionAssistantEnabled ? onAssistantArtifactChange : undefined} primaryGenerateRef={videoGenerateRef} currentPrompt={prompt} onCurrentPromptChange={setPrompt} creationArtifactReferences={activeCreationArtifact?.media === "video" ? activeCreationArtifact.references : undefined} creationArtifactSettings={activeCreationArtifact?.media === "video" ? activeCreationArtifact.settings : undefined} creationArtifactRestoreEpoch={creationArtifactRestoreEpoch} creationArtifactId={activeCreationArtifact?.media === "video" ? activeCreationArtifact.id : undefined} creationArtifactRevisionId={activeCreationArtifact?.media === "video" ? activeCreationArtifact.revisionId : undefined} creationArtifactRevisionChecksum={activeCreationArtifact?.media === "video" ? activeCreationArtifact.revisionChecksum : undefined} videoSaveTransitionToken={pendingSaveTransitionToken} consolidatedPrimary={videoConsolidatedPrimary} onCurrentCreationStateChange={(state) => { videoCreationStateRef.current = state; }} onPrimaryGenerateStateChange={setVideoPrimaryGenerateState} referencePickerRef={videoReferencePickerRef.current} mediaFirst /></div>
          : <section className="video-controls-unavailable" role="region" aria-label="Video controls"><MediaCapabilityUnavailable label="Video generation" onOpenSettings={onOpenSettings} /></section>}</div>}
      </MediaCreateWorkspace>
      {notice && <div className="llm-notice" role="status">{notice}</div>}
    </div>;
  }

  return <div className={`llm-shell${subtab === "video" ? " director-shell" : ""}`}>
    {subtab === "video" && videoNavigation}

    <details className="workbench-document-menu"><summary>Creation / New / Rename</summary>{creationArtifactsApiClient && !productionActive && <CreationArtifactSwitcher artifacts={creationArtifacts} activeId={activeCreationArtifact?.id} busy={creationArtifactsBusy} error={creationArtifactsError} onSelect={(artifact) => onCreationArtifactSelect?.(artifact)} onCreate={(media) => onCreationArtifactCreate?.(media)} onRename={(artifact, label) => onCreationArtifactRename?.(artifact, label)} />}</details>
      {creationArtifactsApiClient && effectiveVideoSubtab !== "h3" && !productionActive && (subtab === "compose" || subtab === "video") && <CurrentCreation artifact={activeCreationArtifact} prompt={prompt} promptReady={imageComposerOwnsPrompt ? imageDraftReadiness.promptReady : undefined} saveBlockReason={imageComposerOwnsPrompt ? imageDraftReadiness.saveBlockReason : undefined} onPromptChange={imageComposerOwnsPrompt || videoComposerOwnsPrompt ? undefined : setPrompt} onGenerate={currentCreationGenerationAvailable ? generateCurrentCreation : undefined} primaryGenerateState={currentCreationPrimaryGenerateState} generationJob={activeCreationArtifact?.media === "image" ? activeImageGenerationJob : undefined} onOpenAdvanced={onOpenAdvanced ?? onOpenSettings} onOpenAssistant={onOpenAssistant} onSave={saveCurrentDraft} onSaveError={(reason) => { if (reason instanceof StudioApiError && reason.status === 409) { setNotice("This Project revision changed elsewhere. Reload the creation before saving."); } else { setNotice(reason instanceof Error ? reason.message : "The Project revision could not be saved."); } }} onOutputAction={creationOutputAction} loadAssetMedia={loadAssetMedia} busy={Boolean(creationArtifactsBusy || !activeCreationArtifact)} />}
    {creativeMemoryPanel && <details className="workbench-memory-menu"><summary>Creative Memory</summary>{creativeMemoryPanel}</details>}
    <div className="create-subtabs" role="tablist" aria-label="Create media">{(["compose", "video"] as CreateSubtab[]).map((item) => { const tabId = `create-tab-${item}`; const panelId = `create-panel-${item}`; const shortcut = item === "compose" ? "Alt+Shift+1" : "Alt+Shift+3"; return <button id={tabId} role="tab" aria-label={item === "video" ? "Video" : "Image / Generate"} aria-controls={panelId} aria-keyshortcuts={shortcut} aria-selected={subtab === item} className={subtab === item ? "create-subtab active" : "create-subtab"} key={item} onClick={() => onSubtabChange?.(item)}>{item === "video" ? "Video" : "Image"}<small>{primaryMediaSurface || creationArtifactsApiClient ? "Generate" : simulationAllowed ? (item === "video" ? "Generate + Director" : "Generate + Storyboard") : "Generate"}</small></button>; })}</div>
      {subtab === "pipeline" ? <div id="create-panel-pipeline" role="tabpanel" aria-labelledby="create-tab-pipeline" className="pipeline-host">{pipelineSimulationOnly && <div className="simulation-badge" role="status">Simulation only · no production Run evidence</div>}<PipelineWorkspace apiClient={pipelineApiClient} stageContracts={pipelineStageContracts} patterns={pipelinePatterns} identities={pipelineIdentities} renderProfileId={pipelineRenderProfileId} onRunChange={onPipelineRunChange} /></div> : subtab === "video" ? <div id="create-panel-video" role="tabpanel" aria-label="Video workspace" className="video-host">{effectiveVideoSubtab === "general"
            ? genericVideoPrimaryAvailable && resolvedVideoApiClient
              ? <div id="video-panel-general" role="tabpanel" aria-labelledby="video-tab-general"><VideoWorkspace variationProgramApiClient={variationProgramApiClient} creationArtifactSaving={creationArtifactsBusy} apiClient={resolvedVideoApiClient} assets={videoAssets} assistantArtifact={assistantArtifact} onJobChange={(job, meta) => {
            if (job && (meta.origin === "user-start" || meta.origin === "retry")) startedVideoJob.current = { id: job.id, artifactId: activeCreationArtifact?.id, client: resolvedVideoApiClient };
            const started = startedVideoJob.current;
            if (job?.status === "succeeded" && job.output && started?.id === job.id && started.artifactId === activeCreationArtifact?.id && started.client === resolvedVideoApiClient) {
              setHistoryPreview({ ...job.output, media: "video", status: "succeeded", createdAt: job.createdAt, updatedAt: job.updatedAt });
            }
            onVideoJobChange?.(job, meta);
          }} onAssetChange={onAssetChange} loadAssetMedia={loadAssetMedia} onOpenLibrary={onOpenLibrary} onOpenGallery={() => onOpenGallery()} allowSimulation={allowSimulation} onAssistantArtifactChange={revisionAssistantEnabled ? onAssistantArtifactChange : undefined} primaryGenerateRef={videoGenerateRef} currentPrompt={prompt} onCurrentPromptChange={setPrompt} creationArtifactReferences={activeCreationArtifact?.media === "video" ? activeCreationArtifact.references : undefined} creationArtifactSettings={activeCreationArtifact?.media === "video" ? activeCreationArtifact.settings : undefined} creationArtifactRestoreEpoch={creationArtifactRestoreEpoch} creationArtifactId={activeCreationArtifact?.media === "video" ? activeCreationArtifact.id : undefined} creationArtifactRevisionId={activeCreationArtifact?.media === "video" ? activeCreationArtifact.revisionId : undefined} creationArtifactRevisionChecksum={activeCreationArtifact?.media === "video" ? activeCreationArtifact.revisionChecksum : undefined} videoSaveTransitionToken={pendingSaveTransitionToken} consolidatedPrimary={videoConsolidatedPrimary} onCurrentCreationStateChange={(state) => { videoCreationStateRef.current = state; }} onPrimaryGenerateStateChange={setVideoPrimaryGenerateState} /></div>
              : <section className="video-controls-unavailable" role="region" aria-label="Video controls"><MediaCapabilityUnavailable label="Video generation" onOpenSettings={onOpenSettings} /></section>
            : resolvedH3ApiClient
              ? <div id="video-panel-h3" role="tabpanel" aria-labelledby="video-tab-h3">

                {h3Surface === "production" && resolvedH3ApiClient.production
                  ? <H3ProductionWorkspace onOpenAssistant={onOpenAssistant} api={resolvedH3ApiClient.production} assets={[...new Map([...imageAssets, ...(videoAssets ?? [])].map(asset => [asset.assetId, asset])).values()]} onRunStarted={onH3RunStarted} onOpenLibrary={onOpenLibrary} onOpenGallery={() => onOpenGallery()} previsHandoff={previsH3Handoff} />
                  : <H3Workspace variationProgramApiClient={variationProgramApiClient} onOpenAssistant={onOpenAssistant} referenceAssets={[...imageAssets, ...(videoAssets ?? [])].filter((asset,index,all) => all.findIndex(item => item.assetId === asset.assetId) === index)} historyOutputs={historyOutputs.filter((item): item is NonNullable<typeof item> => Boolean(item && item.media === "video"))} onGenerate={creationArtifactsApiClient && activeCreationArtifact?.media === "video" ? generateCurrentCreation : undefined} historyArtifacts={creationArtifacts.filter(item => item.media === "video")} onSelectArtifact={onCreationArtifactSelect} apiClient={resolvedH3ApiClient} capabilityClient={apiClient} assets={h3Assets ?? identityPack?.assets ?? []} prompt={prompt} setPrompt={setPrompt} onManualGenerate={onManualGenerate} onOpenLibrary={onOpenLibrary} onOpenGallery={onOpenGallery} onRunStarted={onH3RunStarted} onAssistantStateChange={(h3) => { if (!onAssistantStateChange) return; if (!h3) { onAssistantStateChange(undefined); return; } onAssistantStateChange({ h3 }); }} onAssistantArtifactChange={revisionAssistantEnabled ? onAssistantArtifactChange : undefined} assistantArtifact={assistantArtifact?.media === "h3" ? assistantArtifact : undefined} creationArtifactId={activeCreationArtifact?.media === "video" ? activeCreationArtifact.id : undefined} creationArtifactRevisionId={activeCreationArtifact?.media === "video" ? activeCreationArtifact.revisionId : undefined} creationArtifactRevisionChecksum={activeCreationArtifact?.media === "video" ? activeCreationArtifact.revisionChecksum : undefined} creationArtifactReferences={activeCreationArtifact?.media === "video" ? activeCreationArtifact.references : undefined} creationArtifactSettings={activeCreationArtifact?.media === "video" ? activeCreationArtifact.settings : undefined} onCurrentCreationStateChange={(state) => { videoCreationStateRef.current = state; }} allowSimulation={allowSimulation} primaryGenerateRef={h3GenerateRef} hidePrimaryGenerate={false} consolidatedPrimary={false} stageArtifact={activeCreationArtifact?.media === "video" ? activeCreationArtifact : undefined} loadAssetMedia={loadAssetMedia} />}</div>
              : <section className="video-controls-unavailable" role="region" aria-label="Video controls"><MediaCapabilityUnavailable label="H3 video" onOpenSettings={onOpenSettings} /></section>}</div> : subtab !== "compose" ? <section id={`create-panel-${subtab}`} role="tabpanel" aria-labelledby={`create-tab-${subtab}`} className="llm-placeholder panel-card"><p className="eyebrow">CREATE / {subtab.toUpperCase()}</p><h2>Compose is the first vertical slice.</h2><p>Keep the same verified context and queue; this mode will reuse the plan boundary when it is enabled.</p><button className="secondary-button" onClick={() => onSubtabChange?.("compose")}>Back to Compose</button></section> : <>

      {imagePrimarySurface && !imageGenerationApiClient && <MediaCapabilityUnavailable label="Image generation" onOpenSettings={onOpenSettings} />}
      {promptLlmCatalogControl}
      {imageGenerationApiClient && <ImageGenerationComposer sharedCharacterClient={sharedCharacterClient} onDraftMutation={onImageDraftMutation} onOpenMaterials={onOpenMaterials} characterCatalogProjectId={characterCatalogProjectId} characterCatalogApiClient={characterCatalogApiClient} projectScopeKey={projectScopeKey} assistantDraftRef={imageAssistantDraftRef} apiClient={imageStage.apiClient!} imageCatalogRefreshKey={imageCatalogRefreshKey} imageToolsApiClient={imageToolsApiClient} canvasApiClient={canvasApiClient} mossCaptionApiClient={mossCaptionApiClient} repairSequenceApiClient={repairSequenceApiClient} pendingMetadataRestore={pendingMetadataRestore} onMetadataRestoreConsumed={onMetadataRestoreConsumed} metadataRestoreIsCurrent={metadataRestoreIsCurrent} onMetadataRestoreApplied={onMetadataRestoreApplied} pendingBatchPrompts={pendingBatchPrompts} onBatchPromptsConsumed={onBatchPromptsConsumed} assets={imageAssets} onAssetChange={onAssetChange} prompt={prompt} setPrompt={(value) => { if (!revisionAssistantEnabled || !assistantArtifact) setPrompt(value); }} assistantArtifact={assistantArtifact} activeCreationArtifact={activeCreationArtifact?.media === "image" ? activeCreationArtifact : undefined} creationArtifactRestoreEpoch={creationArtifactRestoreEpoch} creationArtifactSaveTransition={creationArtifactSaveTransition} onCreationArtifactSave={onCreationArtifactSave} onJobCreated={handleImageJobUpdate} onOpenLibrary={onOpenLibrary} onOpenSettings={onOpenSettings} loadAssetMedia={loadAssetMedia} assistantEditingEnabled={revisionAssistantEnabled} variationProgramApiClient={variationProgramApiClient} activePresetIds={activePresetIds} presetItems={presetItems} presetApiClient={presetApiClient} onPresetStackChange={onPresetStackChange} onSaveAsPreset={onSaveAsPreset} onOpenHelp={onOpenHelp} pendingPromptComponent={pendingPromptComponent} onPromptComponentConsumed={onPromptComponentConsumed} hidePrimaryGenerate={Boolean(creationArtifactsApiClient && activeCreationArtifact?.media === "image")} primaryGenerateRef={imageGenerateRef} styleTuningDraftRef={styleTuningDraftRef} pendingStyleTags={pendingStyleTags} onStyleTagsConsumed={onStyleTagsConsumed} openVariationRef={imageVariationRef} onDraftReadinessChange={setImageDraftReadiness} onPrimaryGenerateStateChange={setImagePrimaryGenerateState} consolidatedPrimary={imageConsolidatedPrimary} />}
      {!imageGenerationApiClient && <section className="llm-controls panel-card" aria-label="Image request">
        <div className="llm-card-heading"><div><p className="eyebrow">CREATE / IMAGE REQUEST</p><h2>Describe an image.</h2></div><span className="status-badge quiet">Direct request</span></div>
        <label className="field-label" htmlFor="prompt">Prompt</label>
        <textarea id="prompt" aria-label="Prompt" data-studio-shortcut-target="prompt" className="llm-manual-input studio-textarea" value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={6} placeholder="Describe the subject, light, and composition you want to generate…" />
        <div className="llm-request-actions"><button aria-label="Generate preview" data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" className="primary-button" type="button" onClick={() => void onManualGenerate()} disabled={!prompt.trim()}>Generate preview <span aria-hidden="true">→</span></button><p className="form-hint">The request goes directly to the canonical image Run API. Assistant revisions are opened from the current Project artifact.</p></div>
      </section>}
      </>}
    {notice && <div className="llm-notice" role="status">{notice}</div>}
  </div>;
}
