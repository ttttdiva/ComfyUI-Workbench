import { VideoComponentPicker } from "./VideoComponentPicker";
import type { VariationProgramApiClient } from "./api/variationProgramTypes";
import { H3ReferenceThumbnail } from "./H3ReferenceThumbnail";
import { ReferenceMediaPreview } from "./ReferenceMediaPreview";
import { H3ShotTimeline } from "./H3ShotTimeline";
import { StudioIcon } from "./StudioIcon";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import { InlineHelp } from "./components/ui";
import { MediaStage } from "./MediaStage";
import { WorkbenchShelf } from "./WorkbenchShelf";
import type { ProtectedMediaLoader } from "./Gallery";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import { useEffect, useMemo, useRef, useState } from "react";
import { defaultH3WorkflowControls } from "./api/h3Types";
import { capabilityRunnable } from "./api/llmClient";
import { useLocale } from "./i18n";
import type { IdentityAssetInput, LibraryAsset } from "./api/coreTypes";
import { createH3OperationToken, pickH3WorkflowSelectorOption, renderH3Content, validateH3Content, type H3VerifiedSelectorOption } from "./api/h3Client";
import type { H3ApiClient } from "./api/h3Types";
import type {
  AssistantCapability,
  AssistantRuntime,
} from "./api/llmTypes";
import type {
  H3Application,
  H3AssetBinding,
  H3BaseContent,
  H3Content,
  H3GuideRevision,
  H3GalleryContext,
  H3Kind,
  H3Mode,
  H3AssetMedia,
  H3Plan,
  H3PlanJob,
  H3ReferenceContent,
  H3Revision,
  H3Validation,
  H3ControlRegistry,
  H3WorkflowControlName,
  H3WorkflowControls,
  H3ContinuationChainItem,
} from "./api/h3Types";
import type { AssistantArtifact, GenerationReferencePin } from "./api/assistantEditingTypes";
import {
  cloneDirectorDraft,
  compileDirectorDraft,
  compileMotionGraphicsRequest,
  createDefaultDirectorDraft,
  draftHasMeaningfulContent,
  h3MotionGraphicsBrief,
  stableDraftId,
} from "./api/h3Draft";
import type {
  H3ComposerSurface,
  H3DirectorDraft,
  H3DialogueDraft,
  H3ReferenceDraft,
  H3SoundMode,
  H3Style,
} from "./api/h3Draft";

export interface H3WorkspaceProps {
  variationProgramApiClient?: VariationProgramApiClient;
  apiClient: H3ApiClient;
  onGenerate?: () => void | Promise<void>;
  onOpenAssistant?: () => void;
  stageArtifact?: CreationArtifact;
  historyArtifacts?: CreationArtifact[];
  referenceAssets?: LibraryAsset[];
  historyOutputs?: NonNullable<CreationArtifact["latestOutput"]>[];
  onSelectArtifact?: (artifact: CreationArtifact) => void;
  loadAssetMedia?: ProtectedMediaLoader;
  capabilityClient?: {
    getAssistantCapabilities: () => Promise<AssistantCapability[]>;
    getRuntime?: () => Promise<AssistantRuntime>;
  };
  assets?: IdentityAssetInput[];
  prompt: string;
  setPrompt: (value: string) => void;
  /** Kept for compatibility with the shared Compose shell; H3 never invokes
   * the generic image queue from this surface. */
  onManualGenerate?: () => Promise<void>;
  onOpenLibrary: () => void;
  onOpenGallery: (context?: H3GalleryContext) => void;
  /** Reports an explicitly confirmed H3 Run to the shared App lifecycle. */
  onRunStarted?: (runId: string) => void;
  onAssistantStateChange?: (state?: H3AssistantState) => void;
  /** Reports the canonical h3p_* plan to the shared Assistant revision sheet. */
  onAssistantArtifactChange?: (artifactId: string | undefined, media?: "image" | "video" | "h3") => void;
  /** Server-owned Assistant revision after Apply/reload; H3 rehydrates its
   * typed plan without replacing the existing workflow lifecycle. */
  assistantArtifact?: AssistantArtifact;
  /** Project Create Video document that owns H3 plan/output lineage. */
  creationArtifactId?: string;
  creationArtifactRevisionId?: string;
  creationArtifactRevisionChecksum?: string;
  creationArtifactReferences?: GenerationReferencePin[];
  creationArtifactSettings?: Record<string, unknown>;
  onCurrentCreationStateChange?: (state: { references?: GenerationReferencePin[]; settings?: Record<string, unknown> }) => void;
  allowSimulation?: boolean;
  /** Imperative bridge used by the consolidated Create shell's Generate action. */
  primaryGenerateRef?: { current?: () => void | Promise<void> };
  /** Hide the legacy planner button when the shell owns the primary action. */
  hidePrimaryGenerate?: boolean;
  /** Render only the user-facing Video projection; specialist H3 taxonomy is
   * kept for the Advanced/Director entry point. */
  consolidatedPrimary?: boolean;
}

export interface H3AssistantState {
  kind: H3Kind;
  request: string;
  status: string;
  planReady: boolean;
  validationValid: boolean;
  revisionReady: boolean;
  application?: H3Application;
  applicationStatus?: H3Application["status"];
  /** Shared queue lineage is semantic; transport IDs stay inside the adapter. */
  queue?: { label: string; status: "planning" | "awaiting_confirmation" | "confirmed"; outputReady: boolean };
  outputReady: boolean;
  workflowReady: boolean;
  notice?: string;
  actions: {
    plan: () => void;
    validate: () => void;
    apply: () => void;
    confirm: () => void;
    cancel: () => void;
    openLibrary: () => void;
    openGallery: () => void;
  };
}

type H3ModelOption = { providerId: string; modelId: string; providerLabel: string; modelLabel: string; enabled: boolean; verification: AssistantCapability["verification"] };

const modes: Array<{ value: H3Mode; label: string; hint: string }> = [
  { value: "T2VA", label: "T2VA · Text to video", hint: "No frame alignment" },
  { value: "I2VA", label: "I2VA · Image to video", hint: "First frame" },
  { value: "FL2VA", label: "FL2VA · First + last frame", hint: "First and last frame" },
  { value: "L2VA", label: "L2VA · Last frame to video", hint: "Last frame" },
];

const referenceSections = [
  ["summary", "Summary", "The reference-generation intent and requested motion."],
  ["retention_analysis", "Retention", "Retention marker and identity-preservation analysis."],
  ["detailed_description", "Detailed", "Shot, timing, camera, and subject actions."],
  ["overall_soundscape", "Soundscape", "Diegetic ambience and environmental sound."],
  ["non_diegetic_music", "Music", "Non-diegetic music direction."],
] as const;

function isSimulationAllowed(allowSimulation?: boolean): boolean {
  return allowSimulation === true;
}

function capabilityModels(capabilities: AssistantCapability[], purpose: "h3_base" | "h3_reference", simulationAllowed: boolean): H3ModelOption[] {
  const values: H3ModelOption[] = [];
  capabilities.forEach((capability) => {
    capability.models?.forEach((model) => {
      if (!model.capabilities.includes(purpose)) return;
      const fake = capability.verification === "fake" || model.verification === "fake";
      values.push({
        providerId: capability.providerId ?? "",
        modelId: model.id,
        providerLabel: capability.label,
        modelLabel: model.label,
        enabled: fake ? simulationAllowed : capabilityRunnable(capability) && capabilityRunnable(model),
        verification: fake ? "fake" : capability.verification,
      });
    });
    if (capability.modelId && capability.models?.[0]?.capabilities.includes(purpose)) {
      const fake = capability.verification === "fake";
      values.push({ providerId: capability.providerId ?? "", modelId: capability.modelId, providerLabel: capability.label, modelLabel: capability.label, enabled: fake ? simulationAllowed : capabilityRunnable(capability), verification: fake ? "fake" : capability.verification });
    }
  });
  return values.filter((item, index, all) => item.providerId && all.findIndex((candidate) => candidate.providerId === item.providerId && candidate.modelId === item.modelId) === index);
}

function guideForKind(guides: H3GuideRevision[], kind: H3Kind): H3GuideRevision | undefined {
  return guides.find((guide) => guide.kind === kind && guide.status === "active") ?? guides.find((guide) => guide.kind === kind);
}

function h3Label(kind: H3Kind): string { return kind === "base" ? "Base" : "Reference"; }

// Only the opaque application handle is persisted.  Access tokens and prompt
// content remain memory-only; the durable application is re-hydrated through
// the canonical GET endpoint when a new browser/client instance starts.
const H3_APPLICATION_SESSION_KEY = "generation-studio:h3:application";
function readStoredH3ApplicationId(): string | undefined {
  try {
    return typeof sessionStorage === "undefined" ? undefined : sessionStorage.getItem(H3_APPLICATION_SESSION_KEY) ?? undefined;
  } catch {
    return undefined;
  }
}

function statusLabel(job?: H3PlanJob): string {
  if (!job) return "Awaiting request";
  if (job.status === "queued") return "Plan queued";
  if (job.status === "running") return "Planning";
  if (job.status === "succeeded") return "Plan ready";
  if (job.status === "cancelled") return "Cancelled";
  return "Needs attention";
}

function planStatusLabel(status: H3Plan["status"]): string {
  if (status === "draft") return "h3.planStatusDraft";
  if (status === "previewed") return "h3.planStatusPreview";
  if (status === "validated") return "h3.planStatusValidated";
  return "h3.planStatusApplied";
}

function assetBindingLabel(asset: IdentityAssetInput | undefined, index: number, media: "picture" | "video" | "audio" = "picture"): `<Picture ${number}>` | `<Video ${number}>` | `<Audio ${number}>` {
  const name = media === "video" ? "Video" : media === "audio" ? "Audio" : "Picture";
  return `<${name} ${index + 1}>` as `<Picture ${number}>` | `<Video ${number}>` | `<Audio ${number}>`;
}

function nextReferenceLabel(bindings: Pick<H3AssetBinding, "label" | "mediaType">[], media: H3AssetMedia): H3AssetBinding["label"] {
  const name = media === "video" ? "Video" : media === "audio" ? "Audio" : "Picture";
  const used = new Set(bindings.filter((binding) => binding.mediaType === media).map((binding) => binding.label));
  let index = 1;
  while (used.has(`<${name} ${index}>` as H3AssetBinding["label"])) index += 1;
  return `<${name} ${index}>` as H3AssetBinding["label"];
}

function mediaTypeForAsset(asset: IdentityAssetInput): H3AssetMedia | undefined {
  const mime = (asset.mimeType ?? asset.file?.type ?? "").toLowerCase();
  if (mime.startsWith("image/")) return "picture";
  if (mime.startsWith("video/")) return "video";
  if (mime.startsWith("audio/")) return "audio";
  // Legacy browser-only and explicit simulation fixtures may not have MIME
  // metadata. Production Library records always retain the server MIME.
  return mime ? undefined : asset.mediaType ?? "picture";
}

function assetChecksum(asset: IdentityAssetInput | undefined): string | undefined { return asset?.checksum || undefined; }

function controlSupported(registry: H3ControlRegistry | undefined, name: H3WorkflowControlName): boolean {
  return Boolean(registry?.supportedControls.includes(name));
}

function adapterLabel(registry: H3ControlRegistry | undefined, id: string): string {
  return registry?.adapterOptions.find((option) => option.id === id)?.label ?? id;
}

function genericPipelinePresetIds(registry: H3ControlRegistry | undefined): string[] {
  const semanticIds = new Set(registry?.semanticPresets?.map((preset) => preset.id) ?? []);
  return (registry?.pipelinePresetIds ?? []).filter((id) => !semanticIds.has(id));
}

/** Filename-only display; never surface a filesystem path in the normal UI. */
function displayAdapterFileName(label: string): string {
  return label.replace(/^.*[/\\]/, "");
}

type H3SelectorPurpose = "h3_base" | "h3_reference";
type H3SingleFeature = "standard" | "character_swap";

/** Clamp director / workflow duration to the H3 seconds range (0.5–30, step 0.5). */
function clampDurationSeconds(raw: number): number {
  return Math.round(Math.min(30, Math.max(0.5, raw)) * 2) / 2;
}

function durationMsFromSeconds(seconds: number): number {
  return clampDurationSeconds(seconds) * 1000;
}

function secondsFromDurationMs(ms: number): number {
  return clampDurationSeconds(ms / 1000);
}

export function controlsForRegistry(registry: H3ControlRegistry | undefined, current: H3WorkflowControls = defaultH3WorkflowControls()): H3WorkflowControls {
  if (!registry) {
    return { ...defaultH3WorkflowControls(), duration_seconds: current.duration_seconds };
  }
  const supports = (name: H3WorkflowControlName) => registry.supportedControls.includes(name);
  const allowed = (value: string | null, values: string[]) => value && values.includes(value) ? value : null;
  const existingStages = new Map(current.stage_settings.map((item) => [item.stage, item]));
  const adapterId = supports("adapter") ? allowed(current.adapter_id, registry.adapterIds) : null;
  return {
    variation: supports("variation") ? current.variation : null,
    strength: supports("strength") ? current.strength : null,
    denoise: supports("denoise") ? current.denoise : null,
    seed: supports("seed") ? current.seed : null,
    reference_strength: supports("reference_strength") ? current.reference_strength : null,
    pipeline_preset_id: supports("pipeline_preset") ? allowed(current.pipeline_preset_id, registry.pipelinePresetIds) : null,
    generation_model_id: supports("model") ? allowed(current.generation_model_id, registry.modelIds) : null,
    adapter_id: adapterId,
    duration_seconds: current.duration_seconds,
    adapter_strength: supports("adapter") && adapterId ? current.adapter_strength : null,
    // The selector registry is the capability boundary for this semantic
    // toggle.  Never carry a stale true value into a selector that does not
    // advertise the runtime profile.
    h3_upscale: { enabled: supports("h3_upscale") && current.h3_upscale?.enabled === true },
    stage_settings: supports("stage_settings") ? registry.stageControls.map((stage) => {
      const existing = existingStages.get(stage.stage);
      return {
        stage: stage.stage,
        enabled: stage.supportedControls.includes("enabled") ? existing?.enabled ?? true : true,
        strength: stage.supportedControls.includes("strength") ? existing?.strength ?? null : null,
        denoise: stage.supportedControls.includes("denoise") ? existing?.denoise ?? null : null,
        generation_model_id: stage.supportedControls.includes("model") ? allowed(existing?.generation_model_id ?? null, stage.modelIds) : null,
        adapter_id: stage.supportedControls.includes("adapter") ? allowed(existing?.adapter_id ?? null, stage.adapterIds) : null,
      };
    }) : [],
  };
}

function stageLabel(stage: H3WorkflowControls["stage_settings"][number]["stage"]): string {
  return stage === "identity_replace" ? "Identity replace" : stage === "repair" ? "Repair" : "Composition";
}

function cloneContent(content: H3Content): H3Content {
  return content.kind === "h3_base"
    ? { ...content }
    : { ...content, section_order: [...content.section_order] as H3ReferenceContent["section_order"], subject_definitions: content.subject_definitions.map((subject) => ({ ...subject })) };
}

function japanesePromptForContent(content: H3Content, changes: string[] = [], editInstruction?: string): string {
  const lines = ["MiniMax H3 動画プロンプト（日本語確認用）"];
  if (content.kind === "h3_base") {
    lines.push(`モード: ${content.mode}`);
    if (content.alignment_instruction) lines.push(`参照フレームの対応: ${content.alignment_instruction}`);
    lines.push(`シーン・被写体・行動・時系列・カメラ・構図・照明・演出: ${content.integrated_multimodal_description}`);
    lines.push(`音（環境音・効果音・台詞）: ${content.overall_soundscape}`);
    lines.push(`BGM／非ダイエジェティック音楽: ${content.non_diegetic_music}`);
  } else {
    lines.push("参照対象（ラベルはH3へそのまま渡す）:");
    content.subject_definitions.forEach((subject) => lines.push(`${subject.label}: ${subject.description}`));
    lines.push(`概要・意図: ${content.summary}`, `維持／変更する要素: ${content.retention_analysis}`, `詳細（ショット・時間・カメラ・動作・台詞）: ${content.detailed_description}`, `音（環境音・効果音・台詞）: ${content.overall_soundscape}`, `BGM／非ダイエジェティック音楽: ${content.non_diegetic_music}`);
  }
  if (changes.length) lines.push(`今回の変更概要: ${changes.join("／")}`);
  if (editInstruction) lines.push(`直近の日本語指示: ${editInstruction}`);
  return lines.join("\n\n");
}

function promptPairForPlan(plan: H3Plan, content = plan.content, syncState: "synced" | "needs_sync" = "synced") {
  const englishPrompt = renderH3Content(content);
  return {
    japanesePrompt: japanesePromptForContent(content, plan.changeSummaryJa ?? [], plan.lastEditInstructionJa),
    englishPrompt,
    changesJa: plan.changeSummaryJa ?? [],
    editInstructionJa: plan.lastEditInstructionJa,
    checksum: plan.promptPair?.checksum,
    syncState,
  };
}

function directorDraftFromPlan(plan: H3Plan, preservedStyle?: H3Style, preservedBrief?: string): H3DirectorDraft {
  const baseBrief = plan.kind === "base" && (plan.mode ?? "T2VA") === "T2VA" ? h3MotionGraphicsBrief(plan.naturalRequest) : plan.naturalRequest;
  const draft = createDefaultDirectorDraft(baseBrief);
  draft.h3Mode = plan.content.kind === "h3_reference" ? "RF2VA" : plan.mode ?? "T2VA";
  draft.mode = "directed";
  if (preservedStyle && (preservedStyle !== "motion_graphics" || (plan.kind === "base" && draft.h3Mode === "T2VA"))) {
    draft.style = preservedStyle;
    if (preservedStyle === "motion_graphics" && preservedBrief?.trim()) draft.briefJa = preservedBrief.trim();
  }
  if (!(preservedStyle === "motion_graphics" && plan.kind === "base" && draft.h3Mode === "T2VA" && preservedBrief?.trim())) draft.briefJa = baseBrief;
  if (plan.content.kind === "h3_base") {
    draft.shots[0].descriptionJa = plan.content.integrated_multimodal_description;
    draft.ambience = { mode: plan.content.overall_soundscape === "N/A" ? "none" : "custom", value: plan.content.overall_soundscape };
    draft.nonDiegeticMusic = { mode: plan.content.non_diegetic_music === "N/A" ? "none" : "custom", value: plan.content.non_diegetic_music };
  } else {
    draft.shots[0].descriptionJa = plan.content.detailed_description;
    draft.ambience = { mode: plan.content.overall_soundscape === "N/A" ? "none" : "custom", value: plan.content.overall_soundscape };
    draft.nonDiegeticMusic = { mode: plan.content.non_diegetic_music === "N/A" ? "none" : "custom", value: plan.content.non_diegetic_music };
  }
  draft.references = plan.assetBindings.map((binding): H3ReferenceDraft => ({
    referenceId: stableDraftId("ref"),
    assetId: binding.sourceId,
    mediaType: binding.mediaType,
    label: binding.label,
    role: binding.role === "first_frame" ? "first_frame" : binding.role === "last_frame" ? "last_frame" : binding.role === "audio" ? "audio" : "appearance",
    description: "",
    use: "",
    ignore: "",
  }));
  if (plan.workflowControls.duration_seconds != null) {
    draft.durationMs = durationMsFromSeconds(plan.workflowControls.duration_seconds);
  }
  return draft;
}

export function H3Workspace({ variationProgramApiClient, apiClient, capabilityClient, assets = [], prompt, setPrompt, onManualGenerate: _onManualGenerate, onOpenLibrary, onOpenGallery, onRunStarted, onAssistantStateChange, onAssistantArtifactChange, assistantArtifact, creationArtifactId, creationArtifactRevisionId, creationArtifactRevisionChecksum, creationArtifactReferences = [], creationArtifactSettings = {}, onCurrentCreationStateChange, allowSimulation, primaryGenerateRef, hidePrimaryGenerate = false, consolidatedPrimary = false, onGenerate, stageArtifact, historyArtifacts = [], referenceAssets = [], historyOutputs = [], onSelectArtifact, loadAssetMedia, onOpenAssistant }: H3WorkspaceProps) {
  const { t } = useLocale();
  const testCompatibility = import.meta.env.MODE === "test";
  const simulationAllowed = isSimulationAllowed(allowSimulation);
  const configuredInitialMode = creationArtifactSettings.video_input_mode;
  const initialMode: H3Mode = configuredInitialMode === "T2VA" || configuredInitialMode === "I2VA" || configuredInitialMode === "FL2VA" || configuredInitialMode === "L2VA"
    ? configuredInitialMode
    : creationArtifactReferences.some((item) => item.source_type === "asset") ? "I2VA" : "T2VA";
  const configuredInitialDuration = creationArtifactSettings.duration_seconds;
  const initialDurationSeconds = typeof configuredInitialDuration === "number" && Number.isFinite(configuredInitialDuration)
    ? clampDurationSeconds(configuredInitialDuration)
    : secondsFromDurationMs(createDefaultDirectorDraft(prompt).durationMs);
  const [kind, setKind] = useState<H3Kind>("base");
  const [singleFeature, setSingleFeature] = useState<H3SingleFeature>("standard");
  const [request, setRequest] = useState(prompt);
  const [providerId, setProviderId] = useState("");
  const [modelId, setModelId] = useState("");
  const [mode, setMode] = useState<H3Mode>(initialMode);
  const [guides, setGuides] = useState<H3GuideRevision[]>([]);
  const [capabilities, setCapabilities] = useState<AssistantCapability[]>([]);
  const [guideError, setGuideError] = useState<string>();
  const [job, setJob] = useState<H3PlanJob>();
  const [plan, setPlan] = useState<H3Plan>();
  const [preview, setPreview] = useState<{ id: string; exactOutput: string; planId: string; internalPlanChecksum?: string }>();
  const [validation, setValidation] = useState<H3Validation>();
  const [revision, setRevision] = useState<H3Revision>();
  const [application, setApplication] = useState<H3Application>();
  const [history, setHistory] = useState<H3Revision[]>([]);
  const [bindings, setBindings] = useState<H3AssetBinding[]>([]);
  const [workflowControls, setWorkflowControls] = useState<H3WorkflowControls>(() => ({
    ...defaultH3WorkflowControls(),
    duration_seconds: initialDurationSeconds,
  }));
  const [controlRegistry, setControlRegistry] = useState<H3ControlRegistry>();
  const [rawOutput, setRawOutput] = useState("");
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string>();
  const [workflowSelectorId, setWorkflowSelectorId] = useState("");
  const explicitSelectorsRef = useRef<Partial<Record<H3SelectorPurpose, string>>>({});
  const [verifiedSelectors, setVerifiedSelectors] = useState<H3VerifiedSelectorOption[]>([]);
  const verifiedSelectorsRef = useRef(verifiedSelectors);
  verifiedSelectorsRef.current = verifiedSelectors;
  const [selectedShotId, setSelectedShotId] = useState<string>();
  const [referenceMedia, setReferenceMedia] = useState<H3AssetMedia>("picture");
  const [composerSurface, setComposerSurface] = useState<H3ComposerSurface>("quick");
  const [directorDraft, setDirectorDraft] = useState<H3DirectorDraft>(() => ({ ...createDefaultDirectorDraft(prompt), h3Mode: initialMode, durationMs: initialDurationSeconds * 1000 }));
  const [draftSaveState, setDraftSaveState] = useState<"idle" | "saving" | "saved" | "error" | "unavailable">("idle");
  const [previewReferenceId, setPreviewReferenceId] = useState<string>();
  const previewReference = referenceAssets.find(asset => asset.assetId === previewReferenceId);
  const [historyPreview, setHistoryPreview] = useState<CreationArtifact["latestOutput"]>();
  useEffect(() => setHistoryPreview(undefined), [stageArtifact?.id]);
  const [promptOpen, setPromptOpen] = useState(false);
  const [resultTab, setResultTab] = useState<"ja" | "en">("en");
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [continuationChain, setContinuationChain] = useState<H3ContinuationChainItem[]>([]);
  const draftSaveTimer = useRef<number>();
  const jobIdRef = useRef<string>();
  const startedRunIdRef = useRef<string>();
  const applicationHydratedRef = useRef(false);
  const lineageResetVersionRef = useRef(0);
  const directorDraftRef = useRef(directorDraft);
  const motionBriefRef = useRef<string>();
  const assistantPlanHydrationEpochRef = useRef(0);
  const creationArtifactHydrationEpochRef = useRef(0);
  const creationArtifactSettingsHydratedRef = useRef("");
  const artifactSelectorHydratedRef = useRef("");
  const artifactSelectorReadyRef = useRef<{ key: string; selector: string; model: string | null | undefined; ready: boolean }>();
  const artifactSelectorExplicitRef = useRef<{ key: string; selector: string; model: string | null | undefined; ready: boolean }>();
  const [artifactSelectorVersion, setArtifactSelectorVersion] = useState(0);
  const creationArtifactKeyRef = useRef("");
  creationArtifactKeyRef.current = `${creationArtifactId ?? ""}:${creationArtifactRevisionId ?? ""}:${creationArtifactRevisionChecksum ?? ""}`;
  useEffect(() => {
    if (!consolidatedPrimary || plan || job || prompt === request) return;
    creationArtifactHydrationEpochRef.current += 1;
    setRequest(prompt);
  }, [consolidatedPrimary, job, plan, prompt, request]);
  directorDraftRef.current = directorDraft;
  if (directorDraft.style === "motion_graphics" && directorDraft.h3Mode === "T2VA") motionBriefRef.current = h3MotionGraphicsBrief(directorDraft.briefJa);
  jobIdRef.current = job?.id;

  const purpose = kind === "base" ? "h3_base" : "h3_reference";
  const selectedGuide = guideForKind(guides, kind);
  const modelOptions = useMemo(() => capabilityModels(capabilities, purpose, simulationAllowed), [capabilities, purpose, simulationAllowed]);
  const providerOptions = useMemo(() => modelOptions.filter((item, index, all) => all.findIndex((candidate) => candidate.providerId === item.providerId) === index), [modelOptions]);
  const selectedModel = modelOptions.find((item) => item.providerId === providerId && item.modelId === modelId);
  const assetOptions = useMemo(() => assets.map((asset, index) => ({ asset, index, id: asset.assetId ?? (simulationAllowed ? `ast_h3_sim_${index + 1}` : ""), mediaType: mediaTypeForAsset(asset) })).filter((item): item is typeof item & { mediaType: H3AssetMedia } => Boolean(item.id && item.mediaType)), [assets, simulationAllowed]);
  const frameAssetOptions = useMemo(() => assetOptions.filter((item) => item.mediaType === "picture"), [assetOptions]);
  const videoAssetOptions = useMemo(() => assetOptions.filter((item) => item.mediaType === "video"), [assetOptions]);
  const characterSwapSelector = useMemo(() => verifiedSelectors.find((item) => item.supportedPurposes.includes("h3_reference") && item.controlRegistry?.semanticPresets?.some((preset) => preset.kind === "character_swap")), [verifiedSelectors]);
  const characterSwapPreset = characterSwapSelector?.controlRegistry?.semanticPresets?.find((preset) => preset.kind === "character_swap");
  const pipelinePresetOptions = genericPipelinePresetIds(controlRegistry);
  const pipelinePresetSelectValue = pipelinePresetOptions.includes(workflowControls.pipeline_preset_id ?? "") ? workflowControls.pipeline_preset_id ?? "" : "";
  const characterSwapLoraLabel = characterSwapPreset
    ? displayAdapterFileName(adapterLabel(characterSwapSelector?.controlRegistry ?? controlRegistry, characterSwapPreset.adapterId))
    : "";
  const activeJob = job?.status === "queued" || job?.status === "running";
  const isCharacterSwap = singleFeature === "character_swap";
  const characterSwapVideo = bindings.find((binding) => binding.mediaType === "video" && binding.label === "<Video 1>" && binding.role === "reference");
  const characterSwapPicture = bindings.find((binding) => binding.mediaType === "picture" && binding.label === "<Picture 1>" && binding.role === "reference");
  const characterSwapBindingsMissing = isCharacterSwap && (
    !characterSwapVideo
    || !characterSwapPicture
    || !characterSwapVideo.sourceId
    || characterSwapVideo.sourceId === "asset_unavailable"
    || !characterSwapPicture.sourceId
    || characterSwapPicture.sourceId === "asset_unavailable"
    || (!simulationAllowed && (!characterSwapVideo.sourceChecksum || !characterSwapPicture.sourceChecksum))
  );
  const characterSwapPinsMissing = isCharacterSwap && (
    !characterSwapPreset
    || workflowControls.pipeline_preset_id !== characterSwapPreset.id
    || workflowControls.adapter_id !== characterSwapPreset.adapterId
    || workflowControls.generation_model_id !== characterSwapPreset.generationModelId
  );
  const requiresBindings = isCharacterSwap || kind === "reference" || (kind === "base" && mode !== "T2VA");
  const missingRequiredBinding = characterSwapBindingsMissing || (!isCharacterSwap && requiresBindings && (!bindings.length || bindings.some((binding) => !binding.sourceId || binding.sourceId === "asset_unavailable" || (!simulationAllowed && !binding.sourceChecksum))));
  const planContent = plan?.content;
  const guideHash = selectedGuide?.checksum ? `${selectedGuide.checksum.slice(0, 12)}…` : "hash pending";
  const effectiveComposerRequest = composerSurface === "directed"
    ? compileDirectorDraft(directorDraft)
    : directorDraft.style === "motion_graphics"
      ? compileMotionGraphicsRequest(request, directorDraft)
      : request;
  const planBriefForStaleCheck = plan && directorDraft.style === "motion_graphics" && directorDraft.h3Mode === "T2VA" && plan.kind === "base" && (plan.mode ?? "T2VA") === "T2VA"
    ? h3MotionGraphicsBrief(plan.naturalRequest)
    : plan?.naturalRequest ?? "";
  const linkedPlanRevisionIsStale = Boolean(
    creationArtifactId
    && plan
    && (
      (plan.promptDraftId ? plan.promptDraftId !== creationArtifactId : !testCompatibility)
      || (creationArtifactRevisionId && (plan.promptDraftRevisionId ? plan.promptDraftRevisionId !== creationArtifactRevisionId : !testCompatibility))
      || (creationArtifactRevisionChecksum && (plan.promptDraftRevisionChecksum ? plan.promptDraftRevisionChecksum !== creationArtifactRevisionChecksum : !testCompatibility))
    )
  );
  const currentPromptIsStale = Boolean(linkedPlanRevisionIsStale || (plan && (plan.promptSyncState === "needs_sync" || plan.content && draftHasMeaningfulContent(directorDraft) && directorDraft.briefJa.trim() !== planBriefForStaleCheck.trim())));

  // H3 remains responsible for its typed plan/preview/validation/application
  // lifecycle, while the shared Assistant sheet owns session/proposal CAS.
  // Report only the canonical plan id; opaque ids never become display text.
  useEffect(() => {
    if (plan?.id?.startsWith("h3p_") && !creationArtifactId) onAssistantArtifactChange?.(plan.id, "h3");
  }, [creationArtifactId, onAssistantArtifactChange, plan?.id]);

  // Applying a durable Assistant proposal advances the server H3 revision.
  // Re-read the typed plan and clear derived preview/application state so the
  // existing H3 workflow confirmation cannot reuse an older checksum.
  useEffect(() => {
    if (!assistantArtifact || assistantArtifact.media !== "h3") return;
    // Use the same lineage epoch as startup hydration and job polling so an
    // older continuation cannot restore a stale plan/application after Apply.
    lineageResetVersionRef.current += 1;
    applicationHydratedRef.current = true;
    try { sessionStorage.removeItem(H3_APPLICATION_SESSION_KEY); } catch { /* optional storage */ }
    setJob(undefined);
    setPreview(undefined);
    setValidation(undefined);
    setRevision(undefined);
    setApplication(undefined);
    setContinuationChain([]);
    const epoch = ++assistantPlanHydrationEpochRef.current;
    let active = true;
    void apiClient.getPlan(assistantArtifact.artifactId).then((nextPlan) => {
      if (!active || epoch !== assistantPlanHydrationEpochRef.current) return;
      setKind(nextPlan.kind);
      if (nextPlan.kind === "base" && nextPlan.mode) setMode(nextPlan.mode);
      setProviderId(nextPlan.providerId);
      setModelId(nextPlan.modelId);
      setRequest(nextPlan.naturalRequest);
      setPrompt(nextPlan.naturalRequest);
      setBindings(nextPlan.assetBindings);
      setWorkflowControls(nextPlan.workflowControls ?? defaultH3WorkflowControls());
      setPlan(nextPlan);
      const exactOutput = nextPlan.promptPair?.englishPrompt ?? nextPlan.englishPrompt ?? renderH3Content(nextPlan.content);
      setRawOutput(exactOutput);
      setPreview(undefined);
      setValidation(undefined);
      setRevision(undefined);
      setApplication(undefined);
      setEditing(false);
      setNotice("Assistant revision rehydrated; review the typed H3 output before workflow confirmation.");
    }).catch(() => undefined);
    return () => { active = false; };
  }, [apiClient, assistantArtifact, assistantArtifact?.artifactId, assistantArtifact?.currentRevisionChecksum, assistantArtifact?.currentRevisionId, assistantArtifact?.media, setPrompt]);

  // A unified Project Video draft may own one or more typed H3 plans.  On a
  // browser/app restart, rehydrate the latest linked plan from the server so
  // the Primary Video surface does not fall back to an empty local draft.
  useEffect(() => {
    const epoch = ++creationArtifactHydrationEpochRef.current;
    lineageResetVersionRef.current += 1;
    setJob(undefined);
    setPlan(undefined);
    setPreview(undefined);
    setValidation(undefined);
    setRevision(undefined);
    setApplication(undefined);
    setContinuationChain([]);
    setRawOutput("");
    setEditing(false);
    if (!creationArtifactId || !apiClient.listPlansForArtifact) return;
    let active = true;
    void apiClient.listPlansForArtifact(creationArtifactId).then((items) => {
      const nextPlan = items[0];
      if (!active || epoch !== creationArtifactHydrationEpochRef.current || !nextPlan) return;
      if ((nextPlan.promptDraftId && nextPlan.promptDraftId !== creationArtifactId) || (!nextPlan.promptDraftId && !testCompatibility)) {
        setNotice("The linked Video plan does not belong to the selected Project creation.");
        return;
      }
      const staleRevision = Boolean(
        (creationArtifactRevisionId && nextPlan.promptDraftRevisionId !== creationArtifactRevisionId)
        || (creationArtifactRevisionChecksum && nextPlan.promptDraftRevisionChecksum !== creationArtifactRevisionChecksum)
      );
      setKind(nextPlan.kind);
      if (nextPlan.kind === "base" && nextPlan.mode) setMode(nextPlan.mode);
      setProviderId(nextPlan.providerId);
      setModelId(nextPlan.modelId);
      if (!staleRevision) {
        setRequest(nextPlan.naturalRequest);
        setPrompt(nextPlan.naturalRequest);
      }
      setBindings(nextPlan.assetBindings);
      setWorkflowControls(nextPlan.workflowControls ?? defaultH3WorkflowControls());
      setPlan(nextPlan);
      setRawOutput(nextPlan.promptPair?.englishPrompt ?? nextPlan.englishPrompt ?? renderH3Content(nextPlan.content));
      setPreview(undefined);
      setValidation(undefined);
      setRevision(undefined);
      setApplication(undefined);
      setEditing(false);
      setNotice(staleRevision ? "The linked Video plan is stale. Generate creates a fresh plan from the current Project revision." : "Linked Video plan rehydrated from the Project document.");
    }).catch(() => undefined);
    return () => { active = false; };
  }, [apiClient, creationArtifactId, creationArtifactRevisionChecksum, creationArtifactRevisionId, setPrompt, testCompatibility]);

  const updateDirectorDraft = (mutate: (draft: H3DirectorDraft) => H3DirectorDraft) => {
    const nextDraft = mutate(cloneDirectorDraft(directorDraft));
    setDirectorDraft(nextDraft);
    setDraftSaveState("saving");
    if (draftSaveTimer.current !== undefined) window.clearTimeout(draftSaveTimer.current);
    // The API/client owns canonical draft persistence.  Older clients may not
    // expose the optional endpoint; show that state explicitly rather than
    // falling back to localStorage as a source of truth.
    const draftApi = apiClient as H3ApiClient & { saveDirectorDraft?: (draft: H3DirectorDraft) => Promise<unknown> };
    if (!draftApi.saveDirectorDraft) {
      setDraftSaveState("unavailable");
      return;
    }
    draftSaveTimer.current = window.setTimeout(() => {
      void draftApi.saveDirectorDraft!(nextDraft)
        .then(() => setDraftSaveState("saved"))
        .catch(() => setDraftSaveState("error"));
    }, 450);
  };

  const resetDirectorDraft = () => {
    const next = createDefaultDirectorDraft("");
    next.h3Mode = kind === "reference" ? "RF2VA" : mode;
    next.mode = composerSurface;
    setDirectorDraft(next);
    setRequest("");
    setPrompt("");
    setDraftSaveState("idle");
    const draftApi = apiClient as H3ApiClient & { resetDirectorDraft?: () => Promise<unknown> };
    void draftApi.resetDirectorDraft?.().catch(() => undefined);
    clearGenerated("Composer draft reset");
  };

  const applyVerifiedSelectorOption = (
    option: H3VerifiedSelectorOption | undefined,
    purpose: H3SelectorPurpose,
    runtime?: AssistantRuntime & { controlRegistry?: H3ControlRegistry; selectorId?: string },
    controlsBase?: H3WorkflowControls,
  ) => {
    if (option) {
      setWorkflowSelectorId(option.workflowSelectorId);
      setControlRegistry(option.controlRegistry);
      setWorkflowControls((current) => {
        const source = controlsBase ?? current;
        const projected = controlsForRegistry(option.controlRegistry, source);
        const preferred = option.preferredGenerationModelId;
        return option.preferred && preferred && source.generation_model_id == null
          && option.controlRegistry?.modelIds.includes(preferred)
          ? { ...projected, generation_model_id: preferred }
          : projected;
      });
    } else if (purpose === "h3_reference") {
      setWorkflowSelectorId("");
      setControlRegistry(undefined);
    } else if (runtime) {
      if (runtime.controlRegistry) {
        setControlRegistry(runtime.controlRegistry);
        setWorkflowControls((current) => controlsForRegistry(runtime.controlRegistry, controlsBase ?? current));
      }
      if (runtime.selectorId) setWorkflowSelectorId(runtime.selectorId);
    }
  };

  const selectorSupports = (item: H3VerifiedSelectorOption, purpose: H3SelectorPurpose, targetMode: H3Mode = mode) =>
    item.supportedPurposes.includes(purpose) && (purpose !== "h3_base" || !item.supportedModes?.length || item.supportedModes.includes(targetMode));
  const selectForPurpose = (selectors: H3VerifiedSelectorOption[], purpose: H3SelectorPurpose, targetMode: H3Mode = mode) =>
    selectors.find((item) => item.workflowSelectorId === explicitSelectorsRef.current[purpose] && selectorSupports(item, purpose, targetMode))
      ?? pickH3WorkflowSelectorOption(selectors.filter((item) => selectorSupports(item, purpose, targetMode)), purpose);

  useEffect(() => {
    if (isCharacterSwap) return;
    const purpose: H3SelectorPurpose = kind === "reference" ? "h3_reference" : "h3_base";
    const explicit = explicitSelectorsRef.current[purpose];
    const option = verifiedSelectors.find((item) => item.workflowSelectorId === explicit && selectorSupports(item, purpose));
    if (option && option.workflowSelectorId !== workflowSelectorId) applyVerifiedSelectorOption(option, purpose);
    // The explicit choice and selected ID are read from the current render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [verifiedSelectors, kind, mode, isCharacterSwap]);

  // A Project document can carry its own selection. Older output-derived
  // documents instead recover the confirmed selection from their scoped Run.
  useEffect(() => {
    if (!creationArtifactId || isCharacterSwap || !verifiedSelectors.length) return;
    if (artifactSelectorExplicitRef.current?.key === creationArtifactKeyRef.current) return;
    const saved = typeof creationArtifactSettings.h3_workflow_selector_id === "string" ? creationArtifactSettings.h3_workflow_selector_id : "";
    const runId = stageArtifact?.id === creationArtifactId ? stageArtifact.latestOutput?.runId : undefined;
    const key = `${creationArtifactKeyRef.current}:${saved}:${plan?.id ?? ""}:${runId ?? ""}`;
    if (artifactSelectorHydratedRef.current === key) return;
    if (!saved && (!plan || !runId || !apiClient.getApplicationForRun)) return;
    let active = true;
    const version = lineageResetVersionRef.current;
    const restore = async () => {
      const recovered = !saved && runId && plan ? await apiClient.getApplicationForRun?.(runId, plan.id) : undefined;
      if (!active || version !== lineageResetVersionRef.current) return;
      if (recovered && plan && (recovered.workspaceId !== plan.workspaceId || recovered.projectId !== plan.projectId)) return;
      const selectorId = saved || recovered?.workflowSelectorId;
      const targetPurpose: H3SelectorPurpose = plan?.kind === "reference" ? "h3_reference" : kind === "reference" ? "h3_reference" : "h3_base";
      const targetMode = plan?.mode ?? mode;
      const option = verifiedSelectors.find((item) => item.workflowSelectorId === selectorId && selectorSupports(item, targetPurpose, targetMode));
      if (!option) return;
      artifactSelectorHydratedRef.current = key;
      explicitSelectorsRef.current[targetPurpose] = option.workflowSelectorId;
      const savedModel = creationArtifactSettings.h3_generation_model_id;
      const base = { ...(plan?.workflowControls ?? workflowControls), ...(typeof savedModel === "string" ? { generation_model_id: savedModel } : {}) };
      artifactSelectorReadyRef.current = { key, selector: option.workflowSelectorId, model: controlsForRegistry(option.controlRegistry, base).generation_model_id, ready: false };
      applyVerifiedSelectorOption(option, targetPurpose, undefined, base);
      setArtifactSelectorVersion((current) => current + 1);
    };
    void restore().catch(() => undefined);
    return () => { active = false; };
    // Selection is restored only at an artifact/plan or capability boundary.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiClient, creationArtifactId, creationArtifactRevisionId, creationArtifactRevisionChecksum, creationArtifactSettings.h3_workflow_selector_id, creationArtifactSettings.h3_generation_model_id, stageArtifact?.id, stageArtifact?.latestOutput?.runId, plan?.id, verifiedSelectors, isCharacterSwap]);

  useEffect(() => {
    let active = true;
    const hydrationVersion = lineageResetVersionRef.current;
    setGuideError(undefined);
    applicationHydratedRef.current = false;
    void Promise.allSettled([
      apiClient.listGuides(),
      capabilityClient?.getAssistantCapabilities?.() ?? apiClient.getAssistantCapabilities?.() ?? Promise.resolve([]),
      apiClient.listHistory(),
    ]).then(async ([guidesResult, capabilitiesResult, historyResult]) => {
      if (!active) return;
      const nextGuides = guidesResult.status === "fulfilled" ? guidesResult.value : undefined;
      const nextCapabilities = capabilitiesResult.status === "fulfilled" ? capabilitiesResult.value : undefined;
      const nextHistory = historyResult.status === "fulfilled" ? historyResult.value : undefined;
      if (nextGuides) setGuides(nextGuides);
      if (nextCapabilities) setCapabilities(nextCapabilities);
      if (nextHistory) setHistory(nextHistory);
      if (!nextGuides || !nextCapabilities || !nextHistory) setGuideError("Some H3 sources are stale; retry when online.");

      // Consolidated Project Create owns its current artifact and uses the
      // artifact-scoped hydration effect above.  The generic Director draft,
      // session application, and newest scope-wide H3 revision may belong to
      // another Video document; restoring any of them here would overwrite
      // the selected creation's canonical prompt after a browser restart.
      if (creationArtifactId) {
        applicationHydratedRef.current = true;
        return;
      }

      // Director intent is canonical in the API/DB row, not browser storage.
      // Hydrate it before restoring immutable revision lineage so a reload can
      // recover an in-progress Quick/Directed draft without replaying a Run.
      let persistedDirectorStyle: H3Style | undefined;
      let persistedDirectorBrief: string | undefined;
      try {
        const persistedDraft = await apiClient.getDirectorDraft?.();
        if (persistedDraft && active && lineageResetVersionRef.current === hydrationVersion) {
          const restoredDraft = cloneDirectorDraft(persistedDraft.draft);
          if (restoredDraft.h3Mode === "RF2VA" && restoredDraft.style === "motion_graphics") restoredDraft.style = "auto";
          persistedDirectorStyle = restoredDraft.style;
          const normalizedBrief = restoredDraft.style === "motion_graphics" && restoredDraft.h3Mode === "T2VA"
            ? h3MotionGraphicsBrief(restoredDraft.briefJa)
            : restoredDraft.briefJa;
          persistedDirectorBrief = normalizedBrief;
          restoredDraft.briefJa = normalizedBrief;
          setDirectorDraft(restoredDraft);
          setWorkflowControls((current) => ({ ...current, duration_seconds: secondsFromDurationMs(restoredDraft.durationMs) }));
          setComposerSurface(restoredDraft.mode);
          setRequest(restoredDraft.briefJa);
          setPrompt(restoredDraft.briefJa);
          setDraftSaveState("saved");
          if (restoredDraft.h3Mode === "RF2VA") setKind("reference");
          else setMode(restoredDraft.h3Mode);
        }
      } catch {
        // An unavailable draft endpoint must not block the existing H3
        // lifecycle; show the degraded save state instead of using localStorage.
        setDraftSaveState(apiClient.getDirectorDraft ? "error" : "unavailable");
      }

      // Reloading a browser creates a new API client.  Restore only the
      // durable application/revision lineage; all edits stay server-owned.
      const persistedApplicationId = readStoredH3ApplicationId();
      if (persistedApplicationId && apiClient.getApplication) {
        try {
          const restored = await apiClient.getApplication(persistedApplicationId);
          if (!active || lineageResetVersionRef.current !== hydrationVersion) return;
          const restoredRevision = nextHistory?.find((item) => item.id === restored.revisionId);
          if (!restored.id.startsWith("h3a_") || restored.id === "h3a_unavailable" || (restoredRevision && (restoredRevision.workspaceId !== restored.workspaceId || restoredRevision.projectId !== restored.projectId))) throw new Error("Stored H3 application is outside the current scope");
          setApplication(restored);
          if (restoredRevision) {
            setRevision(restoredRevision);
            const restoredPlan = await apiClient.getPlan(restoredRevision.planId);
            const restoredPreview = await apiClient.getLatestPreview?.(restoredPlan.id);
            if (!active || lineageResetVersionRef.current !== hydrationVersion) return;
            setKind(restoredPlan.kind);
            if (restoredPlan.kind === "base" && restoredPlan.mode) setMode(restoredPlan.mode);
            setProviderId(restoredPlan.providerId);
            setModelId(restoredPlan.modelId);
            const restoredMotion = persistedDirectorStyle === "motion_graphics" && restoredPlan.kind === "base" && (restoredPlan.mode ?? "T2VA") === "T2VA";
            const restoredBrief = restoredMotion ? persistedDirectorBrief?.trim() || h3MotionGraphicsBrief(restoredPlan.naturalRequest).trim() : restoredPlan.naturalRequest;
            setRequest(restoredBrief);
            setPrompt(restoredBrief);
            setBindings(restoredPlan.assetBindings);
            setWorkflowControls(restoredPlan.workflowControls ?? defaultH3WorkflowControls());
            if (restored.workflowSelectorId) {
              const restoredPurpose: H3SelectorPurpose = restoredPlan.kind === "reference" ? "h3_reference" : "h3_base";
              explicitSelectorsRef.current[restoredPurpose] = restored.workflowSelectorId;
              const restoredOption = verifiedSelectorsRef.current.find((item) => item.workflowSelectorId === restored.workflowSelectorId && selectorSupports(item, restoredPurpose, restoredPlan.mode ?? mode));
              if (restoredOption) applyVerifiedSelectorOption(restoredOption, restoredPurpose, undefined, restoredPlan.workflowControls);
              else setWorkflowSelectorId("");
            }
            setPlan(restoredPlan);
            setDirectorDraft(directorDraftFromPlan(restoredPlan, persistedDirectorStyle, persistedDirectorBrief));
            if (restoredPreview) {
              setPreview({ id: restoredPreview.id, planId: restoredPreview.planId, exactOutput: restoredRevision.exactOutput || restoredPreview.exactOutput, internalPlanChecksum: restoredRevision.internalPlanChecksum });
              setRawOutput(restoredRevision.exactOutput || restoredPreview.exactOutput);
            }
          }
        } catch {
          // A deleted/expired application should not make the rest of the H3
          // workspace stale on reload.
          try { sessionStorage.removeItem(H3_APPLICATION_SESSION_KEY); } catch { /* storage may be blocked */ }
        }
      }
      if (!persistedApplicationId && nextHistory?.length && active && lineageResetVersionRef.current === hydrationVersion) {
        // A draft/edit may not have a confirmed application yet.  Rehydrate
        // the latest scoped immutable revision directly so the bilingual pair
        // and director history survive a browser reload without localStorage
        // becoming the source of truth.
        try {
          const latest = [...nextHistory].sort((left, right) => right.revision - left.revision)[0];
          const restoredPlan = await apiClient.getPlan(latest.planId);
          const restoredPreview = await apiClient.getLatestPreview?.(restoredPlan.id);
          if (!active || lineageResetVersionRef.current !== hydrationVersion) return;
          setKind(restoredPlan.kind);
          if (restoredPlan.kind === "base" && restoredPlan.mode) setMode(restoredPlan.mode);
          setProviderId(restoredPlan.providerId);
          setModelId(restoredPlan.modelId);
          const restoredMotion = persistedDirectorStyle === "motion_graphics" && restoredPlan.kind === "base" && (restoredPlan.mode ?? "T2VA") === "T2VA";
          const restoredBrief = restoredMotion ? persistedDirectorBrief?.trim() || h3MotionGraphicsBrief(restoredPlan.naturalRequest).trim() : restoredPlan.naturalRequest;
          setRequest(latest.editInstructionJa ? "" : restoredBrief);
          setPrompt(restoredBrief);
          setBindings(restoredPlan.assetBindings);
          setWorkflowControls(restoredPlan.workflowControls ?? defaultH3WorkflowControls());
          setPlan(restoredPlan);
          setDirectorDraft(directorDraftFromPlan(restoredPlan, persistedDirectorStyle, persistedDirectorBrief));
          setRevision(latest);
          if (restoredPreview) {
            setPreview({ id: restoredPreview.id, planId: restoredPreview.planId, exactOutput: latest.exactOutput || restoredPreview.exactOutput, internalPlanChecksum: latest.internalPlanChecksum });
            setRawOutput(latest.exactOutput || restoredPreview.exactOutput);
          }
        } catch {
          // History can race a just-created plan; the next normal poll will
          // hydrate it from the canonical job endpoint.
        }
      }
      applicationHydratedRef.current = true;
    });
    return () => { active = false; };
  }, [apiClient, capabilityClient, creationArtifactId, setPrompt]);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        // H3 selectors must come from the H3 capability envelope.  A generic
        // image runtime selector is never a valid video workflow fallback.
        const runtime = await apiClient.getRuntime?.().catch(() => undefined);
        const runtimeSelectors = (runtime as (AssistantRuntime & { verifiedSelectors?: H3VerifiedSelectorOption[] }) | undefined)?.verifiedSelectors;
        if (active && runtimeSelectors?.length) setVerifiedSelectors(runtimeSelectors);
        // Hydrate the server-owned control registry while the provider/model
        // selectors are still settling.  Waiting for a second effect pass
        // leaves the primary Plan action and editable controls disabled on
        // first paint; the next pass still rejects an actually mismatched
        // selected provider/model.
        const selectorMatchesContext = runtime
          && (!runtime.providerId || !providerId || runtime.providerId === providerId)
          && (!runtime.modelId || !modelId || runtime.modelId === modelId);
        if (!active || !selectorMatchesContext || isCharacterSwap) return;
        if (runtime.verification !== "verified" && !(simulationAllowed && runtime.verification === "fake")) return;
        const purpose: H3SelectorPurpose = kind === "reference" ? "h3_reference" : "h3_base";
        const option = selectForPurpose(runtimeSelectors ?? [], purpose);
        applyVerifiedSelectorOption(option, purpose, runtime);
      } catch { /* apply is gated until verified workflow evidence is available */ }
    })();
    return () => { active = false; };
  }, [apiClient, kind, mode, modelId, providerId, simulationAllowed, isCharacterSwap]);

  useEffect(() => {
    if (!applicationHydratedRef.current) return;
    try {
      if (application?.id) sessionStorage.setItem(H3_APPLICATION_SESSION_KEY, application.id);
      else sessionStorage.removeItem(H3_APPLICATION_SESSION_KEY);
    } catch { /* session storage is optional; durable API state remains canonical */ }
  }, [application?.id]);

  useEffect(() => {
    if (!providerOptions.some((item) => item.providerId === providerId)) setProviderId(providerOptions[0]?.providerId ?? "");
    if (!modelOptions.some((item) => item.providerId === providerId && item.modelId === modelId)) {
      const first = modelOptions.find((item) => item.providerId === providerId && item.enabled) ?? modelOptions.find((item) => item.enabled);
      setModelId(first?.modelId ?? "");
    }
  }, [modelId, modelOptions, providerId, providerOptions]);

  useEffect(() => {
    if (kind !== "base" || mode === "T2VA") {
      if (kind === "base" && mode === "T2VA") setBindings((current) => current.length ? [] : current);
      return;
    }
    const roles = mode === "FL2VA" ? ["first_frame", "last_frame"] : [mode === "L2VA" ? "last_frame" : "first_frame"];
    setBindings((current) => {
      const next: H3AssetBinding[] = roles.map((role, index) => {
        const existing = current.find((binding) => binding.role === role);
        const selected = frameAssetOptions.find((item) => item.id === existing?.sourceId) ?? frameAssetOptions[index];
        return {
          sourceType: "asset", sourceId: selected?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(selected?.asset), mediaType: "picture", label: assetBindingLabel(selected?.asset, index), role: role as H3AssetBinding["role"],
        };
      });
      return current.length === next.length && current.every((binding, index) => binding.role === next[index].role && binding.sourceId === next[index].sourceId) ? current : next;
    });
  }, [frameAssetOptions, kind, mode]);

  useEffect(() => {
    if (kind !== "reference" || isCharacterSwap) return;
    setBindings((current) => {
      if (!current.length) return [{ sourceType: "asset", sourceId: assetOptions[0]?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(assetOptions[0]?.asset), mediaType: "picture", label: "<Picture 1>", role: "reference" }];
      // Keep an explicitly selected Video/Audio role across asset hydration;
      // only repair a placeholder source once a compatible browser asset is
      // available.
      let changed = false;
      const next = current.map((binding) => {
        if (binding.sourceId !== "asset_unavailable") return binding;
        const compatible = assetOptions.find((item) => item.mediaType === binding.mediaType);
        if (!compatible) return binding;
        changed = true;
        return { ...binding, sourceId: compatible.id, sourceChecksum: assetChecksum(compatible.asset) };
      });
      return changed ? next : current;
    });
  }, [assetOptions, bindings, isCharacterSwap, kind]);

  useEffect(() => {
    if (!isCharacterSwap) return;
    setBindings((current) => {
      const existingVideo = current.find((binding) => binding.label === "<Video 1>" && binding.mediaType === "video");
      const existingPicture = current.find((binding) => binding.label === "<Picture 1>" && binding.mediaType === "picture");
      const selectedVideo = videoAssetOptions.find((item) => item.id === existingVideo?.sourceId) ?? videoAssetOptions[0];
      const selectedPicture = frameAssetOptions.find((item) => item.id === existingPicture?.sourceId) ?? frameAssetOptions[0];
      const next: H3AssetBinding[] = [
        { sourceType: existingVideo?.sourceType ?? "asset", sourceId: selectedVideo?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(selectedVideo?.asset), mediaType: "video", label: "<Video 1>", role: "reference" },
        { sourceType: existingPicture?.sourceType ?? "asset", sourceId: selectedPicture?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(selectedPicture?.asset), mediaType: "picture", label: "<Picture 1>", role: "reference" },
      ];
      const same = current.length === 2 && current.every((binding, index) => binding.sourceId === next[index].sourceId && binding.sourceChecksum === next[index].sourceChecksum && binding.label === next[index].label && binding.mediaType === next[index].mediaType && binding.role === next[index].role);
      return same ? current : next;
    });
  }, [frameAssetOptions, isCharacterSwap, videoAssetOptions]);

  useEffect(() => {
    if (!isCharacterSwap) return;
    const option = characterSwapSelector;
    const preset = characterSwapPreset;
    if (!option?.controlRegistry || !preset) return;
    setWorkflowSelectorId((current) => (current === option.workflowSelectorId ? current : option.workflowSelectorId));
    setControlRegistry((current) => (current === option.controlRegistry ? current : option.controlRegistry));
    setWorkflowControls((current) => {
      if (
        current.pipeline_preset_id === preset.id
        && current.adapter_id === preset.adapterId
        && current.generation_model_id === preset.generationModelId
      ) return current;
      const controlsBase = controlsForRegistry(option.controlRegistry, {
        ...defaultH3WorkflowControls(),
        pipeline_preset_id: preset.id,
        generation_model_id: preset.generationModelId,
        adapter_id: preset.adapterId,
        adapter_strength: current.adapter_strength ?? preset.defaultStrength,
        duration_seconds: current.duration_seconds ?? preset.recommendedDurationSeconds,
      });
      return {
        ...controlsBase,
        pipeline_preset_id: preset.id,
        generation_model_id: preset.generationModelId,
        adapter_id: preset.adapterId,
        adapter_strength: current.adapter_strength ?? preset.defaultStrength,
        duration_seconds: current.duration_seconds ?? preset.recommendedDurationSeconds,
      };
    });
  }, [
    characterSwapPreset,
    characterSwapSelector,
    isCharacterSwap,
    workflowControls.adapter_id,
    workflowControls.generation_model_id,
    workflowControls.pipeline_preset_id,
  ]);

  useEffect(() => {
    const presetId = plan?.workflowControls.pipeline_preset_id;
    if (!presetId) return;
    const option = verifiedSelectors.find((candidate) => candidate.controlRegistry?.semanticPresets?.some((preset) => preset.kind === "character_swap" && preset.id === presetId));
    const preset = option?.controlRegistry?.semanticPresets?.find((candidate) => candidate.kind === "character_swap" && candidate.id === presetId);
    if (!option?.controlRegistry || !preset) return;
    setSingleFeature("character_swap");
    setKind("reference");
    setWorkflowSelectorId(option.workflowSelectorId);
    setControlRegistry(option.controlRegistry);
  }, [plan?.workflowControls.pipeline_preset_id, verifiedSelectors]);

  // A Video document created from an Image output already owns a canonical
  // asset checksum pin. Project that exact server-issued binding into I2VA
  // instead of asking the user to upload or reselect the same bytes. An
  // existing H3 plan remains authoritative when it rehydrates.
  useEffect(() => {
    if (!consolidatedPrimary || !creationArtifactId || plan || job) return;
    const artifactKey = `${creationArtifactId}:${creationArtifactRevisionId ?? ""}:${creationArtifactRevisionChecksum ?? ""}`;
    if (creationArtifactSettingsHydratedRef.current === artifactKey) return;
    const configuredMode = creationArtifactSettings.video_input_mode;
    const savedMode = configuredMode === "T2VA" || configuredMode === "I2VA" || configuredMode === "FL2VA" || configuredMode === "L2VA"
      ? configuredMode
      : undefined;
    const sourcePins = creationArtifactReferences.filter((item) => item.source_type === "asset" && item.reference_id && item.checksum);
    const nextMode: H3Mode = savedMode ?? (sourcePins.length ? "I2VA" : "T2VA");
    setKind("base");
    setMode(nextMode);
    if (nextMode === "T2VA") {
      setBindings([]);
    } else {
      const roles = nextMode === "FL2VA" ? (["first_frame", "last_frame"] as const) : ([nextMode === "L2VA" ? "last_frame" : "first_frame"] as const);
      setBindings(roles.map((role, index) => {
        const pin = sourcePins[index] ?? sourcePins[0];
        const selected = assetOptions.find((item) => item.id === pin?.reference_id);
        return {
          sourceType: "asset" as const,
          sourceId: pin?.reference_id ?? "asset_unavailable",
          sourceChecksum: pin?.checksum,
          mediaType: "picture" as const,
          label: assetBindingLabel(selected?.asset, index),
          role,
        };
      }));
    }
    const savedDuration = creationArtifactSettings.duration_seconds;
    if (typeof savedDuration === "number" && Number.isFinite(savedDuration)) {
      const durationMs = clampDurationSeconds(savedDuration) * 1000;
      setDirectorDraft((current) => ({ ...current, h3Mode: nextMode, durationMs }));
      setWorkflowControls((current) => ({ ...current, duration_seconds: durationMs / 1000 }));
    } else {
      setDirectorDraft((current) => ({ ...current, h3Mode: nextMode }));
    }
    const savedProvider = creationArtifactSettings.video_provider_id;
    const savedModel = creationArtifactSettings.video_model_id;
    if (typeof savedProvider === "string") setProviderId(savedProvider);
    if (typeof savedModel === "string") setModelId(savedModel);
    creationArtifactSettingsHydratedRef.current = artifactKey;
  }, [assetOptions, consolidatedPrimary, creationArtifactId, creationArtifactReferences, creationArtifactRevisionChecksum, creationArtifactRevisionId, creationArtifactSettings, job, plan]);

  useEffect(() => {
    if (!onCurrentCreationStateChange || !creationArtifactId) return;
    const activeBindings = bindings.filter((binding) => binding.sourceId && binding.sourceId !== "asset_unavailable" && binding.sourceChecksum);
    const bindingReferences: GenerationReferencePin[] = activeBindings.map((binding) => ({
      reference_id: binding.sourceId,
      checksum: binding.sourceChecksum!,
      role: binding.role,
      source_type: "asset",
    }));
    const activeChecksums = new Set(bindingReferences.map((item) => item.checksum));
    const immutableLineage = creationArtifactReferences.filter((item) => item.source_type !== "asset" && activeChecksums.has(item.checksum));
    const savedSelector = typeof creationArtifactSettings.h3_workflow_selector_id === "string" ? creationArtifactSettings.h3_workflow_selector_id : "";
    const runId = stageArtifact?.id === creationArtifactId ? stageArtifact.latestOutput?.runId : undefined;
    const key = `${creationArtifactKeyRef.current}:${savedSelector}:${plan?.id ?? ""}:${runId ?? ""}`;
    const recoveryNeeded = !isCharacterSwap && Boolean(savedSelector || (runId && apiClient.getApplicationForRun));
    const restored = artifactSelectorReadyRef.current;
    if (restored?.key === key && restored.selector === workflowSelectorId && restored.model === workflowControls.generation_model_id) restored.ready = true;
    const explicit = artifactSelectorExplicitRef.current;
    if (explicit?.key === creationArtifactKeyRef.current && explicit.selector === workflowSelectorId && explicit.model === workflowControls.generation_model_id) explicit.ready = true;
    const selectionReady = !recoveryNeeded || (restored?.key === key && restored.ready) || (explicit?.key === creationArtifactKeyRef.current && explicit.ready);
    onCurrentCreationStateChange({
      references: bindingReferences.length ? [...immutableLineage, ...bindingReferences] : [...creationArtifactReferences],
      settings: {
        ...creationArtifactSettings,
        video_input_mode: mode,
        duration_seconds: workflowControls.duration_seconds ?? directorDraft.durationMs / 1000,
        video_provider_id: providerId || undefined,
        video_model_id: modelId || undefined,
        ...(selectionReady ? { h3_workflow_selector_id: workflowSelectorId || undefined, h3_generation_model_id: workflowControls.generation_model_id || undefined } : {}),
      },
    });
  }, [apiClient, artifactSelectorVersion, bindings, creationArtifactId, creationArtifactRevisionId, creationArtifactRevisionChecksum, creationArtifactReferences, creationArtifactSettings, directorDraft.durationMs, isCharacterSwap, mode, modelId, onCurrentCreationStateChange, plan?.id, providerId, stageArtifact?.id, stageArtifact?.latestOutput?.runId, workflowSelectorId, workflowControls.duration_seconds, workflowControls.generation_model_id]);

  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;
    let active = true;
    const jobId = job.id;
    const lineageVersion = lineageResetVersionRef.current;
    const creationArtifactKey = creationArtifactKeyRef.current;
    let timer: number | undefined;
    let delay = 200;
    const poll = async () => {
      try {
        const next = await apiClient.getJob(job.id);
        if (jobIdRef.current !== jobId || lineageResetVersionRef.current !== lineageVersion || creationArtifactKeyRef.current !== creationArtifactKey) return;
        if (creationArtifactRevisionId && next.promptDraftRevisionId && next.promptDraftRevisionId !== creationArtifactRevisionId) {
          setNotice("H3 plan result belongs to an older Project revision and was ignored.");
          return;
        }
        if (creationArtifactRevisionChecksum && next.promptDraftRevisionChecksum && next.promptDraftRevisionChecksum !== creationArtifactRevisionChecksum) {
          setNotice("H3 plan result belongs to an older Project revision and was ignored.");
          return;
        }
        setJob(next);
        if (next.status === "succeeded" && next.planId) {
          const nextPlan = await apiClient.getPlan(next.planId);
          const nextPreview = await apiClient.getLatestPreview?.(nextPlan.id);
          const nextHistory = await apiClient.listHistory().catch(() => [] as H3Revision[]);
          // A status update reruns this effect and cleans up the previous
          // closure while these durable reads are in flight.  Keep the
          // continuation when it is still the same job; discard only when a
          // provider/mode/request reset replaced the job entirely.
          if (jobIdRef.current !== jobId || lineageResetVersionRef.current !== lineageVersion || creationArtifactKeyRef.current !== creationArtifactKey) return;
          if (creationArtifactId && nextPlan.promptDraftId !== creationArtifactId) return;
          if (creationArtifactRevisionId && nextPlan.promptDraftRevisionId !== creationArtifactRevisionId) return;
          if (creationArtifactRevisionChecksum && nextPlan.promptDraftRevisionChecksum !== creationArtifactRevisionChecksum) return;
          const currentDraft = directorDraftRef.current;
          const motionPlan = currentDraft.style === "motion_graphics" && nextPlan.kind === "base" && (nextPlan.mode ?? "T2VA") === "T2VA";
          const preservedMotionBrief = motionPlan ? (motionBriefRef.current || h3MotionGraphicsBrief(currentDraft.briefJa)).trim() : undefined;
          const planBrief = motionPlan ? preservedMotionBrief || h3MotionGraphicsBrief(nextPlan.naturalRequest).trim() : nextPlan.naturalRequest;
          setPlan(nextPlan);
          setDirectorDraft((current) => directorDraftFromPlan(nextPlan, current.style, motionPlan ? planBrief : undefined));
          setWorkflowControls(nextPlan.workflowControls ?? defaultH3WorkflowControls());
          setKind(nextPlan.kind);
          setProviderId(nextPlan.providerId);
          setModelId(nextPlan.modelId);
          // A successful edit consumes the one-shot Japanese instruction;
          // initial creation keeps the original brief available for reuse.
          setRequest(next.editInstructionJa ? "" : planBrief);
          setPrompt(planBrief);
          if (nextPlan.kind === "base" && nextPlan.mode) setMode(nextPlan.mode);
          setBindings(nextPlan.assetBindings);
          if (nextPreview) {
            setPreview({ id: nextPreview.id, exactOutput: nextPreview.exactOutput, planId: nextPreview.planId });
            setRawOutput(nextPreview.exactOutput);
          } else {
            setPreview(undefined);
            setRawOutput(nextPlan.englishPrompt ?? "");
          }
          setHistory(nextHistory);
          if (next.editInstructionJa) {
            const currentRevision = nextHistory
              .filter((item) => item.planId === nextPlan.id)
              .sort((left, right) => right.revision - left.revision)[0];
            if (currentRevision) setRevision(currentRevision);
          }
          setValidation(undefined);
          setNotice("H3 plan ready · no Run created");
          return;
        }
        if (next.status === "failed" || next.status === "cancelled") {
          if (jobIdRef.current !== jobId || lineageResetVersionRef.current !== lineageVersion) return;
          setNotice(next.status === "cancelled" ? "H3 plan cancelled" : "H3 plan needs attention");
          return;
        }
        delay = Math.min(delay * 2, 2000);
        timer = window.setTimeout(() => void poll(), delay);
      } catch { if (active && jobIdRef.current === jobId && lineageResetVersionRef.current === lineageVersion && creationArtifactKeyRef.current === creationArtifactKey) { setNotice("H3 plan status is temporarily unavailable; retrying."); timer = window.setTimeout(() => void poll(), delay); } }
    };
    void poll();
    return () => { active = false; if (timer !== undefined) window.clearTimeout(timer); };
  }, [apiClient, creationArtifactId, creationArtifactRevisionChecksum, creationArtifactRevisionId, job, setPrompt]);

  const clearGenerated = (message?: string) => {
    lineageResetVersionRef.current += 1;
    applicationHydratedRef.current = true;
    try { sessionStorage.removeItem(H3_APPLICATION_SESSION_KEY); } catch { /* optional storage */ }
    if (job && (job.status === "queued" || job.status === "running")) void apiClient.cancelJob(job.id, { idempotencyKey: createH3OperationToken("cancel") }).catch(() => undefined);
    setJob(undefined); setPlan(undefined); setPreview(undefined); setValidation(undefined); setRevision(undefined); setApplication(undefined); setRawOutput(""); setEditing(false); if (message) setNotice(message);
  };

  const changeWorkflow = (id: string, purpose: H3SelectorPurpose) => {
    if (isCharacterSwap) return;
    const option = verifiedSelectors.find((item) => item.workflowSelectorId === id && selectorSupports(item, purpose));
    if (!option || id === workflowSelectorId) return;
    explicitSelectorsRef.current[purpose] = id;
    const nextControls = option.preferred && option.preferredGenerationModelId
      ? { ...workflowControls, generation_model_id: option.preferredGenerationModelId }
      : workflowControls;
    if (creationArtifactId) artifactSelectorExplicitRef.current = { key: creationArtifactKeyRef.current, selector: id, model: controlsForRegistry(option.controlRegistry, nextControls).generation_model_id, ready: false };
    applyVerifiedSelectorOption(option, purpose, undefined, nextControls);
    clearGenerated("Workflow changed; regenerate the H3 plan.");
  };

  const resetRuntimeControls = (nextKind: H3Kind = kind, nextMode: H3Mode = mode) => {
    const controlsBase = { ...defaultH3WorkflowControls(), duration_seconds: secondsFromDurationMs(directorDraft.durationMs) };
    setControlRegistry(undefined); setWorkflowControls(controlsBase); setWorkflowSelectorId(""); setVerifiedSelectors([]);
    void apiClient.getRuntime?.().then((runtime) => {
      const runtimeSelectors = (runtime as AssistantRuntime & { verifiedSelectors?: H3VerifiedSelectorOption[] }).verifiedSelectors;
      if (runtimeSelectors?.length) setVerifiedSelectors(runtimeSelectors);
      const purpose: H3SelectorPurpose = nextKind === "reference" ? "h3_reference" : "h3_base";
      const verified = runtime.verification === "verified" || (simulationAllowed && runtime.verification === "fake");
      if (!verified) return;
      const option = selectForPurpose(runtimeSelectors ?? [], purpose, nextMode);
      applyVerifiedSelectorOption(option, purpose, runtime, controlsBase);
    }).catch(() => undefined);
  };
  const setKindAndReset = (nextKind: H3Kind) => {
    setSingleFeature("standard");
    setKind(nextKind);
    setMode("T2VA");
    setBindings([]);
    updateDirectorDraft((draft) => ({
      ...draft,
      h3Mode: nextKind === "reference" ? "RF2VA" : "T2VA",
      // Motion graphics is a Base/T2VA-only profile and must never leak into
      // the Reference assistant draft on a kind switch.
      style: nextKind === "reference" && draft.style === "motion_graphics" ? "auto" : draft.style,
    }));
    resetRuntimeControls(nextKind);
    clearGenerated();
  };
  const enableCharacterSwap = () => {
    const option = characterSwapSelector;
    const preset = characterSwapPreset;
    if (!option?.controlRegistry || !preset) {
      setNotice("Character Swap is unavailable until the verified Ref2VA runtime and LoRA inventory are ready.");
      return;
    }
    setSingleFeature("character_swap");
    setComposerSurface("quick");
    setKind("reference");
    setMode("T2VA");
    setWorkflowSelectorId(option.workflowSelectorId);
    setControlRegistry(option.controlRegistry);
    const controlsBase = controlsForRegistry(option.controlRegistry, {
      ...defaultH3WorkflowControls(),
      pipeline_preset_id: preset.id,
      generation_model_id: preset.generationModelId,
      adapter_id: preset.adapterId,
      adapter_strength: preset.defaultStrength,
      duration_seconds: preset.recommendedDurationSeconds,
    });
    setWorkflowControls({
      ...controlsBase,
      pipeline_preset_id: preset.id,
      generation_model_id: preset.generationModelId,
      adapter_id: preset.adapterId,
      adapter_strength: preset.defaultStrength,
      duration_seconds: preset.recommendedDurationSeconds,
    });
    const sourceVideo = videoAssetOptions[0];
    const replacement = frameAssetOptions[0];
    setBindings([
      { sourceType: "asset", sourceId: sourceVideo?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(sourceVideo?.asset), mediaType: "video", label: "<Video 1>", role: "reference" },
      { sourceType: "asset", sourceId: replacement?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(replacement?.asset), mediaType: "picture", label: "<Picture 1>", role: "reference" },
    ]);
    updateDirectorDraft((draft) => ({
      ...draft,
      h3Mode: "RF2VA",
      style: draft.style === "motion_graphics" ? "auto" : draft.style,
      durationMs: preset.recommendedDurationSeconds * 1000,
    }));
    clearGenerated("Character Swap selected · choose the source video, replacement character, and target person.");
  };
  const handleModeChange = (nextMode: H3Mode) => {
    setMode(nextMode);
    updateDirectorDraft((draft) => ({
      ...draft,
      h3Mode: nextMode,
      style: nextMode !== "T2VA" && draft.style === "motion_graphics" ? "auto" : draft.style,
    }));
    if (!isCharacterSwap) {
      resetRuntimeControls(kind, nextMode);
      clearGenerated("Mode changed; draft preserved");
    }
  };
  const handleStyleChange = (requestedStyle: H3Style) => {
    const nextStyle = kind === "reference" && requestedStyle === "motion_graphics" ? "auto" : requestedStyle;
    const previousStyle = directorDraft.style;
    if (nextStyle === "motion_graphics") {
      setMode("T2VA");
      updateDirectorDraft((draft) => ({ ...draft, style: nextStyle, h3Mode: "T2VA" }));
      if (!isCharacterSwap) {
        resetRuntimeControls();
        clearGenerated("Motion graphics selected; regenerate prompt");
      }
      return;
    }
    updateDirectorDraft((draft) => ({ ...draft, style: nextStyle }));
    if (previousStyle === "motion_graphics") clearGenerated("Motion graphics style changed; regenerate prompt");
  };
  const updateContent = (mutate: (content: H3Content) => H3Content) => {
    const nextContent = plan ? mutate(cloneContent(plan.content)) : undefined;
    if (plan && nextContent) {
      setPlan({ ...plan, content: nextContent, status: "previewed", updatedAt: new Date().toISOString() });
      const nextOutput = renderH3Content(nextContent);
      setPreview((current) => current ? { ...current, exactOutput: nextOutput } : current);
      setRawOutput(nextOutput);
      // Manual typed edits intentionally flag the bilingual pair until the
      // canonical content is validated and re-synced.
      setPlan((current) => current ? { ...current, promptPair: current.promptPair ? { ...current.promptPair, englishPrompt: nextOutput, syncState: "needs_sync" } : undefined, englishPrompt: nextOutput, promptSyncState: "needs_sync" } : current);
    }
    setValidation(undefined); setRevision(undefined); setApplication(undefined);
  };
  const updateWorkflowControl = <K extends keyof H3WorkflowControls>(key: K, value: H3WorkflowControls[K]) => {
    setWorkflowControls((current) => ({ ...current, [key]: value }));
    setValidation(undefined); setRevision(undefined); setApplication(undefined);
    if (plan) setPlan({ ...plan, status: "previewed", workflowControls: { ...workflowControls, [key]: value }, updatedAt: new Date().toISOString() });
    setNotice("Workflow controls changed; validate the updated plan before applying");
  };
  const updateVideoDurationSeconds = (rawSeconds: number) => {
    const seconds = clampDurationSeconds(rawSeconds);
    const currentSeconds = secondsFromDurationMs(directorDraft.durationMs);
    if (seconds === currentSeconds) return;
    const ms = durationMsFromSeconds(seconds);
    updateDirectorDraft((draft) => ({ ...draft, durationMs: ms }));
    const hasGeneratedLifecycle = Boolean(job || plan || preview || validation || revision || application);
    if (hasGeneratedLifecycle) {
      setWorkflowControls((current) => ({ ...current, duration_seconds: seconds }));
      clearGenerated("Duration changed; regenerate prompt");
      return;
    }
    updateWorkflowControl("duration_seconds", seconds);
  };
  /**
   * Upscale is an execution control rather than part of the natural-language
   * Director draft.  Changing it after a Plan/Revision/Application exists
   * invalidates only generated lifecycle state; the user's Draft remains
   * intact and the next Plan carries the new boolean.
   */
  const updateH3UpscaleEnabled = (enabled: boolean) => {
    const next = {
      ...workflowControls,
      h3_upscale: { enabled },
    };
    const hasGeneratedLifecycle = Boolean(job || plan || preview || validation || revision || application);
    if (hasGeneratedLifecycle) {
      setWorkflowControls(next);
      clearGenerated("Upscale setting changed; regenerate prompt");
      return;
    }
    updateWorkflowControl("h3_upscale", { enabled });
  };
  const updateAdapterId = (adapterId: string | null) => {
    const nextControls: H3WorkflowControls = {
      ...workflowControls,
      adapter_id: adapterId,
      adapter_strength: adapterId ? workflowControls.adapter_strength : null,
    };
    setWorkflowControls(nextControls);
    setValidation(undefined); setRevision(undefined); setApplication(undefined);
    if (plan) setPlan({ ...plan, status: "previewed", workflowControls: nextControls, updatedAt: new Date().toISOString() });
    setNotice("Workflow controls changed; validate the updated plan before applying");
  };
  const updateStageSetting = (stage: H3WorkflowControls["stage_settings"][number]["stage"], patch: Partial<H3WorkflowControls["stage_settings"][number]>) => {
    const stageSettings = workflowControls.stage_settings.map((item) => item.stage === stage ? { ...item, ...patch } : item);
    updateWorkflowControl("stage_settings", stageSettings);
  };

  const startPlan = async () => {
    if (plan?.promptSyncState === "needs_sync") {
      setNotice("Prompt pair needs sync; validate the typed edit before entering another Japanese instruction.");
      return;
    }
    const planningRequest = (isCharacterSwap ? request : consolidatedPrimary && creationArtifactId && !plan && !job ? prompt : effectiveComposerRequest).trim();
    if (!planningRequest) { setNotice("Enter a Video brief before generating the H3 prompt."); return; }
    if (!selectedGuide) { setNotice("The pinned H3 guide is unavailable; generation remains disabled."); return; }
    if (!selectedModel?.enabled) { setNotice("The selected Video planning capability is unavailable; no fallback was used."); return; }
    if (busy || activeJob) return;
    if (missingRequiredBinding) { setNotice("Bind the required H3 asset role before planning."); return; }
    if (characterSwapPinsMissing) {
      setNotice("Character Swap のプリセット固定が外れているため生成できません。");
      return;
    }
    creationArtifactHydrationEpochRef.current += 1;
    const editingExisting = Boolean(plan?.id && plan.promptPair && !linkedPlanRevisionIsStale);
    setBusy(true); setNotice(undefined);
    if (editingExisting) {
      // Keep the current canonical plan visible while the worker performs a
      // durable edit.  Only the new immutable revision replaces it after the
      // queued job succeeds.
      setValidation(undefined); setRevision(undefined); setApplication(undefined); setPreview(undefined); setRawOutput("");
    } else {
      clearGenerated();
    }
    try {
      const next = await apiClient.createJob({ kind, mode: kind === "base" ? mode : undefined, naturalRequest: editingExisting ? (plan?.naturalRequest ?? planningRequest) : planningRequest, assetBindings: bindings, providerId, modelId, guideRevisionId: selectedGuide.id, workflowControls: { ...workflowControls, planner_external_egress_approved: providerId === "llp_codex_cli" }, idempotencyKey: createH3OperationToken("job"), ...(creationArtifactId ? { promptDraftId: creationArtifactId } : {}), ...(editingExisting && plan ? { currentPlanId: plan.id, editInstructionJa: planningRequest, expectedPlanChecksum: plan.checksum } : {}) });
      setJob(next); setNotice(editingExisting ? "日本語指示を反映中 · current H3 revisionを維持" : "H3 plan queued · no Run created");
    } catch (error: unknown) { setNotice(error instanceof Error ? error.message : "H3 plan could not be queued."); } finally { setBusy(false); }
  };
  if (primaryGenerateRef) primaryGenerateRef.current = () => startPlan();
  /** Explicit user action only: this is the sole UI path that POSTs preview. */
  const createPreview = async () => {
    if (!plan || activeJob || busy) return;
    setBusy(true);
    try {
      const next = await apiClient.previewPlan(plan.id, { idempotencyKey: createH3OperationToken("preview") });
      setPreview({ id: next.id, planId: next.planId, exactOutput: next.exactOutput, internalPlanChecksum: next.internalPlanChecksum });
      setRawOutput(next.exactOutput);
      setNotice("H3 preview created - review the exact plain-text output before validation");
    } catch (error: unknown) {
      setNotice(error instanceof Error ? error.message : "H3 preview could not be created.");
    } finally { setBusy(false); }
  };

  const validate = async () => {
    if (!plan || !preview || busy) return;
    setBusy(true);
    try {
      const local = validateH3Content(plan.content, rawOutput);
      // The server validates the typed fields that are currently being edited,
      // not the original preview snapshot.  This keeps a second edit from
      // appearing valid locally and then failing at revision creation.
      const server = await apiClient.validatePreview(preview.id, { content: plan.content, expectedPlanChecksum: plan.checksum, idempotencyKey: createH3OperationToken("validation") });
      const next: H3Validation = { ...server, valid: local.errors.length === 0 && server.valid, errors: [...local.errors, ...server.errors], warnings: [...local.warnings, ...server.warnings] };
      setValidation(next);
      const validatedChecksum = next.validatedPlanChecksum ?? next.internalPlanChecksum;
      if (next.valid && validatedChecksum) {
        setPlan((current) => current ? { ...current, checksum: validatedChecksum, status: "validated", promptPair: promptPairForPlan(current), japanesePrompt: japanesePromptForContent(current.content, current.changeSummaryJa ?? [], current.lastEditInstructionJa), englishPrompt: renderH3Content(current.content), promptSyncState: "synced", updatedAt: new Date().toISOString() } : current);
      }
      setPreview((current) => current ? { ...current, exactOutput: rawOutput, internalPlanChecksum: validatedChecksum ?? current.internalPlanChecksum, validationState: next.valid ? "valid" : "invalid" } : current);
      setNotice(next.valid ? (next.warnings.length ? "Validated with warnings · review before applying" : "Validated · ready for immutable revision") : "Validation failed · fix the marked fields before applying");
    } catch (error: unknown) { setNotice(error instanceof Error ? error.message : "H3 validation could not be completed."); } finally { setBusy(false); }
  };

  const applyImmutableRevision = async () => {
    if (!preview || !validation?.valid || !rawOutput.trim() || busy) return;
    setBusy(true);
    try { const next = await apiClient.createRevision({ previewId: preview.id, exactOutput: rawOutput, content: plan?.content, expectedPlanChecksum: plan?.checksum, idempotencyKey: createH3OperationToken("revision") }); setRevision(next); setPlan((current) => current ? { ...current, checksum: next.internalPlanChecksum || current.checksum, status: "validated", updatedAt: new Date().toISOString() } : current); setHistory((current) => [next, ...current.filter((item) => item.id !== next.id)]); setNotice("Immutable H3 revision created - no Run created"); } catch (error: unknown) { setNotice(error instanceof Error ? error.message : "H3 revision could not be created."); } finally { setBusy(false); }
  };

  const applyWorkflow = async () => {
    if (!revision || !workflowSelectorId || busy) return;
    setBusy(true);
    try { const next = await apiClient.applyRevision({ revisionId: revision.id, workflowSelectorId, idempotencyKey: createH3OperationToken("application") }); setApplication(next); setPlan((current) => current ? { ...current, status: "applied", updatedAt: new Date().toISOString() } : current); setNotice("Verified H3 workflow prepared · confirm before queueing"); } catch (error: unknown) { setNotice(error instanceof Error ? error.message : "Verified H3 workflow could not be prepared."); } finally { setBusy(false); }
  };

  const confirmWorkflow = async () => {
    if (!application || application.status !== "awaiting_confirmation" || busy) return;
    setBusy(true);
    try { const next = await apiClient.confirmApplication(application.id, application.proposalChecksum, { idempotencyKey: createH3OperationToken("confirm") }); if (next.runId && startedRunIdRef.current !== next.runId) { startedRunIdRef.current = next.runId; onRunStarted?.(next.runId); } setApplication(next); setPlan((current) => current ? { ...current, status: "applied", updatedAt: new Date().toISOString() } : current); setNotice("H3 workflow confirmed · queue action recorded"); if (next.runId && apiClient.getContinuationChain) setContinuationChain(await apiClient.getContinuationChain(next.runId)); } catch (error: unknown) { setNotice(error instanceof Error ? error.message : "H3 workflow confirmation failed."); } finally { setBusy(false); }
  };

  const extendFromOutput = async (asReference = false) => {
    if (!application?.runId || busy || application.status !== "confirmed") return;
    setBusy(true);
    try {
      if (!apiClient.extendRun) throw new Error("H3 extend is unavailable");
      let selectors = verifiedSelectors;
      if (!selectors.length) {
        const runtime = await apiClient.getRuntime?.().catch(() => undefined);
        selectors = (runtime as AssistantRuntime & { verifiedSelectors?: H3VerifiedSelectorOption[] } | undefined)?.verifiedSelectors ?? [];
        if (selectors.length) setVerifiedSelectors(selectors);
      }
      const referenceOption = selectForPurpose(selectors, "h3_reference");
      if (!referenceOption) throw new Error("No verified RF2VA workflow selector is available");
      const normalizedControls = controlsForRegistry(referenceOption.controlRegistry, workflowControls);
      const next = await apiClient.extendRun(application.runId, { workflowSelectorId: referenceOption.workflowSelectorId, workflowControls: normalizedControls, asReference, idempotencyKey: createH3OperationToken(asReference ? "use-reference" : "extend") });
      setApplication(next);
      setWorkflowSelectorId(referenceOption.workflowSelectorId);
      if (referenceOption.controlRegistry) {
        setControlRegistry(referenceOption.controlRegistry);
        setWorkflowControls(normalizedControls);
      }
      setKind("reference");
      setNotice(asReference ? "Source video bound as RF2VA reference" : "Continuation application prepared · confirm before queueing");
      if (application.runId && apiClient.getContinuationChain) setContinuationChain(await apiClient.getContinuationChain(application.runId));
    } catch (error: unknown) {
      setNotice(error instanceof Error ? error.message : "H3 continuation could not be prepared.");
    } finally { setBusy(false); }
  };

  const reuse = async (item: H3Revision) => {
    if (busy) return;
    setBusy(true); clearGenerated();
    try { const next = await apiClient.reuseRevision(item.id, { providerId, modelId, idempotencyKey: createH3OperationToken("reuse") }); setJob(next); setNotice("H3 revision reuse queued"); } catch (error: unknown) { setNotice(error instanceof Error ? error.message : "H3 revision reuse failed."); } finally { setBusy(false); }
  };

  const updateRawOutput = (value: string) => {
    setRawOutput(value);
    setPlan((current) => current ? {
      ...current,
      promptPair: current.promptPair ? { ...current.promptPair, syncState: "needs_sync" } : undefined,
      promptSyncState: current.promptPair ? "needs_sync" : current.promptSyncState,
    } : current);
    setValidation(undefined); setRevision(undefined); setApplication(undefined); setNotice("Edited H3 output needs validation before Apply or Queue");
  };
  const updateBaseField = (field: keyof H3BaseContent, value: string | null) => updateContent((content) => content.kind === "h3_base" ? { ...content, [field]: value } as H3BaseContent : content);
  const updateReferenceField = (field: keyof H3ReferenceContent, value: string) => updateContent((content) => content.kind === "h3_reference" ? { ...content, [field]: value } as H3ReferenceContent : content);
  const assistantSignature = [kind, request, job?.id ?? "", job?.status ?? "", plan?.id ?? "", plan?.status ?? "", plan?.checksum ?? "", plan?.content ? JSON.stringify(plan.content) : "", JSON.stringify(workflowControls), preview?.exactOutput ?? "", rawOutput, validation?.valid ? "valid" : validation ? "invalid" : "pending", validation?.errors.map((issue) => `${issue.code}:${issue.field}:${issue.message}`).join(";") ?? "", revision?.id ?? "", application?.status ?? "", application?.runId ? "run-linked" : "no-run", workflowSelectorId, notice ?? ""].join("|");
  const assistantSignatureRef = useRef("");
  useEffect(() => {
    if (!onAssistantStateChange || assistantSignatureRef.current === assistantSignature) return;
    assistantSignatureRef.current = assistantSignature;
    onAssistantStateChange({
      kind,
      request,
      status: statusLabel(job),
      planReady: Boolean(plan && preview),
      validationValid: Boolean(validation?.valid),
      revisionReady: Boolean(revision),
      applicationStatus: application?.status,
      application,
      queue: application ? { label: "H3 video workflow", status: application.status === "confirmed" ? "confirmed" : "awaiting_confirmation", outputReady: false } : activeJob ? { label: "H3 plan", status: "planning", outputReady: false } : undefined,
      outputReady: false,
      workflowReady: Boolean(workflowSelectorId),
      notice,
      actions: {
        plan: () => { void startPlan(); },
        validate: () => { void validate(); },
        apply: () => { void applyImmutableRevision(); },
        confirm: () => { void confirmWorkflow(); },
        cancel: () => { if (job && activeJob) void apiClient.cancelJob(job.id, { idempotencyKey: createH3OperationToken("cancel") }).then(setJob).catch(() => undefined); },
        openLibrary: onOpenLibrary,
        openGallery: () => { /* App enables this action only after the shared Run exposes durable output media. */ },
      },
    });
    // The signature guard intentionally keeps callback closures out of the
    // dependency list; they are refreshed whenever a user-visible state bit
    // changes and are never allowed to churn the app-level sheet.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [assistantSignature, onAssistantStateChange]);
  useEffect(() => () => { onAssistantStateChange?.(undefined); }, [onAssistantStateChange]);
  const renderConsolidatedPrimary = () => {
    const selectedModelLabel = selectedModel?.modelLabel ?? "Video capability unavailable";
    const currentBindings = bindings.filter((binding) => Boolean(binding.sourceId && binding.sourceId !== "asset_unavailable"));
    const primaryReady = Boolean(effectiveComposerRequest.trim() && selectedGuide && selectedModel?.enabled && !busy && !activeJob && !missingRequiredBinding && !characterSwapPinsMissing);
    const updateFrameBinding = (role: H3AssetBinding["role"], sourceId: string) => {
      const selected = frameAssetOptions.find((item) => item.id === sourceId);
      setBindings((current) => current.map((binding) => binding.role === role ? { ...binding, sourceId, sourceChecksum: assetChecksum(selected?.asset) } : binding));
    };
    const modeLabel: Record<H3Mode, string> = {
      T2VA: "Text to video",
      I2VA: "Image to video",
      FL2VA: "First + last frame",
      L2VA: "Frame-guided video",
    };
    return <section className="video-primary-projection panel-card" aria-label="Video controls">
      <div className="llm-card-heading"><div><p className="eyebrow">CREATE / VIDEO</p><h2>Video generation <InlineHelp label="Video generation">Describe movement in Current Creative Prompt. Technical provider details and typed review remain available in Advanced.</InlineHelp></h2></div><span className={`status-badge ${selectedModel?.enabled ? "ready" : "quiet"}`}>{selectedModel?.enabled ? "Ready" : "Unavailable"}</span></div>
      {providerId === "llp_codex_cli" && <p className="llm-muted">計画を生成すると、指示と参照の情報をCodexへ送信します。</p>}
      <div className="video-primary-control-grid">
        <label>Video model<select className="studio-select" aria-label="Video model" value={`${providerId}:${modelId}`} onChange={(event) => { const option = modelOptions.find((item) => `${item.providerId}:${item.modelId}` === event.target.value); if (option) { setProviderId(option.providerId); setModelId(option.modelId); } }}><option value="">{selectedModelLabel}</option>{modelOptions.map((item) => <option key={`${item.providerId}:${item.modelId}`} value={`${item.providerId}:${item.modelId}`}>{item.modelLabel}</option>)}</select></label>
        <label>Input mode<select className="studio-select" aria-label="Video input mode" value={mode} onChange={(event) => handleModeChange(event.target.value as H3Mode)}>{(Object.keys(modeLabel) as H3Mode[]).map((value) => <option key={value} value={value}>{modeLabel[value]}</option>)}</select></label>
        <label>Duration (seconds)<input className="studio-number-input" aria-label="Video duration" type="number" min="0.5" max="30" step="0.5" value={directorDraft.durationMs / 1000} disabled={busy} onChange={(event) => updateVideoDurationSeconds(Number(event.target.value || 0))} /></label><label>Aspect ratio <InlineHelp label="Aspect ratio">The selected capability controls this value. Text-only modes use the model default; frame-guided modes follow the source frame.</InlineHelp><span className="h3-mode-static">{typeof creationArtifactSettings.aspect_ratio === "string" ? creationArtifactSettings.aspect_ratio : mode === "T2VA" ? "Model default" : "Source frame"}</span></label>
      </div>
      {mode !== "T2VA" && <div className="video-primary-reference-grid" aria-label="Video frame references">
        {(["first_frame", "last_frame"] as const).map((role) => <label key={role}>{role === "first_frame" ? "First frame" : "Last frame"}<select className="studio-select" aria-label={role === "first_frame" ? "First frame" : "Last frame"} value={bindings.find((binding) => binding.role === role)?.sourceId ?? "asset_unavailable"} onChange={(event) => updateFrameBinding(role, event.target.value)}><option value="asset_unavailable">No frame selected</option>{frameAssetOptions.map((item) => <option key={item.id} value={item.id}>{item.asset.label || "Library image"}</option>)}</select></label>)}
      </div>}
      <div className="video-primary-reference-summary"><span>References</span><strong>{currentBindings.length ? `${currentBindings.length} bound` : "None yet"}</strong>{onOpenLibrary && <button type="button" className="text-button" onClick={onOpenLibrary}>Choose from Library →</button>}</div>
      {notice && <p className="h3-alert" role="status">{notice}</p>}
      <button type="button" className="primary-button" onClick={() => void (onGenerate ? onGenerate() : startPlan())} disabled={!primaryReady}>{busy ? "Preparing…" : "Generate"}<span aria-hidden="true">→</span></button>
    </section>;
  };
  const planningBlockedReason = busy || activeJob ? "処理中です。完了を待つかキャンセルしてください。"
    : !(isCharacterSwap ? request : effectiveComposerRequest).trim() ? (isCharacterSwap ? "置換対象の人物と指示を入力してください。" : "Promptに作りたい動画の内容を入力してください。")
    : !selectedGuide ? "H3ガイドを読み込み中、または取得できていません。"
    : !selectedModel?.enabled ? "Prompt生成用AIが未設定、または利用できません。生成設定からAIを確認してください。"
    : missingRequiredBinding ? "必要な参照素材を選択してください。"
    : characterSwapPinsMissing ? "Character Swap のプリセット固定が外れているため生成できません。"
    : undefined;
  const openGenerationSettings = () => {
    setAdvancedOpen(true);
    window.requestAnimationFrame(() => {
      const field = document.querySelector<HTMLSelectElement>('[aria-label="H3 model"]');
      field?.focus(); field?.scrollIntoView({ block: "nearest" });
    });
  };

  const renderComposer = () => {
    const updateShot = (shotId: string, mutate: (shot: H3DirectorDraft["shots"][number]) => H3DirectorDraft["shots"][number]) => updateDirectorDraft((draft) => ({ ...draft, shots: draft.shots.map((shot) => shot.shotId === shotId ? mutate(shot) : shot) }));
    const updateDialogue = (shotId: string, dialogueId: string, mutate: (dialogue: H3DialogueDraft) => H3DialogueDraft) => updateShot(shotId, (shot) => ({ ...shot, dialogues: shot.dialogues.map((dialogue) => dialogue.dialogueId === dialogueId ? mutate(dialogue) : dialogue) }));
    const addDialogue = (shotId: string) => updateDirectorDraft((draft) => {
      const speakerStableId = Object.keys(draft.speakerRegistry)[0] ?? stableDraftId("spk");
      return {
        ...draft,
        speakerRegistry: draft.speakerRegistry[speakerStableId] ? draft.speakerRegistry : { ...draft.speakerRegistry, [speakerStableId]: "Speaker" },
        shots: draft.shots.map((shot) => shot.shotId === shotId ? { ...shot, dialogues: [...shot.dialogues, { dialogueId: stableDraftId("dlg"), speakerStableId, language: "ja", exactText: "", voiceover: false, continuesAcrossCut: false, cutoffAtEnd: false }] } : shot),
      };
    });
    const addShot = () => { const shotId = stableDraftId("shot"); setSelectedShotId(shotId); updateDirectorDraft((draft) => ({ ...draft, shots: [...draft.shots, { shotId, startTimeMs: null, descriptionJa: "", camera: { preset: "Static", speed: "", amplitude: "", freeform: "" }, transition: "Cut", dialogues: [] }] })); };
    const activeShotId = directorDraft.shots.some(shot => shot.shotId === selectedShotId) ? selectedShotId : directorDraft.shots[0]?.shotId;
    const displayTime = (value: number | null, index: number) => index === 0 ? "00:00.000" : value === null ? "Auto" : `${Math.floor(value / 60000).toString().padStart(2, "0")}:${Math.floor((value % 60000) / 1000).toString().padStart(2, "0")}.${(value % 1000).toString().padStart(3, "0")}`;
    const promptJa = plan?.japanesePrompt ?? plan?.promptPair?.japanesePrompt ?? "日本語確認Promptはここに表示されます。";
    const promptEn = plan?.englishPrompt ?? plan?.promptPair?.englishPrompt ?? rawOutput;
    const h3UpscaleSupported = controlSupported(controlRegistry, "h3_upscale");
    const localizedJobStatus = (value: string) => ({ "Awaiting request": t("h3.statusAwaiting", "依頼待ち"), "Plan queued": t("h3.statusPlanQueued", "プランをキューへ送信済み"), Planning: t("h3.statusPlanning", "プラン作成中"), "Plan ready": t("h3.statusPlanReady", "プラン準備完了"), Cancelled: t("h3.statusCancelled", "キャンセル済み"), "Needs attention": t("h3.statusNeedsAttention", "要確認") } as Record<string, string>)[value] ?? value;
    const localizedControlDisplayValue = (value: string | number | null | undefined) => typeof value === "number" ? String(value) : value ? t("h3.serverSelected", "Server-selected option") : t("h3.notSet", "Not set");
    const legacyReferenceLabels: Record<string, string> = { summary: "Summary", retention_analysis: "Retention", detailed_description: "Detailed", overall_soundscape: "Soundscape", non_diegetic_music: "Music" };
    const localizedReferenceSections = referenceSections.map(([field, label, hint]) => {
      const labels: Record<string, [string, string]> = {
        summary: [t("h3.summary", "Summary"), t("h3.summaryHint", "The reference-generation intent and requested motion.")],
        retention_analysis: [t("h3.retention", "Retention"), t("h3.retentionHint", "Retention marker and identity-preservation analysis.")],
        detailed_description: [t("h3.detailed", "Detailed"), t("h3.detailedHint", "Shot, timing, camera, and subject actions.")],
        overall_soundscape: [t("h3.soundscape", "Soundscape"), t("h3.soundscapeHint", "Diegetic ambience and environmental sound.")],
        non_diegetic_music: [t("h3.music", "Music"), t("h3.musicHint", "Non-diegetic music direction.")],
      };
      const [localizedLabel, localizedHint] = labels[field] ?? [label, hint];
      return [field, localizedLabel, localizedHint] as const;
    });
    return <div className="h3-shell h3-composer">

      <div className="h3-layout">
        <main
          id="h3-mobile-panel-edit"
          role="tabpanel"
          className="h3-main h3-composer-pane"
        >
          <section className="h3-composer-card panel-card" aria-label="H3 Composer">
{!isCharacterSwap && (kind === "reference" || (kind === "base" && mode === "I2VA")) && <label>{kind === "reference" ? "Reference workflow" : "I2VA workflow"}<select className="studio-select" aria-label={kind === "reference" ? "H3 Reference workflow" : "H3 I2VA workflow"} value={workflowSelectorId} onChange={(event) => changeWorkflow(event.target.value, kind === "reference" ? "h3_reference" : "h3_base")}><option value="" disabled>Select a verified workflow</option>{verifiedSelectors.filter((item) => selectorSupports(item, kind === "reference" ? "h3_reference" : "h3_base")).map((item) => <option key={item.workflowSelectorId} value={item.workflowSelectorId}>{item.label || item.workflowSelectorId}</option>)}</select></label>}
            <div className="h3-model-bar"><span>モデル</span><button className="h3-model-trigger" type="button" onClick={() => { setAdvancedOpen(true); window.setTimeout(() => document.querySelector<HTMLSelectElement>('[aria-label="H3 generation model"]')?.focus(), 0); }}><StudioIcon name="video" /><strong>{controlRegistry?.modelOptions?.find(option => option.id === workflowControls.generation_model_id)?.label ?? "MiniMax H3"}</strong><span aria-hidden="true">⌄</span></button></div>
            <div className="h3-brief-block"><div className="llm-card-heading"><div><p className="eyebrow">{isCharacterSwap ? "CHARACTER SWAP" : "DIRECTOR BRIEF"}</p><h2>{isCharacterSwap ? "Target person / Prompt" : "Prompt"}</h2></div><button type="button" className="h3-assistant-action" onClick={onOpenAssistant ?? openGenerationSettings}><StudioIcon name="assistant" />AIで考える</button></div><textarea className="studio-textarea" aria-label={isCharacterSwap ? "Character Swap target person / prompt" : "H3 natural-language request"} data-purpose="Japanese H3 video instruction" data-studio-shortcut-target="prompt" aria-keyshortcuts="Control+J" value={isCharacterSwap || composerSurface === "quick" ? request : directorDraft.briefJa} onChange={(event) => { const value = event.target.value; setRequest(value); updateDirectorDraft((draft) => ({ ...draft, briefJa: value })); if (!plan && !job) setPrompt(value); else if (job && !plan) clearGenerated(); }} rows={4} placeholder={isCharacterSwap ? "例: <Video 1> の中央を歩く女性だけを <Picture 1> のキャラクターへ置換する。" : "例: 雨の夜の駅。赤い傘を持った女の子がホームを歩き、途中でこちらを振り返る。"} /></div>
      <div className="h3-kind-tabs" role="tablist" aria-label="H3 assistant type"><button role="tab" aria-label="Base assistant" aria-selected={kind === "base" && !isCharacterSwap} className={kind === "base" && !isCharacterSwap ? "active" : ""} onClick={() => setKindAndReset("base")}>Base <small>（シンプル生成）</small></button><button role="tab" aria-label="Reference assistant" aria-selected={kind === "reference" && !isCharacterSwap} className={kind === "reference" && !isCharacterSwap ? "active" : ""} onClick={() => setKindAndReset("reference")}>Reference <small>（参照重視）</small></button><button role="tab" aria-label="Character Swap" aria-selected={isCharacterSwap} className={isCharacterSwap ? "active" : ""} disabled={!characterSwapPreset} title={characterSwapPreset ? "MiniMax H3 Ref2VA Character Swap" : "Verified Character Swap runtime is unavailable"} onClick={enableCharacterSwap}>Character Swap <small>（人物置換）</small></button></div>
            <div className="h3-composer-toolbar"><div className="h3-surface-tabs" role="tablist" aria-label="Composer surface"><button role="tab" aria-selected={composerSurface === "quick"} className={composerSurface === "quick" ? "active" : ""} onClick={() => { setComposerSurface("quick"); setDirectorDraft((current) => ({ ...current, mode: "quick" })); }}>{t("h3.quick", "Quick")} <small>（おまかせ）</small></button><button role="tab" aria-selected={composerSurface === "directed"} className={composerSurface === "directed" ? "active" : ""} onClick={() => { setComposerSurface("directed"); setDirectorDraft((current) => ({ ...current, mode: "directed", briefJa: request || current.briefJa })); }}>{t("h3.directed", "Directed")} <small>（詳細制御）</small></button></div><div className={`h3-save-state h3-save-${draftSaveState}`} role="status" aria-live="polite">{draftSaveState === "saving" ? t("h3.savingDraft", "Saving draft…") : draftSaveState === "saved" ? t("h3.draftSaved", "Draft saved") : draftSaveState === "error" ? t("h3.draftSaveFailed", "Draft save failed") : draftSaveState === "unavailable" ? t("h3.draftSaveUnavailable", "Draft save unavailable") : t("h3.draftReady", "Draft ready")}</div></div>
            {composerSurface === "directed" && variationProgramApiClient && <VideoComponentPicker client={variationProgramApiClient} mode="h3" context={{ provider: "minimax_h3", workflow: workflowSelectorId || undefined }} onAddShots={(result) => { updateDirectorDraft((draft) => { const ids = new Set(draft.shots.map(shot => shot.shotId)); const shots = result.draft.shots.map(shot => { let shotId = stableDraftId("shot"); while (ids.has(shotId)) shotId = stableDraftId("shot"); ids.add(shotId); return { shotId, startTimeMs: shot.start_time_ms, descriptionJa: shot.description_ja, camera: { ...shot.camera, speed: shot.camera.speed ?? "", amplitude: shot.camera.amplitude ?? "" }, transition: shot.transition, dialogues: [] }; }); if (shots[0]) setSelectedShotId(shots[0].shotId); return { ...draft, shots: [...draft.shots, ...shots] }; }); }} />}
            {composerSurface === "directed" && <div className="h3-directed-editor" aria-label="Directed H3 draft"><div className="h3-section-heading"><div><p className="eyebrow">SHOT TIMELINE</p><h2>ショットエディター</h2></div><div className="h3-shot-selector" role="tablist" aria-label="Shots">{directorDraft.shots.map((shot, index) => <button key={shot.shotId} type="button" role="tab" aria-selected={activeShotId === shot.shotId} aria-label={`Select Shot ${index + 1}`} onClick={() => setSelectedShotId(shot.shotId)}><strong>{String(index + 1).padStart(2, "0")}</strong><span>{shot.startTimeMs === null ? "Auto" : `${(shot.startTimeMs / 1000).toFixed(1)}s`}</span></button>)}</div></div><div className="h3-shot-list">{directorDraft.shots.map((shot, index) => shot.shotId === activeShotId && <article className="h3-shot-card" data-shot-id={shot.shotId} aria-label={`Shot ${index + 1}`} key={shot.shotId}><header><div><span className="shot-number">Shot {index + 1}</span><label className="shot-start-control" title={displayTime(shot.startTimeMs,index)}>開始{index === 0 ? <input aria-label="Shot 1 start time" value="0.0 s" readOnly /> : <div className="shot-time-input"><input aria-label={`Shot ${index + 1} start time`} type="number" min="0" step="0.001" value={shot.startTimeMs === null ? "" : shot.startTimeMs / 1000} placeholder="Auto" onChange={(event) => updateShot(shot.shotId, (current) => ({ ...current, startTimeMs: event.target.value === "" ? null : Math.max(0, Number(event.target.value) * 1000) }))} /><button type="button" className="text-button tiny" onClick={() => updateShot(shot.shotId, (current) => ({ ...current, startTimeMs: null }))}>Auto</button></div>}</label></div><div className="shot-card-actions"><button className="icon-button" type="button" aria-label={`Move Shot ${index + 1} up`} disabled={index === 0} onClick={() => updateDirectorDraft((draft) => { if (index === 0) return draft; const shots = [...draft.shots]; [shots[index - 1], shots[index]] = [shots[index], shots[index - 1]]; return { ...draft, shots }; })}>↑</button><button className="icon-button" type="button" aria-label={`Move Shot ${index + 1} down`} disabled={index === directorDraft.shots.length - 1} onClick={() => updateDirectorDraft((draft) => { if (index >= draft.shots.length - 1) return draft; const shots = [...draft.shots]; [shots[index], shots[index + 1]] = [shots[index + 1], shots[index]]; return { ...draft, shots }; })}>↓</button><button className="icon-button danger" type="button" aria-label={`Delete Shot ${index + 1}`} disabled={index === 0} onClick={() => updateDirectorDraft((draft) => ({ ...draft, shots: draft.shots.filter((item) => item.shotId !== shot.shotId) }))}>×</button></div></header><div className="shot-card-grid"><label>Scene / Action<textarea aria-label={`Shot ${index + 1} scene`} value={shot.descriptionJa} onChange={(event) => updateShot(shot.shotId, (current) => ({ ...current, descriptionJa: event.target.value }))} /></label><label>Camera<select aria-label={`Shot ${index + 1} camera preset`} value={shot.camera.preset} onChange={(event) => updateShot(shot.shotId, (current) => ({ ...current, camera: { ...current.camera, preset: event.target.value } }))}><option>Static</option><option>Zoom In</option><option>Zoom Out</option><option>Push In</option><option>Pull Out</option><option>Pan Left</option><option>Pan Right</option><option>Truck Left</option><option>Truck Right</option><option>Tilt Up</option><option>Tilt Down</option><option>Pedestal Up</option><option>Pedestal Down</option><option>Arc</option><option>Tracking</option><option>Shake</option><option>POV</option><option>Roll</option><option>Custom</option></select>{(shot.camera.preset === "Custom" || shot.camera.freeform) && <input aria-label={`Shot ${index + 1} camera freeform`} placeholder="自由記述: ゆっくり…" value={shot.camera.freeform} onChange={(event) => updateShot(shot.shotId, (current) => ({ ...current, camera: { ...current.camera, freeform: event.target.value } }))} />}</label><label>Transition<select aria-label={`Shot ${index + 1} transition`} value={shot.transition} onChange={(event) => updateShot(shot.shotId, (current) => ({ ...current, transition: event.target.value }))}><option>Cut</option><option>Fade</option><option>Match cut</option><option>Continuous</option><option>Custom</option></select></label></div><details className="h3-dialogue-block"><summary>Dialogue / Voiceover</summary><div className="h3-subsection-heading"><strong>Dialogue</strong><button type="button" className="text-button tiny" onClick={() => addDialogue(shot.shotId)}>+ Dialogue</button></div>{shot.dialogues.length === 0 && <p className="llm-muted">このShotの台詞はありません。</p>}{shot.dialogues.map((dialogue) => <div className="h3-dialogue-row" data-dialogue-id={dialogue.dialogueId} key={dialogue.dialogueId}><input aria-label="Speaker" value={directorDraft.speakerRegistry[dialogue.speakerStableId] || dialogue.speakerStableId} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, speakerRegistry: { ...draft.speakerRegistry, [dialogue.speakerStableId]: event.target.value } }))} /><select aria-label="Dialogue language" value={dialogue.language} onChange={(event) => updateDialogue(shot.shotId, dialogue.dialogueId, (current) => ({ ...current, language: event.target.value as H3DialogueDraft["language"] }))}><option value="ja">日本語</option><option value="en">English</option><option value="other">Other</option></select><input aria-label="Exact dialogue" value={dialogue.exactText} placeholder="Exact text（翻訳しない）" onChange={(event) => updateDialogue(shot.shotId, dialogue.dialogueId, (current) => ({ ...current, exactText: event.target.value }))} /><label className="dialogue-check"><input type="checkbox" aria-label="Voiceover" checked={dialogue.voiceover} onChange={(event) => updateDialogue(shot.shotId, dialogue.dialogueId, (current) => ({ ...current, voiceover: event.target.checked }))} />Voiceover</label><button type="button" className="icon-button danger" aria-label="Delete dialogue" onClick={() => updateShot(shot.shotId, (current) => ({ ...current, dialogues: current.dialogues.filter((row) => row.dialogueId !== dialogue.dialogueId) }))}>×</button></div>)}</details></article>)}</div><button type="button" className="add-shot-button" onClick={addShot}>+ Shotを追加</button></div>}
          </section>
          {isCharacterSwap && <section className="h3-bindings panel-card h3-character-swap-panel" aria-label="Character Swap inputs"><div className="llm-card-heading"><div><p className="eyebrow">H3 SINGLE / CHARACTER SWAP</p><h2>Character Swap</h2></div><span className="status-badge ready">Ref2VA</span></div><div className="h3-character-swap-grid"><label>Source Video<select className="studio-select" aria-label="Character Swap Source Video" value={characterSwapVideo?.sourceId ?? "asset_unavailable"} onChange={(event) => { const selected = videoAssetOptions.find((item) => item.id === event.target.value); setBindings((current) => current.map((binding) => binding.label === "<Video 1>" ? { ...binding, sourceId: event.target.value, sourceChecksum: assetChecksum(selected?.asset) } : binding)); }}><option value="asset_unavailable">Select source video</option>{videoAssetOptions.map((item) => <option key={item.id} value={item.id}>{item.asset.label || "Source video"}</option>)}</select><small>&lt;Video 1&gt; · camera / background / motion / timing source</small></label><label>Replacement Character<select className="studio-select" aria-label="Character Swap Replacement Character" value={characterSwapPicture?.sourceId ?? "asset_unavailable"} onChange={(event) => { const selected = frameAssetOptions.find((item) => item.id === event.target.value); setBindings((current) => current.map((binding) => binding.label === "<Picture 1>" ? { ...binding, sourceId: event.target.value, sourceChecksum: assetChecksum(selected?.asset) } : binding)); }}><option value="asset_unavailable">Select character image</option>{frameAssetOptions.map((item) => <option key={item.id} value={item.id}>{item.asset.label || "Character image"}</option>)}</select><small>&lt;Picture 1&gt; · image or character sheet</small></label><label>Character Swap LoRA<span className="h3-mode-static">{characterSwapLoraLabel}</span><small>Required preset · no trigger word</small></label><label>LoRA strength<input aria-label="Character Swap LoRA strength" type="number" min={0} max={2} step={0.01} value={workflowControls.adapter_strength ?? characterSwapPreset?.defaultStrength ?? 1} disabled={Boolean(plan)} onChange={(event) => updateWorkflowControl("adapter_strength", Number(event.target.value))} /></label><label>Duration (seconds)<input aria-label="Character Swap duration" type="number" min={0.5} max={30} step={0.5} value={workflowControls.duration_seconds ?? directorDraft.durationMs / 1000} disabled={Boolean(plan)} onChange={(event) => updateVideoDurationSeconds(Number(event.target.value || 0))} /><small>4〜5秒推奨。長尺はcomposition / timing driftが増えやすいです。</small></label><div className="h3-character-swap-note"><strong>Source audio</strong><span>元動画の音声をそのまま維持することは保証されません。H3側の音声生成契約を使用します。</span></div></div><div className="video-primary-reference-summary"><span>Assets</span><strong>{[characterSwapVideo, characterSwapPicture].filter(Boolean).length}/2 selected</strong><button type="button" className="text-button" onClick={onOpenLibrary}>Choose from Library →</button></div></section>}
          <details hidden={isCharacterSwap} open className="h3-bindings panel-card h3-reference-panel"><summary>References <span>参照素材</span></summary><div className="h3-reference-types" role="group" aria-label="Reference media filter">{(["picture", "video", "audio"] as const).map(media => <button key={media} type="button" aria-pressed={referenceMedia === media} onClick={() => setReferenceMedia(media)}>{media === "picture" ? "Image" : media === "video" ? "Video" : "Audio"}</button>)}<button type="button" className="icon-button" aria-label="Choose from Library →" title="Libraryから追加" onClick={onOpenLibrary}><StudioIcon name="assets" /></button>{kind === "reference" && <button className="icon-button add-reference-button" aria-label="Add reference" title="参照を追加" type="button" onClick={() => { setReferenceMedia("picture"); const nextLabel = nextReferenceLabel(bindings, "picture"); const selected = assetOptions.find((item) => item.mediaType === "picture") ?? assetOptions[0]; setBindings((current) => [...current, { sourceType: "asset", sourceId: selected?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(selected?.asset), mediaType: "picture", label: nextLabel, role: "reference" }]); updateDirectorDraft((draft) => ({ ...draft, references: [...draft.references, { referenceId: stableDraftId("ref"), assetId: selected?.id, mediaType: "picture", label: nextLabel, role: "appearance", description: "", use: "appearance", ignore: "" }] })); }}><StudioIcon name="new" /></button>}</div>{kind === "base" ? <div className="h3-binding-grid">{mode === "T2VA" ? <p className="llm-muted">T2VA uses text only. I2VA / FL2VA / L2VA show only the frame anchors they need.</p> : bindings.map((binding) => <label key={binding.role}>{binding.role === "first_frame" ? t("h3.firstFrame", "First Frame") : t("h3.lastFrame", "Last Frame")}<select aria-label={`${binding.role === "first_frame" ? "First" : "Last"} frame asset`} value={binding.sourceId} onChange={(event) => setBindings((current) => current.map((item) => { if (item.role !== binding.role) return item; const selected = frameAssetOptions.find((asset) => asset.id === event.target.value); return { ...item, sourceId: event.target.value, sourceChecksum: assetChecksum(selected?.asset), mediaType: "picture" }; }))}><option value="asset_unavailable">Select an asset</option>{frameAssetOptions.map((item, index) => <option key={item.id} value={item.id}>{item.asset.label || `Frame ${index + 1}`}</option>)}</select><small className="frame-anchor-label">{binding.label} · Frame Anchor</small></label>)}</div> : <div className="h3-reference-cards">{bindings.filter((binding) => binding.role === "reference" || binding.role === "audio").map((binding, index) => <details className="h3-reference-card" key={binding.label} hidden={binding.mediaType !== referenceMedia}><summary className="reference-card-head"><H3ReferenceThumbnail asset={referenceAssets.find(asset => asset.assetId === binding.sourceId)} load={loadAssetMedia} /><strong>{assetOptions.find(asset => asset.id === binding.sourceId)?.asset.label ?? binding.label}<small>{binding.mediaType} · {binding.label}</small></strong><button className="icon-button danger" type="button" aria-label={`Delete ${binding.label}`} onClick={(event) => { event.preventDefault(); setBindings((current) => current.filter((item) => item !== binding)); updateDirectorDraft((draft) => ({ ...draft, references: draft.references.filter((item) => item.label !== binding.label) })); }}>×</button></summary><div className="h3-reference-editor"><label>{t("h3.asset", "Asset")}<select aria-label={`${binding.role === "audio" ? "Audio" : "Reference"} asset ${index + 1}`} value={binding.sourceId} onChange={(event) => { const sourceId = event.target.value; setBindings((current) => current.map((item) => { if (item !== binding) return item; const selected = assetOptions.find((asset) => asset.id === sourceId); return { ...item, sourceId, sourceChecksum: assetChecksum(selected?.asset) }; })); updateDirectorDraft((draft) => ({ ...draft, references: draft.references.map((item) => item.label === binding.label ? { ...item, assetId: sourceId } : item) })); }}><option value="asset_unavailable">Select an asset</option>{assetOptions.filter((item) => item.mediaType === binding.mediaType || item.id === binding.sourceId).map((item) => <option key={item.id} value={item.id}>{item.asset.label}</option>)}</select></label><label>{t("h3.mediaLabel", "Media / H3 label")}<select aria-label={`Reference media role ${index + 1}`} value={binding.mediaType} onChange={(event) => { const mediaType = event.target.value as H3AssetBinding["mediaType"]; setReferenceMedia(mediaType); const nextLabel = nextReferenceLabel(bindings.filter((item) => item !== binding), mediaType); const compatible = assetOptions.find((asset) => asset.mediaType === mediaType); setBindings((current) => current.map((item) => item !== binding ? item : { ...item, sourceId: compatible?.id ?? "asset_unavailable", sourceChecksum: assetChecksum(compatible?.asset), mediaType, role: mediaType === "audio" ? "audio" : "reference", label: nextLabel })); updateDirectorDraft((draft) => ({ ...draft, references: draft.references.map((item) => item.label === binding.label ? { ...item, assetId: compatible?.id, mediaType, label: nextLabel, role: mediaType === "audio" ? "audio" : "appearance" } : item) })); }}><option value="picture">Picture</option><option value="video">Video</option><option value="audio">Audio</option></select></label><label>{t("h3.roleUse", "Role / use")}<input aria-label={`Reference ${index + 1} role`} value={directorDraft.references.find(item => item.label === binding.label)?.role ?? "appearance"} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, references: draft.references.map((item) => item.label === binding.label ? { ...item, role: event.target.value as H3ReferenceDraft["role"], use: event.target.value } : item) }))} /></label><label>{t("h3.description", "Description")}<textarea aria-label={`Reference ${index + 1} description`} value={directorDraft.references.find(item => item.label === binding.label)?.description ?? ""} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, references: draft.references.map((item) => item.label === binding.label ? { ...item, description: event.target.value } : item) }))} /></label><label>{t("h3.ignore", "Ignore")}<textarea aria-label={`Reference ${index + 1} ignore`} value={directorDraft.references.find(item => item.label === binding.label)?.ignore ?? ""} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, references: draft.references.map((item) => item.label === binding.label ? { ...item, ignore: event.target.value } : item) }))} /></label></div></details>)}</div>}</details>
<details open className="h3-settings-accordion"><summary>Basic Settings <span>基本設定</span></summary>            <div className="h3-production-settings"><label>{t("h3.duration", "Duration")}<input className="studio-number-input" aria-label="Video duration" type="number" min="0.5" max="30" step="0.5" value={directorDraft.durationMs / 1000} disabled={busy} onChange={(event) => updateVideoDurationSeconds(Number(event.target.value || 0))} /><small>{t("h3.seconds", "seconds")}</small></label><label>{t("h3.style", "Style")}<select className="studio-select" aria-label="Video style" value={directorDraft.style} onChange={(event) => handleStyleChange(event.target.value as H3Style)}><option value="auto">Auto</option>{kind === "base" && <option value="motion_graphics">Motion graphics</option>}<option value="cinematic">Cinematic</option><option value="live_action">Live action</option><option value="2d_animation">2D animation</option><option value="3d_cg">3D CG</option><option value="claymation">Claymation</option><option value="watercolor">Watercolor</option><option value="vintage_film">Vintage film</option><option value="custom">Custom</option></select></label>{directorDraft.style === "motion_graphics" && kind === "base" && <p className="form-hint">短いテーマから、タイポ・図形・カット・SE/BGMまでH3向けに展開します。</p>}{directorDraft.style === "custom" && <label>{t("h3.customStyle", "Custom style")}<input aria-label="Custom video style" value={directorDraft.customStyle} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, customStyle: event.target.value }))} /></label>}<label className="h3-upscale-setting"><input className="h3-upscale-checkbox" style={{ width: "auto" }} type="checkbox" aria-label="H3 latent upscale" checked={workflowControls.h3_upscale?.enabled === true} disabled={busy || activeJob || !h3UpscaleSupported} onChange={(event) => updateH3UpscaleEnabled(event.target.checked)} /><span>H3 Upscale<small>{t("h3.upscaleAfterGenerationCopy", "Re-sample the H3 latent at 2× before video decode.")}</small>{!h3UpscaleSupported && <small>{t("h3.upscaleUnavailable", "This execution environment does not support upscale.")}</small>}</span></label><button className="compact-provider" type="button" onClick={() => setAdvancedOpen(true)} aria-label="Open generation settings">AI: {selectedModel?.modelLabel ?? "Local H3 Planner"} ▾</button></div></details>
<details className="h3-sound-accordion"><summary>Sound &amp; Text <span>音・テキスト</span></summary>            <div className="h3-metadata-grid"><label>On-screen text <small>exact text</small><input aria-label="On-screen text" value={directorDraft.onScreenTexts[0] ?? ""} placeholder="画面内文字（そのまま保持）" onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, onScreenTexts: [event.target.value] }))} /></label><label>Ambience<select aria-label="Ambience mode" value={directorDraft.ambience.mode} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, ambience: { ...draft.ambience, mode: event.target.value as H3SoundMode, value: event.target.value === "none" ? "" : draft.ambience.value } }))}><option value="auto">Auto</option><option value="custom">Custom</option><option value="none">None</option></select>{directorDraft.ambience.mode === "custom" && <input aria-label="Custom ambience" value={directorDraft.ambience.value} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, ambience: { ...draft.ambience, value: event.target.value } }))} />}</label><label>{t("h3.music", "Non-diegetic music")}<select aria-label="BGM mode" value={directorDraft.nonDiegeticMusic.mode} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, nonDiegeticMusic: { ...draft.nonDiegeticMusic, mode: event.target.value as H3SoundMode, value: event.target.value === "none" ? "" : draft.nonDiegeticMusic.value } }))}><option value="auto">Auto</option><option value="custom">Custom</option><option value="none">None</option></select>{directorDraft.nonDiegeticMusic.mode === "custom" && <input aria-label="Custom BGM" value={directorDraft.nonDiegeticMusic.value} onChange={(event) => updateDirectorDraft((draft) => ({ ...draft, nonDiegeticMusic: { ...draft.nonDiegeticMusic, value: event.target.value } }))} />}</label></div></details>
          {providerId === "llp_codex_cli" && <p className="llm-muted">計画を生成すると、指示と参照の情報をCodexへ送信します。</p>}
          <details className="h3-advanced panel-card" open={advancedOpen} onToggle={(event) => setAdvancedOpen((event.currentTarget as HTMLDetailsElement).open)}><summary>{t("h3.advancedSummary", "Advanced H3 structure / generation settings")} <small>{t("h3.advancedCopy", "Provider · model · guide · workflow · typed plan")}</small></summary>
            <div className="h3-input-mode">{kind === "base" ? <label>{t("h3.mode", "Mode")}<select className="studio-select" aria-label="H3 Base mode" value={mode} onChange={(event) => handleModeChange(event.target.value as H3Mode)}>{modes.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}</select><small>{modes.find((item) => item.value === mode)?.hint}</small></label> : <label>{t("h3.mode", "Mode")}<span className="h3-mode-static">RF2VA · Reference</span><small>Picture / Video / Audio references</small></label>}</div><div className="h3-controls"><label>Provider<select className="studio-select" aria-label="H3 provider" value={providerId} disabled={isCharacterSwap} onChange={(event) => { setProviderId(event.target.value); if (isCharacterSwap) return; resetRuntimeControls(); clearGenerated("Provider changed; draft preserved"); }}><option value="" disabled>Select a provider</option>{providerOptions.map((item) => <option key={item.providerId} value={item.providerId} disabled={!item.enabled}>{item.providerLabel}{item.verification === "fake" ? " - simulation only" : item.enabled ? "" : " - unavailable"}</option>)}</select></label><label>Model<select className="studio-select" aria-label="H3 model" value={modelId} disabled={isCharacterSwap} onChange={(event) => { setModelId(event.target.value); if (isCharacterSwap) return; resetRuntimeControls(); clearGenerated("Model changed; draft preserved"); }}><option value="" disabled>Select a model</option>{modelOptions.filter((item) => item.providerId === providerId).map((item) => <option key={item.modelId} value={item.modelId} disabled={!item.enabled}>{item.modelLabel}{item.verification === "fake" ? " - simulation only" : item.enabled ? "" : " - unavailable"}</option>)}</select></label><div className="h3-version-stack"><span>Guide revision</span><strong>{selectedGuide ? `${selectedGuide.source} - v${selectedGuide.version}` : "Loading official guide..."}</strong><small>{guideHash}</small><span>Few-shot / output format</span><strong>{plan?.fewShotLabel ?? "Server-pinned H3 examples"}</strong><small>{plan?.fewShotChecksum?.slice(0, 12) ?? "hash pending"} - {plan?.outputFormatLabel ?? "plain-text output"}</small></div></div>
            <div className="h3-workflow-controls" aria-label="H3 workflow controls"><div className="llm-field-heading"><span>{t("h3.advancedControls", "Advanced render controls")}</span><small>{t("h3.registryControls", "Only registry-supported controls are editable.")}</small></div>{(["variation", "strength", "denoise", "seed", "reference_strength"] as const).map((key) => <label key={key}>{key.replace(/_/g, " ")}<input aria-label={`H3 ${key.replace(/_/g, " ")}`} type="number" step={key === "seed" ? 1 : 0.01} value={workflowControls[key] ?? ""} disabled={Boolean(plan) || !controlSupported(controlRegistry, key)} placeholder={controlSupported(controlRegistry, key) ? t("h3.notSet", "Not set") : t("h3.unavailable", "Unavailable")} onChange={(event) => updateWorkflowControl(key, event.target.value === "" ? null : Number(event.target.value))} /></label>)}<label>{t("h3.pipelinePreset", "Pipeline preset")}<select aria-label="H3 pipeline preset" value={pipelinePresetSelectValue} disabled={Boolean(plan) || isCharacterSwap || !controlSupported(controlRegistry, "pipeline_preset") || !pipelinePresetOptions.length} onChange={(event) => updateWorkflowControl("pipeline_preset_id", event.target.value || null)}><option aria-label="Server default" value="">{t("h3.serverDefault", "Server default")}</option>{pipelinePresetOptions.map((id) => <option key={id} value={id}>{t("h3.presetOption", "Preset option")}</option>)}</select></label><label>{t("h3.generationModel", "Generation model")}<select aria-label="H3 generation model" value={workflowControls.generation_model_id ?? ""} disabled={Boolean(plan) || isCharacterSwap || !controlSupported(controlRegistry, "model") || !controlRegistry?.modelIds.length} onChange={(event) => updateWorkflowControl("generation_model_id", event.target.value || null)}><option aria-label="Workflow default" value="">{t("h3.workflowDefault", "Workflow default")}</option>{(controlRegistry?.modelOptions ?? controlRegistry?.modelIds.map((id) => ({ id, label: id })) ?? []).map((option) => <option key={option.id} value={option.id}>{option.label}</option>)}</select></label><label>{t("h3.lora", "LoRA")}<select aria-label="H3 LoRA" value={workflowControls.adapter_id ?? ""} disabled={Boolean(plan) || isCharacterSwap || !controlSupported(controlRegistry, "adapter") || !controlRegistry?.adapterIds.length} onChange={(event) => updateAdapterId(event.target.value || null)}><option value="">{t("h3.none", "None")}</option>{(controlRegistry?.adapterOptions ?? controlRegistry?.adapterIds.map((id) => ({ id, label: id })) ?? []).map((option) => <option key={option.id} value={option.id}>{option.label}</option>)}</select></label>{controlRegistry?.adapterCandidates?.map((item) => <small key={item.adapterId} className="form-hint">{displayAdapterFileName(item.label)}: {item.availability === "available" ? t("h3.adapterUnverified", "Variant compatibility unverified; select explicitly to test") : t("h3.adapterMissing", "Model file is missing from the H3 inventory")}. {t("h3.adapterAppDefault", "Strength 1.0 is the application default; publisher recommendation is unknown")}</small>)}<label>{t("h3.loraStrength", "LoRA strength")}<input aria-label="H3 LoRA strength" type="number" step={0.01} min={0} max={2} value={workflowControls.adapter_id ? workflowControls.adapter_strength ?? "" : ""} disabled={Boolean(plan) || isCharacterSwap || !controlSupported(controlRegistry, "adapter") || !workflowControls.adapter_id} placeholder={workflowControls.adapter_id ? t("h3.defaultStrength", "Default 1.0") : testCompatibility ? "Select a LoRA first" : t("h3.selectLora", "Select a LoRA first")} onChange={(event) => updateWorkflowControl("adapter_strength", event.target.value === "" ? null : Number(event.target.value))} /></label>{controlSupported(controlRegistry, "stage_settings") && (controlRegistry?.stageControls.length ?? 0) > 0 && <div className="h3-stage-controls" aria-label="H3 stage settings"><strong>{t("h3.stageSettings", "Stage settings")}</strong>{controlRegistry!.stageControls.map((stageControl) => { const setting = workflowControls.stage_settings.find((item) => item.stage === stageControl.stage); return <fieldset key={stageControl.stage} disabled={Boolean(plan)}><legend>{stageLabel(stageControl.stage)}</legend><label><input type="checkbox" aria-label={`${stageLabel(stageControl.stage)} enabled`} checked={setting?.enabled ?? true} disabled={Boolean(plan) || !stageControl.supportedControls.includes("enabled")} onChange={(event) => updateStageSetting(stageControl.stage, { enabled: event.target.checked })} /> {t("h3.enabled", "Enabled")}</label><label>{t("h3.strength", "Strength")}<input type="number" step="0.01" aria-label={`${stageLabel(stageControl.stage)} strength`} value={setting?.strength ?? ""} disabled={Boolean(plan) || !stageControl.supportedControls.includes("strength")} onChange={(event) => updateStageSetting(stageControl.stage, { strength: event.target.value === "" ? null : Number(event.target.value) })} /></label><label>{t("h3.denoise", "Denoise")}<input type="number" step="0.01" aria-label={`${stageLabel(stageControl.stage)} denoise`} value={setting?.denoise ?? ""} disabled={Boolean(plan) || !stageControl.supportedControls.includes("denoise")} onChange={(event) => updateStageSetting(stageControl.stage, { denoise: event.target.value === "" ? null : Number(event.target.value) })} /></label><label>{t("h3.generationModel", "Generation model")}<select aria-label={`${stageLabel(stageControl.stage)} generation model`} value={setting?.generation_model_id ?? ""} disabled={Boolean(plan) || !stageControl.supportedControls.includes("model") || !stageControl.modelIds.length} onChange={(event) => updateStageSetting(stageControl.stage, { generation_model_id: event.target.value || null })}><option aria-label="Server default" value="">{t("h3.serverDefault", "Server default")}</option>{stageControl.modelIds.map((id) => <option key={id} value={id}>{t("h3.modelOption", "Model option")}</option>)}</select></label><label>{t("h3.adapter", "Adapter")}<select aria-label={`${stageLabel(stageControl.stage)} adapter`} value={setting?.adapter_id ?? ""} disabled={Boolean(plan) || !stageControl.supportedControls.includes("adapter") || !stageControl.adapterIds.length} onChange={(event) => updateStageSetting(stageControl.stage, { adapter_id: event.target.value || null })}><option value="">{t("h3.noAdapter", "No adapter")}</option>{stageControl.adapterIds.map((id) => <option key={id} value={id}>{adapterLabel(controlRegistry, id)}</option>)}</select></label></fieldset>; })}</div>}<small className="form-hint">{controlRegistry ? `${controlRegistry.supportedControls.length} ${t("h3.verifiedControls", "verified controls available")}` : t("h3.waitingRegistry", "Waiting for verified H3 control registry")}</small></div>
<details className="h3-inspector-details"><summary>{t("h3.technicalDetails", "Advanced / Technical details")}</summary><dl><dt>{t("h3.provider", "Provider")}</dt><dd>{selectedModel?.providerLabel ?? t("h3.unavailable", "Unavailable")}</dd><dt>{t("h3.model", "Model")}</dt><dd>{selectedModel?.modelLabel ?? t("h3.unavailable", "Unavailable")}</dd><dt>{t("h3.guide", "Guide")}</dt><dd>{selectedGuide ? `v${selectedGuide.version} - ${guideHash}` : t("h3.unavailable", "Unavailable")}</dd><dt>{t("h3.workflow", "Workflow")}</dt><dd>{workflowSelectorId ? <>{t("h3.verifiedSelector", "Verified selector")}<span className="sr-only">Verified selector</span></> : <>{t("h3.unavailableVerified", "Unavailable until verified")}<span className="sr-only">Unavailable until verified</span></>}</dd><dt>{t("h3.repairAttempts", "Repair attempts")}</dt><dd>0 / 3</dd><dt>{t("h3.runBoundary", "Run boundary")}</dt><dd>{t("h3.noRunBeforeConfirm", "No Run before confirmation")}</dd></dl></details>            {guideError && <p className="h3-alert" role="alert">{guideError}</p>}{plan && planContent && <div className="h3-plan-editor"><div className="llm-card-heading"><div><p className="eyebrow">{t("h3.advancedStructure", "ADVANCED H3 STRUCTURE")}</p><h2>{h3Label(kind)} {t("h3.planEditor", "plan editor")}</h2></div><span className={validation?.valid ? "status-badge ready" : "status-badge quiet"}>{t(planStatusLabel(plan.status))}</span></div><div className="h3-plan-split"><div className="h3-structured-editor"><div className="llm-field-heading"><span>{t("h3.typedFields", "Typed fields")} - {kind === "base" ? mode : t("h3.sixSections", "six official sections")}</span><button className="text-button" aria-label={editing ? "Done editing" : "Edit"} onClick={() => setEditing((current) => !current)} disabled={activeJob}>{editing ? t("h3.doneEditing", "Done editing") : t("h3.edit", "Edit")}</button></div>{planContent.kind === "h3_base" ? <><label>{t("h3.integratedDescription", "Integrated multimodal description")}<textarea className="studio-textarea" aria-label="H3 integrated multimodal description" value={planContent.integrated_multimodal_description} readOnly={!editing} onChange={(event) => updateBaseField("integrated_multimodal_description", event.target.value)} /></label><label>{t("h3.alignmentInstruction", "Alignment instruction")}<textarea className="studio-textarea" aria-label="H3 alignment instruction" value={planContent.alignment_instruction ?? ""} readOnly={!editing || mode === "T2VA"} onChange={(event) => updateBaseField("alignment_instruction", event.target.value || null)} /></label><label>{t("h3.soundscape", "Overall soundscape")}<textarea className="studio-textarea" aria-label="H3 overall soundscape" value={planContent.overall_soundscape} readOnly={!editing} onChange={(event) => updateBaseField("overall_soundscape", event.target.value)} /></label><label>{t("h3.music", "Non-diegetic music")}<textarea aria-label="H3 non-diegetic music" value={planContent.non_diegetic_music} readOnly={!editing} onChange={(event) => updateBaseField("non_diegetic_music", event.target.value)} /></label></> : <><div className="h3-subject-list"><strong>{t("h3.subjects", "Subjects")}<span className="sr-only">Subjects</span></strong>{planContent.subject_definitions.map((subject, index) => <label key={subject.label}><span>{subject.label}</span><textarea aria-label={`${subject.label} description`} value={subject.description} readOnly={!editing} onChange={(event) => updateContent((content) => content.kind === "h3_reference" ? { ...content, subject_definitions: content.subject_definitions.map((item, itemIndex) => itemIndex === index ? { ...item, description: event.target.value } : item) } : content)} /></label>)}</div>{localizedReferenceSections.map(([field, label, hint]) => <label key={field}><span>{label}<span className="sr-only">{legacyReferenceLabels[field]}</span><small>{hint}</small></span><textarea aria-label={`H3 ${label}`} value={planContent[field]} readOnly={!editing} onChange={(event) => updateReferenceField(field, event.target.value)} /></label>)}</>}</div></div><div className="h3-validation-actions"><button className="secondary-button" aria-label="Preview" onClick={() => void createPreview()} disabled={busy || activeJob}>{t("h3.preview", "Preview")}</button><button className="secondary-button" aria-label="Validate" onClick={() => void validate()} disabled={!preview || busy || activeJob}>{t("h3.validate", "Validate")}</button><button className="primary-button" aria-label="Apply immutable revision" onClick={() => void applyImmutableRevision()} disabled={!validation?.valid || busy || activeJob}>{t("h3.applyImmutable", "Apply immutable revision")}</button></div><button className="secondary-button" aria-label="Save manual H3 video revision" onClick={() => void applyImmutableRevision()} disabled={!validation?.valid || busy || activeJob}>{t("h3.saveManualRevision", "Save manual H3 video revision")}</button>{validation && <div className={validation.valid ? "h3-validation valid" : "h3-validation invalid"} role={validation.valid ? "status" : "alert"}><strong>{validation.valid ? t("h3.validationPassed", "Validation passed") : t("h3.validationFailed", "Validation failed")}<span className="sr-only">{validation.valid ? "Validation passed" : "Validation failed"}</span></strong>{validation.errors.map((issue) => <p key={`${issue.code}-${issue.field}`}>{t("h3.error", "Error")} - {issue.field}: {issue.message}</p>)}{validation.warnings.map((issue) => <p key={`${issue.code}-${issue.field}`}>{t("h3.warning", "Warning")} - {issue.field}: {issue.message}</p>)}<small>{validation.validatorVersion}</small></div>}</div>}</details>
            {application?.status === "confirmed" && application.runId && <section className="h3-output-actions panel-card" aria-label="H3 output actions"><div className="llm-card-heading"><div><p className="eyebrow">{t("h3.outputActions", "OUTPUT ACTIONS")}</p><h2>{t("h3.videoLineage", "Video lineage")}</h2></div></div><div className="h3-workflow-actions">{!isCharacterSwap && <><button className="secondary-button" aria-label="Extend" onClick={() => void extendFromOutput(false)} disabled={busy}>{t("h3.extend", "Extend")}</button><button className="secondary-button" aria-label="Use as reference" onClick={() => void extendFromOutput(true)} disabled={busy}>{t("h3.useReference", "Use as reference")}</button></>}<button className="secondary-button" aria-label="Rerun revision" onClick={() => void reuse(revision!)} disabled={busy || !revision}>{t("h3.rerunRevision", "Rerun revision")}</button></div>{isCharacterSwap && <p className="form-hint">Character Swap output cannot be extended or used as a reference.</p>}{continuationChain.length > 0 && <ol className="h3-continuation-timeline" aria-label="Continuation timeline">{continuationChain.map((item) => <li key={item.runId}><strong>{item.label === "original" ? t("h3.original", "Original") : `${t("h3.continuation", "Continuation")} ${item.continuationIndex}`}</strong><span>{item.status ?? t("h3.recorded", "Recorded")}</span></li>)}</ol>}{!isCharacterSwap && <p className="form-hint">{t("h3.extendCopy", "Extend uses RF2VA with server-owned [video continuation]. Shot Composer is not Chain.")}</p>}</section>}
            {revision && <section className="h3-workflow panel-card"><div className="llm-card-heading"><div><p className="eyebrow">{t("h3.lifecycle", "LIFECYCLE / REVISION / WORKFLOW")}</p><h2>{t("h3.nextAction", "Next action")}</h2></div><span className="status-badge ready">{t("h3.immutableRevision", "Immutable revision · v{revision}").replace("{revision}", String(revision.revision))}<span className="sr-only">Immutable revision - v{revision.revision}</span></span></div><p className="llm-muted">{revision.providerLabel} - {revision.modelLabel} - output hash {revision.outputChecksum.slice(0, 12)}...</p><div className="h3-workflow-actions"><button className="primary-button" aria-label="Prepare verified H3 workflow" onClick={() => void applyWorkflow()} disabled={!workflowSelectorId || busy}>{t("h3.prepareVerified", "Prepare verified H3 workflow")}</button>{application && <button className="secondary-button" aria-label="Confirm H3 workflow" onClick={() => void confirmWorkflow()} disabled={application.status !== "awaiting_confirmation" || busy}>{t("h3.confirmWorkflow", "Confirm H3 workflow")}</button>}</div>{application && <><p className="form-hint">{application.status === "confirmed" ? t("h3.applicationConfirmed", "Application confirmed · queue action recorded") : t("h3.awaitingConfirmation", "Awaiting explicit confirmation · no Run before confirm")}</p>{application.semanticDiff && <div className="h3-diff-grid" aria-label="H3 workflow semantic diff"><div><h3>{t("h3.keep", "Keep")}</h3><ul>{application.semanticDiff.keep.map((item) => <li key={`keep-${item}`}>{item}</li>)}</ul></div><div><h3>{t("h3.change", "Change")}</h3><ul>{application.semanticDiff.change.map((item) => <li key={`change-${item}`}>{item}</li>)}</ul></div></div>}{application.workflowControls?.stage_settings.length > 0 && <div className="h3-application-values"><h3 aria-label="Stage proposal">{t("h3.stageProposal", "Stage proposal")}</h3><dl>{application.workflowControls.stage_settings.map((stage) => <div key={stage.stage}><dt>{stageLabel(stage.stage)}</dt><dd>{stage.enabled ? t("h3.enabled", "Enabled") : t("h3.skipped", "Skipped")} · strength {localizedControlDisplayValue(stage.strength)} · denoise {localizedControlDisplayValue(stage.denoise)}</dd></div>)}</dl></div>}</>}</section>}
            <section className="h3-history panel-card"><div className="llm-card-heading"><div><p className="eyebrow">{t("h3.historyEyebrow", "HISTORY / GALLERY")}</p><h2>{t("h3.immutableRevisions", "Immutable H3 revisions")}</h2></div><button className="text-button" aria-label="Gallery" onClick={() => onOpenGallery(application && revision ? { applicationId: application.id, revisionId: revision.id, runId: application.runId } : history[0] ? { revisionId: history[0].id } : undefined)}>{t("h3.gallery", "Gallery →")}</button></div>{history.length === 0 ? <p className="llm-muted">{t("h3.noRevisions", "Validated revisions will appear here.")}</p> : <div className="revision-list">{history.map((item) => <article key={item.id}><div><strong>{h3Label(item.kind)} {t("h3.revision", "revision")} {item.revision}</strong><small>{item.providerLabel} - {item.modelLabel} - {t("h3.plainText", "plain text")}</small>{item.editInstructionJa && <small>日本語指示: {item.editInstructionJa}</small>}</div><button className="secondary-button tiny" aria-label="Reuse" onClick={() => void reuse(item)} disabled={busy}>{t("h3.reuse", "Reuse")}</button></article>)}</div>}</section>
          </main>
          <aside
            className="h3-result-pane panel-card"
            aria-label="H3 Output"
          >
            <div className="h3-result-header">
              <div><p className="eyebrow">{t("h3.outputEyebrow", "H3 OUTPUT")}</p><h2>{t("h3.output", "成果物")}</h2></div>
              <span className={`status-badge ${validation?.valid ? "ready" : "quiet"}`}>{activeJob ? t("h3.generating", "Generating") : validation?.valid ? t("h3.validated", "Validated") : currentPromptIsStale ? t("h3.promptNeedsUpdate", "Prompt needs update") : plan ? t("h3.promptReady", "Prompt ready") : t("h3.draft", "Draft")}</span>
              <span className="h3-job-status">{localizedJobStatus(statusLabel(job))}<span className="sr-only">{statusLabel(job)}</span></span>
            </div>
            {previewReference && !historyPreview && !stageArtifact?.latestOutput?.assetRoute ? <ReferenceMediaPreview key={previewReference.assetId} asset={previewReference} loadAssetMedia={loadAssetMedia} /> : <MediaStage previewOutput={historyPreview} media="video" artifact={stageArtifact} loadAssetMedia={loadAssetMedia} />}
            <div className="h3-result-tools">
              <button type="button" className="icon-button" aria-label="Fullscreen video preview" title="全画面" onClick={event => { const stage = event.currentTarget.closest(".h3-result-pane")?.querySelector<HTMLElement>(".media-stage,.reference-media-preview"); void stage?.requestFullscreen?.().catch(() => setNotice("全画面表示を開始できませんでした。")); }}><StudioIcon name="fit" /></button>
              <button type="button" className="icon-button" aria-label="Open video Library" title="Library" onClick={onOpenLibrary}><StudioIcon name="assets" /></button>
              <button type="button" className="icon-button" aria-label="Reset draft" title="Reset draft" onClick={resetDirectorDraft}>↶</button>

            <details
              id="h3-mobile-panel-prompt"
              className="h3-prompt-disclosure" onKeyDown={event => { if (event.key === "Escape") { event.currentTarget.open = false; event.currentTarget.querySelector("summary")?.focus(); } }} onToggle={event => setPromptOpen(event.currentTarget.open)}
            >
              <summary title="送信内容を確認 / H3 Prompt"><StudioIcon name="draft" /><span className="sr-only">送信内容を確認 / H3 Prompt</span></summary>
              {promptOpen && plan && <div className="h3-prompt-content">
              <div className="h3-result-tabs" role="tablist" aria-label="Prompt language">
                <button
                  id="h3-result-tab-ja"
                  type="button"
                  role="tab"
                  aria-selected={resultTab === "ja"}
                  aria-controls="h3-result-panel-ja"
                  className={resultTab === "ja" ? "active" : ""}
                  onClick={() => setResultTab("ja")}
                >
                  {t("h3.promptJapanese", "日本語確認")}
                </button>
                <button
                  id="h3-result-tab-en"
                  type="button"
                  role="tab"
                  aria-selected={resultTab === "en"}
                  aria-controls="h3-result-panel-en"
                  className={resultTab === "en" ? "active" : ""}
                  onClick={() => setResultTab("en")}
                >
                  {t("h3.promptEnglish", "English / H3")}
                </button>
              </div>
              <div className="h3-result-prompt">
                {resultTab === "ja" ? (
                  <textarea
                    id="h3-result-panel-ja"
                    aria-label="Japanese H3 prompt"
                    value={promptJa}
                    readOnly
                    rows={13}
                  />
                ) : (
                  <textarea
                    id="h3-result-panel-en"
                    aria-label="English H3 execution prompt"
                    value={editing ? rawOutput : promptEn}
                    readOnly={!editing}
                    onChange={event => updateRawOutput(event.target.value)}
                    rows={17}
                  />
                )}
              </div>
              <div className="h3-prompt-actions">
                <CopyFeedbackButton key={resultTab} text={resultTab === "ja" ? promptJa : promptEn} label={t("h3.copyPrompt", "Copy")} />
                <span className="form-hint">{t("h3.exactPromptNote", "English側はH3へ送るexact prompt")}</span>
              </div>
              {currentPromptIsStale && <div className="h3-validation invalid" role="alert"><strong>{t("h3.promptNeedsUpdate", "Prompt needs update")}</strong><p>{t("h3.draftChanged", "Draftが変更されました。古いPromptを実行する前に更新してください。")}</p></div>}
              </div>}
            </details>        <div className="h3-generation-actions" aria-label="H3 generation actions">
          <ol className="h3-generation-steps" aria-label="動画生成の手順"><li data-active={!plan || currentPromptIsStale}>1 <span>プロンプト</span></li><li data-active={Boolean(plan && application?.status !== "confirmed")}>2 <span>生成</span></li><li data-active={application?.status === "confirmed"}>3 <span>完了</span></li></ol>
                      <div className="h3-composer-actions">{!hidePrimaryGenerate && <button className={plan && !currentPromptIsStale ? "secondary-button" : "primary-button"} title={planningBlockedReason} aria-label={directorDraft.style === "motion_graphics" && kind === "base" ? "Motion Graphicsを設計 · Generate prompt" : plan?.promptPair ? "指示を反映" : "Plan H3"} data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" aria-describedby={planningBlockedReason ? "h3-planning-blocked-reason" : undefined} onClick={() => void (onGenerate ? onGenerate() : startPlan())} disabled={!(isCharacterSwap ? request : effectiveComposerRequest).trim() || !selectedGuide || !selectedModel?.enabled || busy || activeJob || missingRequiredBinding || characterSwapPinsMissing}>{activeJob ? "Prompt生成中…" : currentPromptIsStale ? "変更を反映してPromptを生成" : plan ? "Promptを再生成" : "Promptを生成"} <span aria-hidden="true">→</span></button>}{activeJob && <button className="secondary-button" aria-label="Cancel planning" onClick={() => { if (!job) return; setBusy(true); void apiClient.cancelJob(job.id, { idempotencyKey: createH3OperationToken("cancel") }).then((next) => { setJob(next); setNotice("H3 planning cancelled"); }).catch(() => setNotice("H3 planning could not be cancelled.")).finally(() => setBusy(false)); }} disabled={busy}>{t("h3.cancelPlanning", "Cancel planning")}</button>}</div>{!hidePrimaryGenerate && planningBlockedReason && <p id="h3-planning-blocked-reason" className="form-hint h3-planning-blocked-reason" role="status">{planningBlockedReason}</p>}
          {plan && !currentPromptIsStale && <div className="h3-next-action"><p className="eyebrow">{t("h3.nextAction", "NEXT ACTION")}</p>{activeJob ? <p>{t("h3.generating", "Generating")}<br /><span>{t("h3.checkingFormat", "Checking H3 format")}</span></p> : !plan ? <p>{t("h3.draftReady", "Draft ready")}<br /><span>{t("h3.generateToContinue", "Generate prompt to continue")}</span></p> : !preview ? <button className="primary-button" onClick={() => void createPreview()} disabled={busy || currentPromptIsStale}>生成Promptを確認</button> : !validation ? <button className="primary-button" onClick={() => void validate()} disabled={busy || currentPromptIsStale}>送信内容を検証</button> : !validation.valid ? <button className="primary-button" onClick={() => void validate()} disabled={busy || currentPromptIsStale}>送信内容を再検証</button> : !revision ? <button className="primary-button" onClick={() => void applyImmutableRevision()} disabled={busy || currentPromptIsStale}>確認したPromptを保存</button> : !application ? <button className="primary-button" onClick={() => void applyWorkflow()} disabled={!workflowSelectorId || busy || currentPromptIsStale}>動画生成を準備</button> : application.status === "awaiting_confirmation" ? <button className="primary-button" onClick={() => void confirmWorkflow()} disabled={busy || currentPromptIsStale}>確認して動画生成</button> : <p>{t("h3.applicationConfirmed", "Application confirmed · queue action recorded")}</p>}</div>}
        </div>
            </div>
            {(plan || activeJob || notice) && <section
              id="h3-mobile-panel-output"
              role="tabpanel"
              className="h3-mobile-subpanel h3-mobile-output-panel"
            >
              {validation && <div className={validation.valid ? "h3-validation valid" : "h3-validation invalid"} role={validation.valid ? "status" : "alert"}><strong>{validation.valid ? t("h3.validated", "Validated") : t("h3.checkingFormat", "Checking H3 format")}</strong>{validation.errors.slice(0, 5).map((issue) => <p key={`${issue.code}-${issue.field}`}>{issue.field}: {issue.message}</p>)}{validation.warnings.slice(0, 5).map((issue) => <p key={`warning-${issue.code}-${issue.field}`}>{t("h3.warning", "Warning")}: {issue.message}</p>)}</div>}
              {notice && <p className="h3-alert" role="status">{notice}</p>}
            </section>}
            <H3ShotTimeline draft={directorDraft} selectedShotId={activeShotId} onSelectShot={setSelectedShotId} />
          </aside>
          <WorkbenchShelf assets={referenceAssets.filter(asset => kind === "reference" || asset.mediaType === "picture")} onAssetSelect={assetId => {
            const selected = assetOptions.find(item => item.id === assetId); if (!selected) return; setPreviewReferenceId(assetId); setReferenceMedia(selected.mediaType); if (bindings.some(binding => binding.sourceId === assetId)) return;
            if (kind === "base") { if (mode === "T2VA") handleModeChange("I2VA"); setBindings([{ sourceType: "asset", sourceId: selected.id, sourceChecksum: assetChecksum(selected.asset), mediaType: "picture", label: "<Picture 1>", role: "first_frame" }]); }
            else { const label = nextReferenceLabel(bindings, selected.mediaType); setBindings(current => [...current, { sourceType: "asset", sourceId: selected.id, sourceChecksum: assetChecksum(selected.asset), mediaType: selected.mediaType, label, role: selected.mediaType === "audio" ? "audio" : "reference" }]); updateDirectorDraft(draft => ({ ...draft, references: [...draft.references, { referenceId: stableDraftId("ref"), assetId: selected.id, mediaType: selected.mediaType, label, role: selected.mediaType === "audio" ? "audio" : "appearance", description: "", use: "appearance", ignore: "" }] })); }
          }} outputs={historyOutputs} onPreview={setHistoryPreview} artifacts={historyArtifacts} activeId={stageArtifact?.id} loadAssetMedia={loadAssetMedia} onSelect={onSelectArtifact} onHistory={() => onOpenGallery()} />
        </div>


      </div>;
  };

  return consolidatedPrimary ? renderConsolidatedPrimary() : renderComposer();
}
