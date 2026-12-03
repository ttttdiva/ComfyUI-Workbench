import type { MaterialBinding } from "../materialBindings";
import type { CreationArtifactPin } from "./creationArtifactsClient";
import type { LibraryAsset } from "./coreTypes";
import type { VideoPostProcessSettings } from "./videoPostprocess";
import type { H3LoraPresetClient } from "./h3LoraPresetClient";

/**
 * UI-facing video contracts.  Transport ids and Comfy graph details stay in
 * the adapter; views receive labels, typed roles, and scoped media routes.
 * The generic video assistant deliberately does not reuse the MiniMax H3
 * contract: H3 owns its official Base/Reference format in h3Types.ts.
 */

export type VideoVerification = "verified" | "configured" | "fake" | "unverified" | "blocked";
export type VideoPlanSource = "natural" | "manual";
export type VideoPlanStatus = "draft" | "preview" | "previewed" | "validated" | "applied" | "awaiting_confirmation" | "queued" | "running" | "succeeded" | "failed" | "cancelled" | "quarantined";
export type VideoJobStatus = "draft" | "queued" | "claimed" | "running" | "output_pending" | "succeeded" | "failed" | "cancel_requested" | "cancelled" | "quarantined";
export type VideoMediaKind = "picture" | "video" | "audio";
/**
 * The five common roles are part of the stable contract.  The open string
 * branch lets a server-declared workflow expose an additional semantic role
 * without requiring a browser release (for example `depth_map` or
 * `motion_mask`).
 */
export type VideoBindingRole = "first_frame" | "last_frame" | "reference_picture" | "reference_video" | "reference_audio" | (string & {});

/** Capability-declared attachment role shown by the compact role picker. */
export interface VideoInputRole {
  role: VideoBindingRole;
  label: string;
  media: VideoMediaKind;
  required?: boolean;
  enabled: boolean;
  verification: VideoVerification;
  capability?: string;
}

/**
 * Result accepted from an optional media upload adapter.  Adapters may return
 * their normal LibraryAsset projection or a lightweight object/string id;
 * VideoWorkspace normalises the variants while retaining server MIME,
 * label, and checksum metadata whenever supplied.
 */
export interface VideoAssetUploadResult {
  assetId?: string;
  asset_id?: string;
  label?: string;
  mediaKind?: VideoMediaKind;
  mediaType?: "picture" | "video" | "audio";
  mimeType?: string;
  mime_type?: string;
  checksum?: string;
  contentUrl?: string;
  content_url?: string;
  thumbnailUrl?: string;
  thumbnail_url?: string;
  posterUrl?: string;
  poster_url?: string;
  state?: LibraryAsset["state"];
  width?: number;
  height?: number;
  durationMs?: number;
  duration_ms?: number;
}

export interface VideoCapability {
  key: string;
  /** Stable registry capability name, separate from the opaque row id. */
  name?: string;
  label: string;
  enabled: boolean;
  verification: VideoVerification;
  mode?: string;
  nativeH3?: boolean;
  supportedBindingRoles?: Array<string | { role?: string; media?: string; mediaType?: string; enabled?: boolean; verification?: VideoVerification }>;
  evidence?: string;
  providerId?: string;
  modelId?: string;
  adapterId?: string;
  capabilities?: string[];
  configured?: boolean;
  available?: boolean;
  status?: string;
  requiresExternalEgress?: boolean;
  supportsCostBudget?: boolean;
  defaultMaxCostMicros?: number;
}

export interface VideoWorkflowOption {
  value: string;
  label: string;
  verification: VideoVerification;
  enabled: boolean;
  capability?: string;
  versionLabel?: string;
  workflowVersionId?: string;
  renderProfileId?: string;
}

export interface VideoModelOption {
  value: string;
  label: string;
  provider?: string;
  verification: VideoVerification;
  enabled: boolean;
  configured?: boolean;
  available?: boolean;
  status?: string;
  requiresExternalEgress?: boolean;
  supportsCostBudget?: boolean;
  defaultMaxCostMicros?: number;
}

export interface VideoAdapterOption {
  value: string;
  label: string;
  verification: VideoVerification;
  enabled: boolean;
}

export interface VideoPresetOption {
  value: string;
  label: string;
  verification: VideoVerification;
  enabled: boolean;
  description?: string;
}

export interface VideoStageSetting {
  key: string;
  label: string;
  value: string | number | boolean;
  kind: "text" | "number" | "boolean" | "select";
  options?: Array<{ value: string; label: string }>;
  min?: number;
  max?: number;
  step?: number;
}

export interface VideoCapabilities {
  capabilities: VideoCapability[];
  workflows: VideoWorkflowOption[];
  models: VideoModelOption[];
  adapters: VideoAdapterOption[];
  presets: VideoPresetOption[];
  stages: Array<{ key: string; label: string; settings: VideoStageSetting[] }>;
  /** Optional server-declared attachment roles; static roles remain fallback. */
  inputRoles?: VideoInputRole[];
  /** Distinguishes an explicit empty role declaration from an older response. */
  inputRolesDeclared?: boolean;
  versionRefs?: { system_instruction: { system_instruction_version_id: string; version: number; checksum: string }; few_shot_set: { few_shot_set_version_id: string; version: number; checksum: string }; output_format: { output_format_version_id: string; version: number; checksum: string; purpose: "video_prompt" } };
  refreshedAt: string;
}

export interface VideoVerifiedCanvas {
  width: number;
  height: number;
  frameCount: number;
  fps: number;
  finalWidth: number;
  finalHeight: number;
}

export interface VideoProfile {
  value: string;
  label: string;
  /** Server-owned profile purpose/mode evidence used by Canvas branch pickers. */
  purpose?: string;
  mode?: string;
  nativeH3?: boolean;
  /** Explicit server-issued FeiHou execution capability. */
  feihou?: boolean;
  feihouModel?: "v0.6-int8-convrot-v2" | "v0.6-bf16";
  feihouInlineRefmodAvailable?: boolean;
  feihouSavedRefmodAvailable?: boolean;
  feihouSamplerOptions?: string[];
  feihouSchedulerOptions?: string[];
  /** Server-owned H3 selection metadata; absent means legacy H3. */
  generationMethod?: "h3" | "h3_turbo" | "h3_fast_tail" | "pika_h3_flex" | "unsupported";
  relayHires?: boolean;
  unavailableReason?: string;
  samplingNotice?: string;
  /** Server-issued compatibility group for verified profile variants. */
  variantGroup?: string;
  videoVaeId?: "official" | "seamless_anime" | "unsupported";
  verifiedCanvas?: VideoVerifiedCanvas;
  verifiedCanvasInvalid?: boolean;
  runtimeKind?: string;
  verification: VideoVerification;
  enabled: boolean;
  workflowSelectorId?: string;
  workflowVersionId?: string;
  renderProfileId?: string;
  modelId?: string;
  adapterId?: string;
  presetId?: string;
  /** Typed role/capability evidence from the Video registry. */
  supportedBindingRoles?: Array<string | { role?: string; media?: string; mediaType?: string; enabled?: boolean; verification?: VideoVerification }>;
  /** Server-owned per-profile role contract; local adapters may require only a subset. */
  inputRoles?: VideoInputRole[];
  requiredBindingRoles?: string[];
  capabilityIds?: string[];
  generationModelIds?: string[];
  /** このprofileに属する公開名付きの生成モデル候補。 */
  generationModelOptions?: Array<{ id: string; label: string }>;
  /** native H3の専用resolverが現在利用可能と確認したLoRA。 */
  h3LoraOptions?: Array<{ id: string; label: string }>;
  h3LoraDefaultStrength?: number;
  localVideoAdapterId?: string;
  localLoraOptions?: Array<{ id: string; label: string; stages: Array<"high" | "low" | "model"> }>;
  /** Server-declared sampling controls for local video adapters only. */
  localSamplingControls?: { cfg?: { default: number; values: number[] } };
  widthMultiple?: number;
  heightMultiple?: number;
  frameMultiple?: number;
  frameRemainder?: number;
  h3DenoiseFixed?: 1;
  adapterIds?: string[];
  pipelinePresetIds?: string[];
  supportedCodecs?: string[];
  supportsAudio?: boolean;
  supportsPoster?: boolean;
  /** Verified selector defaults projected by the Video registry. */
  defaults?: Record<string, string | number | boolean>;
  stages: Array<{ key: string; label: string; settings: VideoStageSetting[] }>;
  durationMs?: number;
  fps?: number;
  codec?: string;
  audio?: boolean;
  /** FFmpeg/ffprobeが利用可能なlocal selectorだけtrue。pathやsecretは含めない。 */
  postprocessAvailable?: boolean;
}

export interface VideoAssetBinding {
  role: VideoBindingRole;
  label: string;
  mediaKind: VideoMediaKind;
  mimeType: string;
  /** Opaque id held only by the adapter/submit path; never rendered. */
  assetId?: string;
  /** Canonical source identity; output versions remain distinct from assets. */
  sourceId?: string;
  outputVersionId?: string;
  sourceType?: "asset" | "output_version";
  sourceChecksum?: string;
  /** Same-origin protected media route, when available. */
  contentUrl?: string;
  required?: boolean;
}

export interface VideoSettings {
  /** Turbo のみ使用し、他方式の request には含めない。 */
  turboSteps?: number;
  durationMs: number;
  fps: number;
  codec: string;
  audio: boolean;
  audioCodec?: string;
  sampleRateHz?: number | null;
  channels?: number | null;
  posterEnabled?: boolean;
  posterMode?: "first_frame" | "timestamp" | "source_asset";
  posterTimestampMs?: number | null;
  posterAssetId?: string | null;
  width?: number | null;
  height?: number | null;
  seed: number | null;
  /** Optional local adapter CFG; omitted when the selected profile does not declare it. */
  cfg?: number | null;
  variation: number;
  strength: number;
  denoise: number;
  stageValues: Record<string, string | number | boolean>;
  /** 旧保存JSONでは省略されるoptional後処理設定。 */
  postprocess?: VideoPostProcessSettings;
}

export interface VideoH3LoraSelection {
  adapterId: string;
  strength: number;
}

export interface VideoLocalLoraSelection {
  adapterId: string;
  strength: number;
  stage: "high" | "low" | "model";
}

export interface VideoRecommendationPresetRef {
  presetId: string;
  presetRevision?: number;
  presetRevisionId?: string;
  checksum?: string;
}

export interface VideoRecommendationSwitch {
  settingsEnabled?: boolean | null;
  promptEnabled?: boolean | null;
}

export interface VideoRecommendationSwitches {
  model?: VideoRecommendationSwitch;
  loras?: Record<string, VideoRecommendationSwitch>;
}

export interface VideoSavedRefmodPin { refmodId: string; revision: number; sha256: string; sourceChecksum: string; }
export interface VideoSavedRefmod extends VideoSavedRefmodPin { sourceAssetId: string; label: string; variant: string; }

export interface VideoPlanInput {
  savedRefmod?: VideoSavedRefmodPin;
  h3VideoVae?: "seamless_anime";
  h3Turbo?: boolean;
  feihou?: boolean;
  creationArtifactPin?: CreationArtifactPin;
  /** Server-declared native H3 controls; never grants server-side capability. */
  nativeH3?: boolean;
  source: VideoPlanSource;
  request?: string;
  prompt: string;
  workflow: string;
  workflowVersion?: string;
  renderProfile?: string;
  generationModel?: string;
  model: string;
  adapter?: string;
  h3Lora?: VideoH3LoraSelection | null;
  h3Loras?: VideoH3LoraSelection[] | null;
  localVideoAdapterId?: string;
  localLoras?: VideoLocalLoraSelection[] | null;
  recommendationPresetRefs?: VideoRecommendationPresetRef[];
  recommendationSwitches?: VideoRecommendationSwitches;
  preset?: string;
  profile?: string;
  settings: VideoSettings;
  bindings: VideoAssetBinding[];
  materialBindings?: MaterialBinding[];
  stageSettings?: Array<{ stage: string; enabled: boolean; strength: number | null; denoise: number | null; seed: number | null; generationModelId?: string | null; adapterId?: string | null; namedParameters?: Array<{ name: string; value: string | number | boolean | null }> }>;
  namedParameters?: Array<{ name: string; value: string | number | boolean | null }>;
  /** Optional provider/model/few-shot selection used by natural mode. */
  provider?: string;
  externalEgressApproved?: boolean;
  maxCostMicros?: number;
  fewShot?: string;
  outputFormat?: string;
  versionRefs?: VideoCapabilities["versionRefs"];
}

/** Current, verified controls used when reusing an immutable prompt revision. */
export interface VideoReusePlanInput {
  savedRefmod?: VideoSavedRefmodPin;
  h3Turbo?: boolean;
  feihou?: boolean;
  h3VideoVae?: "seamless_anime";
  creationArtifactPin?: CreationArtifactPin;
  nativeH3?: boolean;
  sourcePromptRevisionId: string;
  expectedSourcePlanChecksum: string;
  expectedSourceRevisionChecksum: string;
  naturalRequest: string;
  provider: string;
  model: string;
  generationModel?: string;
  workflow: string;
  workflowVersion?: string;
  renderProfile?: string;
  adapter?: string;
  h3Lora?: VideoH3LoraSelection | null;
  h3Loras?: VideoH3LoraSelection[] | null;
  localVideoAdapterId?: string;
  localLoras?: VideoLocalLoraSelection[] | null;
  recommendationPresetRefs?: VideoRecommendationPresetRef[];
  recommendationSwitches?: VideoRecommendationSwitches;
  preset?: string;
  profile?: string;
  settings: VideoSettings;
  bindings: VideoAssetBinding[];
  stageSettings?: VideoPlanInput["stageSettings"];
  namedParameters?: VideoPlanInput["namedParameters"];
  versionRefs: NonNullable<VideoCapabilities["versionRefs"]>;
}

export interface VideoPromptContextRef {
  sourceType: "asset" | "output_version";
  /** Opaque source id held for lineage only; views must not render it. */
  sourceId: string;
  role: "reference" | "control" | "source";
}

export interface VideoPromptRawOutputRef {
  sourceType: "prompt_revision" | "asset" | "output_version";
  /** Opaque source id held for lineage only; views must not render it. */
  sourceId: string;
  checksum: string;
}

export interface VideoPromptProvenance {
  source: "generated" | "edited" | "reused";
  promptGenerationJobId: string;
  promptDraftId: string;
  promptRevisionId: string;
  parentPromptRevisionId: string | null;
  inputChecksum: string;
  outputChecksum: string;
  providerId: string;
  modelId: string;
  rawOutputRef: VideoPromptRawOutputRef | null;
  contextAssetIds: string[];
  contextOutputVersionIds: string[];
  contextRefs: VideoPromptContextRef[];
}

export interface VideoPlanSelection {
  workflowSelectorId: string;
  workflowVersionId: string;
  renderProfileId: string;
  generationModelId: string;
  adapterId?: string;
  localVideoAdapterId?: string;
  presetId?: string;
}

export interface VideoPlan {
  /** 復元専用の正本ID。公開labelと混同せず、そのまま画面へ表示しない。 */
  selection?: VideoPlanSelection;
  /** Server DTOにDenoise指定がない場合、選択profileの契約値を継承する。 */
  inheritsDenoise?: boolean;
  id: string;
  source: VideoPlanSource;
  status: VideoPlanStatus;
  label: string;
  request: string;
  prompt: string;
  preview?: string;
  workflow: string;
  workflowVersion?: string;
  renderProfile?: string;
  generationModel?: string;
  model: string;
  adapter?: string;
  h3Lora?: VideoH3LoraSelection | null;
  h3Loras?: VideoH3LoraSelection[] | null;
  localVideoAdapterId?: string;
  localLoras?: VideoLocalLoraSelection[] | null;
  recommendationPresetRefs?: VideoRecommendationPresetRef[];
  recommendationTrace?: Array<Record<string, unknown>>;
  recommendationAuditTrace?: Array<Record<string, unknown>>;
  recommendationControlsSnapshot?: Record<string, string | number | boolean | null>;
  recommendationDraftPrompt?: string;
  recommendationSwitchesSnapshot?: VideoRecommendationSwitches;
  preset?: string;
  profile?: string;
  settings: VideoSettings;
  bindings: VideoAssetBinding[];
  materialBindings?: MaterialBinding[];
  verification: VideoVerification;
  provider?: string;
  fewShot?: string;
  outputFormat?: string;
  createdAt: string;
  updatedAt: string;
  /** Server-owned provenance labels, not raw graph/path values. */
  provenance?: string[];
  planChecksum?: string;
  /** Natural plans carry this immutable assistant link; manual plans carry null. */
  promptProvenance: VideoPromptProvenance | null;
  /** server が @素材を展開した plan か。展開後の prompt は実行正本で、editor には入力した @handle を残す。 */
  materialExpanded?: boolean;
}

export interface VideoPreview {
  id: string;
  planId: string;
  prompt: string;
  status: "preview" | "valid" | "invalid";
  checks: Array<{ label: string; ok: boolean; detail: string }>;
  createdAt: string;
  planChecksum?: string;
  previewChecksum?: string;
}

export interface VideoApplication {
  id: string;
  planId: string;
  previewId: string;
  status: "awaiting_confirmation" | "confirmed" | "rejected";
  workflow: string;
  model: string;
  adapter?: string;
  preset?: string;
  runId?: string;
  createdAt: string;
  proposalChecksum?: string;
  semanticDiff?: Array<{ field: string; name?: string; before: string | number | boolean | null | Array<string | number | boolean | null>; after: string | number | boolean | null | Array<string | number | boolean | null> }>;
}

export interface VideoOutput {
  assetRoute: string;
  posterRoute?: string;
  /** Canonical poster metadata; the poster asset itself remains opaque. */
  posterEnabled?: boolean;
  posterMode?: "first_frame" | "timestamp" | "source_asset";
  posterTimestampMs?: number | null;
  durationMs?: number;
  fps?: number;
  codec?: string;
  hasAudio?: boolean;
  width?: number;
  height?: number;
  label: string;
  assetId?: string;
  outputVersionId?: string;
  runId?: string;
  manifestId?: string;
  checksum?: string;
  mimeType?: string;
  immutable?: true;
  /** Server-owned output lineage; source OutputVersion IDs stay explicit. */
  lineage?: VideoOutputLineage;
}

export interface VideoOutputLineage {
  videoPlanId?: string;
  videoApplicationId?: string;
  sourceAssetIds: string[];
  sourceOutputVersionIds: string[];
  parentOutputVersionId?: string | null;
}

export interface VideoJob {
  id: string;
  status: VideoJobStatus;
  progress: number;
  label: string;
  planId?: string;
  applicationId?: string;
  prompt?: string;
  workflow?: string;
  generationMethod?: string;
  relayHires?: boolean;
  turboSteps?: number;
  createdAt: string;
  updatedAt: string;
  message?: string;
  output?: VideoOutput;
  /** Same-Run secondary preview, present only with server-verified role metadata. */
  previewOutput?: VideoOutput;
  provenance?: string[];
  attempt?: number;
}

export interface VideoHistoryPage {
  items: Array<VideoPlan | VideoJob>;
  nextCursor?: string;
}

export interface VideoApiClient {
  /** Optional authenticated H3 preset client sharing this client's transport. */
  h3LoraPresets?: H3LoraPresetClient;
  getCapabilities(): Promise<VideoCapabilities>;
  /** Independent registry and planner projections keep manual Video usable during planner delays. */
  getVideoCapabilities?(): Promise<VideoCapabilities>;
  getAssistantEnrichedCapabilities?(video: VideoCapabilities): Promise<VideoCapabilities>;
  listProfiles(): Promise<VideoProfile[]>;
  listSavedRefmods?(): Promise<VideoSavedRefmod[]>;
  listRefmodShareConnections?(): Promise<Array<{ connectionId: string; label: string }>>;
  shareSavedRefmod?(connectionId: string | undefined, pin: VideoSavedRefmodPin): Promise<{ connection_id: string; refmod_id: string; revision: number; sha256: string; source_checksum: string; variant: string; label: string }>;
  /** Optional direct upload path used by drag/drop and paste. */
  uploadAsset?: (file: File) => Promise<VideoAssetUploadResult | LibraryAsset | string>;
  /** Alias accepted from adapters that name the operation by media intent. */
  uploadMedia?: (file: File) => Promise<VideoAssetUploadResult | LibraryAsset | string>;
  /** Rename an uploaded/selected asset without changing its CAS identity. */
  renameAsset?: (assetId: string, label: string) => Promise<{ assetId: string; label: string; checksum?: string }>;
  createNaturalPlan(input: VideoPlanInput): Promise<{ jobId: string; status: VideoJobStatus; planId?: string }>;
  createManualPlan(input: VideoPlanInput): Promise<VideoPlan>;
  reusePlan(planId: string, input: VideoReusePlanInput): Promise<VideoPlan>;
  getPlan(planId: string): Promise<VideoPlan>;
  previewPlan(planId: string, input?: { prompt?: string; settings?: VideoSettings; bindings?: VideoAssetBinding[]; expectedPlanChecksum?: string }): Promise<VideoPreview>;
  applyPreview(previewId: string, input?: { prompt?: string; expectedPreviewChecksum?: string }): Promise<VideoApplication>;
  confirmApplication(applicationId: string, input?: { proposalChecksum?: string }): Promise<VideoApplication | VideoJob>;
  getJob(jobId: string): Promise<VideoJob>;
  /** Read-only lookup through the existing scoped Run and VideoJob endpoints. */
  getRelatedPreview?(identity: { runId: string; outputVersionId: string; assetId: string; checksum: string }): Promise<VideoOutput | undefined>;
  listJobs(): Promise<VideoJob[]>;
  cancelJob(jobId: string): Promise<VideoJob>;
  retryJob(jobId: string): Promise<VideoJob>;
  listHistory(cursor?: string): Promise<VideoHistoryPage>;
}
