/**
 * Canonical non-H3 video-generation contracts.
 *
 * The video surface deliberately exposes a small, typed workflow capability
 * contract.  Provider graphs, filesystem paths, credentials, and arbitrary
 * node mutations never cross this boundary.  H3 has its own official
 * contract and is intentionally not modelled by these DTOs.
 */

import type {
  AssistantModelId,
  AssistantProviderId,
  AssistantVersionRefs,
  AssetId,
  Cursor,
  GenerationModelId,
  ManifestId,
  OutputVersionId,
  PageScope,
  PromptDraftId,
  PromptGenerationJobId,
  PromptRevisionId,
  ProjectId,
  RenderProfileId,
  RunId,
  Scope,
  WorkflowAdapterId,
  WorkflowSelectorId,
  WorkflowVersionId,
  PipelinePresetId,
  VideoCapabilityId,
  VideoProfileId,
  VideoPlanId,
  VideoPreviewId,
  VideoApplicationId,
  VideoJobId,
  VideoOutputId,
  WorkspaceId,
} from "./types";

export type {
  VideoCapabilityId,
  VideoProfileId,
  VideoPlanId,
  VideoPreviewId,
  VideoApplicationId,
  VideoJobId,
  VideoOutputId,
} from "./types";

export type VideoPurpose = "video_prompt";
export type VideoPlanMode = "natural" | "manual";
export type VideoVerification = "unverified" | "verified" | "blocked";
export type VideoCapabilityKind = "workflow" | "model" | "adapter" | "pipeline_preset" | "feature";
export type VideoCapabilityName =
  | "text_to_video"
  | "image_to_video"
  | "first_last_frame"
  | "reference_picture"
  | "reference_video"
  | "reference_audio"
  | "audio_generation"
  | "poster_generation"
  | "duration"
  | "fps"
  | "codec"
  | "prompt_preview"
  | "prompt_edit"
  | "cancel"
  | "retry";

export type VideoBindingRole =
  | "first_frame"
  | "last_frame"
  | "reference_picture"
  | "reference_video"
  | "reference_audio";
export type VideoBindingMediaType = "image" | "video" | "audio";

export interface VideoCapability {
  video_capability_id: VideoCapabilityId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  name: VideoCapabilityName;
  label: string;
  kind: VideoCapabilityKind;
  enabled: boolean;
  verification: VideoVerification;
  workflow_selector_ids: WorkflowSelectorId[];
  workflow_version_ids: WorkflowVersionId[];
  render_profile_ids: RenderProfileId[];
  generation_model_ids: GenerationModelId[];
  adapter_ids: WorkflowAdapterId[];
  pipeline_preset_ids: PipelinePresetId[];
  supported_binding_roles: VideoBindingRole[];
  observed_at: string | null;
}

export interface VideoCapabilitiesResponse {
  scope: PageScope;
  capabilities: VideoCapability[];
  server_time: string;
}

export type VideoStageName = "composition" | "identity_replace" | "repair" | "audio" | "postprocess";
export type VideoNamedParameterValue = string | number | boolean | null;

export interface VideoNamedParameter {
  name: string;
  value: VideoNamedParameterValue;
}

export interface VideoStageSetting {
  stage: VideoStageName;
  enabled: boolean;
  strength: number | null;
  denoise: number | null;
  seed: number | null;
  generation_model_id: GenerationModelId | null;
  adapter_id: WorkflowAdapterId | null;
  named_parameters: VideoNamedParameter[];
}

export interface VideoH3Lora {
  adapter_id: WorkflowAdapterId;
  strength?: number;
}

export type VideoLocalLoraStage = "high" | "low" | "model";
export interface VideoLocalLoraSelection {
  adapter_id: WorkflowAdapterId;
  strength?: number;
  stage: VideoLocalLoraStage;
}

export interface VideoWorkflowSelection {
  workflow_selector_id: WorkflowSelectorId;
  workflow_version_id: WorkflowVersionId;
  render_profile_id: RenderProfileId;
  generation_model_id: GenerationModelId;
  adapter_id: WorkflowAdapterId | null;
  local_video_adapter_id?: WorkflowAdapterId;
  pipeline_preset_id: PipelinePresetId | null;
  stage_settings: VideoStageSetting[];
  named_parameters: VideoNamedParameter[];
  /** Legacy single H3 LoRA selection; mutually exclusive with h3_loras. */
  h3_lora?: VideoH3Lora | null;
  /** Ordered native H3 LoRA selections, limited to eight unique adapters. */
  h3_loras?: VideoH3Lora[];
  local_loras?: VideoLocalLoraSelection[];
  /** Server evidence that the selector/profile/model combination was verified. */
  verified: true;
}

export interface VideoProfile {
  video_profile_id: VideoProfileId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  label: string;
  purpose: VideoPurpose;
  workflow_selector_id: WorkflowSelectorId;
  workflow_version_id: WorkflowVersionId;
  render_profile_id: RenderProfileId;
  generation_model_ids: GenerationModelId[];
  adapter_ids: WorkflowAdapterId[];
  pipeline_preset_ids: PipelinePresetId[];
  supported_binding_roles: VideoBindingRole[];
  input_roles?: Array<{ role: VideoBindingRole; label?: string; media: VideoBindingMediaType; required?: boolean; enabled?: boolean; verification?: VideoVerification; capability?: string }>;
  required_binding_roles?: VideoBindingRole[];
  supported_codecs: VideoCodec[];
  supports_audio: boolean;
  supports_poster: boolean;
  postprocess_available?: boolean;
  local_video_adapter_id?: WorkflowAdapterId;
  local_lora_options?: Array<{ id: WorkflowAdapterId; label: string; stages: VideoLocalLoraStage[] }>;
  width_multiple?: number;
  height_multiple?: number;
  frame_multiple?: number;
  frame_remainder?: number;
  verification: VideoVerification;
  enabled: boolean;
  created_at: string;
}

export interface VideoProfilePage {
  scope: PageScope;
  items: VideoProfile[];
  next_cursor: Cursor | null;
}

export interface VideoAssetBinding {
  source_type: "asset" | "output_version";
  source_id: AssetId | OutputVersionId;
  source_checksum: string;
  media_type: VideoBindingMediaType;
  role: VideoBindingRole;
  label: string;
}

export type VideoCodec = "h264" | "h265" | "vp9" | "av1" | "prores" | "webm" | "other";
export type VideoAudioCodec = "aac" | "opus" | "pcm" | "flac" | "none" | "other";

export interface VideoAudioSettings {
  enabled: boolean;
  codec: VideoAudioCodec;
  sample_rate_hz: number | null;
  channels: number | null;
}

export type VideoPosterMode = "first_frame" | "timestamp" | "source_asset";
export interface VideoPosterSettings {
  enabled: boolean;
  mode: VideoPosterMode;
  timestamp_ms: number | null;
  asset_id: AssetId | null;
  source_checksum: string | null;
}

export interface VideoMediaSettings {
  duration_ms: number;
  fps: number;
  width: number | null;
  height: number | null;
  codec: VideoCodec;
  audio: VideoAudioSettings;
  poster: VideoPosterSettings;
  postprocess?: VideoPostProcessSettings;
}

export interface VideoPostProcessSettings {
  frame_interpolation: boolean;
  target_fps: number | null;
  upscale: boolean;
  scale: number | null;
}

/**
 * A safe, immutable pointer to the source retained by the prompt assistant.
 * The provider payload itself never crosses the video API boundary.
 */
export interface VideoPromptRawOutputRef {
  source_type: "prompt_revision" | "asset" | "output_version";
  source_id: PromptRevisionId | AssetId | OutputVersionId;
  checksum: string;
}

/** Typed context reference used when an assistant considered an asset. */
export interface VideoPromptContextRef {
  source_type: "asset" | "output_version";
  source_id: AssetId | OutputVersionId;
  role: "reference" | "control" | "source";
}

/**
 * Immutable audit link for a generated/edited/reused video prompt.
 * `raw_output_ref` is an opaque pointer only; raw provider output, paths, and
 * credentials are intentionally not part of this contract.
 */
export interface VideoPromptProvenance {
  source: "generated" | "edited" | "reused";
  prompt_generation_job_id: PromptGenerationJobId;
  prompt_draft_id: PromptDraftId;
  prompt_revision_id: PromptRevisionId;
  parent_prompt_revision_id: PromptRevisionId | null;
  input_checksum: string;
  output_checksum: string;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  raw_output_ref: VideoPromptRawOutputRef | null;
  context_asset_ids: AssetId[];
  context_output_version_ids: OutputVersionId[];
  context_refs: VideoPromptContextRef[];
}

export interface VideoCreationArtifactPin {
  artifact_id: string;
  revision_id: string;
  revision_checksum: string;
  media?: "video";
}

export interface VideoRecommendationPresetReference {
  preset_id: string;
  preset_revision?: number;
  preset_revision_id?: string;
  checksum?: string;
}

export interface VideoRecommendationSwitch {
  settings_enabled?: boolean | null;
  prompt_enabled?: boolean | null;
}

export interface VideoRecommendationSwitches {
  model?: VideoRecommendationSwitch;
  loras?: Record<string, VideoRecommendationSwitch>;
}

interface VideoPlanCommon {
  creation_artifact_pin?: VideoCreationArtifactPin | null;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  provider_id: AssistantProviderId | null;
  model_id: AssistantModelId | null;
  /** Version-pinned system/few-shot/output format refs for LLM-generated plans. */
  version_refs: AssistantVersionRefs | null;
  recommendation_preset_refs?: VideoRecommendationPresetReference[];
  recommendation_switches?: VideoRecommendationSwitches;
  workflow_selection: VideoWorkflowSelection;
  asset_bindings: VideoAssetBinding[];
  media_settings: VideoMediaSettings;
  idempotency_key: string;
}

export interface VideoNaturalPlanRequest extends VideoPlanCommon {
  mode: "natural";
  natural_request: string;
  version_refs: AssistantVersionRefs;
  prompt?: never;
}

export interface VideoManualPlanRequest extends VideoPlanCommon {
  mode: "manual";
  natural_request?: never;
  prompt: string;
  version_refs: null;
}

export type VideoPlanCreateRequest = VideoNaturalPlanRequest | VideoManualPlanRequest;

/**
 * Reuse an immutable Prompt Assistant revision as a new natural video plan.
 * Optimistic checks prevent a stale source plan or revision from being
 * silently reused after either has changed.
 */
export interface VideoReusePlanRequest {
  creation_artifact_pin?: VideoCreationArtifactPin | null;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  source_prompt_revision_id: PromptRevisionId;
  expected_source_plan_checksum: string;
  expected_source_revision_checksum: string;
  natural_request: string;
  prompt?: string | null;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  version_refs: AssistantVersionRefs;
  recommendation_preset_refs?: VideoRecommendationPresetReference[];
  recommendation_switches?: VideoRecommendationSwitches;
  workflow_selection: VideoWorkflowSelection;
  asset_bindings: VideoAssetBinding[];
  media_settings: VideoMediaSettings;
  idempotency_key: string;
}

export type VideoPlanStatus = "draft" | "previewed" | "validated" | "applied" | "queued" | "failed";
export interface VideoPlan {
  creation_artifact_pin?: VideoCreationArtifactPin | null;
  video_plan_id: VideoPlanId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  mode: VideoPlanMode;
  natural_request: string | null;
  prompt: string;
  provider_id: AssistantProviderId | null;
  model_id: AssistantModelId | null;
  version_refs: AssistantVersionRefs | null;
  /** Natural plans carry immutable assistant provenance; manual plans carry null. */
  prompt_provenance: VideoPromptProvenance | null;
  recommendation_preset_refs?: VideoRecommendationPresetReference[];
  recommendation_trace?: Array<Record<string, unknown>>;
  recommendation_audit_trace?: Array<Record<string, unknown>>;
  recommendation_controls_snapshot?: Record<string, unknown>;
  recommendation_draft_prompt?: string;
  recommendation_switches_snapshot?: VideoRecommendationSwitches;
  workflow_selection: VideoWorkflowSelection;
  asset_bindings: VideoAssetBinding[];
  media_settings: VideoMediaSettings;
  status: VideoPlanStatus;
  plan_checksum: string;
  idempotency_key: string;
  created_at: string;
  updated_at: string;
}

export interface VideoPlanJob {
  video_job_id: VideoJobId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  mode: "natural";
  provider_id: AssistantProviderId | null;
  model_id: AssistantModelId | null;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  video_plan_id: VideoPlanId | null;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}

export interface VideoPreview {
  video_preview_id: VideoPreviewId;
  video_plan_id: VideoPlanId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  prompt: string;
  workflow_selection: VideoWorkflowSelection;
  asset_bindings: VideoAssetBinding[];
  media_settings: VideoMediaSettings;
  plan_checksum: string;
  preview_checksum: string;
  validation_state: "pending" | "valid" | "invalid";
  validation_errors: string[];
  rendered_preview: string;
  created_at: string;
}

export interface VideoPreviewRequest {
  idempotency_key: string;
  expected_plan_checksum?: string | null;
}

export interface VideoApplyRequest {
  idempotency_key: string;
  expected_preview_checksum: string;
  confirmed: true;
}

export type VideoProposalField =
  | "prompt"
  | "reference_binding"
  | "workflow_selector"
  | "workflow_version"
  | "render_profile"
  | "generation_model"
  | "adapter"
  | "pipeline_preset"
  | "stage_settings"
  | "media_settings";

export interface VideoSemanticDiff {
  field: VideoProposalField;
  name?: string;
  before: VideoNamedParameterValue | VideoNamedParameterValue[] | null;
  after: VideoNamedParameterValue | VideoNamedParameterValue[] | null;
}

export type VideoApplicationStatus = "awaiting_confirmation" | "confirmed" | "rejected";
export interface VideoApplication {
  video_application_id: VideoApplicationId;
  video_plan_id: VideoPlanId;
  video_preview_id: VideoPreviewId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  prompt: string;
  workflow_selection: VideoWorkflowSelection;
  asset_bindings: VideoAssetBinding[];
  media_settings: VideoMediaSettings;
  status: VideoApplicationStatus;
  proposal_checksum: string;
  semantic_diff: VideoSemanticDiff[];
  idempotency_key: string;
  run_id: RunId | null;
  created_at: string;
  confirmed_at: string | null;
}

export interface VideoRunRequest {
  proposal_checksum: string;
  idempotency_key: string;
}

export type VideoJobStatus =
  | "draft" | "queued" | "claimed" | "running" | "output_pending"
  | "succeeded" | "failed" | "cancel_requested" | "cancelled" | "quarantined";
export interface VideoJobError {
  code: string;
  message: string;
  retryable: boolean;
}

export interface VideoJob {
  video_job_id: VideoJobId;
  run_id: RunId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  purpose: VideoPurpose;
  video_plan_id: VideoPlanId;
  video_application_id: VideoApplicationId;
  status: VideoJobStatus;
  progress: number;
  attempt: number;
  cancel_requested: boolean;
  error: VideoJobError | null;
  outputs: VideoOutput[];
  /** Nullable retry lineage; absent on legacy receipts and null for first attempts. */
  retry_of_video_job_id?: VideoJobId | null;
  created_at: string;
  updated_at: string;
}

export interface VideoJobPage {
  scope: PageScope;
  items: VideoJob[];
  next_cursor: Cursor | null;
}

export interface VideoCancelRequest {
  idempotency_key: string;
}
export interface VideoRetryRequest {
  idempotency_key: string;
  expected_attempt: number;
}

export interface VideoOutputLineage {
  video_plan_id: VideoPlanId;
  video_application_id: VideoApplicationId;
  source_asset_ids: AssetId[];
  source_output_version_ids: OutputVersionId[];
  parent_output_version_id: OutputVersionId | null;
}

export interface VideoOutput {
  video_output_id: VideoOutputId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  asset_id: AssetId;
  output_version_id: OutputVersionId;
  run_id: RunId;
  manifest_id: ManifestId;
  version: number;
  checksum: string;
  mime_type: "video/mp4" | "video/webm" | "video/quicktime" | "video/x-matroska" | "video/other";
  content_url: string;
  duration_ms: number;
  fps: number;
  codec: VideoCodec;
  audio: VideoAudioSettings;
  poster: VideoPosterSettings;
  lineage: VideoOutputLineage;
  immutable: true;
  created_at: string;
}

export interface VideoHistoryPage {
  scope: PageScope;
  items: Array<VideoPlan | VideoApplication | VideoJob | VideoOutput>;
  next_cursor: Cursor | null;
}

export interface VideoHistoryQuery {
  cursor?: Cursor;
  limit?: number;
  status?: VideoJobStatus | VideoPlanStatus | VideoApplicationStatus;
}

export type VideoScope = Scope;
