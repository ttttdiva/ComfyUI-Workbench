/**
 * Generation Studio public contracts.
 *
 * These types intentionally use opaque identifiers.  A consumer must not
 * infer UUID layout, database keys, or a filesystem path from an identifier.
 */

export type OpaqueId = string & { readonly __opaqueId: unique symbol };
export type Cursor = string & { readonly __cursor: unique symbol };
export type RequestId = OpaqueId & { readonly __requestId: unique symbol };
export type SessionId = OpaqueId & { readonly __sessionId: unique symbol };
export type RefreshFamilyId = OpaqueId & { readonly __refreshFamilyId: unique symbol };
/** Server-issued receipt identifier for a session/family revocation. */
export type RevocationReceiptId = OpaqueId & { readonly __revocationReceiptId: unique symbol };
export type PrincipalId = OpaqueId & { readonly __principalId: unique symbol };
export type WorkspaceId = OpaqueId & { readonly __workspaceId: unique symbol };
export type ProjectId = OpaqueId & { readonly __projectId: unique symbol };
export type RunId = OpaqueId & { readonly __runId: unique symbol };
export type ImageGenerationCapabilityId = OpaqueId & { readonly __imageGenerationCapabilityId: unique symbol };
export type VideoCapabilityId = OpaqueId & { readonly __videoCapabilityId: unique symbol };
export type VideoProfileId = OpaqueId & { readonly __videoProfileId: unique symbol };
export type VideoPlanId = OpaqueId & { readonly __videoPlanId: unique symbol };
export type VideoPreviewId = OpaqueId & { readonly __videoPreviewId: unique symbol };
export type VideoApplicationId = OpaqueId & { readonly __videoApplicationId: unique symbol };
export type VideoJobId = OpaqueId & { readonly __videoJobId: unique symbol };
export type VideoOutputId = OpaqueId & { readonly __videoOutputId: unique symbol };
export type AssetId = OpaqueId & { readonly __assetId: unique symbol };
export type CapabilityId = OpaqueId & { readonly __capabilityId: unique symbol };
export type WorkflowVersionId = OpaqueId & { readonly __workflowVersionId: unique symbol };
export type ManifestId = OpaqueId & { readonly __manifestId: unique symbol };
export type OutputId = OpaqueId & { readonly __outputId: unique symbol };
export type OutputVersionId = OpaqueId & { readonly __outputVersionId: unique symbol };
export type IdentityPackId = OpaqueId & { readonly __identityPackId: unique symbol };
export type IdentityVersionId = OpaqueId & { readonly __identityVersionId: unique symbol };
export type IdentityStrategyProfileId = OpaqueId & { readonly __identityStrategyProfileId: unique symbol };
export type IdentitySlotAssignmentId = OpaqueId & { readonly __identitySlotAssignmentId: unique symbol };
export type IdentityReferenceId = OpaqueId & { readonly __identityReferenceId: unique symbol };
export type PatternId = OpaqueId & { readonly __patternId: unique symbol };
export type PatternVersionId = OpaqueId & { readonly __patternVersionId: unique symbol };
export type PatternSetId = OpaqueId & { readonly __patternSetId: unique symbol };
export type RenderProfileId = OpaqueId & { readonly __renderProfileId: unique symbol };
/** Opaque server-issued image catalog selection used by Render Profiles. */
export type ImageModelSelectionId = OpaqueId & { readonly __imageModelSelectionId: unique symbol };
export type WorkflowSelectorId = OpaqueId & { readonly __workflowSelectorId: unique symbol };
export type ComposePlanId = OpaqueId & { readonly __composePlanId: unique symbol };
/** Raw image input union capacity; generic reference capacity is separate. */
export const IMAGE_GENERATION_MAX_INPUT_ASSETS = 18 as const;
export const IMAGE_GENERATION_MAX_GENERIC_REFERENCES = 3 as const;
export type BatchId = OpaqueId & { readonly __batchId: unique symbol };
export type BatchItemId = OpaqueId & { readonly __batchItemId: unique symbol };
export type PromptId = OpaqueId & { readonly __promptId: unique symbol };
export type GalleryId = OpaqueId & { readonly __galleryId: unique symbol };
/** Immutable Compare set identifier (separate namespace from ComposePlanId). */
export type CompareId = OpaqueId & { readonly __compareId: unique symbol };
/** Durable append-only winner/evaluation receipt identifier. */
export type CompareReceiptId = OpaqueId & { readonly __compareReceiptId: unique symbol };
/** Alias used by generated clients that call a Compare a ComparisonSet. */
export type ComparisonSetId = CompareId;
export type EvaluationReceiptId = CompareReceiptId;
export type EvaluationId = OpaqueId & { readonly __evaluationId: unique symbol };
export type RevisionId = OpaqueId & { readonly __revisionId: unique symbol };
export type PromotionId = OpaqueId & { readonly __promotionId: unique symbol };
export type AssistantProviderId = OpaqueId & { readonly __assistantProviderId: unique symbol };
export type AssistantModelId = OpaqueId & { readonly __assistantModelId: unique symbol };
export type PromptGenerationJobId = OpaqueId & { readonly __promptGenerationJobId: unique symbol };
export type PromptDraftId = OpaqueId & { readonly __promptDraftId: unique symbol };
export type PromptRevisionId = OpaqueId & { readonly __promptRevisionId: unique symbol };
export type SystemInstructionVersionId = OpaqueId & { readonly __systemInstructionVersionId: unique symbol };
export type FewShotSetVersionId = OpaqueId & { readonly __fewShotSetVersionId: unique symbol };
export type OutputFormatVersionId = OpaqueId & { readonly __outputFormatVersionId: unique symbol };
export type WorkflowProposalId = OpaqueId & { readonly __workflowProposalId: unique symbol };
export type H3GuideRevisionId = OpaqueId & { readonly __h3GuideRevisionId: unique symbol };
export type H3JobId = OpaqueId & { readonly __h3JobId: unique symbol };
export type H3PlanId = OpaqueId & { readonly __h3PlanId: unique symbol };
export type H3PreviewId = OpaqueId & { readonly __h3PreviewId: unique symbol };
export type H3ValidationId = OpaqueId & { readonly __h3ValidationId: unique symbol };
export type H3RevisionId = OpaqueId & { readonly __h3RevisionId: unique symbol };
export type H3ApplicationId = OpaqueId & { readonly __h3ApplicationId: unique symbol };
export type PipelineId = OpaqueId & { readonly __pipelineId: unique symbol };
export type PipelineRunId = OpaqueId & { readonly __pipelineRunId: unique symbol };
export type PipelineStageRunId = OpaqueId & { readonly __pipelineStageRunId: unique symbol };
export type PipelineOutputId = OpaqueId & { readonly __pipelineOutputId: unique symbol };
export type PipelinePresetId = OpaqueId & { readonly __pipelinePresetId: unique symbol };
export type GenerationModelId = OpaqueId & { readonly __generationModelId: unique symbol };
export type WorkflowAdapterId = OpaqueId & { readonly __workflowAdapterId: unique symbol };
export type WorkerId = OpaqueId & { readonly __workerId: unique symbol };

export type RunStatus =
  | "draft"
  | "queued"
  | "claimed"
  | "running"
  | "output_pending"
  | "succeeded"
  | "failed"
  | "cancelled"
  | "quarantined";

export type AssetKind = "image" | "video" | "audio" | "document" | "intermediate" | "control" | "reference";
export type ProvenanceKind = "exact" | "parsed" | "inferred" | "user-specified";
export type StructuredCommandStatus = "draft" | "accepted" | "rejected" | "executing" | "completed" | "expired";
export type SourceType = "asset" | "output_version" | "identity_version" | "pattern_version";
export type OutputDecision = "Good" | "Maybe" | "Needs Revision" | "Reject" | "Favorite" | "Winner";
/** Canonical immutable source kinds accepted by Compare/Evaluation. */
export type CompareSourceType = "asset" | "output_version" | "stage" | "pattern_version";
export type IdentityReferenceDecision = "approved" | "rejected";
export type PatternPromotionDecision = "Good" | "Maybe" | "Needs Revision" | "Reject";
export type EvaluationDecision = "Good" | "Maybe" | "Needs Revision" | "Reject" | "Favorite" | "Winner";
export type BatchStatus = "draft" | "preview" | "queued" | "running" | "partial" | "completed" | "cancelled" | "failed";
export type BatchItemStatus = "draft" | "queued" | "running" | "succeeded" | "failed" | "cancelled" | "ingested";
export type RevisionKind = "reroll" | "repair" | "branch" | "edit";
export type AssistantMedia = "image" | "video" | "improve";
export type AssistantPurpose = "image_prompt" | "video_prompt" | "improve_prompt" | "h3_base" | "h3_reference";
export type AssistantCapabilityName =
  | "structured_output" | "system_instruction" | "few_shot" | "output_format"
  | "target_cancel" | "timeout" | "idempotency" | "image_prompt"
  | "video_prompt" | "improve_prompt" | "h3_base" | "h3_reference";
export type PromptGenerationStatus =
  | "queued" | "claimed" | "running" | "cancel_requested" | "recovering"
  | "succeeded" | "failed" | "cancelled" | "timed_out";
export type WorkflowProposalStatus = "draft" | "validated" | "confirmed" | "rejected" | "applied";

export interface Scope {
  workspace_id: WorkspaceId;
  project_id?: ProjectId | null;
}

export interface PageScope {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
}

export interface CursorPage<T> {
  scope: PageScope;
  items: T[];
  next_cursor: Cursor | null;
}

export interface ErrorBody {
  code: string;
  message: string;
  request_id: RequestId;
  retryable: boolean;
  details?: Record<string, string | number | boolean | null | string[]>;
}

export interface ErrorEnvelope {
  error: ErrorBody;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: "generation-studio-api";
  version: string;
  time: string;
  dependencies: Record<string, "ok" | "degraded" | "unknown">;
}

export interface Capability {
  id: CapabilityId;
  label: string;
  kind: "workflow" | "model" | "custom_node" | "feature";
  enabled: boolean;
  evidence?: { source: "fake" | "real" | "operator"; observed_at: string };
}

export interface CapabilitiesResponse {
  capabilities: Capability[];
  server_time: string;
}

export interface Session {
  session_id: SessionId;
  principal_id: PrincipalId;
  expires_at: string;
  scope: Scope;
}

/** Roles exposed by the authentication boundary for a resolved Studio scope. */
export type AuthRole = "owner" | "editor" | "viewer";
export type AuthRevocationAction = "session" | "family";

/** Bootstrap input for issuing a new access/refresh session pair. */
export interface AuthSessionIssueRequest {
  schema_version: "1.0";
  grant_type: "bootstrap_token";
  /** Accepted only at issuance; never persist or include in a session DTO. */
  bootstrap_token: string;
}

/** Server-resolved session scope and refresh rotation generation. */
export interface AuthSession {
  session_id: SessionId;
  family_id: RefreshFamilyId;
  principal_id: PrincipalId;
  workspace_id: WorkspaceId;
  project_id: ProjectId | null;
  role: AuthRole;
  policy_version: number;
  generation: number;
  access_expires_at: string;
  refresh_expires_at: string;
}

/** One-time plaintext credentials returned by session issue/refresh only. */
export interface AuthTokenResponse {
  schema_version: "1.0";
  token_type: "Bearer";
  access_token: string;
  refresh_token: string;
  session: AuthSession;
}

/** Single-use refresh rotation input. */
export interface AuthRefreshRequest {
  schema_version: "1.0";
  /** Accepted only at refresh; never persist or include in a receipt. */
  refresh_token: string;
}

/** Dedicated browser sign-out input; the refresh credential is not rotated. */
export interface AuthSignOutRequest {
  schema_version: "1.0";
  /** Accepted only at sign-out; never persist or echo. */
  refresh_token: string;
  reason?: string | null;
}

/** Secret-free result of family revocation by refresh credential. */
export interface AuthSignOutResponse {
  schema_version: "1.0";
  revoked: boolean;
}

interface AuthRevocationRequestBase {
  schema_version: "1.0";
  reason?: string | null;
  idempotency_key: string;
}

/** Exactly one target is supplied according to the action discriminator. */
export type AuthRevocationRequest =
  | (AuthRevocationRequestBase & {
      action: "session";
      session_id: SessionId;
      family_id?: never;
    })
  | (AuthRevocationRequestBase & {
      action: "family";
      session_id?: never;
      family_id: RefreshFamilyId;
    });

interface AuthRevocationReceiptBase {
  receipt_id: RevocationReceiptId;
  revoked: boolean;
  revoked_at: string;
  generation: number;
}

/** Secret-free receipt for one-session or complete-family revocation. */
export type AuthRevocationReceipt =
  | (AuthRevocationReceiptBase & {
      action: "session";
      session_id: SessionId;
      family_id: null;
    })
  | (AuthRevocationReceiptBase & {
      action: "family";
      session_id: null;
      family_id: RefreshFamilyId;
    });

/** Alias documenting that GET /api/v1/auth/session returns the session directly. */
export type AuthSessionCurrentResponse = AuthSession;

export interface Workspace {
  workspace_id: WorkspaceId;
  label: string;
  created_at: string;
}

export interface Project {
  project_id: ProjectId;
  workspace_id: WorkspaceId;
  label: string;
  created_at: string;
}

export interface JobInput {
  asset_id?: AssetId;
  output_version_id?: OutputVersionId;
  role: "reference" | "control" | "image" | "video" | "mask";
  checksum?: string;
}

export interface JobCreateRequest {
  idempotency_key: string;
  workflow_version_id?: WorkflowVersionId;
  prompt?: string;
  seed?: number;
  input_asset_ids?: AssetId[];
  parameters?: Record<string, unknown>;
}

export interface Job {
  job_id: RunId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  status: RunStatus;
  progress: number;
  created_at: string;
  updated_at: string;
  attempt: number;
  cancel_requested: boolean;
  output_asset_ids: AssetId[];
  /** Server-issued relative routes positionally aligned with output_asset_ids. */
  output_asset_urls: string[];
  output_version_ids: OutputVersionId[];
  pattern_version_id: PatternVersionId | null;
  identity_version_id: IdentityVersionId | null;
  source: OutputSourceMetadata | null;
  /** Present together only for a confirmed H3 or standalone video Run. */
  purpose?: "image_generation" | "video_prompt" | "h3_base" | "h3_reference" | "h3_production" | null;
  output_kind?: "image" | "video" | "audio" | null;
  executor_kind?: "comfy" | "remote_image" | "remote_video" | null;
  input_asset_ids?: AssetId[];
  h3_application_id?: H3ApplicationId | null;
  h3_revision_id?: H3RevisionId | null;
  h3_plan_id?: H3PlanId | null;
  /** All three are present together for standalone video_prompt Runs. */
  video_plan_id?: VideoPlanId | null;
  video_application_id?: VideoApplicationId | null;
  video_job_id?: VideoJobId | null;
}

export type OutputSourceType = "batch" | "reroll" | "retry" | "workflow_proposal" | "compose" | "direct" | "h3_application";

export interface OutputSourceMetadata {
  source_type: OutputSourceType;
  source_id: BatchItemId | RunId | WorkflowProposalId | ComposePlanId | H3ApplicationId;
  manifest_id: ManifestId;
  parent_run_id?: RunId | null;
}

export type JobPage = CursorPage<Job>;

export interface ImageGenerationRequest {
  prompt: string;
  /** Raw semantic input union; generic reference capacity is checked separately. */
  input_asset_ids: AssetId[];
  /** One server-issued flattened catalog selection. */
  image_model_selection_id?: string;
  /** Server-declared scalar generation controls only. */
  generation_settings?: Record<string, string | number | boolean>;
  /** Provider-neutral structured image semantics; never nested in settings. */
  image_semantics?: ImageGenerationSemantics;
  /** Server-owned preset; custom is the only mode accepting width/height. */
  size_preset_id?: "normal_square" | "normal_landscape" | "normal_portrait" | "custom";
  width?: number;
  height?: number;
  accept_metered_generation?: boolean;
  aspect_ratio?: string | null;
  /** Project Create ownership pin; semantic Assistant prompt pin is separate. */
  creation_artifact_pin?: {
    artifact_id: string;
    revision_id: string;
    revision_checksum: string;
    media?: "image" | "video" | null;
  } | null;
  idempotency_key: string;
}

export interface ImageSizePreset {
  id: string;
  label: string;
  width: number;
  height: number;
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
  prompt: string;
  negative_prompt?: string;
  position?: ImageCharacterPosition | null;
  region?: ImageCharacterRegion | null;
}

export interface ImageToImageSpec {
  asset_id: AssetId;
  strength?: number;
  noise?: number;
}

export interface ImageInpaintSpec {
  asset_id: AssetId;
  mask_asset_id: AssetId;
  add_original_image?: boolean;
}

export interface ImageVibeReference {
  asset_id: AssetId;
  information_extracted?: number;
  strength?: number;
}

/** First-class structured semantics shared by manual and Variation requests. */
export interface ImageGenerationSemantics {
  characters: ImageCharacterPrompt[];
  preserve_character_order: boolean;
  image_to_image?: ImageToImageSpec | null;
  inpaint?: ImageInpaintSpec | null;
  vibes: ImageVibeReference[];
}

/** Public projection of the structured image features exposed by a model. */
export interface ImageStructuredCapabilities {
  precise_reference_version?: "v5";
  multi_character: boolean;
  max_character_prompts: number;
  character_positioning: boolean;
  character_region_fallback?: boolean;
  regional_character_inpaint?: boolean;
  per_character_negative_prompt: boolean;
  image_to_image: boolean;
  inpaint_mode: "unsupported" | "native" | "fallback";
  vibe_transfer: boolean;
  max_vibes: number;
  alpha_output: boolean;
}

export interface ImageGenerationCapability {
  capability_id: ImageGenerationCapabilityId;
  label: string;
  enabled: boolean;
  configured: boolean;
  verification: "configured" | "unconfigured" | "unverified";
  aspect_ratios: string[];
  max_input_assets: number;
  max_reference_assets: number;
  structured_capabilities: ImageStructuredCapabilities;
  single_image_only: boolean;
  free_tier_profile: "opus_normal" | "v5_curated" | "v5_full" | "legacy";
  default_steps: number;
  base_image_free_eligible: boolean;
  default_width: number;
  default_height: number;
  size_presets: ImageSizePreset[];
  custom_size: boolean;
  requires_metered_confirmation: boolean;
  size_alignment: number;
  min_width: number;
  max_width: number;
  min_height: number;
  max_height: number;
  max_pixels: number;
}

export interface ImageGenerationCapabilitiesResponse {
  capabilities: ImageGenerationCapability[];
  max_input_assets: number;
  max_reference_assets: number;
  server_time: string;
}

export interface ImageGenerationResponse {
  image_generation_id: RunId;
  run_id: RunId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  status: RunStatus;
  purpose: "image_generation";
  output_kind: "image";
  executor_kind: "remote_image" | "comfy";
  progress: number;
  attempt: number;
  cancel_requested: boolean;
  input_asset_ids: AssetId[];
  output_asset_ids: AssetId[];
  output_asset_urls: string[];
  output_version_ids: OutputVersionId[];
  created_at: string;
  updated_at: string;
}

export interface AssetMetadata {
  schema_version: "1.0";
  asset_id: AssetId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  kind: AssetKind;
  mime_type: string;
  checksum: string;
  byte_size: number;
  /** Scope-protected relative route; never a local storage path or signed credential. */
  content_url: string;
  state: "uploading" | "ready" | "quarantined" | "trashed";
  width?: number;
  height?: number;
  duration_ms?: number;
  storage_key: string;
  thumbnail_key?: string;
  provenance: Record<string, {
    value: string | number | boolean | null;
    provenance: ProvenanceKind;
    source?: "decoder" | "sidecar" | "metadata" | "operator" | "system";
    observed_at?: string;
  }>;
  created_at: string;
}

export type AssetPage = CursorPage<AssetMetadata>;
/** @deprecated Use the current-scope AssetPage contract. */
export type AssetListResponse = AssetPage;
export interface AssetListQuery {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  cursor?: Cursor;
  limit?: number;
  kind?: AssetKind;
  mime_type?: string;
}

export interface AssetUploadRequest {
  filename?: string;
  mime_type: string;
  byte_size: number;
  checksum?: string;
  kind: AssetKind;
  provenance?: Record<string, {
    value: string | number | boolean | null;
    provenance: ProvenanceKind;
  }>;
}

export interface IdentityReference {
  reference_id: IdentityReferenceId;
  asset_id: AssetId;
  role: "face" | "body" | "outfit" | "style" | "reference" | "control" | "primary" | "secondary" | "pose" | "mask";
  slot?: string;
  weight: number;
  crop?: { x: number; y: number; width: number; height: number };
  mask_asset_id?: AssetId;
  traits?: string[];
  decision: IdentityReferenceDecision;
}

export interface IdentityPack {
  identity_pack_id: IdentityPackId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  label: string;
  promptless: true;
  references: IdentityReference[];
  current_version_id?: IdentityVersionId | null;
  status?: "draft" | "published" | "archived";
  successor_pack_id?: IdentityPackId | null;
  created_at: string;
}

export interface IdentityPackVersion {
  identity_version_id: IdentityVersionId;
  identity_pack_id: IdentityPackId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  version: number;
  checksum: string;
  immutable: true;
  references: IdentityReference[];
  strategy_profile_id: IdentityStrategyProfileId | null;
  traits: string[];
  must_preserve: string[];
  may_vary: string[];
  avoid: string[];
  prompt: string;
  negative_prompt: string;
  lora_asset_id: AssetId | null;
  successor_version_id?: IdentityVersionId | null;
  status: "draft" | "published" | "rejected";
  published_at?: string | null;
  created_at: string;
}

export interface PatternDefinition {
  pattern_id: PatternId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  label: string;
  take: string[];
  do_not_take: string[];
  composition: Record<string, string | number | boolean | null>;
  source_output_version_id?: OutputVersionId | null;
  source_asset_id?: AssetId | null;
  status?: "draft" | "published" | "archived";
  created_at: string;
}

export interface PatternVersion {
  pattern_version_id: PatternVersionId;
  pattern_id: PatternId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  version: number;
  checksum: string;
  immutable: true;
  definition: PatternDefinition;
  status: "draft" | "published" | "rejected";
  created_at: string;
}

export interface PatternSet {
  pattern_set_id: PatternSetId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  label: string;
  pattern_version_ids: PatternVersionId[];
  ordering: PatternVersionId[];
  keep_change_preview: Record<string, Record<string, string[]>>;
  status: "draft" | "published";
  created_at: string;
}

export interface RenderProfile {
  render_profile_id: RenderProfileId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  label: string;
  workflow_version_id: WorkflowVersionId;
  capability_ids: CapabilityId[];
  model_label?: string | null;
  available: boolean;
  enabled: boolean;
  verification?: "unverified" | "verified" | "blocked";
  evidence?: Record<string, string | number | boolean | null>;
  evidence_ids?: string[];
  image_model_selection_id?: ImageModelSelectionId | null;
  binding_checksum?: string | null;
  image_execution_binding?: ImageExecutionBinding | null;
  created_at: string;
}

export interface RenderProfileImageBindingRequest {
  image_model_selection_id: ImageModelSelectionId;
  idempotency_key: string;
}

export interface ImageExecutionSelection {
  image_model_selection_id: ImageModelSelectionId;
  engine_id: string;
  family_id: string;
  model_id: string | null;
  max_input_assets: number;
  max_reference_assets: number;
  settings: Record<string, unknown>;
}

export interface ImageExecutionBinding {
  schema_version: "1";
  image_selection: ImageExecutionSelection;
  image_model_descriptor_id: string;
  provider_model_id: string;
  model_checksum?: string | null;
  workflow_definition_id: OpaqueId;
  workflow_version_id: WorkflowVersionId;
  workflow_definition_hash: string;
  compiled_graph_hash: string;
  compiler_version: string;
  executor_kind: "comfy";
  selection_capability_ids?: string[];
  required_capability_ids?: string[];
  required_model_ids?: string[];
  required_custom_nodes?: string[];
  binding_checksum: string;
}

export interface RenderProfileImageBindingResponse {
  render_profile_id: RenderProfileId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  workflow_version_id: WorkflowVersionId;
  image_model_selection_id: ImageModelSelectionId;
  binding_checksum: string;
  image_execution_binding?: ImageExecutionBinding | null;
  immutable: true;
}

export type RenderProfileResponse = RenderProfile | RenderProfileImageBindingResponse;

export interface WorkflowSelectorResolution {
  selector_id: WorkflowSelectorId;
  render_profile_id: RenderProfileId;
  workflow_version_id: WorkflowVersionId;
  capability_ids: CapabilityId[];
  preflight: "ready" | "warning" | "disabled";
  reason?: string | null;
}

export interface ComposePreviewRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  identity_version_id: IdentityVersionId;
  pattern_version_ids: PatternVersionId[];
  render_profile_id: RenderProfileId;
  seeds: number[];
  prompt?: string;
  negative_prompt?: string;
  idempotency_key?: string | null;
}

export interface ComposePreview {
  compose_plan_id: ComposePlanId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  identity_version_id: IdentityVersionId;
  pattern_version_ids: PatternVersionId[];
  render_profile_id: RenderProfileId;
  identity_version_checksum?: string | null;
  strategy_profile_id?: IdentityStrategyProfileId | null;
  strategy_profile_checksum?: string | null;
  pattern_version_checksums?: Record<string, string>;
  image_model_selection_id?: ImageModelSelectionId | null;
  image_execution_binding?: ImageExecutionBinding | null;
  execution_binding_checksum?: string | null;
  plan_checksum?: string;
  prompt?: string;
  negative_prompt?: string;
  matrix: Array<{ pattern_version_id: PatternVersionId; seed: number; item_key?: string }>;
  immutable: true;
  created_at: string;
}

export interface BatchItem {
  batch_item_id: BatchItemId;
  prompt_id: PromptId;
  run_id?: RunId | null;
  manifest_id?: ManifestId | null;
  pattern_version_id: PatternVersionId;
  identity_version_id: IdentityVersionId;
  seed: number;
  status: BatchItemStatus;
  output_version_id: OutputVersionId | null;
  source: OutputSourceMetadata;
  cancel_requested?: boolean;
}

export interface Batch {
  batch_id: BatchId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  compose_plan_id: ComposePlanId;
  status: BatchStatus;
  items: BatchItem[];
  total: number;
  completed: number;
  failed: number;
  cancelled: number;
  created_at: string;
  updated_at: string;
}

export type IdentityPackPage = CursorPage<IdentityPack>;
export type PatternPage = CursorPage<PatternDefinition>;
export type BatchPage = CursorPage<Batch>;
export type EvaluationPage = CursorPage<Evaluation>;
export type RevisionPage = CursorPage<Revision>;

export interface GalleryItem {
  gallery_id: GalleryId;
  output_version_id: OutputVersionId;
  asset_id: AssetId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  pattern_version_id?: PatternVersionId | null;
  decision?: OutputDecision | null;
  favorite: boolean;
  /** Server-issued canonical source facts used by Compare/Evaluation. */
  source_type?: CompareSourceType | null;
  source_id?: AssetId | OutputVersionId | RunId | PipelineStageRunId | PatternVersionId | OpaqueId | null;
  checksum?: string;
  backing_asset_id?: AssetId | null;
  backing_asset_checksum?: string | null;
  run_id?: RunId | null;
  stage_id?: string | null;
  manifest_id?: ManifestId | null;
  winner?: boolean;
  media_type?: "picture" | "video" | "audio" | null;
  mime_type?: string | null;
  thumbnail_url?: string | null;
  poster_url?: string | null;
  content_url?: string | null;
  width?: number | null;
  height?: number | null;
  duration_ms?: number | null;
  stage: "final" | "draft" | "character_replaced" | "repair" | "input" | "intermediate" | "trash" | "orphan";
  thumbnail_key?: string | null;
  created_at: string;
}

export type ComposePreviewResponse = ComposePreview;

export interface Gallery {
  gallery_id?: GalleryId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  items: GalleryItem[];
  next_cursor?: Cursor | null;
  has_more: boolean;
  compare_id?: CompareId | null;
}

/** Immutable server-resolved source facts. Array order participates in the
 * comparison checksum and must never be regenerated by the browser. */
export interface CompareSourceSnapshot {
  /** Gallery projection handle; canonical source facts do not depend on it. */
  gallery_id?: GalleryId | null;
  source_type: CompareSourceType;
  source_id: AssetId | OutputVersionId | RunId | PipelineStageRunId | PatternVersionId | OpaqueId;
  checksum: string;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  immutable: true;
  backing_asset_id?: AssetId | null;
  backing_asset_checksum?: string | null;
  output_version_id?: OutputVersionId | null;
  pipeline_output_id?: OutputId | null;
  run_id?: RunId | null;
  stage_id?: string | null;
  stage_index?: number | null;
  manifest_id?: ManifestId | null;
  pattern_version_id?: PatternVersionId | null;
  stage?: GalleryItem["stage"] | null;
  state?: "ready" | "quarantined" | "trashed" | "archived" | null;
  label?: string | null;
  media_type?: "picture" | "video" | "audio" | null;
  mime_type?: string | null;
  thumbnail_url?: string | null;
  poster_url?: string | null;
  content_url?: string | null;
  width?: number | null;
  height?: number | null;
  duration_ms?: number | null;
}

export interface Compare {
  compare_id: CompareId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  group_by: "pattern" | "seed" | "stage";
  /** Canonical ordered immutable source snapshots. */
  source_snapshots: CompareSourceSnapshot[];
  gallery_ids?: GalleryId[];
  comparison_checksum: string;
  winner_gallery_id?: GalleryId | null;
  winner?: CompareSourceSnapshot | null;
  winner_snapshot?: CompareSourceSnapshot | null;
  winner_source_snapshot?: CompareSourceSnapshot | null;
  evaluation_id?: EvaluationId | null;
  receipt_id?: CompareReceiptId | null;
  receipt_lineage?: CompareReceiptLineage | null;
  idempotency_key?: string | null;
  request_digest?: string | null;
  decision_sequence?: number;
  immutable: true;
  status?: "open" | "winner_saved";
  created_at: string;
  updated_at?: string | null;
}

export interface CompareReceiptLineage {
  receipt_id?: CompareReceiptId | null;
  evaluation_id?: EvaluationId | null;
  idempotency_key?: string;
  request_digest?: string | null;
  created_at?: string;
}

export type ComparisonSet = Compare;
export type Comparison = Compare;

export interface CompareCreateRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  gallery_ids?: GalleryId[];
  sources?: Array<{ source_type: "gallery" | "output_version" | "pipeline_output"; source_id: string }>;
  group_by: "pattern" | "seed" | "stage";
  idempotency_key?: string;
}

export interface CompareWinnerRequest {
  gallery_id?: GalleryId | null;
  winner?: { source_type: "gallery"; source_id: GalleryId };
  expected_comparison_checksum: string;
  idempotency_key: string;
  decision?: EvaluationDecision;
  score?: number | null;
  reason?: string | null;
  notes?: string | null;
  dimension?: Record<string, number>;
  dimensions?: Record<string, number>;
  tags?: string[];
}

export interface CompareWinnerReceipt {
  receipt_id: CompareReceiptId;
  compare_id: CompareId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  scope?: { workspace_id: WorkspaceId; project_id: ProjectId };
  evaluator_principal_id: PrincipalId;
  /** Optional server projection for the authenticated evaluator. */
  evaluator?: PrincipalId;
  gallery_ids: GalleryId[];
  source_snapshots: CompareSourceSnapshot[];
  comparison_checksum: string;
  expected_comparison_checksum: string;
  winner_gallery_id: GalleryId;
  winner_source_snapshot: CompareSourceSnapshot;
  winner_checksum?: string | null;
  winner?: CompareSourceSnapshot;
  winner_snapshot?: CompareSourceSnapshot;
  evaluation_id: EvaluationId | null;
  idempotency_key: string;
  request_digest: string;
  decision_sequence: number;
  immutable: true;
  created_at: string;
}

export type EvaluationReceipt = CompareWinnerReceipt;

export interface Evaluation {
  evaluation_id: EvaluationId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  stage?: string | null;
  decision: EvaluationDecision;
  score?: number | null;
  reason: string;
  dimension: Record<string, number>;
  tags: string[];
  evaluator: PrincipalId;
  source_snapshot: CompareSourceSnapshot;
  source_snapshots?: CompareSourceSnapshot[] | null;
  compare_id?: CompareId | null;
  winner_gallery_id?: GalleryId | null;
  comparison_checksum?: string | null;
  expected_comparison_checksum?: string | null;
  receipt_id?: CompareReceiptId | null;
  receipt_lineage?: CompareReceiptLineage | null;
  evaluator_principal_id?: PrincipalId;
  idempotency_key?: string | null;
  request_digest?: string | null;
  notes?: string | null;
  dimensions?: Record<string, number>;
  stage_id?: OpaqueId | null;
  winner_source_snapshot?: CompareSourceSnapshot | null;
  immutable?: true;
  updated_at?: string | null;
  winner: boolean;
  created_at: string;
}

export interface Revision {
  revision_id: RevisionId;
  parent_run_id: RunId;
  child_run_id: RunId;
  parent_manifest_id: ManifestId;
  child_manifest_id: ManifestId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  kind: RevisionKind;
  changes: Record<string, string | number | boolean | null>;
  seed_only: boolean;
  created_at: string;
}

export interface ManifestDiff {
  parent_manifest_id: ManifestId;
  child_manifest_id: ManifestId;
  changed: Record<string, { before: unknown; after: unknown }>;
  unchanged: string[];
  seed_only: boolean;
}

export interface AssistantModelCapability {
  model_id: AssistantModelId;
  server_issued: true;
  verification: "fake" | "configured" | "verified" | "blocked";
  label: string;
  capabilities: AssistantCapabilityName[];
  enabled: boolean;
  max_context_tokens?: number;
  /** Whether this model is the server-selected default for its provider. */
  default?: boolean;
  configured?: boolean;
  available?: boolean;
  status?: "available" | "configured" | "fake" | "needs_api_key" | "unavailable" | "blocked";
  /** Server-owned alias for managed runtimes; never a client-supplied command value. */
  served_alias?: string;
  runtime?: "llama_cpp" | "responses_api" | "codex_cli" | "openai_compatible" | "fake";
  quantization?: string;
  supports_reasoning?: boolean;
  supports_tools?: boolean;
  supports_image?: boolean;
  supports_audio?: boolean;
  mtp_supported?: boolean;
  mtp_mode?: "available" | "unavailable";
  reasoning_efforts?: AssistantReasoningEffort[];
  default_reasoning_effort?: AssistantReasoningEffort;
  reasoning_effort?: AssistantReasoningEffort;
}

export interface ImageAvailabilityIssue {
  code: string;
  message: string;
  action?: string;
  retryable: boolean;
}

export type ImageGenerationTransport = "browser" | "api" | "local";

export interface ImageModelSelection {
  image_model_selection_id: string;
  engine_id: string;
  family_id: string;
  model_id: string;
  label: string;
  executor_kind: "remote_image" | "comfy";
  /** Server-owned execution boundary for this selection. */
  transport: ImageGenerationTransport;
  /** Stable provider grouping shared by browser and API alternatives. */
  provider_family: string | null;
  /** Exactly one primary selection may be true per provider family. */
  default_for_provider: boolean;
  max_input_assets: number;
  max_reference_assets: number;
  structured_capabilities: ImageStructuredCapabilities;
  controls: Record<string, unknown>[];
  defaults: Record<string, unknown>;
  available: boolean;
  issues: ImageAvailabilityIssue[];
  /** Generic references may require a separate metered acknowledgement. */
  generic_reference_requires_metered_confirmation?: boolean;
  /** Server-owned policy for every operation using this native selection. */
  requires_metered_confirmation?: boolean;
}

export interface ImageGenerationCatalog {
  selections: ImageModelSelection[];
  engines: Record<string, unknown>[];
  families: Record<string, unknown>[];
  models: Record<string, unknown>[];
  controls: Record<string, unknown>[];
  defaults: Record<string, unknown>;
  available: boolean;
  issues: ImageAvailabilityIssue[];
  /** Optional catalog-wide policy projection for compatibility. */
  requires_metered_confirmation?: boolean;
  /** Provider-aware defaults; selection flags remain authoritative. */
  provider_defaults?: Record<string, string>;
  /** Optional server-selected family for selector-less new operations. */
  preferred_provider_family?: string | null;
  server_time: string;
}

export type AssistantProviderKind = "remote_api" | "local_openai" | "cli" | "fake";
export type AssistantReasoningEffort = "none" | "low" | "medium" | "high" | "xhigh" | "max";

export interface AssistantProviderCapability {
  provider_id: AssistantProviderId;
  server_issued: true;
  label: string;
  /** Provider execution boundary.  UI must not infer labels from this value. */
  provider_kind: AssistantProviderKind;
  /** Deprecated transport projection retained for clients that still read it. */
  kind?: "fake" | "local" | "remote";
  enabled: boolean;
  models: AssistantModelCapability[];
  /** Whether this provider is the server-selected default for new jobs. */
  default?: boolean;
  configured?: boolean;
  available?: boolean;
  verification?: "fake" | "configured" | "verified" | "blocked";
  status?: "available" | "configured" | "fake" | "needs_api_key" | "unavailable" | "blocked";
  requires_credential?: boolean;
  requires_external_egress?: boolean;
  managed_runtime?: boolean;
  supports_cost_budget?: boolean;
  reasoning_efforts?: AssistantReasoningEffort[];
  default_reasoning_effort?: AssistantReasoningEffort;
  reasoning_effort?: AssistantReasoningEffort;
  /** Server-owned immutable bundles selectable by purpose. Strip display labels when sending a job request. */
  version_refs: AssistantCapabilityVersionRefs[];
  evidence: {
    verification: "fake" | "configured" | "verified" | "blocked";
    source: "registry" | "operator" | "runtime";
    observed_at?: string;
    capability_ids?: CapabilityId[];
    configured?: boolean;
    available?: boolean;
    status?: "available" | "configured" | "fake" | "needs_api_key" | "unavailable" | "blocked";
  };
}

export interface AssistantCapabilitiesResponse {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  providers: AssistantProviderCapability[];
  verified_at: string;
}

export interface SystemInstructionRef {
  system_instruction_version_id: SystemInstructionVersionId;
  version: number;
  checksum: string;
}

export interface FewShotSetRef {
  few_shot_set_version_id: FewShotSetVersionId;
  version: number;
  checksum: string;
}

export interface OutputFormatRef {
  output_format_version_id: OutputFormatVersionId;
  version: number;
  checksum: string;
  purpose: AssistantPurpose;
}

export interface AssistantVersionRefs {
  system_instruction: SystemInstructionRef;
  few_shot_set: FewShotSetRef;
  output_format: OutputFormatRef;
}

export interface AssistantCapabilityVersionRefs {
  purpose: AssistantPurpose;
  system_instruction: SystemInstructionRef & { label: string };
  few_shot_set: FewShotSetRef & { label: string };
  output_format: OutputFormatRef & { label: string };
}

export interface AssistantContextRef {
  source_type: "asset" | "output_version" | "identity_version" | "pattern_version";
  source_id: AssetId | OutputVersionId | IdentityVersionId | PatternVersionId;
  role: "reference" | "control" | "subject" | "style" | "pose" | "source";
  label: string;
}

export interface PromptGenerationRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  media: AssistantMedia;
  purpose: AssistantPurpose;
  intent: string;
  context_refs: AssistantContextRef[];
  consent: AssistantConsent;
  required_capabilities: AssistantCapabilityName[];
  version_refs: AssistantVersionRefs;
  idempotency_key: string;
  timeout_ms?: number;
}

/**
 * Explicit provider-egress and budget consent.  Credential-bearing remote
 * providers require external_egress=true; only providers advertising
 * supports_cost_budget require a positive max_cost_micros.  Local and CLI
 * runtime metadata is resolved server-side and never carries a secret.
 */
export interface AssistantConsent {
  approved: boolean;
  external_egress: boolean;
  max_cost_micros?: number;
}

export interface PromptGenerationJob {
  prompt_generation_job_id: PromptGenerationJobId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  media: AssistantMedia;
  purpose: AssistantPurpose;
  status: PromptGenerationStatus;
  attempt: number;
  max_attempts: number;
  recovery_count: number;
  cancel_requested: boolean;
  claimed_by?: WorkerId | null;
  lease_expires_at?: string | null;
  cancellation_requested_at?: string | null;
  last_recovered_at?: string | null;
  version_refs: AssistantVersionRefs;
  input_checksum: string;
  idempotency_key: string;
  prompt_draft_id?: PromptDraftId | null;
  error?: { code: "provider_error" | "malformed_output" | "timeout" | "cancelled" | "capability_denied" | "validation_error"; message: string; retryable: boolean } | null;
  created_at: string;
  updated_at: string;
}

export interface PromptGenerationJobPage {
  items: PromptGenerationJob[];
  next_cursor: Cursor | null;
}

export interface H3BasePromptContent {
  kind: "h3_base";
  mode: "T2VA" | "I2VA" | "FL2VA" | "L2VA";
  alignment_instruction?: string;
  integrated_multimodal_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export interface H3ReferencePromptContent {
  kind: "h3_reference";
  subject_definitions: Array<{ label: string; description: string }>;
  summary: string;
  retention_analysis: string;
  detailed_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export type WorkflowSemanticField = "named_input" | "reference_binding" | "stage" | "variation" | "strength" | "denoise" | "seed";
export type WorkflowSemanticValue = string | number | boolean | null | string[];

export interface WorkflowSemanticDiff {
  field: WorkflowSemanticField;
  name?: string;
  before: WorkflowSemanticValue;
  after: WorkflowSemanticValue;
}

export interface WorkflowProposal {
  workflow_proposal_id: WorkflowProposalId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  prompt_draft_id: PromptDraftId;
  prompt_revision_id: PromptRevisionId;
  parent_prompt_revision_id: PromptRevisionId | null;
  context_refs: AssistantContextRef[];
  context_checksum: string;
  workflow_selector_id: WorkflowSelectorId;
  operation: "generate" | "rerun" | "repair";
  status: WorkflowProposalStatus;
  semantic_diff: WorkflowSemanticDiff[];
  proposal_checksum: string;
  confirmed_by?: PrincipalId | null;
  confirmed_at?: string | null;
  rejection_reason?: string | null;
  compose_plan_id?: ComposePlanId | null;
  batch_id?: BatchId | null;
  run_ids?: RunId[];
  created_at: string;
  updated_at: string;
}

export interface WorkflowProposalCreateRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  prompt_draft_id: PromptDraftId;
  prompt_revision_id: PromptRevisionId;
  parent_prompt_revision_id: PromptRevisionId | null;
  context_refs: AssistantContextRef[];
  context_checksum: string;
  workflow_selector_id: WorkflowSelectorId;
  operation: "generate" | "rerun" | "repair";
  semantic_diff: WorkflowSemanticDiff[];
  idempotency_key: string;
}

export interface WorkflowProposalConfirmRequest {
  proposal_checksum: string;
  idempotency_key: string;
}

export interface WorkflowProposalRejectRequest {
  reason: string;
  idempotency_key: string;
}

export type WorkflowProposalApplyRequest = WorkflowProposalConfirmRequest;

export type H3Kind = "h3_base" | "h3_reference";
export type H3Mode = "T2VA" | "I2VA" | "FL2VA" | "L2VA";

export interface H3GuideRevision {
  h3_guide_revision_id: H3GuideRevisionId;
  guide_type: "base" | "reference";
  version: number;
  source: "minimax-h3-official-base" | "minimax-h3-official-reference";
  source_checksum: string;
  status: "active" | "superseded";
  retrieved_at: string;
  created_at: string;
}

export interface H3AssetBinding {
  source_type: "asset" | "output_version";
  source_id: AssetId | OutputVersionId;
  /** Immutable source snapshot verified by the scoped asset/output resolver. */
  source_checksum: string;
  media_type: "picture" | "video" | "audio";
  label: string;
  role: "first_frame" | "last_frame" | "reference" | "audio";
}

export type H3WorkflowControlName =
  | "variation" | "strength" | "denoise" | "seed" | "reference_strength"
  | "pipeline_preset" | "stage_settings" | "model" | "adapter" | "h3_upscale";
export interface H3StageSettings {
  stage: "composition" | "identity_replace" | "repair";
  enabled: boolean;
  strength: number | null;
  denoise: number | null;
  generation_model_id: GenerationModelId | null;
  adapter_id: WorkflowAdapterId | null;
}
export interface H3WorkflowControls {
  variation: number | null;
  strength: number | null;
  denoise: number | null;
  seed: number | null;
  reference_strength: number | null;
  pipeline_preset_id: PipelinePresetId | null;
  generation_model_id: GenerationModelId | null;
  adapter_id: WorkflowAdapterId | null;
  /** Canonical video length in seconds; the worker snaps it to the official 17k+5 frame grid. */
  duration_seconds: number | null;
  /** LoraLoaderModelOnly.strength_model; only meaningful together with adapter_id. */
  adapter_strength: number | null;
  /** Server-owned MiniMax H3 2× latent upscale intent; defaults to disabled. */
  h3_upscale: { enabled: boolean };
  stage_settings: H3StageSettings[];
}

interface H3PlanCommon {
  h3_plan_id: H3PlanId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  h3_guide_revision_id: H3GuideRevisionId;
  status: "draft" | "previewed" | "validated" | "applied";
  natural_request: string;
  asset_bindings: H3AssetBinding[];
  workflow_controls: H3WorkflowControls;
  plan_checksum: string;
  created_at: string;
  updated_at: string;
  prompt_draft_id?: PromptDraftId | null;
  prompt_draft_revision_id?: PromptRevisionId | null;
  prompt_draft_revision_checksum?: string | null;
  prompt_draft_linked?: boolean;
}

export interface H3BasePlan extends H3PlanCommon {
  kind: "h3_base";
  mode: H3Mode;
  alignment_instruction: string | null;
  integrated_multimodal_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export interface H3SubjectDefinition { label: string; description: string }

export interface H3ReferencePlan extends H3PlanCommon {
  kind: "h3_reference";
  section_order: ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"];
  subject_definitions: H3SubjectDefinition[];
  summary: string;
  retention_analysis: string;
  detailed_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export type H3Plan = H3BasePlan | H3ReferencePlan;

export interface H3PlanJob {
  h3_job_id: H3JobId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  kind: H3Kind;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  workflow_controls: H3WorkflowControls;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  h3_plan_id: H3PlanId | null;
  error_code: string | null;
  created_at: string;
  updated_at: string;
  prompt_draft_revision_id?: PromptRevisionId | null;
  prompt_draft_revision_checksum?: string | null;
  prompt_draft_linked?: boolean;
}

export interface H3PlanJobCreateRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  kind: H3Kind;
  mode?: H3Mode | null;
  natural_request: string;
  asset_bindings: H3AssetBinding[];
  workflow_controls: H3WorkflowControls;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  h3_guide_revision_id: H3GuideRevisionId;
  idempotency_key: string;
}

export interface H3Preview {
  h3_preview_id: H3PreviewId | null;
  h3_plan_id: H3PlanId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  kind: H3Kind;
  output_format: "plain_text";
  exact_output: string;
  validated_plan_checksum: string;
  h3_guide_revision_id: H3GuideRevisionId;
  validation_state: "pending" | "valid" | "invalid";
  created_at: string;
}

export interface H3ValidationError { code: string; field: string; message: string }
export interface H3Validation {
  h3_validation_id: H3ValidationId;
  h3_preview_id: H3PreviewId;
  valid: boolean;
  errors: H3ValidationError[];
  /** Checksum of the typed content actually validated. */
  internal_plan_checksum: string;
  h3_guide_revision_id: H3GuideRevisionId;
  validator_version: string;
  validated_at: string;
}

export interface H3Revision {
  h3_revision_id: H3RevisionId;
  h3_plan_id: H3PlanId;
  h3_preview_id: H3PreviewId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  revision: number;
  parent_revision_id: H3RevisionId | null;
  reuse_source_revision_id: H3RevisionId | null;
  kind: H3Kind;
  asset_bindings: H3AssetBinding[];
  output_format: "plain_text";
  exact_output: string;
  output_checksum: string;
  internal_plan_checksum: string;
  provider_id: AssistantProviderId;
  model_id: AssistantModelId;
  h3_guide_revision_id: H3GuideRevisionId;
  immutable: true;
  created_at: string;
}

export interface H3Application {
  h3_application_id: H3ApplicationId;
  h3_revision_id: H3RevisionId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  workflow_selector_id: WorkflowSelectorId;
  workflow_proposal_id: WorkflowProposalId;
  status: "awaiting_confirmation" | "confirmed" | "rejected";
  run_id: RunId | null;
  created_at: string;
  confirmed_at: string | null;
  proposal_checksum: string;
  semantic_diff: {
    keep: Array<"prompt" | "reference_binding" | "workflow_selector" | "guide_revision" | "workflow_controls">;
    change: Array<"prompt" | "reference_binding" | "workflow_selector" | "guide_revision" | "workflow_controls">;
  };
  named_inputs: Record<string, string | number | boolean>;
  reference_bindings: Record<string, AssetId | OutputVersionId>;
  /** Immutable checksum-pinned binding snapshot propagated into the execution manifest. */
  asset_bindings: H3AssetBinding[];
  workflow_controls: H3WorkflowControls;
}

export interface H3VerifiedSelector {
  workflow_selector_id: WorkflowSelectorId;
  label: string;
  workflow_version_id: WorkflowVersionId;
  render_profile_id: RenderProfileId;
  verification: "verified";
  enabled: true;
  /** True only for an immutable, verified H3 default with a live model. */
  preferred?: boolean;
  preferred_generation_model_id?: GenerationModelId;
  control_registry: {
    supported_controls: H3WorkflowControlName[];
    pipeline_preset_ids: PipelinePresetId[];
    model_ids: GenerationModelId[];
    adapter_ids: WorkflowAdapterId[];
    adapter_options?: Array<{ id: WorkflowAdapterId; label: string }>;
    model_options?: Array<{ id: GenerationModelId; label: string }>;
    stage_controls: Array<{
      stage: "composition" | "identity_replace" | "repair";
      supported_controls: Array<"enabled" | "strength" | "denoise" | "model" | "adapter">;
      model_ids: GenerationModelId[];
      adapter_ids: WorkflowAdapterId[];
    }>;
    semantic_presets?: Array<{
      id: PipelinePresetId;
      kind: "character_swap";
      label: string;
      adapter_id: WorkflowAdapterId;
      generation_model_id: GenerationModelId;
      default_strength: number;
      recommended_duration_seconds: number;
      source_audio_preserved: boolean;
    }>;
  };
}

export interface H3CapabilitiesResponse {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  guides: H3GuideRevision[];
  verified_selectors: H3VerifiedSelector[];
  verified_at: string;
}

export interface H3HistoryPage { items: H3Revision[]; next_cursor: Cursor | null }
export interface H3HistoryQuery { plan_id?: H3PlanId; cursor?: Cursor; limit?: number }
export interface H3IdempotentRequest { idempotency_key: string }
export interface H3ValidationRequest extends H3IdempotentRequest {
  /** Typed edits only; the server renders the official exact plain-text output. */
  content?: H3BasePromptContent | H3ReferencePromptContent;
  /** Optimistic-concurrency guard; stale values return HTTP 409. */
  expected_plan_checksum?: string | null;
}
export interface H3RevisionCreateRequest extends H3IdempotentRequest {
  exact_output?: string;
  content?: H3BasePromptContent | H3ReferencePromptContent;
  /** Use H3Validation.validated_plan_checksum after validating a typed edit. */
  expected_plan_checksum?: string | null;
}
export interface H3ApplyRequest extends H3IdempotentRequest { workflow_selector_id: WorkflowSelectorId }
export interface H3ConfirmRequest extends H3IdempotentRequest { proposal_checksum: string }
export interface H3ReuseRequest extends H3IdempotentRequest { provider_id?: AssistantProviderId; model_id?: AssistantModelId }

export type PipelineStageType =
  | "composition" | "identity_replace" | "img2img" | "inpaint"
  | "repair" | "upscale" | "external_handoff" | "custom";
export type PipelineRefType = "asset" | "output" | "pattern" | "identity" | "manifest";

export interface PipelineCrop {
  x: number;
  y: number;
  width: number;
  height: number;
}
export type PipelineSettingScalar = string | number | boolean | null;
export type PipelineSettingValue = PipelineCrop | PipelineSettingScalar | PipelineSettingScalar[];
export interface PipelineSettings {
  crop?: PipelineCrop | null;
  skip_optional_stages?: Array<1 | 2 | 3>;
  pin_intermediate?: Array<1 | 2 | 3>;
  [key: string]: PipelineSettingValue | undefined;
}

export interface PipelineBinding {
  ref_type: PipelineRefType;
  ref_id: AssetId | PipelineOutputId | PatternVersionId | IdentityVersionId | ManifestId;
  checksum: string;
  role: string | null;
}

/** Browser-owned style reuse intent; checksum and backing Asset stay server-owned. */
export type PipelineStyleSourceType = "asset" | "output_version" | "pattern_version";
export type PipelineStyleMode = "keep" | "change";
export interface PipelineStyleSource {
  source_type: PipelineStyleSourceType;
  source_id: AssetId | OutputVersionId | PatternVersionId;
  weight: number;
  mode: PipelineStyleMode;
}

/** Immutable style pin resolved by the server and returned with aggregates. */
export interface PipelineStyleBinding {
  style_source_type: PipelineStyleSourceType;
  style_source_id: AssetId | OutputVersionId | PatternVersionId;
  style_source_checksum: string;
  style_asset_id?: AssetId | null;
  style_asset_checksum?: string | null;
  style_weight: number;
  style_mode: PipelineStyleMode;
}

/** Browser-owned Character Identity reuse intent; checksums stay server-side. */
export type PipelineIdentityMode = "keep" | "change";
export interface PipelineIdentitySource {
  source_type: "identity_version";
  source_id: IdentityVersionId;
  mode: PipelineIdentityMode;
}

/** One immutable Asset checksum included in a resolved identity binding. */
export interface PipelineIdentityAssetBinding {
  asset_id: AssetId;
  checksum: string;
  role?: "reference" | "mask" | "lora";
  source_role?: "primary" | "secondary" | "face" | "body" | "outfit" | "reference" | "style" | "pose" | "control" | "mask";
}

/** Server-owned scoped Identity Version pin persisted on Runs and Manifests. */
export interface PipelineIdentityBinding {
  source_type: "identity_version";
  identity_version_id: IdentityVersionId;
  identity_version_checksum: string;
  backing_assets: PipelineIdentityAssetBinding[];
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  ready: true;
  binding_checksum: string;
}

export interface PipelineStageContract {
  stage_id: OpaqueId;
  stage_index: 1 | 2 | 3;
  stage_type: PipelineStageType;
  adapter: string;
  workflow_definition_version: WorkflowVersionId;
  inputs: string[];
  outputs: string[];
  bindings: Record<string, unknown>;
  constraints: Record<string, string | number | boolean | null | string[]>;
  capability_requirements: string[];
  retry_policy: { max_attempts?: number; backoff_seconds?: number; quarantine_after?: number };
  optional: boolean;
  required: boolean;
}

export interface PipelineCasRef {
  asset_id: AssetId;
  checksum: string;
  storage_key: string;
  kind: "source" | "intermediate" | "final" | "output";
  stage_run_id: PipelineStageRunId | null;
  pinned: boolean;
  metadata: Record<string, unknown>;
}

export interface PipelineIntermediate {
  output_id: PipelineOutputId;
  asset_id: AssetId;
  checksum: string;
  stage_run_id: PipelineStageRunId;
  manifest_id: ManifestId;
  kind: "intermediate" | "final";
  source_output_id: PipelineOutputId | null;
  pinned: boolean;
  cas_ref: PipelineCasRef;
}

export type PipelineStageRunStatus =
  | "queued" | "claimed" | "running" | "succeeded" | "failed"
  | "cancelled" | "quarantined" | "skipped" | "invalidated";

export interface PipelineStageRun {
  stage_run_id: PipelineStageRunId;
  pipeline_run_id: PipelineRunId;
  run_id: RunId;
  stage_index: 1 | 2 | 3;
  stage_type: PipelineStageType;
  contract: PipelineStageContract;
  input_refs: PipelineBinding[];
  output_refs: PipelineIntermediate[];
  manifest_id: ManifestId | null;
  status: PipelineStageRunStatus;
  attempt: number;
  fencing_token: number;
  lease_owner: WorkerId | null;
  lease_expires_at: string | null;
  cancel_requested: boolean;
  error_code: string | null;
  error_detail: string | null;
  skipped: boolean;
  pinned_intermediate: boolean;
  reused_from_stage_run_id: PipelineStageRunId | null;
  invalidated_reason: string | null;
}

export interface PipelinePlan {
  pipeline_id: PipelineId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  pattern_ref: PipelineBinding;
  /** Optional server-owned checksum-pinned style reuse. */
  style_binding?: PipelineStyleBinding | null;
  stage_contracts: [PipelineStageContract, PipelineStageContract, PipelineStageContract];
  idempotency_key: string;
  plan_checksum: string;
  created_at: string;
  name: string;
}

export type PipelineRunStatus = "draft" | "queued" | "running" | "succeeded" | "failed" | "cancelled" | "quarantined";
export interface PipelineRun {
  pipeline_run_id: PipelineRunId;
  run_id: RunId;
  pipeline_id: PipelineId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  identity_source: PipelineIdentitySource;
  identity_binding: PipelineIdentityBinding;
  /** Optional server-owned checksum-pinned style reuse. */
  style_binding?: PipelineStyleBinding | null;
  status: PipelineRunStatus;
  stage_runs: PipelineStageRun[];
  parent_run_id: RunId | null;
  invalidation_from_stage: 1 | 2 | 3 | null;
  invalidated_stage_indices: Array<1 | 2 | 3>;
  idempotency_key: string;
  request_checksum: string;
  seed: number | null;
  settings: PipelineSettings;
  cancel_requested: boolean;
  final_output_ref: PipelineIntermediate | null;
  created_at: string;
}
export type PipelinePlanPage = CursorPage<PipelinePlan>;
export type PipelineRunPage = CursorPage<PipelineRun>;

export type PipelineInvalidationReason =
  | "pattern" | "composition" | "asset" | "identity" | "character" | "polish"
  | "repair" | "workflow" | "profile" | "seed" | "upstream_changed" | "settings_changed";
export interface PipelineInvalidation {
  pipeline_run_id: PipelineRunId;
  from_stage: 1 | 2 | 3;
  affected_stage_run_ids: PipelineStageRunId[];
  invalidated_stage_indices: Array<1 | 2 | 3>;
  retained_intermediates: PipelineIntermediate[];
  reason: PipelineInvalidationReason;
  invalidation_checksum: string;
  created_at: string;
}

export type PipelineRerunMode = "from_stage" | "seed_only" | "settings_only";
export interface PipelineRerunRequest {
  from_stage: 1 | 2 | 3;
  mode: PipelineRerunMode;
  identity_source?: PipelineIdentitySource | null;
  seed?: number | null;
  settings?: PipelineSettings;
  skip_optional_stages: Array<1 | 2 | 3>;
  pin_intermediate: Array<1 | 2 | 3>;
  expected_stage_checksums: Partial<Record<"1" | "2" | "3", string>>;
  idempotency_key: string;
}

export interface PipelinePlanCreateRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  pattern_ref: PipelineBinding;
  /** Browser sends intent only; the server resolves checksum/backing Asset. */
  style_source?: PipelineStyleSource | null;
  stage_contracts: [PipelineStageContract, PipelineStageContract, PipelineStageContract];
  name: string;
  idempotency_key: string;
}
export interface PipelineRunCreateRequest {
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  identity_source: PipelineIdentitySource;
  seed?: number | null;
  settings?: PipelineSettings;
  skip_optional_stages: Array<1 | 2 | 3>;
  pin_intermediate: Array<1 | 2 | 3>;
  idempotency_key: string;
}

/** Immutable stage manifest carrying the resolved Character Identity pin. */
export interface PipelineManifest {
  manifest_id: ManifestId;
  run_id: RunId;
  pipeline_run_id: PipelineRunId;
  stage_run_id: PipelineStageRunId;
  stage_index: 1 | 2 | 3;
  stage_type: PipelineStageType;
  parent_manifest_id: ManifestId | null;
  /** Present on newer stage manifests; Stage 1 remains identity-neutral. */
  identity_source?: PipelineIdentitySource | null;
  identity_binding?: PipelineIdentityBinding | null;
  execution_manifest: Record<string, unknown>;
  style_binding?: PipelineStyleBinding | null;
  input_refs: Array<PipelineBinding | PipelineIntermediate>;
  output_refs: PipelineIntermediate[];
  parameters: Record<string, unknown>;
  crop: PipelineCrop | null;
  created_at: string;
  manifest_checksum: string;
}
export interface PipelineInvalidationRequest {
  from_stage: 1 | 2 | 3;
  reason: PipelineInvalidationReason;
  expected_run_checksum: string;
  idempotency_key: string;
}
export interface PipelineLineage {
  pipeline_run_id: PipelineRunId;
  run_id: RunId;
  stages: [PipelineStageRun, PipelineStageRun, PipelineStageRun];
  final_output: PipelineIntermediate | null;
}

export interface StructuredCommandSourceRef {
  source_type: SourceType;
  source_ref_version_id: OpaqueId;
  checksum: string;
  role?: string | null;
}

export type HandoffPreviewId = `hpr_${string}`;
export type HandoffReceiptId = `hrec_${string}`;
export type HandoffImportId = `imp_${string}`;
export type CaseBundleId = `bun_${string}`;
export type CaseBundleEntryId = `cbe_${string}`;
export type CaseImportPreviewId = `cip_${string}`;
export type CaseReceiptId = `crec_${string}`;
export type CaseImportId = `cimp_${string}`;

export interface HandoffPreview {
  preview_id: HandoffPreviewId;
  command: StructuredCommand;
  command_digest: string;
  source_checksums: string[];
  bundle: Record<string, unknown>;
  expires_at: string | null;
  created_at: string;
}

export type HandoffReceiptAction = "confirm" | "reject" | "rollback";
export type HandoffReceiptStatus = "confirmed" | "rejected" | "rolled_back";

export interface HandoffReceipt {
  receipt_id: HandoffReceiptId;
  command_id: OpaqueId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  principal_id: PrincipalId;
  action: HandoffReceiptAction;
  status: HandoffReceiptStatus;
  command_digest: string;
  idempotency_key: string;
  source_checksums: string[];
  reason: string | null;
  imported_asset_id: AssetId | null;
  parent_receipt_id: HandoffReceiptId | null;
  created_at: string;
}

export interface HandoffImportRecord {
  import_id: HandoffImportId;
  receipt_id: HandoffReceiptId;
  command_id: OpaqueId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  asset_id: AssetId;
  checksum: string;
  mime_type: string;
  byte_size: number;
  status: "imported" | "rolled_back";
  created_at: string;
  rolled_back_at: string | null;
}

export interface RetrievalQuery {
  text?: string | null;
  decision?: OutputDecision | OutputDecision[] | null;
  score_min?: number | null;
  score_max?: number | null;
  reason?: string | null;
  tags?: string[];
  tag_mode?: "any" | "all";
  dimensions?: Record<string, number>;
  workflow_key?: string | null;
  workflow_version?: string | null;
  model_checksums?: string[];
  seed?: number | null;
  created_after?: string | null;
  created_before?: string | null;
  stage?: string | null;
  pattern_id?: PatternId | null;
  identity_id?: IdentityPackId | null;
  parameters?: Record<string, string | number | boolean | null>;
  include_quarantined?: boolean;
  limit?: number;
  cursor?: string | null;
  order?: "asc" | "desc";
}

export interface RetrievalCaseSummary {
  case_id: EvaluationId | OutputVersionId | OutputId | AssetId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  evaluation_id: EvaluationId | null;
  output_version_id: OutputVersionId | null;
  output_id: OutputId | null;
  asset_id: AssetId | null;
  run_id: RunId | null;
  manifest_id: ManifestId | null;
  decision: OutputDecision | null;
  score: number | null;
  reason: string | null;
  dimensions: Record<string, number>;
  tags: string[];
  workflow_key: string | null;
  workflow_version: string | null;
  model_checksums: string[];
  seed: number | null;
  stage: string | null;
  pattern_id: PatternId | null;
  identity_id: IdentityPackId | null;
  parameters: Record<string, string | number | boolean | null>;
  status: "succeeded" | "failed" | "cancelled" | "quarantined";
  created_at: string;
  provenance?: {
    workflow_label: string;
    workflow_version_label: string;
    model_label: string;
    stage_label: string;
    pattern_label: string;
    identity_label: string;
  };
}

export interface RetrievalSearchPage {
  items: RetrievalCaseSummary[];
  next_cursor: string | null;
  query_digest: string;
  total: number;
  as_of: string;
}

export interface AnalyticsRollup {
  group_by: "overall" | "workflow" | "model" | "tag" | "dimension" | "parameter" | "stage" | "decision";
  key: string;
  case_count: number;
  success_count: number;
  failure_count: number;
  cancelled_count: number;
  quarantined_count: number;
  accepted_count: number;
  accepted_denominator: number;
  acceptance_rate: number | null;
  average_score: number | null;
  decision_counts: Partial<Record<OutputDecision, number>>;
}

export interface AnalyticsReport {
  definition_version: "analytics.v1";
  accepted_denominator_definition: string;
  query_digest: string;
  as_of: string;
  sample_size: number;
  status_buckets: Record<"succeeded" | "failed" | "cancelled" | "quarantined", number>;
  rollups: AnalyticsRollup[];
}

export type CaseBundlePolicy = "metadata_only" | "cas_bytes";

export interface CaseSourceRef {
  source_type: SourceType;
  source_ref_version_id: OpaqueId;
  checksum: string;
  role: string | null;
}

export interface CaseBundleEntry {
  entry_id: CaseBundleEntryId;
  source_ref: CaseSourceRef;
  metadata: Record<string, unknown>;
  byte_size: number | null;
  content_base64: string | null;
}

export interface CaseBundle {
  schema_version: "1.0";
  compatibility: "generation-studio/case-bundle/1";
  bundle_id: CaseBundleId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  principal_id: PrincipalId;
  policy: CaseBundlePolicy;
  idempotency_key: string;
  entries: CaseBundleEntry[];
  created_at: string;
  expires_at: string | null;
  canonical_digest: string;
}

export interface CaseScopeRemap {
  source_workspace_id: WorkspaceId;
  source_project_id: ProjectId;
  source_principal_id: PrincipalId;
  target_workspace_id: WorkspaceId;
  target_project_id: ProjectId;
  target_principal_id: PrincipalId;
  id_map: Record<string, string>;
}

export interface CaseImportEntry {
  source_entry_id: CaseBundleEntryId;
  source_ref: CaseSourceRef;
  metadata: Record<string, unknown>;
  byte_size: number | null;
  content_base64: string | null;
  target_workspace_id: WorkspaceId;
  target_project_id: ProjectId;
}

export interface CaseImportPreview {
  preview_id: CaseImportPreviewId;
  bundle_id: CaseBundleId;
  bundle_digest: string;
  operation_digest: string;
  target_workspace_id: WorkspaceId;
  target_project_id: ProjectId;
  target_principal_id: PrincipalId;
  remap: CaseScopeRemap;
  entries: CaseImportEntry[];
  created_at: string;
  expires_at: string | null;
}

export interface CaseReceipt {
  receipt_id: CaseReceiptId;
  action: "confirm" | "rollback";
  status: "confirmed" | "rolled_back";
  bundle_id: CaseBundleId;
  bundle_digest: string;
  operation_digest: string;
  idempotency_key: string;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  principal_id: PrincipalId;
  imported_record_ids: CaseImportId[];
  parent_receipt_id: CaseReceiptId | null;
  created_at: string;
}

export interface CaseImportRecord {
  import_id: CaseImportId;
  receipt_id: CaseReceiptId;
  bundle_id: CaseBundleId;
  source_entry_id: CaseBundleEntryId;
  asset_id: AssetId;
  checksum: string;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  principal_id: PrincipalId;
  byte_size: number | null;
  status: "imported" | "rolled_back";
  created_at: string;
  rolled_back_at: string | null;
}

export interface StructuredCommandConstraints {
  keep?: string[];
  change?: string[];
  weights?: Record<string, number>;
}

export interface StructuredCommand {
  schema_version: "1.0";
  command_id: OpaqueId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  principal_id: PrincipalId;
  command_type: "generate" | "reroll" | "repair" | "import_asset" | "handoff";
  source_refs: StructuredCommandSourceRef[];
  constraints: StructuredCommandConstraints;
  idempotency_key: string;
  return_mode: "json" | "redirect" | "sse";
  input_checksum: string;
  status: StructuredCommandStatus;
  expires_at?: string | null;
  receipt_id?: OpaqueId | null;
}

export interface OutputVersion {
  schema_version: "1.0";
  output_id: OutputId;
  output_version_id: OutputVersionId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  asset_id: AssetId;
  run_id: RunId;
  manifest_id: ManifestId;
  version: number;
  checksum: string;
  immutable: true;
  decision?: OutputDecision | null;
  winner?: boolean;
  notes?: string | null;
  provenance_json?: Record<string, unknown>;
  created_at: string;
  expires_at?: string | null;
}

export interface SseEventData {
  run_id?: RunId;
  asset_id?: AssetId;
  batch_id?: BatchId;
  prompt_generation_job_id?: PromptGenerationJobId;
  prompt_draft_id?: PromptDraftId;
  prompt_revision_id?: PromptRevisionId;
  workflow_proposal_id?: WorkflowProposalId;
  status?: RunStatus | PromptGenerationStatus | WorkflowProposalStatus | "edited" | "validated";
  progress?: number;
  message?: string;
}

export interface SseEvent<T = SseEventData> {
  id: Cursor;
  cursor: Cursor;
  type:
    | "job.created" | "job.status" | "job.progress" | "job.output" | "job.error" | "run.status" | "asset.created"
    | "asset.ingested" | "identity.version.published" | "pattern.version.promoted" | "batch.status"
    | "evaluation.created" | "revision.created" | "assistant.job.status" | "prompt.draft.ready"
    | "prompt.revision.created" | "workflow.proposal.created" | "workflow.proposal.confirmed"
    | "workflow.proposal.rejected" | "workflow.proposal.applied";
  occurred_at: string;
  job_id?: RunId;
  data: T;
}

export interface SseCursorPage<T = unknown> {
  events: Array<SseEvent<T>>;
  next_cursor?: Cursor;
  has_more: boolean;
}

export const RUN_STATUSES: readonly RunStatus[] = [
  "draft", "queued", "claimed", "running", "output_pending", "succeeded",
  "failed", "cancelled", "quarantined",
] as const;

export const API_VERSION = "2026-08-08" as const;
