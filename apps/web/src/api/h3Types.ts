import type { H3ProductionClient } from "./h3ProductionClient";
import type { AssistantCapability, AssistantRuntime } from "./llmTypes";
import type { H3DirectorDraft } from "./h3Draft";

export type H3Kind = "base" | "reference";
export type H3Mode = "T2VA" | "I2VA" | "FL2VA" | "L2VA";
export type H3JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export type H3PlanStatus = "draft" | "previewed" | "validated" | "applied";
export type H3ValidationState = "pending" | "valid" | "invalid";
export type H3ApplicationStatus = "awaiting_confirmation" | "confirmed" | "rejected";
export type H3AssetRole = "first_frame" | "last_frame" | "reference" | "audio";
export type H3AssetMedia = "picture" | "video" | "audio";
export type H3ReferenceLabel = `<Subject ${number}>` | `<Picture ${number}>` | `<Video ${number}>` | `<Audio ${number}>`;
export type H3ReferenceTask = "keyframe completion" | "reference generation" | "video editing" | "video continuation" | "audio reuse" | "audio reference";
export type H3RetentionMarker = "fully_preserved" | "partially_preserved" | "attribute_transfer" | "weak_reference";
export type H3AudioRetentionMarker = "fully_copy" | "partially_copy" | "reference" | "weak_reference";
export type H3WorkflowControlName = "variation" | "strength" | "denoise" | "seed" | "reference_strength" | "pipeline_preset" | "stage_settings" | "model" | "adapter" | "h3_upscale";
export type H3WorkflowStage = "composition" | "identity_replace" | "repair";

/** Semantic execution controls. Opaque registry IDs are never rendered directly. */
export interface H3StageSettings {
  stage: H3WorkflowStage;
  enabled: boolean;
  strength: number | null;
  denoise: number | null;
  generation_model_id: string | null;
  adapter_id: string | null;
}

/** User-facing semantic toggle for the server-owned MiniMax H3 latent upscale profile. */
export interface H3UpscaleControl {
  enabled: boolean;
}

export interface H3WorkflowControls {
  planner_external_egress_approved?: boolean;
  variation: number | null;
  strength: number | null;
  denoise: number | null;
  seed: number | null;
  reference_strength: number | null;
  pipeline_preset_id: string | null;
  generation_model_id: string | null;
  adapter_id: string | null;
  /** Canonical video length in seconds (MiniMaxH3*ToVideo.length). Not registry-gated. */
  duration_seconds: number | null;
  /** LoraLoaderModelOnly.strength_model; meaningful only when adapter_id is set. */
  adapter_strength: number | null;
  stage_settings: H3StageSettings[];
  /** Server-owned MMH3 2× latent upscale profile; defaults to disabled. */
  h3_upscale: H3UpscaleControl;
}

export interface H3SemanticPreset {
  id: string;
  kind: "character_swap";
  label: string;
  adapterId: string;
  generationModelId: string;
  defaultStrength: number;
  recommendedDurationSeconds: number;
  sourceAudioPreserved: boolean;
}

export interface H3AdapterCandidate {
  adapterId: string;
  label: string;
  availability: "available" | "model_missing" | "comfy_unavailable";
  compatibilityStatus: "unverified";
  publisherStrength: number | null;
  defaultStrength: number;
  defaultStrengthSource: "application_default";
  variantNote: string;
}

export interface H3ControlRegistry {
  supportedControls: H3WorkflowControlName[];
  pipelinePresetIds: string[];
  modelIds: string[];
  adapterIds: string[];
  adapterOptions: Array<{ id: string; label: string }>;
  adapterCandidates?: H3AdapterCandidate[];
  modelOptions?: Array<{ id: string; label: string }>;
  /** Server-owned first-class H3 Single presets. Optional for legacy/fake fixtures. */
  semanticPresets?: H3SemanticPreset[];
  stageControls: Array<{ stage: H3WorkflowStage; supportedControls: Array<"enabled" | "strength" | "denoise" | "model" | "adapter">; modelIds: string[]; adapterIds: string[] }>;
}

export const defaultH3WorkflowControls = (): H3WorkflowControls => ({ variation: null, strength: null, denoise: null, seed: null, reference_strength: null, pipeline_preset_id: null, generation_model_id: null, adapter_id: null, duration_seconds: null, adapter_strength: null, stage_settings: [], h3_upscale: { enabled: false } });

export interface H3GuideRevision {
  id: string;
  kind: H3Kind;
  version: number;
  source: string;
  checksum: string;
  status: "active" | "superseded";
  retrievedAt: string;
  createdAt: string;
}

export interface H3AssetBinding {
  sourceType: "asset" | "output_version";
  sourceId: string;
  mediaType: H3AssetMedia;
  label: `<Picture ${number}>` | `<Video ${number}>` | `<Audio ${number}>`;
  role: H3AssetRole;
  /** Server checksum snapshot for stale-source protection. */
  sourceChecksum?: string;
}

export interface H3BaseContent {
  kind: "h3_base";
  mode: H3Mode;
  alignment_instruction: string | null;
  integrated_multimodal_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export interface H3ReferenceSubject {
  label: H3ReferenceLabel;
  description: string;
}

export interface H3ReferenceContent {
  kind: "h3_reference";
  section_order: ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"];
  subject_definitions: H3ReferenceSubject[];
  summary: string;
  retention_analysis: string;
  detailed_description: string;
  overall_soundscape: string;
  non_diegetic_music: string;
}

export type H3Content = H3BaseContent | H3ReferenceContent;

export interface H3PromptPair {
  japanesePrompt: string;
  englishPrompt: string;
  changesJa: string[];
  editInstructionJa?: string;
  checksum?: string;
  syncState: "synced" | "needs_sync";
}

export interface H3Plan {
  id: string;
  workspaceId: string;
  projectId: string;
  providerId: string;
  modelId: string;
  guideRevisionId: string;
  kind: H3Kind;
  mode?: H3Mode;
  status: H3PlanStatus;
  naturalRequest: string;
  assetBindings: H3AssetBinding[];
  checksum: string;
  content: H3Content;
  promptPair?: H3PromptPair;
  japanesePrompt?: string;
  englishPrompt?: string;
  changeSummaryJa?: string[];
  lastEditInstructionJa?: string;
  promptSyncState?: "synced" | "needs_sync";
  createdAt: string;
  updatedAt: string;
  /** Human-readable metadata supplied by the capability envelope. */
  providerLabel: string;
  modelLabel: string;
  guideLabel: string;
  fewShotLabel: string;
  fewShotChecksum: string;
  outputFormatLabel: string;
  outputFormatChecksum: string;
  workflowControls: H3WorkflowControls;
  /** Owning Project Video document and immutable revision pin. */
  promptDraftId?: string;
  promptDraftRevisionId?: string;
  promptDraftRevisionChecksum?: string;
}

export interface H3PlanJob {
  id: string;
  workspaceId: string;
  projectId: string;
  kind: H3Kind;
  providerId: string;
  modelId: string;
  status: H3JobStatus;
  planId?: string;
  errorCode?: string;
  createdAt: string;
  updatedAt: string;
  label: string;
  workflowControls: H3WorkflowControls;
  editInstructionJa?: string;
  baseRevisionId?: string;
  promptDraftId?: string;
  promptDraftRevisionId?: string;
  promptDraftRevisionChecksum?: string;
}

export interface H3Preview {
  id: string;
  planId: string;
  workspaceId: string;
  projectId: string;
  kind: H3Kind;
  outputFormat: "plain_text";
  exactOutput: string;
  internalPlanChecksum: string;
  guideRevisionId: string;
  validationState: H3ValidationState;
  createdAt: string;
}

export interface H3ValidationIssue {
  code: string;
  field: string;
  message: string;
}

export interface H3Validation {
  id: string;
  previewId: string;
  valid: boolean;
  errors: H3ValidationIssue[];
  warnings: H3ValidationIssue[];
  /** Canonical response checksum of the typed content actually validated. */
  validatedPlanChecksum?: string;
  /** Backwards-compatible adapter alias for older capability fixtures. */
  internalPlanChecksum?: string;
  guideRevisionId: string;
  validatorVersion: string;
  validatedAt: string;
}

export interface H3Revision {
  id: string;
  planId: string;
  previewId: string;
  workspaceId: string;
  projectId: string;
  revision: number;
  parentRevisionId?: string;
  reuseSourceRevisionId?: string;
  kind: H3Kind;
  outputFormat: "plain_text";
  exactOutput: string;
  outputChecksum: string;
  internalPlanChecksum: string;
  providerId: string;
  modelId: string;
  guideRevisionId: string;
  immutable: true;
  createdAt: string;
  providerLabel: string;
  modelLabel: string;
  assetBindings?: H3AssetBinding[];
  promptPair?: H3PromptPair;
  japanesePrompt?: string;
  englishPrompt?: string;
  changeSummaryJa?: string[];
  editInstructionJa?: string;
  promptSyncState?: "synced" | "needs_sync";
}

export interface H3Application {
  id: string;
  revisionId: string;
  workspaceId: string;
  projectId: string;
  workflowSelectorId: string;
  workflowProposalId: string;
  status: H3ApplicationStatus;
  runId?: string;
  createdAt: string;
  confirmedAt?: string;
  proposalChecksum?: string;
  /** Server-owned semantic proposal diff; values are labels, never transport IDs. */
  semanticDiff?: { keep: string[]; change: string[] };
  namedInputs?: Record<string, string | number | boolean>;
  referenceBindings?: Record<string, string>;
  workflowControls: H3WorkflowControls;
  assetBindings?: H3AssetBinding[];
}

/** Internal navigation context for the shared video Gallery/Queue lineage. */
export interface H3GalleryContext {
  applicationId?: string;
  revisionId?: string;
  runId?: string;
  /** Output lineage is present only after the shared Run succeeds. */
  outputVersionId?: string;
  assetId?: string;
  assetRoute?: string;
  outputReady?: boolean;
  purpose?: "h3_base" | "h3_reference";
  createdAt?: string;
}

export interface H3ContinuationChainItem {
  runId: string;
  outputVersionId?: string;
  assetId?: string;
  continuationIndex: number;
  label?: string;
  status?: string;
}

export interface H3CreateJobInput {
  kind: H3Kind;
  mode?: H3Mode;
  naturalRequest: string;
  assetBindings: H3AssetBinding[];
  providerId: string;
  modelId: string;
  guideRevisionId: string;
  workflowControls?: H3WorkflowControls;
  currentPlanId?: string;
  /** Project Create Video document that owns the user-facing identity. */
  promptDraftId?: string;
  editInstructionJa?: string;
  expectedPlanChecksum?: string;
  /** Generated once at the UI action boundary and reused for transport retries. */
  idempotencyKey?: string;
}

export interface H3ApiClient {
  production?: H3ProductionClient;
  getRuntime?(): Promise<AssistantRuntime & { selectorId?: string; controlRegistry?: H3ControlRegistry }>;
  getAssistantCapabilities?(): Promise<AssistantCapability[]>;
  listGuides(): Promise<H3GuideRevision[]>;
  createJob(input: H3CreateJobInput): Promise<H3PlanJob>;
  /** Read H3 plans linked to a Project Video creation document. */
  listPlansForArtifact?(promptDraftId: string): Promise<H3Plan[]>;
  getJob(jobId: string): Promise<H3PlanJob>;
  cancelJob(jobId: string, input?: { idempotencyKey?: string }): Promise<H3PlanJob>;
  getPlan(planId: string): Promise<H3Plan>;
  /** POST preview is reserved for an explicit Preview action. */
  previewPlan(planId: string, input?: { idempotencyKey?: string }): Promise<H3Preview>;
  /** Read-only hydration path; never creates a preview row. */
  getLatestPreview?(planId: string): Promise<H3Preview | undefined>;
  validatePreview(previewId: string, input?: { content?: H3Content; expectedPlanChecksum?: string; idempotencyKey?: string }): Promise<H3Validation>;
  createRevision(input: { previewId: string; exactOutput: string; content?: H3Content; expectedPlanChecksum?: string; idempotencyKey?: string }): Promise<H3Revision>;
  applyRevision(input: { revisionId: string; workflowSelectorId: string; idempotencyKey?: string }): Promise<H3Application>;
  confirmApplication(applicationId: string, proposalChecksum?: string, input?: { idempotencyKey?: string }): Promise<H3Application>;
  getApplication(applicationId: string): Promise<H3Application>;
  getApplicationForRun?(runId: string, planId: string): Promise<H3Application | undefined>;
  listHistory(): Promise<H3Revision[]>;
  reuseRevision(revisionId: string, input?: { providerId?: string; modelId?: string; idempotencyKey?: string }): Promise<H3PlanJob>;
  extendRun?(runId: string, input: { workflowSelectorId: string; idempotencyKey?: string; asReference?: boolean; workflowControls?: H3WorkflowControls }): Promise<H3Application>;
  getContinuationChain?(runId: string): Promise<H3ContinuationChainItem[]>;
  /** Canonical PostgreSQL autosave, intentionally separate from Revision. */
  getDirectorDraft?(): Promise<H3DirectorDraftSnapshot | undefined>;
  saveDirectorDraft?(draft: H3DirectorDraft, draftId?: string): Promise<H3DirectorDraftSnapshot>;
  resetDirectorDraft?(): Promise<void>;
}

export interface H3DirectorDraftSnapshot {
  id: string;
  workspaceId: string;
  projectId: string;
  schemaVersion: number;
  checksum: string;
  draft: H3DirectorDraft;
  createdAt: string;
  updatedAt: string;
  storage: "postgresql" | "memory_fixture";
}
