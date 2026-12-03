/** Browser-facing types for the durable Assistant Revision Contract. */

export type CreativePrompt = ImageCreativePrompt | VideoCreativePrompt;

/**
 * Bounded provider failure categories projected by the server-owned PromptJob.
 *
 * The browser deliberately receives a category and an optional bounded
 * provider status code. Provider response bodies, URLs, request IDs, paths,
 * and credential-bearing exception text never belong in this type.
 */
export type AssistantDiagnosticKind =
  | "structured_refusal"
  | "content_filter"
  | "text_refusal"
  | "http_error"
  | "transport_timeout"
  | "transport_unavailable"
  | "json_parse"
  | "typed_validation";

export interface AssistantDiagnostic {
  kind: AssistantDiagnosticKind;
  httpStatus?: number;
}

export interface ImageCreativePrompt {
  media: "image";
  positive: string;
  negative: string;
  subject: string;
  composition: string;
  lighting: string;
  constraints: string[];
}

export interface VideoCreativePrompt {
  media: "video";
  scene: string;
  subject_action: string;
  timeline: string;
  camera: string;
  motion: string;
  audio_dialogue: string;
  constraints: string[];
  reference_alignment: string;
}

export interface GenerationReferencePin {
  reference_id: string;
  checksum: string;
  role: string;
  source_type: "asset" | "output_version" | "identity_version" | "pattern_version" | "external";
}

export interface GenerationPromptPin {
  source: "assistant_revision" | "h3_revision";
  artifact_id?: string | null;
  revision_id: string;
  revision_checksum: string;
  media: "image" | "video" | "h3";
  canonical_prompt: CreativePrompt | Record<string, unknown>;
  compiled_prompt: string;
  compiled_negative_prompt: string;
  compiled_prompt_checksum?: string | null;
  settings: Record<string, unknown>;
  settings_checksum?: string | null;
  references: GenerationReferencePin[];
  references_checksum?: string | null;
  pinned_at?: string | null;
}

export interface ReferencePlanItem {
  handle: string;
  componentId: string;
  componentRevisionId: string;
  assetId: string;
  mode: string;
  strength?: number | null;
}

export interface AssistantRevision {
  referencePlan?: ReferencePlanItem[];
  revisionId: string;
  artifactId: string;
  workspaceId: string;
  projectId: string;
  media: "image" | "video" | "h3";
  canonicalPrompt: CreativePrompt | Record<string, unknown>;
  references: GenerationReferencePin[];
  settings: Record<string, unknown>;
  revision: number;
  parentRevisionId?: string | null;
  source: "baseline" | "assistant" | "start_over" | "manual" | string;
  checksum: string;
  createdAt: string;
}

/** Project-scoped editing root. Opaque IDs stay in this adapter boundary and
 * are not intended for human-facing labels. */
export interface AssistantArtifact {
  referencePlan?: ReferencePlanItem[];
  artifactId: string;
  workspaceId: string;
  projectId: string;
  media: "image" | "video" | "h3";
  currentRevisionId: string;
  currentRevisionChecksum: string;
  currentRevision: AssistantRevision;
  revisions: AssistantRevision[];
  references: GenerationReferencePin[];
  settings: Record<string, unknown>;
  outputIds: string[];
  parentArtifactId?: string | null;
  createdAt: string;
}

export interface AssistantSession {
  session_id: string;
  workspace_id: string;
  project_id: string;
  principal_id: string;
  artifact_id: string;
  started_revision_id: string;
  started_revision_checksum: string;
  summary: string;
  summary_revision: number;
  context_compaction: Record<string, unknown>;
  status: "active" | "archived";
  created_at: string;
  updated_at: string;
}

export interface AssistantTurn {
  turn_id: string;
  session_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  changed_fields: string[];
  preserved_fields: string[];
  token_count?: number | null;
  created_at: string;
}

export interface AssistantEditProposal {
  proposal_id: string;
  session_id: string;
  artifact_id: string;
  workspace_id: string;
  project_id: string;
  principal_id?: string | null;
  base_revision_id: string;
  base_revision_checksum: string;
  base_revision_number?: number | null;
  proposed_revision: Record<string, unknown>;
  patch: Record<string, unknown>;
  status: "proposed" | "applied" | "discarded";
  proposal_checksum: string;
  idempotency_key?: string | null;
  request_digest?: string | null;
  apply_idempotency_key?: string | null;
  created_at: string;
  applied_revision_id?: string | null;
  applied_at?: string | null;
}

/** Normalized DTOs returned by the typed browser adapter. */
export interface AssistantSessionView {
  sessionId: string;
  workspaceId: string;
  projectId: string;
  principalId: string;
  artifactId: string;
  startedRevisionId: string;
  startedRevisionChecksum: string;
  summary: string;
  summaryRevision: number;
  contextCompaction: Record<string, unknown>;
  status: "active" | "archived";
  createdAt: string;
  updatedAt: string;
}

export interface AssistantTurnView {
  turnId: string;
  sessionId: string;
  role: "user" | "assistant" | "system";
  content: string;
  changedFields: string[];
  preservedFields: string[];
  tokenCount?: number | null;
  createdAt: string;
}

export interface AssistantEditProposalView {
  referencePlan?: ReferencePlanItem[];
  proposalId: string;
  sessionId: string;
  artifactId: string;
  workspaceId: string;
  projectId: string;
  principalId?: string | null;
  baseRevisionId: string;
  baseRevisionChecksum: string;
  baseRevisionNumber?: number | null;
  proposedRevision: AssistantRevision | Record<string, unknown>;
  patch: Record<string, unknown>;
  status: "proposed" | "applied" | "discarded";
  proposalChecksum: string;
  idempotencyKey?: string | null;
  requestDigest?: string | null;
  applyIdempotencyKey?: string | null;
  createdAt: string;
  appliedRevisionId?: string | null;
  appliedAt?: string | null;
  conflict?: { code: "stale" | "scope" | "unknown"; message: string };
}
