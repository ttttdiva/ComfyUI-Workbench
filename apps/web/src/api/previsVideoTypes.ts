/** プレビズ制作APIの公開投影。秘密値・provider URL・ローカルpathは扱わない。 */
export type PrevisStageKind = "previs" | "depth" | "final";
export type PrevisStageStatus = "waiting_depth" | "awaiting_approval" | "queued" | "claimed" | "running" | "output_pending" | "succeeded" | "failed" | "cancelled" | "quarantined";
export type PrevisAgent = "codex" | "claude_code" | "grok_bot";

export interface PrevisAssetPin {
  source_type: "asset" | "output_version";
  source_id: string;
  checksum: string;
  asset_id?: string;
  mime_type?: string;
  width?: number;
  height?: number;
  duration_ms?: number;
}

export interface PrevisSettings {
  duration: number;
  resolution: "480P" | "768P" | "1080P";
  aspect_ratio: "21:9" | "16:9" | "4:3" | "1:1" | "3:4" | "9:16";
  seed: number | null;
  prompt_expansion_mode: "disabled" | "balanced" | "quality";
  faceless_preset: boolean;
}

export interface PrevisFinalSettings {
  duration: number;
  resolution: "480p" | "720p";
  aspect_ratio: string;
  seed: number | null;
  audio_policy: "mute" | "generated" | "source";
}

export interface PrevisAgentProvenance {
  agent: PrevisAgent;
  agent_label: string;
  delivery: "user_uploaded";
  connection_state: "not_connected";
  source_revision: number;
  candidate_revision: number;
  parent_stage_id?: string | null;
  work_order_digest: string;
}

export interface PrevisCostQuote {
  quote_id: string;
  provider_id: string;
  model_id: string;
  currency: string;
  estimated_cost_micros: number | null;
  maximum_cost_micros: number | null;
  actual_cost_micros: number | null;
  source: string;
  quoted_at: string;
  expires_at: string;
}

export interface PrevisRequestSnapshot {
  source?: PrevisAssetPin;
  character?: PrevisAssetPin;
  depth?: PrevisAssetPin;
  direction_prompt?: string;
  finish_prompt?: string;
  actual_prompt?: string;
  expanded_prompt?: string;
  previs_settings?: PrevisSettings;
  depth_settings?: Record<string, unknown>;
  final_settings?: PrevisFinalSettings;
  agent_work_order?: { agent: PrevisAgent; source_revision: number; candidate_revision: number; parent_stage_id?: string | null; work_order_digest: string };
  agent_result?: {
    output: PrevisAssetPin;
    duration_ms: number;
    duration_basis: "asset_metadata" | "browser_media_metadata";
    fps: number;
    fps_basis: "agent_declared";
    camera_timing: PrevisAgentTimingCue[];
    action_timing: PrevisAgentTimingCue[];
    agent_provenance: PrevisAgentProvenance;
  };
}

export interface PrevisApprovalInput {
  idempotency_key: string;
  expected_request_digest: string;
  external_egress_approved: true;
  billing_approved: true;
  max_cost_micros: number;
  currency: string;
  quote_id: string;
}

export interface PrevisAgentTimingCue {
  start_ms: number;
  end_ms: number;
  description: string;
}

export interface PrevisAgentWorkOrder {
  schema_version: 1;
  kind: "previs_agent_work_order";
  agent: PrevisAgent;
  agent_label: string;
  session_id: string;
  source_revision: number;
  candidate_revision: number;
  parent_stage_id: string | null;
  work_order_digest: string;
  instruction: string;
  brief: { title: string; direction_prompt: string; previs_settings: PrevisSettings; source: PrevisAssetPin | null; character: PrevisAssetPin | null };
  prior_candidate: { checksum: string; duration_ms?: number; fps?: number; camera_timing: PrevisAgentTimingCue[]; action_timing: PrevisAgentTimingCue[] } | null;
  delivery_contract: { method: "user_upload_to_generation_studio"; accepted_media: "video/*"; required_facts: string[]; external_execution_started: false; workbench_connection_created: false; instruction_only: true; references_transferred: false; reference_attachment: "user_must_attach_manually" };
  timing_format: { unit: "milliseconds"; cue: string[] };
}

export interface PrevisAgentCandidateInput {
  expected_revision: number;
  idempotency_key: string;
  agent: PrevisAgent;
  source_revision: number;
  work_order_digest: string;
  parent_stage_id?: string | null;
  output: PrevisAssetPin;
  duration_ms: number;
  duration_basis: "browser_media_metadata";
  fps: number;
  camera_timing: [PrevisAgentTimingCue, ...PrevisAgentTimingCue[]];
  action_timing: [PrevisAgentTimingCue, ...PrevisAgentTimingCue[]];
}

export interface PrevisStage {
  stage_id: string;
  session_id: string;
  stage: PrevisStageKind;
  origin?: "agent_import";
  parent_stage_id?: string | null;
  request_digest: string;
  request_snapshot: PrevisRequestSnapshot;
  dependency_digest: string;
  depth_stage_id?: string | null;
  run_id?: string | null;
  status: PrevisStageStatus;
  output: PrevisAssetPin | null;
  output_version_id?: string | null;
  quote?: PrevisCostQuote | null;
  needs_egress_approval?: boolean;
  estimate_error_code?: string | null;
  approval?: Partial<PrevisApprovalInput> | null;
  error_code?: string | null;
  provider_generation_id?: string | null;
  provider_generation_state?: string | null;
  can_resume_result: boolean;
  result_metadata?: {
    expanded_prompt?: string | null;
    actual_cost_micros?: number | null;
    currency?: string;
    duration_ms?: number;
    duration_basis?: "asset_metadata" | "browser_media_metadata";
    fps?: number;
    fps_basis?: "agent_declared";
    camera_timing?: PrevisAgentTimingCue[];
    action_timing?: PrevisAgentTimingCue[];
    agent_provenance?: PrevisAgentProvenance;
  };
  cancellation: { studio_cancelled: boolean; external_stop_confirmed: boolean; charges_may_apply: boolean };
  created_at: string;
}

export interface PrevisSession {
  session_id: string;
  title: string;
  revision: number;
  direction_prompt: string;
  finish_prompt: string;
  source: PrevisAssetPin | null;
  character: PrevisAssetPin | null;
  previs_settings: PrevisSettings;
  depth_settings: Record<string, unknown>;
  final_settings: PrevisFinalSettings;
  selected_previs_stage_id?: string | null;
  adopted_final_stage_id?: string | null;
  stages: PrevisStage[];
  created_at: string;
  updated_at: string;
}

export interface PrevisCapability {
  available: boolean;
  reason?: string | null;
  reason_code?: string | null;
  provider_id?: string;
  model_id?: string;
  limits?: Record<string, unknown>;
}
export type PrevisCapabilities = Record<PrevisStageKind, PrevisCapability>;
export type PrevisDraft = Pick<PrevisSession, "title" | "direction_prompt" | "finish_prompt" | "source" | "character" | "previs_settings" | "depth_settings" | "final_settings">;
export type PrevisSessionPatch = Partial<PrevisDraft> & { expected_revision: number };
export type PrevisStageInput = { expected_revision: number; idempotency_key: string };

export interface PrevisVideoApiClient {
  getCapabilities(signal?: AbortSignal): Promise<PrevisCapabilities>;
  listSessions(signal?: AbortSignal): Promise<PrevisSession[]>;
  createSession(input: { title?: string; idempotency_key: string }): Promise<PrevisSession>;
  getSession(sessionId: string, signal?: AbortSignal): Promise<PrevisSession>;
  updateSession(sessionId: string, input: PrevisSessionPatch): Promise<PrevisSession>;
  preparePrevis(sessionId: string, input: PrevisStageInput): Promise<PrevisStage>;
  exportAgentWorkOrder(sessionId: string, input: { expected_revision: number; agent: PrevisAgent; parent_stage_id?: string | null }): Promise<PrevisAgentWorkOrder>;
  importAgentCandidate(sessionId: string, input: PrevisAgentCandidateInput): Promise<PrevisSession>;
  prepareDepth(sessionId: string, input: PrevisStageInput): Promise<PrevisStage>;
  prepareFinal(sessionId: string, input: PrevisStageInput): Promise<PrevisStage>;
  approveEgress(sessionId: string, stageId: string, input: { idempotency_key: string; expected_request_digest: string; external_egress_approved: true }): Promise<PrevisStage>;
  approveStage(sessionId: string, stageId: string, input: PrevisApprovalInput): Promise<PrevisStage>;
  adoptStage(sessionId: string, input: PrevisStageInput & { stage_id: string }): Promise<PrevisSession>;
  cancelStage(sessionId: string, stageId: string, input: { idempotency_key: string }): Promise<PrevisStage>;
  resumeResult(sessionId: string, stageId: string, input: { idempotency_key: string }): Promise<PrevisStage>;
}
