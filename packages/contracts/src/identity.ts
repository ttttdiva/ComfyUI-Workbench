/** Canonical Character Identity strategy contracts. */

import type {
  AssetId,
  Cursor,
  GenerationModelId,
  IdentityReferenceId,
  IdentitySlotAssignmentId,
  IdentityStrategyProfileId,
  IdentityVersionId,
  OpaqueId,
  PageScope,
  ProjectId,
  WorkflowVersionId,
  WorkspaceId,
} from "./types";

export type { IdentityReferenceId, IdentitySlotAssignmentId, IdentityStrategyProfileId } from "./types";

export type IdentityCompatibilityStatus = "unverified" | "verified" | "incompatible" | "blocked";
export type IdentityCalibrationStatus = "unverified" | "pending" | "verified" | "failed" | "blocked";
export type CalibrationEvidenceStatus = "measured" | "estimated" | "unmeasured";

export interface CalibrationEvidence {
  schema_version: "1";
  calibration_id: OpaqueId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  strategy_profile_id: IdentityStrategyProfileId;
  strategy_profile_checksum?: string | null;
  identity_version_id: IdentityVersionId;
  identity_version_checksum?: string | null;
  pattern_version_id: OpaqueId;
  pattern_version_checksum?: string | null;
  render_profile_id: OpaqueId;
  render_profile_binding_checksum?: string | null;
  image_model_selection_id: OpaqueId;
  image_model_descriptor_id: OpaqueId;
  workflow_definition_id: OpaqueId;
  workflow_version_id: WorkflowVersionId;
  workflow_key: string;
  workflow_definition_hash: string;
  compiled_graph_hash: string;
  model_checksum?: string | null;
  reference_mode: string;
  status: CalibrationEvidenceStatus;
  success?: boolean | null;
  score?: number | null;
  dimensions: Record<string, number>;
  seed?: number | null;
  output_checksum?: string | null;
  run_id?: OpaqueId | null;
  manifest_id?: OpaqueId | null;
  output_version_id?: OpaqueId | null;
  output_asset_id?: AssetId | null;
  principal_id?: OpaqueId | null;
  idempotency_key: string;
  request_digest: string;
  evidence_checksum: string;
  immutable: true;
  created_at: string;
}

export interface IdentitySlotAssignment {
  assignment_id: IdentitySlotAssignmentId;
  slot: string;
  reference_ids: IdentityReferenceId[];
  weight: number;
  required: boolean;
}

export interface IdentityStrategyProfile {
  strategy_profile_id: IdentityStrategyProfileId;
  identity_version_id: IdentityVersionId;
  workspace_id: WorkspaceId;
  project_id: ProjectId;
  version: number;
  adapter_id: string;
  model_id: GenerationModelId;
  workflow_version_id: WorkflowVersionId;
  compatibility_status: IdentityCompatibilityStatus;
  compatibility: Record<string, unknown>;
  reference_strength: number;
  slot_assignments: IdentitySlotAssignment[];
  calibration_status: IdentityCalibrationStatus;
  calibration_results: Record<string, unknown>;
  calibration_evidence?: CalibrationEvidence[];
  prompt: string;
  negative_prompt: string;
  lora_asset_id: AssetId | null;
  checksum: string;
  immutable: true;
  created_at: string;
  calibrated_at: string | null;
}

export interface IdentityStrategyProfilePage {
  scope: PageScope;
  items: IdentityStrategyProfile[];
  next_cursor: Cursor | null;
}

export type IdentitySlotAssignmentCreateRequest = Omit<IdentitySlotAssignment, "assignment_id" | "weight" | "required"> & {
  /** The server assigns the opaque isa_ identifier on create. */
  weight?: number;
  required?: boolean;
};

export interface IdentityStrategyProfileCreateRequest {
  adapter_id: string;
  model_id: GenerationModelId;
  workflow_version_id: WorkflowVersionId;
  compatibility_status?: IdentityCompatibilityStatus;
  compatibility?: Record<string, unknown>;
  reference_strength?: number;
  slot_assignments?: IdentitySlotAssignmentCreateRequest[];
  calibration_status?: IdentityCalibrationStatus;
  calibration_results?: Record<string, unknown>;
  prompt?: string;
  negative_prompt?: string;
  lora_asset_id?: AssetId | null;
  idempotency_key: string;
}

export interface IdentityStrategyProfileVerifyRequest {
  calibration_results: Record<string, unknown>;
  compatibility?: Record<string, unknown>;
  idempotency_key: string;
}

export interface IdentityStrategyPublishRequest {
  strategy_profile_id: IdentityStrategyProfileId;
  successor_version_id?: IdentityVersionId | null;
  idempotency_key: string;
}
