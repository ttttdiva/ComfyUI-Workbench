/**
 * Typed browser boundary for the standalone three-stage pipeline.
 *
 * These types intentionally mirror the canonical pipeline JSON schemas while
 * keeping React ergonomics (camelCase) at the component boundary.  The HTTP
 * adapter owns snake_case conversion; raw workflow graphs and local paths are
 * not represented here at all.
 */

export type PipelineStageIndex = 1 | 2 | 3;
export type PipelineStageType = "composition" | "identity_replace" | "img2img" | "inpaint" | "repair" | "upscale" | "external_handoff" | "custom";
export type PipelineStageStatus = "queued" | "claimed" | "running" | "succeeded" | "failed" | "cancelled" | "quarantined" | "skipped" | "invalidated";
export type PipelineRunStatus = "draft" | "queued" | "running" | "succeeded" | "failed" | "cancelled" | "quarantined";
export type PipelineRefType = "asset" | "output" | "pattern" | "identity" | "manifest";

export type PipelineCompositionSourceType = "asset" | "output_version" | "pattern_version";
export type PipelineCompositionMode = "keep" | "change";

/**
 * Identity reuse is intentionally a narrower source than composition/style:
 * only a published Identity Version can be selected at the browser boundary.
 * The server resolves the checksum, scope, readiness and backing Assets.
 */
export type PipelineIdentitySourceType = "identity_version";
export type PipelineIdentityMode = "keep" | "change";

export interface PipelineIdentitySourceInput {
  sourceType: PipelineIdentitySourceType;
  sourceId: string;
  mode: PipelineIdentityMode;
}

export interface PipelineIdentityBackingAsset {
  assetId: string;
  checksum: string;
  role?: string | null;
  sourceRole?: string | null;
  mediaType?: string | null;
}

/** Server-owned Identity Version binding returned with a Run/Manifest. */
export interface PipelineIdentityBinding {
  sourceType: PipelineIdentitySourceType;
  identityVersionId: string;
  identityVersionChecksum: string;
  backingAssets: PipelineIdentityBackingAsset[];
  workspaceId: string;
  projectId: string;
  /** Resolver-derived readiness; a binding is never persisted as false. */
  ready: true;
  bindingChecksum: string;
}

/**
 * Style reuse intentionally mirrors composition reuse at the browser
 * boundary.  The selector sends only an opaque, server-resolved intent;
 * checksums and backing Assets are returned by the server binding below.
 */
export type PipelineStyleSourceType = PipelineCompositionSourceType;
export type PipelineStyleMode = PipelineCompositionMode;

export interface PipelineCompositionSourceInput {
  sourceType: PipelineCompositionSourceType;
  sourceId: string;
  weight: number;
  mode: PipelineCompositionMode;
}

export interface PipelineStyleSourceInput {
  sourceType: PipelineStyleSourceType;
  sourceId: string;
  weight: number;
  mode: PipelineStyleMode;
}

/** Server-owned, checksum-pinned style binding returned with a Plan/Run. */
export interface PipelineStyleBinding {
  styleSourceType: PipelineStyleSourceType;
  styleSourceId: string;
  styleSourceChecksum: string;
  styleAssetId?: string | null;
  styleAssetChecksum?: string | null;
  styleWeight: number;
  styleMode: PipelineStyleMode;
}

export interface PipelineRef {
  refType: PipelineRefType;
  refId: string;
  checksum: string;
  role?: string | null;
}

export interface PipelineCasRef {
  assetId: string;
  checksum: string;
  storageKey: string;
  kind: "source" | "intermediate" | "final" | "output";
  stageRunId?: string | null;
  pinned: boolean;
  metadata: Record<string, unknown>;
}

export interface PipelineOutputRef {
  outputId: string;
  assetId: string;
  checksum: string;
  stageRunId: string;
  manifestId: string;
  kind: "intermediate" | "final";
  sourceOutputId?: string | null;
  pinned: boolean;
  casRef: PipelineCasRef;
}

export interface PipelineStageContract {
  stageId: string;
  stageIndex: PipelineStageIndex;
  stageType: PipelineStageType;
  adapter: string;
  workflowDefinitionVersion: string;
  inputs: string[];
  outputs: string[];
  bindings: Record<string, unknown>;
  constraints: Record<string, unknown>;
  capabilityRequirements: string[];
  retryPolicy: Record<string, unknown>;
  optional: boolean;
  required: boolean;
}

export interface PipelineStageRun {
  stageRunId: string;
  pipelineRunId: string;
  runId: string;
  stageIndex: PipelineStageIndex;
  stageType: PipelineStageType;
  contract: PipelineStageContract;
  inputRefs: Array<PipelineRef | PipelineOutputRef>;
  outputRefs: PipelineOutputRef[];
  manifestId: string | null;
  status: PipelineStageStatus;
  progress: number;
  attempt: number;
  fencingToken: number;
  leaseOwner: string | null;
  leaseExpiresAt: string | null;
  cancelRequested: boolean;
  errorCode: string | null;
  errorDetail: string | null;
  skipped: boolean;
  pinnedIntermediate: boolean;
  reusedFromStageRunId: string | null;
  invalidatedReason: string | null;
}

export interface PipelinePlan {
  pipelineId: string;
  workspaceId: string;
  projectId: string;
  patternRef: PipelineRef;
  stageContracts: PipelineStageContract[];
  idempotencyKey: string;
  planChecksum: string;
  createdAt: string;
  name: string;
  /** Resolved by the server; never supplied by the browser. */
  styleBinding?: PipelineStyleBinding | null;
}

export interface PipelineCreatePlanInput {
  patternRef: PipelineRef;
  compositionSource?: PipelineCompositionSourceInput | null;
  styleSource?: PipelineStyleSourceInput | null;
  stageContracts: PipelineStageContract[];
  name: string;
  idempotencyKey: string;
}

export interface PipelinePage<T> {
  items: T[];
  nextCursor?: string;
}

export interface PipelineRun {
  pipelineRunId: string;
  runId: string;
  pipelineId: string;
  workspaceId: string;
  projectId: string;
  identityRef: PipelineRef;
  /** Browser intent echoed by the server when available. */
  identitySource?: PipelineIdentitySourceInput | null;
  /** Resolved, server-owned Identity Version binding. */
  identityBinding?: PipelineIdentityBinding | null;
  status: PipelineRunStatus;
  stageRuns: PipelineStageRun[];
  parentRunId: string | null;
  invalidationFromStage: PipelineStageIndex | null;
  invalidatedStageIndices: PipelineStageIndex[];
  idempotencyKey: string;
  requestChecksum: string;
  seed: number | null;
  settings: Record<string, unknown>;
  cancelRequested: boolean;
  finalOutputRef: PipelineOutputRef | null;
  createdAt: string;
  /** Resolved by the server; never supplied by the browser. */
  styleBinding?: PipelineStyleBinding | null;
}

export interface PipelineCreateRunInput {
  pipelineId: string;
  /** Typed browser intent. Checksum/scope/backing Asset fields are forbidden. */
  identitySource?: PipelineIdentitySourceInput | null;
  /** @deprecated Compatibility only for simulation/legacy callers; never sent on the wire. */
  identityRef?: PipelineRef;
  idempotencyKey: string;
  /** Opaque server-owned Render Profile selector for production Comfy runs. */
  renderProfileId?: string | null;
  seed?: number | null;
  settings?: Record<string, unknown>;
  skipOptionalStages?: PipelineStageIndex[];
  pinIntermediate?: PipelineStageIndex[];
  crop?: { x: number; y: number; width: number; height: number } | null;
  execute?: boolean;
}

export interface PipelineRerunInput {
  pipelineRunId: string;
  stageIndex: PipelineStageIndex;
  /** Typed browser intent. Checksum/scope/backing Asset fields are forbidden. */
  identitySource?: PipelineIdentitySourceInput | null;
  /** @deprecated Compatibility only for simulation/legacy callers; never sent on the wire. */
  identityRef?: PipelineRef;
  seed?: number | null;
  settings?: Record<string, unknown>;
  skipOptionalStages?: PipelineStageIndex[];
  pinIntermediate?: PipelineStageIndex[];
  idempotencyKey: string;
  expectedStageChecksums: Record<string, string>;
}

export interface PipelineInvalidationPreview {
  pipelineRunId: string;
  fromStage: PipelineStageIndex;
  affectedStageRunIds: string[];
  reason: string;
  requiresConfirmation: boolean;
}

export interface PipelineLineage {
  pipelineRunId: string;
  runId: string;
  stages: Array<{
    stageIndex: PipelineStageIndex;
    stageType: PipelineStageType;
    stageRunId: string;
    status: PipelineStageStatus;
    inputs: Array<PipelineRef | PipelineOutputRef>;
    outputs: PipelineOutputRef[];
    manifestId: string | null;
    reusedFromStageRunId: string | null;
  }>;
  finalOutput: PipelineOutputRef | null;
}

export interface PipelineApiClient {
  readonly simulation?: boolean;
  createPlan(input: PipelineCreatePlanInput): Promise<PipelinePlan>;
  listPlans(cursor?: string): Promise<PipelinePage<PipelinePlan>>;
  getPlan(pipelineId: string): Promise<PipelinePlan>;
  listRuns(cursor?: string): Promise<PipelinePage<PipelineRun>>;
  createRun(input: PipelineCreateRunInput): Promise<PipelineRun>;
  getRun(pipelineRunId: string): Promise<PipelineRun>;
  cancelRun(pipelineRunId: string): Promise<PipelineRun>;
  retryRun(pipelineRunId: string): Promise<PipelineRun>;
  rerunFromStage(input: PipelineRerunInput): Promise<PipelineRun>;
  previewInvalidation(input: { pipelineRunId: string; fromStage: PipelineStageIndex; reason?: string }): Promise<PipelineInvalidationPreview>;
  invalidateDownstream(input: { pipelineRunId: string; fromStage: PipelineStageIndex; reason?: string; expectedRunChecksum: string }): Promise<PipelineInvalidationPreview>;
  getLineage?(pipelineRunId: string): Promise<PipelineLineage>;
}
