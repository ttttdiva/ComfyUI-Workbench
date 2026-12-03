import type { ImageRegionPlan } from "./imageGenerationTypes";

/**
 * Typed browser boundary for the semantic production Canvas.
 *
 * Canvas nodes deliberately contain references to durable Studio objects, not
 * ComfyUI graphs, local paths, or credentials.  The HTTP adapter owns the
 * snake_case conversion and keeps transport details away from React.
 */

export type CanvasNodeKind =
  | "brief"
  | "text"
  | "script"
  | "storyboard"
  | "image"
  | "video"
  | "audio"
  | "pipeline"
  | "edit"
  | "review"
  | "export"
  | "asset";

export type CanvasNodeStatus =
  | "draft"
  | "ready"
  | "queued"
  | "running"
  | "review"
  | "accepted"
  | "stale"
  | "failed"
  | "blocked";

export type CanvasSourceType =
  | "asset"
  | "output_version"
  | "run"
  | "prompt_revision"
  | "h3_revision"
  | "h3_application"
  | "video_application"
  | "pipeline_run";

export type CanvasExecutionKind = "prompt" | "image" | "h3" | "video" | "pipeline" | "workflow" | "manual";
export type CanvasEdgeRelation = "depends_on" | "reference" | "continuation" | "audio" | "edit_input";

/** Image branch operations are resolved by the Canvas server from a parent
 * node's adopted source.  The browser sends only this semantic operation and
 * an optional uploaded mask Asset identity. */
export type CanvasImageBranchOperation = "inpaint" | "ai_edit" | "variation" | "region_edit";

/** Canvas-to-Video uses the existing Video registry while the Canvas server
 * owns source resolution, lineage, and dispatch.  The browser sends this
 * semantic operation only; it never sends an Asset/OutputVersion binding. */
export type CanvasVideoBranchOperation = "video_i2va";

export interface CanvasImageBranchSubmit {
  operation: CanvasImageBranchOperation;
  instruction: string;
  selectionId: string;
  maskFile?: File;
  /** Unbound draft: source assets are resolved from the adopted parent by the server. */
  regionPlan?: ImageRegionPlan;
  generationSettings: Record<string, string | number | boolean>;
  acceptMeteredGeneration: boolean;
}

export interface CanvasVideoBranchSubmit {
  operation: CanvasVideoBranchOperation;
  instruction: string;
  /** Server-issued verified Video workflow selector selected from catalog. */
  workflowSelectorId: string;
  /** Optional server-declared semantic media settings only. */
  generationSettings: Record<string, string | number | boolean>;
}

export type CanvasImageContextSourceType = "asset" | "output_version";
export type CanvasImageContextVisionStatus = "queued" | "unavailable" | "not_requested";
export type CanvasImageContextTaggerStatus = "ok" | "unavailable" | "unauthorized" | "not_requested";
export type CanvasImageContextEngine = "auto" | "tagger" | "vision";

export interface CanvasImageContextTag {
  tag: string;
  confidence: number;
  group?: string;
}

/** Explicit, metadata-only opt-in to the existing Canvas Agent image context tool. */
export interface CanvasImageContextRequest {
  sourceType: CanvasImageContextSourceType;
  sourceId: string;
  checksum: string;
  userInstruction: string;
  userOptIn: true;
  taggerLicenseAcknowledged?: boolean;
  idempotencyKey: string;
  imageContextEngine?: CanvasImageContextEngine;
  taggerModelId?: "cl-tagger-v2-v2_01a" | "wd-eva02-tagger-2026-canary";
}

export interface CanvasImageContextResult {
  requestedFamilies: string[];
  vision: {
    status: CanvasImageContextVisionStatus;
    jobId?: string;
    reason?: string;
  };
  tagger: {
    status: CanvasImageContextTaggerStatus;
    reason?: string;
    threshold?: number;
    tags?: CanvasImageContextTag[];
    model?: { tagger_id?: string; variant?: string; provider?: string };
  };
}

export interface CanvasExecutionBinding {
  kind: CanvasExecutionKind;
  workflowSelectorId?: string | null;
  workflowVersionId?: string | null;
  renderProfileId?: string | null;
  providerId?: string | null;
  modelId?: string | null;
  h3Mode?: "T2VA" | "I2VA" | "FL2VA" | "L2VA" | "RF2VA" | null;
  summary?: string | null;
}

export interface CanvasSourceBinding {
  bindingId: string;
  sourceType: CanvasSourceType;
  sourceId: string;
  sourceChecksum?: string | null;
  runId?: string | null;
  assetId?: string | null;
  outputVersionId?: string | null;
  adoptedAt?: string;
  /** Protected API content route supplied by the server, never a filesystem path. */
  previewUrl?: string | null;
  thumbnailUrl?: string | null;
  label?: string | null;
  mimeType?: string | null;
}

export interface CanvasStaleInput {
  sourceNodeId: string;
  sourceBindingId?: string | null;
  expectedChecksum?: string | null;
  actualChecksum?: string | null;
  reason?: string | null;
}

export interface CanvasNodePayload {
  question?: string;
  choices?: Array<{ id: string; label: string; recommended?: boolean }>;
  allowFreeText?: boolean;
  [key: string]: unknown;
}

export interface CanvasNode {
  nodeId: string;
  kind: CanvasNodeKind;
  title: string;
  instruction?: string;
  payload?: CanvasNodePayload;
  execution?: CanvasExecutionBinding | null;
  currentOutput?: CanvasSourceBinding | null;
  candidates?: CanvasSourceBinding[];
  status: CanvasNodeStatus;
  staleInputs?: CanvasStaleInput[];
  groupId?: string | null;
  orderIndex?: number;
  progress?: number | null;
  errorMessage?: string | null;
}

export interface CanvasEdge {
  edgeId: string;
  sourceNodeId: string;
  targetNodeId: string;
  sourceSlot?: string;
  targetSlot?: string;
  relation: CanvasEdgeRelation;
  /** Server-owned lineage pinned on strict multi-reference edges. */
  boundSourceType?: CanvasSourceType | null;
  boundSourceId?: string | null;
  boundSourceChecksum?: string | null;
  boundRunId?: string | null;
  boundAssetId?: string | null;
  boundOutputVersionId?: string | null;
  stale?: boolean;
}

export interface CanvasGroup {
  groupId: string;
  title: string;
  nodeIds: string[];
  orderIndex: number;
}

export interface CanvasGraph {
  schemaVersion?: 1;
  nodes: CanvasNode[];
  edges: CanvasEdge[];
  groups: CanvasGroup[];
}

export interface CanvasRevision {
  revisionId: string;
  canvasId: string;
  principalId?: string;
  workspaceId?: string;
  projectId?: string;
  revision: number;
  parentRevisionId?: string | null;
  graph: CanvasGraph;
  changeSummary?: string[];
  checksum: string;
  createdBy: "user" | "agent" | "system";
  createdAt: string;
}

export interface CanvasNodeLayout {
  x: number;
  y: number;
  width?: number | null;
  height?: number | null;
}

/** Display-only geometry for a semantic Canvas group/frame.
 *
 * Group membership, title, and order live in the immutable CanvasGraph;
 * this map is the independent layout CAS payload for the frame rectangle.
 */
export interface CanvasGroupLayout {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CanvasViewport {
  x: number;
  y: number;
  zoom: number;
}

export interface CanvasLayout {
  canvasId: string;
  revision: number;
  nodes: Record<string, CanvasNodeLayout>;
  /** Older layout snapshots may omit group geometry; clients hydrate it as an empty map. */
  groups?: Record<string, CanvasGroupLayout>;
  viewport: CanvasViewport;
  updatedAt: string;
}

export type CanvasStatus = "draft" | "active" | "completed" | "archived";
export type CanvasPresentation = "primary" | "production-graph";

export interface CanvasDocument {
  canvasId: string;
  principalId?: string;
  workspaceId?: string;
  projectId?: string;
  title: string;
  brief: string;
  currentRevisionId?: string | null;
  currentRevisionChecksum?: string | null;
  status: CanvasStatus;
  createdAt: string;
  updatedAt: string;
}

export interface CanvasHydration {
  canvas: CanvasDocument;
  revision: CanvasRevision;
  layout: CanvasLayout;
}

/**
 * Semantic handoff for creating a Storyboard from one persisted Canvas group.
 * React Flow coordinates are intentionally excluded: the group and revision
 * identifiers are the durable source of truth and the checksum is the CAS pin.
 */
export interface CanvasGroupStoryboardConversion {
  canvasId: string;
  revisionId: string;
  revisionChecksum: string;
  groupId: string;
  title: string;
}

export type CanvasActionType =
  | "add_node"
  | "update_node"
  | "remove_node"
  | "connect"
  | "disconnect"
  | "group"
  | "ungroup"
  | "reorder"
  | "bind"
  | "adopt_output"
  | "generate"
  | "regenerate"
  | "submit_review"
  | "request_revision"
  | "run_skill"
  | "apply_agent_plan";

export interface CanvasAction {
  actionId?: string;
  actionType: CanvasActionType;
  nodeId?: string;
  targetNodeId?: string;
  payload?: Record<string, unknown>;
}

export type CanvasAgentReviewedActionType = Exclude<
  CanvasActionType,
  "generate" | "regenerate" | "run_skill" | "apply_agent_plan"
>;

export interface CanvasAgentAction extends Omit<CanvasAction, "actionType"> {
  actionType: CanvasAgentReviewedActionType;
}

export interface CanvasActionResult {
  actionId: string;
  actionType: CanvasActionType;
  status: "accepted" | "rejected" | "completed" | "queued";
  message?: string;
  revision?: CanvasRevision;
  canvas?: CanvasDocument;
  hydration?: CanvasHydration;
  result?: Record<string, unknown>;
}

export interface CanvasEvent {
  eventId: string;
  canvasId: string;
  revisionId?: string | null;
  actionId?: string | null;
  eventType: string;
  actor: "user" | "agent" | "system";
  summary: string;
  createdAt: string;
}

export interface CanvasAgentPlan {
  planId: string;
  canvasId: string;
  baseRevisionId: string;
  baseRevisionChecksum: string;
  summary: string;
  actions: CanvasAgentAction[];
  status: "draft" | "ready" | "applied" | "rejected" | "stale";
  createdAt: string;
}

/** Durable proposal state that wraps a typed Canvas Agent plan.
 *
 * Canvas plans themselves intentionally stay immutable and only contain
 * reviewed semantic actions.  Proposal/session metadata lives alongside the
 * plan so the UI can show the exact review lifecycle without inventing a
 * second client-side assistant state machine.
 */
export type CanvasAgentProposalStatus = "proposed" | "applying" | "applied" | "discarded";

export interface CanvasAgentProposal {
  proposalId: string;
  canvasId: string;
  planId?: string | null;
  sessionId?: string | null;
  turnId?: string | null;
  promptRevisionId?: string | null;
  status: CanvasAgentProposalStatus;
  createdAt?: string;
}

export interface CanvasAgentJob {
  jobId: string;
  canvasId: string;
  prompt: string;
  status: "queued" | "running" | "recovering" | "succeeded" | "failed" | "cancelled" | "stale";
  /** Durable assistant generation identity (usually equal to jobId). */
  promptJobId?: string | null;
  planId?: string | null;
  plan?: CanvasAgentPlan | null;
  proposalId?: string | null;
  proposalStatus?: CanvasAgentProposalStatus | null;
  sessionId?: string | null;
  /** Assistant turn ID when the server exposes it; older servers omit it. */
  turnId?: string | null;
  promptRevisionId?: string | null;
  message?: string | null;
  createdAt: string;
}

export interface CreateCanvasInput {
  title: string;
  brief?: string;
  workspaceId?: string;
  projectId?: string;
  idempotencyKey?: string;
}

export interface UpdateCanvasInput {
  title?: string;
  brief?: string;
  status?: CanvasStatus;
  /** Optional semantic CAS pin. Primary lifecycle mutations always supply it. */
  expectedRevisionChecksum?: string;
}

export interface DuplicateCanvasInput {
  expectedRevisionId: string;
  expectedRevisionChecksum: string;
  expectedLayoutRevision: number;
  title: string;
  idempotencyKey: string;
}

export interface CanvasActionInput {
  action: CanvasAction;
  expectedRevisionId: string;
  expectedRevisionChecksum: string;
  idempotencyKey?: string;
}

export interface CanvasLayoutInput {
  /** Current mutable layout revision used for layout-only optimistic CAS. */
  revision: number;
  nodes: Record<string, CanvasNodeLayout>;
  /** Full-snapshot group/frame geometry. Omission is treated as an empty map for older clients. */
  groups?: Record<string, CanvasGroupLayout>;
  /** Full-snapshot viewport; omission would reset production geometry. */
  viewport: CanvasViewport;
}

export interface CanvasAgentJobInput {
  prompt: string;
    providerId?: string;
    modelId?: string;
    externalEgressApproved?: boolean;
    maxCostMicros?: number;
  /** Per-request consent for the official CL Tagger model license. */
  taggerLicenseAcknowledged?: boolean;
  expectedRevisionId?: string;
  expectedRevisionChecksum?: string;
  /** Selected Canvas node IDs used as review context (never asset bytes). */
  selectedNodeIds?: readonly string[];
  idempotencyKey?: string;
}

export interface CanvasApiClient {
  readonly simulation?: boolean;
  listCanvases?(): Promise<CanvasDocument[]>;
  createCanvas(input: CreateCanvasInput): Promise<CanvasHydration | CanvasDocument>;
  getCanvas(canvasId: string): Promise<CanvasHydration>;
  updateCanvas(canvasId: string, input: UpdateCanvasInput): Promise<CanvasDocument>;
  duplicateCanvas(canvasId: string, input: DuplicateCanvasInput): Promise<CanvasHydration>;
  listRevisions?(canvasId: string): Promise<CanvasRevision[]>;
  getRevision?(canvasId: string, revisionId: string): Promise<CanvasRevision>;
  getLayout?(canvasId: string): Promise<CanvasLayout>;
  updateLayout(canvasId: string, input: CanvasLayoutInput): Promise<CanvasLayout>;
  createAction(canvasId: string, input: CanvasActionInput): Promise<CanvasActionResult | CanvasHydration>;
  getAction?(canvasId: string, actionId: string): Promise<CanvasActionResult>;
  listEvents?(canvasId: string): Promise<CanvasEvent[]>;
  createAgentJob?(canvasId: string, input: CanvasAgentJobInput): Promise<CanvasAgentJob>;
  getAgentJob?(canvasId: string, jobId: string): Promise<CanvasAgentJob>;
  getConversation?(canvasId: string): Promise<import("@studio/agent-chat").Conversation>;
  cancelAgentJob?(canvasId: string, jobId: string): Promise<CanvasAgentJob>;
  getAgentPlan?(canvasId: string, planId: string): Promise<CanvasAgentPlan>;
  applyAgentPlan?(canvasId: string, planId: string, expectedRevisionChecksum?: string): Promise<CanvasActionResult | CanvasHydration>;
  discardAgentPlan?(canvasId: string, planId: string): Promise<CanvasAgentProposal>;
  /** Optional explicit image-context request; source bytes stay server-owned. */
  analyzeAssetTags?(assetId: string, input: { checksum: string; threshold: number; modelId: "cl-tagger-v2-v2_01a" | "wd-eva02-tagger-2026-canary"; licenseAcknowledged: boolean }): Promise<{ tags: CanvasImageContextTag[] }>;
  requestImageContext?(input: CanvasImageContextRequest): Promise<CanvasImageContextResult>;
  getAssetTags?(assetId: string): Promise<{ checksum: string; tags: string[]; revision: string }>;
  saveAssetTags?(assetId: string, checksum: string, tags: string[], revision: string): Promise<{ revision: string }>;
}

