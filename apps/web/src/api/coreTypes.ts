export type IdentityAssetRole = "front" | "profile" | "detail" | "expression" | "full_body";
/**
 * Browser-facing evaluation decision values.  Compare/Evaluation transport
 * uses title-cased values (``Good``/``Winner``); the adapter keeps that raw
 * value in ``transportDecision`` while the UI uses this stable lower-case
 * representation.
 */
export type EvaluationDecision = "good" | "maybe" | "needs_revision" | "reject" | "favorite" | "winner";
export type TransportEvaluationDecision = "Good" | "Maybe" | "Needs Revision" | "Reject" | "Favorite" | "Winner";

export interface IdentityAssetInput {
  label: string;
  role: IdentityAssetRole;
  weight: number;
  approved: boolean;
  traits: string[];
  /** Browser-only source handle; never serialized or persisted by the UI. */
  file?: File;
  assetId?: string;
  /** Server-owned MIME classification used by the H3 Reference picker. */
  mediaType?: "picture" | "video" | "audio";
  /** Exact server-issued MIME type; retained so H3 role filtering never guesses from a label. */
  mimeType?: string;
  durationMs?: number;
  checksum?: string;
}

/** Scoped Library asset metadata. Storage keys and transport paths never leave the adapter. */
export interface LibraryAsset {
  assetId: string;
  label: string;
  mediaType: "picture" | "video" | "audio";
  mimeType: string;
  state: "uploading" | "ready" | "quarantined" | "trashed";
  width?: number;
  height?: number;
  durationMs?: number;
  checksum: string;
  contentUrl: string;
  /** Server-owned derivative routes.  They are optional while derivatives are built. */
  thumbnailUrl?: string;
  posterUrl?: string;
}

export interface IdentityPack {
  id: string;
  name: string;
  version: number;
  status: "draft" | "published";
  assets: IdentityAssetInput[];
  createdAt: string;
  /** Transport identifiers are kept in the adapter and never rendered. */
  identityVersionId?: string;
  versionChecksum?: string;
}

export interface PatternDefinition {
  id: string;
  name: string;
  pose: string;
  composition: string;
  camera: string;
  framing: string;
  crop: string;
  gaze: string;
  background: string;
  take: string[];
  doNotTake: string[];
  sourceJobId?: string;
  version: number;
  /** Transport identifier for the immutable semantic version. */
  patternVersionId?: string;
  versionChecksum?: string;
}

export interface EvaluationInput {
  jobId: string;
  decision: EvaluationDecision;
  notes: string;
  /** Decision-only evaluations may intentionally leave all dimensions empty. */
  dimensions: Record<string, number>;
  favorite: boolean;
  winner: boolean;
  /** Exactly one canonical source is selected by the adapter. */
  outputVersionId?: string;
  assetId?: string;
  patternVersionId?: string;
  /** Lossless server decision (the UI decision is lower-case for legacy consumers). */
  transportDecision?: TransportEvaluationDecision;
  evaluationId?: string;
  sourceType?: CompareSourceType;
  sourceId?: string;
  sourceChecksum?: string;
  sourceSnapshot?: CompareSourceSnapshot;
  sourceSnapshots?: CompareSourceSnapshot[];
  compareId?: string;
  comparisonChecksum?: string;
  expectedComparisonChecksum?: string;
  winnerGalleryId?: string;
  receiptId?: string;
  receiptLineage?: Record<string, unknown>;
  stage?: string;
  stageId?: string;
  score?: number;
  reason?: string;
  tags?: string[];
  evaluator?: string;
  evaluatorPrincipalId?: string;
  idempotencyKey?: string;
  requestDigest?: string;
  immutable?: true;
  createdAt?: string;
  updatedAt?: string;
}

export interface CoreComposePreviewInput {
  identityVersionId: string;
  patternVersionIds: string[];
  renderProfileId: string;
  seeds: number[];
  idempotencyKey?: string;
}

export interface CoreComposePreview {
  composePlanId: string;
  patternVersionIds: string[];
  seeds: number[];
}

/** Session scope resolved by the authenticated API session. */
export interface CoreSession {
  workspaceId: string;
  projectId?: string;
  /** Authenticated server-issued principal used by scoped transfer APIs. */
  principalId?: string;
  expiresAt?: string;
}

/** Server-owned render profile option; only verified/enabled entries are selectable. */
export interface RenderProfileOption {
  value: string;
  label: string;
  hint: string;
  verification: "verified" | "unverified" | "blocked";
  enabled?: boolean;
  available?: boolean;
  workflowVersionId?: string;
  selectorId?: string;
  /** Server-resolved image selection bound to this workflow profile. */
  imageModelSelectionId?: string;
  /** Immutable SHA-256 of the image execution binding. */
  bindingChecksum?: string;
  /** Explicit binding state used by Core Image to fail closed. */
  bound?: boolean;
  modelLabel?: string;
  evidenceIds?: string[];
  /** Opaque server projection retained for diagnostics; never authored by the browser. */
  imageExecutionBinding?: Record<string, unknown>;
}

export interface WorkflowSelectorResolution {
  selectorId: string;
  renderProfileId: string;
  workflowVersionId: string;
  capabilityIds: string[];
  preflight: "ready" | "warning" | "disabled";
  reason?: string;
  imageModelSelectionId?: string;
  bindingChecksum?: string;
}

export interface CoreGalleryItem {
  parentOutputVersionId?: string;
  id: string;
  workspaceId?: string;
  projectId?: string;
  outputVersionId?: string;
  assetId?: string;
  patternVersionId?: string;
  /** Server-issued immutable source facts used by Compare/Evaluation. */
  /** Compare source type, kept separate from canvas/media `sourceType`. */
  canonicalSourceType?: CompareSourceType;
  sourceId?: string;
  checksum?: string;
  backingAssetId?: string;
  backingAssetChecksum?: string;
  pipelineOutputId?: string;
  runId?: string;
  stageId?: string;
  stageIndex?: number;
  manifestId?: string;
  decision?: string;
  favorite: boolean;
  stage: string;
  thumbnailKey?: string;
  /** Canonical same-origin media routes; never storage keys or absolute paths. */
  thumbnailUrl?: string;
  posterUrl?: string;
  contentUrl?: string;
  mediaType?: "picture" | "video" | "audio";
  mimeType?: string;
  width?: number;
  height?: number;
  durationMs?: number;
  createdAt: string;
}

/** Canonical source kinds accepted by an Evaluation/Compare snapshot. */
export type CompareSourceType = "asset" | "output_version" | "stage" | "pattern_version";

/** Immutable source facts returned by the server.  IDs/checksums are never
 * generated by the browser; an absent checksum is rendered as unavailable. */
export interface CompareSourceSnapshot {
  galleryId: string;
  sourceType: CompareSourceType;
  sourceId: string;
  checksum: string;
  backingAssetId?: string;
  backingAssetChecksum?: string;
  outputVersionId?: string;
  pipelineOutputId?: string;
  runId?: string;
  stageId?: string;
  stageIndex?: number;
  manifestId?: string;
  patternVersionId?: string;
  workspaceId?: string;
  projectId?: string;
  stage?: string;
  label?: string;
  mediaType?: "picture" | "video" | "audio";
  mimeType?: string;
  thumbnailUrl?: string;
  posterUrl?: string;
  contentUrl?: string;
  width?: number;
  height?: number;
  durationMs?: number;
  state?: "ready" | "quarantined" | "trashed" | "archived";
}

export interface CoreCompareSet {
  compareId: string;
  comparisonChecksum: string;
  /** Ordered immutable source snapshots returned by the Compare API. */
  sourceSnapshots: CompareSourceSnapshot[];
  galleryIds?: string[];
  groupBy?: "pattern" | "seed" | "stage";
  workspaceId?: string;
  projectId?: string;
  winnerGalleryId?: string;
  winner?: CompareSourceSnapshot;
  winnerChecksum?: string;
  evaluationId?: string;
  expectedComparisonChecksum?: string;
  requestDigest?: string;
  status?: "open" | "winner_saved";
  receiptId?: string;
  decisionSequence?: number;
  receiptLineage?: Record<string, unknown>;
  createdAt: string;
  updatedAt?: string;
  /** Optional projection returned by winner save; the API remains authority. */
  evaluation?: EvaluationInput;
}

export interface CoreCompareCreateInput {
  /** At least two canonical Gallery IDs are required by the server. */
  galleryIds: string[];
  groupBy?: "pattern" | "seed" | "stage";
  idempotencyKey?: string;
}

export interface CoreCompareWinnerInput {
  galleryId: string;
  expectedComparisonChecksum: string;
  idempotencyKey?: string;
  /** Typed source intent; checksum and lineage are always server-owned. */
  winner?: { sourceType: "gallery"; sourceId: string };
  decision?: EvaluationDecision | TransportEvaluationDecision;
  score?: number;
  reason?: string;
  notes?: string;
  dimension?: Record<string, number>;
  dimensions?: Record<string, number>;
  tags?: string[];
}

export interface CoreCursorPage<T> {
  items: T[];
  nextCursor?: string;
  hasMore?: boolean;
}

export interface CoreBatchInput {
  composePlanId: string;
  identityVersionId?: string;
  patternVersionIds: string[];
  seeds: number[];
  profile: string;
  patternNames: Record<string, string>;
}

export interface CoreBatchResult {
  batchId: string;
  jobs: import("./types").Job[];
  /** Adapter-only mapping used for cancel/retry; never rendered. */
  itemIds?: Record<string, string>;
}

export interface CoreStudioApiClient {
  /** Hydration helpers are optional for narrow test fakes. */
  getSession?(): Promise<CoreSession>;
  listIdentityPacks?(): Promise<IdentityPack[]>;
  getIdentityPack?(packId: string): Promise<IdentityPack>;
  listPatterns?(): Promise<PatternDefinition[]>;
  getPattern?(patternId: string): Promise<PatternDefinition>;
  listRenderProfiles?(): Promise<RenderProfileOption[]>;
  resolveWorkflowSelector?(renderProfileId: string, requiredCapabilityIds?: string[]): Promise<WorkflowSelectorResolution>;
  /** Cursor-aware page contract used by every Queue/History consumer. */
  listJobsPage(cursor?: string): Promise<CoreCursorPage<import("./types").Job>>;
  listBatches?(): Promise<CoreBatchResult[]>;
  listGallery?(cursor?: string): Promise<{ items: CoreGalleryItem[]; nextCursor?: string; hasMore: boolean }>;
  /** Compare is the canonical immutable Gallery/Evaluation aggregate. */
  createCompare?(input: CoreCompareCreateInput): Promise<CoreCompareSet>;
  getCompare?(compareId: string): Promise<CoreCompareSet>;
  saveCompareWinner?(compareId: string, input: CoreCompareWinnerInput): Promise<CoreCompareSet>;
  listEvaluations?(): Promise<EvaluationInput[]>;
  /** Current-scope Library assets; source paths/storage keys stay adapter-only. */
  listAssetsPage(cursor?: string): Promise<CoreCursorPage<LibraryAsset>>;
  /** Upload metadata includes the server-persisted human-facing label. */
  uploadAssetWithMetadata?(file: File, label?: string): Promise<LibraryAsset>;
  /** Rename one scoped Library asset; the CAS checksum/content route is unchanged. */
  renameAsset?(assetId: string, label: string): Promise<LibraryAsset>;
  /** Fetches a canonical protected Asset content route with the memory token. */
  getAssetMedia?(contentUrl: string): Promise<Blob>;
  uploadAsset(file: File, label?: string): Promise<string>;
  createIdentityPack(input: Omit<IdentityPack, "id" | "version" | "status" | "createdAt">): Promise<IdentityPack>;
  publishIdentityPack(packId: string): Promise<IdentityPack>;
  createPattern(input: Omit<PatternDefinition, "id" | "version">): Promise<PatternDefinition>;
  createComposePreview(input: CoreComposePreviewInput): Promise<CoreComposePreview>;
  createBatch(input: CoreBatchInput): Promise<CoreBatchResult>;
  getBatch(batchId: string): Promise<CoreBatchResult>;
  getJob(jobId: string): Promise<import("./types").Job>;
  cancelJob(jobId: string): Promise<import("./types").Job>;
  retryJob(jobId: string): Promise<import("./types").Job>;
  cancelBatchItem(batchId: string, jobId: string): Promise<import("./types").Job>;
  retryBatchItem(batchId: string, jobId: string): Promise<import("./types").Job>;
  rerollJob(jobId: string, seed: number): Promise<import("./types").Job>;
  saveEvaluation(input: EvaluationInput): Promise<EvaluationInput>;
}
