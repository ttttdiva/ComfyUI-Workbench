import type { ImageGenerationSemanticInput } from "./imageGenerationTypes";
import type { Job } from "./types";
import type { StyleComparisonClient } from "./styleComparisonTypes";

/**
 * Browser-facing contracts for Generic Prompt Program V2.
 *
 * The server owns the compiled program, schema, component revisions and
 * deterministic selection.  These types intentionally model only the public
 * projection; canonical provider/workflow fields never cross this boundary.
 */

export type MaterialCategory = "character" | "style" | "prop" | "background" | "outfit";
export type MaterialAssetRole = "primary" | "outfit" | "face" | "full_body" | "style" | "other";
export interface MaterialReferenceAsset { assetId: string; checksum: string; role: MaterialAssetRole; label?: string; note?: string }

export type PromptComponentKind = "selectable" | "fragment";
export type PromptComponentStatus = "active" | "archived";
export type PromptStageMode = "random" | "fixed" | "off";
export type PromptProgramKind = "generic" | "character_scene" | "built_in_scene" | "direct_compose" | string;

export const BUILT_IN_SCENE_ROLES = [
  "pose",
  "character",
  "outfit",
  "expression",
  "background",
  "camera",
  "lighting",
] as const;
export type BuiltInSceneRole = (typeof BUILT_IN_SCENE_ROLES)[number];

/** Roles accepted by the keyboard-first Direct Compose surface. */
export const DIRECT_COMPOSE_ROLES = [
  "pose",
  "character",
  "outfit",
  "expression",
  "situation",
  "composition",
  "background",
  "camera",
  "lighting",
] as const;
export type DirectComposeRole = (typeof DIRECT_COMPOSE_ROLES)[number];

export interface PromptCompatibility {
  provides: string[];
  requiresAll: string[];
  requiresAny: string[];
  excludes: string[];
}

export interface PromptTemplateSegment {
  /** 生タグとしてprovider別に描画する。省略は従来のtemplate。 */
  literalTag?: boolean;
  segmentKey: string;
  category: string;
  templateSource: string;
  weight: number;
}

export interface PromptComponentMetadata {
  allowDuplicate?: boolean;
  identityVersion?: string;
  partySizes?: number[];
  frameCount?: number;
  garmentStates?: string[];
  visibleRegions?: string[];
  [key: string]: unknown;
}

export interface PromptComponentRevision {
  componentRevisionId: string;
  componentId: string;
  revision: number;
  label: string;
  templateSource: string;
  defaultCategory?: string;
  positiveSegments: PromptTemplateSegment[];
  negativeTemplateSource: string;
  naturalText?: string | null;
  referenceAssets?: MaterialReferenceAsset[];
  provenance?: Record<string, unknown>;
  parameters: Record<string, unknown>;
  exports: Record<string, unknown>;
  compatibility: PromptCompatibility;
  metadata: PromptComponentMetadata;
  baseWeight: number;
  qualityScore: number;
  checksum: string;
  immutable: true;
  createdByPrincipalId?: string;
  createdAt: string;
  /** Public AST summary. The full AST is server-owned and may be omitted. */
  astSummary?: PromptTemplateAstSummary;
}

export interface PromptComponent {
  componentId: string;
  materialCategory?: MaterialCategory | null;
  handle?: string | null;
  aliases?: string[];
  workspaceId?: string;
  projectId?: string;
  componentKind: PromptComponentKind;
  roleId?: string;
  namespacePath: string;
  status: PromptComponentStatus;
  latestRevisionId: string;
  latestRevision?: PromptComponentRevision;
  createdByPrincipalId?: string;
  createdAt: string;
  updatedAt: string;
  revisions?: PromptComponentRevision[];
}

export interface PromptTemplateAstSummary {
  nodeCount?: number;
  references?: string[];
  variables?: string[];
  parameters?: string[];
  choices?: number;
  maxDepth?: number;
  [key: string]: unknown;
}

export interface PromptComponentQuery {
  componentKind?: PromptComponentKind;
  roleId?: string;
  status?: PromptComponentStatus;
  namespacePrefix?: string;
  includeRevisions?: boolean;
}

export interface PromptComponentRevisionInput {
  label: string;
  templateSource?: string;
  defaultCategory?: string;
  positiveSegments?: PromptTemplateSegment[];
  negativeTemplateSource?: string;
  naturalText?: string | null;
  referenceAssets?: MaterialReferenceAsset[];
  provenance?: Record<string, unknown>;
  parameters?: Record<string, unknown>;
  exports?: Record<string, unknown>;
  compatibility?: Partial<PromptCompatibility>;
  /** Import-friendly aliases accepted by the API adapter. */
  providesLabels?: string[];
  requiresAllLabels?: string[];
  requiresAnyLabels?: string[];
  excludesLabels?: string[];
  definition?: Record<string, unknown>;
  metadata?: PromptComponentMetadata;
  baseWeight?: number;
  qualityScore?: number;
  expectedLatestRevisionId?: string;
  idempotencyKey?: string;
}

export interface PromptComponentCreateInput extends PromptComponentRevisionInput {
  componentKind: PromptComponentKind;
  materialCategory?: MaterialCategory | null;
  handle?: string | null;
  aliases?: string[];
  roleId?: string;
  namespacePath: string;
  collectionKey?: string;
  idempotencyKey?: string;
}

export type PromptComponentBulkCreateItem = Omit<PromptComponentCreateInput, "idempotencyKey">;

export interface PromptComponentBulkCreateInput {
  components: PromptComponentBulkCreateItem[];
  idempotencyKey?: string;
}

export interface PromptTemplateValidationResult {
  valid: boolean;
  astSummary?: PromptTemplateAstSummary;
  errors: PromptTemplateIssue[];
  warnings: PromptTemplateIssue[];
  normalizedSource?: string;
}

export interface PromptTemplateIssue {
  code: string;
  message: string;
  line?: number;
  column?: number;
  excerpt?: string;
}

export interface PromptProgramStage {
  stageId: string;
  roleId: string;
  label: string;
  kind?: "select_one" | "select_optional" | "for_each_slot_select_one" | string;
  dependsOn?: string[];
  slotCountSourceStageId?: string;
  providesPartySize?: boolean;
  renderOrder?: number;
  required?: boolean;
  repeat?: "once" | "slot" | "party" | string;
  defaultMode?: PromptStageMode;
  optional?: boolean;
  namespacePrefixes?: string[];
  metadata?: Record<string, unknown>;
}

export interface PromptProgramRevision {
  programRevisionId: string;
  programId: string;
  revision: number;
  label: string;
  kind: PromptProgramKind;
  programKind?: PromptProgramKind;
  requiredRoleIds?: string[];
  maxPartySize?: number;
  stages: PromptProgramStage[];
  checksum: string;
  immutable: true;
  createdAt: string;
}

export interface PromptProgram {
  programId: string;
  label: string;
  status: PromptComponentStatus;
  latestRevisionId: string;
  latestRevision?: PromptProgramRevision;
  revisions?: PromptProgramRevision[];
  createdAt: string;
  updatedAt: string;
}

export interface PromptSchemaRevision {
  promptSchemaRevisionId: string;
  promptSchemaId: string;
  revision: number;
  label: string;
  dialect?: string;
  promptDialect?: "stable_diffusion" | "plain" | string;
  categoryOrder: string[];
  reusableTags?: Array<string | Record<string, unknown>>;
  transformRules?: Array<Record<string, unknown>> | Record<string, unknown>;
  compilerPolicy?: Record<string, unknown>;
  checksum: string;
  immutable: true;
  createdAt: string;
}

export interface PromptSchema {
  promptSchemaId: string;
  label: string;
  status: PromptComponentStatus;
  latestRevisionId: string;
  latestRevision?: PromptSchemaRevision;
  revisions?: PromptSchemaRevision[];
  createdAt: string;
  updatedAt: string;
}

export interface PromptStageOverride {
  stageId: string;
  slotIndex?: number;
  mode: PromptStageMode;
  fixedComponentRevisionId?: string;
  namespacePrefix?: string;
  namespacePrefixes?: string[];
}

export interface PromptProgramLock {
  stageId: string;
  slotIndex?: number;
}

export interface PromptProgramPreviewInput {
  imageRequest: ImageGenerationSemanticInput;
  programRevisionId: string;
  promptSchemaRevisionId: string;
  sampleCount: number;
  masterSeed?: number;
  partySize?: "auto" | 1 | 2 | 3;
  requestedPartySize?: 1 | 2 | 3;
  contextLabels?: string[];
  scoring?: Record<string, unknown>;
  stageOverrides: PromptStageOverride[];
  locks?: PromptProgramLock[];
  idempotencyKey: string;
}

export interface PromptProgramMemberView {
  stageId: string;
  roleId: string;
  slotIndex?: number;
  componentId: string;
  componentRevisionId: string;
  componentChecksum?: string;
  namespacePath: string;
  label: string;
  mode: "random" | "fixed";
  score: Record<string, unknown>;
}

/** Public, typed prompt atom projection.  The server remains the renderer;
 * the browser only inspects the atom text and its immutable provenance. */
export interface PromptAtomView {
  literalTag?: boolean;
  atomKey: string;
  text: string;
  category: string;
  weight: number;
  channel: "positive" | "negative" | string;
  componentId?: string;
  componentRevisionId?: string;
  componentChecksum?: string;
  stageId?: string;
  slotIndex?: number;
  frameIndex?: number;
  ruleId?: string;
  labels: string[];
  suppressed: boolean;
}

export interface PromptPlacementView {
  x: number;
  y: number;
  region?: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
}

export interface PromptStructuredSectionView {
  scope: "common" | "slot" | string;
  slotIndex?: number;
  positiveAtoms: PromptAtomView[];
  negativeAtoms: PromptAtomView[];
  placement?: PromptPlacementView;
}

export interface PromptStructuredContentView {
  common: PromptStructuredSectionView;
  slots: PromptStructuredSectionView[];
  rendererTarget: string;
  rendererVersion: string;
}

export interface PromptFiredRuleView {
  ruleId: string;
  scope: string;
  reason: string;
  priority: number;
  slotIndex?: number;
  action: string;
  atomKeys: string[];
  conditionLabels: string[];
}

export interface PromptBacktrackingTraceView {
  stageId: string;
  slotIndex?: number;
  attempt: number;
  componentRevisionId?: string;
  reason: string;
  locked: boolean;
}

export interface PromptContributionView {
  componentId?: string;
  componentRevisionId?: string;
  componentChecksum?: string;
  stageId?: string;
  slotIndex?: number;
  positiveAtoms: PromptAtomView[];
  negativeAtoms: PromptAtomView[];
  negativeFragments: string[];
}

export interface PromptCapabilityIssueView {
  code: string;
  message: string;
  action?: string;
  retryable?: boolean;
}

export interface PromptExecutionView {
  strategy: string;
  status: string;
  capabilityId?: string;
  capabilityStatus?: string;
  issues: PromptCapabilityIssueView[];
}

export interface PromptSequenceProjectionView {
  available: boolean;
  reason?: string;
  issues: PromptCapabilityIssueView[];
}

export interface PromptProgramCombination {
  combinationId: string;
  ordinal: number;
  partySize: number;
  poseFrameIndex?: number;
  poseFrameId?: string;
  poseFrameChecksum?: string;
  poseFrameCount?: number;
  structured?: PromptStructuredContentView;
  promptProfileId?: string;
  promptProfileVersion?: string;
  rendererTarget?: string;
  rendererVersion?: string;
  members: PromptProgramMemberView[];
  basePositivePrompt?: string;
  baseNegativePrompt?: string;
  commonPrompt: string;
  slotPrompts: string[];
  commonNegativePrompt?: string;
  slotNegativePrompts?: string[];
  positivePrompt: string;
  negativePrompt: string;
  flatPositivePrompt?: string;
  flatNegativePrompt?: string;
  placements?: Array<PromptPlacementView | undefined>;
  execution?: PromptExecutionView;
  firedRules?: PromptFiredRuleView[];
  backtrackingTraces?: PromptBacktrackingTraceView[];
  contributions?: PromptContributionView[];
  sequenceProjection?: PromptSequenceProjectionView;
  combinationChecksum?: string;
  compiledPlanChecksum?: string;
  sampleSeed: number;
  variableTraces: Record<string, unknown>[];
  referenceTraces: Record<string, unknown>[];
  choiceTraces: Record<string, unknown>[];
  ruleTraces: Record<string, unknown>[];
  visibilityTraces: Record<string, unknown>[];
  rejectionSummary: Record<string, unknown>;
  score: Record<string, unknown>;
}

export interface PromptProgramPreview {
  schemaVersion: "2.0" | string;
  previewId: string;
  parentPreviewId?: string;
  sourceCombinationId?: string;
  program: { id: string; revisionId: string; label: string; checksum: string };
  promptSchema: { id: string; revisionId: string; label: string; checksum: string };
  masterSeed: number;
  sampleCount: number;
  imageRequest: ImageGenerationSemanticInput;
  stageOverrides: PromptStageOverride[];
  combinations: PromptProgramCombination[];
  createdAt: string;
}

export interface PromptProgramPreviewSummary {
  previewId: string;
  programLabel?: string;
  schemaLabel?: string;
  masterSeed?: number;
  sampleCount: number;
  combinationCount?: number;
  createdAt: string;
}

export interface PromptProgramRerollInput {
  sourceCombinationId: string;
  locks: PromptProgramLock[];
  lockedStages?: PromptProgramLock[];
  sampleCount: number;
  masterSeed?: number;
  idempotencyKey: string;
}

export interface PromptProgramSubmitInput {
  combinationIds: string[];
  idempotencyKey: string;
}

export interface PromptProgramSubmitItem {
  combinationId: string;
  runId?: string;
  job: Job;
  replayed: boolean;
}

export interface PromptProgramSubmitResult {
  previewId: string;
  items: PromptProgramSubmitItem[];
}

/** Identity-only Prompt Bundle projection.  Template/prompt text stays server-owned. */
export interface PromptBundleComponentIdentity {
  componentId: string;
  componentRevisionId: string;
  revision: number;
  componentKind: PromptComponentKind;
  roleId?: string;
  namespacePath: string;
  label: string;
}

export interface PromptBundleRoleOverride {
  stageId: string;
  roleId: string;
  slotIndex?: number;
  mode: "fixed";
  fixedComponentRevisionId: string;
  component: PromptBundleComponentIdentity;
}

export interface PromptBundleFragment {
  componentId: string;
  componentRevisionId: string;
  revision: number;
  componentKind: "fragment";
  namespacePath: string;
  label: string;
}

export interface PromptBundle {
  id: string;
  label: string;
  description?: string;
  partySize: 1 | 2 | 3;
  available: boolean;
  unavailableReasons: string[];
  roleOverrides: PromptBundleRoleOverride[];
  fragments: PromptBundleFragment[];
}

export interface VariationSceneSet {
  id: string;
  label: string;
  description?: string;
  namespacePrefix: string;
  /** Ordered Situation component IDs/namespaces from the starter definition. */
  steps: string[];
}

export interface VariationSequenceProjectionInput {
  combinationId: string;
  title?: string;
  operationIdempotencyKey: string;
}

/** Server-created existing Sequence projection returned by Variation. */
export interface VariationSequenceProjectionResult {
  sequenceId: string;
  frameCount: number;
  title?: string;
  sequence?: Record<string, unknown>;
  projectionId?: string;
  replayed: boolean;
  provenance?: Record<string, unknown>;
}

export interface MaterialMention { componentId: string; latestRevisionId: string; checksum: string; handle: string; label: string; materialCategory: MaterialCategory | null; primaryAssetId: string | null }

export interface VariationProgramApiClient {
  searchMentions(query: string): Promise<MaterialMention[]>;
  suggestMaterialTitle(input: { category: MaterialCategory; tags: string[]; caption: string; approved: boolean; externalEgress: boolean; maxCostMicros?: number; providerId?: string; modelId?: string }): Promise<{ title: string; handle: string }[]>;
  promptFromVideoComponents?(input: import("./videoPromptComponents").VideoComponentRequest): Promise<import("./videoPromptComponents").VideoComponentResult>;
  getProjectSettings?(): Promise<{ promptProfileRulesEnabled: boolean }>;
  putProjectSettings?(enabled: boolean): Promise<{ promptProfileRulesEnabled: boolean }>;
  /** 同じ認証・Project scopeで保存済みStyle比較を操作する。 */
  styleComparisons?: StyleComparisonClient;
  listComponents(query?: PromptComponentQuery): Promise<PromptComponent[]>;
  listComponentCatalog?(): Promise<PromptComponent[]>;
  getComponent(componentId: string): Promise<PromptComponent>;
  createComponent(input: PromptComponentCreateInput): Promise<PromptComponent>;
  patchComponent(componentId: string, input: { materialCategory: MaterialCategory | null; handle: string | null; aliases: string[] }): Promise<PromptComponent>;
  bulkCreateComponents(input: PromptComponentBulkCreateInput): Promise<PromptComponent[]>;
  createComponentRevision(componentId: string, input: PromptComponentRevisionInput): Promise<PromptComponent>;
  archiveComponent(componentId: string, expectedLatestRevisionId?: string): Promise<PromptComponent>;
  restoreComponent(componentId: string, expectedLatestRevisionId?: string): Promise<PromptComponent>;
  validateTemplate(source: string, options?: { componentKind?: PromptComponentKind; roleId?: string; defaultCategory?: string }): Promise<PromptTemplateValidationResult>;

  listPrograms(): Promise<PromptProgram[]>;
  getProgram(programId: string): Promise<PromptProgram>;
  listPromptSchemas(): Promise<PromptSchema[]>;
  getPromptSchema(promptSchemaId: string): Promise<PromptSchema>;
  /** Optional additive catalog; absent deployments expose an empty state. */
  listPromptBundles?(): Promise<PromptBundle[]>;
  /** Authenticated ordered Situation namespace catalog for CG sets. */
  listSceneSets?(): Promise<VariationSceneSet[]>;

  listPreviews(limit?: number): Promise<PromptProgramPreviewSummary[]>;
  getPreview(previewId: string): Promise<PromptProgramPreview>;
  createPreview(input: PromptProgramPreviewInput): Promise<PromptProgramPreview>;
  rerollPreview(previewId: string, input: PromptProgramRerollInput): Promise<PromptProgramPreview>;
  submitPreview(previewId: string, input: PromptProgramSubmitInput): Promise<PromptProgramSubmitResult>;
  /** Projects a server-saved multi-frame Pose into the existing Sequence. */
  projectSequence?(previewId: string, input: VariationSequenceProjectionInput): Promise<VariationSequenceProjectionResult>;
  /** Convert a TXT/YAML/JSON wildcard file into fragment drafts (no writes). */
  parseWildcards?(input: WildcardParseInput): Promise<WildcardParseResult>;
  /** Render concrete prompts from a template against active fragments (no writes). */
  expandTemplate?(input: WildcardExpandInput): Promise<WildcardExpandResult>;
}

export type WildcardFormat = "txt" | "yaml" | "json";

export interface WildcardParseInput {
  format: WildcardFormat;
  namespacePath: string;
  content: string;
}

export interface WildcardDraft {
  namespacePath: string;
  label: string;
  templateSource: string;
  optionCount: number;
}

export interface WildcardParseResult {
  items: WildcardDraft[];
  errors: string[];
}

export interface WildcardExpandInput {
  templateSource: string;
  mode: "random" | "sequential";
  count: number;
  masterSeed?: number;
  offset?: number;
}

export interface WildcardExpansionItem {
  ordinal: number;
  prompt: string;
  references: string[];
}

export interface WildcardExpandResult {
  items: WildcardExpansionItem[];
  /** Number of sequential combinations (null in random mode). */
  sequentialTotal: number | null;
  hasSequential: boolean;
  truncated: boolean;
}

export type VariationProgramApiClientOptions = {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  getToken?: () => string | undefined;
  auth?: { fetch?: typeof fetch };
};
