import {
  normalizeSequence,
  normalizeSequenceTemplate,
  type SequenceApiClient,
  type SequenceCreateInput,
  type SequenceGenerateInput,
  type SequenceItem,
  type SequenceUpdateInput,
} from "./sequenceTypes";
import {
  normalizeStoryboardPlannerProposal,
  type StoryboardPlannerApplyInput,
  type StoryboardPlannerApplyResponse,
  type StoryboardPlannerCancelResponse,
  type StoryboardPlannerProposal,
  type StoryboardReusableCharacterContext,
} from "../storyboardPlannerTypes";

type JsonRecord = Record<string, unknown>;

export class SequenceApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryable: boolean;
  readonly detail?: JsonRecord;
  /** Scope-owned Character candidates returned with a character_ambiguous response. */
  readonly characterCandidates?: unknown[];
  readonly characterQuery?: string;

  constructor(status: number, code: string, message: string, retryable = false, detail?: JsonRecord) {
    super(message);
    this.name = "SequenceApiError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
    this.detail = detail;
    this.characterCandidates = Array.isArray(detail?.candidates) ? detail.candidates : undefined;
    this.characterQuery = typeof detail?.query === "string" ? detail.query : undefined;
  }
}

export interface SequenceApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
}

/**
 * Canonical whole-Storyboard planning input.  The aliases are intentionally
 * accepted at this adapter boundary so older browser callers can migrate
 * without changing the wire contract.
 */
export interface SequenceStoryboardPlanInput {
  direction?: string;
  intent?: string;
  description?: string;
  sceneCount?: number;
  requestedSceneCount?: number;
  context?: StoryboardReusableCharacterContext;
  characterContext?: StoryboardReusableCharacterContext;
  characterId?: string;
  characterQuery?: string;
  globalMaterial?: JsonRecord;
  providerId?: string;
  modelId?: string;
  revision?: number;
  baseRevision?: number;
  sequenceRevision?: number;
  imageModelSelectionId?: string;
  operationIdempotencyKey?: string;
  idempotencyKey?: string;
  signal?: AbortSignal;
}

/** Apply fences are kept explicit; notably baseRevision is never inferred from revision. */
export interface SequenceStoryboardApplyInput {
  proposal?: StoryboardPlannerProposal;
  proposalId?: string;
  expectedProposalChecksum?: string;
  expectedSequenceRevision?: number;
  revision?: number;
  baseRevision?: number;
  operationIdempotencyKey?: string;
  idempotencyKey?: string;
  preserveUnplannedItems?: boolean;
  allowDestructiveRemoval?: boolean;
  force?: boolean;
  signal?: AbortSignal;
}

export type SequenceStoryboardProposal = StoryboardPlannerProposal;

export type SequenceStoryboardApplyResult = StoryboardPlannerApplyResponse;

export type SequenceStoryboardCancelResult = StoryboardPlannerCancelResponse;

export interface SequenceStoryboardApiClient {
  planStoryboard(sequenceId: string, input?: SequenceStoryboardPlanInput): Promise<SequenceStoryboardProposal>;
  getStoryboardPlan(sequenceId: string, proposalId: string): Promise<SequenceStoryboardProposal>;
  applyStoryboardPlan(sequenceId: string, proposalId: string, input: SequenceStoryboardApplyInput & Pick<StoryboardPlannerApplyInput, "proposal" | "baseRevision" | "revision" | "expectedProposalChecksum" | "operationIdempotencyKey">): Promise<SequenceStoryboardApplyResult>;
  applyStoryboardPlan(sequenceId: string, input: SequenceStoryboardApplyInput & { proposalId: string } & Pick<StoryboardPlannerApplyInput, "proposal" | "baseRevision" | "revision" | "expectedProposalChecksum" | "operationIdempotencyKey">): Promise<SequenceStoryboardApplyResult>;
  cancelStoryboardPlan(sequenceId: string, proposalId: string, input?: Pick<SequenceStoryboardApplyInput, "signal">): Promise<SequenceStoryboardCancelResult>;
}

export type SequenceApiClientWithStoryboard = SequenceApiClient & SequenceStoryboardApiClient;

const record = (value: unknown): JsonRecord => value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};

const textValue = (value: unknown): string | undefined => typeof value === "string" ? value : undefined;
const numberValue = (value: unknown): number | undefined => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const firstValue = (source: JsonRecord, ...keys: string[]): unknown => {
  for (const key of keys) if (source[key] !== undefined && source[key] !== null) return source[key];
  return undefined;
};
const stringList = (value: unknown): string[] => Array.isArray(value)
  ? value.filter((item): item is string => typeof item === "string")
  : typeof value === "string" && value.trim() ? [value] : [];
const canonicalStringList = (value: unknown, label: string): string[] => {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) throw invalidStoryboardRequest("storyboard_scene_field_invalid", `${label} must be an array.`);
  return value.filter((item): item is string => typeof item === "string");
};

function wireComponentRefs(value: unknown): JsonRecord[] {
  if (!Array.isArray(value)) return [];
  return value.map((value) => {
    const ref = record(value);
    const result: JsonRecord = {};
    const componentId = firstValue(ref, "component_id", "componentId");
    const componentRevisionId = firstValue(ref, "component_revision_id", "componentRevisionId", "revision_id", "revisionId");
    if (componentId !== undefined) result.component_id = componentId;
    if (componentRevisionId !== undefined) result.component_revision_id = componentRevisionId;
    for (const [target, keys] of [["checksum", ["checksum"]], ["label", ["label"]], ["role", ["role"]]] as const) {
      const item = firstValue(ref, ...keys);
      if (item !== undefined) result[target] = item;
    }
    return result;
  });
}

function wireContext(value: unknown): JsonRecord {
  const source = record(value);
  const output: JsonRecord = {};
  const fields: Array<[string, string[]]> = [
    ["character_name", ["character_name", "characterName"]],
    ["character_id", ["character_id", "characterId"]],
    ["character_alias", ["character_alias", "characterAlias"]],
    ["base_positive", ["base_positive", "basePositive"]],
    ["base_negative", ["base_negative", "baseNegative"]],
    ["global_style", ["global_style", "globalStyle"]],
    ["invariant_outfit", ["invariant_outfit", "invariantOutfit"]],
    ["quality_constraints", ["quality_constraints", "qualityConstraints"]],
  ];
  for (const [target, keys] of fields) {
    const item = firstValue(source, ...keys);
    if (item !== undefined) output[target] = item;
  }
  const refs = firstValue(source, "identity_component_refs", "identityComponentRefs");
  if (Array.isArray(refs)) output.identity_component_refs = wireComponentRefs(refs);
  return output;
}

function wireCharacterCandidate(value: unknown): JsonRecord {
  const source = record(value);
  const result: JsonRecord = {
    character_id: firstValue(source, "character_id", "characterId", "id") ?? "",
    name: firstValue(source, "name") ?? "",
    canonical_tag: firstValue(source, "canonical_tag", "canonicalTag") ?? "",
    aliases: stringList(firstValue(source, "aliases", "ja_aliases", "jaAliases")),
    works: stringList(firstValue(source, "works", "work_names", "workNames")),
    identity_component_refs: wireComponentRefs(firstValue(source, "identity_component_refs", "identityComponentRefs", "prompt_component_refs", "promptComponentRefs")),
  };
  return result;
}

function wireCharacterProposal(value: unknown): JsonRecord {
  const source = record(value);
  const result: JsonRecord = {
    name: firstValue(source, "name", "character_name", "characterName") ?? "",
    aliases: stringList(firstValue(source, "aliases", "ja_aliases", "jaAliases")),
    positive_prompt: firstValue(source, "positive_prompt", "positivePrompt", "prompt", "base_positive", "basePositive") ?? "",
    negative_prompt: firstValue(source, "negative_prompt", "negativePrompt", "base_negative", "baseNegative") ?? "",
  };
  for (const [target, keys] of [
    ["canonical_tag", ["canonical_tag", "canonicalTag"]],
    ["global_style", ["global_style", "globalStyle"]],
    ["invariant_outfit", ["invariant_outfit", "invariantOutfit"]],
    ["quality_constraints", ["quality_constraints", "qualityConstraints"]],
  ] as const) {
    const item = firstValue(source, ...keys);
    if (item !== undefined) result[target] = item;
  }
  return result;
}

function wireCharacterResolution(value: unknown): JsonRecord {
  const source = record(value);
  const result: JsonRecord = {
    status: firstValue(source, "status", "resolutionStatus") ?? "",
    query: firstValue(source, "query", "characterQuery", "requestedName") ?? "",
    candidates: Array.isArray(firstValue(source, "candidates", "choices"))
      ? (firstValue(source, "candidates", "choices") as unknown[]).map(wireCharacterCandidate)
      : [],
  };
  const characterId = firstValue(source, "character_id", "characterId", "selectedCharacterId");
  if (characterId !== undefined) result.character_id = characterId;
  const proposed = firstValue(source, "proposed_character", "proposedCharacter", "character_proposal", "characterProposal");
  if (proposed !== undefined) result.proposed_character = wireCharacterProposal(proposed);
  const reason = firstValue(source, "reason");
  if (reason !== undefined) result.reason = reason;
  return result;
}

function wireClothing(value: unknown): JsonRecord[] {
  return Array.isArray(value) ? value.map((item) => {
    const source = record(item);
    const result: JsonRecord = {
      region: firstValue(source, "region") ?? "",
      tags: stringList(firstValue(source, "tags")),
    };
    const instruction = firstValue(source, "instruction");
    if (instruction !== undefined) result.instruction = instruction;
    return result;
  }) : [];
}

function wireScene(value: unknown, index: number): JsonRecord {
  const source = record(value);
  const itemId = firstValue(source, "item_id", "itemId");
  const result: JsonRecord = {
    ...(itemId === undefined ? {} : { item_id: itemId }),
    ordinal: numberValue(firstValue(source, "ordinal")) ?? index + 1,
    title: firstValue(source, "title") ?? "",
    description: firstValue(source, "description", "scene_intent", "sceneIntent") ?? "",
    dynamic_tags: canonicalStringList(firstValue(source, "dynamic_tags", "dynamicTags"), "dynamic_tags"),
    pose_action: firstValue(source, "pose_action", "poseAction", "pose", "action") ?? "",
    expression: firstValue(source, "expression") ?? "",
    composition_camera: firstValue(source, "composition_camera", "compositionCamera", "composition", "camera") ?? "",
    environment_background: firstValue(source, "environment_background", "environmentBackground", "environment", "background") ?? "",
    clothing_reinforcement: wireClothing(firstValue(source, "clothing_reinforcement", "clothingReinforcement", "outfitReinforcement")),
    negative_delta: canonicalStringList(firstValue(source, "negative_delta", "negativeDelta"), "negative_delta"),
    constraints: canonicalStringList(firstValue(source, "constraints"), "constraints"),
    speaker: firstValue(source, "speaker") ?? "",
    dialogue: firstValue(source, "dialogue") ?? "",
    placement: firstValue(source, "placement", "dialogue_placement", "dialoguePlacement") ?? "bottom",
  };
  return result;
}

function wireSource(value: unknown): JsonRecord | undefined {
  const source = record(value);
  const output: JsonRecord = {};
  const fields: Array<[string, string[]]> = [
    ["provider_id", ["provider_id", "providerId"]],
    ["model_id", ["model_id", "modelId"]],
    ["profile_id", ["profile_id", "profileId"]],
    ["prompt_generation_job_id", ["prompt_generation_job_id", "promptGenerationJobId", "prompt_job_id", "promptJobId"]],
    ["prompt_draft_id", ["prompt_draft_id", "promptDraftId"]],
    ["prompt_revision_id", ["prompt_revision_id", "promptRevisionId"]],
    ["prompt_input_checksum", ["prompt_input_checksum", "promptInputChecksum"]],
    ["prompt_revision_checksum", ["prompt_revision_checksum", "promptRevisionChecksum"]],
    ["prompt_revision_number", ["prompt_revision_number", "promptRevisionNumber"]],
    ["operation_idempotency_key", ["operation_idempotency_key", "operationIdempotencyKey"]],
    ["assistant_artifact_id", ["assistant_artifact_id", "assistantArtifactId"]],
    ["assistant_revision_id", ["assistant_revision_id", "assistantRevisionId"]],
    ["assistant_revision_checksum", ["assistant_revision_checksum", "assistantRevisionChecksum"]],
  ];
  for (const [target, keys] of fields) {
    const item = firstValue(source, ...keys);
    if (item !== undefined) output[target] = item;
  }
  return Object.keys(output).length ? output : undefined;
}

function normalizeStoryboardProposal(value: unknown, sequenceId?: string): SequenceStoryboardProposal {
  return normalizeStoryboardPlannerProposal(value, sequenceId === undefined ? {} : { storyboardId: sequenceId });
}

function invalidStoryboardRequest(code: string, message: string): SequenceApiError {
  return new SequenceApiError(400, code, message);
}

function wireProposal(
  value: unknown,
  sequenceId: string,
  pathProposalId: string,
  explicitBaseRevision?: number,
): JsonRecord {
  const source = record(value);
  const sourceProposalId = textValue(firstValue(source, "proposal_id", "proposalId"));
  if (sourceProposalId !== undefined && sourceProposalId !== pathProposalId) {
    throw invalidStoryboardRequest("storyboard_proposal_identity_conflict", "Storyboard proposal id does not match the request path.");
  }
  const sourceStoryboardId = textValue(firstValue(source, "storyboard_id", "storyboardId", "sequence_id", "sequenceId"));
  if (sourceStoryboardId !== undefined && sourceStoryboardId !== sequenceId) {
    throw invalidStoryboardRequest("storyboard_sequence_identity_conflict", "Storyboard proposal sequence does not match the request path.");
  }
  const sourceBaseRevision = numberValue(firstValue(source, "base_revision", "baseRevision", "sequence_revision", "sequenceRevision"));
  if (sourceBaseRevision !== undefined && explicitBaseRevision !== undefined && sourceBaseRevision !== explicitBaseRevision) {
    throw invalidStoryboardRequest("storyboard_base_revision_conflict", "Storyboard proposal base revision does not match the explicit base revision.");
  }
  const baseRevision = sourceBaseRevision ?? explicitBaseRevision;
  if (baseRevision === undefined) {
    throw invalidStoryboardRequest("storyboard_base_revision_required", "Storyboard Apply requires the proposal base revision.");
  }
  const scenes = (Array.isArray(source.scenes) ? source.scenes : []).map(wireScene);
  const result: JsonRecord = {
    proposal_id: pathProposalId,
    contract_version: textValue(firstValue(source, "contract_version", "contractVersion")) ?? "storyboard-planner.v1",
    storyboard_id: sequenceId,
    base_revision: baseRevision,
    requested_scene_count: numberValue(firstValue(source, "requested_scene_count", "requestedSceneCount", "scene_count", "sceneCount")) ?? scenes.length,
    direction: firstValue(source, "direction", "intent", "description") ?? "",
    context: wireContext(firstValue(source, "context", "character_context", "characterContext")),
    scenes,
  };
  const characterId = firstValue(source, "character_id", "characterId");
  if (characterId !== undefined) result.character_id = characterId;
  const characterResolution = firstValue(source, "character_resolution", "characterResolution");
  if (characterResolution !== undefined && characterResolution !== null) result.character_resolution = wireCharacterResolution(characterResolution);
  const characterProposal = firstValue(source, "character_proposal", "characterProposal", "proposed_character", "proposedCharacter");
  if (characterProposal !== undefined && characterProposal !== null) result.character_proposal = wireCharacterProposal(characterProposal);
  const createdAt = firstValue(source, "created_at", "createdAt");
  if (createdAt !== undefined) result.created_at = createdAt;
  const sourceLineage = wireSource(source.source);
  if (sourceLineage) result.source = sourceLineage;
  return result;
}

function mapStoryboardApplyResult(value: unknown, sequenceId: string): SequenceStoryboardApplyResult {
  const envelope = record(value);
  const proposal = envelope.proposal === undefined && envelope.plan === undefined
    ? undefined
    : normalizeStoryboardProposal(envelope, sequenceId);
  const checksum = textValue(firstValue(envelope, "proposal_checksum", "proposalChecksum")) ?? proposal?.proposalChecksum;
  return {
    ...envelope,
    ...(proposal ? { proposal } : {}),
    ...(checksum === undefined ? {} : { proposalChecksum: checksum }),
    ...(envelope.sequence === undefined ? {} : { sequence: normalizeSequence(envelope.sequence) }),
  };
}

function mapStoryboardCancelResult(value: unknown, sequenceId: string): SequenceStoryboardCancelResult {
  const envelope = record(value);
  const proposal = envelope.proposal === undefined && envelope.plan === undefined
    ? undefined
    : normalizeStoryboardProposal(envelope, sequenceId);
  const checksum = textValue(firstValue(envelope, "proposal_checksum", "proposalChecksum")) ?? proposal?.proposalChecksum;
  return {
    ...envelope,
    status: textValue(envelope.status) ?? "cancelled",
    proposalId: textValue(firstValue(envelope, "proposal_id", "proposalId")) ?? proposal?.proposalId ?? "",
    storyboardId: textValue(firstValue(envelope, "sequence_id", "sequenceId", "storyboard_id", "storyboardId")) ?? sequenceId,
    ...(proposal ? { proposal } : {}),
    ...(checksum === undefined ? {} : { proposalChecksum: checksum }),
  };
}

function planStoryboardBody(input: SequenceStoryboardPlanInput = {}): JsonRecord {
  const body: JsonRecord = {};
  const direction = firstValue(input as unknown as JsonRecord, "direction", "intent");
  const sceneCount = firstValue(input as unknown as JsonRecord, "sceneCount", "requestedSceneCount");
  const context = firstValue(input as unknown as JsonRecord, "context", "characterContext");
  const revision = firstValue(input as unknown as JsonRecord, "baseRevision", "revision", "sequenceRevision");
  const idempotencyKey = firstValue(input as unknown as JsonRecord, "operationIdempotencyKey", "idempotencyKey");
  if (direction !== undefined) body.intent = direction;
  if (input.description !== undefined) body.description = input.description;
  if (sceneCount !== undefined) body.scene_count = sceneCount;
  if (context !== undefined) body.character_context = wireContext(context);
  if (input.characterId !== undefined) body.character_id = input.characterId;
  if (input.characterQuery !== undefined) body.character_query = input.characterQuery;
  if (input.globalMaterial !== undefined) body.global_material = input.globalMaterial;
  if (input.providerId !== undefined) body.provider_id = input.providerId;
  if (input.modelId !== undefined) body.model_id = input.modelId;
  if (revision !== undefined) body.revision = revision;
  if (idempotencyKey !== undefined) body.operation_idempotency_key = idempotencyKey;
  return body;
}

function applyStoryboardBody(
  sequenceId: string,
  pathProposalId: string,
  input: SequenceStoryboardApplyInput = {},
): JsonRecord {
  if (!input.proposal) throw invalidStoryboardRequest("storyboard_proposal_required", "Storyboard Apply requires the reviewed proposal.");
  const proposal = wireProposal(input.proposal, sequenceId, pathProposalId, input.baseRevision);
  const body: JsonRecord = {
    proposal,
    preserve_unplanned_items: input.preserveUnplannedItems ?? true,
    allow_destructive_removal: input.allowDestructiveRemoval ?? false,
    force: input.force ?? false,
  };
  const revision = input.revision ?? input.expectedSequenceRevision;
  const expectedChecksum = input.expectedProposalChecksum
    ?? textValue(firstValue(record(input.proposal), "proposal_checksum", "proposalChecksum"));
  const idempotencyKey = input.operationIdempotencyKey ?? input.idempotencyKey;
  if (revision === undefined) throw invalidStoryboardRequest("storyboard_revision_required", "Storyboard Apply requires the current Sequence revision.");
  if (!expectedChecksum) throw invalidStoryboardRequest("storyboard_proposal_checksum_required", "Storyboard Apply requires the expected proposal checksum.");
  if (!idempotencyKey) throw invalidStoryboardRequest("storyboard_operation_idempotency_required", "Storyboard Apply requires an operation idempotency key.");
  body.revision = revision;
  body.expected_proposal_checksum = expectedChecksum;
  body.operation_idempotency_key = idempotencyKey;
  return body;
}

const snakeItem = (item: Partial<SequenceItem> & { itemId?: string }): JsonRecord => ({
  ...(item.itemId ? { item_id: item.itemId } : {}),
  ...(item.ordinal ? { ordinal: item.ordinal } : {}),
  ...(item.title !== undefined ? { title: item.title } : {}),
  ...(item.description !== undefined ? { description: item.description } : {}),
  ...(item.visualPrompt !== undefined ? { visual_prompt: item.visualPrompt } : {}),
  ...(item.negativePrompt !== undefined ? { negative_prompt: item.negativePrompt } : {}),
  ...(item.speaker !== undefined ? { speaker: item.speaker } : {}),
  ...(item.dialogue !== undefined ? { dialogue: item.dialogue } : {}),
  ...(item.placement !== undefined ? { placement: item.placement } : {}),
  ...(item.variableBindings ? { variable_bindings: item.variableBindings } : {}),
  ...(item.bindings ? { bindings: item.bindings } : {}),
  ...(item.presets !== undefined || item.durationSeconds !== undefined || item.mediaKind !== undefined ? { presets: { ...(item.presets ?? {}), ...(item.durationSeconds !== undefined ? { duration_seconds: item.durationSeconds } : {}), ...(item.mediaKind !== undefined ? { media_kind: item.mediaKind } : {}) } } : {}),
  ...(item.overrides !== undefined || item.referenceBindings !== undefined || item.adoptedOutputVersionId !== undefined ? { overrides: {
    ...(item.overrides ?? {}),
    ...(item.referenceBindings !== undefined ? { storyboard_reference_bindings: item.referenceBindings.map((binding) => ({
      source_type: binding.sourceType,
      source_id: binding.sourceId,
      ...(binding.sourceChecksum ? { source_checksum: binding.sourceChecksum } : {}),
      ...(binding.assetId ? { asset_id: binding.assetId } : {}),
      ...(binding.outputVersionId ? { output_version_id: binding.outputVersionId } : {}),
      ...(binding.label ? { label: binding.label } : {}),
    })) } : {}),
    ...(item.adoptedOutputVersionId !== undefined ? { adopted_output_version_id: item.adoptedOutputVersionId } : {}),
  } } : {}),
});

const sequenceBody = (input: SequenceCreateInput | SequenceUpdateInput): JsonRecord => {
  const source = input as SequenceCreateInput;
  return {
    ...((source as SequenceUpdateInput).revision !== undefined ? { revision: (source as SequenceUpdateInput).revision } : {}),
    ...((source as SequenceUpdateInput).status !== undefined ? { status: (source as SequenceUpdateInput).status } : {}),
    ...(source.title !== undefined ? { title: source.title } : {}),
    ...(source.summary !== undefined ? { summary: source.summary } : {}),
    ...(source.scenarioId ? { scenario_id: source.scenarioId } : {}),
    ...(source.characterId ? { character_id: source.characterId } : {}),
    ...(source.character ? { character: source.character } : {}),
    ...(source.imageModelSelectionId ? { image_model_selection_id: source.imageModelSelectionId } : {}),
  ...(source.commonPresets ? { common_presets: source.commonPresets } : {}),
  ...(source.commonOverrides ? { common_overrides: source.commonOverrides } : {}),
  ...(source.provenance ? { provenance: source.provenance } : {}),
  ...(source.variables ? { variables: source.variables } : {}),
  ...(source.variableBindings ? { variable_bindings: source.variableBindings } : {}),
  ...(source.bindings ? { bindings: source.bindings } : {}),
    ...(source.items ? { items: source.items.map((item) => snakeItem(item)) } : {}),
    ...(source.operationIdempotencyKey ? { operation_idempotency_key: source.operationIdempotencyKey } : {}),
  };
};

const generationBody = (input?: SequenceGenerateInput): JsonRecord => ({
  ...(input?.imageModelSelectionId ? { image_model_selection_id: input.imageModelSelectionId } : {}),
  ...(input?.generationSettings ? { generation_settings: input.generationSettings } : {}),
  ...(input?.inputAssetIds ? { input_asset_ids: input.inputAssetIds } : {}),
  ...(input?.seed !== undefined ? { seed: input.seed } : {}),
  ...(input?.acceptMeteredGeneration === true ? { accept_metered_generation: true } : {}),
  ...(input?.variables ? { variables: input.variables } : {}),
  ...(input?.operationIdempotencyKey ? { operation_idempotency_key: input.operationIdempotencyKey } : {}),
  ...(input?.revision !== undefined ? { revision: input.revision } : {}),
});

export function createSequenceApiClient(options: SequenceApiClientOptions = {}): SequenceApiClientWithStoryboard {
  const baseUrl = options.baseUrl ?? "";
  const fetchImpl = options.fetchImpl ?? fetch;

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    headers.set("Accept", "application/json");
    if (init.body !== undefined) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await fetchImpl(`${baseUrl}${path}`, { ...init, headers });
    const text = await response.text();
    let payload: unknown = undefined;
    try { payload = text ? JSON.parse(text) : undefined; } catch { payload = undefined; }
    if (!response.ok) {
      const body = record(payload);
      const detail = record(body.detail);
      const envelope = record(body.error);
      const code = typeof body.code === "string" ? body.code : typeof detail.code === "string" ? detail.code : typeof envelope.code === "string" ? envelope.code : "request_error";
      const message = typeof body.detail === "string" ? body.detail : typeof detail.message === "string" ? detail.message : typeof envelope.message === "string" ? envelope.message : "The sequence request could not be completed.";
      const retryable = detail.retryable === true || envelope.retryable === true;
      throw new SequenceApiError(response.status, code, message, retryable, Object.keys(detail).length ? detail : undefined);
    }
    return payload as T;
  }

  const mapSequence = (value: unknown) => normalizeSequence(record(value).sequence ?? value);
  const mapTemplate = (value: unknown) => normalizeSequenceTemplate(record(value).template ?? value);

  return {
    async listSequences() {
      const raw = await request<unknown>("/api/v1/sequences");
      const rows = Array.isArray(raw) ? raw : Array.isArray(record(raw).items) ? (record(raw).items as unknown[]) : [];
      return rows.map(mapSequence);
    },
    async getSequence(sequenceId) { return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}`)); },
    async planStoryboard(sequenceId: string, input: SequenceStoryboardPlanInput = {}) {
      return normalizeStoryboardProposal(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/storyboard/plan`, {
        method: "POST",
        body: JSON.stringify(planStoryboardBody(input)),
        ...(input.signal === undefined ? {} : { signal: input.signal }),
      }), sequenceId);
    },
    async getStoryboardPlan(sequenceId: string, proposalId: string) {
      return normalizeStoryboardProposal(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/storyboard/plans/${encodeURIComponent(proposalId)}`), sequenceId);
    },
    async applyStoryboardPlan(sequenceId: string, proposalOrId: string | SequenceStoryboardApplyInput, maybeInput?: SequenceStoryboardApplyInput) {
      const input = typeof proposalOrId === "string" ? maybeInput ?? {} : proposalOrId;
      const proposalId = typeof proposalOrId === "string"
        ? proposalOrId
        : input.proposalId ?? textValue(firstValue(record(input.proposal), "proposal_id", "proposalId"));
      if (!proposalId) throw invalidStoryboardRequest("storyboard_proposal_id_required", "Storyboard Apply requires the proposal id.");
      if (typeof proposalOrId === "string" && input.proposalId !== undefined && input.proposalId !== proposalId) {
        throw invalidStoryboardRequest("storyboard_proposal_identity_conflict", "Storyboard proposal id does not match the request path.");
      }
      return mapStoryboardApplyResult(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/storyboard/plans/${encodeURIComponent(proposalId)}/apply`, {
        method: "POST",
        body: JSON.stringify(applyStoryboardBody(sequenceId, proposalId, input)),
        ...(input.signal === undefined ? {} : { signal: input.signal }),
      }), sequenceId);
    },
    async cancelStoryboardPlan(sequenceId: string, proposalId: string, input: Pick<SequenceStoryboardApplyInput, "signal"> = {}) {
      return mapStoryboardCancelResult(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/storyboard/plans/${encodeURIComponent(proposalId)}/cancel`, {
        method: "POST",
        ...(input.signal === undefined ? {} : { signal: input.signal }),
      }), sequenceId);
    },
    async createSequence(input) { return mapSequence(await request("/api/v1/sequences", { method: "POST", body: JSON.stringify(sequenceBody(input)) })); },
    async updateSequence(sequenceId, input) { return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}`, { method: "PATCH", body: JSON.stringify(sequenceBody(input)) })); },
    async addItem(sequenceId, item = {}, index, revision) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items`, { method: "POST", body: JSON.stringify({ item: snakeItem(item), ...(index === undefined ? {} : { index }), ...(revision === undefined ? {} : { revision }) }) }));
    },
    async deleteItem(sequenceId, itemId, revision) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items/${encodeURIComponent(itemId)}`, { method: "DELETE", body: JSON.stringify(revision === undefined ? {} : { revision }) }));
    },
    async duplicateItem(sequenceId, itemId, index, revision) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items/${encodeURIComponent(itemId)}/duplicate`, { method: "POST", body: JSON.stringify({ ...(index === undefined ? {} : { index }), ...(revision === undefined ? {} : { revision }) }) }));
    },
    async reorderItem(sequenceId, itemId, index, revision) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items/${encodeURIComponent(itemId)}/reorder`, { method: "POST", body: JSON.stringify({ index, ...(revision === undefined ? {} : { revision }) }) }));
    },
    async generateItem(sequenceId, itemId, input) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items/${encodeURIComponent(itemId)}/generate`, { method: "POST", body: JSON.stringify(generationBody(input)) }));
    },
    async regenerateItem(sequenceId, itemId, input) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items/${encodeURIComponent(itemId)}/regenerate`, { method: "POST", body: JSON.stringify(generationBody(input)) }));
    },
    async generateAll(sequenceId, input) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/generate`, { method: "POST", body: JSON.stringify(generationBody(input)) }));
    },
    async saveAsTemplate(sequenceId, input = {}) {
      const body: JsonRecord = {
        ...(input.name !== undefined ? { name: input.name } : {}),
        ...(input.summary !== undefined ? { summary: input.summary } : {}),
        ...(input.operationIdempotencyKey ? { operation_idempotency_key: input.operationIdempotencyKey } : {}),
      };
      return mapTemplate(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/template`, { method: "POST", body: JSON.stringify(body) }));
    },
    async listTemplates() {
      const raw = await request<unknown>("/api/v1/sequence-templates");
      const rows = Array.isArray(raw) ? raw : Array.isArray(record(raw).items) ? (record(raw).items as unknown[]) : [];
      return rows.map(mapTemplate);
    },
    async getTemplate(templateId) { return mapTemplate(await request(`/api/v1/sequence-templates/${encodeURIComponent(templateId)}`)); },
    async instantiateTemplate(templateId, input = {}) {
      const body: JsonRecord = {
        variables: input.variables ?? {},
        ...(input.character ? { character: input.character } : {}),
        ...(input.imageModelSelectionId ? { image_model_selection_id: input.imageModelSelectionId } : {}),
        ...(input.title ? { title: input.title } : {}),
        ...(input.scenarioId ? { scenario_id: input.scenarioId } : {}),
        ...(input.operationIdempotencyKey ? { operation_idempotency_key: input.operationIdempotencyKey } : {}),
      };
      return mapSequence(await request(`/api/v1/sequence-templates/${encodeURIComponent(templateId)}/instantiate`, { method: "POST", body: JSON.stringify(body) }));
    },
    async duplicateSequence(sequenceId, input = {}) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/duplicate`, { method: "POST", body: JSON.stringify({
        ...(input.title ? { title: input.title } : {}),
        ...(input.revision !== undefined ? { revision: input.revision } : {}),
        ...(input.operationIdempotencyKey ? { operation_idempotency_key: input.operationIdempotencyKey } : {}),
      }) }));
    },
    async archiveSequence(sequenceId, revision) {
      const value = await request<unknown>(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/archive`, { method: "POST", body: JSON.stringify(revision === undefined ? {} : { revision }) });
      return value === undefined || value === null ? undefined : mapSequence(value);
    },
    async adoptItemOutput(sequenceId, itemId, outputVersionId, revision) {
      return mapSequence(await request(`/api/v1/sequences/${encodeURIComponent(sequenceId)}/items/${encodeURIComponent(itemId)}/adopt-output`, { method: "POST", body: JSON.stringify({ output_version_id: outputVersionId, ...(revision === undefined ? {} : { revision }) }) }));
    },
  } satisfies SequenceApiClientWithStoryboard;
}
