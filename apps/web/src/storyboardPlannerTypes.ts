import type { SequenceItem, SequenceProvenance, SequenceSnapshot } from "./api/sequenceTypes";

/** The only supported Storyboard Planner wire contract. */
export const STORYBOARD_PLANNER_CONTRACT_VERSION = "storyboard-planner.v1" as const;
export const STORYBOARD_PLANNER_DEFAULT_SCENE_COUNT = 6;
export const STORYBOARD_PLANNER_MIN_SCENE_COUNT = 1;
export const STORYBOARD_PLANNER_MAX_SCENES = 12;
export const STORYBOARD_PLANNER_MAX_SCENE_COUNT = STORYBOARD_PLANNER_MAX_SCENES;
export const STORYBOARD_PLANNER_MAX_DIRECTION_LENGTH = 2_000;
export const STORYBOARD_PLANNER_MAX_TITLE_LENGTH = 120;
export const STORYBOARD_PLANNER_MAX_DESCRIPTION_LENGTH = 1_200;
export const STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH = 1_200;
export const STORYBOARD_PLANNER_MAX_TAGS = 48;
export const STORYBOARD_PLANNER_MAX_TAG_LENGTH = 160;
export const STORYBOARD_PLANNER_MAX_CLOTHING_REINFORCEMENTS = 16;
export const STORYBOARD_PLANNER_MAX_CLOTHING_REGION_LENGTH = 64;
export const STORYBOARD_PLANNER_MAX_CLOTHING_TAGS = 48;
export const STORYBOARD_PLANNER_MAX_NEGATIVE_DELTA_LENGTH = 1_200;

const MAX_CONTEXT_REFS = 16;
const MAX_CHARACTER_CANDIDATES = 32;
const MAX_CHARACTER_ALIASES = 64;
const MAX_CHARACTER_WORKS = 64;
const MAX_CHARACTER_ALIAS_LENGTH = 160;
const MAX_CHARACTER_QUERY_LENGTH = 512;
const MAX_CHARACTER_REASON_LENGTH = 500;
const MAX_SOURCE_FIELD_LENGTH = 200;
const MAX_PROPOSAL_ID_LENGTH = 200;
const MAX_PROPOSAL_CHECKSUM_LENGTH = 128;
const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$/u;
const SEQUENCE_ITEM_ID = /^sqi_[A-Za-z0-9_-]{1,160}$/u;
const HEX_SHA256 = /^[0-9a-f]{64}$/u;
const IDEMPOTENCY_KEY = /^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$/u;

export type StoryboardClothingRegion =
  | "upper_body"
  | "lower_body"
  | "legs"
  | "feet"
  | "hands"
  | "head"
  | "full_body"
  | string;

export interface StoryboardClothingReinforcement {
  region: StoryboardClothingRegion;
  tags: string[];
  /** Deprecated UI-only note; the Python contract does not persist it. */
  instruction?: string;
}

/** Prompt Component identity only; expanded template/source text is excluded. */
export interface StoryboardPromptComponentRef {
  componentId: string;
  componentRevisionId: string;
  checksum?: string;
  label?: string;
  role?: string;
}

/** Scope-owned Character identity candidate returned during resolution. */
export interface StoryboardCharacterCandidate {
  characterId: string;
  name: string;
  canonicalTag: string;
  aliases: string[];
  works: string[];
  identityComponentRefs: StoryboardPromptComponentRef[];
}

export interface StoryboardCharacterProposal {
  name: string;
  aliases: string[];
  canonicalTag?: string;
  positivePrompt: string;
  negativePrompt: string;
  globalStyle?: string;
  invariantOutfit?: string;
  qualityConstraints?: string;
}

export type StoryboardCharacterResolutionStatus =
  | "selected"
  | "matched"
  | "resolved"
  | "ambiguous"
  | "missing"
  | "proposed"
  | "unresolved";

export interface StoryboardCharacterResolution {
  status: StoryboardCharacterResolutionStatus;
  query: string;
  characterId?: string;
  candidates: StoryboardCharacterCandidate[];
  proposedCharacter?: StoryboardCharacterProposal;
  reason?: string;
}

/** Reusable context sent to the planner and retained outside scene deltas. */
export interface StoryboardReusableCharacterContext {
  characterName?: string;
  characterId?: string;
  characterAlias?: string;
  basePositive?: string;
  baseNegative?: string;
  globalStyle?: string;
  invariantOutfit?: string;
  qualityConstraints?: string;
  identityComponentRefs: StoryboardPromptComponentRef[];
}

/** Typed dynamic scene delta. Reusable Character/global material is absent. */
export interface StoryboardSceneProposal {
  ordinal: number;
  itemId?: string;
  title: string;
  description: string;
  dynamicTags: string[];
  poseAction: string;
  expression: string;
  compositionCamera: string;
  environmentBackground: string;
  clothingReinforcement: StoryboardClothingReinforcement[];
  negativeDelta: string[];
  constraints?: string[];
  speaker?: string;
  dialogue?: string;
  placement?: string;
  /** UI-only review markers. They are stripped by the HTTP serializer. */
  editedFields?: StoryboardPlannerEditableSceneField[];
}

export interface StoryboardPlannerSource {
  providerId?: string;
  modelId?: string;
  profileId?: string;
  promptGenerationJobId?: string;
  promptDraftId?: string;
  promptRevisionId?: string;
  promptInputChecksum?: string;
  promptRevisionChecksum?: string;
  promptRevisionNumber?: number;
  operationIdempotencyKey?: string;
  assistantArtifactId?: string;
  assistantRevisionId?: string;
  assistantRevisionChecksum?: string;
}

/**
 * Canonical frontend/domain representation of storyboard-planner.v1.
 * Incoming snake_case aliases are accepted only by the normalizer below;
 * callers should keep this camelCase representation internally.
 */
export interface StoryboardPlannerProposal {
  proposalId: string;
  contractVersion: typeof STORYBOARD_PLANNER_CONTRACT_VERSION;
  storyboardId: string;
  baseRevision: number;
  requestedSceneCount: number;
  direction: string;
  context: StoryboardReusableCharacterContext;
  characterId?: string;
  characterResolution?: StoryboardCharacterResolution;
  characterProposal?: StoryboardCharacterProposal;
  scenes: StoryboardSceneProposal[];
  /** Server-computed proposal digest; older local adapters may omit it. */
  proposalChecksum?: string;
  createdAt?: string;
  source?: StoryboardPlannerSource;
}

export interface StoryboardPlannerRequest {
  storyboardId: string;
  baseRevision: number;
  direction: string;
  sceneCount: number;
  context: StoryboardReusableCharacterContext;
  characterQuery?: string;
  characterId?: string;
  imageModelSelectionId?: string;
  providerId?: string;
  modelId?: string;
  operationIdempotencyKey?: string;
  signal?: AbortSignal;
}

/** Existing Assistant/LLM adapters implement this small purpose-specific seam. */
export interface StoryboardPlannerClient {
  planScenes(input: StoryboardPlannerRequest): Promise<StoryboardPlannerProposal>;
  applyPlan?: (input: StoryboardPlannerApplyInput) => Promise<StoryboardPlannerApplyResponse>;
  cancelPlan?: (storyboardId: string, proposalId: string, signal?: AbortSignal) => Promise<StoryboardPlannerCancelResponse>;
}

export interface StoryboardPlannerApplyOptions {
  /** Keep unplanned trailing scenes instead of removing them by default. */
  preserveUnplannedItems?: boolean;
  allowDestructiveRemoval?: boolean;
}

export type StoryboardPlannerApplyResult =
  | {
      ok: true;
      snapshot: SequenceSnapshot;
      changedItemIds: string[];
      preservedHumanItemIds: string[];
    }
  | {
      ok: false;
      code: "stale_revision" | "history_conflict" | "invalid_plan";
      message: string;
    };

/** UI capability types retained as aliases around the canonical contract. */
export interface StoryboardPlannerProviderOption {
  providerId: string;
  label: string;
  models: readonly StoryboardPlannerModelOption[];
  disabled?: boolean;
  status?: string;
}

export interface StoryboardPlannerModelOption {
  modelId: string;
  label: string;
  disabled?: boolean;
  status?: string;
}

export interface StoryboardPlannerAssistantSelection {
  providerId: string;
  modelId: string;
}

export interface StoryboardPlannerPlanRequest {
  direction: string;
  requestedSceneCount: number;
  providerId: string;
  modelId: string;
}

export type StoryboardPlannerEditableSceneField =
  | "title"
  | "description"
  | "dynamicTags"
  | "poseAction"
  | "expression"
  | "compositionCamera"
  | "environmentBackground"
  | "clothingReinforcement"
  | "negativeDelta";

export interface StoryboardPlannerApplyInput {
  proposalId: string;
  proposal: StoryboardPlannerProposal;
  /** Immutable revision pinned by the reviewed proposal. */
  baseRevision: number;
  /** Current Sequence CAS revision sent to the server Apply route. */
  revision: number;
  expectedProposalChecksum: string;
  operationIdempotencyKey: string;
  preserveUnplannedItems?: boolean;
  allowDestructiveRemoval?: boolean;
  force?: boolean;
}

export interface StoryboardPlannerApplyResponse {
  proposal?: StoryboardPlannerProposal;
  proposalChecksum?: string;
  sequence?: SequenceSnapshot;
  [key: string]: unknown;
}

export interface StoryboardPlannerCancelResponse {
  status: string;
  proposalId: string;
  storyboardId: string;
  proposal?: StoryboardPlannerProposal;
  [key: string]: unknown;
}

export interface StoryboardPlannerValidationResult {
  valid: boolean;
  errors: string[];
}

/**
 * Legacy-host helper only. The real Workspace Apply path uses the server route
 * and never calls this client-side projection.
 */
const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value && typeof value === "object" && !Array.isArray(value));

function hasOwn(value: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(value, key);
}

function aliasValue(value: Record<string, unknown>, camel: string, snake: string): unknown {
  const hasCamel = hasOwn(value, camel);
  const hasSnake = hasOwn(value, snake);
  if (hasCamel && hasSnake && !Object.is(value[camel], value[snake])) {
    throw new Error(`${camel} and ${snake} disagree`);
  }
  return hasCamel ? value[camel] : hasSnake ? value[snake] : undefined;
}

function text(value: unknown, label: string, max: number, required = false): string {
  if (typeof value !== "string") throw new Error(`${label} must be a string`);
  const normalized = value.trim();
  if (required && !normalized) throw new Error(`${label} is required`);
  if (normalized.length > max) throw new Error(`${label} is too long`);
  if ([...normalized].some((character) => {
    const code = character.charCodeAt(0);
    return code < 32 && code !== 9 && code !== 10 && code !== 13;
  })) throw new Error(`${label} contains a control character`);
  return normalized;
}

function optionalText(value: unknown, label: string, max: number): string | undefined {
  return value === undefined || value === null ? undefined : text(value, label, max);
}

function boundedList(value: unknown, label: string, maxItems = STORYBOARD_PLANNER_MAX_TAGS): string[] {
  if (!Array.isArray(value)) throw new Error(`${label} must be an array`);
  if (value.length > maxItems) throw new Error(`${label} has too many entries`);
  const result: string[] = [];
  value.forEach((item, index) => {
    const normalized = text(item, `${label}[${index}]`, STORYBOARD_PLANNER_MAX_TAG_LENGTH, true);
    if (!result.includes(normalized)) result.push(normalized);
  });
  return result;
}

function positiveInteger(value: unknown, label: string, minimum = 1, maximum?: number): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < minimum || (maximum !== undefined && value > maximum)) {
    throw new Error(`${label} must be an integer from ${minimum}${maximum === undefined ? "" : ` to ${maximum}`}`);
  }
  return value;
}

function rejectUnknown(value: Record<string, unknown>, allowed: readonly string[], label: string): void {
  const accepted = new Set(allowed);
  const unknown = Object.keys(value).find((key) => !accepted.has(key));
  if (unknown) throw new Error(`${label}.${unknown} is not supported`);
}

function normalizeComponentRefs(value: unknown, label = "context.identityComponentRefs"): StoryboardPromptComponentRef[] {
  if (!Array.isArray(value)) throw new Error(`${label} must be an array`);
  if (value.length > MAX_CONTEXT_REFS) throw new Error(`${label} has too many entries`);
  return value.map((entry, index) => {
    const entryLabel = `${label}[${index}]`;
    if (!isRecord(entry)) throw new Error(`${entryLabel} must be an object`);
    rejectUnknown(entry, ["componentId", "component_id", "componentRevisionId", "component_revision_id", "revisionId", "revision_id", "checksum", "label", "role"], entryLabel);
    const componentId = text(aliasValue(entry, "componentId", "component_id"), `${entryLabel}.componentId`, 200, true);
    const componentRevisionId = text(
      aliasValue(entry, "componentRevisionId", "component_revision_id")
        ?? aliasValue(entry, "revisionId", "revision_id"),
      `${entryLabel}.componentRevisionId`,
      200,
      true,
    );
    const checksum = optionalText(entry.checksum, `${entryLabel}.checksum`, 128);
    const refLabel = optionalText(entry.label, `${entryLabel}.label`, 240);
    const role = optionalText(entry.role, `${entryLabel}.role`, 80);
    return { componentId, componentRevisionId, ...(checksum !== undefined ? { checksum } : {}), ...(refLabel !== undefined ? { label: refLabel } : {}), ...(role !== undefined ? { role } : {}) };
  });
}

function normalizeContext(value: unknown): StoryboardReusableCharacterContext {
  if (value === undefined || value === null) return { identityComponentRefs: [] };
  if (!isRecord(value)) throw new Error("proposal.context must be an object");
  rejectUnknown(value, ["characterName", "character_name", "characterId", "character_id", "characterAlias", "character_alias", "basePositive", "base_positive", "baseNegative", "base_negative", "globalStyle", "global_style", "invariantOutfit", "invariant_outfit", "qualityConstraints", "quality_constraints", "identityComponentRefs", "identity_component_refs"], "context");
  const optional = (camel: string, snake: string, max: number): string | undefined => optionalText(aliasValue(value, camel, snake), `context.${camel}`, max);
  return {
    characterName: optional("characterName", "character_name", 160),
    characterId: optional("characterId", "character_id", 200),
    characterAlias: optional("characterAlias", "character_alias", 160),
    basePositive: optional("basePositive", "base_positive", 4_000),
    baseNegative: optional("baseNegative", "base_negative", 4_000),
    globalStyle: optional("globalStyle", "global_style", 2_000),
    invariantOutfit: optional("invariantOutfit", "invariant_outfit", 2_000),
    qualityConstraints: optional("qualityConstraints", "quality_constraints", 2_000),
    identityComponentRefs: normalizeComponentRefs(aliasValue(value, "identityComponentRefs", "identity_component_refs") ?? []),
  };
}

function normalizeCharacterCandidate(value: unknown, index: number): StoryboardCharacterCandidate {
  const label = `characterResolution.candidates[${index}]`;
  if (!isRecord(value)) throw new Error(`${label} must be an object`);
  rejectUnknown(value, [
    "characterId", "character_id", "id", "name", "canonicalTag", "canonical_tag",
    "aliases", "jaAliases", "ja_aliases", "works", "workNames", "work_names",
    "identityComponentRefs", "identity_component_refs", "promptComponentRefs", "prompt_component_refs",
  ], label);
  const characterId = text(aliasValue(value, "characterId", "character_id") ?? value.id, `${label}.characterId`, 200, true);
  const name = text(value.name, `${label}.name`, 256, true);
  const canonicalTag = optionalText(aliasValue(value, "canonicalTag", "canonical_tag"), `${label}.canonicalTag`, 160) ?? "";
  const aliases = boundedList(
    aliasValue(value, "aliases", "ja_aliases") ?? value.jaAliases ?? [],
    `${label}.aliases`,
    MAX_CHARACTER_ALIASES,
  ).map((entry) => text(entry, `${label}.aliases`, MAX_CHARACTER_ALIAS_LENGTH, true));
  const works = boundedList(
    aliasValue(value, "works", "work_names") ?? value.workNames ?? [],
    `${label}.works`,
    MAX_CHARACTER_WORKS,
  ).map((entry) => text(entry, `${label}.works`, MAX_CHARACTER_ALIAS_LENGTH, true));
  const identityComponentRefs = normalizeComponentRefs(
    aliasValue(value, "identityComponentRefs", "identity_component_refs")
      ?? value.promptComponentRefs
      ?? value.prompt_component_refs
      ?? [],
    `${label}.identityComponentRefs`,
  );
  return { characterId, name, canonicalTag, aliases, works, identityComponentRefs };
}

function normalizeCharacterProposal(value: unknown, label = "characterProposal"): StoryboardCharacterProposal {
  if (!isRecord(value)) throw new Error(`${label} must be an object`);
  rejectUnknown(value, [
    "name", "characterName", "aliases", "jaAliases", "ja_aliases", "canonicalTag", "canonical_tag",
    "positivePrompt", "positive_prompt", "prompt", "basePositive", "base_positive",
    "negativePrompt", "negative_prompt", "baseNegative", "base_negative",
    "globalStyle", "global_style", "invariantOutfit", "invariant_outfit", "qualityConstraints", "quality_constraints",
  ], label);
  const name = text(value.name ?? value.characterName, `${label}.name`, 160, true);
  const aliases = boundedList(
    aliasValue(value, "aliases", "ja_aliases") ?? value.jaAliases ?? [],
    `${label}.aliases`,
    32,
  ).map((entry) => text(entry, `${label}.aliases`, MAX_CHARACTER_ALIAS_LENGTH, true));
  const canonicalTag = optionalText(aliasValue(value, "canonicalTag", "canonical_tag"), `${label}.canonicalTag`, 160);
  const positivePrompt = text(
    aliasValue(value, "positivePrompt", "positive_prompt") ?? value.prompt ?? value.basePositive ?? value.base_positive,
    `${label}.positivePrompt`,
    4_000,
    true,
  );
  const negativePrompt = text(
    aliasValue(value, "negativePrompt", "negative_prompt") ?? value.baseNegative ?? value.base_negative ?? "",
    `${label}.negativePrompt`,
    4_000,
  );
  const optional = (camel: string, snake: string, max: number): string | undefined => optionalText(aliasValue(value, camel, snake), `${label}.${camel}`, max);
  return {
    name,
    aliases,
    ...(canonicalTag !== undefined ? { canonicalTag } : {}),
    positivePrompt,
    negativePrompt,
    globalStyle: optional("globalStyle", "global_style", 2_000),
    invariantOutfit: optional("invariantOutfit", "invariant_outfit", 2_000),
    qualityConstraints: optional("qualityConstraints", "quality_constraints", 2_000),
  };
}

function normalizeCharacterResolution(value: unknown): StoryboardCharacterResolution {
  if (!isRecord(value)) throw new Error("characterResolution must be an object");
  rejectUnknown(value, [
    "status", "resolutionStatus", "query", "characterQuery", "requestedName", "characterId", "character_id", "selectedCharacterId",
    "candidates", "choices", "proposedCharacter", "proposed_character", "characterProposal", "character_proposal", "reason",
  ], "characterResolution");
  const statusValue = text(value.status ?? value.resolutionStatus, "characterResolution.status", 32, true);
  const statuses: StoryboardCharacterResolutionStatus[] = ["selected", "matched", "resolved", "ambiguous", "missing", "proposed", "unresolved"];
  if (!statuses.includes(statusValue as StoryboardCharacterResolutionStatus)) throw new Error("characterResolution.status is invalid");
  const query = text(value.query ?? value.characterQuery ?? value.requestedName ?? "", "characterResolution.query", MAX_CHARACTER_QUERY_LENGTH);
  const characterId = optionalText(
    aliasValue(value, "characterId", "character_id") ?? value.selectedCharacterId,
    "characterResolution.characterId",
    200,
  );
  const candidateValue = aliasValue(value, "candidates", "choices") ?? [];
  if (!Array.isArray(candidateValue)) throw new Error("characterResolution.candidates must be an array");
  if (candidateValue.length > MAX_CHARACTER_CANDIDATES) throw new Error("characterResolution.candidates has too many entries");
  const candidates = candidateValue.map((candidate, index) => normalizeCharacterCandidate(candidate, index));
  const proposedValue = aliasValue(value, "proposedCharacter", "proposed_character")
    ?? value.characterProposal
    ?? value.character_proposal;
  const proposedCharacter = proposedValue === undefined || proposedValue === null
    ? undefined
    : normalizeCharacterProposal(proposedValue, "characterResolution.proposedCharacter");
  const reason = optionalText(value.reason, "characterResolution.reason", MAX_CHARACTER_REASON_LENGTH);
  if (["selected", "matched", "resolved"].includes(statusValue) && !characterId) {
    throw new Error("character resolution requires characterId for a selected match");
  }
  if (statusValue === "ambiguous" && candidates.length < 2) {
    throw new Error("ambiguous character resolution requires at least two candidates");
  }
  if (["missing", "proposed"].includes(statusValue) && !proposedCharacter) {
    throw new Error("missing character resolution requires proposedCharacter");
  }
  return {
    status: statusValue as StoryboardCharacterResolutionStatus,
    query,
    ...(characterId !== undefined ? { characterId } : {}),
    candidates,
    ...(proposedCharacter !== undefined ? { proposedCharacter } : {}),
    ...(reason !== undefined ? { reason } : {}),
  };
}

function normalizeClothing(value: unknown, label: string): StoryboardClothingReinforcement[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error(`${label} must be an array`);
  if (value.length > STORYBOARD_PLANNER_MAX_CLOTHING_REINFORCEMENTS) throw new Error(`${label} has too many regions`);
  return value.map((entry, index) => {
    if (entry === "none") return { region: "none", tags: [] };
    if (!isRecord(entry)) throw new Error(`${label}[${index}] must be an object`);
    rejectUnknown(entry, ["region", "name", "tags", "instruction"], `${label}[${index}]`);
    const region = text(entry.region ?? entry.name, `${label}[${index}].region`, STORYBOARD_PLANNER_MAX_CLOTHING_REGION_LENGTH, true);
    const tags = boundedList(entry.tags ?? [], `${label}[${index}].tags`, STORYBOARD_PLANNER_MAX_CLOTHING_TAGS);
    const instruction = optionalText(entry.instruction, `${label}[${index}].instruction`, STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH);
    return { region, tags, ...(instruction !== undefined ? { instruction } : {}) };
  });
}

function normalizeScene(value: unknown, index: number): StoryboardSceneProposal {
  if (!isRecord(value)) throw new Error(`scenes[${index}] must be an object`);
  rejectUnknown(value, [
    "ordinal", "itemId", "item_id", "title", "description", "sceneIntent", "scene_intent",
    "dynamicTags", "dynamic_tags", "dynamicSceneTags", "dynamic_scene_tags", "scene_tags",
    "poseAction", "pose_action", "pose", "action", "expression", "compositionCamera", "composition_camera", "composition", "camera",
    "environmentBackground", "environment_background", "environment", "background", "clothingReinforcement", "clothing_reinforcement", "outfitReinforcement",
    "negativeDelta", "negative_delta", "negativeConstraints", "negative_constraints", "constraints", "sceneConstraints",
    "speaker", "speakerName", "dialogue", "placement", "dialoguePlacement", "editedFields",
  ], `scenes[${index}]`);
  const ordinal = positiveInteger(value.ordinal ?? index + 1, `scenes[${index}].ordinal`, 1, STORYBOARD_PLANNER_MAX_SCENES);
  const itemIdValue = aliasValue(value, "itemId", "item_id");
  const itemId = itemIdValue === undefined || itemIdValue === null || itemIdValue === "" ? undefined : text(itemIdValue, `scenes[${index}].itemId`, 200);
  if (itemId !== undefined && !SEQUENCE_ITEM_ID.test(itemId)) throw new Error(`scenes[${index}].itemId must use the sqi_ prefix`);
  const title = text(value.title, `scenes[${index}].title`, STORYBOARD_PLANNER_MAX_TITLE_LENGTH, true);
  const description = text(value.description ?? value.sceneIntent ?? value.scene_intent, `scenes[${index}].description`, STORYBOARD_PLANNER_MAX_DESCRIPTION_LENGTH, true);
  const dynamicTags = boundedList(aliasValue(value, "dynamicTags", "dynamic_tags") ?? value.dynamicSceneTags ?? value.dynamic_scene_tags ?? value.scene_tags ?? [], `scenes[${index}].dynamicTags`);
  const poseAction = text(value.poseAction ?? value.pose_action ?? value.pose ?? value.action ?? "", `scenes[${index}].poseAction`, 500);
  const expression = text(value.expression ?? "", `scenes[${index}].expression`, 240);
  const compositionCamera = text(value.compositionCamera ?? value.composition_camera ?? value.composition ?? value.camera ?? "", `scenes[${index}].compositionCamera`, 500);
  const environmentBackground = text(value.environmentBackground ?? value.environment_background ?? value.environment ?? value.background ?? "", `scenes[${index}].environmentBackground`, 500);
  const clothingReinforcement = normalizeClothing(aliasValue(value, "clothingReinforcement", "clothing_reinforcement") ?? value.outfitReinforcement, `scenes[${index}].clothingReinforcement`);
  const negativeDelta = boundedList(aliasValue(value, "negativeDelta", "negative_delta") ?? value.negativeConstraints ?? value.negative_constraints ?? [], `scenes[${index}].negativeDelta`);
  const constraints = boundedList(value.constraints ?? value.sceneConstraints ?? [], `scenes[${index}].constraints`);
  const speaker = text(value.speaker ?? value.speakerName ?? "", `scenes[${index}].speaker`, 160);
  const dialogue = text(value.dialogue ?? "", `scenes[${index}].dialogue`, 2_000);
  const placement = text(value.placement ?? value.dialoguePlacement ?? "bottom", `scenes[${index}].placement`, 32);
  if (!(new Set(["top", "bottom", "center", "none"])).has(placement)) throw new Error(`scenes[${index}].placement is invalid`);
  const editedFields = Array.isArray(value.editedFields)
    ? value.editedFields.filter((field): field is StoryboardPlannerEditableSceneField => [
      "title", "description", "dynamicTags", "poseAction", "expression", "compositionCamera",
      "environmentBackground", "clothingReinforcement", "negativeDelta",
    ].includes(field as string))
    : undefined;
  return {
    ordinal,
    ...(itemId !== undefined ? { itemId } : {}),
    title,
    description,
    dynamicTags,
    poseAction,
    expression,
    compositionCamera,
    environmentBackground,
    clothingReinforcement,
    negativeDelta,
    constraints,
    speaker,
    dialogue,
    placement: placement as StoryboardSceneProposal["placement"],
    ...(editedFields?.length ? { editedFields } : {}),
  };
}

function normalizeSource(value: unknown): StoryboardPlannerSource | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isRecord(value)) throw new Error("proposal.source must be an object");
  rejectUnknown(value, [
    "providerId", "provider_id", "modelId", "model_id", "profileId", "profile_id",
    "promptGenerationJobId", "prompt_generation_job_id", "promptJobId", "prompt_job_id",
    "promptDraftId", "prompt_draft_id", "promptRevisionId", "prompt_revision_id",
    "promptInputChecksum", "prompt_input_checksum", "promptRevisionChecksum", "prompt_revision_checksum", "promptRevisionNumber", "prompt_revision_number",
    "operationIdempotencyKey", "operation_idempotency_key", "assistantArtifactId", "assistant_artifact_id", "assistantRevisionId", "assistant_revision_id", "assistantRevisionChecksum", "assistant_revision_checksum",
  ], "source");
  const field = (camel: string, snake: string, max = MAX_SOURCE_FIELD_LENGTH): string | undefined => optionalText(aliasValue(value, camel, snake), `source.${camel}`, max);
  const providerId = field("providerId", "provider_id");
  const modelId = field("modelId", "model_id");
  const profileId = field("profileId", "profile_id");
  const promptGenerationJobId = optionalText(aliasValue(value, "promptGenerationJobId", "prompt_generation_job_id") ?? value.promptJobId ?? value.prompt_job_id, "source.promptGenerationJobId", 200);
  const promptDraftId = field("promptDraftId", "prompt_draft_id");
  const promptRevisionId = field("promptRevisionId", "prompt_revision_id");
  const promptInputChecksum = field("promptInputChecksum", "prompt_input_checksum", 128);
  const promptRevisionChecksum = field("promptRevisionChecksum", "prompt_revision_checksum", 128);
  const assistantArtifactId = field("assistantArtifactId", "assistant_artifact_id");
  const assistantRevisionId = field("assistantRevisionId", "assistant_revision_id");
  const assistantRevisionChecksum = field("assistantRevisionChecksum", "assistant_revision_checksum", 128);
  const promptRevisionNumberValue = aliasValue(value, "promptRevisionNumber", "prompt_revision_number");
  const promptRevisionNumber = promptRevisionNumberValue === undefined ? undefined : positiveInteger(promptRevisionNumberValue, "source.promptRevisionNumber");
  const operationIdempotencyKey = field("operationIdempotencyKey", "operation_idempotency_key", 256);
  if (operationIdempotencyKey !== undefined && !IDEMPOTENCY_KEY.test(operationIdempotencyKey)) throw new Error("source.operationIdempotencyKey is invalid");
  for (const [name, checksum] of [["promptInputChecksum", promptInputChecksum], ["promptRevisionChecksum", promptRevisionChecksum], ["assistantRevisionChecksum", assistantRevisionChecksum]] as const) {
    if (checksum !== undefined && !HEX_SHA256.test(checksum)) throw new Error(`source.${name} must be a lowercase SHA-256 checksum`);
  }
  const assistantValues = [assistantArtifactId, assistantRevisionId, assistantRevisionChecksum];
  if (assistantValues.some((value) => value !== undefined) && assistantValues.some((value) => value === undefined)) throw new Error("Assistant artifact, revision, and checksum must be supplied together");
  const promptValues = [promptGenerationJobId, promptDraftId, promptRevisionId];
  if (promptValues.some((value) => value !== undefined) && promptValues.some((value) => value === undefined)) throw new Error("PromptStore job, draft, and revision lineage must be supplied together");
  if (promptRevisionChecksum !== undefined && assistantRevisionChecksum !== undefined && promptRevisionChecksum !== assistantRevisionChecksum) throw new Error("PromptStore and Assistant revision checksums must match");
  if (promptDraftId !== undefined && assistantArtifactId !== undefined && promptDraftId !== assistantArtifactId) throw new Error("PromptStore draft and Assistant artifact IDs must match");
  if (promptRevisionId !== undefined && assistantRevisionId !== undefined && promptRevisionId !== assistantRevisionId) throw new Error("PromptStore and Assistant revision IDs must match");
  return {
    ...(providerId !== undefined ? { providerId } : {}),
    ...(modelId !== undefined ? { modelId } : {}),
    ...(profileId !== undefined ? { profileId } : {}),
    ...(promptGenerationJobId !== undefined ? { promptGenerationJobId } : {}),
    ...(promptDraftId !== undefined ? { promptDraftId } : {}),
    ...(promptRevisionId !== undefined ? { promptRevisionId } : {}),
    ...(promptInputChecksum !== undefined ? { promptInputChecksum } : {}),
    ...(promptRevisionChecksum !== undefined ? { promptRevisionChecksum } : {}),
    ...(promptRevisionNumber !== undefined ? { promptRevisionNumber } : {}),
    ...(operationIdempotencyKey !== undefined ? { operationIdempotencyKey } : {}),
    ...(assistantArtifactId !== undefined ? { assistantArtifactId } : {}),
    ...(assistantRevisionId !== undefined ? { assistantRevisionId } : {}),
    ...(assistantRevisionChecksum !== undefined ? { assistantRevisionChecksum } : {}),
  };
}

function normalizeProposal(value: unknown, expected: { storyboardId?: string; sceneCount?: number; baseRevision?: number } = {}): StoryboardPlannerProposal {
  if (!isRecord(value)) throw new Error("Assistant plan must be an object");
  rejectUnknown(value, [
    "proposalId", "proposal_id", "contractVersion", "contract_version", "storyboardId", "storyboard_id", "sequenceId", "sequence_id",
    "baseRevision", "base_revision", "requestedSceneCount", "requested_scene_count", "scene_count", "direction", "context", "context_refs", "scenes",
    "characterId", "character_id", "characterResolution", "character_resolution", "characterProposal", "character_proposal", "proposedCharacter", "proposed_character",
    "proposalChecksum", "proposal_checksum", "createdAt", "created_at", "source",
  ], "proposal");
  const contractVersion = aliasValue(value, "contractVersion", "contract_version");
  if (contractVersion !== STORYBOARD_PLANNER_CONTRACT_VERSION) throw new Error("Assistant plan version is unsupported");
  const proposalId = text(aliasValue(value, "proposalId", "proposal_id"), "proposal.proposalId", MAX_PROPOSAL_ID_LENGTH, true);
  if (!SAFE_ID.test(proposalId)) throw new Error("proposal.proposalId contains unsupported characters");
  const storyboardIdValue = aliasValue(value, "storyboardId", "storyboard_id") ?? value.sequenceId ?? value.sequence_id;
  const storyboardId = text(storyboardIdValue, "proposal.storyboardId", 200, true);
  if (!SAFE_ID.test(storyboardId)) throw new Error("proposal.storyboardId contains unsupported characters");
  if (expected.storyboardId !== undefined && storyboardId !== expected.storyboardId) throw new Error("Assistant plan belongs to another Storyboard");
  const baseRevision = positiveInteger(aliasValue(value, "baseRevision", "base_revision"), "proposal.baseRevision");
  if (expected.baseRevision !== undefined && baseRevision !== expected.baseRevision) throw new Error("Assistant plan revision does not match the requested base revision");
  const requestedSceneCount = positiveInteger(aliasValue(value, "requestedSceneCount", "requested_scene_count") ?? value.scene_count, "proposal.requestedSceneCount", STORYBOARD_PLANNER_MIN_SCENE_COUNT, STORYBOARD_PLANNER_MAX_SCENES);
  if (expected.sceneCount !== undefined && requestedSceneCount !== expected.sceneCount) throw new Error("Assistant plan scene count does not match the request");
  if (!Array.isArray(value.scenes)) throw new Error("proposal.scenes must be an array");
  if (value.scenes.length !== requestedSceneCount) throw new Error("Assistant plan scene count is invalid");
  const scenes = value.scenes.map((scene, index) => normalizeScene(scene, index));
  scenes.forEach((scene, index) => { if (scene.ordinal !== index + 1) throw new Error("Assistant plan scene ordinals must be sequential"); });
  const itemIds = scenes.flatMap((scene) => scene.itemId ? [scene.itemId] : []);
  if (new Set(itemIds).size !== itemIds.length) throw new Error("Assistant plan scene item IDs must be unique");
  const proposalChecksum = optionalText(aliasValue(value, "proposalChecksum", "proposal_checksum"), "proposal.proposalChecksum", MAX_PROPOSAL_CHECKSUM_LENGTH);
  if (proposalChecksum !== undefined && proposalChecksum.length === 64 && !HEX_SHA256.test(proposalChecksum)) throw new Error("proposal.proposalChecksum must be a lowercase SHA-256 checksum");
  const createdAtValue = aliasValue(value, "createdAt", "created_at");
  const createdAt = createdAtValue === undefined ? undefined : text(createdAtValue, "proposal.createdAt", 128);
  const characterId = optionalText(aliasValue(value, "characterId", "character_id"), "proposal.characterId", 200);
  const rawCharacterProposal = aliasValue(value, "characterProposal", "character_proposal")
    ?? value.proposedCharacter
    ?? value.proposed_character;
  const characterProposal = rawCharacterProposal === undefined || rawCharacterProposal === null
    ? undefined
    : normalizeCharacterProposal(rawCharacterProposal);
  const rawCharacterResolution = aliasValue(value, "characterResolution", "character_resolution");
  let characterResolution: StoryboardCharacterResolution | undefined;
  if (rawCharacterResolution !== undefined && rawCharacterResolution !== null) {
    let resolutionValue: unknown = rawCharacterResolution;
    if (characterProposal !== undefined && isRecord(rawCharacterResolution)) {
      const hasNestedProposal = rawCharacterResolution.proposedCharacter !== undefined
        || rawCharacterResolution.proposed_character !== undefined
        || rawCharacterResolution.characterProposal !== undefined
        || rawCharacterResolution.character_proposal !== undefined;
      if (!hasNestedProposal) resolutionValue = { ...rawCharacterResolution, proposedCharacter: characterProposal };
    }
    characterResolution = normalizeCharacterResolution(resolutionValue);
  }
  const resolvedCharacterProposal = characterProposal ?? characterResolution?.proposedCharacter;
  return {
    proposalId,
    contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
    storyboardId,
    baseRevision,
    requestedSceneCount,
    direction: text(value.direction ?? "", "proposal.direction", STORYBOARD_PLANNER_MAX_DIRECTION_LENGTH),
    context: normalizeContext(value.context ?? value.context_refs),
    scenes,
    ...(characterId !== undefined ? { characterId } : {}),
    ...(characterResolution !== undefined ? { characterResolution } : {}),
    ...(resolvedCharacterProposal !== undefined ? { characterProposal: resolvedCharacterProposal } : {}),
    ...(proposalChecksum !== undefined ? { proposalChecksum } : {}),
    ...(createdAt !== undefined ? { createdAt } : {}),
    ...(value.source !== undefined && value.source !== null ? { source: normalizeSource(value.source) } : {}),
  };
}

/**
 * Normalize the canonical HTTP proposal (including its snake_case aliases).
 * Apply responses may wrap the proposal in an envelope, so accepting that
 * envelope here keeps the API client thin without introducing another DTO.
 */
export function normalizeStoryboardPlannerProposal(
  value: unknown,
  expected: { storyboardId?: string; sceneCount?: number; baseRevision?: number } = {},
): StoryboardPlannerProposal {
  if (!isRecord(value)) return normalizeProposal(value, expected);
  const nested = value.proposal ?? value.plan;
  if (!isRecord(nested)) return normalizeProposal(value, expected);
  const checksum = aliasValue(value, "proposalChecksum", "proposal_checksum");
  return normalizeProposal(
    checksum === undefined || nested.proposalChecksum !== undefined || nested.proposal_checksum !== undefined
      ? nested
      : { ...nested, proposal_checksum: checksum },
    expected,
  );
}

/** Validate and normalize a provider response before it can be reviewed/applied. */
export function validateStoryboardPlannerProposal(
  value: unknown,
  expected: { storyboardId?: string; sceneCount?: number; baseRevision?: number } = {},
): StoryboardPlannerProposal {
  return normalizeStoryboardPlannerProposal(value, expected);
}

/** Non-throwing compatibility guard used by the controlled planner surface. */
export function validateStoryboardPlannerProposalResult(value: unknown, expectedSceneCount?: number): StoryboardPlannerValidationResult {
  try {
    const proposal = normalizeProposal(value, expectedSceneCount === undefined ? {} : { sceneCount: expectedSceneCount });
    return { valid: proposal.scenes.length > 0, errors: proposal.scenes.length > 0 ? [] : ["The Assistant returned no scenes."] };
  } catch (error: unknown) {
    return { valid: false, errors: [error instanceof Error ? error.message : "The Assistant proposal is malformed."] };
  }
}

export function isStoryboardPlannerProposal(value: unknown, expectedSceneCount?: number): value is StoryboardPlannerProposal {
  return validateStoryboardPlannerProposalResult(value, expectedSceneCount).valid;
}

export function isRenderableStoryboardPlannerProposal(value: unknown, expectedSceneCount?: number): value is StoryboardPlannerProposal {
  return isStoryboardPlannerProposal(value, expectedSceneCount);
}

function compiledPrompt(scene: StoryboardSceneProposal): string {
  const clothing = scene.clothingReinforcement.flatMap((entry) => entry.tags.map((tag) => `${entry.region.replace(/_/gu, " ")}: ${tag}`));
  return Array.from(new Set([
    ...(scene.dynamicTags ?? []),
    scene.poseAction ?? "",
    scene.expression ?? "",
    scene.compositionCamera ?? "",
    scene.environmentBackground ?? "",
    ...clothing,
  ].map((part) => part.trim()).filter(Boolean))).join(", ");
}

/** Compile only typed dynamic material into the existing Sequence scene shape. */
export function compileStoryboardScene(scene: StoryboardSceneProposal, _ordinal = scene.ordinal): Partial<SequenceItem> {
  return {
    title: scene.title,
    description: scene.description,
    visualPrompt: compiledPrompt(scene) || scene.description,
    negativePrompt: Array.from(new Set([...(scene.negativeDelta ?? []), ...(scene.constraints ?? [])])).join(", "),
    speaker: scene.speaker ?? "",
    dialogue: scene.dialogue ?? "",
    placement: scene.placement ?? "bottom",
  };
}

function plannerEnvelope(provenance: SequenceProvenance | undefined): Record<string, unknown> {
  const value = provenance?.storyboard_planner;
  return isRecord(value) ? value : {};
}

function itemHasHistory(item: SequenceItem): boolean {
  return item.runs.length > 0 || item.runs.some((run) => (run.outputs?.length ?? 0) > 0);
}

/** Mark a human edit so future replans leave that scene authoritative. */
export function markStoryboardItemHumanEdited(provenance: SequenceProvenance | undefined, itemId: string): SequenceProvenance {
  const current = plannerEnvelope(provenance);
  const human = new Set(Array.isArray(current.humanEditedItemIds) ? current.humanEditedItemIds.filter((value): value is string => typeof value === "string") : []);
  human.add(itemId);
  return { ...(provenance ?? {}), storyboard_planner: { ...current, humanEditedItemIds: Array.from(human) } };
}

/** Apply a reviewed proposal while preserving stable IDs and output history. */
export function applyStoryboardPlannerProposal(
  snapshot: SequenceSnapshot,
  proposal: StoryboardPlannerProposal,
  options: StoryboardPlannerApplyOptions = {},
): StoryboardPlannerApplyResult {
  let typed: StoryboardPlannerProposal;
  try {
    typed = validateStoryboardPlannerProposal(proposal, { storyboardId: snapshot.id, baseRevision: proposal.baseRevision });
  } catch (error: unknown) {
    return { ok: false, code: "invalid_plan", message: error instanceof Error ? error.message : "Assistant plan is invalid." };
  }
  if ((snapshot.revision ?? 0) !== typed.baseRevision) return { ok: false, code: "stale_revision", message: "The Storyboard changed while this plan was being reviewed. Reload and plan again." };
  const envelope = plannerEnvelope(snapshot.provenance);
  const humanIds = new Set(Array.isArray(envelope.humanEditedItemIds) ? envelope.humanEditedItemIds.filter((value): value is string => typeof value === "string") : []);
  const existing = snapshot.items;
  if (typed.scenes.length < existing.length && options.allowDestructiveRemoval && !options.preserveUnplannedItems) {
    const removed = existing.slice(typed.scenes.length);
    if (removed.some(itemHasHistory)) return { ok: false, code: "history_conflict", message: "The plan would remove scenes with output history. Resolve those scenes before replacing the Storyboard." };
  }
  if (typed.scenes.some((scene, index) => !existing[index]?.itemId && !scene.itemId)) {
    return { ok: false, code: "invalid_plan", message: "The server did not assign an item id to every new Storyboard scene." };
  }
  const nextItems: SequenceItem[] = [];
  const changedItemIds: string[] = [];
  const preservedHumanItemIds: string[] = [];
  typed.scenes.forEach((scene, index) => {
    const current = existing[index];
    if (current && humanIds.has(current.itemId)) {
      nextItems.push({ ...current, ordinal: index + 1 });
      preservedHumanItemIds.push(current.itemId);
      return;
    }
    const itemId = current?.itemId ?? scene.itemId!;
    const compiled = compileStoryboardScene(scene, index + 1);
    nextItems.push({
      ...(current ?? { itemId, ordinal: index + 1, presets: {}, overrides: {}, runs: [] }),
      ...compiled,
      itemId,
      ordinal: index + 1,
      runs: current?.runs ?? [],
    });
    changedItemIds.push(itemId);
  });
  const preserveTrailing = options.preserveUnplannedItems !== false || !options.allowDestructiveRemoval;
  if (preserveTrailing) existing.slice(typed.scenes.length).forEach((item, index) => nextItems.push({ ...item, ordinal: typed.scenes.length + index + 1 }));
  const plannedItemIds = nextItems.filter((item) => changedItemIds.includes(item.itemId)).map((item) => item.itemId);
  const provenance: SequenceProvenance = {
    ...(snapshot.provenance ?? {}),
    storyboard_planner: {
      ...envelope,
      contractVersion: STORYBOARD_PLANNER_CONTRACT_VERSION,
      proposalId: typed.proposalId,
      baseRevision: typed.baseRevision,
      ...(typed.proposalChecksum ? { proposalChecksum: typed.proposalChecksum } : {}),
      plannedItemIds,
      humanEditedItemIds: Array.from(humanIds),
    },
  };
  return { ok: true, snapshot: { ...snapshot, items: nextItems, provenance }, changedItemIds, preservedHumanItemIds };
}

export function plannerContextFromCharacter(character: Record<string, unknown>): StoryboardReusableCharacterContext {
  const textField = (...keys: string[]): string | undefined => {
    for (const key of keys) {
      if (typeof character[key] === "string" && character[key].trim()) return String(character[key]).trim();
    }
    return undefined;
  };
  const rawRefsValue = character.prompt_component_refs
    ?? character.promptComponentRefs
    ?? character.prompt_component_ref
    ?? character.promptComponentRef;
  const rawRefs = Array.isArray(rawRefsValue) ? rawRefsValue : rawRefsValue ? [rawRefsValue] : [];
  const identityComponentRefs = rawRefs.flatMap((value): StoryboardPromptComponentRef[] => {
    if (!isRecord(value)) return [];
    const componentId = typeof (value.componentId ?? value.component_id) === "string" ? String(value.componentId ?? value.component_id) : "";
    const componentRevisionId = typeof (value.componentRevisionId ?? value.component_revision_id ?? value.revisionId ?? value.revision_id) === "string" ? String(value.componentRevisionId ?? value.component_revision_id ?? value.revisionId ?? value.revision_id) : "";
    if (!componentId || !componentRevisionId) return [];
    return [{ componentId, componentRevisionId, ...(typeof value.checksum === "string" ? { checksum: value.checksum } : {}), ...(typeof value.label === "string" ? { label: value.label } : {}), ...(typeof value.role === "string" ? { role: value.role } : {}) }];
  });
  return {
    characterName: textField("name", "character_name", "characterName"),
    characterId: textField("character_id", "characterId", "id"),
    characterAlias: textField("character_alias", "characterAlias", "alias"),
    basePositive: textField("positive_prompt", "positivePrompt", "base_positive", "basePositive"),
    baseNegative: textField("negative_prompt", "negativePrompt", "base_negative", "baseNegative"),
    globalStyle: textField("global_style", "globalStyle"),
    invariantOutfit: textField("outfit", "invariant_outfit", "invariantOutfit"),
    qualityConstraints: textField("quality_constraints", "qualityConstraints"),
    identityComponentRefs,
  };
}
