/** Browser-facing Scenario → Sequence/Template contracts.
 *
 * Sequence item IDs are the only identity used by the editor.  Ordinals are
 * display order and may change after a reorder; a ``sqi_`` ID never changes
 * during an edit or regeneration.
 */

export type SequenceStatus = "draft" | "queued" | "running" | "completed" | "failed" | string;

export interface SequenceOutput {
  outputVersionId: string;
  runId: string;
  assetId?: string;
  metadata?: Record<string, unknown>;
  createdAt?: string;
}

/** Durable references chosen from the server Library or a prior OutputVersion. */
export interface SequenceReferenceBinding {
  sourceType: "asset" | "output_version";
  sourceId: string;
  sourceChecksum?: string;
  assetId?: string;
  outputVersionId?: string;
  label?: string;
}

/**
 * A durable Prompt Component identity used by a Sequence variable.
 *
 * Storyboards intentionally keep this as an identity-only envelope.  The
 * component's template text is resolved by the server at compile/generation
 * time; the editor never copies that text into a scene prompt.  Snake-case
 * fields are the canonical wire shape while camel-case aliases are accepted
 * when hydrating snapshots returned by older/browser-facing adapters.
 */
export interface SequencePromptComponentBinding {
  type?: "prompt_component" | "component" | string;
  kind?: "prompt_component" | "component" | string;
  bindingType?: string;
  component_id?: string;
  component_revision_id?: string;
  componentId?: string;
  componentRevisionId?: string;
  role?: string;
  role_id?: string;
  roleId?: string;
  slot?: number | string;
  slot_index?: number;
  slotIndex?: number;
  label?: string;
  checksum?: string;
  namespace_path?: string;
  namespacePath?: string;
  /** Optional editor-only fallback/metadata; never required for resolution. */
  text?: string;
  template_source?: string;
  templateSource?: string;
  positive?: string;
  negative?: string;
  binding?: Record<string, unknown>;
  ref?: Record<string, unknown>;
  component_ref?: Record<string, unknown>;
  componentRef?: Record<string, unknown>;
  prompt_component?: Record<string, unknown>;
  promptComponent?: Record<string, unknown>;
  component?: Record<string, unknown>;
  value?: Record<string, unknown> | string;
  [key: string]: unknown;
}

/** A variable can remain free text or point at a Prompt Component identity. */
export type SequenceVariableValue = string | SequencePromptComponentBinding;
export type SequenceVariables = Record<string, SequenceVariableValue>;
/** Backward-compatible alias for callers that describe these as bindings. */
export type SequenceVariableBindings = SequenceVariables;
export type SequencePromptBinding = SequencePromptComponentBinding;
export type PromptComponentBinding = SequencePromptComponentBinding;

export interface SequenceRun {
  runId: string;
  itemId: string;
  ordinal: number;
  status: string;
  regenerationOfRunId?: string;
  parentOutputVersionIds?: string[];
  outputs?: SequenceOutput[];
  request?: Record<string, unknown>;
  canonicalPrompt?: string;
  canonicalNegativePrompt?: string;
  canonicalGenerationSettings?: Record<string, unknown>;
  createdAt?: string;
}

export interface SequenceItem {
  itemId: string;
  ordinal: number;
  title: string;
  description: string;
  visualPrompt: string;
  negativePrompt: string;
  speaker: string;
  dialogue: string;
  placement: string;
  presets: Record<string, unknown>;
  overrides: Record<string, unknown>;
  durationSeconds?: number;
  mediaKind?: "image" | "video" | "audio";
  referenceBindings?: SequenceReferenceBinding[];
  /** Optional explicit scene-scoped Prompt Component identities. */
  variableBindings?: SequenceVariables;
  bindings?: SequenceVariables;
  adoptedOutputVersionId?: string;
  needsAttention?: boolean;
  runs: SequenceRun[];
}

/** Additive, namespaced lineage owned by the Sequence aggregate. */
export type SequenceProvenance = Record<string, unknown>;

export interface SequenceSnapshot {
  id: string;
  scenarioId?: string;
  characterId?: string;
  character: Record<string, unknown>;
  title: string;
  summary: string;
  imageModelSelectionId?: string;
  status: SequenceStatus;
  commonPresets: Record<string, unknown>;
  commonOverrides: Record<string, unknown>;
  /** Planner/Variation lineage; never replaces the semantic scene fields. */
  provenance?: SequenceProvenance;
  variables: SequenceVariables;
  /** Compatibility aliases accepted by newer sequence resolvers. */
  variableBindings?: SequenceVariables;
  bindings?: SequenceVariables;
  items: SequenceItem[];
  revision?: number;
  createdAt?: string;
  updatedAt?: string;
  archivedAt?: string;
}

export interface SequenceTemplate {
  id: string;
  name: string;
  summary: string;
  sourceSequenceId?: string;
  imageModelSelectionId?: string;
  character: Record<string, unknown>;
  commonPresets: Record<string, unknown>;
  commonOverrides: Record<string, unknown>;
  provenance?: SequenceProvenance;
  variables: SequenceVariables;
  variableBindings?: SequenceVariables;
  bindings?: SequenceVariables;
  items: SequenceItem[];
  revision?: number;
}

export interface SequenceCreateInput {
  title: string;
  summary?: string;
  scenarioId?: string;
  characterId?: string;
  character?: Record<string, unknown>;
  imageModelSelectionId?: string;
  commonPresets?: Record<string, unknown>;
  commonOverrides?: Record<string, unknown>;
  provenance?: SequenceProvenance;
  variables?: SequenceVariables;
  variableBindings?: SequenceVariables;
  bindings?: SequenceVariables;
  items: Array<Partial<SequenceItem> & { itemId?: string }>;
  /** Stable retry identity for response-loss-safe create operations. */
  operationIdempotencyKey?: string;
}

export interface SequenceUpdateInput {
  revision?: number;
  title?: string;
  summary?: string;
  imageModelSelectionId?: string;
  character?: Record<string, unknown>;
  commonPresets?: Record<string, unknown>;
  commonOverrides?: Record<string, unknown>;
  provenance?: SequenceProvenance;
  variables?: SequenceVariables;
  variableBindings?: SequenceVariables;
  bindings?: SequenceVariables;
  items?: Array<Partial<SequenceItem> & { itemId?: string }>;
  status?: SequenceStatus;
}

export interface SequenceGenerateInput {
  imageModelSelectionId?: string;
  generationSettings?: Record<string, string | number | boolean>;
  inputAssetIds?: string[];
  seed?: number;
  /** One-operation acknowledgement for server-declared metered selections. */
  acceptMeteredGeneration?: boolean;
  variables?: SequenceVariables;
  operationIdempotencyKey?: string;
  revision?: number;
}

export interface SequenceTemplateInput {
  name?: string;
  summary?: string;
  /** Stable retry identity for response-loss-safe template saves. */
  operationIdempotencyKey?: string;
}

export interface SequenceInstantiateInput {
  variables?: SequenceVariables;
  character?: Record<string, unknown>;
  imageModelSelectionId?: string;
  title?: string;
  scenarioId?: string;
  /** Stable retry identity for response-loss-safe template instantiation. */
  operationIdempotencyKey?: string;
}

export interface SequenceApiClient {
  listSequences(): Promise<SequenceSnapshot[]>;
  getSequence(sequenceId: string): Promise<SequenceSnapshot>;
  createSequence(input: SequenceCreateInput): Promise<SequenceSnapshot>;
  updateSequence(sequenceId: string, input: SequenceUpdateInput): Promise<SequenceSnapshot>;
  addItem(sequenceId: string, item?: Partial<SequenceItem>, index?: number, revision?: number): Promise<SequenceSnapshot>;
  deleteItem(sequenceId: string, itemId: string, revision?: number): Promise<SequenceSnapshot>;
  duplicateItem(sequenceId: string, itemId: string, index?: number, revision?: number): Promise<SequenceSnapshot>;
  reorderItem(sequenceId: string, itemId: string, index: number, revision?: number): Promise<SequenceSnapshot>;
  generateItem(sequenceId: string, itemId: string, input?: SequenceGenerateInput): Promise<SequenceSnapshot>;
  regenerateItem(sequenceId: string, itemId: string, input?: SequenceGenerateInput): Promise<SequenceSnapshot>;
  generateAll(sequenceId: string, input?: SequenceGenerateInput): Promise<SequenceSnapshot>;
  saveAsTemplate(sequenceId: string, input?: SequenceTemplateInput): Promise<SequenceTemplate>;
  listTemplates(): Promise<SequenceTemplate[]>;
  getTemplate(templateId: string): Promise<SequenceTemplate>;
  instantiateTemplate(templateId: string, input?: SequenceInstantiateInput): Promise<SequenceSnapshot>;
  duplicateSequence?(sequenceId: string, input?: { title?: string; revision?: number; operationIdempotencyKey?: string }): Promise<SequenceSnapshot>;
  archiveSequence?(sequenceId: string, revision?: number): Promise<SequenceSnapshot | void>;
  adoptItemOutput?(sequenceId: string, itemId: string, outputVersionId: string, revision?: number): Promise<SequenceSnapshot>;
}

const text = (value: unknown, fallback = ""): string => typeof value === "string" ? value : fallback;
const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];

/**
 * Keep structured variable references intact while retaining the legacy
 * string projection for scalar values.  Sequence servers may return either
 * camel- or snake-case identity fields; the value itself is deliberately not
 * rewritten so a future field can round-trip without a client migration.
 */
export function normalizeSequenceVariableValue(value: unknown): SequenceVariableValue {
  if (typeof value === "string") return value;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const source = value as Record<string, unknown>;
    const identityKeys = ["component_id", "componentId", "component_revision_id", "componentRevisionId", "revision_id", "revisionId"];
    const isIdentity = (candidate: Record<string, unknown>): boolean => identityKeys.some((key) => typeof candidate[key] === "string" && String(candidate[key]).trim());
    const isPromptBinding = isIdentity(source) || ["binding", "ref", "component_ref", "componentRef", "prompt_component", "promptComponent", "component", "value"]
      .some((key) => source[key] && typeof source[key] === "object" && !Array.isArray(source[key]) && isIdentity(source[key] as Record<string, unknown>));
    if (isPromptBinding) return { ...source };
    // Legacy template definitions used `{ default: ... }` / `{ value: ... }`.
    // Keep those definitions scalar while preserving identity maps above.
    const fallback = source.default ?? source.value;
    if (fallback !== undefined) return normalizeSequenceVariableValue(fallback);
    return "";
  }
  if (value === undefined || value === null) return "";
  return String(value);
}

export function normalizeSequenceVariables(value: unknown): SequenceVariables {
  const source = record(value);
  return Object.fromEntries(Object.entries(source).map(([key, item]) => [key, normalizeSequenceVariableValue(item)]));
}

const normalizeReferenceBinding = (value: unknown): SequenceReferenceBinding | undefined => {
  const source = record(value);
  const sourceType = text(source.source_type ?? source.sourceType);
  const sourceId = text(source.source_id ?? source.sourceId ?? source.asset_id ?? source.assetId ?? source.output_version_id ?? source.outputVersionId);
  if ((sourceType !== "asset" && sourceType !== "output_version") || !sourceId) return undefined;
  return {
    sourceType,
    sourceId,
    sourceChecksum: text(source.source_checksum ?? source.sourceChecksum) || undefined,
    assetId: text(source.asset_id ?? source.assetId) || (sourceType === "asset" ? sourceId : undefined),
    outputVersionId: text(source.output_version_id ?? source.outputVersionId) || (sourceType === "output_version" ? sourceId : undefined),
    label: text(source.label) || undefined,
  };
};

export function normalizeSequenceItem(value: unknown, index = 0): SequenceItem {
  const source = record(value);
  const id = text(source.item_id ?? source.itemId ?? source.sequence_item_id ?? source.sequenceItemId ?? source.id);
  // The server always normalizes legacy ordinals.  A local fallback makes
  // unsaved editor drafts usable and is deliberately marked opaque.
  const itemId = /^sqi_[A-Za-z0-9_-]+$/.test(id) ? id : `sqi_local_${index + 1}`;
  const runs = array(source.runs ?? source.history).map((run) => normalizeSequenceRun(run, index)).filter(Boolean) as SequenceRun[];
  const presets = record(source.presets ?? source.item_presets ?? source.itemPresets);
  const overrides = record(source.overrides ?? source.item_overrides ?? source.itemOverrides);
  const rawReferences = array(source.reference_bindings ?? source.referenceBindings ?? overrides.storyboard_reference_bindings);
  const variableBindings = normalizeSequenceVariables(source.variable_bindings ?? source.variableBindings ?? source.prompt_bindings ?? source.promptBindings ?? source.variable_overrides ?? source.variableOverrides ?? source.scene_bindings ?? source.sceneBindings ?? source.prompt_components ?? source.promptComponents ?? source.prompt_component_bindings ?? source.promptComponentBindings);
  const bindings = normalizeSequenceVariables(source.bindings);
  const durationValue = source.duration_seconds ?? source.durationSeconds ?? presets.duration_seconds;
  const mediaKindValue = text(source.media_kind ?? source.mediaKind ?? presets.media_kind ?? overrides.media_kind, "image");
  return {
    itemId,
    ordinal: index + 1,
    title: text(source.title ?? source.name, `Scene ${index + 1}`),
    description: text(source.description ?? source.scene_description),
    visualPrompt: text(source.visual_prompt ?? source.visualPrompt ?? source.prompt),
    negativePrompt: text(source.negative_prompt ?? source.negativePrompt),
    speaker: text(source.speaker),
    dialogue: text(source.dialogue, "(no dialogue)"),
    placement: text(source.placement ?? source.dialogue_placement ?? source.dialoguePlacement, "bottom"),
    presets,
    overrides,
    durationSeconds: typeof durationValue === "number" && Number.isFinite(durationValue) ? durationValue : undefined,
    mediaKind: mediaKindValue === "video" ? "video" : mediaKindValue === "audio" ? "audio" : "image",
    referenceBindings: rawReferences.map(normalizeReferenceBinding).filter((item): item is SequenceReferenceBinding => Boolean(item)),
    ...(Object.keys(variableBindings).length ? { variableBindings } : {}),
    ...(Object.keys(bindings).length ? { bindings } : {}),
    adoptedOutputVersionId: text(source.adopted_output_version_id ?? source.adoptedOutputVersionId ?? overrides.adopted_output_version_id) || undefined,
    needsAttention: source.needs_attention === true
      || source.needsAttention === true
      || overrides.needs_attention === true
      || runs.some((run) => run.outputs?.some((output) => output.metadata?.stale === true)),
    runs,
  };
}

export function normalizeSequenceRun(value: unknown, index = 0): SequenceRun {
  const source = record(value);
  const request = record(source.request);
  const itemId = text(source.item_id ?? source.itemId, `sqi_local_${index + 1}`);
  return {
    runId: text(source.run_id ?? source.runId, `run_local_${index + 1}`),
    itemId,
    ordinal: Number(source.ordinal ?? source.scene_ordinal ?? index + 1) || index + 1,
    status: text(source.status, "queued"),
    regenerationOfRunId: text(source.regeneration_of_run_id ?? source.regenerationOfRunId) || undefined,
    parentOutputVersionIds: array(source.parent_output_version_ids ?? source.parentOutputVersionIds).map((item) => text(item)).filter(Boolean),
    outputs: array(source.outputs ?? source.output_versions).map((item): SequenceOutput | undefined => {
      const output = record(item);
      const outputVersionId = text(output.output_version_id ?? output.outputVersionId ?? output.id);
      return outputVersionId ? { outputVersionId, runId: text(output.run_id ?? output.runId, text(source.run_id ?? source.runId)), ...(text(output.asset_id ?? output.assetId) ? { assetId: text(output.asset_id ?? output.assetId) } : {}), metadata: record(output.metadata), createdAt: text(output.created_at ?? output.createdAt) || undefined } : undefined;
    }).filter((item): item is SequenceOutput => Boolean(item)),
    request: Object.keys(request).length ? request : undefined,
    canonicalPrompt: text(source.canonical_prompt ?? source.canonicalPrompt) || undefined,
    canonicalNegativePrompt: text(source.canonical_negative_prompt ?? source.canonicalNegativePrompt) || undefined,
    canonicalGenerationSettings: Object.keys(record(source.canonical_generation_settings ?? source.canonicalGenerationSettings)).length
      ? record(source.canonical_generation_settings ?? source.canonicalGenerationSettings) : undefined,
    createdAt: text(source.created_at ?? source.createdAt) || undefined,
  };
}

export function normalizeSequence(value: unknown): SequenceSnapshot {
  const source = record(value);
  const nested = record(source.sequence ?? source.scenario);
  const merged = Object.keys(nested).length ? { ...nested, ...source } : source;
  const rawItems = array(merged.items ?? merged.scenes ?? record(merged.story).scenes);
  const items = rawItems.map((item, index) => normalizeSequenceItem(item, index));
  const variableBindings = normalizeSequenceVariables(merged.variable_bindings ?? merged.variableBindings ?? merged.prompt_bindings ?? merged.promptBindings ?? merged.variable_overrides ?? merged.variableOverrides ?? merged.scene_bindings ?? merged.sceneBindings ?? merged.prompt_components ?? merged.promptComponents ?? merged.prompt_component_bindings ?? merged.promptComponentBindings);
  const bindings = normalizeSequenceVariables(merged.bindings);
  return {
    id: text(merged.id ?? merged.sequence_id ?? merged.sequenceId, "seq_local"),
    scenarioId: text(merged.scenario_id ?? merged.scenarioId) || undefined,
    characterId: text(merged.character_id ?? merged.characterId) || undefined,
    character: record(merged.character),
    title: text(merged.title ?? record(merged.story).title, "Sequence"),
    summary: text(merged.summary ?? record(merged.story).summary),
    imageModelSelectionId: text(merged.image_model_selection_id ?? merged.imageModelSelectionId) || undefined,
    status: text(merged.status, "draft"),
    commonPresets: record(merged.common_presets ?? merged.commonPresets),
    commonOverrides: record(merged.common_overrides ?? merged.commonOverrides),
    provenance: record(merged.provenance),
    variables: normalizeSequenceVariables(merged.variables ?? merged.templateVariables),
    ...(Object.keys(variableBindings).length ? { variableBindings } : {}),
    ...(Object.keys(bindings).length ? { bindings } : {}),
    items,
    revision: typeof merged.revision === "number" ? merged.revision : undefined,
    createdAt: text(merged.created_at ?? merged.createdAt) || undefined,
    updatedAt: text(merged.updated_at ?? merged.updatedAt) || undefined,
    archivedAt: text(merged.archived_at ?? merged.archivedAt) || undefined,
  };
}

export function normalizeSequenceTemplate(value: unknown): SequenceTemplate {
  const source = record(value);
  const sequence = normalizeSequence(source);
  return {
    id: text(source.id ?? source.template_id ?? source.templateId, "sqt_local"),
    name: text(source.name ?? source.title, "Sequence template"),
    summary: text(source.summary),
    sourceSequenceId: text(source.source_sequence_id ?? source.sourceSequenceId) || undefined,
    imageModelSelectionId: sequence.imageModelSelectionId,
    character: sequence.character,
    commonPresets: sequence.commonPresets,
    commonOverrides: sequence.commonOverrides,
    provenance: sequence.provenance,
    variables: sequence.variables,
    ...(sequence.variableBindings ? { variableBindings: sequence.variableBindings } : {}),
    ...(sequence.bindings ? { bindings: sequence.bindings } : {}),
    items: sequence.items,
    revision: sequence.revision,
  };
}
export type SequenceChangeAuthority = "canonical" | "draft";
