import { StudioApiError } from "./client";
import { createStyleComparisonClient } from "./styleComparisonClient";
import { normalizeImageGenerationJob } from "./imageGenerationClient";
import { mapImageSemantics, snakeImageSemantics } from "./imageGenerationSemantics";
import { assertCurrentImageReference, isImageReferenceProvenanceSetting } from "./imageReferenceSettings";
import type { ImageGenerationSemanticInput } from "./imageGenerationTypes";
import type { Job } from "./types";
import {
  BUILT_IN_SCENE_ROLES,
  type WildcardExpandInput,
  type WildcardExpandResult,
  type WildcardExpansionItem,
  type PromptCompatibility,
  type PromptComponent,
  type PromptComponentBulkCreateInput,
  type PromptComponentKind,
  type PromptComponentRevision,
  type PromptComponentRevisionInput,
  type PromptComponentMetadata,
  type PromptAtomView,
  type PromptBacktrackingTraceView,
  type PromptCapabilityIssueView,
  type PromptContributionView,
  type PromptExecutionView,
  type PromptFiredRuleView,
  type PromptPlacementView,
  type PromptProgram,
  type PromptProgramCombination,
  type PromptProgramMemberView,
  type PromptProgramPreview,
  type PromptProgramPreviewInput,
  type PromptProgramPreviewSummary,
  type PromptProgramRevision,
  type PromptProgramStage,
  type PromptBundle,
  type PromptBundleComponentIdentity,
  type PromptBundleFragment,
  type PromptBundleRoleOverride,
  type PromptProgramSubmitItem,
  type PromptSchema,
  type PromptSchemaRevision,
  type PromptStageOverride,
  type PromptSequenceProjectionView,
  type PromptStructuredContentView,
  type PromptStructuredSectionView,
  type PromptTemplateAstSummary,
  type PromptTemplateIssue,
  type PromptTemplateSegment,
  type VariationSceneSet,
  type VariationProgramApiClient,
  type VariationProgramApiClientOptions,
  type VariationSequenceProjectionResult,
} from "./variationProgramTypes";

type JsonRecord = Record<string, unknown>;
const record = (value: unknown): JsonRecord => value && typeof value === "object" ? value as JsonRecord : {};
const arr = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const str = (value: unknown, fallback = ""): string => typeof value === "string" ? value : fallback;
const bool = (value: unknown, fallback = false): boolean => typeof value === "boolean" ? value : fallback;
const num = (value: unknown, fallback = 0): number => typeof value === "number" && Number.isFinite(value) ? value : fallback;
const listStrings = (value: unknown): string[] => arr(value).filter((item): item is string => typeof item === "string").map((item) => item.trim()).filter(Boolean);
const listObjects = (value: unknown): Array<Record<string, unknown>> => arr(value).map(record).filter((item) => Object.keys(item).length > 0);
const cleanRecord = (value: unknown): Record<string, unknown> => Object.fromEntries(Object.entries(record(value)).filter(([, item]) => item !== undefined));
const now = () => new Date().toISOString();

const finite = (value: unknown): number | undefined => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const optionalIndex = (source: JsonRecord): number | undefined => {
  const value = source.slot_index ?? source.slotIndex ?? source.index;
  return typeof value === "number" && Number.isFinite(value) ? Math.max(0, Math.floor(value)) : undefined;
};

function mapIssue(value: unknown): PromptCapabilityIssueView {
  const source = record(value);
  return {
    code: str(source.code ?? source.issue_code ?? source.issueCode, "variation_capability_issue"),
    message: str(source.message ?? source.reason, "This Variation capability is unavailable."),
    action: str(source.action) || undefined,
    retryable: typeof source.retryable === "boolean" ? source.retryable : undefined,
  };
}

function mapPlacement(value: unknown): PromptPlacementView | undefined {
  const source = record(value);
  const center = record(source.center);
  const x = finite(center.x);
  const y = finite(center.y);
  if (x === undefined || y === undefined) return undefined;
  const region = record(source.region);
  const regionX = finite(region.x);
  const regionY = finite(region.y);
  const width = finite(region.width);
  const height = finite(region.height);
  return {
    x,
    y,
    ...(regionX !== undefined && regionY !== undefined && width !== undefined && height !== undefined
      ? { region: { x: regionX, y: regionY, width, height } }
      : {}),
  };
}

function mapAtom(value: unknown, channelFallback: "positive" | "negative" = "positive"): PromptAtomView {
  const source = record(value);
  return {
    ...(source.literal_tag === true ? { literalTag: true } : {}),
    atomKey: str(source.atom_key ?? source.atomKey ?? source.key, "atom"),
    text: str(source.text ?? source.prompt ?? source.template_source),
    category: str(source.category ?? source.prompt_category ?? source.promptCategory, "positive"),
    weight: num(source.weight, 1),
    channel: str(source.channel, channelFallback),
    componentId: str(source.component_id ?? source.componentId) || undefined,
    componentRevisionId: str(source.component_revision_id ?? source.componentRevisionId) || undefined,
    componentChecksum: str(source.component_checksum ?? source.componentChecksum ?? source.checksum) || undefined,
    stageId: str(source.stage_id ?? source.stageId) || undefined,
    slotIndex: optionalIndex(source),
    frameIndex: typeof source.frame_index === "number" ? source.frame_index : typeof source.frameIndex === "number" ? source.frameIndex : undefined,
    ruleId: str(source.rule_id ?? source.ruleId) || undefined,
    labels: listStrings(source.labels ?? source.label_ids ?? source.labelIds),
    suppressed: source.suppressed === true,
  };
}

function mapSection(value: unknown, scopeFallback: "common" | "slot"): PromptStructuredSectionView {
  const source = record(value);
  const scope = str(source.scope, scopeFallback);
  const channelAtoms = (keys: string[], channel: "positive" | "negative") => {
    for (const key of keys) {
      const candidate = source[key];
      if (Array.isArray(candidate)) return candidate.map((item) => mapAtom(item, channel));
    }
    return [];
  };
  return {
    scope,
    slotIndex: optionalIndex(source),
    positiveAtoms: channelAtoms(["positive_atoms", "positiveAtoms", "positive"], "positive"),
    negativeAtoms: channelAtoms(["negative_atoms", "negativeAtoms", "negative"], "negative"),
    placement: mapPlacement(source.placement),
  };
}

function mapStructured(value: unknown): PromptStructuredContentView | undefined {
  const source = record(value);
  if (!Object.keys(source).length) return undefined;
  const commonSource = source.common ?? source.base ?? source.common_section ?? source.commonSection;
  const rawSlots = source.slots ?? source.slot_sections ?? source.slotSections ?? source.characters;
  const common = mapSection(commonSource ?? {}, "common");
  const slots = arr(rawSlots).map((item) => mapSection(item, "slot"))
    .sort((left, right) => (left.slotIndex ?? Number.MAX_SAFE_INTEGER) - (right.slotIndex ?? Number.MAX_SAFE_INTEGER))
    .map((item, index) => item.slotIndex === undefined ? { ...item, slotIndex: index } : item);
  return {
    common,
    slots,
    rendererTarget: str(source.renderer_target ?? source.rendererTarget ?? source.target, "plain"),
    rendererVersion: str(source.renderer_version ?? source.rendererVersion, "typed-prompt-v1"),
  };
}

function mapRule(value: unknown): PromptFiredRuleView {
  const source = record(value);
  return {
    ruleId: str(source.rule_id ?? source.ruleId, "rule"),
    scope: str(source.scope, "scene"),
    reason: str(source.reason),
    priority: Math.floor(num(source.priority)),
    slotIndex: optionalIndex(source),
    action: str(source.action, "match"),
    atomKeys: listStrings(source.atom_keys ?? source.atomKeys ?? source.suppress_atom_keys ?? source.suppressAtomKeys),
    conditionLabels: listStrings(source.condition_labels ?? source.conditionLabels ?? source.labels),
  };
}

function mapBacktracking(value: unknown): PromptBacktrackingTraceView {
  const source = record(value);
  return {
    stageId: str(source.stage_id ?? source.stageId, "stage"),
    slotIndex: optionalIndex(source),
    attempt: Math.max(1, Math.floor(num(source.attempt, 1))),
    componentRevisionId: str(source.component_revision_id ?? source.componentRevisionId) || undefined,
    reason: str(source.reason, "Candidate rejected during bounded search."),
    locked: source.locked === true,
  };
}

function mapContribution(value: unknown): PromptContributionView {
  const source = record(value);
  return {
    componentId: str(source.component_id ?? source.componentId) || undefined,
    componentRevisionId: str(source.component_revision_id ?? source.componentRevisionId) || undefined,
    componentChecksum: str(source.component_checksum ?? source.componentChecksum ?? source.checksum) || undefined,
    stageId: str(source.stage_id ?? source.stageId) || undefined,
    slotIndex: optionalIndex(source),
    positiveAtoms: arr(source.positive_atoms ?? source.positiveAtoms).map((item) => mapAtom(item, "positive")),
    negativeAtoms: arr(source.negative_atoms ?? source.negativeAtoms).map((item) => mapAtom(item, "negative")),
    negativeFragments: listStrings(source.negative_fragments ?? source.negativeFragments),
  };
}

function mapExecution(value: unknown): PromptExecutionView | undefined {
  const source = record(value);
  if (!Object.keys(source).length) return undefined;
  const issues = arr(source.issues ?? source.capability_issues ?? source.capabilityIssues).map(mapIssue);
  return {
    strategy: str(source.strategy ?? source.execution_strategy ?? source.executionStrategy, "server-selected"),
    status: str(source.status ?? source.capability_status ?? source.capabilityStatus, "unknown"),
    capabilityId: str(source.capability_id ?? source.capabilityId) || undefined,
    capabilityStatus: str(source.capability_status ?? source.capabilityStatus) || undefined,
    issues,
  };
}

function mapSequenceProjection(value: unknown, frameCount: number | undefined): PromptSequenceProjectionView | undefined {
  const source = record(value);
  if (!Object.keys(source).length && frameCount === undefined) return undefined;
  const available = typeof source.available === "boolean"
    ? source.available
    : source.supported === false || source.enabled === false
      ? false
      : (frameCount ?? 0) > 1;
  return {
    available,
    reason: str(source.reason ?? source.message) || undefined,
    issues: arr(source.issues ?? source.capability_issues ?? source.capabilityIssues).map(mapIssue),
  };
}

function mapCompatibility(value: unknown): PromptCompatibility {
  const source = record(value);
  return {
    provides: listStrings(source.provides),
    requiresAll: listStrings(source.requires_all),
    requiresAny: listStrings(source.requires_any),
    excludes: listStrings(source.excludes),
  };
}

function mapMetadata(value: unknown): PromptComponentMetadata {
  const source = record(value);
  return {
    ...source,
    allowDuplicate: typeof source.allow_duplicate === "boolean" ? source.allow_duplicate : typeof source.allow_duplicate_in_scene === "boolean" ? source.allow_duplicate_in_scene : undefined,
    identityVersion: str(source.identity_version_id) || undefined,
    partySizes: (typeof source.party_size === "number" ? [source.party_size] : arr(source.party_sizes)).filter((item): item is number => typeof item === "number" && Number.isFinite(item)),
    frameCount: typeof source.frame_count === "number" ? source.frame_count : undefined,
    garmentStates: listStrings(source.garment_states),
    visibleRegions: listStrings(source.visible_regions),
  };
}

function mapAstSummary(value: unknown): PromptTemplateAstSummary | undefined {
  const source = record(value);
  if (!Object.keys(source).length) return undefined;
  return {
    ...source,
    nodeCount: typeof source.node_count === "number" ? source.node_count : typeof source.nodeCount === "number" ? source.nodeCount : undefined,
    references: listStrings(source.references ?? source.referenced_paths ?? source.referencedPaths),
    variables: listStrings(source.variables),
    parameters: listStrings(source.parameters),
    choices: typeof source.choices === "number" ? source.choices : undefined,
    maxDepth: typeof source.max_depth === "number" ? source.max_depth : typeof source.maxDepth === "number" ? source.maxDepth : undefined,
  };
}

function mapSegment(value: unknown): PromptTemplateSegment {
  const source = record(value);
  return {
    ...(source.literal_tag === true ? { literalTag: true } : {}),
    segmentKey: str(source.segment_key, "segment"),
    category: str(source.category, "positive"),
    templateSource: str(source.template_source),
    weight: num(source.weight, 1),
  };
}

function mapRevision(value: unknown): PromptComponentRevision {
  const source = record(value);
  return {
    componentRevisionId: str(source.component_revision_id, "vpcr_unavailable"),
    componentId: str(source.component_id),
    revision: Math.max(1, Math.floor(num(source.revision, 1))),
    label: str(source.label, "Component"),
    templateSource: str(source.template_source),
    defaultCategory: str(source.default_category) || undefined,
    positiveSegments: arr(source.positive_segments).map(mapSegment),
    negativeTemplateSource: str(source.negative_template_source),
    naturalText: str(source.natural_text) || null,
    referenceAssets: arr(source.reference_assets).map((value) => { const a = record(value); return { assetId: str(a.asset_id), checksum: str(a.checksum), role: str(a.role, "other") as import("./variationProgramTypes").MaterialAssetRole, label: str(a.label) || undefined, note: str(a.note) || undefined }; }),
    provenance: record(source.provenance),
    parameters: record(source.parameters),
    exports: record(source.exports),
    compatibility: mapCompatibility(source.compatibility),
    metadata: mapMetadata(source.metadata),
    baseWeight: num(source.base_weight, 1),
    qualityScore: num(source.quality_score, 0.5),
    checksum: str(source.checksum),
    immutable: true,
    createdByPrincipalId: str(source.created_by_principal_id) || undefined,
    createdAt: str(source.created_at, now()),
    astSummary: mapAstSummary(source.ast_summary),
  };
}

export function mapComponent(value: unknown): PromptComponent {
  const source = record(value);
  const componentId = str(source.component_id, "vpc_unavailable");
  const latestRevision = source.latest_revision ? mapRevision(source.latest_revision) : undefined;
  const revisions = arr(source.revisions).map((item) => mapRevision(item));
  return {
    componentId,
    materialCategory: (str(source.material_category) || null) as import("./variationProgramTypes").MaterialCategory | null,
    handle: str(source.handle) || null,
    aliases: arr(source.aliases).map((item) => str(item)),
    workspaceId: str(source.workspace_id) || undefined,
    projectId: str(source.project_id) || undefined,
    componentKind: source.component_kind === "fragment" ? "fragment" : "selectable",
    roleId: str(source.role_id) || undefined,
    namespacePath: str(source.namespace_path, "components/unknown"),
    status: source.status === "archived" ? "archived" : "active",
    latestRevisionId: str(source.latest_revision_id, "vpcr_unavailable"),
    latestRevision,
    revisions,
    createdByPrincipalId: str(source.created_by_principal_id) || undefined,
    createdAt: str(source.created_at, now()),
    updatedAt: str(source.updated_at, now()),
  };
}

function mapComponentCatalog(value: unknown): PromptComponent {
  const source = record(value);
  return mapComponent({ ...source, latest_revision: {
    component_revision_id: source.latest_revision_id,
    component_id: source.component_id,
    label: source.label,
  } });
}

function mapStage(value: unknown): PromptProgramStage {
  const source = record(value);
  const mode = source.default_mode ?? source.defaultMode;
  const kind = str(source.kind, "select_one");
  return {
    stageId: str(source.stage_id ?? source.stageId ?? source.id, "stage"),
    roleId: str(source.role_id ?? source.roleId ?? source.role, "component"),
    label: str(source.label ?? source.name, str(source.role_id ?? source.roleId, "Stage")),
    kind: kind as PromptProgramStage["kind"],
    dependsOn: listStrings(source.depends_on ?? source.dependsOn),
    slotCountSourceStageId: str(source.slot_count_source_stage_id ?? source.slotCountSourceStageId) || undefined,
    providesPartySize: source.provides_party_size === true || source.providesPartySize === true,
    renderOrder: num(source.render_order ?? source.renderOrder),
    required: source.required !== false,
    repeat: source.repeat ? str(source.repeat) as PromptProgramStage["repeat"] : kind === "for_each_slot_select_one" ? "slot" : "once",
    defaultMode: mode === "fixed" || mode === "off" ? mode : (str(source.role_id ?? source.role) === "camera" || str(source.role_id ?? source.role) === "lighting" ? "off" : "random"),
    optional: source.optional === true || kind === "select_optional" || source.required === false,
    namespacePrefixes: listStrings(source.namespace_prefixes ?? source.namespacePrefixes ?? source.default_namespace_prefixes ?? source.defaultNamespacePrefixes),
    metadata: { ...record(source.metadata), kind, dependsOn: listStrings(source.depends_on ?? source.dependsOn), slotCountSourceStageId: str(source.slot_count_source_stage_id ?? source.slotCountSourceStageId) || undefined, providesPartySize: source.provides_party_size === true || source.providesPartySize === true, renderOrder: num(source.render_order ?? source.renderOrder) },
  };
}

function mapPromptBundleIdentity(value: unknown, fallbackKind: PromptBundleComponentIdentity["componentKind"] = "selectable"): PromptBundleComponentIdentity {
  const source = record(value);
  return {
    componentId: str(source.component_id ?? source.componentId),
    componentRevisionId: str(source.component_revision_id ?? source.componentRevisionId),
    revision: Math.max(1, Math.floor(num(source.revision, 1))),
    componentKind: source.component_kind === "fragment" ? "fragment" : fallbackKind,
    roleId: str(source.role_id ?? source.roleId) || undefined,
    namespacePath: str(source.namespace_path ?? source.namespacePath),
    label: str(source.label, "Component"),
  };
}

function mapPromptBundle(value: unknown): PromptBundle {
  const source = record(value);
  const rawRoleOverridesValue = source.role_overrides !== undefined ? source.role_overrides : source.roleOverrides;
  const rawFragmentsValue = source.fragments;
  const invalidRoleOverridesShape = rawRoleOverridesValue !== undefined && !Array.isArray(rawRoleOverridesValue);
  const invalidFragmentsShape = rawFragmentsValue !== undefined && !Array.isArray(rawFragmentsValue);
  const rawRoleOverrides = arr(rawRoleOverridesValue);
  const roleOverrides: PromptBundleRoleOverride[] = rawRoleOverrides.map((item) => {
    const entry = record(item);
    const component = mapPromptBundleIdentity(entry.component ?? entry);
    const rawSlot = entry.slot_index ?? entry.slotIndex;
    return {
      stageId: str(entry.stage_id ?? entry.stageId ?? component.roleId),
      roleId: str(entry.role_id ?? entry.roleId ?? component.roleId),
      ...(rawSlot !== undefined && rawSlot !== null ? { slotIndex: typeof rawSlot === "number" ? rawSlot : Number.NaN } : {}),
      mode: "fixed" as const,
      fixedComponentRevisionId: str(entry.fixed_component_revision_id ?? entry.fixedComponentRevisionId ?? component.componentRevisionId),
      component,
    };
  });
  const rawFragments = arr(rawFragmentsValue);
  const fragments: PromptBundleFragment[] = rawFragments.map((item) => {
    const identity = mapPromptBundleIdentity(item, "fragment");
    return { ...identity, componentKind: "fragment" as const };
  });
  const rawParty = source.party_size ?? source.partySize;
  const partyValue = Math.max(1, Math.min(3, Math.floor(num(rawParty, 1)))) as 1 | 2 | 3;
  const identitySource = (value: unknown): JsonRecord => record(record(value).component ?? value);
  const identityValue = (value: JsonRecord, snake: string, camel: string): unknown => value[snake] ?? value[camel];
  const validIdentity = (value: unknown, expectedKind: "selectable" | "fragment"): boolean => {
    const identity = identitySource(value);
    const componentKind = identityValue(identity, "component_kind", "componentKind");
    return Boolean(
      str(identityValue(identity, "component_id", "componentId")).trim()
      && str(identityValue(identity, "component_revision_id", "componentRevisionId")).trim()
      && str(identityValue(identity, "namespace_path", "namespacePath")).trim()
      && str(identity.label).trim()
      && (componentKind === undefined || componentKind === expectedKind)
    );
  };
  const invalidRoleOverride = rawRoleOverrides.some((item) => {
    const entry = record(item);
    const identity = identitySource(item);
    const rawSlot = entry.slot_index ?? entry.slotIndex;
    const hasSlot = rawSlot !== undefined && rawSlot !== null;
    const rawMode = entry.mode;
    const componentKind = identityValue(identity, "component_kind", "componentKind");
    const roleId = str(entry.role_id ?? entry.roleId ?? identityValue(identity, "role_id", "roleId")).trim();
    const stageId = str(entry.stage_id ?? entry.stageId ?? roleId).trim();
    const componentRoleId = str(identityValue(identity, "role_id", "roleId")).trim();
    const fixedRevision = str(entry.fixed_component_revision_id ?? entry.fixedComponentRevisionId ?? identityValue(identity, "component_revision_id", "componentRevisionId")).trim();
    const componentRevision = str(identityValue(identity, "component_revision_id", "componentRevisionId")).trim();
    const slotValid = !hasSlot || (typeof rawSlot === "number" && Number.isInteger(rawSlot) && rawSlot >= 0 && rawSlot <= 2);
    return !stageId
      || !roleId
      || (rawMode !== undefined && rawMode !== "fixed")
      || (componentKind !== undefined && componentKind !== "selectable")
      || (componentRoleId !== "" && componentRoleId !== roleId)
      || !fixedRevision
      || !componentRevision
      || !validIdentity(item, "selectable")
      || fixedRevision !== componentRevision
      || !slotValid;
  });
  const invalidFragment = rawFragments.some((item) => !validIdentity(item, "fragment"));
  const rawUnavailableReasons = listStrings(source.unavailable_reasons ?? source.unavailableReasons);
  const invalidParty = rawParty !== undefined && rawParty !== null && !(typeof rawParty === "number" && Number.isInteger(rawParty) && rawParty >= 1 && rawParty <= 3);
  const unavailableReasons = Array.from(new Set([
    ...rawUnavailableReasons,
    ...(invalidParty || invalidRoleOverridesShape || invalidFragmentsShape || invalidRoleOverride || invalidFragment ? ["invalid_bundle_projection"] : []),
  ]));
  const available = source.available !== false && unavailableReasons.length === 0;
  return {
    id: str(source.id ?? source.bundle_id ?? source.bundleId),
    label: str(source.label ?? source.name, "Prompt Bundle"),
    description: str(source.description) || undefined,
    partySize: partyValue,
    available,
    unavailableReasons,
    roleOverrides: available ? roleOverrides : [],
    fragments: available ? fragments : [],
  };
}

function mapSceneSet(value: unknown): VariationSceneSet {
  const source = record(value);
  return {
    id: str(source.id ?? source.scene_set_id ?? source.sceneSetId),
    label: str(source.label ?? source.name, "Scene set"),
    description: str(source.description) || undefined,
    namespacePrefix: str(source.namespace_prefix ?? source.namespacePrefix),
    steps: arr(source.steps).map((item) => {
      const step = record(item);
      return str(step.id ?? step.step_id ?? step.stepId ?? item);
    }).filter(Boolean),
  };
}

function mapProgramRevision(value: unknown, programIdFallback = ""): PromptProgramRevision {
  const source = record(value);
  return {
    programRevisionId: str(source.program_revision_id ?? source.programRevisionId ?? source.prompt_program_revision_id ?? source.promptProgramRevisionId ?? source.revision_id ?? source.revisionId, "vpgr_unavailable"),
    programId: str(source.program_id ?? source.programId ?? source.prompt_program_id ?? source.promptProgramId, programIdFallback),
    revision: Math.max(1, Math.floor(num(source.revision, 1))),
    label: str(source.label ?? source.name, "Prompt Program"),
    kind: str(source.kind ?? source.program_kind ?? source.programKind, "generic"),
    programKind: str(source.program_kind ?? source.programKind ?? source.kind, "generic"),
    requiredRoleIds: listStrings(source.required_role_ids ?? source.requiredRoleIds),
    maxPartySize: typeof source.max_party_size === "number" ? source.max_party_size : typeof source.maxPartySize === "number" ? source.maxPartySize : undefined,
    stages: arr(source.stages ?? source.stage_definitions ?? source.stageDefinitions).map(mapStage),
    checksum: str(source.checksum),
    immutable: true,
    createdAt: str(source.created_at ?? source.createdAt, now()),
  };
}

function mapProgram(value: unknown): PromptProgram {
  const source = record(value);
  const nested = record(source.program);
  const merged = Object.keys(nested).length ? { ...nested, latest_revision: source.latest_revision ?? source.latestRevision, revisions: source.revisions } : source;
  const programId = str(merged.program_id ?? merged.programId ?? merged.prompt_program_id ?? merged.promptProgramId ?? merged.id, "vpg_unavailable");
  const latestRaw = merged.latest_revision ?? merged.latestRevision ?? merged.revision ?? (merged.program_revision_id ?? merged.programRevisionId ?? merged.prompt_program_revision_id ?? merged.promptProgramRevisionId ? merged : undefined);
  const latestRevision = latestRaw ? mapProgramRevision(latestRaw, programId) : undefined;
  const revisions = arr(merged.revisions ?? merged.revision_history ?? merged.revisionHistory).map((item) => mapProgramRevision(item, programId));
  return {
    programId,
    label: str(merged.label ?? merged.name, "Prompt Program"),
    status: merged.status === "archived" ? "archived" : "active",
    latestRevisionId: str(merged.latest_revision_id ?? merged.latestRevisionId ?? merged.program_revision_id ?? merged.programRevisionId ?? merged.prompt_program_revision_id ?? merged.promptProgramRevisionId ?? record(latestRaw).program_revision_id, "vpgr_unavailable"),
    latestRevision,
    revisions: latestRevision && !revisions.some((item) => item.programRevisionId === latestRevision.programRevisionId) ? [...revisions, latestRevision] : revisions,
    createdAt: str(merged.created_at ?? merged.createdAt, now()),
    updatedAt: str(merged.updated_at ?? merged.updatedAt ?? merged.created_at ?? merged.createdAt, now()),
  };
}

function mapSchemaRevision(value: unknown, schemaIdFallback = ""): PromptSchemaRevision {
  const source = record(value);
  return {
    promptSchemaRevisionId: str(source.prompt_schema_revision_id ?? source.promptSchemaRevisionId ?? source.schema_revision_id ?? source.schemaRevisionId ?? source.revision_id ?? source.revisionId, "vpsr_unavailable"),
    promptSchemaId: str(source.prompt_schema_id ?? source.promptSchemaId ?? source.schema_id ?? source.schemaId, schemaIdFallback),
    revision: Math.max(1, Math.floor(num(source.revision, 1))),
    label: str(source.label ?? source.name, "Prompt Schema"),
    dialect: str(source.dialect ?? source.prompt_dialect ?? source.promptDialect) || undefined,
    promptDialect: str(source.prompt_dialect ?? source.promptDialect ?? source.dialect) || undefined,
    categoryOrder: listStrings(source.category_order ?? source.categoryOrder ?? source.categories),
    reusableTags: arr(source.reusable_tags ?? source.reusableTags).map((item) => typeof item === "string" ? item : record(item)).filter((item) => typeof item === "string" || Object.keys(item).length > 0),
    transformRules: listObjects(source.transform_rules ?? source.transformRules),
    compilerPolicy: record(source.compiler_policy ?? source.compilerPolicy),
    checksum: str(source.checksum),
    immutable: true,
    createdAt: str(source.created_at ?? source.createdAt, now()),
  };
}

function mapSchema(value: unknown): PromptSchema {
  const source = record(value);
  const nested = record(source.prompt_schema ?? source.promptSchema ?? source.schema);
  const merged = Object.keys(nested).length ? { ...nested, latest_revision: source.latest_revision ?? source.latestRevision, revisions: source.revisions } : source;
  const schemaId = str(merged.prompt_schema_id ?? merged.promptSchemaId ?? merged.schema_id ?? merged.schemaId ?? merged.id, "vps_unavailable");
  const latestRaw = merged.latest_revision ?? merged.latestRevision ?? merged.revision ?? (merged.prompt_schema_revision_id ?? merged.promptSchemaRevisionId ?? merged.schema_revision_id ?? merged.schemaRevisionId ? merged : undefined);
  const latestRevision = latestRaw ? mapSchemaRevision(latestRaw, schemaId) : undefined;
  const revisions = arr(merged.revisions ?? merged.revision_history ?? merged.revisionHistory).map((item) => mapSchemaRevision(item, schemaId));
  return {
    promptSchemaId: schemaId,
    label: str(merged.label ?? merged.name, "Prompt Schema"),
    status: merged.status === "archived" ? "archived" : "active",
    latestRevisionId: str(merged.latest_revision_id ?? merged.latestRevisionId ?? merged.prompt_schema_revision_id ?? merged.promptSchemaRevisionId ?? merged.schema_revision_id ?? merged.schemaRevisionId ?? record(latestRaw).prompt_schema_revision_id, "vpsr_unavailable"),
    latestRevision,
    revisions: latestRevision && !revisions.some((item) => item.promptSchemaRevisionId === latestRevision.promptSchemaRevisionId) ? [...revisions, latestRevision] : revisions,
    createdAt: str(merged.created_at ?? merged.createdAt, now()),
    updatedAt: str(merged.updated_at ?? merged.updatedAt ?? merged.created_at ?? merged.createdAt, now()),
  };
}

function scalar(value: unknown): string | number | boolean | undefined {
  return typeof value === "string" || typeof value === "number" && Number.isFinite(value) || typeof value === "boolean" ? value : undefined;
}

function mapSemanticInput(value: unknown): ImageGenerationSemanticInput {
  const source = record(value);
  const settingsSource = record(source.generation_settings ?? source.generationSettings);
  const generationSettings = Object.fromEntries(Object.entries(settingsSource).map(([key, item]) => [key, scalar(item)]).filter((entry): entry is [string, string | number | boolean] => entry[1] !== undefined));
  const promptFragments = arr(source.prompt_fragments ?? source.promptFragments).map((item) => {
    const fragment = record(item);
    const componentId = str(fragment.component_id ?? fragment.componentId);
    const componentRevisionId = str(fragment.component_revision_id ?? fragment.componentRevisionId);
    if (!componentId || !componentRevisionId) return undefined;
    return {
      componentId,
      componentRevisionId,
      ...(str(fragment.label) ? { label: str(fragment.label) } : {}),
      ...(str(fragment.namespace_path ?? fragment.namespacePath) ? { namespacePath: str(fragment.namespace_path ?? fragment.namespacePath) } : {}),
    };
  }).filter((item): item is NonNullable<typeof item> => Boolean(item));
  const presetIds = listStrings(source.preset_ids ?? source.presetIds);
  const input: ImageGenerationSemanticInput = {
    prompt: str(source.prompt ?? source.positive_prompt ?? source.positivePrompt),
    materialBindings: arr(source.material_bindings ?? source.materialBindings).map((item) => { const binding = record(item); return { handle: str(binding.handle), component_id: str(binding.component_id), component_revision_id: str(binding.component_revision_id), checksum: str(binding.checksum) }; }),
    negativePrompt: source.negative_prompt !== undefined || source.negativePrompt !== undefined ? str(source.negative_prompt ?? source.negativePrompt) : undefined,
    seed: typeof source.seed === "number" ? Math.max(0, Math.floor(source.seed)) : undefined,
    inputAssetIds: listStrings(source.input_asset_ids ?? source.inputAssetIds),
    imageSemantics: mapImageSemantics(source.image_semantics ?? source.imageSemantics),
    attachmentRoles: record(source.attachment_roles ?? source.attachmentRoles) as Record<string, string>,
    imageModelSelectionId: str(source.image_model_selection_id ?? source.imageModelSelectionId) || undefined,
    generationSettings: Object.keys(generationSettings).length ? generationSettings : undefined,
    aspectRatio: str(source.aspect_ratio ?? source.aspectRatio) || undefined,
    sizePresetId: str(source.size_preset_id ?? source.sizePresetId) || undefined,
    width: typeof source.width === "number" ? source.width : undefined,
    height: typeof source.height === "number" ? source.height : undefined,
    acceptMeteredGeneration: typeof source.accept_metered_generation === "boolean" ? source.accept_metered_generation : typeof source.acceptMeteredGeneration === "boolean" ? source.acceptMeteredGeneration : undefined,
    ...(promptFragments.length ? { promptFragments } : {}),
    ...(presetIds.length ? { presetIds } : {}),
  };
  const ownership = record(source.creation_artifact_pin ?? source.creationArtifactPin);
  const artifactId = str(ownership.artifact_id ?? ownership.artifactId);
  const revisionId = str(ownership.revision_id ?? ownership.revisionId);
  const revisionChecksum = str(ownership.revision_checksum ?? ownership.revisionChecksum);
  if (artifactId && revisionId && revisionChecksum) input.creationArtifactPin = { artifactId, revisionId, revisionChecksum };
  return input;
}

function mapMember(value: unknown): PromptProgramMemberView {
  const source = record(value);
  return {
    stageId: str(source.stage_id ?? source.stageId),
    roleId: str(source.role_id ?? source.roleId ?? source.role),
    slotIndex: optionalIndex(source),
    componentId: str(source.component_id ?? source.componentId),
    componentRevisionId: str(source.component_revision_id ?? source.componentRevisionId),
    componentChecksum: str(source.component_checksum ?? source.componentChecksum) || undefined,
    namespacePath: str(source.namespace_path ?? source.namespacePath),
    label: str(source.label ?? source.label_snapshot ?? source.labelSnapshot, "Component"),
    mode: source.mode === "fixed" ? "fixed" : "random",
    score: record(source.score ?? source.score_json),
  };
}

function mapCombination(value: unknown, ordinalFallback = 0): PromptProgramCombination {
  const source = record(value);
  const compiledPlan = record(source.compiled_plan_json ?? source.compiledPlanJson ?? source.compiled_plan ?? source.compiledPlan);
  const merged = { ...compiledPlan, ...source };
  const structured = mapStructured(source.structured ?? source.prompt_structure ?? source.promptStructure ?? source.structured_prompt ?? source.structuredPrompt ?? compiledPlan.structured ?? compiledPlan.prompt_structure ?? compiledPlan.promptStructure ?? compiledPlan.structured_prompt ?? compiledPlan.structuredPrompt);
  const rawPose = record(source.pose ?? source.pose_projection ?? source.poseProjection ?? compiledPlan.pose ?? compiledPlan.pose_projection ?? compiledPlan.poseProjection);
  const poseFrames = arr(source.pose_frames ?? source.poseFrames ?? rawPose.frames);
  const poseFrameCount = finite(source.pose_frame_count ?? source.poseFrameCount ?? source.frame_count ?? source.frameCount ?? rawPose.frame_count ?? rawPose.frameCount)
    ?? (poseFrames.length ? poseFrames.length : undefined);
  const rawExecution = source.execution ?? source.execution_projection ?? source.executionProjection ?? source.execution_status ?? source.executionStatus ?? compiledPlan.execution ?? compiledPlan.execution_projection ?? compiledPlan.executionProjection
    ?? (source.execution_strategy !== undefined || source.executionStrategy !== undefined || source.capability_status !== undefined || source.capabilityStatus !== undefined || source.capability_id !== undefined || source.capabilityId !== undefined ? source : undefined);
  const rawProjection = source.sequence_projection ?? source.sequenceProjection ?? source.multi_frame_projection ?? source.multiFrameProjection ?? source.pose_sequence_projection ?? source.poseSequenceProjection ?? compiledPlan.sequence_projection ?? compiledPlan.sequenceProjection
    ?? (source.sequence_projection_available !== undefined || source.sequenceProjectionAvailable !== undefined || source.multi_frame_projection_available !== undefined || source.multiFrameProjectionAvailable !== undefined ? {
      available: source.sequence_projection_available ?? source.sequenceProjectionAvailable ?? source.multi_frame_projection_available ?? source.multiFrameProjectionAvailable,
      reason: source.sequence_projection_reason ?? source.sequenceProjectionReason,
      issues: source.sequence_projection_issues ?? source.sequenceProjectionIssues,
    } : undefined);
  const rawPlacements = arr(source.placements ?? compiledPlan.placements);
  const placements = rawPlacements.map(mapPlacement);
  const sections = structured?.slots ?? [];
  const normalizedSlots: PromptStructuredSectionView[] = sections.length
    ? sections
    : arr(merged.slot_prompts ?? merged.slotPrompts).map((_, index) => ({ scope: "slot", slotIndex: index, positiveAtoms: [], negativeAtoms: [] }));
  const structuredWithPlacements = structured
    ? {
      ...structured,
      slots: structured.slots.map((section, index) => ({
        ...section,
        placement: section.placement ?? placements[index],
      })),
    }
    : undefined;
  return {
    combinationId: str(source.combination_id ?? source.combinationId ?? source.id, `vcom_unavailable_${ordinalFallback}`),
    ordinal: Math.max(0, Math.floor(num(source.ordinal, ordinalFallback))),
    partySize: Math.max(1, Math.floor(num(source.party_size ?? source.partySize, 1))),
    poseFrameIndex: typeof source.pose_frame_index === "number" ? source.pose_frame_index : typeof source.poseFrameIndex === "number" ? source.poseFrameIndex : undefined,
    poseFrameId: str(source.pose_frame_id ?? source.poseFrameId ?? compiledPlan.pose_frame_id ?? compiledPlan.poseFrameId) || undefined,
    poseFrameChecksum: str(source.pose_frame_checksum ?? source.poseFrameChecksum ?? compiledPlan.pose_frame_checksum ?? compiledPlan.poseFrameChecksum) || undefined,
    poseFrameCount,
    structured: structuredWithPlacements,
    promptProfileId: str(record(compiledPlan.common_execution).prompt_profile_id ?? source.prompt_profile_id) || undefined,
    promptProfileVersion: str(record(compiledPlan.common_execution).prompt_profile_version ?? source.prompt_profile_version) || undefined,
    rendererTarget: str(source.renderer_target ?? source.rendererTarget ?? compiledPlan.renderer_target ?? compiledPlan.rendererTarget) || structured?.rendererTarget || undefined,
    rendererVersion: str(source.renderer_version ?? source.rendererVersion ?? compiledPlan.renderer_version ?? compiledPlan.rendererVersion) || structured?.rendererVersion || undefined,
    members: arr(source.members ?? source.member_views ?? source.memberViews).map(mapMember),
    basePositivePrompt: str(source.base_positive_prompt ?? source.basePositivePrompt ?? compiledPlan.base_positive_prompt ?? compiledPlan.basePositivePrompt) || undefined,
    baseNegativePrompt: str(source.base_negative_prompt ?? source.baseNegativePrompt ?? compiledPlan.base_negative_prompt ?? compiledPlan.baseNegativePrompt) || undefined,
    commonPrompt: str(source.common_prompt ?? source.commonPrompt ?? compiledPlan.common_prompt ?? compiledPlan.commonPrompt),
    slotPrompts: arr(source.slot_prompts ?? source.slotPrompts ?? compiledPlan.slot_prompts ?? compiledPlan.slotPrompts).map((item) => str(item)),
    commonNegativePrompt: str(source.common_negative_prompt ?? source.commonNegativePrompt ?? compiledPlan.common_negative_prompt ?? compiledPlan.commonNegativePrompt),
    slotNegativePrompts: arr(source.slot_negative_prompts ?? source.slotNegativePrompts ?? compiledPlan.slot_negative_prompts ?? compiledPlan.slotNegativePrompts).map((item) => str(item)),
    positivePrompt: str(source.positive_prompt ?? source.positivePrompt ?? source.flat_positive_prompt ?? source.flatPositivePrompt ?? compiledPlan.flat_positive_prompt ?? compiledPlan.flatPositivePrompt),
    negativePrompt: str(source.negative_prompt ?? source.negativePrompt ?? source.flat_negative_prompt ?? source.flatNegativePrompt ?? compiledPlan.flat_negative_prompt ?? compiledPlan.flatNegativePrompt),
    flatPositivePrompt: str(source.flat_positive_prompt ?? source.flatPositivePrompt ?? compiledPlan.flat_positive_prompt ?? compiledPlan.flatPositivePrompt) || undefined,
    flatNegativePrompt: str(source.flat_negative_prompt ?? source.flatNegativePrompt ?? compiledPlan.flat_negative_prompt ?? compiledPlan.flatNegativePrompt) || undefined,
    placements: placements.length || normalizedSlots.some((item) => Boolean(item.placement)) ? placements : undefined,
    execution: mapExecution(rawExecution),
    firedRules: arr(source.fired_rules ?? source.firedRules ?? source.fired_transform_rules ?? source.firedTransformRules ?? source.rule_traces ?? compiledPlan.fired_rules ?? compiledPlan.firedRules ?? compiledPlan.fired_transform_rules ?? compiledPlan.firedTransformRules).map(mapRule),
    backtrackingTraces: arr(source.backtracking_traces ?? source.backtrackingTraces ?? source.backtracking_trace ?? source.backtrackingTrace ?? source.backtracking ?? compiledPlan.backtracking_traces ?? compiledPlan.backtrackingTraces ?? compiledPlan.backtracking_trace ?? compiledPlan.backtrackingTrace).map(mapBacktracking),
    contributions: arr(source.contributions ?? compiledPlan.contributions).map(mapContribution),
    sequenceProjection: mapSequenceProjection(rawProjection, poseFrameCount),
    combinationChecksum: str(source.combination_checksum ?? source.combinationChecksum ?? compiledPlan.combination_checksum ?? compiledPlan.combinationChecksum) || undefined,
    compiledPlanChecksum: str(source.compiled_plan_checksum ?? source.compiledPlanChecksum ?? compiledPlan.plan_checksum ?? compiledPlan.planChecksum) || undefined,
    sampleSeed: Math.max(0, Math.floor(num(source.sample_seed ?? source.sampleSeed))),
    variableTraces: arr(source.variable_traces ?? source.variableTraces).map(record),
    referenceTraces: arr(source.reference_traces ?? source.referenceTraces).map(record),
    choiceTraces: arr(source.choice_traces ?? source.choiceTraces).map(record),
    ruleTraces: arr(source.rule_traces ?? source.ruleTraces).map(record),
    visibilityTraces: arr(source.visibility_traces ?? source.visibilityTraces).map(record),
    rejectionSummary: record(source.rejection_summary ?? source.rejectionSummary),
    score: record(source.score ?? source.score_json),
  };
}

function mapOverride(value: unknown): PromptStageOverride {
  const source = record(value);
  const mode = source.mode === "fixed" || source.mode === "off" ? source.mode : "random";
  return {
    stageId: str(source.stage_id ?? source.stageId),
    slotIndex: typeof source.slot_index === "number" ? source.slot_index : typeof source.slotIndex === "number" ? source.slotIndex : undefined,
    mode,
    fixedComponentRevisionId: str(source.fixed_component_revision_id ?? source.fixedComponentRevisionId) || undefined,
    namespacePrefix: str(source.namespace_prefix ?? source.namespacePrefix ?? arr(source.include_namespace_prefixes ?? source.includeNamespacePrefixes)[0]) || undefined,
  };
}

function mapPreview(value: unknown): PromptProgramPreview {
  const source = record(value);
  const programRaw = record(source.program);
  const schemaRaw = record(source.prompt_schema ?? source.promptSchema ?? source.schema);
  const program = { id: str(programRaw.id ?? programRaw.program_id ?? programRaw.programId ?? source.program_id ?? source.programId), revisionId: str(programRaw.revision_id ?? programRaw.revisionId ?? programRaw.program_revision_id ?? programRaw.programRevisionId ?? source.program_revision_id ?? source.programRevisionId ?? source.prompt_program_revision_id ?? source.promptProgramRevisionId), label: str(programRaw.label ?? source.program_label ?? source.programLabel, "Prompt Program"), checksum: str(programRaw.checksum ?? source.program_checksum ?? source.programChecksum) };
  const promptSchema = { id: str(schemaRaw.id ?? schemaRaw.prompt_schema_id ?? schemaRaw.promptSchemaId ?? schemaRaw.schema_id ?? schemaRaw.schemaId ?? source.prompt_schema_id ?? source.promptSchemaId ?? source.schema_id ?? source.schemaId), revisionId: str(schemaRaw.revision_id ?? schemaRaw.revisionId ?? schemaRaw.prompt_schema_revision_id ?? schemaRaw.promptSchemaRevisionId ?? source.prompt_schema_revision_id ?? source.promptSchemaRevisionId), label: str(schemaRaw.label ?? source.schema_label ?? source.schemaLabel, "Prompt Schema"), checksum: str(schemaRaw.checksum ?? source.prompt_schema_checksum ?? source.promptSchemaChecksum) };
  return {
    schemaVersion: str(source.schema_version ?? source.schemaVersion, "2.0"),
    previewId: str(source.preview_id ?? source.previewId ?? source.id, "vpre_unavailable"),
    parentPreviewId: str(source.parent_preview_id ?? source.parentPreviewId) || undefined,
    sourceCombinationId: str(source.source_combination_id ?? source.sourceCombinationId) || undefined,
    program,
    promptSchema,
    masterSeed: Math.max(0, Math.floor(num(source.master_seed ?? source.masterSeed))),
    sampleCount: Math.max(1, Math.floor(num(source.sample_count ?? source.sampleCount ?? source.requested_count ?? source.requestedCount, arr(source.combinations).length || 1))),
    imageRequest: mapSemanticInput(source.image_request ?? source.imageRequest ?? source.public_image_request ?? source.publicImageRequest ?? source.request_json ?? source.requestJson ?? source.request),
    stageOverrides: arr(source.stage_overrides ?? source.stageOverrides ?? record(source.request_json ?? source.requestJson).stage_overrides).map(mapOverride),
    combinations: arr(source.combinations).map((item, index) => mapCombination(item, index)),
    createdAt: str(source.created_at ?? source.createdAt, now()),
  };
}

function mapSummary(value: unknown): PromptProgramPreviewSummary {
  const source = record(value);
  return {
    previewId: str(source.preview_id ?? source.previewId ?? source.id, "vpre_unavailable"),
    programLabel: str(source.program_label ?? source.programLabel) || undefined,
    schemaLabel: str(source.schema_label ?? source.schemaLabel ?? source.prompt_schema_label ?? source.promptSchemaLabel) || undefined,
    masterSeed: typeof source.master_seed === "number" || typeof source.masterSeed === "number" ? Math.floor(num(source.master_seed ?? source.masterSeed)) : undefined,
    sampleCount: Math.max(1, Math.floor(num(source.sample_count ?? source.sampleCount ?? source.combination_count ?? source.combinationCount, 1))),
    combinationCount: source.combination_count !== undefined || source.combinationCount !== undefined ? Math.max(0, Math.floor(num(source.combination_count ?? source.combinationCount))) : undefined,
    createdAt: str(source.created_at ?? source.createdAt, now()),
  };
}

function mapSequenceProjectionResult(value: unknown): VariationSequenceProjectionResult {
  const source = record(value);
  const nested = record(source.sequence ?? source.projected_sequence ?? source.projectedSequence);
  const sequenceSource = Object.keys(nested).length ? nested : source;
  const sequenceId = str(source.sequence_id ?? source.sequenceId ?? nested.sequence_id ?? nested.sequenceId ?? nested.id ?? source.id, "seq_unavailable");
  const items = arr(sequenceSource.items ?? sequenceSource.scenes);
  const frameCount = Math.max(0, Math.floor(num(source.frame_count ?? source.frameCount ?? source.pose_frame_count ?? source.poseFrameCount ?? sequenceSource.frame_count ?? sequenceSource.frameCount, items.length)));
  const sequence = Object.keys(nested).length || Array.isArray(source.items) || Array.isArray(source.scenes) ? sequenceSource : undefined;
  return {
    sequenceId,
    frameCount,
    title: str(source.title ?? nested.title) || undefined,
    sequence,
    projectionId: str(source.projection_id ?? source.projectionId ?? source.idempotency_key ?? source.idempotencyKey) || undefined,
    replayed: source.replayed === true,
    provenance: Object.keys(record(source.provenance ?? source.variation_provenance ?? source.variationProvenance)).length
      ? record(source.provenance ?? source.variation_provenance ?? source.variationProvenance)
      : undefined,
  };
}

function snakeSemanticInput(input: ImageGenerationSemanticInput): JsonRecord {
  assertCurrentImageReference(input.generationSettings);
  const body: JsonRecord = { prompt: input.prompt, input_asset_ids: [...input.inputAssetIds] };
  if (input.materialBindings?.length) body.material_bindings = input.materialBindings.map(({ handle, component_id, component_revision_id, checksum }) => ({ handle, component_id, component_revision_id, checksum }));
  if (input.negativePrompt !== undefined) body.negative_prompt = input.negativePrompt;
  // Variation sample seeds remain server-owned, but Direct Compose may carry
  // an explicit user image seed through the saved semantic request. Undefined
  // values stay omitted so existing Variation requests keep their wire shape.
  if (input.seed !== undefined) body.seed = input.seed;
  if (input.attachmentRoles && Object.keys(input.attachmentRoles).length) body.attachment_roles = { ...input.attachmentRoles };
  if (input.imageModelSelectionId) body.image_model_selection_id = input.imageModelSelectionId;
  if (input.creationArtifactPin) {
    body.creation_artifact_pin = {
      artifact_id: input.creationArtifactPin.artifactId,
      revision_id: input.creationArtifactPin.revisionId,
      revision_checksum: input.creationArtifactPin.revisionChecksum,
    };
  }
  if (input.promptFragments?.length) {
    body.prompt_fragments = input.promptFragments.map((fragment) => ({
      component_id: fragment.componentId,
      component_revision_id: fragment.componentRevisionId,
      ...(fragment.label ? { label: fragment.label } : {}),
      ...(fragment.namespacePath ? { namespace_path: fragment.namespacePath } : {}),
    }));
  }
  if (input.presetIds?.length) body.preset_ids = [...input.presetIds];
  if (input.recommendationPresetRefs?.length) {
    body.recommendation_preset_refs = input.recommendationPresetRefs.map((reference) => ({
      preset_id: reference.presetId,
      ...(reference.presetRevision === undefined ? {} : { preset_revision: reference.presetRevision }),
      ...(reference.presetRevisionId ? { preset_revision_id: reference.presetRevisionId } : {}),
      ...(reference.presetChecksum ? { checksum: reference.presetChecksum } : {}),
    }));
  }
  if (input.recommendationSwitches) {
    const model = input.recommendationSwitches.model;
    const loras = input.recommendationSwitches.loras;
    body.recommendation_switches = {
      ...(model ? { model: {
        ...(typeof model.settingsEnabled === "boolean" ? { settings_enabled: model.settingsEnabled } : {}),
        ...(typeof model.promptEnabled === "boolean" ? { prompt_enabled: model.promptEnabled } : {}),
      } } : {}),
      ...(loras ? { loras: Object.fromEntries(Object.entries(loras).map(([resourceId, switches]) => [resourceId, {
        ...(typeof switches.settingsEnabled === "boolean" ? { settings_enabled: switches.settingsEnabled } : {}),
        ...(typeof switches.promptEnabled === "boolean" ? { prompt_enabled: switches.promptEnabled } : {}),
      }])) } : {}),
    };
  }
  if (input.generationSettings) {
    const forbidden = /^(?:provider|engine|family|model|executor|workflow|graph|raw_|credential|token|secret|checkpoint|ckpt|novelai_api_model)/i;
    body.generation_settings = Object.fromEntries(Object.entries(input.generationSettings).filter(([key, value]) => !forbidden.test(key) && !isImageReferenceProvenanceSetting(key) && scalar(value) !== undefined));
  }
  if (input.aspectRatio) body.aspect_ratio = input.aspectRatio;
  if (input.sizePresetId) body.size_preset_id = input.sizePresetId;
  if (input.width !== undefined) body.width = input.width;
  if (input.height !== undefined) body.height = input.height;
  if (input.acceptMeteredGeneration !== undefined) body.accept_metered_generation = input.acceptMeteredGeneration;
  const imageSemantics = snakeImageSemantics(input.imageSemantics);
  if (imageSemantics) body.image_semantics = imageSemantics;
  return body;
}

function snakeCompatibility(value: PromptCompatibility | Partial<PromptCompatibility> | undefined): JsonRecord {
  const source = value ?? {};
  return {
    provides: [...(source.provides ?? [])],
    requires_all: [...(source.requiresAll ?? [])],
    requires_any: [...(source.requiresAny ?? [])],
    excludes: [...(source.excludes ?? [])],
  };
}

function snakeSegment(value: PromptTemplateSegment): JsonRecord {
  return { segment_key: value.segmentKey, category: value.category, template_source: value.templateSource, weight: value.weight, ...(value.literalTag === true ? { literal_tag: true } : {}) };
}

function snakeRevision(input: PromptComponentRevisionInput): JsonRecord {
  const compatibility = snakeCompatibility(input.compatibility);
  if (input.providesLabels?.length) compatibility.provides = [...input.providesLabels];
  if (input.requiresAllLabels?.length) compatibility.requires_all = [...input.requiresAllLabels];
  if (input.requiresAnyLabels?.length) compatibility.requires_any = [...input.requiresAnyLabels];
  if (input.excludesLabels?.length) compatibility.excludes = [...input.excludesLabels];
  return {
    label: input.label,
    template_source: input.templateSource ?? "",
    default_category: input.defaultCategory,
    positive_segments: (input.positiveSegments ?? []).map(snakeSegment),
    negative_template_source: input.negativeTemplateSource ?? "",
    natural_text: input.naturalText ?? null,
    reference_assets: (input.referenceAssets ?? []).map((a) => ({ asset_id: a.assetId, checksum: a.checksum, role: a.role, label: a.label, note: a.note })),
    provenance: input.provenance ?? {},
    parameters: input.parameters ?? {},
    exports: input.exports ?? {},
    compatibility,
    metadata: input.definition ?? input.metadata ?? {},
    base_weight: input.baseWeight ?? 1,
    quality_score: input.qualityScore ?? 0.5,
  };
}

function errorFromResponse(status: number, body: unknown): StudioApiError {
  const source = record(body);
  const detailValue = source.detail ?? source.error;
  const detail = record(detailValue);
  const code = str(detail.code ?? source.code, "variation_program_request_error");
  const issues = arr(detail.issues ?? detail.capability_issues ?? detail.capabilityIssues ?? source.issues ?? source.capability_issues ?? source.capabilityIssues).map(mapIssue);
  const fallback = status === 401 ? "Authentication is required to use the Studio." : status === 403 ? "This Studio session does not have access to that resource." : status === 404 ? "The requested Prompt Program resource was not found." : status === 409 ? "The Prompt Program resource changed; reload before continuing." : status === 422 ? "The Prompt Program request could not be accepted." : "The Prompt Program request could not be completed.";
  const message = str(detail.message ?? source.message, typeof detailValue === "string" ? detailValue : issues.map((item) => item.message).filter(Boolean).join("; ") || fallback);
  const error = new StudioApiError(status, code as never, message, bool(detail.retryable ?? source.retryable), str(detail.request_id ?? source.request_id) || undefined);
  Object.defineProperty(error, "variationCode", { value: code, enumerable: true });
  const action = str(detail.action ?? source.action);
  if (action) Object.defineProperty(error, "action", { value: action, enumerable: true });
  if (issues.length) Object.defineProperty(error, "issues", { value: issues, enumerable: true });
  return error;
}

let operationCounter = 0;
const operationKey = (prefix: string) => `${prefix}-${Date.now()}-${(operationCounter += 1).toString(36)}`;

function arrayPayload(value: unknown): unknown[] {
  const source = record(value);
  return arr(source.items ?? source.results ?? value);
}

/** Authenticated HTTP adapter. No browser supplied lineage or provider data is accepted. */
function mapWildcardExpansion(raw: Record<string, unknown>): WildcardExpandResult {
  return {
    items: arr(raw.items).map((item) => { const value = record(item); return { ordinal: typeof value.ordinal === "number" ? value.ordinal : 0, prompt: str(value.prompt), references: arr(value.references).map((entry) => str(entry)) }; }),
    sequentialTotal: typeof raw.sequential_total === "number" ? raw.sequential_total : null,
    hasSequential: raw.has_sequential === true,
    truncated: raw.truncated === true,
  };
}

/** Browser-side expansion used only by the fake client (simulation/tests):
 * `{a|b}` random, `{@a|b}` sequential mixed-radix, `__path__` fragments. */
export function fakeExpandTemplate(template: string, fragments: Record<string, string>, input: Omit<WildcardExpandInput, "templateSource">): WildcardExpandResult {
  const render = (source: string, ordinal: number, state: { radix: number; seed: number; seqNext: boolean }): string => {
    let out = "";
    for (let index = 0; index < source.length; index += 1) {
      const char = source[index];
      if (char === "_" && source[index + 1] === "_") {
        const end = source.indexOf("__", index + 2);
        if (end > index + 2) {
          let path = source.slice(index + 2, end);
          const sequential = path.startsWith("@");
          if (sequential) path = path.slice(1);
          const fragment = fragments[path.toLowerCase()];
          if (fragment === undefined) throw new Error(`unknown prompt reference: ${path}`);
          state.seqNext = sequential;
          out += render(fragment, ordinal, state);
          state.seqNext = false;
          index = end + 1;
          continue;
        }
      }
      if (char === "{") {
        let depth = 1; let end = index + 1;
        while (end < source.length && depth) { if (source[end] === "{") depth += 1; else if (source[end] === "}") depth -= 1; end += 1; }
        let body = source.slice(index + 1, end - 1);
        const sequential = body.startsWith("@") || state.seqNext;
        state.seqNext = false;
        if (body.startsWith("@")) body = body.slice(1);
        const options: string[] = []; let level = 0; let start = 0;
        for (let cursor = 0; cursor < body.length; cursor += 1) { if (body[cursor] === "{") level += 1; else if (body[cursor] === "}") level -= 1; else if (body[cursor] === "|" && level === 0) { options.push(body.slice(start, cursor)); start = cursor + 1; } }
        options.push(body.slice(start));
        let choice: number;
        if (sequential) { choice = Math.floor(ordinal / state.radix) % options.length; state.radix *= options.length; }
        else { state.seed = (state.seed * 1103515245 + 12345) % 2147483648; choice = state.seed % options.length; }
        out += render(options[choice].replace(/^\d+(?:\.\d+)?::/, ""), ordinal, state);
        index = end - 1;
        continue;
      }
      out += char;
    }
    return out;
  };
  const count = Math.max(1, Math.min(100, input.count));
  const offset = input.offset ?? 0;
  const probe = { radix: 1, seed: input.masterSeed ?? 0, seqNext: false };
  render(template, offset, probe);
  const total = input.mode === "sequential" ? probe.radix : null;
  const items: WildcardExpansionItem[] = [];
  for (let step = 0; step < count; step += 1) {
    const ordinal = offset + step;
    if (total !== null && ordinal >= total) break;
    items.push({ ordinal, prompt: render(template, ordinal, { radix: 1, seed: (input.masterSeed ?? 0) + ordinal * 7919, seqNext: false }).replace(/\s+/g, " ").trim(), references: [] });
  }
  return { items, sequentialTotal: total, hasSequential: Boolean(total && total > 1), truncated: total !== null && offset + count < total };
}

export function createHttpVariationProgramApiClient(options: VariationProgramApiClientOptions = {}): VariationProgramApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    ["x-role", "x-scope", "scope", "x-scope-context", "x-tenant-id", "x-principal-id", "x-session-id", "x-workspace-id", "x-project-id"].forEach((name) => headers.delete(name));
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let envelope: unknown;
      try { envelope = await response.json(); } catch { envelope = undefined; }
      throw errorFromResponse(response.status, envelope);
    }
    return await response.json() as T;
  }
  const list = async <T,>(path: string, mapper: (value: unknown) => T): Promise<T[]> => {
    const mapped: T[] = [];
    for (const item of arrayPayload(await request<unknown>(path))) {
      try {
        mapped.push(mapper(item));
      } catch {
        continue;
      }
    }
    return mapped;
  };
  return {
    async suggestMaterialTitle(input) { let result = record(await request<unknown>("/api/v1/materials/suggest-title", { method: "POST", body: JSON.stringify({ material_category: input.category, tags: input.tags, caption: input.caption || null, provider_id: input.providerId, model_id: input.modelId, consent: { approved: input.approved, external_egress: input.externalEgress, max_cost_micros: input.maxCostMicros } }) })); for (let i = 0; result.job_id && !result.candidates && i < 60; i++) { await new Promise((resolve) => setTimeout(resolve, 1000)); result = record(await request<unknown>(`/api/v1/materials/suggest-title/${encodeURIComponent(str(result.job_id))}`)); } if (!result.candidates) throw new Error("タイトル生成が完了しませんでした。"); return arr(result.candidates).map((candidate) => { const row = record(candidate); return { title: str(row.title), handle: str(row.handle) }; }); },
    async searchMentions(query) { return list(`/api/v1/variation-components/mentions?q=${encodeURIComponent(query)}`, (value) => { const a = record(value); return { componentId: str(a.component_id), latestRevisionId: str(a.latest_revision_id), checksum: str(a.checksum), handle: str(a.handle), label: str(a.label), materialCategory: (str(a.material_category) || null) as import("./variationProgramTypes").MaterialCategory | null, primaryAssetId: str(a.primary_asset_id) || null }; }); },
    async promptFromVideoComponents(input) { return request("/api/v1/video/prompt-from-components", { method: "POST", body: JSON.stringify(input) }); },
    async getProjectSettings() { const row = await request<{ prompt_profile_rules_enabled: boolean }>("/api/v1/project/settings"); return { promptProfileRulesEnabled: row.prompt_profile_rules_enabled }; },
    async putProjectSettings(enabled) { const row = await request<{ prompt_profile_rules_enabled: boolean }>("/api/v1/project/settings", { method: "PUT", body: JSON.stringify({ prompt_profile_rules_enabled: enabled }) }); return { promptProfileRulesEnabled: row.prompt_profile_rules_enabled }; },
    styleComparisons: createStyleComparisonClient(request, options),
    async listComponents(query = {}) {
      const params = new URLSearchParams();
      if (query.componentKind) params.set("component_kind", query.componentKind);
      if (query.roleId) params.set("role_id", query.roleId);
      if (query.status) params.set("status", query.status);
      if (query.namespacePrefix) params.set("namespace_prefix", query.namespacePrefix);
      if (query.includeRevisions) params.set("include_revisions", "true");
      return list(`/api/v1/variation-components${params.size ? `?${params.toString()}` : ""}`, mapComponent);
    },
    async listComponentCatalog() { return list("/api/v1/variation-components/catalog", mapComponentCatalog); },
    async getComponent(componentId) { return mapComponent(await request<unknown>(`/api/v1/variation-components/${encodeURIComponent(componentId)}`)); },
    async createComponent(input) {
      const body = { material_category: input.materialCategory, handle: input.handle, aliases: input.aliases, component_kind: input.componentKind, role_id: input.roleId, collection_key: input.collectionKey, namespace_path: input.namespacePath, ...snakeRevision(input), idempotency_key: input.idempotencyKey ?? operationKey("variation-component") };
      return mapComponent(await request<unknown>("/api/v1/variation-components", { method: "POST", body: JSON.stringify(cleanRecord(body)) }));
    },
    async patchComponent(componentId, input) { return mapComponent(await request<unknown>(`/api/v1/variation-components/${encodeURIComponent(componentId)}`, { method: "PATCH", body: JSON.stringify({ material_category: input.materialCategory, handle: input.handle, aliases: input.aliases }) })); },
    async bulkCreateComponents(input: PromptComponentBulkCreateInput) {
      const body = {
        components: input.components.map((item) => cleanRecord({
          component_kind: item.componentKind,
          role_id: item.roleId,
          namespace_path: item.namespacePath,
          ...snakeRevision(item),
        })),
        idempotency_key: input.idempotencyKey ?? operationKey("variation-component-bulk"),
      };
      return arrayPayload(await request<unknown>("/api/v1/variation-components/bulk", { method: "POST", body: JSON.stringify(body) })).map(mapComponent);
    },
    async createComponentRevision(componentId, input) {
      const body = { ...snakeRevision(input), expected_latest_revision_id: input.expectedLatestRevisionId, idempotency_key: input.idempotencyKey ?? operationKey("variation-component-revision") };
      return mapComponent(await request<unknown>(`/api/v1/variation-components/${encodeURIComponent(componentId)}/revisions`, { method: "POST", body: JSON.stringify(cleanRecord(body)) }));
    },
    async archiveComponent(componentId, expectedLatestRevisionId) { return mapComponent(await request<unknown>(`/api/v1/variation-components/${encodeURIComponent(componentId)}/archive`, { method: "POST", body: JSON.stringify(cleanRecord({ expected_latest_revision_id: expectedLatestRevisionId }) ) })); },
    async restoreComponent(componentId, expectedLatestRevisionId) { return mapComponent(await request<unknown>(`/api/v1/variation-components/${encodeURIComponent(componentId)}/restore`, { method: "POST", body: JSON.stringify(cleanRecord({ expected_latest_revision_id: expectedLatestRevisionId }) ) })); },
    async validateTemplate(source, options = {}) {
      const raw = await request<unknown>("/api/v1/variation-components/validate-template", { method: "POST", body: JSON.stringify(cleanRecord({ template_source: source, component_kind: options.componentKind, role_id: options.roleId, default_category: options.defaultCategory })) });
      const value = record(raw);
      const mapIssue = (item: unknown): PromptTemplateIssue => { const issue = record(item); return { code: str(issue.code, "template_error"), message: str(issue.message, "Template is invalid."), line: typeof issue.line === "number" ? issue.line : undefined, column: typeof issue.column === "number" ? issue.column : undefined, excerpt: str(issue.excerpt) || undefined }; };
      return { valid: value.valid === true, astSummary: mapAstSummary(value.ast_summary ?? value.astSummary), errors: arr(value.errors).map(mapIssue), warnings: arr(value.warnings).map(mapIssue), normalizedSource: str(value.normalized_source ?? value.normalizedSource) || undefined };
    },
    async parseWildcards(input) {
      const raw = record(await request<unknown>("/api/v1/variation-components/wildcards/parse", { method: "POST", body: JSON.stringify({ format: input.format, namespace_path: input.namespacePath, content: input.content }) }));
      return { items: arr(raw.items).map((item) => { const value = record(item); return { namespacePath: str(value.namespace_path), label: str(value.label), templateSource: str(value.template_source), optionCount: typeof value.option_count === "number" ? value.option_count : 0 }; }), errors: arr(raw.errors).map((item) => str(item)) };
    },
    async expandTemplate(input) {
      const raw = record(await request<unknown>("/api/v1/variation-components/expand", { method: "POST", body: JSON.stringify({ template_source: input.templateSource, mode: input.mode, count: Math.max(1, Math.min(100, Math.floor(input.count))), master_seed: Math.max(0, Math.floor(input.masterSeed ?? 0)), offset: Math.max(0, Math.floor(input.offset ?? 0)) }) }));
      return mapWildcardExpansion(raw);
    },
    async listPrograms() { return list("/api/v1/variation-programs?include_revisions=true", mapProgram); },
    async getProgram(programId) { return mapProgram(await request<unknown>(`/api/v1/variation-programs/${encodeURIComponent(programId)}`)); },
    async listPromptSchemas() { return list("/api/v1/variation-prompt-schemas?include_revisions=true", mapSchema); },
    async getPromptSchema(promptSchemaId) { return mapSchema(await request<unknown>(`/api/v1/variation-prompt-schemas/${encodeURIComponent(promptSchemaId)}`)); },
    async listPromptBundles() { return list("/api/v1/variation-prompt-bundles", mapPromptBundle); },
    async listSceneSets() { return list("/api/v1/variation-scene-sets", mapSceneSet); },
    async listPreviews(limit = 20) { return list(`/api/v1/variation-program-previews?limit=${Math.max(1, Math.min(100, Math.floor(limit)))}`, mapSummary); },
    async getPreview(previewId) { return mapPreview(await request<unknown>(`/api/v1/variation-program-previews/${encodeURIComponent(previewId)}`)); },
    async createPreview(input) {
      const body = { schema_version: "2.0", image_request: snakeSemanticInput(input.imageRequest), program_revision_id: input.programRevisionId, prompt_schema_revision_id: input.promptSchemaRevisionId, sample_count: Math.max(1, Math.min(64, Math.floor(input.sampleCount))), ...(input.masterSeed === undefined ? {} : { master_seed: Math.max(0, Math.floor(input.masterSeed))}), ...((input.requestedPartySize ?? (input.partySize === "auto" ? undefined : input.partySize)) === undefined ? {} : { requested_party_size: input.requestedPartySize ?? input.partySize }), ...(input.contextLabels?.length ? { context_labels: [...input.contextLabels] } : {}), ...(input.scoring ? { scoring: { ...input.scoring } } : {}), stage_overrides: input.stageOverrides.map((item) => ({ stage_id: item.stageId, ...(item.slotIndex === undefined ? {} : { slot_index: item.slotIndex }), mode: item.mode, ...(item.fixedComponentRevisionId ? { fixed_component_revision_id: item.fixedComponentRevisionId } : {}), ...((item.namespacePrefixes?.length ?? 0) > 0 ? { include_namespace_prefixes: [...item.namespacePrefixes!] } : item.namespacePrefix ? { include_namespace_prefixes: [item.namespacePrefix] } : {}) })), idempotency_key: input.idempotencyKey };
      return mapPreview(await request<unknown>("/api/v1/variation-program-previews", { method: "POST", body: JSON.stringify(body) }));
    },
    async rerollPreview(previewId, input) {
      const lockList = input.lockedStages ?? input.locks;
      const body = { source_combination_id: input.sourceCombinationId, locks: lockList.map((item) => ({ stage_id: item.stageId, ...(item.slotIndex === undefined ? {} : { slot_index: item.slotIndex }) })), sample_count: Math.max(1, Math.min(64, Math.floor(input.sampleCount))), ...(input.masterSeed === undefined ? {} : { master_seed: Math.max(0, Math.floor(input.masterSeed))}), idempotency_key: input.idempotencyKey };
      return mapPreview(await request<unknown>(`/api/v1/variation-program-previews/${encodeURIComponent(previewId)}/reroll`, { method: "POST", body: JSON.stringify(body) }));
    },
    async submitPreview(previewId, input) {
      const raw = record(await request<unknown>(`/api/v1/variation-program-previews/${encodeURIComponent(previewId)}/submit`, { method: "POST", body: JSON.stringify({ combination_ids: [...input.combinationIds], idempotency_key: input.idempotencyKey }) }));
      const items: PromptProgramSubmitItem[] = arr(raw.items ?? raw.runs).map((entry) => { const source = record(entry); const job = normalizeImageGenerationJob(record(source.job ?? source.response ?? source)); return { combinationId: str(source.combination_id ?? source.combinationId), runId: str(source.run_id ?? source.runId) || undefined, job, replayed: bool(source.replayed) }; });
      return { previewId: str(raw.preview_id ?? raw.previewId, previewId), items };
    },
    async projectSequence(previewId, input) {
      const raw = await request<unknown>(`/api/v1/variation-program-previews/${encodeURIComponent(previewId)}/project-sequence`, {
        method: "POST",
        body: JSON.stringify({
          combination_id: input.combinationId,
          ...(input.title ? { title: input.title } : {}),
          operation_idempotency_key: input.operationIdempotencyKey,
        }),
      });
      return mapSequenceProjectionResult(raw);
    },
  };
}

function clone<T>(value: T): T { return JSON.parse(JSON.stringify(value)) as T; }
function hash(value: string): number { let result = 2166136261; for (let index = 0; index < value.length; index += 1) result = Math.imul(result ^ value.charCodeAt(index), 16777619); return result >>> 0; }
function fakeRevision(componentId: string, revision: number, input: PromptComponentRevisionInput, componentKind: PromptComponentKind, roleId?: string): PromptComponentRevision {
  return {
    componentRevisionId: `vpcr_fake_${componentId}_${revision}`,
    componentId,
    revision,
    label: input.label.trim(),
    templateSource: input.templateSource?.trim() ?? "",
    defaultCategory: input.defaultCategory,
    positiveSegments: (input.positiveSegments ?? []).map((item) => ({ ...item })),
    negativeTemplateSource: input.negativeTemplateSource?.trim() ?? "",
    naturalText: input.naturalText?.trim() || null,
    referenceAssets: clone(input.referenceAssets ?? []),
    provenance: clone(input.provenance ?? {}),
    parameters: { ...(input.parameters ?? {}) },
    exports: { ...(input.exports ?? {}) },
    compatibility: { provides: [...(input.compatibility?.provides ?? (roleId ? [`role:${roleId}`] : []))], requiresAll: [...(input.compatibility?.requiresAll ?? [])], requiresAny: [...(input.compatibility?.requiresAny ?? [])], excludes: [...(input.compatibility?.excludes ?? [])] },
    metadata: { ...(input.metadata ?? {}), componentKind },
    baseWeight: input.baseWeight ?? 1,
    qualityScore: input.qualityScore ?? 0.5,
    checksum: `fake-vpcr-${componentId}-${revision}`,
    immutable: true,
    createdAt: now(),
    astSummary: { nodeCount: 1, references: [], variables: [], parameters: Object.keys(input.parameters ?? {}) },
  };
}

const defaultStages = (): PromptProgramStage[] => BUILT_IN_SCENE_ROLES.map((role) => ({ stageId: role, roleId: role, label: role[0].toUpperCase() + role.slice(1), required: role !== "camera" && role !== "lighting", repeat: role === "character" || role === "outfit" || role === "expression" ? "slot" : "once", defaultMode: role === "camera" || role === "lighting" ? "off" : "random", optional: role === "camera" || role === "lighting" }));

function fakeProgram(): PromptProgram {
  const revision: PromptProgramRevision = { programRevisionId: "vpgr_fake_scene_1", programId: "vpg_fake_scene", revision: 1, label: "Pose-first Character Scene", kind: "character_scene", stages: defaultStages(), checksum: "fake-vpgr-scene", immutable: true, createdAt: now() };
  return { programId: revision.programId, label: revision.label, status: "active", latestRevisionId: revision.programRevisionId, latestRevision: revision, revisions: [revision], createdAt: now(), updatedAt: now() };
}
function fakeDirectProgram(): PromptProgram {
  const directStages: PromptProgramStage[] = [
    { stageId: "pose", roleId: "pose", label: "Pose", kind: "select_optional", required: false, optional: true, defaultMode: "off", renderOrder: 100 },
    ...(["character", "outfit", "expression"] as const).map((role) => ({ stageId: role, roleId: role, label: role[0].toUpperCase() + role.slice(1), kind: "for_each_slot_select_one", slotCountSourceStageId: "$requested_party_size", repeat: "slot", required: false, optional: true, defaultMode: "off", renderOrder: role === "character" ? 200 : role === "outfit" ? 300 : 400 } satisfies PromptProgramStage)),
    ...(["situation", "composition", "background", "camera", "lighting"] as const).map((role, index) => ({ stageId: role, roleId: role, label: role[0].toUpperCase() + role.slice(1), kind: "select_optional", required: false, optional: true, defaultMode: "off", renderOrder: 500 + index * 100 } satisfies PromptProgramStage)),
  ];
  const revision: PromptProgramRevision = { programRevisionId: "vpgr_fake_direct_1", programId: "vpg_fake_direct", revision: 1, label: "Direct Compose", kind: "direct_compose", programKind: "direct_compose", requiredRoleIds: [], maxPartySize: 3, stages: directStages, checksum: "fake-vpgr-direct", immutable: true, createdAt: now() };
  return { programId: revision.programId, label: revision.label, status: "active", latestRevisionId: revision.programRevisionId, latestRevision: revision, revisions: [revision], createdAt: now(), updatedAt: now() };
}
function fakeSchema(): PromptSchema {
  const revision: PromptSchemaRevision = { promptSchemaRevisionId: "vpsr_fake_default_1", promptSchemaId: "vps_fake_default", revision: 1, label: "Default prompt categories", dialect: "workbench", categoryOrder: ["positive", "common", "slot", "negative"], reusableTags: [], transformRules: {}, compilerPolicy: {}, checksum: "fake-vpsr-default", immutable: true, createdAt: now() };
  return { promptSchemaId: revision.promptSchemaId, label: revision.label, status: "active", latestRevisionId: revision.promptSchemaRevisionId, latestRevision: revision, revisions: [revision], createdAt: now(), updatedAt: now() };
}

/** Deterministic in-memory adapter used by fake mode and component tests. */
export function createFakeVariationProgramApiClient(): VariationProgramApiClient {
  const components = new Map<string, PromptComponent>();
  const previews = new Map<string, PromptProgramPreview>();
  const program = fakeProgram();
  const directProgram = fakeDirectProgram();
  const schema = fakeSchema();
  let componentSeq = 1;
  let previewSeq = 1;
  let runSeq = 1;
  const componentBulkIdempotency = new Map<string, { fingerprint: string; result: PromptComponent[] }>();
  const seed = (roleId: string, path: string, label: string, prompt: string, metadata: PromptComponentMetadata = {}) => {
    const componentId = `vpc_fake_${roleId}_${componentSeq++}`;
    const revision = fakeRevision(componentId, 1, { label, templateSource: prompt, defaultCategory: "positive", metadata }, "selectable", roleId);
    components.set(componentId, { componentId, componentKind: "selectable", roleId, namespacePath: path, status: "active", latestRevisionId: revision.componentRevisionId, latestRevision: revision, revisions: [revision], createdAt: now(), updatedAt: now() });
  };
  seed("pose", "poses/portrait/one_person", "One person standing", "standing pose", { partySizes: [1], frameCount: 1 });
  seed("pose", "poses/portrait/two_person", "Two people standing", "two people standing", { partySizes: [2], frameCount: 1 });
  ( ["character", "outfit", "expression", "background"] as const).forEach((role) => seed(role, `${role}s/default`, `${role[0].toUpperCase()}${role.slice(1)} default`, `${role} variation`));
  seed("camera", "camera/default", "Portrait camera", "portrait camera");
  seed("lighting", "lighting/default", "Soft light", "soft light");
  seed("situation", "situations/changing-room-interruption", "Changing room interruption", "changing room interruption");
  seed("composition", "compositions/doorway-two-shot", "Doorway two-shot", "doorway two-shot");
  const makePreview = (input: PromptProgramPreviewInput, parent?: { previewId: string; sourceCombinationId: string; locks: PromptProgramPreviewInput["locks"] }): PromptProgramPreview => {
    const id = `vpre_fake_${String(previewSeq++).padStart(4, "0")}`;
    const count = Math.max(1, Math.min(64, Math.floor(input.sampleCount)));
    const masterSeed = input.masterSeed ?? hash(id);
    const party = input.requestedPartySize ?? (input.partySize === "auto" || input.partySize === undefined ? 1 : input.partySize);
    const selectedProgram = input.programRevisionId === directProgram.latestRevisionId ? directProgram : program;
    const isDirect = selectedProgram.latestRevision?.kind === "direct_compose";
    const byRole = (roleId: string, slotIndex?: number) => { const selectedOverride = input.stageOverrides.find((override) => override.stageId === roleId && (override.slotIndex === slotIndex || override.slotIndex === undefined)); const namespacePrefix = selectedOverride?.namespacePrefix ?? selectedOverride?.namespacePrefixes?.[0]; return Array.from(components.values()).filter((item) => item.roleId === roleId && item.status === "active" && (!namespacePrefix || item.namespacePath.startsWith(namespacePrefix))); };
    const sourceCombination = parent ? previews.get(parent.previewId)?.combinations.find((item) => item.combinationId === parent.sourceCombinationId) : undefined;
    const combinations: PromptProgramCombination[] = [];
    for (let index = 0; index < count; index += 1) {
      const members: PromptProgramMemberView[] = [];
      const choose = (roleId: string, stageId = roleId, slotIndex?: number) => {
        const override = input.stageOverrides.find((item) => item.stageId === stageId && item.slotIndex === slotIndex) ?? input.stageOverrides.find((item) => item.stageId === stageId && item.slotIndex === undefined);
        if (override?.mode === "off" || (isDirect && override?.mode !== "fixed")) return;
        const pool = byRole(roleId, slotIndex);
        const locked = sourceCombination && parent?.locks?.some((lock) => lock.stageId === stageId && lock.slotIndex === slotIndex) ? sourceCombination.members.find((member) => member.stageId === stageId && member.slotIndex === slotIndex) : undefined;
        const fixed = override?.mode === "fixed" && override.fixedComponentRevisionId ? pool.find((item) => item.latestRevisionId === override.fixedComponentRevisionId) : undefined;
        const lockedComponent = locked ? components.get(locked.componentId) : undefined;
        const chosen = lockedComponent ?? fixed ?? pool[hash(`${masterSeed}:${index}:${stageId}:${slotIndex ?? "common"}`) % Math.max(1, pool.length)];
        if (!chosen?.latestRevision) return;
         members.push({ stageId, roleId, slotIndex, componentId: chosen.componentId, componentRevisionId: chosen.latestRevisionId, componentChecksum: chosen.latestRevision.checksum, namespacePath: chosen.namespacePath, label: chosen.latestRevision.label, mode: locked || fixed ? "fixed" : "random", score: { quality: chosen.latestRevision.qualityScore, weight: chosen.latestRevision.baseWeight } });
       };
      choose("pose");
      for (let slot = 0; slot < party; slot += 1) { choose("character", "character", slot); choose("outfit", "outfit", slot); choose("expression", "expression", slot); }
      if (isDirect) { choose("situation"); choose("composition"); }
      choose("background"); choose("camera"); choose("lighting");
       const positive = [input.imageRequest.prompt, ...members.map((member) => components.get(member.componentId)?.latestRevision?.templateSource ?? "")].filter(Boolean).join(", ");
       const negative = input.imageRequest.negativePrompt ?? "";
       const poseMember = members.find((member) => member.roleId === "pose");
       const poseComponent = poseMember ? components.get(poseMember.componentId) : undefined;
       const poseFrameCount = poseComponent?.latestRevision?.metadata.frameCount ?? 1;
       const atomForMember = (member: PromptProgramMemberView, channel: "positive" | "negative"): PromptAtomView => {
         const revision = components.get(member.componentId)?.latestRevision;
         return {
           atomKey: `${member.componentRevisionId}:${channel}`,
           text: channel === "negative" ? (revision?.negativeTemplateSource ?? "") : (revision?.templateSource ?? ""),
           category: channel,
           weight: revision?.baseWeight ?? 1,
           channel,
           componentId: member.componentId,
           componentRevisionId: member.componentRevisionId,
           componentChecksum: member.componentChecksum,
           stageId: member.stageId,
           slotIndex: member.slotIndex,
           labels: [],
           suppressed: false,
         };
       };
       const commonMembers = members.filter((member) => member.slotIndex === undefined);
       const slotSections = Array.from({ length: party }, (_, slotIndex) => {
         const slotMembers = members.filter((member) => member.slotIndex === slotIndex);
         const placement = party === 1
           ? { x: 0.5, y: 0.5 }
           : { x: party === 2 ? (slotIndex === 0 ? 0.25 : 0.75) : (slotIndex + 0.5) / party, y: 0.5 };
         return {
           scope: "slot" as const,
           slotIndex,
           positiveAtoms: slotMembers.map((member) => atomForMember(member, "positive")).filter((atom) => atom.text),
           negativeAtoms: slotMembers.map((member) => atomForMember(member, "negative")).filter((atom) => atom.text),
           placement,
         };
       });
       const structured = {
         common: {
           scope: "common" as const,
           positiveAtoms: [
             ...(input.imageRequest.prompt ? [{ atomKey: "image-request:prompt", text: input.imageRequest.prompt, category: "manual", weight: 1, channel: "positive" as const, labels: [], suppressed: false }] : []),
             ...commonMembers.map((member) => atomForMember(member, "positive")).filter((atom) => atom.text),
           ],
           negativeAtoms: input.imageRequest.negativePrompt ? [{ atomKey: "image-request:negative", text: input.imageRequest.negativePrompt, category: "manual", weight: 1, channel: "negative" as const, labels: [], suppressed: false }] : [],
         },
         slots: slotSections,
         rendererTarget: "plain",
         rendererVersion: "typed-prompt-v1",
       };
       const slotNegativePrompts = slotSections.map((section) => section.negativeAtoms.map((atom) => atom.text).join(", "));
       combinations.push({ combinationId: `vcom_fake_${id}_${index + 1}`, ordinal: index, partySize: party, poseFrameIndex: 0, poseFrameCount, structured, rendererTarget: "plain", rendererVersion: "typed-prompt-v1", members, commonPrompt: positive, slotPrompts: Array.from({ length: party }, () => positive), commonNegativePrompt: negative, slotNegativePrompts, positivePrompt: positive, negativePrompt: negative, flatPositivePrompt: positive, flatNegativePrompt: negative, placements: slotSections.map((section) => section.placement), execution: { strategy: "server-selected", status: "ready", issues: [] }, firedRules: [], backtrackingTraces: [], contributions: [], sequenceProjection: { available: poseFrameCount > 1, issues: [] }, combinationChecksum: `fake-combination-${id}-${index + 1}`, compiledPlanChecksum: `fake-plan-${id}-${index + 1}`, sampleSeed: Math.max(0, Math.floor((masterSeed + index) % Number.MAX_SAFE_INTEGER)), variableTraces: [], referenceTraces: [], choiceTraces: [], ruleTraces: [], visibilityTraces: [], rejectionSummary: {}, score: {} });
    }
    return { schemaVersion: "2.0", previewId: id, ...(parent ? { parentPreviewId: parent.previewId, sourceCombinationId: parent.sourceCombinationId } : {}), program: { id: selectedProgram.programId, revisionId: selectedProgram.latestRevisionId, label: selectedProgram.label, checksum: selectedProgram.latestRevision?.checksum ?? "" }, promptSchema: { id: schema.promptSchemaId, revisionId: schema.latestRevisionId, label: schema.label, checksum: schema.latestRevision?.checksum ?? "" }, masterSeed, sampleCount: count, imageRequest: clone(input.imageRequest), stageOverrides: clone(input.stageOverrides), combinations, createdAt: now() };
  };
  return {
    async suggestMaterialTitle() { return []; },
    async searchMentions(query) { return Array.from(components.values()).filter((c) => c.handle && `${c.handle} ${c.latestRevision?.label ?? ""}`.toLowerCase().includes(query.toLowerCase())).map((c) => ({ componentId: c.componentId, latestRevisionId: c.latestRevisionId, checksum: c.latestRevision?.checksum ?? "", handle: c.handle!, label: c.latestRevision?.label ?? "", materialCategory: c.materialCategory ?? null, primaryAssetId: c.latestRevision?.referenceAssets?.[0]?.assetId ?? null })); },
    async listComponents(query = {}) { return clone(Array.from(components.values()).filter((item) => (!query.componentKind || item.componentKind === query.componentKind) && (!query.roleId || item.roleId === query.roleId) && (!query.status || item.status === query.status) && (!query.namespacePrefix || item.namespacePath.startsWith(query.namespacePrefix))).map((item) => query.includeRevisions ? item : { ...item, revisions: undefined })); },
    async listComponentCatalog() { return Array.from(components.values()).map((item) => mapComponentCatalog({ component_id: item.componentId, latest_revision_id: item.latestRevisionId, component_kind: item.componentKind, role_id: item.roleId, namespace_path: item.namespacePath, status: item.status, label: item.latestRevision?.label })); },
    async getComponent(componentId) { const item = components.get(componentId); if (!item) throw new StudioApiError(404, "not_found", "The requested Prompt Component was not found."); return clone(item); },
    async createComponent(input) { const componentId = `vpc_fake_custom_${componentSeq++}`; const revision = fakeRevision(componentId, 1, input, input.componentKind, input.roleId); const item: PromptComponent = { componentId, materialCategory: input.materialCategory, handle: input.handle, aliases: input.aliases, componentKind: input.componentKind, roleId: input.roleId, namespacePath: input.namespacePath, status: "active", latestRevisionId: revision.componentRevisionId, latestRevision: revision, revisions: [revision], createdAt: now(), updatedAt: now() }; components.set(componentId, item); return clone(item); },
    async bulkCreateComponents(input) {
      const key = input.idempotencyKey ?? operationKey("variation-component-bulk");
      const fingerprint = JSON.stringify(input.components);
      const prior = componentBulkIdempotency.get(key);
      if (prior) {
        if (prior.fingerprint !== fingerprint) throw new StudioApiError(409, "conflict", "The bulk Prompt Component request conflicts with an existing request.");
        return clone(prior.result);
      }
      const namespaces = input.components.map((item) => item.namespacePath);
      if (new Set(namespaces).size !== namespaces.length || namespaces.some((path) => Array.from(components.values()).some((item) => item.namespacePath === path))) {
        throw new StudioApiError(409, "conflict", "A Prompt Component namespace already exists.");
      }
      const before = new Map(components);
      const beforeSeq = componentSeq;
      try {
        const result: PromptComponent[] = [];
        for (const item of input.components) result.push(await this.createComponent(item));
        componentBulkIdempotency.set(key, { fingerprint, result: clone(result) });
        return clone(result);
      } catch (error) {
        components.clear();
        before.forEach((item, componentId) => components.set(componentId, item));
        componentSeq = beforeSeq;
        throw error;
      }
    },
    async patchComponent(componentId, input) { const item = components.get(componentId); if (!item) throw new StudioApiError(404, "not_found", "Component not found."); const next = { ...item, ...input }; components.set(componentId, next); return clone(next); },
    async createComponentRevision(componentId, input) { const item = components.get(componentId); if (!item) throw new StudioApiError(404, "not_found", "The requested Prompt Component was not found."); const revision = fakeRevision(componentId, (item.revisions?.length ?? 0) + 1, input, item.componentKind, item.roleId); const next = { ...item, latestRevisionId: revision.componentRevisionId, latestRevision: revision, revisions: [...(item.revisions ?? []), revision], updatedAt: now() }; components.set(componentId, next); return clone(next); },
    async archiveComponent(componentId) { const item = await this.getComponent(componentId); const next = { ...item, status: "archived" as const, updatedAt: now() }; components.set(componentId, next); return clone(next); },
    async restoreComponent(componentId) { const item = await this.getComponent(componentId); const next = { ...item, status: "active" as const, updatedAt: now() }; components.set(componentId, next); return clone(next); },
    async parseWildcards(input) {
      const namespace = input.namespacePath.trim().toLowerCase().replace(/[^a-z0-9_./-]+/g, "-").replace(/^\/+|\/+$/g, "");
      if (!namespace) throw new Error("wildcard namespace is required");
      const choice = (values: string[]) => values.length === 1 ? values[0] : `{${values.join("|")}}`;
      if (input.format === "txt") {
        const lines = input.content.split(/\r?\n/).map((line) => line.trim()).filter((line) => line && !line.startsWith("#"));
        if (!lines.length) throw new Error("wildcard has no options");
        return { items: [{ namespacePath: namespace, label: namespace.split("/").pop() ?? namespace, templateSource: choice(lines), optionCount: lines.length }], errors: [] };
      }
      if (input.format === "yaml") throw new Error("YAML parsing requires the server");
      const items: Array<{ namespacePath: string; label: string; templateSource: string; optionCount: number }> = [];
      const visit = (value: unknown, path: string[]) => {
        if (Array.isArray(value)) { const values = value.map(String); items.push({ namespacePath: path.join("/"), label: path[path.length - 1], templateSource: choice(values), optionCount: values.length }); return; }
        if (value && typeof value === "object") { Object.entries(value as Record<string, unknown>).forEach(([key, child]) => visit(child, [...path, key.toLowerCase()])); return; }
        items.push({ namespacePath: path.join("/"), label: path[path.length - 1], templateSource: String(value), optionCount: 1 });
      };
      visit(JSON.parse(input.content), namespace.split("/"));
      return { items, errors: [] };
    },
    async expandTemplate(input) {
      const fragments: Record<string, string> = {};
      for (const component of components.values()) if (component.componentKind === "fragment" && component.status === "active" && component.latestRevision) fragments[component.namespacePath.toLowerCase()] = component.latestRevision.templateSource;
      return fakeExpandTemplate(input.templateSource, fragments, input);
    },
    async validateTemplate(source) { const errors: PromptTemplateIssue[] = []; if (!source.trim()) errors.push({ code: "empty_template", message: "Template source is required.", line: 1, column: 1 }); if (/\{\{.*\}\}/s.test(source) || /\{%/.test(source)) errors.push({ code: "jinja_not_allowed", message: "Jinja expressions are not supported.", line: 1, column: 1 }); return { valid: errors.length === 0, errors, warnings: [], astSummary: errors.length ? undefined : { nodeCount: 1, references: [], variables: [], parameters: [] } }; },
    async listPrograms() { return clone([program, directProgram]); },
    async getProgram(programId) { const selected = programId === directProgram.programId ? directProgram : programId === program.programId ? program : undefined; if (!selected) throw new StudioApiError(404, "not_found", "The requested Prompt Program was not found."); return clone(selected); },
    async listPromptSchemas() { return clone([schema]); },
    async getPromptSchema(promptSchemaId) { if (promptSchemaId !== schema.promptSchemaId) throw new StudioApiError(404, "not_found", "The requested Prompt Schema was not found."); return clone(schema); },
    async listPromptBundles() { return []; },
    async listSceneSets() { return []; },
    async listPreviews(limit = 20) { return clone(Array.from(previews.values()).sort((left, right) => right.createdAt.localeCompare(left.createdAt)).slice(0, limit).map((item) => ({ previewId: item.previewId, programLabel: item.program.label, schemaLabel: item.promptSchema.label, masterSeed: item.masterSeed, sampleCount: item.sampleCount, combinationCount: item.combinations.length, createdAt: item.createdAt }))); },
    async getPreview(previewId) { const item = previews.get(previewId); if (!item) throw new StudioApiError(404, "not_found", "The requested Prompt Program preview was not found."); return clone(item); },
    async createPreview(input) { const item = makePreview(input); previews.set(item.previewId, item); return clone(item); },
    async rerollPreview(previewId, input) { const source = await this.getPreview(previewId); if (!source.combinations.some((item) => item.combinationId === input.sourceCombinationId)) throw new StudioApiError(404, "not_found", "The requested Prompt Program combination was not found."); const item = makePreview({ imageRequest: source.imageRequest, programRevisionId: source.program.revisionId, promptSchemaRevisionId: source.promptSchema.revisionId, sampleCount: input.sampleCount, masterSeed: input.masterSeed, stageOverrides: source.stageOverrides, locks: input.locks, idempotencyKey: input.idempotencyKey }, { previewId, sourceCombinationId: input.sourceCombinationId, locks: input.locks }); previews.set(item.previewId, item); return clone(item); },
    async submitPreview(previewId, input) { const source = await this.getPreview(previewId); const direct = source.program.label === "Direct Compose" || source.program.revisionId === directProgram.latestRevisionId; const items = input.combinationIds.map((combinationId) => { const combination = source.combinations.find((item) => item.combinationId === combinationId); const job: Job = { id: `run_variation_program_${String(runSeq++).padStart(4, "0")}`, status: "queued", progress: 0, prompt: combination?.positivePrompt ?? source.imageRequest.prompt, profile: "Image generation", seed: direct && source.imageRequest.seed !== undefined ? source.imageRequest.seed : combination?.sampleSeed ?? 0, createdAt: now(), outputKind: "image" }; return { combinationId, runId: job.id, job, replayed: false }; }); return { previewId, items }; },
    async projectSequence(previewId, input) {
      const source = await this.getPreview(previewId);
      const combination = source.combinations.find((item) => item.combinationId === input.combinationId);
      if (!combination) throw new StudioApiError(404, "not_found", "The requested Prompt Program combination was not found.");
      const frameCount = combination.poseFrameCount ?? 0;
      if (frameCount <= 1 || combination.sequenceProjection?.available === false) {
        throw new StudioApiError(422, "invalid_request", combination.sequenceProjection?.reason ?? "A multi-frame Pose is required to create a Sequence.");
      }
      const sequenceId = `seq_variation_${combination.combinationId}`;
      return {
        sequenceId,
        frameCount,
        title: input.title ?? `Variation ${frameCount}-frame Sequence`,
        sequence: { id: sequenceId, title: input.title ?? `Variation ${frameCount}-frame Sequence`, items: Array.from({ length: frameCount }, (_, index) => ({ item_id: `sqi_${sequenceId}_${index + 1}`, ordinal: index + 1, overrides: { variation_pose_frame_index: index } })) },
        projectionId: input.operationIdempotencyKey,
        replayed: false,
        provenance: { preview_id: previewId, combination_id: combination.combinationId, program_revision_id: source.program.revisionId, prompt_schema_revision_id: source.promptSchema.revisionId },
      };
    },
  };
}

// Keep this alias discoverable for callers that use the shorter naming used by
// the V1 adapter while making the V2 contract explicit in source and tests.
export const createHttpVariationProgramClient = createHttpVariationProgramApiClient;
export const createFakeVariationProgramClient = createFakeVariationProgramApiClient;
