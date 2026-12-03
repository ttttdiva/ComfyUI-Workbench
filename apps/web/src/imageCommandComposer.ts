import type { PromptComponent, PromptProgramStage, PromptStageOverride } from "./api/variationProgramTypes";

export type ImageCommandRole = "pose" | "character" | "outfit" | "expression" | "situation" | "composition" | "background" | "camera" | "lighting";
export type ImageCommandSlotRole = "character" | "outfit" | "expression";
export type ImageCommandPartySize = 1 | 2 | 3;
export const IMAGE_COMMAND_ROLES: readonly ImageCommandRole[] = Object.freeze(["pose", "character", "outfit", "expression", "situation", "composition", "background", "camera", "lighting"]);
export const IMAGE_COMMAND_SLOT_ROLES: readonly ImageCommandSlotRole[] = Object.freeze(["character", "outfit", "expression"]);
export type ImageCommandWorkbenchSlot = ImageCommandRole | "snippet";
export const IMAGE_COMMAND_WORKBENCH_SLOTS: readonly ImageCommandWorkbenchSlot[] = Object.freeze(["character", "pose", "outfit", "expression", "situation", "composition", "background", "camera", "lighting", "snippet"]);
const ROLE_SET = new Set<string>(IMAGE_COMMAND_ROLES);
const SLOT_ROLE_SET = new Set<string>(IMAGE_COMMAND_SLOT_ROLES);
export const isImageCommandRole = (value: string): value is ImageCommandRole => ROLE_SET.has(value);
export const isImageCommandSlotRole = (value: string): value is ImageCommandSlotRole => SLOT_ROLE_SET.has(value);

export interface ImageCommandComponentRef {
  roleId: ImageCommandRole;
  componentId: string;
  componentRevisionId: string;
  label: string;
  namespacePath: string;
  partySizes?: number[];
  metadata?: Record<string, unknown>;
}
/**
 * Identity-only reference for a reusable Prompt Component fragment.
 *
 * A fragment is intentionally not represented as a role directive.  The
 * server expands its immutable revision during preview/compile; the browser
 * keeps only this opaque identity and the display projection.
 */
export interface ImageCommandFragmentRef {
  componentId: string;
  componentRevisionId: string;
  label: string;
  namespacePath: string;
  /** Kept optional for backwards-compatible callers; new snapshots set it. */
  componentKind?: "fragment";
  metadata?: Record<string, unknown>;
}
export interface ImageCommandDirective { roleId: ImageCommandRole; slotIndex?: number; component: ImageCommandComponentRef; }
export interface ImageCommandDraft { partySize: ImageCommandPartySize; directives: ImageCommandDirective[]; /** Ordered identity-only Prompt Component fragments. */ fragments?: ImageCommandFragmentRef[]; }
export const EMPTY_IMAGE_COMMAND_DRAFT: ImageCommandDraft = Object.freeze({ partySize: 1, directives: Object.freeze([]) as unknown as ImageCommandDirective[], fragments: Object.freeze([]) as unknown as ImageCommandFragmentRef[] });
export const createEmptyImageCommandDraft = (): ImageCommandDraft => ({ partySize: 1, directives: [], fragments: [] });
export type ImageCommandState = ImageCommandDraft;
export type DirectComposeState = ImageCommandDraft;
export const EMPTY_DIRECT_COMPOSE_STATE = EMPTY_IMAGE_COMMAND_DRAFT;

export type ImageCommandName = "party" | ImageCommandRole | "preset" | "snippet" | "clear" | "swap" | "model" | "aspect" | "size" | "seed" | "reference" | "negative" | "positive" | "help";
export type ImageCommandArgumentKind = "none" | "party-size" | "slot-and-component" | "component" | "role-and-slot" | "slot-pair" | "clear-target" | "model" | "aspect" | "size" | "seed" | "reference";
export type ImageCommandCategory = "prompt-parts" | "presets-settings" | "actions";
import { IMAGE_COMMAND_REGISTRY, IMAGE_COMMAND_REGISTRY_BY_ID } from "./imageCommandDefinitions";
import type { ImageCommandDefinition } from "./imageCommandDefinitions";
export type { ImageCommandDefinition } from "./imageCommandDefinitions";
export {
  IMAGE_COMMAND_REGISTRY,
  IMAGE_COMMAND_REGISTRY_BY_ID,
  imageCommandRegistry,
  imageCommandDefinitions,
  slashCommandRegistry,
  IMAGE_SLASH_COMMAND_REGISTRY,
} from "./imageCommandDefinitions";
const ALIAS_MAP = new Map<string, ImageCommandDefinition>();
for (const item of IMAGE_COMMAND_REGISTRY) for (const alias of item.aliases) { const lower = alias.toLocaleLowerCase(); ALIAS_MAP.set(lower, item); ALIAS_MAP.set(lower.replace(/^\//, ""), item); }
export const getImageCommandDefinition = (value: string): ImageCommandDefinition | undefined => IMAGE_COMMAND_REGISTRY_BY_ID[value.trim().replace(/^\//, "").toLocaleLowerCase() as ImageCommandName];
export const resolveImageCommandAlias = (value: string): ImageCommandDefinition | undefined => ALIAS_MAP.get(value.trim().toLocaleLowerCase()) ?? ALIAS_MAP.get(value.trim().replace(/^\//, "").toLocaleLowerCase());
export const resolveImageCommandAliasId = (value: string): ImageCommandName | undefined => resolveImageCommandAlias(value)?.id;
export const resolveImageCommand = resolveImageCommandAlias;

export interface ImageCommandTriggerRange { start: number; end: number; }
export interface ImageCommandTrigger extends ImageCommandTriggerRange { cursor: number; slashIndex: number; raw: string; query: string; commandToken: string; command?: ImageCommandName; alias?: string; args: string[]; argumentText: string; isActive: boolean; }
const isWhitespace = (value: string | undefined): boolean => value !== undefined && /\s/u.test(value);
const isPathLike = (raw: string): boolean => raw.startsWith("//") || /[\\/]/u.test(raw.slice(1));
/** Parse the slash query immediately owning the textarea cursor. */
export function parseImageCommandTrigger(text: string, cursor = text.length): ImageCommandTrigger | undefined {
  const safeCursor = Math.max(0, Math.min(text.length, Math.floor(cursor)));
  for (let slash = safeCursor - 1; slash >= 0; slash -= 1) {
    if (text[slash] !== "/") continue;
    const before = slash === 0 ? undefined : text[slash - 1];
    if (before !== undefined && !isWhitespace(before)) continue;
    let end = safeCursor;
    for (let i = slash + 1; i < safeCursor; i += 1) if (text[i] === "," || text[i] === "\n" || text[i] === "\r") { end = i; break; }
    if (/[\r\n]/u.test(text.slice(slash, end))) continue;
    const raw = text.slice(slash, end);
    if (isPathLike(raw)) continue;
    const query = raw.slice(1);
    const match = query.match(/^(\S+)(?:\s+(.*))?$/u);
    const commandToken = match?.[1] ?? query.trim();
    const argumentText = match?.[2]?.trim() ?? "";
    const args = argumentText ? argumentText.split(/\s+/u).filter(Boolean) : [];
    const resolved = commandToken ? resolveImageCommandAlias(commandToken) : undefined;
    return { start: slash, end, cursor: safeCursor, slashIndex: slash, raw, query, commandToken, ...(resolved ? { command: resolved.id, alias: commandToken } : {}), args, argumentText, isActive: safeCursor <= end };
  }
  return undefined;
}
export const parseSlashQuery = parseImageCommandTrigger;
export const findActiveSlashQuery = parseImageCommandTrigger;
export const parseImageSlashCommand = parseImageCommandTrigger;
export const parseSlashCommandTrigger = parseImageCommandTrigger;
export const parseSlashCommand = parseImageCommandTrigger;
export const getActiveSlashQuery = parseImageCommandTrigger;
export const findImageCommandTrigger = parseImageCommandTrigger;
export function isImageCommandTrigger(text: string, slashIndex: number): boolean { if (slashIndex < 0 || slashIndex >= text.length || text[slashIndex] !== "/") return false; const before = slashIndex === 0 ? undefined : text[slashIndex - 1]; return (before === undefined || isWhitespace(before)) && !isPathLike(text.slice(slashIndex)); }
export const imageCommandTriggerRange = (trigger: ImageCommandTrigger): ImageCommandTriggerRange => ({ start: trigger.start, end: trigger.end });
export function removeImageCommandQuery(text: string, trigger: ImageCommandTextRange | undefined): string { if (!trigger) return text; const start = trigger.start; const end = trigger.end; return start < 0 || end < start || start > text.length ? text : text.slice(0, start) + text.slice(Math.min(end, text.length)); }
export const commitImageCommandQuery = removeImageCommandQuery;
export const removeSlashQuery = removeImageCommandQuery;
export const commitSlashQuery = removeImageCommandQuery;
export type ImageCommandTextRange = ImageCommandTriggerRange | ImageCommandTrigger;

export function promptComponentPartySizes(component: PromptComponent): number[] { const metadata = (component.latestRevision?.metadata ?? {}) as Record<string, unknown>; const value = metadata.partySizes ?? metadata.party_sizes ?? metadata.partySize ?? metadata.party_size; const values = Array.isArray(value) ? value : value === undefined ? [] : [value]; return Array.from(new Set(values.filter((item): item is number => typeof item === "number" && Number.isFinite(item)).map((item) => Math.floor(item)).filter((item) => item >= 1 && item <= 3))).sort((a, b) => a - b); }
export function imageCommandComponentPartySizes(ref: ImageCommandComponentRef): number[] { const source = ref as ImageCommandComponentRef & Record<string, unknown>; const value = ref.partySizes ?? ref.metadata?.partySizes ?? ref.metadata?.party_sizes ?? ref.metadata?.partySize ?? ref.metadata?.party_size ?? source.partySize ?? source.party_size; const values = Array.isArray(value) ? value : value === undefined ? [] : [value]; return Array.from(new Set(values.filter((item): item is number => typeof item === "number" && Number.isFinite(item)).map((item) => Math.floor(item)).filter((item) => item >= 1 && item <= 3))).sort((a, b) => a - b); }
export function toImageCommandComponentRef(component: PromptComponent, roleId = component.roleId as ImageCommandRole): ImageCommandComponentRef | undefined { const revision = component.latestRevision; if (component.status !== "active" || (component.componentKind !== undefined && component.componentKind !== "selectable") || !revision || !isImageCommandRole(roleId) || !component.componentId || !component.latestRevisionId) return undefined; const sizes = promptComponentPartySizes(component); return { roleId, componentId: component.componentId, componentRevisionId: component.latestRevisionId, label: revision.label || component.namespacePath, namespacePath: component.namespacePath, ...(sizes.length ? { partySizes: sizes } : {}) }; }
export const imageCommandComponentRefFromPromptComponent = toImageCommandComponentRef;
export const snapshotImageCommandComponent = toImageCommandComponentRef;

/** Snapshot an active generic Prompt Component fragment without expanding its template. */
export function toImageCommandFragmentRef(component: PromptComponent): ImageCommandFragmentRef | undefined {
  const revision = component.latestRevision;
  if (component.status !== "active" || component.componentKind !== "fragment" || !revision || !component.componentId || !component.latestRevisionId) return undefined;
  return {
    componentId: component.componentId,
    componentRevisionId: component.latestRevisionId,
    label: revision.label || component.namespacePath,
    namespacePath: component.namespacePath,
    componentKind: "fragment",
    ...(revision.metadata ? { metadata: { ...revision.metadata } } : {}),
  };
}
export const imageCommandFragmentRefFromPromptComponent = toImageCommandFragmentRef;
export const snapshotImageCommandFragment = toImageCommandFragmentRef;

/**
 * Identity-only Prompt Component projection shared by Slash palette and visual
 * Quick Picks. The browser never expands a template from this snapshot.
 */
export interface ImageCommandCandidateProjection {
  componentId: string;
  componentRevisionId: string;
  label: string;
  namespacePath?: string;
  componentKind?: "selectable" | "fragment" | string;
  roleId?: string;
  status?: "active" | "archived" | string;
  metadata?: Record<string, unknown>;
  partySizes?: number[];
  qualityScore?: number;
}
export type ImageCommandCandidate = ImageCommandCandidateProjection;
export interface ImageCommandCandidateEligibility {
  componentKind: "selectable" | "fragment";
  roleId?: ImageCommandRole;
  partySize: number;
  filterText?: string;
}

export function imageCommandCandidatePartySizes(candidate: ImageCommandCandidateProjection): number[] {
  if (candidate.partySizes?.length) return candidate.partySizes.filter((size) => Number.isFinite(size)).map((size) => Math.floor(size));
  const metadata = candidate.metadata ?? {};
  const value = metadata.partySizes ?? metadata.party_sizes ?? metadata.partySize ?? metadata.party_size;
  const values = Array.isArray(value) ? value : value === undefined ? [] : [value];
  return Array.from(new Set(values.filter((item): item is number => typeof item === "number" && Number.isFinite(item)).map((item) => Math.floor(item)).filter((item) => item >= 1 && item <= 3))).sort((a, b) => a - b);
}

/** Normalize Prompt Component or already-projected candidate identity. */
export function normalizeImageCommandCandidate(value: PromptComponent | ImageCommandCandidateProjection | null | undefined): ImageCommandCandidateProjection | undefined {
  if (!value || typeof value !== "object") return undefined;
  if ("latestRevision" in value || "latestRevisionId" in value) {
    const component = value as PromptComponent;
    const revision = component.latestRevision;
    if (!revision || !component.latestRevisionId || !component.componentId) return undefined;
    return {
      componentId: component.componentId,
      componentRevisionId: component.latestRevisionId,
      label: revision.label || component.namespacePath,
      namespacePath: component.namespacePath,
      componentKind: component.componentKind ?? "selectable",
      roleId: component.roleId,
      status: component.status,
      metadata: revision.metadata,
      partySizes: revision.metadata?.partySizes ?? promptComponentPartySizes(component),
      qualityScore: revision.qualityScore,
    };
  }
  const candidate = value as ImageCommandCandidateProjection;
  if (!candidate.componentId || !candidate.componentRevisionId || !candidate.label) return undefined;
  return {
    ...candidate,
    namespacePath: candidate.namespacePath ?? "",
    componentKind: candidate.componentKind ?? "selectable",
    status: candidate.status ?? "active",
  };
}

/**
 * Single eligibility gate for Slash palette and visual Quick Picks.
 * Enforces active status, componentKind, roleId, and Pose partySize compatibility.
 */
export function isEligibleImageCommandCandidate(candidate: ImageCommandCandidateProjection, eligibility: ImageCommandCandidateEligibility): boolean {
  if (candidate.status !== "active" || !candidate.componentId || !candidate.componentRevisionId) return false;
  if ((candidate.componentKind ?? "selectable") !== eligibility.componentKind) return false;
  if (eligibility.componentKind === "selectable") {
    if (!eligibility.roleId || candidate.roleId !== eligibility.roleId) return false;
    if (eligibility.roleId === "pose" && !imageCommandCandidatePartySizes(candidate).includes(eligibility.partySize)) return false;
  }
  const query = eligibility.filterText?.trim().toLocaleLowerCase() ?? "";
  if (!query) return true;
  return `${candidate.label} ${candidate.namespacePath ?? ""}`.toLocaleLowerCase().includes(query);
}

/** Normalize then apply the shared eligibility gate. Returns undefined when ineligible. */
export function eligibleImageCommandCandidate(value: PromptComponent | ImageCommandCandidateProjection | null | undefined, eligibility: ImageCommandCandidateEligibility): ImageCommandCandidateProjection | undefined {
  const candidate = normalizeImageCommandCandidate(value);
  return candidate && isEligibleImageCommandCandidate(candidate, eligibility) ? candidate : undefined;
}

export function compareImageCommandCandidates(left: ImageCommandCandidateProjection, right: ImageCommandCandidateProjection): number {
  const score = (right.qualityScore ?? 0.5) - (left.qualityScore ?? 0.5);
  if (score !== 0) return score > 0 ? 1 : -1;
  return left.label.localeCompare(right.label, undefined, { sensitivity: "base" }) || (left.componentId ?? "").localeCompare(right.componentId ?? "") || (left.componentRevisionId ?? "").localeCompare(right.componentRevisionId ?? "");
}

export function selectEligibleImageCommandCandidates(values: readonly (PromptComponent | ImageCommandCandidateProjection)[], eligibility: ImageCommandCandidateEligibility): ImageCommandCandidateProjection[] {
  return values
    .map((item) => eligibleImageCommandCandidate(item, eligibility))
    .filter((item): item is ImageCommandCandidateProjection => Boolean(item))
    .filter((item, index, all) => all.findIndex((candidate) => candidate.componentId === item.componentId && candidate.componentRevisionId === item.componentRevisionId) === index)
    .slice()
    .sort(compareImageCommandCandidates);
}

export function imageCommandWorkbenchSlotLabel(slot: ImageCommandWorkbenchSlot): string {
  return slot === "snippet" ? IMAGE_COMMAND_REGISTRY_BY_ID.snippet.label : IMAGE_COMMAND_REGISTRY_BY_ID[slot].label;
}

const party = (value: unknown): ImageCommandPartySize => { const n = typeof value === "number" && Number.isFinite(value) ? Math.floor(value) : 1; return (n <= 1 ? 1 : n >= 3 ? 3 : 2) as ImageCommandPartySize; };
const slotFor = (role: ImageCommandRole, value: unknown): number | undefined => { if (!isImageCommandSlotRole(role) || typeof value !== "number" || !Number.isFinite(value)) return undefined; const n = Math.floor(value); return n >= 0 ? n : undefined; };
const keyFor = (role: ImageCommandRole, slotIndex?: number): string => `${role}:${slotIndex === undefined ? "common" : slotIndex}`;
const cloneRef = (ref: ImageCommandComponentRef): ImageCommandComponentRef => ({ ...ref, ...(ref.partySizes ? { partySizes: [...ref.partySizes] } : {}), ...(ref.metadata ? { metadata: { ...ref.metadata } } : {}) });
const cloneDirective = (directive: ImageCommandDirective): ImageCommandDirective => ({ roleId: directive.roleId, ...(directive.slotIndex === undefined ? {} : { slotIndex: directive.slotIndex }), component: cloneRef(directive.component) });
const cloneFragment = (fragment: ImageCommandFragmentRef): ImageCommandFragmentRef => ({
  ...fragment,
  componentKind: "fragment",
  ...(fragment.metadata ? { metadata: { ...fragment.metadata } } : {}),
});
const isFragmentRef = (value: unknown): value is ImageCommandFragmentRef => {
  if (!value || typeof value !== "object") return false;
  const item = value as Partial<ImageCommandFragmentRef>;
  return typeof item.componentId === "string" && item.componentId.length > 0
    && typeof item.componentRevisionId === "string" && item.componentRevisionId.length > 0
    && typeof item.label === "string" && item.label.length > 0
    && typeof item.namespacePath === "string"
    && (item.componentKind === undefined || item.componentKind === "fragment");
};
/** Normalize both legacy role directives and ordered identity-only fragments. */
export function normalizeImageCommandDraft(draft: ImageCommandDraft): ImageCommandDraft {
  const partySize = party(draft.partySize);
  const byKey = new Map<string, ImageCommandDirective>();
  for (const item of draft.directives ?? []) {
    if (!item || !isImageCommandRole(item.roleId) || !item.component || item.component.roleId !== item.roleId) continue;
    const slotIndex = slotFor(item.roleId, item.slotIndex);
    if (slotIndex !== undefined && slotIndex >= partySize) continue;
    byKey.set(keyFor(item.roleId, slotIndex), cloneDirective({ ...item, slotIndex }));
  }
  // Fragment order is meaningful (it is the user insertion order).  Do not
  // deduplicate here: duplicate policy belongs to the server's component
  // metadata/validator, not to this identity-only browser projection.
  const fragments = (draft.fragments ?? []).filter(isFragmentRef).map(cloneFragment);
  return { partySize, directives: [...byKey.values()], fragments };
}
export interface SetPartySizeOptions { posePartySizes?: readonly number[]; poseComponent?: ImageCommandComponentRef; }
export function setImageCommandPartySize(draft: ImageCommandDraft, next: ImageCommandPartySize | number, options: SetPartySizeOptions = {}): ImageCommandDraft { const normalized = normalizeImageCommandDraft(draft); const partySize = party(next); let directives = normalized.directives.filter((item) => item.slotIndex === undefined || item.slotIndex < partySize); const pose = directives.find((item) => item.roleId === "pose"); if (pose) { const sizes = options.posePartySizes ? [...options.posePartySizes] : imageCommandComponentPartySizes(options.poseComponent ?? pose.component); if (sizes.length && !sizes.includes(partySize)) directives = directives.filter((item) => item !== pose); } return { partySize, directives: directives.map(cloneDirective), fragments: (normalized.fragments ?? []).map(cloneFragment) }; }
export const updateImageCommandPartySize = setImageCommandPartySize;
export const setPartySize = setImageCommandPartySize;
export function upsertImageCommandDirective(draft: ImageCommandDraft, directive: ImageCommandDirective): ImageCommandDraft { const normalized = normalizeImageCommandDraft(draft); if (!isImageCommandRole(directive.roleId) || !directive.component || directive.component.roleId !== directive.roleId) return normalized; const slotIndex = slotFor(directive.roleId, directive.slotIndex); if (slotIndex !== undefined && slotIndex >= normalized.partySize) return normalized; const next = { roleId: directive.roleId, ...(slotIndex === undefined ? {} : { slotIndex }), component: cloneRef(directive.component) }; const directives = normalized.directives.filter((item) => keyFor(item.roleId, item.slotIndex) !== keyFor(next.roleId, next.slotIndex)); directives.push(next); return { partySize: normalized.partySize, directives, fragments: (normalized.fragments ?? []).map(cloneFragment) }; }
export const setImageCommandDirective = upsertImageCommandDirective;
export const replaceImageCommandDirective = upsertImageCommandDirective;
export const addImageCommandDirective = upsertImageCommandDirective;
export const selectImageCommandComponent = (draft: ImageCommandDraft, roleId: ImageCommandRole, component: ImageCommandComponentRef, slotIndex?: number): ImageCommandDraft => upsertImageCommandDirective(draft, { roleId, slotIndex, component: { ...component, roleId } });
export const chooseImageCommandComponent = selectImageCommandComponent;
/** Append a fragment identity in insertion order; duplicate policy is server-owned. */
export function addImageCommandFragment(draft: ImageCommandDraft, fragment: ImageCommandFragmentRef): ImageCommandDraft {
  const normalized = normalizeImageCommandDraft(draft);
  if (!isFragmentRef(fragment)) return normalized;
  return { partySize: normalized.partySize, directives: normalized.directives.map(cloneDirective), fragments: [...(normalized.fragments ?? []), cloneFragment({ ...fragment, componentKind: "fragment" })] };
}
export const upsertImageCommandFragment = addImageCommandFragment;
export const selectImageCommandFragment = addImageCommandFragment;
export const chooseImageCommandFragment = addImageCommandFragment;
export function removeImageCommandFragment(draft: ImageCommandDraft, componentId: string, componentRevisionId?: string): ImageCommandDraft {
  const normalized = normalizeImageCommandDraft(draft);
  const next = normalized.fragments?.filter((fragment) => fragment.componentId !== componentId || (componentRevisionId !== undefined && fragment.componentRevisionId !== componentRevisionId)) ?? [];
  return { partySize: normalized.partySize, directives: normalized.directives.map(cloneDirective), fragments: next.map(cloneFragment) };
}
export const clearImageCommandFragment = removeImageCommandFragment;
export function removeImageCommandDirective(draft: ImageCommandDraft, roleId: ImageCommandRole, slotIndex?: number): ImageCommandDraft { const normalized = normalizeImageCommandDraft(draft); return { partySize: normalized.partySize, directives: normalized.directives.filter((item) => item.roleId !== roleId || (slotIndex !== undefined && item.slotIndex !== slotIndex)).map(cloneDirective), fragments: (normalized.fragments ?? []).map(cloneFragment) }; }
export const clearImageCommandDirective = removeImageCommandDirective;
export const clearImageCommandRole = removeImageCommandDirective;
export function clearImageCommandDraft(draft: ImageCommandDraft, role: ImageCommandRole | "all" | undefined = "all", slotIndex?: number): ImageCommandDraft { return role === "all" ? createEmptyImageCommandDraft() : removeImageCommandDirective(draft, role, slotIndex); }
export const clearImageCommand = clearImageCommandDraft;
export function swapImageCommandSlots(draft: ImageCommandDraft, firstSlotIndex: number, secondSlotIndex: number): ImageCommandDraft { const normalized = normalizeImageCommandDraft(draft); const first = Math.floor(firstSlotIndex); const second = Math.floor(secondSlotIndex); if (!Number.isFinite(first) || !Number.isFinite(second) || first < 0 || second < 0 || first >= normalized.partySize || second >= normalized.partySize || first === second) return normalized; return { partySize: normalized.partySize, directives: normalized.directives.map((item) => isImageCommandSlotRole(item.roleId) && item.slotIndex !== undefined ? { ...cloneDirective(item), ...(item.slotIndex === first ? { slotIndex: second } : item.slotIndex === second ? { slotIndex: first } : {}) } : cloneDirective(item)), fragments: (normalized.fragments ?? []).map(cloneFragment) }; }
export const swapImageCommandDraft = swapImageCommandSlots;
export const swapImageCommand = swapImageCommandSlots;
export type ImageCommandAction =
  | { type: "set-party-size" | "setPartySize" | "party-size"; partySize: ImageCommandPartySize | number; posePartySizes?: readonly number[]; poseComponent?: ImageCommandComponentRef }
  | { type: "select-component" | "selectComponent" | "set-directive" | "setDirective" | "upsert-directive" | "upsertDirective" | "replace-directive" | "replaceDirective"; roleId: ImageCommandRole; slotIndex?: number; component?: ImageCommandComponentRef; componentRef?: ImageCommandComponentRef; directive?: ImageCommandDirective }
  | { type: "add-fragment" | "addFragment" | "select-fragment" | "selectFragment" | "upsert-fragment" | "upsertFragment"; fragment: ImageCommandFragmentRef }
  | { type: "remove-fragment" | "removeFragment" | "clear-fragment" | "clearFragment"; componentId: string; componentRevisionId?: string }
  | { type: "remove-directive" | "removeDirective" | "clear-role" | "clearRole"; roleId: ImageCommandRole; slotIndex?: number }
  | { type: "clear" | "clear-all" | "clearAll"; roleId?: ImageCommandRole | "all"; target?: ImageCommandRole | "all"; slotIndex?: number }
  | { type: "swap" | "swap-slots" | "swapSlots"; firstSlotIndex?: number; secondSlotIndex?: number; fromSlot?: number; toSlot?: number; slotA?: number; slotB?: number; oneBased?: boolean }
  | { type: "reset" | "reset-draft" };
export function reduceImageCommandDraft(draft: ImageCommandDraft, action: ImageCommandAction): ImageCommandDraft { switch (action.type) { case "set-party-size": case "setPartySize": case "party-size": return setImageCommandPartySize(draft, action.partySize, { posePartySizes: action.posePartySizes, poseComponent: action.poseComponent }); case "select-component": case "selectComponent": case "set-directive": case "setDirective": case "upsert-directive": case "upsertDirective": case "replace-directive": case "replaceDirective": { const value = action.directive ?? (action.component ?? action.componentRef ? { roleId: action.roleId, ...(action.slotIndex === undefined ? {} : { slotIndex: action.slotIndex }), component: action.component ?? action.componentRef! } : undefined); return value ? upsertImageCommandDirective(draft, value) : normalizeImageCommandDraft(draft); } case "add-fragment": case "addFragment": case "select-fragment": case "selectFragment": case "upsert-fragment": case "upsertFragment": return addImageCommandFragment(draft, action.fragment); case "remove-fragment": case "removeFragment": case "clear-fragment": case "clearFragment": return removeImageCommandFragment(draft, action.componentId, action.componentRevisionId); case "remove-directive": case "removeDirective": case "clear-role": case "clearRole": return removeImageCommandDirective(draft, action.roleId, action.slotIndex); case "clear": case "clear-all": case "clearAll": return clearImageCommandDraft(draft, action.roleId ?? action.target, action.slotIndex); case "swap": case "swap-slots": case "swapSlots": { const first = action.firstSlotIndex ?? action.fromSlot ?? action.slotA; const second = action.secondSlotIndex ?? action.toSlot ?? action.slotB; return first === undefined || second === undefined ? normalizeImageCommandDraft(draft) : swapImageCommandSlots(draft, action.oneBased ? first - 1 : first, action.oneBased ? second - 1 : second); } default: return normalizeImageCommandDraft(draft); } }
export const imageCommandReducer = reduceImageCommandDraft;
export const imageCommandDraftReducer = reduceImageCommandDraft;
const stageIsSlotAware = (stage: PromptProgramStage): boolean => stage.kind === "for_each_slot_select_one" || stage.repeat === "slot" || stage.repeat === "party" || stage.metadata?.slotAware === true || stage.metadata?.slot_aware === true || stage.metadata?.repeat === "slot" || stage.metadata?.repeat === "party";
export function buildDirectComposeStageOverrides(draft: ImageCommandDraft, stages: readonly PromptProgramStage[]): PromptStageOverride[] { const normalized = normalizeImageCommandDraft(draft); return stages.flatMap((stage) => { const slots: Array<number | undefined> = stageIsSlotAware(stage) ? Array.from({ length: normalized.partySize }, (_, index) => index) : [undefined]; return slots.map((slotIndex) => { const selected = normalized.directives.find((item) => item.roleId === stage.roleId && (slotIndex === undefined ? item.slotIndex === undefined : (item.slotIndex ?? 0) === slotIndex)); return { stageId: stage.stageId, ...(slotIndex === undefined ? {} : { slotIndex }), mode: selected ? "fixed" : "off", ...(selected ? { fixedComponentRevisionId: selected.component.componentRevisionId } : {}) }; }); }); }
export const buildDirectComposeOverrides = buildDirectComposeStageOverrides;
export const imageCommandStageOverrides = buildDirectComposeStageOverrides;

// Keep the Windows no-extension compatibility import while the registry lives
// in a dependency leaf that cannot participate in this component cycle.
export { ImageCommandComposer } from "./ImageCommandComposer.tsx";
