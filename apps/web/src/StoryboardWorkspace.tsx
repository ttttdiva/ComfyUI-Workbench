import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button, Card, Dialog, EmptyState, Field, Input, Notice, NumberInput, Panel, Select, Textarea } from "./StudioPrimitives";
import type {
  SequenceApiClient,
  SequenceItem,
  SequenceOutput,
  SequenceReferenceBinding,
  SequenceRun,
  SequenceSnapshot,
  SequenceTemplate,
  SequenceChangeAuthority,
  SequencePromptComponentBinding,
  SequenceVariableValue,
  SequenceVariables,
} from "./api/sequenceTypes";
import type { ProtectedMediaLoader } from "./Gallery";
import type { ImageGenerationApiClient, ImageModelSelection } from "./api/imageGenerationTypes";
import type { PromptComponent, VariationProgramApiClient } from "./api/variationProgramTypes";
import type { SequenceStoryboardApiClient } from "./api/sequenceClient";
import { StoryboardAutomationPanel } from "./StoryboardAutomationPanel";
import type { AssistantEditingApiClient } from "./api/assistantEditingClient";
import type { AutomationState, StoryboardAutomationClient } from "./api/storyboardAutomationClient";
import { StoryboardCharacterContextEditor } from "./StoryboardCharacterContextEditor";
import { StoryboardPlannerPanel } from "./StoryboardPlannerPanel";
import { DrawingPlanWorkspace } from "./DrawingPlanWorkspace";
import {
  drawingPlanPageItemsToEnsure,
  type DrawingPlanExecutionScope,
  type DrawingPlanPageItemsEnsureResult,
} from "./drawingPlanLogic";
import type { DrawingPlanApiClient } from "./api/drawingPlanClient";
import type { LLMApiClient } from "./api/llmTypes";
import type { CharacterCatalogApiClient } from "./api/characterCatalogClient";
import { createStoryboardPlannerClient } from "./storyboardPlannerClient";
import { applyStoryboardPlannerProposal, markStoryboardItemHumanEdited, plannerContextFromCharacter, type StoryboardPlannerClient, type StoryboardPlannerProposal } from "./storyboardPlannerTypes";
import "./StoryboardWorkspace.css";

export interface StoryboardAssetOption {
  assetId: string;
  label: string;
  checksum?: string;
  outputVersionId?: string;
  mediaType?: string;
  contentUrl?: string;
  thumbnailUrl?: string;
  posterUrl?: string;
}

export interface StoryboardOutputTarget {
  storyboard: SequenceSnapshot;
  scene: SequenceItem;
  output?: SequenceOutput;
}

export interface StoryboardAdmissionState {
  epoch: number;
  activeStoryboardId: string | null;
  acceptedSnapshot?: SequenceSnapshot;
}

export interface StoryboardWorkspaceProps {
  apiClient: SequenceApiClient;
  automationClient?: StoryboardAutomationClient;
  assistantCapabilitiesClient?: Pick<AssistantEditingApiClient, "getCapabilities">;
  selectedStoryboardId?: string;
  initialStoryboard?: SequenceSnapshot;
  availableAssets?: StoryboardAssetOption[];
  loadAssetMedia?: ProtectedMediaLoader;
  imageGenerationApiClient?: Pick<ImageGenerationApiClient, "getImageGenerationCatalog" | "createScenarioDraft">;
  /** Optional Prompt Component source used by the generic variable editor. */
  variationProgramApiClient?: Pick<VariationProgramApiClient, "listComponents">;
  /** Allows a parent/library surface to hydrate components without a refetch. */
  promptComponents?: PromptComponent[];
  /** Optional whole-Storyboard Assistant adapter; the Sequence planner is the default. */
  storyboardPlannerClient?: StoryboardPlannerClient;
  /** Optional drawing-plan (drawing_plan.v1) client; adds the drawing-plan section to the open Storyboard. */
  drawingPlanClient?: DrawingPlanApiClient;
  /** Optional LLM client forwarded to the drawing-plan section for Provider selection. */
  drawingPlanLlmClient?: Pick<LLMApiClient, "getAssistantCapabilities">;
  /** Optional character catalog client forwarded to the drawing-plan section. */
  drawingPlanCharacterCatalogClient?: Pick<CharacterCatalogApiClient, "listCharacters">;
  /**
   * 実行要求の認証 scope (App の projectSession 由来)。作画計画セクションの
   * 耐久記録へ転送し、scope が違う記録の再利用を防ぐ。
   */
  drawingPlanExecutionScope?: DrawingPlanExecutionScope;
  onStoryboardSelection?: (storyboard: SequenceSnapshot | undefined) => void;
  onStoryboardChange?: (storyboard: SequenceSnapshot, meta: { authority: SequenceChangeAuthority }) => void;
  /** Reports Run identities created by an explicit scene generation action. */
  onRunStarted?: (runId: string) => void;
  onTemplateSaved?: (template: SequenceTemplate) => void;
  onOpenAssistant?: (target: { storyboard: SequenceSnapshot; scene: SequenceItem }) => void;
  onAssistantContextChange?: (target: { storyboard: SequenceSnapshot; scene: SequenceItem } | undefined) => void;
  onOpenQueue?: () => void;
  onOpenCreate?: (target: StoryboardOutputTarget) => void;
  onPlaceOnCanvas?: (target: StoryboardOutputTarget) => void;
  onOpenStoryboardOnCanvas?: (storyboard: SequenceSnapshot) => void;
  getAcceptedStoryboardState?: (storyboardId: string) => StoryboardAdmissionState;
}

type SequenceStoryboardWorkspaceClient = SequenceApiClient & SequenceStoryboardApiClient;

function hasCanonicalStoryboardPlanner(value: SequenceApiClient): value is SequenceStoryboardWorkspaceClient {
  const candidate = value as Partial<SequenceStoryboardApiClient>;
  return typeof candidate.planStoryboard === "function"
    && typeof candidate.getStoryboardPlan === "function"
    && typeof candidate.applyStoryboardPlan === "function"
    && typeof candidate.cancelStoryboardPlan === "function";
}

function hasInjectedCanonicalStoryboardPlanner(value: StoryboardPlannerClient | undefined): boolean {
  return typeof value?.applyPlan === "function" || typeof value?.cancelPlan === "function";
}

type DialogMode = "new" | "rename" | "template" | undefined;
type RunState = "ready" | "active" | "failed" | "draft";
type PublishResult =
  | { accepted: true; snapshot: SequenceSnapshot }
  | { accepted: false; reason: "stale_revision"; acceptedSnapshot?: SequenceSnapshot };
type DirtyRebaseResult =
  | { ok: true; snapshot: SequenceSnapshot }
  | { ok: false; reason: "structure_changed"; accepted: SequenceSnapshot; missingLocalItemIds: string[] };

const terminalSuccess = new Set(["succeeded", "completed"]);
const terminalFailure = new Set(["failed", "error", "cancelled", "quarantined"]);
const SEQUENCE_POLL_BASE_DELAY_MS = 1500;
const SEQUENCE_POLL_MAX_DELAY_MS = 30000;

const emptyScene = (ordinal: number): Partial<SequenceItem> => ({
  itemId: `sqi_editor_${ordinal}`,
  title: `Scene ${ordinal}`,
  description: "",
  visualPrompt: "",
  negativePrompt: "",
  speaker: "",
  dialogue: "",
  placement: "bottom",
  durationSeconds: 5,
  mediaKind: "image",
  referenceBindings: [],
  presets: {},
  overrides: {},
});

const latestRun = (item: SequenceItem): SequenceRun | undefined => item.runs[item.runs.length - 1];

/** Return only Run identities introduced by an explicit generation mutation. */
const newlyStartedRunIds = (before: SequenceSnapshot, after: SequenceSnapshot): string[] => {
  const existing = new Set(before.items.flatMap((item) => item.runs.map((run) => run.runId)));
  return Array.from(new Set(after.items.flatMap((item) => item.runs.map((run) => run.runId)).filter((runId) => !existing.has(runId))));
};

const outputHistory = (item: SequenceItem): Array<{ run: SequenceRun; output: SequenceOutput }> => {
  const seen = new Set<string>();
  return item.runs
    .flatMap((run) => (run.outputs ?? []).map((output) => ({ run, output })))
    .reverse()
    .filter(({ output }) => {
      // Legacy Scenario projections and crash reconciliation may repeat the
      // same immutable OutputVersion receipt on more than one Run. It is one
      // version, not multiple user-visible history entries, and duplicate
      // React keys make adoption state ambiguous.
      if (seen.has(output.outputVersionId)) return false;
      seen.add(output.outputVersionId);
      return true;
    });
};

const referencesFor = (item: SequenceItem): SequenceReferenceBinding[] => item.referenceBindings ?? [];

const variableKeyPattern = /^[A-Za-z][A-Za-z0-9_.-]{0,63}$/;
const variableOverrideKeys = [
  "variables",
  "variable_bindings",
  "variableBindings",
  "storyboard_variable_bindings",
  "storyboardVariableBindings",
  "variable_overrides",
  "variableOverrides",
  "scene_bindings",
  "sceneBindings",
  "prompt_bindings",
  "promptBindings",
  "prompt_components",
  "promptComponents",
  "prompt_component_bindings",
  "promptComponentBindings",
] as const;

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value && typeof value === "object" && !Array.isArray(value));

const bindingIdentityKeys = ["component_id", "componentId", "component_revision_id", "componentRevisionId", "revision_id", "revisionId"] as const;
const bindingWrapperKeys = ["binding", "ref", "component_ref", "componentRef", "prompt_component", "promptComponent", "component", "value"] as const;
const hasBindingIdentity = (value: unknown): boolean => isRecord(value) && (
  bindingIdentityKeys.some((key) => typeof value[key] === "string" && String(value[key]).trim())
  || bindingWrapperKeys.some((key) => hasBindingIdentity(value[key]))
);
const bindingSource = (value: SequencePromptComponentBinding): Record<string, unknown> => {
  if (bindingIdentityKeys.some((key) => typeof value[key] === "string" && String(value[key]).trim())) return value;
  const nested = bindingWrapperKeys.map((key) => value[key]).find(isRecord);
  if (!nested) return value;
  const metadata = Object.fromEntries(["role", "role_id", "roleId", "slot", "slot_index", "slotIndex", "label", "namespace_path", "namespacePath"]
    .filter((key) => value[key] !== undefined).map((key) => [key, value[key]]));
  return { ...nested, ...metadata };
};
const bindingField = (value: SequencePromptComponentBinding, ...keys: string[]): unknown => {
  const source = bindingSource(value);
  return keys.reduce<unknown>((found, key) => found !== undefined ? found : source[key], undefined);
};

const componentIdFor = (value: SequenceVariableValue): string | undefined => {
  if (!isRecord(value)) return undefined;
  const id = bindingField(value, "component_id", "componentId");
  return typeof id === "string" && id.trim() ? id : undefined;
};

const componentRevisionIdFor = (value: SequenceVariableValue): string | undefined => {
  if (!isRecord(value)) return undefined;
  const id = bindingField(value, "component_revision_id", "componentRevisionId", "component_id", "componentId");
  return typeof id === "string" && id.trim() ? id : undefined;
};

const bindingLabelFor = (value: SequenceVariableValue): string | undefined => {
  if (!isRecord(value)) return undefined;
  const label = bindingField(value, "label", "name", "namespace_path", "namespacePath");
  return typeof label === "string" && label.trim() ? label : undefined;
};

const bindingTextFor = (value: SequenceVariableValue): string => {
  if (!isRecord(value)) return value;
  const text = bindingField(value, "text", "template_source", "templateSource", "positive", "value");
  return typeof text === "string" ? text : "";
};

const componentBindingFor = (component: PromptComponent, previous?: SequenceVariableValue): SequencePromptComponentBinding => {
  const prior = previous && isRecord(previous) ? bindingSource(previous) : {};
  const priorRole = [prior.role_id, prior.roleId, prior.role].find((value): value is string => typeof value === "string" && Boolean(value.trim()));
  const priorSlot = prior.slot_index ?? prior.slotIndex ?? prior.slot;
  return {
    type: "prompt_component",
    component_id: component.componentId,
    component_revision_id: component.latestRevisionId,
    ...(component.roleId ? { role_id: component.roleId } : priorRole ? { role_id: priorRole } : {}),
    ...(typeof priorSlot === "number" ? { slot_index: priorSlot } : typeof priorSlot === "string" ? { slot: priorSlot } : {}),
    ...(component.namespacePath ? { namespace_path: component.namespacePath } : {}),
    ...(component.latestRevision?.checksum ? { checksum: component.latestRevision.checksum } : {}),
    ...(component.latestRevision?.label || component.namespacePath ? { label: component.latestRevision?.label || component.namespacePath } : {}),
  };
};

const promptComponentLabel = (component: PromptComponent): string => component.latestRevision?.label || component.namespacePath || "Prompt Component";

const variableOverridesFor = (item: SequenceItem | undefined): SequenceVariables => {
  if (!item) return {};
  const overrides = item.overrides ?? {};
  const direct = Object.fromEntries(Object.entries(overrides).filter(([key, value]) => !variableOverrideKeys.includes(key as (typeof variableOverrideKeys)[number]) && hasBindingIdentity(value)));
  const sources = [item.variableBindings, item.bindings, ...variableOverrideKeys.map((key) => overrides[key]), direct].filter(isRecord);
  return Object.fromEntries(sources.flatMap((source) => Object.entries(source).map(([key, value]) => [key, value as SequenceVariableValue])));
};

const variablesForScene = (snapshot: SequenceSnapshot, item: SequenceItem): SequenceVariables => ({
  ...snapshot.variables,
  ...(snapshot.variableBindings ?? {}),
  ...(snapshot.bindings ?? {}),
  ...variableOverridesFor(item),
});

const globalVariablesFor = (snapshot: SequenceSnapshot): SequenceVariables => ({
  ...snapshot.variables,
  ...(snapshot.variableBindings ?? {}),
  ...(snapshot.bindings ?? {}),
});

const withVariableOverrides = (item: SequenceItem, variables: SequenceVariables): Record<string, unknown> => {
  const next = { ...(item.overrides ?? {}) };
  variableOverrideKeys.forEach((key) => { delete next[key]; });
  // Early Storyboard payloads stored a binding directly under overrides
  // (`{ hero: { component_id: ... } }`).  Once this editor writes the
  // explicit variables envelope, remove those legacy entries so “Use global”
  // truly clears a scene override without touching unrelated controls.
  Object.entries(next).forEach(([key, value]) => { if (hasBindingIdentity(value)) delete next[key]; });
  if (Object.keys(variables).length) next.variables = variables;
  return next;
};

const currentOutput = (item: SequenceItem): SequenceOutput | undefined => {
  const history = outputHistory(item);
  if (item.adoptedOutputVersionId) return history.find(({ output }) => output.outputVersionId === item.adoptedOutputVersionId)?.output;
  return history.find(({ run }) => terminalSuccess.has(run.status.toLowerCase()))?.output ?? history[0]?.output;
};

const sceneState = (item: SequenceItem): RunState => {
  const run = latestRun(item);
  if (!run) return "draft";
  const status = run.status.toLowerCase();
  if (terminalSuccess.has(status)) return "ready";
  if (terminalFailure.has(status)) return "failed";
  return "active";
};

const stateLabel = (state: RunState): string => ({ ready: "Ready", active: "Generating", failed: "Needs attention", draft: "Draft" })[state];

const automationFor = (snapshot: SequenceSnapshot): AutomationState | undefined => {
  const value = snapshot.provenance?.storyboard_automation;
  if (!isRecord(value)) return undefined;
  if (typeof value.sequence_id === "string" && value.sequence_id !== snapshot.id) return undefined;
  return value as unknown as AutomationState;
};

const plannerStoryText = (snapshot: SequenceSnapshot): string => {
  const value = snapshot.provenance?.storyboard_planner;
  if (!isRecord(value) || typeof value.story_text !== "string") return "";
  return value.story_text;
};

const sceneProgressLabel = (item: SequenceItem, automation?: AutomationState): string | undefined => {
  const output = currentOutput(item);
  const runState = sceneState(item);
  const scene = automation?.scenes?.find((row) => row.item_id === item.itemId);
  const sceneStatus = typeof scene?.status === "string" ? scene.status.toLowerCase() : "";
  const sceneDone = !sceneStatus || terminalSuccess.has(sceneStatus);
  if (runState === "ready" && output && sceneDone) return undefined;
  if (scene?.status) return `進捗: ${scene.status}${automation?.stage ? ` / ${automation.stage}` : ""}`;
  if (runState === "active") return `進捗: ${automation?.stage ?? "generating"}`;
  if (runState === "failed") return `進捗: ${automation?.last_error?.code ?? "failed"}`;
  return undefined;
};

/** Native cloud billing policy is server-owned selection metadata. */
const selectionRequiresMeteredConfirmation = (selection: ImageModelSelection | undefined): boolean => selection?.requiresMeteredConfirmation === true;
const selectionOmitsNegativePrompt = (selection: ImageModelSelection | undefined): boolean => selectionRequiresMeteredConfirmation(selection) || selection?.transport === "browser";

const nativeUnsupportedControl = (key: string): boolean => key === "seed" || key === "negative_prompt" || key === "negativePrompt";
const nativeSafeControls = (value: Record<string, unknown>): Record<string, unknown> => Object.fromEntries(Object.entries(value).filter(([key]) => !nativeUnsupportedControl(key)));
const nativeSafeItem = (item: SequenceItem): SequenceItem => ({
  ...item,
  negativePrompt: "",
  presets: nativeSafeControls(item.presets),
  overrides: nativeSafeControls(item.overrides),
});

const itemForCreate = (item: SequenceItem): Partial<SequenceItem> => {
  const overrides = { ...item.overrides };
  // A duplicated Storyboard is a fresh generation and Assistant branch even
  // when talking to an older server that lacks the typed duplicate endpoint.
  // Keep creative controls/references, but never couple the copy to adopted
  // output history or another scene's Assistant artifact.
  delete overrides.adopted_output_version_id;
  delete overrides.assistant_artifact_id;
  delete overrides.assistant_revision_id;
  delete overrides.assistant_revision_checksum;
  return {
    itemId: `sqi_copy_${item.itemId}`,
    title: item.title,
    description: item.description,
    visualPrompt: item.visualPrompt,
    negativePrompt: item.negativePrompt,
    speaker: item.speaker,
    dialogue: item.dialogue,
    placement: item.placement,
    durationSeconds: item.durationSeconds,
    mediaKind: item.mediaKind,
    referenceBindings: referencesFor(item),
    variableBindings: item.variableBindings,
    bindings: item.bindings,
    presets: item.presets,
    overrides,
  };
};

const errorMessage = (reason: unknown, fallback: string): string => reason instanceof Error ? reason.message : fallback;

const snapshotSignature = (snapshot: SequenceSnapshot | undefined): string => {
  if (!snapshot) return "";
  try {
    return JSON.stringify(snapshot);
  } catch {
    // Sequence snapshots are JSON payloads in practice. Keep a bounded
    // fallback so a malformed test/runtime object cannot break rendering.
    return `${snapshot.id}:${snapshot.revision ?? ""}`;
  }
};

function StoryboardPoster({ asset, ready, loadAssetMedia, className = "storyboard-poster" }: { asset?: StoryboardAssetOption; ready: boolean; loadAssetMedia?: ProtectedMediaLoader; className?: string }) {
  const route = asset?.thumbnailUrl ?? asset?.posterUrl ?? (asset?.mediaType === "picture" ? asset.contentUrl : undefined);
  const [source, setSource] = useState<string>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!route || !loadAssetMedia) { setSource(undefined); setFailed(false); return; }
    let active = true;
    let objectUrl: string | undefined;
    setFailed(false);
    void loadAssetMedia(route).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setSource(objectUrl);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [loadAssetMedia, route]);
  if (source) return <span className={`${className} has-output`}><img src={source} alt={asset?.label ? `${asset.label} preview` : "Latest scene output"} /></span>;
  return <span className={`${className} ${ready ? "has-output" : ""}`} aria-label={ready ? "Latest output available" : "No output yet"}>{failed ? "Preview unavailable" : ready ? "Preview ready" : "No output"}</span>;
}

export function StoryboardWorkspace({
  apiClient,
  automationClient,
  assistantCapabilitiesClient,
  selectedStoryboardId,
  initialStoryboard,
  availableAssets = [],
  loadAssetMedia,
  imageGenerationApiClient,
  variationProgramApiClient,
  promptComponents: promptComponentsProp,
  storyboardPlannerClient: storyboardPlannerClientProp,
  drawingPlanClient,
  drawingPlanLlmClient,
  drawingPlanCharacterCatalogClient,
  drawingPlanExecutionScope,
  onStoryboardSelection,
  onStoryboardChange,
  onRunStarted,
  onTemplateSaved,
  onOpenAssistant,
  onAssistantContextChange,
  onOpenQueue,
  onOpenCreate,
  onPlaceOnCanvas,
  onOpenStoryboardOnCanvas,
  getAcceptedStoryboardState,
}: StoryboardWorkspaceProps) {
  const [storyboards, setStoryboards] = useState<SequenceSnapshot[]>([]);
  const [templates, setTemplates] = useState<SequenceTemplate[]>([]);
  const [storyboard, setStoryboard] = useState<SequenceSnapshot | undefined>(initialStoryboard);
  const [selectedItemId, setSelectedItemId] = useState<string>();
  const [mobileDetail, setMobileDetail] = useState(false);
  const [loading, setLoading] = useState(true);
  const [draftDirty, setDraftDirty] = useState(false);
  const [busyScopes, setBusyScopes] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [dialog, setDialog] = useState<DialogMode>();
  const [dialogTitle, setDialogTitle] = useState("New Storyboard");
  const [selectedTemplateId, setSelectedTemplateId] = useState("");
  const [referenceChoice, setReferenceChoice] = useState("");
  const [modelSelections, setModelSelections] = useState<ImageModelSelection[]>([]);
  const [draftModelSelectionId, setDraftModelSelectionId] = useState("");
  const [meteredConfirmation, setMeteredConfirmation] = useState(false);
  const [storyboardPlannerOpen, setStoryboardPlannerOpen] = useState(false);
  const [storyboardPlannerProposal, setStoryboardPlannerProposal] = useState<StoryboardPlannerProposal>();
  const [promptComponents, setPromptComponents] = useState<PromptComponent[]>(promptComponentsProp ?? []);
  const [newVariableKey, setNewVariableKey] = useState("");
  const [newVariableValue, setNewVariableValue] = useState("");
  const [newVariableComponentId, setNewVariableComponentId] = useState("");
  const [newOverrideKey, setNewOverrideKey] = useState("");
  const [newOverrideValue, setNewOverrideValue] = useState("");
  const [newOverrideComponentId, setNewOverrideComponentId] = useState("");
  const [variableKeyDrafts, setVariableKeyDrafts] = useState<Record<string, string>>({});
  const operationKeysRef = useRef(new Map<string, string>());
  const operationFingerprintsRef = useRef(new Map<string, string>());
  const initialStoryboardRef = useRef(initialStoryboard);
  initialStoryboardRef.current = initialStoryboard;
  const initialStoryboardSignature = snapshotSignature(initialStoryboard);
  const lastInitialStoryboardSignatureRef = useRef<string>();
  const storyboardRef = useRef(storyboard);
  storyboardRef.current = storyboard;
  const draftDirtyRef = useRef(false);
  const draftVersionRef = useRef(0);
  const defaultStoryboardPlannerClient = useMemo(() => {
    if (hasCanonicalStoryboardPlanner(apiClient)) return createStoryboardPlannerClient(apiClient);
    return imageGenerationApiClient?.createScenarioDraft ? createStoryboardPlannerClient(imageGenerationApiClient) : undefined;
  }, [apiClient, imageGenerationApiClient]);
  const storyboardPlannerClient = storyboardPlannerClientProp ?? defaultStoryboardPlannerClient;

  const publishWithAuthority = useCallback((next: SequenceSnapshot, authority: SequenceChangeAuthority): PublishResult => {
    const nextRevision = next.revision ?? 0;
    const current = storyboardRef.current;
    const external = initialStoryboardRef.current;
    const shared = getAcceptedStoryboardState?.(next.id).acceptedSnapshot;
    const floorSnapshots = [current, external, shared]
      .filter((candidate): candidate is SequenceSnapshot => candidate?.id === next.id);
    const acceptedSnapshot = floorSnapshots.reduce<SequenceSnapshot | undefined>((highest, candidate) => (
      !highest || (candidate.revision ?? 0) > (highest.revision ?? 0) ? candidate : highest
    ), undefined);
    if (acceptedSnapshot && nextRevision < (acceptedSnapshot.revision ?? 0)) {
      return { accepted: false, reason: "stale_revision", acceptedSnapshot: shared ?? acceptedSnapshot };
    }

    // React state may be batched. Advance the local admission floor before
    // publishing so later async completions cannot regress this identity in
    // the same tick.
    storyboardRef.current = next;
    setStoryboard(next);
    setStoryboards((rows) => [next, ...rows.filter((row) => row.id !== next.id)]);
    setSelectedItemId((current) => current && next.items.some((item) => item.itemId === current) ? current : next.items[0]?.itemId);
    onStoryboardChange?.(next, { authority });
    if (authority === "canonical") onStoryboardSelection?.(next);
    return { accepted: true, snapshot: next };
  }, [getAcceptedStoryboardState, onStoryboardChange, onStoryboardSelection]);

  const publishCanonical = useCallback((next: SequenceSnapshot): PublishResult => publishWithAuthority(next, "canonical"), [publishWithAuthority]);
  const publishDraft = useCallback((next: SequenceSnapshot): PublishResult => publishWithAuthority(next, "draft"), [publishWithAuthority]);

  const acceptedCanonicalFor = useCallback((candidate: SequenceSnapshot): SequenceSnapshot => {
    const shared = getAcceptedStoryboardState?.(candidate.id).acceptedSnapshot;
    if (shared?.id === candidate.id && (shared.revision ?? 0) >= (candidate.revision ?? 0)) return shared;
    return candidate;
  }, [getAcceptedStoryboardState]);

  const markDraftDirty = useCallback(() => {
    draftVersionRef.current += 1;
    draftDirtyRef.current = true;
    setDraftDirty(true);
  }, []);

  const clearDraftDirty = useCallback(() => {
    draftDirtyRef.current = false;
    setDraftDirty(false);
  }, []);

  const rebaseDirtyDraft = useCallback((accepted: SequenceSnapshot, local: SequenceSnapshot): DirtyRebaseResult => {
    if (local.id !== accepted.id) return { ok: false, reason: "structure_changed", accepted, missingLocalItemIds: local.items.map((item) => item.itemId) };
    const localItems = new Map(local.items.map((item) => [item.itemId, item]));
    const acceptedIds = new Set(accepted.items.map((item) => item.itemId));
    const missingLocalItemIds = local.items.map((item) => item.itemId).filter((itemId) => !acceptedIds.has(itemId));
    if (missingLocalItemIds.length) return { ok: false, reason: "structure_changed", accepted, missingLocalItemIds };
    const items = accepted.items.map((item) => {
      const draft = localItems.get(item.itemId);
      if (!draft) return item;
      return {
        ...item,
        title: draft.title,
        description: draft.description,
        visualPrompt: draft.visualPrompt,
        negativePrompt: draft.negativePrompt,
        speaker: draft.speaker,
        dialogue: draft.dialogue,
        placement: draft.placement,
        durationSeconds: draft.durationSeconds,
        mediaKind: draft.mediaKind,
        referenceBindings: draft.referenceBindings,
        variableBindings: draft.variableBindings,
        bindings: draft.bindings,
        // Preserve server-owned per-scene metadata from the accepted
        // snapshot. Only carry the explicitly editable variable override
        // maps from the local draft; replacing the entire envelope would
        // resurrect stale Assistant/output lineage during a CAS rebase.
        overrides: (() => {
          const next = { ...(item.overrides ?? {}) };
          variableOverrideKeys.forEach((key) => {
            if (isRecord(draft.overrides?.[key])) next[key] = draft.overrides[key];
          });
          return next;
        })(),
      };
    });
    return { ok: true, snapshot: { ...accepted, imageModelSelectionId: local.imageModelSelectionId, character: local.character, provenance: local.provenance, variables: globalVariablesFor(local), variableBindings: local.variableBindings, bindings: local.bindings, items } };
  }, []);

  const stageDirtyDraft = useCallback((candidate: SequenceSnapshot, local = storyboardRef.current): SequenceSnapshot | undefined => {
    if (!local) return undefined;
    const rebased = rebaseDirtyDraft(acceptedCanonicalFor(candidate), local);
    if (!rebased.ok) {
      setError("An edited scene changed structure elsewhere. Keep this draft open and reconcile the missing scene before saving.");
      return undefined;
    }
    const published = publishDraft(rebased.snapshot);
    if (!published.accepted) {
      setError("The Storyboard advanced while this draft was reconciling. Open the latest scene before saving.");
      return undefined;
    }
    return published.snapshot;
  }, [acceptedCanonicalFor, publishDraft, rebaseDirtyDraft]);

  const saveDraftIfNeeded = useCallback(async (source = storyboardRef.current): Promise<SequenceSnapshot | undefined> => {
    if (!source) return undefined;
    if (!draftDirtyRef.current) {
      const canonical = acceptedCanonicalFor(source);
      const saveSelection = modelSelections.find((selection) => selection.imageModelSelectionId === canonical.imageModelSelectionId);
      // A pre-existing Storyboard may have been authored with a negative
      // prompt before a native selection was chosen. Clear that unsupported
      // field at the same CAS boundary before allowing generation to proceed.
      const nativeSelection = selectionOmitsNegativePrompt(saveSelection);
      const nativeItems = nativeSelection ? canonical.items.map(nativeSafeItem) : canonical.items;
      const nativeCommonPresets = nativeSelection ? nativeSafeControls(canonical.commonPresets) : canonical.commonPresets;
      const nativeCommonOverrides = nativeSelection ? nativeSafeControls(canonical.commonOverrides) : canonical.commonOverrides;
      const needsNativeSanitization = nativeSelection && (
        JSON.stringify(nativeItems) !== JSON.stringify(canonical.items)
        || JSON.stringify(nativeCommonPresets) !== JSON.stringify(canonical.commonPresets)
        || JSON.stringify(nativeCommonOverrides) !== JSON.stringify(canonical.commonOverrides)
      );
      if (needsNativeSanitization) {
        const saved = await apiClient.updateSequence(canonical.id, {
          revision: canonical.revision,
          imageModelSelectionId: canonical.imageModelSelectionId,
          character: canonical.character,
          provenance: canonical.provenance,
          variables: canonical.variables,
          variableBindings: canonical.variableBindings,
          bindings: canonical.bindings,
          commonPresets: nativeCommonPresets,
          commonOverrides: nativeCommonOverrides,
          items: nativeItems,
        });
        const published = publishCanonical(saved);
        if (!published.accepted) return published.acceptedSnapshot;
        clearDraftDirty();
        return published.snapshot;
      }
      if (canonical !== source) publishCanonical(canonical);
      return canonical;
    }
    const staged = stageDirtyDraft(source, source);
    if (!staged) return undefined;
    const versionAtStart = draftVersionRef.current;
    const saveSelection = modelSelections.find((selection) => selection.imageModelSelectionId === staged.imageModelSelectionId);
    // Keep the editable draft in memory, but do not persist a negative prompt
    // into a native cloud image operation that cannot accept that field.
    const nativeSelection = selectionOmitsNegativePrompt(saveSelection);
    const wireItems = nativeSelection
      ? staged.items.map(nativeSafeItem)
      : staged.items;
    const saved = await apiClient.updateSequence(staged.id, {
      revision: staged.revision,
      imageModelSelectionId: staged.imageModelSelectionId,
      character: staged.character,
      provenance: staged.provenance,
      variables: staged.variables,
      variableBindings: staged.variableBindings,
      bindings: staged.bindings,
      ...(nativeSelection ? {
        commonPresets: nativeSafeControls(staged.commonPresets),
        commonOverrides: nativeSafeControls(staged.commonOverrides),
      } : {}),
      items: wireItems,
    });
    if (draftDirtyRef.current && draftVersionRef.current !== versionAtStart) {
      // A keystroke landed while the CAS request was in flight.  Never
      // publish that stale response over the newer local draft; retry against
      // the latest rendered snapshot instead.
      const latest = storyboardRef.current;
      if (!latest) throw new Error("Scene changed while saving. Please try again.");
      const rebased = stageDirtyDraft(saved, latest);
      return rebased ? saveDraftIfNeeded(rebased) : undefined;
    }
    // Publish only the server response after the CAS succeeds.  A failed
    // save leaves the local draft dirty and therefore protected from polls or
    // another domain mutation.
    const published = publishCanonical(saved);
    if (!published.accepted) {
      const accepted = published.acceptedSnapshot;
      if (!accepted) return undefined;
      publishCanonical(accepted);
      clearDraftDirty();
      return accepted;
    }
    clearDraftDirty();
    return published.snapshot;
  }, [acceptedCanonicalFor, apiClient, clearDraftDirty, modelSelections, publishCanonical, stageDirtyDraft]);

  /**
   * 保存する作画計画の各ページへ対応する正式 Sequence 項目 `sqi_<page_id>`
   * を用意する。旧 6 画像の生成は経由しない。先に下書きを保存してから
   * (saveDraftIfNeeded と同じ正式 CAS 境界)、不足分だけを追加して
   * publishCanonical で親の canonical revision へ反映する。既存項目は
   * 作り直さず、ページが無ければ何もしない。保存側は返された revision を
   * 計画保存の CAS に使う。失敗時は例外で返し、呼び出し元が保存を止めずに
   * 残件として扱う。
   */
  const ensureDrawingPlanPageItems = useCallback(async (
    pages: Array<{ id: string; ordinal: number }>,
  ): Promise<DrawingPlanPageItemsEnsureResult> => {
    const saved = await saveDraftIfNeeded();
    if (!saved) throw new Error("Storyboard を保存できませんでした。ページ項目の対応付けを中断します。");
    const { toCreate, invalidPageIds } = drawingPlanPageItemsToEnsure(
      saved.items.map((item) => item.itemId),
      pages,
    );
    if (invalidPageIds.length > 0) {
      throw new Error(`ページ ID ${invalidPageIds.join("、")} は Sequence 項目 ID (sqi_<page_id>) に使えません。`);
    }
    if (toCreate.length === 0) return { addedItemIds: [], sequenceRevision: saved.revision ?? 0 };
    const saveSelection = modelSelections.find((selection) => selection.imageModelSelectionId === saved.imageModelSelectionId);
    const nativeSelection = selectionOmitsNegativePrompt(saveSelection);
    const nextItems = [
      ...(nativeSelection ? saved.items.map(nativeSafeItem) : saved.items),
      ...toCreate.map(({ pageId, ordinal }) => ({
        ...emptyScene(ordinal),
        itemId: `sqi_${pageId}`,
        title: `作画計画 ${ordinal}ページ`,
      })),
    ];
    const updated = await apiClient.updateSequence(saved.id, {
      revision: saved.revision,
      imageModelSelectionId: saved.imageModelSelectionId,
      character: saved.character,
      provenance: saved.provenance,
      variables: saved.variables,
      variableBindings: saved.variableBindings,
      bindings: saved.bindings,
      ...(nativeSelection
        ? {
            commonPresets: nativeSafeControls(saved.commonPresets),
            commonOverrides: nativeSafeControls(saved.commonOverrides),
          }
        : {}),
      items: nextItems,
    });
    const published = publishCanonical(updated);
    if (!published.accepted) {
      const accepted = published.acceptedSnapshot;
      if (!accepted) throw new Error("ページ項目の対応付けを保存できませんでした (Sequence が変更されています)。");
      publishCanonical(accepted);
      return { addedItemIds: toCreate.map((item) => item.itemId), sequenceRevision: accepted.revision ?? 0 };
    }
    return { addedItemIds: toCreate.map((item) => item.itemId), sequenceRevision: published.snapshot.revision ?? 0 };
  }, [saveDraftIfNeeded, apiClient, modelSelections, publishCanonical]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(undefined);
    const load = async () => {
      // An explicit deep link must not wait for the whole landing list: the
      // list and the board are independent reads, and a slow or failed list
      // must never hide or discard the board that was asked for.
      if (!initialStoryboardRef.current && selectedStoryboardId) {
        const listTask = Promise.all([apiClient.listSequences(), apiClient.listTemplates()]).then(([rows, templateRows]) => {
          if (!active) return;
          setStoryboards(rows.filter((row) => !row.archivedAt && row.status !== "archived"));
          setTemplates(templateRows);
        });
        try {
          const selected = await apiClient.getSequence(selectedStoryboardId);
          if (!active) return;
          if (!draftDirtyRef.current) {
            setStoryboard(selected);
            setSelectedItemId(selected.items[0]?.itemId);
            onStoryboardSelection?.(selected);
          }
        } catch (reason: unknown) {
          if (!active) return;
          if (!draftDirtyRef.current) {
            setStoryboard(undefined);
            setSelectedItemId(undefined);
          }
          setError(errorMessage(reason, "Storyboards could not be loaded."));
          setLoading(false);
          void listTask.catch(() => undefined);
          return;
        }
        try {
          await listTask;
        } catch (reason: unknown) {
          if (active) setError(errorMessage(reason, "Storyboards could not be loaded."));
        } finally {
          if (active) setLoading(false);
        }
        return;
      }
      try {
        const [rows, templateRows] = await Promise.all([apiClient.listSequences(), apiClient.listTemplates()]);
        if (!active) return;
        setStoryboards(rows.filter((row) => !row.archivedAt && row.status !== "archived"));
        setTemplates(templateRows);
        // A refresh is allowed to update the landing list, but must never
        // replace an in-progress local scene draft.  The explicit leave path
        // saves (or stays on error) before selection changes.
        if (draftDirtyRef.current) return;
        // Listing is deliberately not selection. Only an explicit prop/deep
        // link may hydrate a Storyboard, and a missing ID never falls back.
        const explicitInitial = initialStoryboardRef.current;
        if (explicitInitial) {
          setStoryboard(explicitInitial);
          setSelectedItemId((current) => current ?? explicitInitial.items[0]?.itemId);
        } else {
          setStoryboard(undefined);
          setSelectedItemId(undefined);
        }
      } catch (reason: unknown) {
        if (!active) return;
        if (!draftDirtyRef.current) {
          setStoryboard(undefined);
          setSelectedItemId(undefined);
        }
        setError(errorMessage(reason, "Storyboards could not be loaded."));
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => { active = false; };
    // initialStoryboard is read through its ref on purpose: after a deep-link
    // load the parent echoes the same board back as initialStoryboard, and
    // keying on its id would cancel the in-flight list read and reload the
    // whole landing list ("Loading Storyboards…" twice).  Later prop
    // snapshots are applied by the initialStoryboard effect below.
  }, [apiClient, onStoryboardSelection, selectedStoryboardId]);

  useEffect(() => {
    const incoming = initialStoryboard;
    if (!incoming || draftDirtyRef.current) return;
    if (lastInitialStoryboardSignatureRef.current === initialStoryboardSignature) return;

    const current = storyboardRef.current;
    const incomingRevision = incoming.revision ?? 0;
    const currentRevision = current?.revision ?? 0;
    // Never let a stale parent prop roll a newer local/server snapshot back.
    if (current && current.id === incoming.id && incomingRevision < currentRevision) return;

    lastInitialStoryboardSignatureRef.current = initialStoryboardSignature;
    storyboardRef.current = incoming;
    setStoryboard(incoming);
    setStoryboards((rows) => [incoming, ...rows.filter((row) => row.id !== incoming.id)]);
    setSelectedItemId((currentId) => currentId && incoming.items.some((item) => item.itemId === currentId) ? currentId : incoming.items[0]?.itemId);
  }, [initialStoryboard, initialStoryboardSignature]);

  useEffect(() => {
    if (!imageGenerationApiClient?.getImageGenerationCatalog) return;
    let active = true;
    void imageGenerationApiClient.getImageGenerationCatalog().then((catalog) => {
      if (!active) return;
      setModelSelections(catalog.selections);
      const defaultId = typeof catalog.defaults.image_model_selection_id === "string" ? catalog.defaults.image_model_selection_id : "";
      const preferredFamily = catalog.preferredProviderFamily === "chatgpt_browser" || catalog.preferredProviderFamily === "openai"
        ? "chatgpt"
        : catalog.preferredProviderFamily === "gemini_browser" || catalog.preferredProviderFamily === "google"
          ? "gemini"
          : catalog.preferredProviderFamily;
      const preferredDefault = preferredFamily
        ? catalog.providerDefaults?.[preferredFamily]
          ?? catalog.selections.find((item) => item.providerFamily === preferredFamily && item.transport === "browser" && item.defaultForProvider === true)?.imageModelSelectionId
        : undefined;
      setDraftModelSelectionId((current) => current || preferredDefault || defaultId || catalog.selections.find((item) => item.available)?.imageModelSelectionId || "");
    }).catch(() => { if (active) setModelSelections([]); });
    return () => { active = false; };
  }, [imageGenerationApiClient]);

  useEffect(() => {
    // A different server selection starts a new operation context. Consent
    // must never carry over from the previous model.
    setMeteredConfirmation(false);
  }, [storyboard?.imageModelSelectionId]);

  useEffect(() => {
    if (promptComponentsProp) setPromptComponents(promptComponentsProp.filter((item) => item.status === "active"));
    if (!variationProgramApiClient) return;
    let active = true;
    void variationProgramApiClient.listComponents({ status: "active", includeRevisions: true }).then((items) => {
      if (!active) return;
      setPromptComponents(items.filter((item) => item.status === "active" && Boolean(item.latestRevisionId)));
    }).catch(() => {
      // Component bindings remain editable as opaque identities even when the
      // optional library endpoint is unavailable.
    });
    return () => { active = false; };
  }, [promptComponentsProp, variationProgramApiClient]);

  const selectedItem = useMemo(() => storyboard?.items.find((item) => item.itemId === selectedItemId), [selectedItemId, storyboard]);
  const selectedIndex = selectedItem ? storyboard?.items.findIndex((item) => item.itemId === selectedItem.itemId) ?? -1 : -1;
  const selectedModel = useMemo(
    () => modelSelections.find((selection) => selection.imageModelSelectionId === storyboard?.imageModelSelectionId),
    [modelSelections, storyboard?.imageModelSelectionId],
  );
  const meteredSelectionRequired = selectionRequiresMeteredConfirmation(selectedModel);
  const negativePromptUnsupported = selectionOmitsNegativePrompt(selectedModel);
  const scopeBusy = (scope: string) => busyScopes.has(scope);

  useEffect(() => {
    const current = storyboardRef.current;
    const scene = current?.items.find((item) => item.itemId === selectedItemId);
    onAssistantContextChange?.(current && scene ? { storyboard: current, scene } : undefined);
  }, [onAssistantContextChange, selectedItemId, storyboard]);

  const pollStoryboardId = storyboard?.id;
  const pollHasActiveRun = Boolean(storyboard?.items.some((item) => item.runs.some((run) => {
    const status = run.status.toLowerCase();
    return !terminalSuccess.has(status) && !terminalFailure.has(status);
  })));
  // Latest callbacks for the poll loop.  Reading them through a ref keeps the
  // effect keyed only on the storyboard id / active-run flag, so a parent
  // re-render (new callback identity) or a canonical publish (new storyboard
  // object) does not tear down the chain and reset the backoff.
  const sequencePollRef = useRef({ getAcceptedStoryboardState, publishCanonical });
  sequencePollRef.current = { getAcceptedStoryboardState, publishCanonical };

  useEffect(() => {
    if (!pollStoryboardId || !pollHasActiveRun || draftDirty || busyScopes.size > 0) return;
    const storyboardId = pollStoryboardId;
    let cancelled = false;
    let timer: number | undefined;
    let delay = SEQUENCE_POLL_BASE_DELAY_MS;
    const schedule = () => { timer = window.setTimeout(() => void tick(), delay); };
    const tick = async () => {
      const startedAdmission = sequencePollRef.current.getAcceptedStoryboardState?.(storyboardId);
      try {
        // A single request in flight at a time: the next poll is scheduled
        // only after this one settles.
        const latest = await apiClient.getSequence(storyboardId);
        delay = SEQUENCE_POLL_BASE_DELAY_MS;
        // The response may have raced with a keystroke after the poll was
        // scheduled.  Check the ref at commit time, not only when starting
        // the poll, so editable fields can never be clobbered.
        if (!cancelled && !draftDirtyRef.current) {
          const currentAdmission = sequencePollRef.current.getAcceptedStoryboardState?.(storyboardId);
          const admissionChanged = Boolean(startedAdmission && currentAdmission
            && (currentAdmission.epoch !== startedAdmission.epoch || currentAdmission.activeStoryboardId !== storyboardId));
          if (!admissionChanged) sequencePollRef.current.publishCanonical(latest);
        }
      } catch {
        // Keep the canonical queued receipt visible and retry with a bounded
        // exponential backoff (e.g. while the API is restarting and the proxy
        // answers 502).
        delay = Math.min(delay * 2, SEQUENCE_POLL_MAX_DELAY_MS);
      }
      // When every run is terminal the published snapshot flips
      // pollHasActiveRun to false and the cleanup below stops the chain.
      if (!cancelled) schedule();
    };
    schedule();
    return () => { cancelled = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [apiClient, busyScopes.size, draftDirty, pollHasActiveRun, pollStoryboardId]);

  const runMutation = async (scope: string, action: (saved: SequenceSnapshot) => Promise<SequenceSnapshot>, success: string, options: { saveDraft?: boolean; onRunStarted?: (runId: string) => void; resetMeteredConfirmation?: boolean } = {}): Promise<boolean> => {
    if (scopeBusy(scope)) return false;
    setBusyScopes((current) => new Set(current).add(scope));
    setError(undefined); setNotice(undefined);
    try {
      const current = storyboardRef.current;
      if (!current) throw new Error("No Storyboard is open.");
      const saved = options.saveDraft === false ? current : await saveDraftIfNeeded(current);
      if (!saved) return false;
      const versionAtActionStart = draftVersionRef.current;
      const next = await action(saved);
      // Arm every newly allocated canonical Run before publishing the
      // snapshot. Restore/poll paths do not pass this callback and therefore
      // remain permanently silent in the shared App observer.
      newlyStartedRunIds(saved, next).forEach((runId) => options.onRunStarted?.(runId));
      if (draftDirtyRef.current && draftVersionRef.current !== versionAtActionStart) {
        // The server mutation may have completed, but a newer local edit won
        // the race. Rebase those editable fields onto the returned revision so
        // the next explicit save has a valid CAS token instead of dead-ending
        // on the pre-action revision.
        if (!stageDirtyDraft(next)) return false;
        setError("Scene changed while the request was in progress. Save the draft before retrying.");
        return false;
      }
      const published = publishCanonical(next);
      if (!published.accepted) {
        if (!published.acceptedSnapshot) return false;
        publishCanonical(published.acceptedSnapshot);
      }
      operationKeysRef.current.delete(scope);
      setNotice(success);
      return true;
    } catch (reason: unknown) {
      // Generate-all persists each successfully queued scene before moving to
      // the next one.  A later failure can therefore advance the server
      // revision even though the request returned an error (for example, a
      // response loss after the first scene).  Re-read that canonical receipt
      // before exposing the retry affordance so the next attempt carries the
      // new CAS token.  Keep the operation key in operationKeysRef until a
      // successful retry reconciles it; the server uses that key per scene to
      // skip items that were already committed.
      const recoveryId = storyboardRef.current?.id;
      if (recoveryId) {
        try {
          const latest = await apiClient.getSequence(recoveryId);
          if (draftDirtyRef.current) stageDirtyDraft(latest);
          else publishCanonical(acceptedCanonicalFor(latest));
        } catch {
          // Preserve the original mutation error when the recovery read also
          // fails.  The user can still retry once the server is reachable.
        }
      }
      setError(errorMessage(reason, "The Storyboard request could not be completed."));
      return false;
    } finally {
      if (options.resetMeteredConfirmation) setMeteredConfirmation(false);
      setBusyScopes((current) => { const next = new Set(current); next.delete(scope); return next; });
    }
  };

  const operationKey = (scope: string): string => {
    const existing = operationKeysRef.current.get(scope);
    if (existing) return existing;
    const key = `storyboard-ui-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    operationKeysRef.current.set(scope, key);
    return key;
  };

  const openStoryboard = async (row: SequenceSnapshot) => {
    const scope = `open:${row.id}`;
    if (scopeBusy(scope)) return;
    setBusyScopes((current) => new Set(current).add(scope));
    setError(undefined);
    try {
      await saveDraftIfNeeded();
      if (draftDirtyRef.current) return;
      const versionAtActionStart = draftVersionRef.current;
      const selected = await apiClient.getSequence(row.id);
      if (draftDirtyRef.current && draftVersionRef.current !== versionAtActionStart) {
        setError("Scene changed while the request was in progress. Save the draft before retrying.");
        return;
      }
      publishCanonical(selected);
      setMobileDetail(false);
    } catch (reason: unknown) {
      setError(errorMessage(reason, "That Storyboard could not be opened."));
    } finally {
      setBusyScopes((current) => { const next = new Set(current); next.delete(scope); return next; });
    }
  };

  const leaveToStoryboardList = async () => {
    if (scopeBusy("leave-storyboard")) return;
    setBusyScopes((current) => new Set(current).add("leave-storyboard"));
    setError(undefined);
    try {
      await saveDraftIfNeeded();
      if (draftDirtyRef.current) return;
      setStoryboard(undefined);
      setSelectedItemId(undefined);
      onStoryboardSelection?.(undefined);
      setMobileDetail(false);
    } catch (reason: unknown) {
      // Keep the editor open when the CAS save fails; silently discarding a
      // draft while navigating back to the list is not recoverable.
      setError(errorMessage(reason, "Scene changes could not be saved."));
    } finally {
      setBusyScopes((current) => { const next = new Set(current); next.delete("leave-storyboard"); return next; });
    }
  };

  const createStoryboard = async () => {
    const title = dialogTitle.trim();
    if (!title || scopeBusy("new")) return;
    setBusyScopes((current) => new Set(current).add("new"));
    setError(undefined);
    try {
      const imageModelSelectionId = draftModelSelectionId || undefined;
      const fingerprint = JSON.stringify({ title, imageModelSelectionId, items: [emptyScene(1)] });
      if (operationFingerprintsRef.current.get("new") !== fingerprint) operationKeysRef.current.delete("new");
      operationFingerprintsRef.current.set("new", fingerprint);
      const created = await apiClient.createSequence({ title, imageModelSelectionId, items: [emptyScene(1)], operationIdempotencyKey: operationKey("new") });
      publishCanonical(created);
      // A successful intent is complete. The next explicit New Storyboard
      // action must receive a fresh key, while a response-loss retry keeps
      // the key retained by operationKeysRef.
      operationKeysRef.current.delete("new");
      operationFingerprintsRef.current.delete("new");
      setDialog(undefined);
      setMobileDetail(false);
      setNotice("Storyboard created.");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Storyboard could not be created."));
    } finally {
      setBusyScopes((current) => { const next = new Set(current); next.delete("new"); return next; });
    }
  };

  const instantiateTemplate = async () => {
    if (!selectedTemplateId || scopeBusy("template")) return;
    setBusyScopes((current) => new Set(current).add("template"));
    setError(undefined);
    try {
      const title = dialogTitle.trim() || undefined;
      const fingerprint = JSON.stringify({ templateId: selectedTemplateId, title });
      if (operationFingerprintsRef.current.get("template") !== fingerprint) operationKeysRef.current.delete("template");
      operationFingerprintsRef.current.set("template", fingerprint);
      const created = await apiClient.instantiateTemplate(selectedTemplateId, { title, operationIdempotencyKey: operationKey("template") });
      publishCanonical(created);
      operationKeysRef.current.delete("template");
      operationFingerprintsRef.current.delete("template");
      setDialog(undefined);
      setNotice("Storyboard created from template.");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "The template could not be opened."));
    } finally {
      setBusyScopes((current) => { const next = new Set(current); next.delete("template"); return next; });
    }
  };

  const updateSelectedItem = (patch: Partial<SequenceItem>) => {
    const local = storyboardRef.current;
    if (!local || !selectedItem) return;
    const canonical = acceptedCanonicalFor(local);
    const rebased = draftDirtyRef.current ? rebaseDirtyDraft(canonical, local) : { ok: true as const, snapshot: canonical };
    if (!rebased.ok || !rebased.snapshot.items.some((item) => item.itemId === selectedItem.itemId)) {
      setError("The selected scene changed structure elsewhere. Keep this draft open and reconcile before editing.");
      return;
    }
    markDraftDirty();
    publishDraft({
      ...rebased.snapshot,
      provenance: markStoryboardItemHumanEdited(rebased.snapshot.provenance, selectedItem.itemId),
      items: rebased.snapshot.items.map((item) => item.itemId === selectedItem.itemId ? { ...item, ...patch } : item),
    });
  };

  const updateStoryboardCharacter = (character: Record<string, unknown>) => {
    const local = storyboardRef.current;
    if (!local) return;
    const canonical = acceptedCanonicalFor(local);
    const rebased = draftDirtyRef.current ? rebaseDirtyDraft(canonical, local) : { ok: true as const, snapshot: canonical };
    if (!rebased.ok) {
      setError("The Storyboard changed structure elsewhere. Keep this draft open and reconcile before editing Character context.");
      return;
    }
    markDraftDirty();
    publishDraft({ ...rebased.snapshot, character: { ...character } });
  };

  const updateStoryboardVariables = (variables: SequenceVariables) => {
    const local = storyboardRef.current;
    if (!local) return;
    const canonical = acceptedCanonicalFor(local);
    const rebased = draftDirtyRef.current ? rebaseDirtyDraft(canonical, local) : { ok: true as const, snapshot: canonical };
    if (!rebased.ok) {
      setError("The Storyboard changed structure elsewhere. Keep this draft open and reconcile before editing variables.");
      return;
    }
    markDraftDirty();
    // Canonicalize every edited global map into ``variables``.  Keeping an
    // older alias alongside it would let the Sequence merge order win with a
    // stale component identity on the next compile.
    publishDraft({ ...rebased.snapshot, variables, variableBindings: {}, bindings: {} });
  };

  const updateGlobalVariable = (key: string, value: SequenceVariableValue) => {
    const current = storyboardRef.current;
    if (!current) return;
    updateStoryboardVariables({ ...globalVariablesFor(current), [key]: value });
  };

  const renameGlobalVariable = (currentKey: string, rawNextKey: string) => {
    const nextKey = rawNextKey.trim();
    const current = storyboardRef.current;
    const currentVariables = current ? globalVariablesFor(current) : {};
    if (!variableKeyPattern.test(nextKey) || nextKey === currentKey || currentVariables[nextKey] !== undefined) return;
    if (!current) return;
    const variables: SequenceVariables = {};
    Object.entries(currentVariables).forEach(([key, value]) => { variables[key === currentKey ? nextKey : key] = value; });
    setVariableKeyDrafts((drafts) => { const next = { ...drafts }; delete next[currentKey]; return next; });
    updateStoryboardVariables(variables);
  };

  const removeGlobalVariable = (key: string) => {
    const current = storyboardRef.current;
    if (!current) return;
    const variables = Object.fromEntries(Object.entries(globalVariablesFor(current)).filter(([candidate]) => candidate !== key));
    updateStoryboardVariables(variables);
    setVariableKeyDrafts((drafts) => { const next = { ...drafts }; delete next[key]; return next; });
  };

  const componentForChoice = (choice: string): PromptComponent | undefined => promptComponents.find((component) => component.componentId === choice || component.latestRevisionId === choice);
  const choiceForBinding = (value: SequenceVariableValue): string => {
    if (!isRecord(value)) return "";
    const componentId = componentIdFor(value);
    const componentRevisionId = componentRevisionIdFor(value);
    return promptComponents.find((component) => component.componentId === componentId || component.latestRevisionId === componentRevisionId)?.latestRevisionId ?? componentRevisionId ?? componentId ?? "";
  };

  const bindGlobalVariable = (key: string, choice: string) => {
    const component = componentForChoice(choice);
    const previous = storyboardRef.current ? globalVariablesFor(storyboardRef.current)[key] : undefined;
    if (component) updateGlobalVariable(key, componentBindingFor(component, previous));
    else {
      const current = storyboardRef.current ? globalVariablesFor(storyboardRef.current)[key] : undefined;
      updateGlobalVariable(key, typeof current === "string" ? current : bindingTextFor(current ?? ""));
    }
  };

  const addGlobalVariable = () => {
    const key = newVariableKey.trim();
    const current = storyboardRef.current;
    const currentVariables = current ? globalVariablesFor(current) : {};
    if (!current || !variableKeyPattern.test(key) || Object.prototype.hasOwnProperty.call(currentVariables, key)) return;
    const component = componentForChoice(newVariableComponentId);
    updateStoryboardVariables({ ...currentVariables, [key]: component ? componentBindingFor(component) : newVariableValue });
    setNewVariableKey("");
    setNewVariableValue("");
    setNewVariableComponentId("");
  };

  const updateSelectedVariableOverrides = (variables: SequenceVariables) => {
    const local = storyboardRef.current;
    const scene = local?.items.find((item) => item.itemId === selectedItemId);
    if (!local || !scene) return;
    updateSelectedItem({ overrides: withVariableOverrides(scene, variables) });
  };

  const bindSceneVariable = (key: string, choice: string) => {
    const component = componentForChoice(choice);
    const current = selectedItem ? variableOverridesFor(selectedItem)[key] : undefined;
    const nextValue = component ? componentBindingFor(component, current) : typeof current === "string" ? current : bindingTextFor(current ?? "");
    if (!selectedItem) return;
    updateSelectedVariableOverrides({ ...variableOverridesFor(selectedItem), [key]: nextValue });
  };

  const addSceneVariableOverride = () => {
    if (!selectedItem) return;
    const key = newOverrideKey.trim();
    if (!variableKeyPattern.test(key) || Object.prototype.hasOwnProperty.call(variableOverridesFor(selectedItem), key)) return;
    const component = componentForChoice(newOverrideComponentId);
    updateSelectedVariableOverrides({ ...variableOverridesFor(selectedItem), [key]: component ? componentBindingFor(component) : newOverrideValue });
    setNewOverrideKey("");
    setNewOverrideValue("");
    setNewOverrideComponentId("");
  };

  const removeSceneVariableOverride = (key: string) => {
    if (!selectedItem) return;
    updateSelectedVariableOverrides(Object.fromEntries(Object.entries(variableOverridesFor(selectedItem)).filter(([candidate]) => candidate !== key)));
  };

  const updateStoryboardModelSelection = (imageModelSelectionId: string | undefined) => {
    const local = storyboardRef.current;
    if (!local) return;
    const canonical = acceptedCanonicalFor(local);
    const rebased = draftDirtyRef.current ? rebaseDirtyDraft(canonical, local) : { ok: true as const, snapshot: canonical };
    if (!rebased.ok) {
      setError("An edited scene changed structure elsewhere. Keep this draft open and reconcile before changing the model.");
      return;
    }
    markDraftDirty();
    publishDraft({ ...rebased.snapshot, imageModelSelectionId });
  };

  const saveSelectedItem = () => {
    if (!storyboard || !selectedItem) return;
    void runMutation(`save:${selectedItem.itemId}`, async (current) => current, "Scene saved.");
  };

  const addReference = () => {
    if (!selectedItem || !referenceChoice) return;
    const option = availableAssets.find((item) => item.assetId === referenceChoice);
    if (!option || referencesFor(selectedItem).some((binding) => binding.assetId === option.assetId)) return;
    const binding: SequenceReferenceBinding = {
      sourceType: option.outputVersionId ? "output_version" : "asset",
      sourceId: option.outputVersionId ?? option.assetId,
      assetId: option.assetId,
      outputVersionId: option.outputVersionId,
      sourceChecksum: option.checksum,
      label: option.label,
    };
    updateSelectedItem({ referenceBindings: [...referencesFor(selectedItem), binding] });
    setReferenceChoice("");
  };

  const generateItem = (regenerate: boolean, target = selectedItem) => {
    if (!storyboard || !target) return;
    const selection = modelSelections.find((item) => item.imageModelSelectionId === storyboard.imageModelSelectionId);
    const requiresMetered = selectionRequiresMeteredConfirmation(selection);
    if (requiresMetered && !meteredConfirmation) {
      setError("Confirm metered generation for this operation before continuing.");
      return;
    }
    const scope = `${regenerate ? "regenerate" : "generate"}:${target.itemId}`;
    void runMutation(scope, async (saved) => {
      const savedItem = saved.items.find((item) => item.itemId === target.itemId);
      if (!savedItem) throw new Error("The selected scene changed before generation.");
      const input = {
        // Keep Prompt Component identities structured.  The server resolves
        // this merged map at compile time; no component template text is
        // pasted into the editable scene prompt.
        variables: variablesForScene(saved, savedItem),
        inputAssetIds: referencesFor(savedItem).map((binding) => binding.assetId).filter((value): value is string => Boolean(value)),
        operationIdempotencyKey: operationKey(scope),
        revision: saved.revision,
        ...(requiresMetered ? { acceptMeteredGeneration: true } : {}),
      };
      return regenerate ? apiClient.regenerateItem(saved.id, savedItem.itemId, input) : apiClient.generateItem(saved.id, savedItem.itemId, input);
    }, regenerate ? "A new output version was queued; previous versions are retained." : "Scene queued.", { onRunStarted, resetMeteredConfirmation: requiresMetered });
  };

  const ensureQuickStartStoryboard = async (input: { title: string; imageModelSelectionId: string }) => {
    const fingerprint = JSON.stringify({ title: input.title, imageModelSelectionId: input.imageModelSelectionId, source: "quick-start" });
    if (operationFingerprintsRef.current.get("quick-start") !== fingerprint) operationKeysRef.current.delete("quick-start");
    operationFingerprintsRef.current.set("quick-start", fingerprint);
    const created = await apiClient.createSequence({
      title: input.title,
      imageModelSelectionId: input.imageModelSelectionId,
      items: [emptyScene(1)],
      operationIdempotencyKey: operationKey("quick-start"),
    });
    operationKeysRef.current.delete("quick-start");
    operationFingerprintsRef.current.delete("quick-start");
    return created;
  };

  const automationPanel = (
    <StoryboardAutomationPanel
      storyboard={storyboard}
      client={automationClient}
      assistantCapabilitiesClient={assistantCapabilitiesClient}
      modelSelections={modelSelections}
      onOpenQueue={onOpenQueue}
      saveDraft={async () => {
        const saved = await saveDraftIfNeeded();
        return saved ? { ...saved, variables: globalVariablesFor(saved) } : undefined;
      }}
      ensureStoryboard={storyboard ? undefined : ensureQuickStartStoryboard}
      onReady={(snapshot) => { publishCanonical(snapshot); }}
      onError={setError}
      onImageModelChange={(imageModelSelectionId) => {
        if (storyboard) updateStoryboardModelSelection(imageModelSelectionId);
        else setDraftModelSelectionId(imageModelSelectionId);
      }}
      canStart={!storyboard || !meteredSelectionRequired || meteredConfirmation}
      refresh={async () => {
        const id = storyboardRef.current?.id;
        if (!id) return;
        const latest = await apiClient.getSequence(id);
        if (storyboardRef.current?.id === id && !draftDirtyRef.current) publishCanonical(latest);
      }}
    />
  );

  const duplicateStoryboard = async () => {
    if (!storyboard) return;
    const fallback = (current: SequenceSnapshot) => apiClient.createSequence({
      title: `${current.title} copy`,
      summary: current.summary,
      character: current.character,
      imageModelSelectionId: current.imageModelSelectionId,
      commonPresets: current.commonPresets,
      commonOverrides: current.commonOverrides,
      provenance: current.provenance,
      variables: globalVariablesFor(current),
      variableBindings: current.variableBindings,
      bindings: current.bindings,
      items: current.items.map(itemForCreate),
      operationIdempotencyKey: operationKey("duplicate-storyboard"),
    });
    await runMutation("duplicate-storyboard", (current) => apiClient.duplicateSequence ? apiClient.duplicateSequence(current.id, { revision: current.revision, operationIdempotencyKey: operationKey("duplicate-storyboard") }) : fallback(current), "Storyboard duplicated.");
  };

  const archiveStoryboard = async () => {
    if (!storyboard) return;
    if (!apiClient.archiveSequence) {
      setNotice("Archive is unavailable on this server. The Storyboard was not changed.");
      return;
    }
    setBusyScopes((current) => new Set(current).add("archive-storyboard"));
    setError(undefined);
    try {
      const target = await saveDraftIfNeeded();
      if (!target || draftDirtyRef.current) return;
      const versionAtActionStart = draftVersionRef.current;
      await apiClient.archiveSequence(target.id, target.revision);
      if (draftDirtyRef.current && draftVersionRef.current !== versionAtActionStart) {
        setError("Scene changed while the request was in progress. Save the draft before retrying.");
        return;
      }
      setStoryboards((rows) => rows.filter((row) => row.id !== target.id));
      setStoryboard(undefined);
      setSelectedItemId(undefined);
      onStoryboardSelection?.(undefined);
      setNotice("Storyboard archived.");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Storyboard could not be archived."));
    } finally {
      setBusyScopes((current) => { const next = new Set(current); next.delete("archive-storyboard"); return next; });
    }
  };

  const adoptOutput = (output: SequenceOutput) => {
    if (!storyboard || !selectedItem) return;
    if (!apiClient.adoptItemOutput) {
      setNotice("Output adoption is unavailable on this server. The current version was not changed.");
      return;
    }
    void runMutation(`adopt:${output.outputVersionId}`, (current) => apiClient.adoptItemOutput!(current.id, selectedItem.itemId, output.outputVersionId, current.revision), "Output version adopted.");
  };

  const saveStoryboardAsTemplate = async () => {
    const current = storyboardRef.current;
    if (!current || scopeBusy("template-save")) return;
    setBusyScopes((scopes) => new Set(scopes).add("template-save"));
    setError(undefined);
    try {
      const saved = await saveDraftIfNeeded(current);
      if (!saved || draftDirtyRef.current) return;
      const name = saved.title;
      const fingerprint = JSON.stringify({ storyboardId: saved.id, revision: saved.revision ?? 0, name, summary: saved.summary });
      if (operationFingerprintsRef.current.get("template-save") !== fingerprint) operationKeysRef.current.delete("template-save");
      operationFingerprintsRef.current.set("template-save", fingerprint);
      const template = await apiClient.saveAsTemplate(saved.id, { name, operationIdempotencyKey: operationKey("template-save") });
      onTemplateSaved?.(template);
      operationKeysRef.current.delete("template-save");
      operationFingerprintsRef.current.delete("template-save");
      setNotice("Template saved.");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Template could not be saved."));
    } finally {
      setBusyScopes((scopes) => { const next = new Set(scopes); next.delete("template-save"); return next; });
    }
  };

  const openAssistantForSelected = async () => {
    if (!onOpenAssistant || !selectedItemId || scopeBusy("assistant-open")) return;
    setBusyScopes((scopes) => new Set(scopes).add("assistant-open"));
    setError(undefined);
    try {
      const saved = await saveDraftIfNeeded();
      const scene = saved?.items.find((item) => item.itemId === selectedItemId);
      if (!saved || !scene || draftDirtyRef.current) throw new Error("Scene changes could not be saved.");
      onOpenAssistant({ storyboard: saved, scene });
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Scene changes could not be saved."));
    } finally {
      setBusyScopes((scopes) => { const next = new Set(scopes); next.delete("assistant-open"); return next; });
    }
  };

  const openOutputTarget = async (kind: "create" | "canvas") => {
    if (!selectedItemId || scopeBusy(`output-${kind}`)) return;
    setBusyScopes((scopes) => new Set(scopes).add(`output-${kind}`));
    setError(undefined);
    try {
      const saved = await saveDraftIfNeeded();
      const scene = saved?.items.find((item) => item.itemId === selectedItemId);
      const output = scene ? currentOutput(scene) : undefined;
      if (!saved || !scene || !output || draftDirtyRef.current) throw new Error("Scene changes could not be saved.");
      const target = { storyboard: saved, scene, output };
      if (kind === "create") onOpenCreate?.(target);
      else onPlaceOnCanvas?.(target);
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Scene changes could not be saved."));
    } finally {
      setBusyScopes((scopes) => { const next = new Set(scopes); next.delete(`output-${kind}`); return next; });
    }
  };

  const openStoryboardOnCanvas = async () => {
    if (!onOpenStoryboardOnCanvas || scopeBusy("storyboard-canvas")) return;
    setBusyScopes((scopes) => new Set(scopes).add("storyboard-canvas"));
    setError(undefined);
    try {
      const saved = await saveDraftIfNeeded();
      if (!saved || draftDirtyRef.current) throw new Error("Scene changes could not be saved.");
      onOpenStoryboardOnCanvas(saved);
    } catch (reason: unknown) {
      setError(errorMessage(reason, "Scene changes could not be saved."));
    } finally {
      setBusyScopes((scopes) => { const next = new Set(scopes); next.delete("storyboard-canvas"); return next; });
    }
  };

  const cancelStoryboardPlan = async (): Promise<void> => {
    const proposal = storyboardPlannerProposal;
    const canonicalApi = hasCanonicalStoryboardPlanner(apiClient) ? apiClient : undefined;
    const injectedCanonicalPlanner = hasInjectedCanonicalStoryboardPlanner(storyboardPlannerClient);
    setStoryboardPlannerProposal(undefined);
    setStoryboardPlannerOpen(false);
    if (!proposal || (!canonicalApi && !injectedCanonicalPlanner)) return;
    const scope = "storyboard-plan-cancel";
    if (scopeBusy(scope)) return;
    setBusyScopes((scopes) => new Set(scopes).add(scope));
    try {
      if (storyboardPlannerClient?.cancelPlan) {
        await storyboardPlannerClient.cancelPlan(proposal.storyboardId, proposal.proposalId);
      } else if (canonicalApi) {
        await canonicalApi.cancelStoryboardPlan(proposal.storyboardId, proposal.proposalId);
      } else {
        throw new Error("The canonical Storyboard planner did not provide a server Cancel route.");
      }
      operationKeysRef.current.delete("storyboard-plan-apply");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "The reviewed plan could not be cancelled."));
    } finally {
      setBusyScopes((scopes) => { const next = new Set(scopes); next.delete(scope); return next; });
    }
  };

  const applyStoryboardPlan = async (proposal: StoryboardPlannerProposal): Promise<void> => {
    const canonicalApi = hasCanonicalStoryboardPlanner(apiClient) ? apiClient : undefined;
    const injectedCanonicalPlanner = hasInjectedCanonicalStoryboardPlanner(storyboardPlannerClient);
    if (canonicalApi || injectedCanonicalPlanner) {
      const current = storyboardRef.current;
      if (!current) throw new Error("No Storyboard is open.");
      if (draftDirtyRef.current) {
        throw new Error("Save the edited Storyboard and plan again before applying this proposal.");
      }
      if (!proposal.proposalChecksum) {
        throw new Error("The server did not return a proposal checksum. Plan again before applying.");
      }
      const scope = "storyboard-plan-apply";
      if (scopeBusy(scope)) return;
      setBusyScopes((scopes) => new Set(scopes).add(scope));
      setError(undefined);
      setNotice(undefined);
      try {
        const applyInput = {
          proposalId: proposal.proposalId,
          proposal,
          expectedProposalChecksum: proposal.proposalChecksum,
          baseRevision: proposal.baseRevision,
          revision: proposal.baseRevision,
          operationIdempotencyKey: operationKey(scope),
        };
        const result = storyboardPlannerClient?.applyPlan
          ? await storyboardPlannerClient.applyPlan(applyInput)
          : canonicalApi
            ? await canonicalApi.applyStoryboardPlan(current.id, proposal.proposalId, applyInput)
            : (() => { throw new Error("The canonical Storyboard planner did not provide a server Apply route."); })();
        if (!result.sequence) throw new Error("The server did not return the updated Storyboard.");
        const published = publishCanonical(result.sequence);
        if (!published.accepted) throw new Error("The Storyboard advanced while the plan was being applied. Plan again.");
        operationKeysRef.current.delete(scope);
        setStoryboardPlannerProposal(undefined);
        setStoryboardPlannerOpen(false);
        setNotice("Assistant plan applied.");
      } catch (reason: unknown) {
        const code = typeof reason === "object" && reason !== null && "code" in reason ? String((reason as { code?: unknown }).code ?? "") : "";
        const status = typeof reason === "object" && reason !== null && "status" in reason ? Number((reason as { status?: unknown }).status ?? 0) : 0;
        const prefix = status === 409 || code === "storyboard_revision_conflict" || code === "storyboard_proposal_checksum_conflict"
          ? "The Storyboard changed or the reviewed proposal is stale. Plan again. "
          : "";
        setError(`${prefix}${errorMessage(reason, "The reviewed plan could not be applied.")}`);
        throw reason;
      } finally {
        setBusyScopes((scopes) => { const next = new Set(scopes); next.delete(scope); return next; });
      }
      return;
    }

    // Explicit legacy host compatibility. Real Sequence clients take the
    // canonical branch above; this path is retained for older embedding
    // surfaces that inject only a Scenario-shaped planner client.
    const applied = await runMutation("storyboard-plan-apply", (saved) => {
      const result = applyStoryboardPlannerProposal(saved, proposal);
      if (!result.ok) throw new Error(result.message);
      return apiClient.updateSequence(saved.id, {
        revision: saved.revision,
        character: saved.character,
        provenance: result.snapshot.provenance,
        variables: globalVariablesFor(saved),
        variableBindings: saved.variableBindings,
        bindings: saved.bindings,
        items: result.snapshot.items,
      });
    }, "Assistant plan applied.");
    if (!applied) throw new Error("The reviewed plan could not be applied.");
  };

  const renderLanding = () => <div className="storyboard-landing">
    <header className="storyboard-heading">
      <div><p className="eyebrow">CURRENT PROJECT / STORYBOARD</p><h1>Storyboards</h1><p className="heading-copy">Build an ordered visual story, one scene and one retained output version at a time.</p></div>
      <div className="storyboard-heading-actions"><Button variant="secondary" onClick={() => { setDialogTitle("New Storyboard"); setDialog("template"); }}>Start from template</Button>{drawingPlanClient && <Button variant="secondary" onClick={() => { setDialogTitle("新規作画計画"); setDialog("new"); }}>作画計画を新規作成</Button>}<Button variant="primary" onClick={() => { setDialogTitle("New Storyboard"); setDialog("new"); }}>New Storyboard</Button></div>
    </header>
    {loading ? <p role="status">Loading Storyboards…</p> : storyboards.length === 0 ? <EmptyState title="No Storyboards yet" action={<Button variant="primary" onClick={() => setDialog("new")}>New Storyboard</Button>}>Start with a blank scene or choose a reusable template.</EmptyState> : <div className="storyboard-list" aria-label="Storyboard list">{storyboards.map((row) => <Card key={row.id} className="storyboard-list-card"><div><h2>{row.title || "Untitled Storyboard"}</h2><p>{row.summary || `${row.items.length} scene${row.items.length === 1 ? "" : "s"}`}</p></div><div className="storyboard-list-meta"><Badge tone={row.status === "completed" ? "ready" : "quiet"}>{row.status}</Badge><span>{row.items.length} scenes</span><Button variant="secondary" loading={scopeBusy(`open:${row.id}`)} onClick={() => void openStoryboard(row)}>Open</Button></div></Card>)}</div>}
  </div>;

  if (!storyboard) return <Panel className="storyboard-workspace" aria-label="Storyboards">
    {renderLanding()}
    {automationPanel}
    {error && <Notice tone="danger" role="alert">{error}</Notice>}{notice && <Notice>{notice}</Notice>}
    <Dialog open={Boolean(dialog)} title={dialog === "template" ? "Start from template" : "New Storyboard"} onClose={() => setDialog(undefined)}>
      <Field label="Storyboard title"><Input aria-label="Storyboard title" value={dialogTitle} onChange={(event) => setDialogTitle(event.target.value)} /></Field>
      {dialog === "new" && modelSelections.length > 0 && <Field label="Model / profile"><Select aria-label="Storyboard model" value={draftModelSelectionId} onChange={(event) => setDraftModelSelectionId(event.target.value)}><option value="">Choose a server model</option>{modelSelections.map((selection) => <option key={selection.imageModelSelectionId} value={selection.imageModelSelectionId} disabled={!selection.available}>{selection.label}{selection.available ? "" : " · unavailable"}</option>)}</Select></Field>}
      {dialog === "template" && <Field label="Template"><Select aria-label="Storyboard template" value={selectedTemplateId} onChange={(event) => setSelectedTemplateId(event.target.value)}><option value="">Choose a template</option>{templates.map((template) => <option value={template.id} key={template.id}>{template.name}</option>)}</Select></Field>}
      <div className="storyboard-dialog-actions"><Button onClick={() => setDialog(undefined)}>Cancel</Button><Button variant="primary" loading={scopeBusy(dialog === "template" ? "template" : "new")} disabled={dialog === "template" ? !selectedTemplateId : !dialogTitle.trim() || (modelSelections.length > 0 && !draftModelSelectionId)} onClick={() => void (dialog === "template" ? instantiateTemplate() : createStoryboard())}>{dialog === "template" ? "Create from template" : "Create Storyboard"}</Button></div>
    </Dialog>
  </Panel>;

  const history = selectedItem ? outputHistory(selectedItem) : [];
  const selectedOutput = selectedItem ? currentOutput(selectedItem) : undefined;

  return <Panel className={`storyboard-workspace ${mobileDetail ? "is-mobile-detail" : ""} ${draftDirty ? "has-unsaved-draft" : ""}`} data-draft-dirty={draftDirty ? "true" : "false"} aria-label="Storyboard editor">
    <header className="storyboard-heading">
      <div><button type="button" className="storyboard-back" onClick={() => void leaveToStoryboardList()} disabled={scopeBusy("leave-storyboard")}>← All Storyboards</button><p className="eyebrow">CURRENT PROJECT / STORYBOARD</p><h1>{storyboard.title}</h1><p className="heading-copy">{storyboard.summary || "Edit the full Storyboard, then focus on one scene."}</p></div>
      <div className="storyboard-heading-actions"><Button onClick={() => { setDialogTitle(storyboard.title); setDialog("rename"); }}>Rename</Button><Button loading={scopeBusy("duplicate-storyboard")} onClick={() => void duplicateStoryboard()}>Duplicate</Button><Button variant="danger" loading={scopeBusy("archive-storyboard")} onClick={() => void archiveStoryboard()}>Archive</Button></div>
    </header>

    <div className="storyboard-global-actions" role="toolbar" aria-label="Storyboard actions">
      <Button onClick={() => void runMutation("add", (current) => apiClient.addItem(current.id, emptyScene(current.items.length + 1), undefined, current.revision), "Scene added.")}>Add scene</Button>
      <Button variant="primary" onClick={() => { setStoryboardPlannerProposal(undefined); setStoryboardPlannerOpen(true); }}>Plan scenes with Assistant</Button>
      <Button variant="primary" disabled={!storyboard.items.length || !storyboard.imageModelSelectionId || storyboard.items.some((item) => (item.mediaKind ?? "image") !== "image") || (meteredSelectionRequired && !meteredConfirmation)} loading={scopeBusy("generate-all")} onClick={() => { const scope = "generate-all"; if (meteredSelectionRequired && !meteredConfirmation) { setError("Confirm metered generation for this operation before continuing."); return; } void runMutation(scope, (saved) => apiClient.generateAll(saved.id, { variables: globalVariablesFor(saved), operationIdempotencyKey: operationKey(scope), revision: saved.revision, ...(meteredSelectionRequired ? { acceptMeteredGeneration: true } : {}) }), "All scenes queued.", { onRunStarted, resetMeteredConfirmation: meteredSelectionRequired }); }}>Generate all</Button>
      <Button loading={scopeBusy("template-save")} onClick={() => void saveStoryboardAsTemplate()}>Save as template</Button>
      <Button loading={scopeBusy("storyboard-canvas")} disabled={!onOpenStoryboardOnCanvas} onClick={() => void openStoryboardOnCanvas()}>Open on Canvas</Button>
    </div>
    {storyboardPlannerOpen && <StoryboardPlannerPanel
      storyboardId={storyboard.id}
      baseRevision={storyboard.revision ?? 0}
      imageModelSelectionId={storyboard.imageModelSelectionId}
      context={plannerContextFromCharacter({ ...storyboard.character, ...(storyboard.characterId ? { character_id: storyboard.characterId } : {}) })}
      plannerClient={storyboardPlannerClient}
      onApply={applyStoryboardPlan}
      onProposalChange={setStoryboardPlannerProposal}
      closeOnApplySuccess={!hasCanonicalStoryboardPlanner(apiClient) && !hasInjectedCanonicalStoryboardPlanner(storyboardPlannerClient)}
      onCancel={() => { void cancelStoryboardPlan(); }}
    />}
    <StoryboardCharacterContextEditor character={storyboard.character} promptComponents={promptComponents} onChange={updateStoryboardCharacter} disabled={busyScopes.size > 0} />
    {drawingPlanClient && <DrawingPlanWorkspace client={drawingPlanClient} sequenceId={storyboard.id} sequenceRevision={storyboard.revision ?? 0} llmClient={drawingPlanLlmClient} characterCatalogClient={drawingPlanCharacterCatalogClient} imageGenerationApiClient={imageGenerationApiClient} adoptionItems={storyboard.items} executionScope={drawingPlanExecutionScope} onEnsurePlanPageItems={ensureDrawingPlanPageItems} />}
    {meteredSelectionRequired && <section className="storyboard-metered-confirmation" role="group" aria-label="Metered generation confirmation"><label><input type="checkbox" aria-label="Confirm metered generation" checked={meteredConfirmation} onChange={(event) => setMeteredConfirmation(event.target.checked)} disabled={busyScopes.size > 0} /> I understand this native cloud generation is metered and confirm this operation.</label><p className="form-hint">Confirmation applies to the next Generate action only.</p></section>}

    <section className="storyboard-references storyboard-variables" aria-labelledby="storyboard-variables-title">
      <div className="storyboard-section-heading"><div><h2 id="storyboard-variables-title">Variables &amp; bindings</h2><p>Use <code>{"{{variable}}"}</code> in any scene text. Global Prompt Component identities resolve when you generate; scene overrides keep their own identity.</p></div><Badge tone={Object.keys(globalVariablesFor(storyboard)).length ? "active" : "quiet"}>{Object.keys(globalVariablesFor(storyboard)).length} variable{Object.keys(globalVariablesFor(storyboard)).length === 1 ? "" : "s"}</Badge></div>
      {Object.keys(globalVariablesFor(storyboard)).length === 0 ? <p className="storyboard-variable-empty">No global variables yet. Add a free-text value or bind a reusable Prompt Component.</p> : <div className="storyboard-variable-list" aria-label="Storyboard variable list">{Object.entries(globalVariablesFor(storyboard)).map(([key, value]) => {
        const binding = isRecord(value) && Boolean(componentRevisionIdFor(value));
        return <article className="storyboard-variable-row storyboard-fields" data-variable-key={key} key={key}>
          <Input aria-label={`Variable ${key} name`} value={variableKeyDrafts[key] ?? key} onChange={(event) => setVariableKeyDrafts((drafts) => ({ ...drafts, [key]: event.target.value }))} onBlur={(event) => renameGlobalVariable(key, event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); renameGlobalVariable(key, event.currentTarget.value); event.currentTarget.blur(); } }} />
          {binding ? <div className="storyboard-variable-binding-summary"><strong>{bindingLabelFor(value) ?? "Prompt Component binding"}</strong><span>Identity resolves at generation</span></div> : <Input aria-label={`Variable ${key} value`} value={typeof value === "string" ? value : bindingTextFor(value)} onChange={(event) => updateGlobalVariable(key, event.target.value)} />}
          <Select aria-label={`Prompt Component for variable ${key}`} value={choiceForBinding(value)} onChange={(event) => bindGlobalVariable(key, event.target.value)}><option value="">Text value</option>{promptComponents.map((component) => <option key={component.latestRevisionId} value={component.latestRevisionId}>{promptComponentLabel(component)}</option>)}</Select>
          <Button aria-label={`Remove variable ${key}`} onClick={() => removeGlobalVariable(key)}>Remove</Button>
        </article>;
      })}</div>}
      <div className="storyboard-variable-add storyboard-reference-add" role="group" aria-label="Add storyboard variable">
        <Input aria-label="New variable name" value={newVariableKey} onChange={(event) => setNewVariableKey(event.target.value)} placeholder="variable.name" onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); addGlobalVariable(); } }} />
        <Input aria-label="New variable value" value={newVariableValue} onChange={(event) => setNewVariableValue(event.target.value)} placeholder="Free-text value" />
        <Select aria-label="Prompt Component for new variable" value={newVariableComponentId} onChange={(event) => setNewVariableComponentId(event.target.value)}><option value="">Optional Prompt Component</option>{promptComponents.map((component) => <option key={component.latestRevisionId} value={component.latestRevisionId}>{promptComponentLabel(component)}</option>)}</Select>
        <Button variant="secondary" disabled={!variableKeyPattern.test(newVariableKey.trim()) || Object.prototype.hasOwnProperty.call(globalVariablesFor(storyboard), newVariableKey.trim())} onClick={addGlobalVariable}>Add variable</Button>
      </div>
      <datalist id="storyboard-variable-keys">{Object.keys(globalVariablesFor(storyboard)).map((key) => <option key={key} value={key} />)}</datalist>
    </section>

    {automationPanel}

    <div className="storyboard-layout">
      <section className="storyboard-overview" aria-label="Scene overview">
        {plannerStoryText(storyboard) && <p>{plannerStoryText(storyboard)}</p>}
        {storyboard.items.length === 0 ? <EmptyState title="This Storyboard has no scenes" action={<Button onClick={() => void runMutation("add", (current) => apiClient.addItem(current.id, emptyScene(1), undefined, current.revision), "Scene added.")}>Add scene</Button>}>Add the first scene to begin.</EmptyState> : storyboard.items.map((item, index) => {
          const state = sceneState(item);
          const output = currentOutput(item);
          const attention = item.needsAttention || state === "failed";
          const progress = sceneProgressLabel(item, automationFor(storyboard));
          return <Card key={item.itemId} className={`storyboard-scene-card ${selectedItemId === item.itemId ? "is-selected" : ""} ${attention ? "needs-attention" : ""}`}>
            <button type="button" className="storyboard-scene-select" aria-label={`Open scene ${index + 1}: ${item.title || "Untitled scene"}`} aria-current={selectedItemId === item.itemId ? "true" : undefined} onClick={() => { setSelectedItemId(item.itemId); setMobileDetail(true); }}>
              <span className="storyboard-scene-ordinal">{index + 1}</span>
              {progress ? <span className="storyboard-poster" role="status">{progress}</span> : <StoryboardPoster asset={availableAssets.find((asset) => asset.assetId === output?.assetId)} ready={Boolean(output?.assetId)} loadAssetMedia={loadAssetMedia} />}
              <span className="storyboard-scene-copy"><strong>{item.title || `Scene ${index + 1}`}</strong><span>{item.description || "物語本文はまだありません。"}</span><span>{item.durationSeconds ? `${item.durationSeconds}s` : "Duration not set"}</span></span>
              <Badge tone={state === "ready" ? "ready" : state === "failed" ? "danger" : state === "active" ? "active" : "quiet"}>{attention ? "Needs attention" : stateLabel(state)}</Badge>
            </button>
            <div className="storyboard-reorder" role="group" aria-label={`Reorder scene ${index + 1}`}><Button aria-label={`Move scene ${index + 1} earlier`} disabled={index === 0} onClick={() => void runMutation(`move:${item.itemId}`, (current) => apiClient.reorderItem(current.id, item.itemId, index - 1, current.revision), "Scene moved.")}>↑</Button><Button aria-label={`Move scene ${index + 1} later`} disabled={index === storyboard.items.length - 1} onClick={() => void runMutation(`move:${item.itemId}`, (current) => apiClient.reorderItem(current.id, item.itemId, index + 1, current.revision), "Scene moved.")}>↓</Button></div>
            <div className="storyboard-scene-actions" role="group" aria-label={`Scene ${index + 1} actions`}>
              <Button onClick={() => { setSelectedItemId(item.itemId); setMobileDetail(true); }}>編集</Button>
              <Button aria-label={`${item.runs.length ? "Regenerate" : "Generate"} scene ${index + 1}`} disabled={!storyboard.imageModelSelectionId || (item.mediaKind ?? "image") !== "image" || (meteredSelectionRequired && !meteredConfirmation)} loading={scopeBusy(`${item.runs.length ? "regenerate" : "generate"}:${item.itemId}`)} onClick={() => generateItem(item.runs.length > 0, item)}>{item.runs.length ? "Regenerate" : "Generate"}</Button>
            </div>
          </Card>;
        })}
      </section>

      <section className="storyboard-scene-editor" aria-label="Selected scene editor">
        <Button className="storyboard-mobile-back" onClick={() => setMobileDetail(false)}>← Back to scenes</Button>
        {!selectedItem ? <EmptyState title="Select a scene">Choose a scene card to edit its creative direction and outputs.</EmptyState> : <>
          <header className="storyboard-editor-heading"><div><p className="eyebrow">SCENE {selectedIndex + 1}</p><h2>{selectedItem.title || `Scene ${selectedIndex + 1}`}</h2></div><Badge tone={sceneState(selectedItem) === "ready" ? "ready" : sceneState(selectedItem) === "failed" ? "danger" : "quiet"}>{stateLabel(sceneState(selectedItem))}</Badge></header>
          <div className="storyboard-fields">
            <Field label="Scene title"><Input aria-label="Scene title" value={selectedItem.title} onChange={(event) => updateSelectedItem({ title: event.target.value })} /></Field>
            <Field label="Media kind"><Select aria-label="Scene media kind" value={selectedItem.mediaKind ?? "image"} onChange={(event) => updateSelectedItem({ mediaKind: event.target.value === "video" ? "video" : event.target.value === "audio" ? "audio" : "image" })}><option value="image">Image</option>{selectedItem.mediaKind === "video" && <option value="video" disabled>Video · unavailable for legacy Storyboard</option>}{selectedItem.mediaKind === "audio" && <option value="audio" disabled>Audio · unavailable for legacy Storyboard</option>}</Select></Field>
            <Field label="Scene description"><Textarea aria-label="Scene description" value={selectedItem.description} onChange={(event) => updateSelectedItem({ description: event.target.value })} /></Field>
            <Field label="Creative Prompt"><Textarea aria-label="Creative Prompt" value={selectedItem.visualPrompt} onChange={(event) => updateSelectedItem({ visualPrompt: event.target.value })} /></Field>
            <Field label="Negative / constraints"><Textarea aria-label="Negative constraints" value={negativePromptUnsupported ? "" : selectedItem.negativePrompt} onChange={(event) => updateSelectedItem({ negativePrompt: event.target.value })} disabled={negativePromptUnsupported} /></Field>
            {negativePromptUnsupported && <p className="form-hint">Negative prompts are unavailable for the selected cloud or browser image model.</p>}
            <Field label="Duration"><NumberInput aria-label="Scene duration" min={1} max={300} value={selectedItem.durationSeconds ?? ""} onChange={(event) => updateSelectedItem({ durationSeconds: event.target.value ? Number(event.target.value) : undefined })} /></Field>
            {modelSelections.length > 0 && <Field label="Model / profile"><Select aria-label="Scene model" value={storyboard.imageModelSelectionId ?? ""} onChange={(event) => updateStoryboardModelSelection(event.target.value || undefined)}><option value="">Choose a server model</option>{modelSelections.map((selection) => <option key={selection.imageModelSelectionId} value={selection.imageModelSelectionId} disabled={!selection.available}>{selection.label}{selection.available ? "" : " · unavailable"}</option>)}</Select></Field>}
          </div>

          <section className="storyboard-references storyboard-variable-overrides" aria-labelledby="storyboard-variable-overrides-title"><div className="storyboard-section-heading"><div><h3 id="storyboard-variable-overrides-title">Scene variable overrides</h3><p>Only values listed here replace the global binding for this scene. Remove one to use the current global value again.</p></div><Badge tone={Object.keys(variableOverridesFor(selectedItem)).length ? "active" : "quiet"}>{Object.keys(variableOverridesFor(selectedItem)).length || "None"}</Badge></div>
            {Object.keys(variableOverridesFor(selectedItem)).length > 0 ? <div className="storyboard-variable-list" aria-label="Scene variable override list">{Object.entries(variableOverridesFor(selectedItem)).map(([key, value]) => {
              const binding = isRecord(value) && Boolean(componentRevisionIdFor(value));
              return <article className="storyboard-variable-row storyboard-fields" data-variable-override-key={key} key={key}>
                <span className="storyboard-variable-key"><code>{key}</code></span>
                {binding ? <div className="storyboard-variable-binding-summary"><strong>{bindingLabelFor(value) ?? "Prompt Component binding"}</strong><span>Scene-specific identity</span></div> : <Input aria-label={`Scene override ${key} value`} value={typeof value === "string" ? value : bindingTextFor(value)} onChange={(event) => updateSelectedVariableOverrides({ ...variableOverridesFor(selectedItem), [key]: event.target.value })} />}
                <Select aria-label={`Prompt Component for scene override ${key}`} value={choiceForBinding(value)} onChange={(event) => bindSceneVariable(key, event.target.value)}><option value="">Text value</option>{promptComponents.map((component) => <option key={component.latestRevisionId} value={component.latestRevisionId}>{promptComponentLabel(component)}</option>)}</Select>
                <Button aria-label={`Use global value for ${key}`} onClick={() => removeSceneVariableOverride(key)}>Use global</Button>
              </article>;
            })}</div> : <p className="storyboard-variable-empty">This scene currently follows global variables.</p>}
            <div className="storyboard-variable-add storyboard-reference-add" role="group" aria-label="Add scene variable override">
              <Input aria-label="Scene override variable name" list="storyboard-variable-keys" value={newOverrideKey} onChange={(event) => setNewOverrideKey(event.target.value)} placeholder="variable.name" onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); addSceneVariableOverride(); } }} />
              <Input aria-label="Scene override variable value" value={newOverrideValue} onChange={(event) => setNewOverrideValue(event.target.value)} placeholder="Scene-specific value" />
              <Select aria-label="Prompt Component for scene override" value={newOverrideComponentId} onChange={(event) => setNewOverrideComponentId(event.target.value)}><option value="">Optional Prompt Component</option>{promptComponents.map((component) => <option key={component.latestRevisionId} value={component.latestRevisionId}>{promptComponentLabel(component)}</option>)}</Select>
              <Button disabled={!variableKeyPattern.test(newOverrideKey.trim()) || Object.prototype.hasOwnProperty.call(variableOverridesFor(selectedItem), newOverrideKey.trim())} onClick={addSceneVariableOverride}>Override variable</Button>
            </div>
          </section>

          <section className="storyboard-references" aria-labelledby="storyboard-references-title"><h3 id="storyboard-references-title">References</h3><p>References are durable Library or OutputVersion bindings; media bytes are not uploaded again.</p>
            {referencesFor(selectedItem).length > 0 && <ul>{referencesFor(selectedItem).map((binding, index) => <li key={`${binding.sourceType}:${binding.sourceId}`}><span>{binding.label || `Reference ${index + 1}`}</span><Button aria-label={`Remove ${binding.label || `reference ${index + 1}`}`} onClick={() => updateSelectedItem({ referenceBindings: referencesFor(selectedItem).filter((entry) => entry !== binding) })}>Remove</Button></li>)}</ul>}
            <div className="storyboard-reference-add"><Select aria-label="Library reference" value={referenceChoice} onChange={(event) => setReferenceChoice(event.target.value)}><option value="">Choose a Library asset</option>{availableAssets.map((asset) => <option key={asset.assetId} value={asset.assetId}>{asset.label}</option>)}</Select><Button disabled={!referenceChoice} onClick={addReference}>Bind reference</Button></div>
          </section>

          <details className="storyboard-dialogue"><summary>Dialogue and layout</summary><div><Field label="Speaker"><Input aria-label="Scene speaker" value={selectedItem.speaker} onChange={(event) => updateSelectedItem({ speaker: event.target.value })} /></Field><Field label="Dialogue"><Textarea aria-label="Scene dialogue" value={selectedItem.dialogue} onChange={(event) => updateSelectedItem({ dialogue: event.target.value })} /></Field><Field label="Placement"><Select aria-label="Dialogue placement" value={selectedItem.placement} onChange={(event) => updateSelectedItem({ placement: event.target.value })}><option value="bottom">Bottom</option><option value="top">Top</option><option value="none">None</option></Select></Field></div></details>

          <div className="storyboard-scene-actions" role="toolbar" aria-label="Selected scene actions">
            <Button variant="primary" disabled={!storyboard.imageModelSelectionId || (selectedItem.mediaKind ?? "image") !== "image" || (meteredSelectionRequired && !meteredConfirmation)} loading={scopeBusy(`${selectedItem.runs.length ? "regenerate" : "generate"}:${selectedItem.itemId}`)} onClick={() => generateItem(selectedItem.runs.length > 0)}>{selectedItem.runs.length ? "Regenerate" : "Generate selected"}</Button>
            <Button loading={scopeBusy(`save:${selectedItem.itemId}`)} onClick={saveSelectedItem}>Save scene</Button>
            <Button loading={scopeBusy("assistant-open")} disabled={!onOpenAssistant} onClick={() => void openAssistantForSelected()}>Assistant</Button>
            <Button disabled={!onOpenQueue} onClick={() => onOpenQueue?.()}>Queue / retry</Button>
            <Button onClick={() => void runMutation(`duplicate:${selectedItem.itemId}`, (current) => apiClient.duplicateItem(current.id, selectedItem.itemId, selectedIndex + 1, current.revision), "Scene duplicated.")}>Duplicate scene</Button>
            <Button variant="danger" disabled={storyboard.items.length <= 1} onClick={() => void runMutation(`delete:${selectedItem.itemId}`, (current) => apiClient.deleteItem(current.id, selectedItem.itemId, current.revision), "Scene deleted.")}>Delete scene</Button>
          </div>
          {(selectedItem.mediaKind ?? "image") !== "image" && <Notice tone="warning">This legacy {selectedItem.mediaKind === "audio" ? "Audio" : "Video"} scene is readable, but generation is unavailable through the legacy image-only Storyboard contract.{selectedItem.mediaKind === "video" ? " Open it in Create instead." : ""}</Notice>}

          <section className="storyboard-output" aria-labelledby="storyboard-output-title"><div className="storyboard-section-heading"><div><h3 id="storyboard-output-title">Latest output</h3><p>{selectedOutput ? "Current adopted scene output." : "Generate this scene to create an output version."}</p></div>{selectedOutput && <Badge tone="ready">Available</Badge>}</div>
            <StoryboardPoster className="storyboard-output-preview" asset={availableAssets.find((asset) => asset.assetId === selectedOutput?.assetId)} ready={Boolean(selectedOutput?.assetId)} loadAssetMedia={loadAssetMedia} />
            <div className="storyboard-output-actions"><Button loading={scopeBusy("output-create")} disabled={!selectedOutput || !onOpenCreate || selectedItem.mediaKind === "audio"} onClick={() => void openOutputTarget("create")}>Edit in Create</Button><Button loading={scopeBusy("output-canvas")} disabled={!selectedOutput || !onPlaceOnCanvas} onClick={() => void openOutputTarget("canvas")}>Place on Canvas</Button></div>
          </section>

          <details className="storyboard-history"><summary>Output history ({history.length})</summary>{history.length === 0 ? <p>No output versions yet.</p> : <ol>{history.map(({ run, output }, index) => <li key={output.outputVersionId}><div><strong>Version {history.length - index}</strong><span>{terminalSuccess.has(run.status.toLowerCase()) ? "Ready" : run.status}</span></div><Button disabled={output.outputVersionId === selectedOutput?.outputVersionId} loading={scopeBusy(`adopt:${output.outputVersionId}`)} onClick={() => adoptOutput(output)}>{output.outputVersionId === selectedOutput?.outputVersionId ? "Current" : "Adopt"}</Button></li>)}</ol>}</details>
        </>}
      </section>
    </div>
    {error && <Notice tone="danger" role="alert">{error}</Notice>}{notice && <Notice>{notice}</Notice>}

    <Dialog open={dialog === "rename"} title="Rename Storyboard" onClose={() => setDialog(undefined)}><Field label="Storyboard title"><Input aria-label="Storyboard title" value={dialogTitle} onChange={(event) => setDialogTitle(event.target.value)} /></Field><div className="storyboard-dialog-actions"><Button onClick={() => setDialog(undefined)}>Cancel</Button><Button variant="primary" disabled={!dialogTitle.trim()} loading={scopeBusy("rename")} onClick={() => void (async () => { if (await runMutation("rename", (current) => apiClient.updateSequence(current.id, { revision: current.revision, title: dialogTitle.trim() }), "Storyboard renamed.")) setDialog(undefined); })()}>Save name</Button></div></Dialog>
  </Panel>;
}
