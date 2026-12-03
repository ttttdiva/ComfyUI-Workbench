import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  STORYBOARD_PLANNER_MAX_DIRECTION_LENGTH,
  STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH,
  STORYBOARD_PLANNER_MAX_TAG_LENGTH,
  STORYBOARD_PLANNER_MAX_TAGS,
  STORYBOARD_PLANNER_MAX_CLOTHING_REINFORCEMENTS,
  STORYBOARD_PLANNER_MAX_CLOTHING_REGION_LENGTH,
  STORYBOARD_PLANNER_MAX_CLOTHING_TAGS,
  STORYBOARD_PLANNER_MAX_NEGATIVE_DELTA_LENGTH,
  STORYBOARD_PLANNER_MAX_SCENE_COUNT,
  STORYBOARD_PLANNER_DEFAULT_SCENE_COUNT,
  STORYBOARD_PLANNER_MIN_SCENE_COUNT,
  type StoryboardCharacterCandidate,
  type StoryboardCharacterProposal,
  type StoryboardCharacterResolution,
  type StoryboardPlannerApplyInput,
  type StoryboardPlannerAssistantSelection,
  type StoryboardPlannerClothingReinforcement,
  type StoryboardPlannerEditableSceneField,
  type StoryboardPlannerModelOption,
  type StoryboardPlannerPlanRequest,
  type StoryboardPlannerProposal,
  type StoryboardPlannerProviderOption,
  type StoryboardPlannerSceneProposal,
  type StoryboardPlannerClient,
  type StoryboardReusableCharacterContext,
  type StoryboardPlannerRequest,
  isRenderableStoryboardPlannerProposal,
  validateStoryboardPlannerPlanRequest,
  validateStoryboardPlannerProposal,
} from "./api/storyboardPlannerTypes";
import { Badge, Button, Card, EmptyState, Field, Input, Notice, NumberInput, Panel, Select, Textarea } from "./StudioPrimitives";

export interface ControlledStoryboardPlannerPanelProps {
  /** Server-owned Assistant capability options. IDs remain opaque to this UI. */
  assistantProviders: readonly StoryboardPlannerProviderOption[];
  assistantSelection: StoryboardPlannerAssistantSelection;
  onAssistantSelectionChange: (selection: StoryboardPlannerAssistantSelection) => void;
  direction: string;
  onDirectionChange: (direction: string) => void;
  requestedSceneCount: number | "";
  onRequestedSceneCountChange: (sceneCount: number | "") => void;
  /** The host owns the proposal so planning and edits remain controlled. */
  proposal?: StoryboardPlannerProposal | null;
  onProposalChange: (proposal: StoryboardPlannerProposal) => void;
  onPlan: (request: StoryboardPlannerPlanRequest) => void | Promise<void>;
  onCancel: () => void;
  onApply: (input: StoryboardPlannerApplyInput) => void | Promise<void>;
  planning?: boolean;
  applying?: boolean;
  error?: string;
  notice?: string;
  /** Host-owned retry key. A stable local key is generated when omitted. */
  applyIdempotencyKey?: string;
}

/**
 * Compatibility seam for the in-flight StoryboardWorkspace integration. The
 * standalone controlled surface above remains the primary API; this adapter
 * keeps a host that already owns a planner client from needing Sequence
 * mutation logic inside the panel.
 */
export type LegacyStoryboardPlannerContext = StoryboardReusableCharacterContext;

export type LegacyStoryboardPlannerSceneProposal = StoryboardPlannerSceneProposal;
export type LegacyStoryboardPlannerProposal = StoryboardPlannerProposal;
export type LegacyStoryboardPlannerRequest = StoryboardPlannerRequest;
export type LegacyStoryboardPlannerClient = StoryboardPlannerClient;

export interface LegacyStoryboardPlannerPanelProps {
  storyboardId: string;
  baseRevision: number;
  context: LegacyStoryboardPlannerContext;
  plannerClient?: LegacyStoryboardPlannerClient;
  imageModelSelectionId?: string;
  initialDirection?: string;
  initialSceneCount?: number;
  onApply: (proposal: StoryboardPlannerProposal) => void | Promise<void>;
  onProposalChange?: (proposal: StoryboardPlannerProposal | undefined) => void;
  /** Legacy hosts close the panel after Apply; server-owned Workspace flows do not Cancel. */
  closeOnApplySuccess?: boolean;
  onCancel: () => void;
}

export type StoryboardPlannerPanelProps = ControlledStoryboardPlannerPanelProps | LegacyStoryboardPlannerPanelProps;

type EditableTextField = Exclude<StoryboardPlannerEditableSceneField, "dynamicTags" | "clothingReinforcement">;

const textFieldLabels: Record<EditableTextField, string> = {
  title: "Title",
  description: "Scene intent",
  poseAction: "Pose / action",
  expression: "Expression",
  compositionCamera: "Composition / camera",
  environmentBackground: "Environment / background",
  negativeDelta: "Negative delta",
};

const textFieldMaxLengths: Record<EditableTextField, number> = {
  title: 160,
  description: 1_200,
  poseAction: STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH,
  expression: STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH,
  compositionCamera: STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH,
  environmentBackground: STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH,
  negativeDelta: STORYBOARD_PLANNER_MAX_NEGATIVE_DELTA_LENGTH,
};

function fieldId(prefix: string, name: string): string {
  return `${prefix}-${name}`;
}

function parseTags(value: string): string[] {
  return value
    .split(/[\n,]/u)
    .map((tag) => tag.trim())
    .filter(Boolean)
    .slice(0, STORYBOARD_PLANNER_MAX_TAGS);
}

function parseClothingTags(value: string): string[] {
  return value
    .split(/[\n,]/u)
    .map((tag) => tag.trim())
    .filter(Boolean)
    .slice(0, STORYBOARD_PLANNER_MAX_CLOTHING_TAGS);
}

function markEdited(scene: StoryboardPlannerSceneProposal, field: StoryboardPlannerEditableSceneField): StoryboardPlannerSceneProposal["editedFields"] {
  return Array.from(new Set([...(scene.editedFields ?? []), field]));
}

function sceneKey(scene: StoryboardPlannerSceneProposal): string {
  return scene.itemId ?? `ordinal-${scene.ordinal}`;
}

function createLocalIdempotencyKey(): string {
  const uuid = typeof globalThis.crypto?.randomUUID === "function" ? globalThis.crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return `storyboard-planner-apply-${uuid}`;
}

export function createStoryboardPlannerApplyInput(proposal: StoryboardPlannerProposal, idempotencyKey: string): StoryboardPlannerApplyInput {
  return {
    proposalId: proposal.proposalId,
    proposal,
    baseRevision: proposal.baseRevision,
    revision: proposal.baseRevision,
    expectedProposalChecksum: proposal.proposalChecksum ?? "",
    operationIdempotencyKey: idempotencyKey,
  };
}

function availableModels(provider: StoryboardPlannerProviderOption | undefined): readonly StoryboardPlannerModelOption[] {
  return provider?.models ?? [];
}

function recordValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function textValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function stringValues(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string" && Boolean(item.trim())).map((item) => item.trim()) : [];
}

function candidateFromValue(value: unknown): StoryboardCharacterCandidate | undefined {
  const source = recordValue(value);
  const characterId = textValue(source.characterId ?? source.character_id ?? source.id);
  const name = textValue(source.name);
  if (!characterId || !name) return undefined;
  const refs = Array.isArray(source.identityComponentRefs ?? source.identity_component_refs ?? source.promptComponentRefs ?? source.prompt_component_refs)
    ? (source.identityComponentRefs ?? source.identity_component_refs ?? source.promptComponentRefs ?? source.prompt_component_refs) as unknown[]
    : [];
  const identityComponentRefs = refs.flatMap((entry) => {
    const ref = recordValue(entry);
    const componentId = textValue(ref.componentId ?? ref.component_id);
    const componentRevisionId = textValue(ref.componentRevisionId ?? ref.component_revision_id ?? ref.revisionId ?? ref.revision_id);
    return componentId && componentRevisionId
      ? [{ componentId, componentRevisionId, ...(textValue(ref.checksum) ? { checksum: textValue(ref.checksum) } : {}), ...(textValue(ref.label) ? { label: textValue(ref.label) } : {}), ...(textValue(ref.role) ? { role: textValue(ref.role) } : {}) }]
      : [];
  });
  return {
    characterId,
    name,
    canonicalTag: textValue(source.canonicalTag ?? source.canonical_tag) ?? "",
    aliases: stringValues(source.aliases ?? source.jaAliases ?? source.ja_aliases),
    works: stringValues(source.works ?? source.workNames ?? source.work_names),
    identityComponentRefs,
  };
}

function candidatesFromValue(value: unknown): StoryboardCharacterCandidate[] {
  return Array.isArray(value) ? value.flatMap((entry) => { const candidate = candidateFromValue(entry); return candidate ? [candidate] : []; }) : [];
}

function plannerCharacterError(reason: unknown): { query?: string; candidates: StoryboardCharacterCandidate[] } {
  const source = recordValue(reason);
  const detail = recordValue(source.detail);
  return {
    query: textValue(source.characterQuery ?? source.character_query ?? detail.query),
    candidates: candidatesFromValue(source.characterCandidates ?? source.candidates ?? detail.candidates),
  };
}

interface CharacterResolutionReviewProps {
  resolution?: StoryboardCharacterResolution;
  proposal?: StoryboardCharacterProposal;
  candidates?: readonly StoryboardCharacterCandidate[];
  selectedCharacterId?: string;
  onSelectedCharacterIdChange?: (characterId: string) => void;
  onRetryWithSelection?: (characterId: string) => void;
  disabled?: boolean;
}

function CharacterResolutionReview({
  resolution,
  proposal,
  candidates = [],
  selectedCharacterId = "",
  onSelectedCharacterIdChange,
  onRetryWithSelection,
  disabled = false,
}: CharacterResolutionReviewProps) {
  const proposed = proposal ?? resolution?.proposedCharacter;
  const choices = candidates.length > 0 ? candidates : resolution?.candidates ?? [];
  if (!resolution && !proposed && choices.length === 0) return null;
  const effectiveSelection = selectedCharacterId || resolution?.characterId || choices[0]?.characterId || "";
  return <section aria-label="Character resolution" style={{ display: "grid", gap: "var(--space-3)", marginTop: "var(--space-5)" }}>
    <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "var(--space-3)", flexWrap: "wrap" }}>
      <div><p className="eyebrow">CHARACTER / RESOLUTION</p><h3 style={{ margin: 0 }}>Character selection</h3></div>
      {resolution && <Badge tone={resolution.status === "ambiguous" ? "warning" : "info"}>{resolution.status}</Badge>}
    </div>
    {resolution?.query && <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 12 }}>Query: {resolution.query}</p>}
    {resolution?.reason && <Notice tone="info">{resolution.reason}</Notice>}
    {choices.length > 0 && <fieldset style={{ display: "grid", gap: "var(--space-2)", margin: 0, padding: "var(--space-3)", border: "1px solid var(--border-muted)", borderRadius: "var(--radius-md)" }}>
      <legend style={{ padding: "0 var(--space-1)", color: "var(--text-secondary)", fontSize: 11 }}>Character candidates</legend>
      <Select aria-label="Character candidate" value={effectiveSelection} onChange={(event) => onSelectedCharacterIdChange?.(event.currentTarget.value)} disabled={disabled || !onSelectedCharacterIdChange}>
        {choices.map((candidate) => <option key={candidate.characterId} value={candidate.characterId}>{candidate.name}{candidate.canonicalTag ? ` · ${candidate.canonicalTag}` : ""}</option>)}
      </Select>
      <div style={{ display: "grid", gap: "var(--space-1)", color: "var(--text-secondary)", fontSize: 11 }}>
        {choices.map((candidate) => <span key={`${candidate.characterId}-detail`}><strong>{candidate.name}</strong>{candidate.works.length ? ` · ${candidate.works.join(", ")}` : ""}{candidate.aliases.length ? ` · ${candidate.aliases.join(", ")}` : ""}</span>)}
      </div>
      {onRetryWithSelection && <Button variant="secondary" type="button" onClick={() => onRetryWithSelection(effectiveSelection)} disabled={disabled || !effectiveSelection}>Plan with selected Character</Button>}
    </fieldset>}
    {proposed && <Card aria-label="Character proposal">
      <div style={{ display: "grid", gap: "var(--space-2)" }}>
        <strong>Proposed Character: {proposed.name}</strong>
        {proposed.canonicalTag && <span>Canonical tag: {proposed.canonicalTag}</span>}
        <span>Positive identity: {proposed.positivePrompt}</span>
        {proposed.negativePrompt && <span>Negative identity: {proposed.negativePrompt}</span>}
        {proposed.globalStyle && <span>Global style: {proposed.globalStyle}</span>}
        {proposed.invariantOutfit && <span>Invariant outfit: {proposed.invariantOutfit}</span>}
        {proposed.qualityConstraints && <span>Quality constraints: {proposed.qualityConstraints}</span>}
      </div>
    </Card>}
  </section>;
}

function isLegacyPanelProps(props: StoryboardPlannerPanelProps): props is LegacyStoryboardPlannerPanelProps {
  return "storyboardId" in props && "context" in props;
}

function LegacyStoryboardPlannerPanel({
  storyboardId,
  baseRevision,
  context,
  plannerClient,
  imageModelSelectionId,
  initialDirection = "",
  initialSceneCount = STORYBOARD_PLANNER_DEFAULT_SCENE_COUNT,
  onApply,
  onProposalChange,
  closeOnApplySuccess = true,
  onCancel,
}: LegacyStoryboardPlannerPanelProps) {
  const [direction, setDirection] = useState(initialDirection);
  const [sceneCount, setSceneCount] = useState(initialSceneCount);
  const [proposal, setProposal] = useState<LegacyStoryboardPlannerProposal | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [characterCandidates, setCharacterCandidates] = useState<StoryboardCharacterCandidate[]>([]);
  const [characterQuery, setCharacterQuery] = useState("");
  const [selectedCharacterId, setSelectedCharacterId] = useState(context.characterId ?? "");
  const abortRef = useRef<AbortController>();

  const handlePlan = async (characterIdOverride?: string) => {
    if (!plannerClient || busy || !direction.trim() || !Number.isInteger(sceneCount) || sceneCount < STORYBOARD_PLANNER_MIN_SCENE_COUNT || sceneCount > STORYBOARD_PLANNER_MAX_SCENE_COUNT) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    setError(undefined);
    try {
      const planned = await plannerClient.planScenes({
        storyboardId,
        baseRevision,
        direction: direction.trim(),
        sceneCount,
        context,
        characterQuery: characterQuery.trim() || undefined,
        characterId: (characterIdOverride ?? selectedCharacterId).trim() || undefined,
        imageModelSelectionId,
        signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        setProposal(planned);
        setCharacterCandidates(planned.characterResolution?.candidates ?? []);
        setCharacterQuery(planned.characterResolution?.query ?? characterQuery);
        setSelectedCharacterId(planned.characterResolution?.characterId ?? selectedCharacterId);
        onProposalChange?.(planned);
      }
    } catch (reason: unknown) {
      if (!controller.signal.aborted) {
        const characterError = plannerCharacterError(reason);
        if (characterError.candidates.length > 0) {
          setProposal(null);
          onProposalChange?.(undefined);
          setCharacterCandidates(characterError.candidates);
          setCharacterQuery(characterError.query ?? characterQuery);
          setSelectedCharacterId((current) => current && characterError.candidates.some((candidate) => candidate.characterId === current) ? current : "");
        }
        setError(reason instanceof Error ? reason.message : "Storyboard planning failed.");
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = undefined;
      setBusy(false);
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
    abortRef.current = undefined;
    setBusy(false);
    setCharacterCandidates([]);
    setCharacterQuery("");
    setSelectedCharacterId(context.characterId ?? "");
    onProposalChange?.(undefined);
    onCancel();
  };

  const updateScene = (ordinal: number, field: keyof LegacyStoryboardPlannerSceneProposal, value: string | string[]) => {
    if (!proposal) return;
    const next = { ...proposal, scenes: proposal.scenes.map((scene) => scene.ordinal === ordinal ? { ...scene, [field]: value } : scene) };
    setProposal(next);
    onProposalChange?.(next);
  };

  const handleApply = async () => {
    if (!proposal || busy) return;
    setBusy(true);
    setError(undefined);
    try {
      await onApply(proposal);
      if (closeOnApplySuccess) onCancel();
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "The reviewed plan could not be applied.");
    } finally {
      setBusy(false);
    }
  };

  return <Panel className="storyboard-planner-panel" aria-label="Storyboard Assistant planner">
    <div style={{ display: "grid", gap: "var(--space-2)" }}>
      <p className="eyebrow">STORYBOARD / ASSISTANT</p>
      <h2 style={{ margin: 0 }}>Plan scenes with Assistant</h2>
      <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 12 }}>Review typed scene deltas before applying them to this Storyboard.</p>
    </div>
    <div style={{ display: "grid", gap: "var(--space-4)", marginTop: "var(--space-5)" }}>
      <Field label="Planning direction" htmlFor="storyboard-planner-legacy-direction" hint="Describe the story movement and visual continuity.">
        <Textarea id="storyboard-planner-legacy-direction" aria-label="Storyboard planning direction" value={direction} onChange={(event) => setDirection(event.currentTarget.value)} disabled={busy} rows={4} />
      </Field>
      <Field label="Requested scene count" htmlFor="storyboard-planner-legacy-count" hint={`${STORYBOARD_PLANNER_MIN_SCENE_COUNT}–${STORYBOARD_PLANNER_MAX_SCENE_COUNT} scenes.`}>
        <NumberInput id="storyboard-planner-legacy-count" aria-label="Requested scene count" min={STORYBOARD_PLANNER_MIN_SCENE_COUNT} max={STORYBOARD_PLANNER_MAX_SCENE_COUNT} step={1} value={sceneCount} onChange={(event) => setSceneCount(Number(event.currentTarget.value))} disabled={busy} />
      </Field>
      {error && <Notice tone="danger" role="alert">{error}</Notice>}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-2)" }}>
        <Button variant="primary" loading={busy && !proposal} disabled={busy || !direction.trim()} onClick={() => void handlePlan()}>Plan scenes</Button>
        <Button variant="quiet" disabled={busy && !abortRef.current} onClick={handleCancel}>{busy && !proposal ? "Cancel planning" : "Cancel"}</Button>
      </div>
    </div>
    <CharacterResolutionReview
      resolution={proposal?.characterResolution}
      proposal={proposal?.characterProposal}
      candidates={characterCandidates}
      selectedCharacterId={selectedCharacterId}
      onSelectedCharacterIdChange={setSelectedCharacterId}
      onRetryWithSelection={characterCandidates.length > 0 ? (characterId) => { setSelectedCharacterId(characterId); void handlePlan(characterId); } : undefined}
      disabled={busy}
    />
    {proposal && <section aria-label="Storyboard plan review" style={{ display: "grid", gap: "var(--space-4)", marginTop: "var(--space-5)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-2)" }}><div><p className="eyebrow">REVIEW / EDIT</p><h3 style={{ margin: 0 }}>Scene proposal</h3></div><Badge tone="info">{proposal.scenes.length} scenes</Badge></div>
      <Notice tone="info">Planning is review-only. Human edits are retained in the proposal sent to Apply.</Notice>
      <div style={{ display: "grid", gap: "var(--space-4)" }}>
        {proposal.scenes.map((scene) => <Card key={`${proposal.proposalId}-${scene.ordinal}`} aria-label={`Plan scene ${scene.ordinal}`}>
          <div style={{ display: "grid", gap: "var(--space-3)" }}>
            <h4 style={{ margin: 0 }}>Scene {scene.ordinal}</h4>
            <Field label="Title" htmlFor={`storyboard-planner-legacy-${scene.ordinal}-title`}><Input id={`storyboard-planner-legacy-${scene.ordinal}-title`} aria-label={`Plan scene ${scene.ordinal} title`} value={scene.title} onChange={(event) => updateScene(scene.ordinal, "title", event.currentTarget.value)} /></Field>
            <Field label="Description" htmlFor={`storyboard-planner-legacy-${scene.ordinal}-description`}><Textarea id={`storyboard-planner-legacy-${scene.ordinal}-description`} aria-label={`Plan scene ${scene.ordinal} description`} value={scene.description} onChange={(event) => updateScene(scene.ordinal, "description", event.currentTarget.value)} rows={3} /></Field>
            <Field label="Dynamic scene tags" htmlFor={`storyboard-planner-legacy-${scene.ordinal}-tags`}><Textarea id={`storyboard-planner-legacy-${scene.ordinal}-tags`} aria-label={`Plan scene ${scene.ordinal} dynamic scene tags`} value={scene.dynamicTags.join(", ")} onChange={(event) => updateScene(scene.ordinal, "dynamicTags", parseTags(event.currentTarget.value))} rows={2} /></Field>
            <Field label="Negative delta" htmlFor={`storyboard-planner-legacy-${scene.ordinal}-negative`}><Textarea id={`storyboard-planner-legacy-${scene.ordinal}-negative`} aria-label={`Plan scene ${scene.ordinal} negative delta`} value={scene.negativeDelta.join(", ")} onChange={(event) => updateScene(scene.ordinal, "negativeDelta", parseTags(event.currentTarget.value))} rows={2} /></Field>
            <fieldset style={{ display: "grid", gap: "var(--space-2)", margin: 0, padding: "var(--space-3)", border: "1px solid var(--border-muted)", borderRadius: "var(--radius-md)" }}>
              <legend style={{ padding: "0 var(--space-1)", color: "var(--text-secondary)", fontSize: 11 }}>Clothing reinforcement</legend>
              {scene.clothingReinforcement.length === 0 && <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 11 }}>No clothing reinforcement requested for this scene.</p>}
              {scene.clothingReinforcement.map((entry, index) => <div key={`${scene.ordinal}-clothing-${index}`} style={{ color: "var(--text-secondary)", fontSize: 11 }}>{entry.region}: {entry.tags.join(", ")}</div>)}
            </fieldset>
          </div>
        </Card>)}
      </div>
      {error && <Notice tone="danger" role="alert">{error}</Notice>}
      <div style={{ display: "flex", justifyContent: "flex-end", flexWrap: "wrap", gap: "var(--space-2)" }}>
        <Button variant="quiet" disabled={busy} onClick={handleCancel}>Cancel</Button>
        <Button variant="primary" loading={busy} disabled={busy} onClick={() => void handleApply()}>Apply reviewed plan</Button>
      </div>
    </section>}
  </Panel>;
}

function ControlledStoryboardPlannerPanel({
  assistantProviders,
  assistantSelection,
  onAssistantSelectionChange,
  direction,
  onDirectionChange,
  requestedSceneCount,
  onRequestedSceneCountChange,
  proposal,
  onProposalChange,
  onPlan,
  onCancel,
  onApply,
  planning = false,
  applying = false,
  error,
  notice,
  applyIdempotencyKey,
}: ControlledStoryboardPlannerPanelProps) {
  const idPrefix = useId().replace(/:/gu, "");
  const [planAttempted, setPlanAttempted] = useState(false);
  const [tagDrafts, setTagDrafts] = useState<Record<string, string>>({});
  const [clothingTagDrafts, setClothingTagDrafts] = useState<Record<string, string>>({});
  const generatedApplyKey = useRef<string>();
  const proposalIdentity = proposal ? `${proposal.proposalId}:${proposal.proposalChecksum ?? ""}` : "";
  const lastProposalIdentity = useRef(proposalIdentity);
  if (lastProposalIdentity.current !== proposalIdentity) {
    lastProposalIdentity.current = proposalIdentity;
    generatedApplyKey.current = undefined;
  }
  useEffect(() => {
    setTagDrafts({});
    setClothingTagDrafts({});
  }, [proposalIdentity]);

  const selectedProvider = assistantProviders.find((provider) => provider.providerId === assistantSelection.providerId);
  const models = availableModels(selectedProvider);
  const selectedModel = models.find((model) => model.modelId === assistantSelection.modelId);
  const requestValidation = useMemo(() => validateStoryboardPlannerPlanRequest({
    direction,
    requestedSceneCount: typeof requestedSceneCount === "number" ? requestedSceneCount : undefined,
    providerId: assistantSelection.providerId,
    modelId: assistantSelection.modelId,
  }), [assistantSelection.modelId, assistantSelection.providerId, direction, requestedSceneCount]);
  const selectionError = !selectedProvider || selectedProvider.disabled
    ? "Choose an available Assistant provider."
    : !selectedModel || selectedModel.disabled
      ? "Choose an available Assistant model."
      : undefined;
  const canPlan = requestValidation.valid && !selectionError && !planning;
  const proposalValidation = proposal
    ? validateStoryboardPlannerProposal(proposal, typeof requestedSceneCount === "number" ? requestedSceneCount : undefined)
    : { valid: false, errors: [] };
  const proposalDisplayable = proposal
    ? isRenderableStoryboardPlannerProposal(proposal, typeof requestedSceneCount === "number" ? requestedSceneCount : undefined)
    : false;
  const canApply = Boolean(proposal && proposalValidation.valid && proposal.proposalChecksum && !applying);

  const handleProviderChange = (providerId: string) => {
    const provider = assistantProviders.find((item) => item.providerId === providerId);
    const nextModel = provider?.models.find((model) => !model.disabled) ?? provider?.models[0];
    onAssistantSelectionChange({ providerId, modelId: nextModel?.modelId ?? "" });
  };

  const handlePlan = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setPlanAttempted(true);
    if (!canPlan || typeof requestedSceneCount !== "number") return;
    onPlan({ direction: direction.trim(), requestedSceneCount, providerId: assistantSelection.providerId, modelId: assistantSelection.modelId });
  };

  const updateProposal = (update: (current: StoryboardPlannerProposal) => StoryboardPlannerProposal) => {
    if (!proposal || !proposalDisplayable) return;
    onProposalChange(update(proposal));
  };

  const updateSceneText = (key: string, field: EditableTextField, value: string) => {
    updateProposal((current) => ({
      ...current,
      scenes: current.scenes.map((scene) => {
        if (sceneKey(scene) !== key) return scene;
        const patch = field === "negativeDelta" ? { negativeDelta: parseTags(value) } : { [field]: value };
        return { ...scene, ...patch, editedFields: markEdited(scene, field) };
      }),
    }));
  };

  const updateSceneTags = (key: string, value: string) => {
    setTagDrafts((current) => ({ ...current, [key]: value }));
    updateProposal((current) => ({
      ...current,
      scenes: current.scenes.map((scene) => sceneKey(scene) === key ? { ...scene, dynamicTags: parseTags(value), editedFields: markEdited(scene, "dynamicTags") } : scene),
    }));
  };

  const updateClothing = (key: string, entryIndex: number, patch: Partial<StoryboardPlannerClothingReinforcement>) => {
    updateProposal((current) => ({
      ...current,
      scenes: current.scenes.map((scene) => sceneKey(scene) !== key ? scene : {
        ...scene,
        clothingReinforcement: scene.clothingReinforcement.map((entry, index) => index === entryIndex ? { ...entry, ...patch } : entry),
        editedFields: markEdited(scene, "clothingReinforcement"),
      }),
    }));
  };

  const addClothing = (key: string) => {
    updateProposal((current) => ({
      ...current,
      scenes: current.scenes.map((scene) => sceneKey(scene) !== key || scene.clothingReinforcement.length >= STORYBOARD_PLANNER_MAX_CLOTHING_REINFORCEMENTS ? scene : {
        ...scene,
        clothingReinforcement: [...scene.clothingReinforcement, { region: "", tags: [], instruction: "" }],
        editedFields: markEdited(scene, "clothingReinforcement"),
      }),
    }));
  };

  const removeClothing = (key: string, entryIndex: number) => {
    updateProposal((current) => ({
      ...current,
      scenes: current.scenes.map((scene) => sceneKey(scene) !== key ? scene : {
        ...scene,
        clothingReinforcement: scene.clothingReinforcement.filter((_entry, index) => index !== entryIndex),
        editedFields: markEdited(scene, "clothingReinforcement"),
      }),
    }));
  };

  const handleApply = () => {
    if (!proposal || !proposalValidation.valid || !proposal.proposalChecksum) return;
    const key = applyIdempotencyKey?.trim() || generatedApplyKey.current || createLocalIdempotencyKey();
    generatedApplyKey.current = key;
    onApply(createStoryboardPlannerApplyInput(proposal, key));
  };

  return <Panel className="storyboard-planner-panel" aria-label="Storyboard Assistant planner">
    <div style={{ display: "grid", gap: "var(--space-2)" }}><p className="eyebrow">STORYBOARD / ASSISTANT</p><h2 style={{ margin: 0 }}>Plan scenes with Assistant</h2><p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 12 }}>Describe the sequence, review the typed scene deltas, then apply them to the current Storyboard.</p></div>
    <form onSubmit={handlePlan} style={{ display: "grid", gap: "var(--space-4)", marginTop: "var(--space-5)" }}>
      <Field label="Natural-language direction" htmlFor={fieldId(idPrefix, "direction")} hint={`Up to ${STORYBOARD_PLANNER_MAX_DIRECTION_LENGTH} characters. Planning does not generate images.`}><Textarea id={fieldId(idPrefix, "direction")} value={direction} maxLength={STORYBOARD_PLANNER_MAX_DIRECTION_LENGTH} onChange={(event) => onDirectionChange(event.currentTarget.value)} rows={4} placeholder="Describe the story movement, mood, and visual continuity…" disabled={planning} /></Field>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "var(--space-3)" }}>
        <Field label="Requested scene count" htmlFor={fieldId(idPrefix, "scene-count")} hint={`${STORYBOARD_PLANNER_MIN_SCENE_COUNT}–${STORYBOARD_PLANNER_MAX_SCENE_COUNT} scenes.`}><NumberInput id={fieldId(idPrefix, "scene-count")} aria-label="Requested scene count" min={STORYBOARD_PLANNER_MIN_SCENE_COUNT} max={STORYBOARD_PLANNER_MAX_SCENE_COUNT} step={1} value={requestedSceneCount} onChange={(event) => onRequestedSceneCountChange(event.currentTarget.value === "" ? "" : Number(event.currentTarget.value))} disabled={planning} /></Field>
        <Field label="Assistant provider" htmlFor={fieldId(idPrefix, "provider")}><Select id={fieldId(idPrefix, "provider")} aria-label="Assistant provider" value={assistantSelection.providerId} onChange={(event) => handleProviderChange(event.currentTarget.value)} disabled={planning || assistantProviders.length === 0}>{assistantProviders.length === 0 && <option value="">No providers available</option>}{assistantProviders.map((provider) => <option key={provider.providerId} value={provider.providerId} disabled={provider.disabled}>{provider.label}</option>)}</Select></Field>
        <Field label="Assistant model" htmlFor={fieldId(idPrefix, "model")}><Select id={fieldId(idPrefix, "model")} aria-label="Assistant model" value={assistantSelection.modelId} onChange={(event) => onAssistantSelectionChange({ ...assistantSelection, modelId: event.currentTarget.value })} disabled={planning || !selectedProvider || models.length === 0}>{models.length === 0 && <option value="">No models available</option>}{models.map((model) => <option key={model.modelId} value={model.modelId} disabled={model.disabled}>{model.label}</option>)}</Select></Field>
      </div>
      {planAttempted && (requestValidation.errors.length > 0 || selectionError) && <Notice tone="warning" role="alert">{[...requestValidation.errors, ...(selectionError ? [selectionError] : [])].slice(0, 3).map((message) => <span key={message} style={{ display: "block" }}>{message}</span>)}</Notice>}
      {error && <Notice tone="danger" role="alert">{error}</Notice>}{notice && <Notice tone="info">{notice}</Notice>}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-2)" }}><Button variant="primary" type="submit" loading={planning} disabled={!canPlan}>Plan scenes with Assistant</Button><Button variant="quiet" type="button" onClick={onCancel} disabled={applying}>Cancel</Button></div>
    </form>
    <CharacterResolutionReview
      resolution={proposal?.characterResolution}
      proposal={proposal?.characterProposal}
      candidates={proposal?.characterResolution?.candidates}
      disabled={planning || applying}
    />
    {!proposal && <EmptyState title="No proposal yet">Plan scenes to receive a reviewable, editable proposal.</EmptyState>}
    {proposal && !proposalDisplayable && <Notice tone="warning" role="alert" style={{ marginTop: "var(--space-5)" }}><strong>Proposal unavailable for review.</strong><span style={{ display: "block", marginTop: "var(--space-1)" }}>{proposalValidation.errors[0] ?? "The Assistant proposal is malformed."}</span></Notice>}
    {proposal && proposalDisplayable && <section aria-label="Assistant scene proposal" style={{ display: "grid", gap: "var(--space-4)", marginTop: "var(--space-5)" }}>
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "var(--space-3)", flexWrap: "wrap" }}><div><p className="eyebrow">REVIEW / EDIT</p><h3 style={{ margin: 0 }}>Scene proposal</h3></div><Badge tone="info">{proposal.scenes.length} scenes · review before Apply</Badge></div>
      <Notice tone="info">Human edits are kept in the proposal and sent explicitly with Apply. Global Character and outfit material stays reusable.</Notice>
      <div style={{ display: "grid", gap: "var(--space-4)" }}>{proposal.scenes.map((scene, sceneIndex) => {
        const key = sceneKey(scene);
        const sceneLabel = `Scene ${scene.ordinal || sceneIndex + 1}`;
        return <Card key={key} aria-label={`${sceneLabel} proposal`}><div style={{ display: "grid", gap: "var(--space-3)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--space-2)" }}><h4 style={{ margin: 0 }}>{sceneLabel}</h4>{scene.editedFields && scene.editedFields.length > 0 && <Badge tone="ready">Edited</Badge>}</div>
          <Field label={textFieldLabels.title} htmlFor={fieldId(idPrefix, `${key}-title`)}><Input id={fieldId(idPrefix, `${key}-title`)} aria-label={`${sceneLabel} title`} value={scene.title} maxLength={textFieldMaxLengths.title} onChange={(event) => updateSceneText(key, "title", event.currentTarget.value)} /></Field>
          <Field label={textFieldLabels.description} htmlFor={fieldId(idPrefix, `${key}-description`)}><Textarea id={fieldId(idPrefix, `${key}-description`)} aria-label={`${sceneLabel} scene intent`} value={scene.description} maxLength={textFieldMaxLengths.description} rows={3} onChange={(event) => updateSceneText(key, "description", event.currentTarget.value)} /></Field>
          <Field label="Dynamic scene tags" htmlFor={fieldId(idPrefix, `${key}-tags`)} hint="Comma or newline separated; scene-local tags only."><Textarea id={fieldId(idPrefix, `${key}-tags`)} aria-label={`${sceneLabel} dynamic scene tags`} value={tagDrafts[key] ?? scene.dynamicTags.join(", ")} maxLength={STORYBOARD_PLANNER_MAX_TAGS * STORYBOARD_PLANNER_MAX_TAG_LENGTH} rows={2} onChange={(event) => updateSceneTags(key, event.currentTarget.value)} /></Field>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: "var(--space-3)" }}>{(["poseAction", "expression", "compositionCamera", "environmentBackground"] as const).map((field) => <Field key={field} label={textFieldLabels[field]} htmlFor={fieldId(idPrefix, `${key}-${field}`)}><Textarea id={fieldId(idPrefix, `${key}-${field}`)} aria-label={`${sceneLabel} ${textFieldLabels[field]}`} value={scene[field]} maxLength={textFieldMaxLengths[field]} rows={2} onChange={(event) => updateSceneText(key, field, event.currentTarget.value)} /></Field>)}</div>
          <fieldset style={{ display: "grid", gap: "var(--space-3)", minWidth: 0, margin: 0, padding: "var(--space-3)", border: "1px solid var(--border-muted)", borderRadius: "var(--radius-md)" }}><legend style={{ padding: "0 var(--space-1)", color: "var(--text-secondary)", fontSize: 11, fontWeight: 600 }}>Clothing reinforcement</legend>{scene.clothingReinforcement.length === 0 && <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: 11 }}>No clothing reinforcement requested for this scene.</p>}{scene.clothingReinforcement.map((entry, entryIndex) => <div key={`${key}-clothing-${entryIndex}`} style={{ display: "grid", gap: "var(--space-2)", padding: "var(--space-3)", border: "1px solid var(--border-muted)", borderRadius: "var(--radius-sm)" }}><div style={{ display: "grid", gridTemplateColumns: "minmax(120px, .7fr) minmax(160px, 1fr) auto", gap: "var(--space-2)", alignItems: "end" }}><Field label="Region" htmlFor={fieldId(idPrefix, `${key}-clothing-${entryIndex}-region`)}><Input id={fieldId(idPrefix, `${key}-clothing-${entryIndex}-region`)} aria-label={`${sceneLabel} clothing reinforcement region ${entryIndex + 1}`} value={entry.region} maxLength={STORYBOARD_PLANNER_MAX_CLOTHING_REGION_LENGTH} onChange={(event) => updateClothing(key, entryIndex, { region: event.currentTarget.value })} /></Field><Field label="Tags" htmlFor={fieldId(idPrefix, `${key}-clothing-${entryIndex}-tags`)}><Input id={fieldId(idPrefix, `${key}-clothing-${entryIndex}-tags`)} aria-label={`${sceneLabel} clothing reinforcement tags ${entryIndex + 1}`} value={clothingTagDrafts[`${key}:${entryIndex}`] ?? entry.tags.join(", ")} maxLength={STORYBOARD_PLANNER_MAX_CLOTHING_TAGS * STORYBOARD_PLANNER_MAX_TAG_LENGTH} onChange={(event) => { const tagKey = `${key}:${entryIndex}`; setClothingTagDrafts((current) => ({ ...current, [tagKey]: event.currentTarget.value })); updateClothing(key, entryIndex, { tags: parseClothingTags(event.currentTarget.value) }); }} /></Field><Button variant="quiet" type="button" onClick={() => removeClothing(key, entryIndex)} aria-label={`Remove ${sceneLabel} clothing reinforcement ${entryIndex + 1}`}>Remove</Button></div><Field label="Reinforcement note" htmlFor={fieldId(idPrefix, `${key}-clothing-${entryIndex}-instruction`)}><Input id={fieldId(idPrefix, `${key}-clothing-${entryIndex}-instruction`)} aria-label={`${sceneLabel} clothing reinforcement note ${entryIndex + 1}`} value={entry.instruction ?? ""} maxLength={STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH} onChange={(event) => updateClothing(key, entryIndex, { instruction: event.currentTarget.value })} /></Field></div>)}<Button variant="secondary" type="button" onClick={() => addClothing(key)} disabled={scene.clothingReinforcement.length >= STORYBOARD_PLANNER_MAX_CLOTHING_REINFORCEMENTS}>Add clothing reinforcement</Button></fieldset>
          <Field label={textFieldLabels.negativeDelta} htmlFor={fieldId(idPrefix, `${key}-negative-delta`)} hint="Scene-local constraints; global negative material stays outside the proposal."><Textarea id={fieldId(idPrefix, `${key}-negative-delta`)} aria-label={`${sceneLabel} negative delta`} value={scene.negativeDelta.join(", ")} maxLength={STORYBOARD_PLANNER_MAX_NEGATIVE_DELTA_LENGTH} rows={2} onChange={(event) => updateSceneText(key, "negativeDelta", event.currentTarget.value)} /></Field>
        </div></Card>;
      })}</div>
      {proposalValidation.errors.length > 0 && <Notice tone="warning" role="alert">{proposalValidation.errors.slice(0, 3).map((message) => <span key={message} style={{ display: "block" }}>{message}</span>)}</Notice>}
      <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "flex-end", gap: "var(--space-2)" }}><Button variant="quiet" type="button" onClick={onCancel} disabled={applying}>Cancel</Button><Button variant="primary" type="button" onClick={handleApply} loading={applying} disabled={!canApply}>Apply to Sequence</Button></div>
    </section>}
  </Panel>;
}

/** Render either the standalone controlled panel or the legacy host adapter. */
export function StoryboardPlannerPanel(props: StoryboardPlannerPanelProps) {
  return isLegacyPanelProps(props)
    ? <LegacyStoryboardPlannerPanel {...props} />
    : <ControlledStoryboardPlannerPanel {...props} />;
}
