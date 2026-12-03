import { useEffect, useMemo, useRef, useState } from "react";
import { Input, NumberInput, SelectMenu } from "./StudioPrimitives";
import "./VariationProgramComposer.css";
import { StudioApiError } from "./api/client";
import type { Job } from "./api/types";
import type { ImageGenerationSemanticInput, ImageModelSelection } from "./api/imageGenerationTypes";
import type { LibraryAsset } from "./api/coreTypes";
import type { PresetRevision } from "./api/presetTypes";
import type { ProtectedMediaLoader } from "./Gallery";
import { StyleComparisonWorkspace } from "./StyleComparisonWorkspace";
import { VariationProgramCombinationInspector } from "./VariationProgramCombinationInspector";
import {
  BUILT_IN_SCENE_ROLES,
  type PromptComponent,
  type PromptProgram,
  type PromptProgramCombination,
  type PromptProgramLock,
  type PromptProgramPreview,
  type PromptProgramPreviewSummary,
  type PromptProgramStage,
  type PromptStageMode,
  type PromptStageOverride,
  type PromptSchema,
  type VariationSceneSet,
  type VariationSequenceProjectionResult,
  type VariationProgramApiClient,
} from "./api/variationProgramTypes";

export interface VariationProgramComposerProps {
  apiClient: VariationProgramApiClient;
  imageRequest: ImageGenerationSemanticInput;
  imageRequestFingerprint?: string;
  onJobCreated: (job: Job) => void;
  imageModelLabel?: string;
  styleSourceBlockedReason?: string;
  assets?: readonly LibraryAsset[];
  presets?: readonly PresetRevision[];
  models?: readonly ImageModelSelection[];
  loadAssetMedia?: ProtectedMediaLoader;
  /** Optional integration hook for the existing Sequence surface. */
  onSequenceCreated?: (result: VariationSequenceProjectionResult) => void;
  onOpenMaterials?: () => void;
}

interface OverrideState {
  mode: PromptStageMode;
  fixedComponentRevisionId?: string;
  namespacePrefix?: string;
}
type OverrideMap = Record<string, OverrideState>;

const roleLabels: Record<string, string> = { pose: "Pose", character: "Character", outfit: "Outfit", expression: "Expression", situation: "Situation", composition: "Composition", background: "Background", camera: "Camera", lighting: "Lighting" };
const CANONICAL_DIRECT_PROGRAM_ID = "vpg_direct_compose";
const CANONICAL_DIRECT_PROGRAM_REVISION_ID = "vpgr_direct_compose_v1";
const CANONICAL_PROMPT_SCHEMA_ID = "vps_default";
const CANONICAL_PROMPT_SCHEMA_REVISION_ID = "vpsr_default_v1";
const DIRECT_COMPOSE_ROLE_SET = new Set(["pose", "character", "outfit", "expression", "situation", "composition", "background", "camera", "lighting"]);
const roleLabel = (role: string) => roleLabels[role] ?? role.replace(/[_.-]+/g, " ").replace(/\b\w/g, (item) => item.toUpperCase());
const keyFor = (stageId: string, slotIndex?: number) => `${stageId}:${slotIndex === undefined ? "common" : slotIndex}`;
const stageRoles = [...BUILT_IN_SCENE_ROLES];
const defaultFingerprint = (input: ImageGenerationSemanticInput): string => { try { return JSON.stringify(input); } catch { return ""; } };
const newOperationKey = (prefix: string) => `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
const errorMessage = (error: unknown): string => error instanceof StudioApiError || error instanceof Error && error.message.trim() ? error.message : "The Prompt Program request could not be completed.";

function defaultStage(role: string): PromptProgramStage { return { stageId: role, roleId: role, label: roleLabel(role), required: role !== "camera" && role !== "lighting", repeat: role === "character" || role === "outfit" || role === "expression" ? "slot" : "once", defaultMode: role === "camera" || role === "lighting" ? "off" : "random", optional: role === "camera" || role === "lighting" }; }
function initialOverrides(stages: PromptProgramStage[]): OverrideMap {
  return Object.fromEntries(stages.flatMap((stage) => [{ key: keyFor(stage.stageId), value: { mode: stage.defaultMode ?? (stage.optional ? "off" : "random") } as OverrideState }]).map(({ key, value }) => [key, value]));
}
function isSlotStage(stage: PromptProgramStage): boolean { return stage.repeat === "slot" || stage.repeat === "party"; }
function isCompatibleDirectComposeProgram(program: PromptProgram): boolean {
  const revision = program.latestRevision;
  if (!revision) return false;
  return program.status === "active" && (revision.programKind ?? revision.kind) === "direct_compose" && (revision.maxPartySize ?? 0) >= 1 && (revision.maxPartySize ?? 0) <= 3 && Boolean(revision.stages?.some((stage) => DIRECT_COMPOSE_ROLE_SET.has(stage.roleId)));
}
function isCompatiblePromptSchema(schema: PromptSchema): boolean {
  return schema.status === "active" && Boolean(schema.latestRevision) && (schema.latestRevision?.categoryOrder ?? []).includes("positive");
}
function isCharacterSceneProgram(program: PromptProgram): boolean {
  const revision = program.latestRevision;
  return program.status === "active" && Boolean(revision) && (revision?.programKind ?? revision?.kind) === "character_scene";
}
function isCharacterSceneCollectionProgram(program: PromptProgram): boolean {
  if (!isCharacterSceneProgram(program)) return false;
  const label = `${program.label} ${program.latestRevision?.label ?? ""}`;
  return /collection/i.test(label) || program.programId.includes("character_scene_set");
}
function rankVariationProgram(program: PromptProgram): number {
  if (isCharacterSceneCollectionProgram(program)) return 0;
  if (isCharacterSceneProgram(program)) return 1;
  return 2;
}
function isCharacterScenePromptSchema(schema: PromptSchema): boolean {
  const revision = schema.latestRevision;
  if (!isCompatiblePromptSchema(schema) || (revision?.reusableTags?.length ?? 0) === 0) return false;
  const categories = new Set(revision?.categoryOrder ?? []);
  return ["pose", "character", "outfit", "expression", "background"].every((category) => categories.has(category));
}
function poseFrameCountFor(combination: PromptProgramCombination, components: PromptComponent[]): number | undefined {
  if (combination.poseFrameCount !== undefined) return combination.poseFrameCount;
  const poseMember = combination.members.find((member) => member.roleId === "pose");
  const component = poseMember && components.find((item) => item.componentId === poseMember.componentId && item.latestRevisionId === poseMember.componentRevisionId);
  return component?.latestRevision?.metadata.frameCount;
}

export function VariationProgramComposer({ apiClient, imageRequest, imageRequestFingerprint, onJobCreated, imageModelLabel, onSequenceCreated, assets, presets, models, loadAssetMedia, styleSourceBlockedReason, onOpenMaterials }: VariationProgramComposerProps) {
  const [programs, setPrograms] = useState<PromptProgram[]>([]);
  const [directStyleProgram, setDirectStyleProgram] = useState<PromptProgram>();
  const [directStyleSource, setDirectStyleSource] = useState<{ preview: PromptProgramPreview; fingerprint: string }>();
  const [schemas, setSchemas] = useState<PromptSchema[]>([]);
  const [programId, setProgramId] = useState("");
  const [schemaId, setSchemaId] = useState("");
  const [components, setComponents] = useState<PromptComponent[]>([]);
  const [sceneSets, setSceneSets] = useState<VariationSceneSet[]>([]);
  const [sceneSetByStage, setSceneSetByStage] = useState<Record<string, string>>({});
  const [manualNamespaceByStage, setManualNamespaceByStage] = useState<Record<string, string>>({});
  const [overrides, setOverrides] = useState<OverrideMap>({});
  const [partySize, setPartySize] = useState<"auto" | 1 | 2 | 3>("auto");
  const [sampleCount, setSampleCount] = useState(8);
  const [masterSeed, setMasterSeed] = useState("");
  const [preview, setPreview] = useState<PromptProgramPreview>();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [locks, setLocks] = useState<Record<string, PromptProgramLock[]>>({});
  const [recent, setRecent] = useState<PromptProgramPreviewSummary[]>([]);
  const [fingerprintAtPreview, setFingerprintAtPreview] = useState("");
  const [revisionAtPreview, setRevisionAtPreview] = useState("");
  const [configAtPreview, setConfigAtPreview] = useState("");
  const [fixedFilters, setFixedFilters] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [sequenceBusyId, setSequenceBusyId] = useState<string>();
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const scopeEpoch = useRef(0);

  const fingerprint = imageRequestFingerprint ?? defaultFingerprint(imageRequest);
  const selectedProgram = programs.find((item) => item.programId === programId) ?? programs.find(isCharacterSceneCollectionProgram) ?? programs.find(isCharacterSceneProgram) ?? programs.find((item) => item.programId === CANONICAL_DIRECT_PROGRAM_ID && item.latestRevisionId === CANONICAL_DIRECT_PROGRAM_REVISION_ID && isCompatibleDirectComposeProgram(item)) ?? programs[0];
  const selectedSchema = schemas.find((item) => item.promptSchemaId === schemaId) ?? schemas.find(isCharacterScenePromptSchema) ?? schemas.find((item) => item.promptSchemaId === CANONICAL_PROMPT_SCHEMA_ID && item.latestRevisionId === CANONICAL_PROMPT_SCHEMA_REVISION_ID && isCompatiblePromptSchema(item)) ?? schemas[0];
  const stages = useMemo(() => {
    const fromServer = selectedProgram?.latestRevision?.stages ?? [];
    return fromServer.length ? fromServer : stageRoles.map(defaultStage);
  }, [selectedProgram]);
  const poseControlsParty = stages.some(stage => stage.providesPartySize === true);
  useEffect(() => { if (selectedProgram && !poseControlsParty && partySize === "auto") setPartySize(1); }, [selectedProgram, poseControlsParty, partySize]);
  const fixedPoseId = Object.entries(overrides).find(([key, value]) => stages.some(stage => stage.roleId === "pose" && key === keyFor(stage.stageId)) && value.mode === "fixed")?.[1].fixedComponentRevisionId;
  const fixedPoseParty = components.find(item => item.latestRevisionId === fixedPoseId)?.latestRevision?.metadata.partySizes?.[0];
  const slots = partySize === "auto" ? (fixedPoseParty ?? preview?.combinations[0]?.partySize ?? 1) : partySize;
  const activeComponents = useMemo(() => components.filter((item) => item.status === "active" && item.componentKind === "selectable"), [components]);
  const selected = useMemo(() => preview?.combinations.filter((item) => selectedIds.includes(item.combinationId)) ?? [], [preview, selectedIds]);
  const oneSelected = selected.length === 1 ? selected[0] : undefined;
  const configFingerprint = JSON.stringify({ partySize, overrides });
  const stale = Boolean(preview && (fingerprintAtPreview !== fingerprint || revisionAtPreview !== `${selectedProgram?.latestRevisionId ?? ""}:${selectedSchema?.latestRevisionId ?? ""}` || configAtPreview !== configFingerprint));
  const coreStages = stages;
  const directStyleSchema = schemas.find((item) => item.promptSchemaId === CANONICAL_PROMPT_SCHEMA_ID && isCompatiblePromptSchema(item)) ?? schemas.find(isCompatiblePromptSchema);
  const styleSource = directStyleSource
    ? { previewId: directStyleSource.preview.previewId, combinationId: directStyleSource.preview.combinations[0].combinationId }
    : preview && oneSelected ? { previewId: preview.previewId, combinationId: oneSelected.combinationId } : undefined;
  const styleSourceStale = busy || (directStyleSource ? directStyleSource.fingerprint !== fingerprint : stale);

  useEffect(() => {
    let mounted = true;
    scopeEpoch.current += 1;
    setDirectStyleProgram(undefined); setDirectStyleSource(undefined);
    setPreview(undefined); setSelectedIds([]); setLocks({}); setComponents([]); setRecent([]);
    setPrograms([]); setSchemas([]); setProgramId(""); setSchemaId(""); setSceneSets([]); setSceneSetByStage({}); setManualNamespaceByStage({});
    setSequenceBusyId(undefined); setNotice(undefined);
    setBusy(true); setError(undefined);
    const sceneSetsRequest = apiClient.listSceneSets?.().catch(() => [] as VariationSceneSet[]) ?? Promise.resolve([] as VariationSceneSet[]);
    Promise.all([apiClient.listPrograms(), apiClient.listPromptSchemas(), apiClient.listComponents({ status: "active", includeRevisions: true }), apiClient.listPreviews(20), sceneSetsRequest]).then(([nextPrograms, nextSchemas, nextComponents, nextRecent, nextSceneSets]) => {
      if (!mounted) return;
      const variationPrograms = nextPrograms.filter(item => (item.latestRevision?.programKind ?? item.latestRevision?.kind) !== "direct_compose").slice().sort((left, right) => rankVariationProgram(left) - rankVariationProgram(right) || left.label.localeCompare(right.label, undefined, { sensitivity: "base" }));
      setDirectStyleProgram(nextPrograms.find((item) => item.programId === CANONICAL_DIRECT_PROGRAM_ID && isCompatibleDirectComposeProgram(item)) ?? nextPrograms.find(isCompatibleDirectComposeProgram));
      setPrograms(variationPrograms); setSchemas(nextSchemas); setComponents(nextComponents); setRecent(nextRecent); setSceneSets(nextSceneSets);
      const firstProgram = variationPrograms.find(isCharacterSceneCollectionProgram) ?? variationPrograms.find(isCharacterSceneProgram) ?? variationPrograms[0];
      const firstSchema = nextSchemas.find(isCharacterScenePromptSchema) ?? nextSchemas.find((item) => item.promptSchemaId === CANONICAL_PROMPT_SCHEMA_ID && item.latestRevisionId === CANONICAL_PROMPT_SCHEMA_REVISION_ID && isCompatiblePromptSchema(item)) ?? nextSchemas[0];
      setProgramId((current) => current || firstProgram?.programId || ""); setSchemaId((current) => current || firstSchema?.promptSchemaId || "");
      setOverrides(initialOverrides(firstProgram?.latestRevision?.stages ?? stageRoles.map(defaultStage)));
    }).catch((reason: unknown) => { if (mounted) setError(errorMessage(reason)); }).finally(() => { if (mounted) setBusy(false); });
    return () => { mounted = false; scopeEpoch.current += 1; };
  }, [apiClient]);

  const refreshRecent = async (epoch: number) => { try { const rows = await apiClient.listPreviews(20); if (epoch === scopeEpoch.current) setRecent(rows); } catch (reason: unknown) { if (epoch === scopeEpoch.current) setError(errorMessage(reason)); } };
  const updateOverride = (stageId: string, slotIndex: number | undefined, next: Partial<OverrideState>) => setOverrides((current) => ({ ...current, [keyFor(stageId, slotIndex)]: { ...(current[keyFor(stageId, slotIndex)] ?? { mode: "random" }), ...next } }));
  const getOverride = (stageId: string, slotIndex?: number): OverrideState => overrides[keyFor(stageId, slotIndex)] ?? overrides[keyFor(stageId)] ?? { mode: "random" };
  const selectSceneSet = (stage: PromptProgramStage, value: string) => {
    const selected = sceneSets.find((item) => item.id === value);
    const current = getOverride(stage.stageId);
    if (selected) {
      if (!sceneSets.some((item) => item.namespacePrefix === current.namespacePrefix)) {
        setManualNamespaceByStage((previous) => ({ ...previous, [stage.stageId]: current.namespacePrefix ?? "" }));
      }
      setSceneSetByStage((previous) => ({ ...previous, [stage.stageId]: selected.id }));
      updateOverride(stage.stageId, undefined, { namespacePrefix: selected.namespacePrefix });
      return;
    }
    setSceneSetByStage((previous) => ({ ...previous, [stage.stageId]: "" }));
    updateOverride(stage.stageId, undefined, { namespacePrefix: manualNamespaceByStage[stage.stageId] || undefined });
  };
  const editNamespace = (stage: PromptProgramStage, value: string) => {
    setManualNamespaceByStage((previous) => ({ ...previous, [stage.stageId]: value }));
    setSceneSetByStage((previous) => ({ ...previous, [stage.stageId]: "" }));
    updateOverride(stage.stageId, undefined, { namespacePrefix: value || undefined, fixedComponentRevisionId: undefined });
  };
  const candidatesFor = (stage: PromptProgramStage, slotIndex?: number) => {
    const override = getOverride(stage.stageId, slotIndex);
    const role = stage.roleId;
    return activeComponents.filter((item) => item.roleId === role && (role !== "pose" || partySize === "auto" || !item.latestRevision?.metadata.partySizes?.length || item.latestRevision.metadata.partySizes.includes(partySize)) && (!override.namespacePrefix || item.namespacePath.startsWith(override.namespacePrefix)));
  };
  const overridePayload = (): PromptStageOverride[] => stages.flatMap((stage) => {
    const indexes = isSlotStage(stage) ? Array.from({ length: slots }, (_, index) => index) : [undefined];
    return indexes.map((slotIndex) => { const override = getOverride(stage.stageId, slotIndex); return { stageId: stage.stageId, ...(slotIndex === undefined ? {} : { slotIndex }), mode: override.mode, ...(override.fixedComponentRevisionId ? { fixedComponentRevisionId: override.fixedComponentRevisionId } : {}), ...(override.namespacePrefix ? { namespacePrefix: override.namespacePrefix } : {}) }; });
  });

  const isFixedOnly = coreStages.length > 0 && coreStages.every((stage) => {
    const indexes = isSlotStage(stage) ? Array.from({ length: slots }, (_, index) => index) : [undefined];
    return indexes.every((slotIndex) => {
      const mode = getOverride(stage.stageId, slotIndex).mode;
      return mode === "fixed" || (mode === "off" && (stage.optional || stage.roleId === "camera" || stage.roleId === "lighting"));
    });
  });

  useEffect(() => {
    if (isFixedOnly && sampleCount > 1) setSampleCount(1);
  }, [isFixedOnly, sampleCount]);

  const createDirectStyleSource = async () => {
    if (busy || styleSourceBlockedReason || !directStyleProgram?.latestRevision || !directStyleSchema?.latestRevision) return;
    const epoch = scopeEpoch.current;
    setBusy(true); setError(undefined);
    try {
      const next = await apiClient.createPreview({
        imageRequest,
        programRevisionId: directStyleProgram.latestRevision.programRevisionId,
        promptSchemaRevisionId: directStyleSchema.latestRevision.promptSchemaRevisionId,
        sampleCount: 1,
        requestedPartySize: 1,
        // 共通Promptにランダムな人物・画風を混ぜず、全stageを明示的にOffへ固定する。
        stageOverrides: directStyleProgram.latestRevision.stages.map((stage) => ({ stageId: stage.stageId, ...(isSlotStage(stage) ? { slotIndex: 0 } : {}), mode: "off" })),
        idempotencyKey: newOperationKey("style-common-preview"),
      });
      if (epoch !== scopeEpoch.current) return;
      if (next.combinations.length !== 1) throw new Error("共通条件Previewは1件である必要があります。");
      setDirectStyleSource({ preview: next, fingerprint });
      setSelectedIds([]);
      await refreshRecent(epoch);
    } catch (reason: unknown) { if (epoch === scopeEpoch.current) setError(errorMessage(reason)); }
    finally { if (epoch === scopeEpoch.current) setBusy(false); }
  };
  const createPreview = async () => {
    if (!selectedProgram?.latestRevision || !selectedSchema?.latestRevision || busy) return;
    const epoch = scopeEpoch.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const next = await apiClient.createPreview({ imageRequest: { ...imageRequest, generationSettings: imageRequest.generationSettings ? { ...imageRequest.generationSettings } : undefined }, programRevisionId: selectedProgram.latestRevision.programRevisionId, promptSchemaRevisionId: selectedSchema.latestRevision.promptSchemaRevisionId, sampleCount, ...(masterSeed.trim() ? { masterSeed: Math.max(0, Math.floor(Number(masterSeed))) } : {}), partySize, stageOverrides: overridePayload(), idempotencyKey: newOperationKey("variation-program-preview") });
      if (epoch !== scopeEpoch.current) return;
      setDirectStyleSource(undefined); setPreview(next); setSelectedIds([]); setLocks({}); setFingerprintAtPreview(fingerprint); setRevisionAtPreview(`${selectedProgram.latestRevisionId}:${selectedSchema.latestRevisionId}`); setConfigAtPreview(configFingerprint); setNotice(`${next.combinations.length} combinations ready. Preview did not create a Run.`); await refreshRecent(epoch);
    } catch (reason: unknown) { if (epoch === scopeEpoch.current) setError(errorMessage(reason)); } finally { if (epoch === scopeEpoch.current) setBusy(false); }
  };
  const openRecent = async (summary: PromptProgramPreviewSummary) => {
    const epoch = scopeEpoch.current;
    setBusy(true); setError(undefined);
    try { const next = await apiClient.getPreview(summary.previewId); if (epoch !== scopeEpoch.current) return; setDirectStyleSource(undefined); setPreview(next); setSelectedIds([]); setLocks({}); setFingerprintAtPreview(fingerprint); setRevisionAtPreview(`${next.program.revisionId}:${next.promptSchema.revisionId}`); setConfigAtPreview(JSON.stringify({ partySize, overrides })); setNotice("Saved Preview reopened; its pinned revisions remain unchanged."); } catch (reason: unknown) { if (epoch === scopeEpoch.current) setError(errorMessage(reason)); } finally { if (epoch === scopeEpoch.current) setBusy(false); }
  };
  const submit = async () => {
    if (!preview || stale || !selectedIds.length || selectedIds.length > 16 || busy) return;
    const epoch = scopeEpoch.current;
    setBusy(true); setError(undefined);
    try { const result = await apiClient.submitPreview(preview.previewId, { combinationIds: selectedIds, idempotencyKey: newOperationKey("variation-program-submit") }); if (epoch !== scopeEpoch.current) return; result.items.forEach((item) => onJobCreated(item.job)); setNotice(`${result.items.length} selected combination${result.items.length === 1 ? "" : "s"} added to the shared queue.`); } catch (reason: unknown) { if (epoch === scopeEpoch.current) setError(errorMessage(reason)); } finally { if (epoch === scopeEpoch.current) setBusy(false); }
  };
  const createSequenceFor = async (combination: PromptProgramCombination) => {
    const frameCount = poseFrameCountFor(combination, activeComponents);
    if (!preview || !apiClient.projectSequence || frameCount === undefined || frameCount <= 1 || combination.sequenceProjection?.available === false || sequenceBusyId) return;
    const epoch = scopeEpoch.current;
    setSequenceBusyId(combination.combinationId); setError(undefined); setNotice(undefined);
    try {
      const result = await apiClient.projectSequence(preview.previewId, {
        combinationId: combination.combinationId,
        title: `Variation · ${frameCount} frames`,
        operationIdempotencyKey: newOperationKey("variation-sequence-projection"),
      });
      if (epoch !== scopeEpoch.current) return;
      onSequenceCreated?.(result);
      setNotice(`${result.replayed ? "Existing" : "Created"} Sequence ${result.sequenceId} (${result.frameCount || frameCount} frames).`);
    } catch (reason: unknown) {
      if (epoch === scopeEpoch.current) setError(errorMessage(reason));
    } finally {
      if (epoch === scopeEpoch.current) setSequenceBusyId(undefined);
    }
  };
  const reroll = async () => {
    if (!preview || !oneSelected || busy) return;
    const epoch = scopeEpoch.current;
    setBusy(true); setError(undefined);
    try { const next = await apiClient.rerollPreview(preview.previewId, { sourceCombinationId: oneSelected.combinationId, locks: locks[oneSelected.combinationId] ?? [], sampleCount, ...(masterSeed.trim() ? { masterSeed: Math.max(0, Math.floor(Number(masterSeed))) } : {}), idempotencyKey: newOperationKey("variation-program-reroll") }); if (epoch !== scopeEpoch.current) return; setDirectStyleSource(undefined); setPreview(next); setSelectedIds([]); setLocks({}); setFingerprintAtPreview(fingerprint); setRevisionAtPreview(`${next.program.revisionId}:${next.promptSchema.revisionId}`); setConfigAtPreview(configFingerprint); setNotice("Unlocked stage slots rerolled; the previous Preview is unchanged."); await refreshRecent(epoch); } catch (reason: unknown) { if (epoch === scopeEpoch.current) setError(errorMessage(reason)); } finally { if (epoch === scopeEpoch.current) setBusy(false); }
  };
  const toggleLock = (combination: PromptProgramCombination, stageId: string, slotIndex?: number) => setLocks((current) => { const prior = current[combination.combinationId] ?? []; const found = prior.some((item) => item.stageId === stageId && item.slotIndex === slotIndex); return { ...current, [combination.combinationId]: found ? prior.filter((item) => !(item.stageId === stageId && item.slotIndex === slotIndex)) : [...prior, { stageId, ...(slotIndex === undefined ? {} : { slotIndex }) }] }; });
  const toggleSelected = (id: string) => { setDirectStyleSource(undefined); setSelectedIds((current) => current.includes(id) ? current.filter((item) => item !== id) : [...current, id]); };

  const inspectedCombination = oneSelected ?? preview?.combinations[0];
  const modeControl = (stage: PromptProgramStage, slotIndex?: number) => {
    const override = getOverride(stage.stageId, slotIndex);
    const candidates = candidatesFor(stage, slotIndex);
    const suffix = slotIndex === undefined ? "" : `[${slotIndex}]`;
    const label = `${roleLabel(stage.roleId)}${suffix}`;
    const canDisable = stage.optional || stage.required === false || stage.roleId === "camera" || stage.roleId === "lighting";
    const filterKey = keyFor(stage.stageId, slotIndex);
    const candidateQuery = (fixedFilters[filterKey] ?? "").trim().toLocaleLowerCase();
    const filteredCandidates = override.mode === "fixed" && candidates.length > 12 && candidateQuery
      ? candidates.filter((item) => `${item.latestRevision?.label ?? ""} ${item.namespacePath}`.toLocaleLowerCase().includes(candidateQuery))
      : candidates;
    const fixedOptions = filteredCandidates.some((item) => item.latestRevisionId === override.fixedComponentRevisionId)
      ? filteredCandidates
      : candidates.filter((item) => item.latestRevisionId === override.fixedComponentRevisionId).concat(filteredCandidates);
    return <div className="variation-stage-row">
      <h4>{slotIndex === undefined ? roleLabel(stage.roleId) : `${roleLabel(stage.roleId)} [${slotIndex}]`}</h4>
      <SelectMenu ariaLabel={`${label} mode`} value={override.mode} onValueChange={mode => updateOverride(stage.stageId, slotIndex, { mode: mode as PromptStageMode, ...(mode === "fixed" && !override.fixedComponentRevisionId ? { fixedComponentRevisionId: candidates[0]?.latestRevisionId } : {}) })} options={[{ value: "random", label: "ランダム" }, { value: "fixed", label: "指定" }, ...(canDisable ? [{ value: "off", label: "使用しない" }] : [])]} />
      {override.mode !== "off" && <details className="variation-stage-filter"><summary aria-label={`${label} filter`} title="候補を絞り込む">絞込{override.namespacePrefix ? " ●" : ""}</summary><label>名前空間<Input aria-label={`${label} namespace filter`} value={override.namespacePrefix ?? ""} onChange={event => editNamespace(stage, event.target.value)} placeholder="すべての候補" /></label><span className="form-hint">{candidates.length} 件の候補</span></details>}
      {stage.roleId === "situation" && <><label className="variation-scene-set-select">CG集<SelectMenu ariaLabel={`${label} scene set`} value={sceneSetByStage[stage.stageId] || (sceneSets.find((item) => item.namespacePrefix === override.namespacePrefix)?.id ?? "__none__")} onValueChange={value => selectSceneSet(stage, value === "__none__" ? "" : value)} options={[{ value: "__none__", label: "指定なし" }, ...sceneSets.map((item) => ({ value: item.id, label: item.label }))]} disabled={!sceneSets.length} /></label><p className="form-hint">CG集は namespace `builtin/situation/set-` で絞り込めます</p></>}
      {override.mode === "fixed" && candidates.length > 12 && <Input className="variation-fixed-filter" aria-label={`${label} candidate filter`} value={fixedFilters[filterKey] ?? ""} onChange={event => setFixedFilters((current) => ({ ...current, [filterKey]: event.target.value }))} placeholder="候補を検索" />}
      {override.mode === "fixed" && <div className="variation-fixed-choice"><SelectMenu ariaLabel={`${label} fixed component`} value={override.fixedComponentRevisionId ?? ""} placeholder="候補を選択" options={fixedOptions.map(item => ({ value: item.latestRevisionId, label: item.latestRevision?.label ?? item.namespacePath }))} onValueChange={fixedComponentRevisionId => updateOverride(stage.stageId, slotIndex, { fixedComponentRevisionId })} /></div>}
      {override.mode !== "off" && !candidates.length && <p className="variation-stage-empty" role="status">候補がありません。絞込条件または素材ライブラリを確認してください。</p>}
    </div>;
  };

  return <section className="variation-program-composer" aria-label="Prompt Program V2 variation generator" data-testid="variation-program-composer">
    {error && <p className="form-error" role="alert">{error}</p>}
    <div className="variation-toolbar"><strong>組合せ</strong><button type="button" className="text-button" onClick={onOpenMaterials} disabled={!onOpenMaterials}>素材を管理</button></div>
    <div className="variation-v2-controls"><label>人数<SelectMenu ariaLabel="Party size" value={String(partySize)} onValueChange={value => { setPartySize(value === "auto" ? "auto" : Number(value) as 1 | 2 | 3); setOverrides(current => Object.fromEntries(Object.entries(current).map(([key, override]) => [key, stages.some(stage => stage.roleId === "pose" && key === keyFor(stage.stageId)) ? { ...override, fixedComponentRevisionId: undefined } : override]))); }} options={[...(poseControlsParty ? [{ value: "auto", label: "Poseに合わせる" }] : []), ...[1, 2, 3].map(value => ({ value: String(value), label: `${value}人` }))]} /></label><label>組合せ数<NumberInput aria-label="V2 combinations" min={1} max={isFixedOnly ? 1 : 64} value={sampleCount} onChange={event => setSampleCount(Math.max(1, Math.min(isFixedOnly ? 1 : 64, Number(event.target.value) || 1)))} /></label></div>
    <details className="variation-advanced"><summary>詳細設定</summary><div className="variation-v2-selectors"><label>Prompt Program<SelectMenu ariaLabel="Prompt Program" value={programId} onValueChange={value => { setProgramId(value); setOverrides(initialOverrides(programs.find(item => item.programId === value)?.latestRevision?.stages ?? [])); setSceneSetByStage({}); setManualNamespaceByStage({}); }} disabled={!programs.length} options={programs.map(item => ({ value: item.programId, label: `${item.label}${item.latestRevision ? ` · v${item.latestRevision.revision}` : ""}` }))} /></label><label>Prompt Schema<SelectMenu ariaLabel="Prompt Schema" value={schemaId} onValueChange={setSchemaId} disabled={!schemas.length} options={schemas.map(item => ({ value: item.promptSchemaId, label: `${item.label}${item.latestRevision ? ` · v${item.latestRevision.revision}` : ""}` }))} /></label><label>Master seed<Input aria-label="V2 master seed" inputMode="numeric" value={masterSeed} onChange={event => setMasterSeed(event.target.value.replace(/\D/g, "").slice(0, 19))} placeholder="自動" /></label></div><details><summary>Revision details</summary><p>Program {selectedProgram?.latestRevision?.revision ?? "-"} · {selectedProgram?.latestRevision?.checksum?.slice(0, 16)}</p><p>Schema {selectedSchema?.latestRevision?.revision ?? "-"} · {selectedSchema?.latestRevision?.checksum?.slice(0, 16)}</p>{imageModelLabel && <p>{imageModelLabel}</p>}</details></details>
    {selectedProgram?.latestRevision && selectedSchema?.latestRevision ? <>
      {isFixedOnly && <p className="form-hint" role="status">Fixed selections produce one unique combination. Preview count is limited to 1.</p>}
      <div className="variation-v2-stage-list" aria-label="Pose-first scene stages">{coreStages.map(stage => <div className="variation-stage-group" key={stage.stageId}>{isSlotStage(stage) ? Array.from({ length: slots }, (_, slot) => <div key={slot}>{modeControl(stage, slot)}</div>) : modeControl(stage)}</div>)}</div>
      <div className="variation-v2-actions"><button type="button" className="secondary-button" onClick={() => void createPreview()} disabled={busy || !selectedProgram.latestRevision || !selectedSchema.latestRevision}>{busy ? "Preparing…" : `Preview ${sampleCount} combinations`}</button>{preview && <button type="button" className="secondary-button" onClick={() => void reroll()} disabled={!oneSelected || busy}>Reroll unlocked</button>}{preview && <button type="button" className="primary-button" onClick={() => void submit()} disabled={busy || stale || !selectedIds.length || selectedIds.length > 16}>Generate selected ({selectedIds.length}) <span aria-hidden="true">→</span></button>}</div>{selected.length > 1 && <p className="form-hint" role="status">Reroll requires exactly one selected combination.</p>}{selectedIds.length > 16 && <p className="form-error" role="alert">Select no more than 16 combinations.</p>}{stale && <p className="form-error" role="alert">Program, Schema, or image settings changed after this Preview. Preview again before generating.</p>}{notice && <p className="form-hint" role="status">{notice}</p>}
      {recent.length > 0 && <details className="variation-v2-recent"><summary>Saved V2 Previews ({recent.length})</summary><div>{recent.map((item) => <button type="button" className="text-button" key={item.previewId} onClick={() => void openRecent(item)} disabled={busy}>{item.programLabel ?? "Prompt Program"} · {item.schemaLabel ?? "Prompt Schema"} · {item.combinationCount ?? item.sampleCount} combinations · {new Date(item.createdAt).toLocaleString()}</button>)}</div></details>}
    {preview && inspectedCombination && <VariationProgramCombinationInspector combination={inspectedCombination} basePrompt={inspectedCombination.basePositivePrompt ?? preview.imageRequest.prompt} baseNegativePrompt={inspectedCombination.baseNegativePrompt ?? preview.imageRequest.negativePrompt} activeComponents={activeComponents} canProjectSequence={Boolean(apiClient.projectSequence)} sequenceBusy={sequenceBusyId === inspectedCombination.combinationId} onCreateSequence={() => void createSequenceFor(inspectedCombination)} />}
     {preview && <section className="variation-v2-results" aria-label="Prompt Program combinations"><div className="section-heading"><div><p className="eyebrow">PREVIEW · {preview.previewId}</p><h3>{preview.combinations.length} combinations</h3></div><div className="variation-selection-actions"><button type="button" className="text-button" onClick={() => { setDirectStyleSource(undefined); setSelectedIds(preview.combinations.map((item) => item.combinationId)); }}>Select all</button><button type="button" className="text-button" onClick={() => { setDirectStyleSource(undefined); setSelectedIds([]); }}>Clear</button></div></div><div className="variation-v2-combination-grid">{preview.combinations.map((combination) => { const selectedCombination = selectedIds.includes(combination.combinationId); const combinationLocks = locks[combination.combinationId] ?? []; return <article className={selectedCombination ? "variation-v2-combination-card selected" : "variation-v2-combination-card"} key={combination.combinationId}><label className="variation-combination-select"><input type="checkbox" aria-label={`Select V2 combination ${combination.ordinal + 1}`} checked={selectedCombination} onChange={() => toggleSelected(combination.combinationId)} /><span>Combination {combination.ordinal + 1} · {combination.partySize} slot{combination.partySize === 1 ? "" : "s"}</span></label><p className="variation-v2-prompt">{combination.positivePrompt}</p><div className="variation-v2-members">{combination.members.map((member) => { const isLocked = combinationLocks.some((item) => item.stageId === member.stageId && item.slotIndex === member.slotIndex); const suffix = member.slotIndex === undefined ? "" : `[${member.slotIndex}]`; return <div className="variation-v2-member" key={`${member.stageId}:${member.slotIndex ?? "common"}`}><span><b>{roleLabel(member.roleId)}{suffix}</b> {member.label === "Component" ? activeComponents.find((item) => item.componentId === member.componentId && item.latestRevisionId === member.componentRevisionId)?.latestRevision?.label ?? member.label : member.label}<small>{member.namespacePath}</small></span><button type="button" className="text-button tiny" onClick={() => toggleLock(combination, member.stageId, member.slotIndex)} aria-label={`${isLocked ? "Unlock" : "Lock"} ${roleLabel(member.roleId)}${suffix}`}>{isLocked ? "Locked" : "Lock"}</button></div>; })}</div><details><summary>Trace / compiled plan</summary><dl className="variation-v2-trace"><dt>Seed</dt><dd>{combination.sampleSeed}</dd>{combination.promptProfileId && <><dt>Prompt Profile</dt><dd>{combination.promptProfileId} · {combination.promptProfileVersion}</dd></>}<dt>Common prompt</dt><dd>{combination.commonPrompt || "-"}</dd><dt>Slot prompts</dt><dd>{combination.slotPrompts.join(" · ") || "-"}</dd><dt>Variable bindings</dt><dd>{combination.variableTraces.length}</dd><dt>Fragment references</dt><dd>{combination.referenceTraces.length}</dd><dt>Choice results</dt><dd>{combination.choiceTraces.length}</dd><dt>Hard constraints</dt><dd>{combination.ruleTraces.length} rules</dd><dt>Visibility rules</dt><dd>{combination.visibilityTraces.length}</dd><dt>Soft sampling score</dt><dd>{Object.keys(combination.score).length ? JSON.stringify(combination.score) : "-"}</dd><dt>Rejections</dt><dd>{Object.keys(combination.rejectionSummary).length ? JSON.stringify(combination.rejectionSummary) : "None"}</dd></dl></details></article>; })}</div></section>}</> : <section className="variation-v2-empty" role="status"><strong>Prompt Program V2 is not configured.</strong><p>Canonical Prompt Program and Schema are unavailable. Check provisioning and reload.</p></section>}
    {apiClient.styleComparisons && <>
      <div className="variation-v2-actions"><button type="button" className="secondary-button" onClick={() => void createDirectStyleSource()} disabled={busy || Boolean(styleSourceBlockedReason) || !directStyleProgram || !directStyleSchema}>Preview current prompt for Style Compare</button></div>
      <p className="form-hint">共通条件は現在のPromptと画像設定から1件保存します。組合せ素材は追加しません。通常Variationを使う場合はStyleをOffにして1件選択してください。</p>
      {styleSourceBlockedReason && <p className="form-hint" role="status">{styleSourceBlockedReason}</p>}
      {directStyleSource && <p className="form-hint" role="status">共通Prompt Preview: {directStyleSource.preview.previewId}</p>}
      <StyleComparisonWorkspace
      api={apiClient.styleComparisons}
      variationApi={apiClient}
      components={components}
      source={styleSource}
      sourceStale={styleSourceStale}
      assets={assets}
      presets={presets}
      models={models}
      loadAssetMedia={loadAssetMedia}
      onJobCreated={onJobCreated}
      onComponentsChanged={setComponents}
    /></>}
  </section>;
}
