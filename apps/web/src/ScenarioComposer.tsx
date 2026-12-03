import { useEffect, useMemo, useState } from "react";
import type { Job } from "./api/types";
import type {
  ImageAvailabilityIssue,
  ImageGenerationApiClient,
  ImageGenerationCatalog,
  ImageGenerationInput,
  ImageModelSelection,
  ScenarioApiResult,
  ScenarioDraftInput,
  ScenarioGenerateInput,
  ScenarioRegenerateInput,
  ScenarioSituationPayload,
  ScenarioSituationRecord,
  ScenarioSnapshot,
  ScenarioStory,
} from "./api/imageGenerationTypes";

export interface ScenarioCharacter {
  id: string;
  label: string;
  name?: string;
  positivePrompt?: string;
  negativePrompt?: string;
}

export interface ScenarioSituation {
  id: string;
  label: string;
  description?: string;
  visualPrompt?: string;
  negativePrompt?: string;
  builtin?: boolean;
  pinned?: boolean;
}

export interface ScenarioSceneDraft {
  id: string;
  title: string;
  description: string;
  visualPrompt: string;
  negativePrompt: string;
  dialogue: string;
  speaker: string;
  placement: string;
  /** Last immutable selection used for this scene, if queued already. */
  modelSelectionId?: string;
  output?: Job;
}

export interface ScenarioAssistantUpdate {
  visualPrompt: string;
  negativePrompt?: string;
}

export type ScenarioAssistantUpdater = (input: {
  scene: ScenarioSceneDraft;
  instruction: string;
}) => Promise<ScenarioAssistantUpdate | void> | ScenarioAssistantUpdate | void;

interface ScenarioComposerProps {
  apiClient: ImageGenerationApiClient;
  characters?: ScenarioCharacter[];
  situations?: ScenarioSituation[];
  onSituationsChange?: (situations: ScenarioSituation[]) => void;
  onJobsCreated?: (jobs: Job[]) => void;
  onOpenSettings?: () => void;
  /** Optional server-owned Assistant bridge for direct scene prompt edits. */
  onAssistantUpdate?: ScenarioAssistantUpdater;
}

const defaultCharacters: ScenarioCharacter[] = [{ id: "character-default", label: "Starter character" }];
const defaultSituations: ScenarioSituation[] = [
  { id: "situation-quiet-studio", label: "Quiet studio", description: "A calm, softly lit studio session.", visualPrompt: "soft studio light, calm atmosphere", negativePrompt: "", builtin: true },
  { id: "situation-evening-walk", label: "Evening walk", description: "A gentle walk after sunset.", visualPrompt: "blue hour, cinematic evening light", negativePrompt: "blurry, low quality", builtin: true },
];

const emptyCatalog: ImageGenerationCatalog = { selections: [], engines: [], families: [], models: [], controls: [], defaults: {}, available: false, issues: [], serverTime: "" };

function sceneFromSituation(index: number, character: string, situation: ScenarioSituation): ScenarioSceneDraft {
  return {
    id: `scene-${index + 1}`,
    title: `${situation.label} · Scene ${index + 1}`,
    description: situation.description ?? "",
    visualPrompt: [character, situation.visualPrompt].filter(Boolean).join(", "),
    negativePrompt: situation.negativePrompt ?? "",
    dialogue: "",
    speaker: "",
    placement: "",
  };
}

function localSituationFromServer(record: ScenarioSituationRecord): ScenarioSituation {
  const firstScene = record.story?.scenes[0];
  return {
    id: record.id,
    label: record.title,
    description: record.summary || firstScene?.description || "",
    visualPrompt: firstScene?.visualPrompt || record.title,
    negativePrompt: firstScene?.negativePrompt || "",
    builtin: record.source === "builtin" || record.source === "builtin_edited" || record.resettable,
    pinned: record.pinned,
  };
}

function storyFromDraft(scenes: ScenarioSceneDraft[], title = "Scenario"): ScenarioStory {
  return {
    title: title.trim() || "Scenario",
    summary: "",
    scenes: scenes.map((scene, index) => ({
      ordinal: index + 1,
      title: scene.title.trim() || `Scene ${index + 1}`,
      description: scene.description.trim() || scene.visualPrompt.trim() || scene.title.trim() || `Scene ${index + 1}`,
      visualPrompt: scene.visualPrompt.trim() || scene.description.trim() || scene.title.trim() || `Scene ${index + 1}`,
      negativePrompt: scene.negativePrompt.trim(),
      speaker: scene.speaker.trim(),
      dialogue: scene.dialogue.trim() || "(no dialogue)",
      placement: scene.placement === "top" || scene.placement === "center" ? scene.placement : "bottom",
    })),
  };
}

/** Native cloud policy comes only from the server-owned selection metadata. */
function selectionRequiresMeteredConfirmation(selection: ImageModelSelection | undefined): boolean {
  return selection?.requiresMeteredConfirmation === true;
}

function selectionOmitsNegativePrompt(selection: ImageModelSelection | undefined): boolean {
  return selectionRequiresMeteredConfirmation(selection) || selection?.transport === "browser";
}

/** Native cloud and browser image lanes do not accept negative prompts. Keep
 * the editable draft intact, but remove the unsupported field from requests. */
function storyForSelection(story: ScenarioStory, selection: ImageModelSelection | undefined): ScenarioStory {
  if (!selectionOmitsNegativePrompt(selection)) return story;
  return {
    ...story,
    scenes: story.scenes.map((scene) => ({ ...scene, negativePrompt: "" })),
  };
}

function defaultsForSelection(selection: ImageModelSelection): Record<string, string | number | boolean> {
  const settings = { ...selection.defaults };
  if (selectionOmitsNegativePrompt(selection)) {
    // Native cloud models do not advertise or accept these controls. Filter
    // them even if a stale catalog default still contains an old key.
    delete settings.seed;
    delete settings.negative_prompt;
    delete settings.negativePrompt;
  }
  return settings;
}

function settingsForSelection(scene: ScenarioSceneDraft, selection: ImageModelSelection): Record<string, string | number | boolean> {
  const settings = defaultsForSelection(selection);
  if (!selectionOmitsNegativePrompt(selection) && scene.negativePrompt.trim()) settings.negative_prompt = scene.negativePrompt.trim();
  return settings;
}

function draftFromScenario(snapshot: ScenarioSnapshot, characterLabel: string, situation: ScenarioSituation | undefined): ScenarioSceneDraft[] {
  const serverScenes = snapshot.scenes.length ? snapshot.scenes.map((item) => item.story) : snapshot.story?.scenes ?? [];
  if (!serverScenes.length && situation) return Array.from({ length: snapshot.sceneCount }, (_, index) => sceneFromSituation(index, characterLabel, situation));
  return serverScenes.map((scene, index) => ({
    id: `scene-${scene.ordinal || index + 1}`,
    title: scene.title,
    description: scene.description,
    visualPrompt: scene.visualPrompt,
    negativePrompt: scene.negativePrompt,
    dialogue: scene.dialogue,
    speaker: scene.speaker,
    placement: scene.placement,
  }));
}

function scenarioResultJobs(result: ScenarioApiResult): { jobs: Job[]; outputs: Map<number, Job> } {
  const jobs = result.runs.map((item) => item.job);
  const outputs = new Map<number, Job>();
  result.runs.forEach((item, index) => outputs.set(item.sceneOrdinal ?? index + 1, item.job));
  return { jobs, outputs };
}

/**
 * Scenario editor backed by the durable Scenario facade when available.
 * Editing never creates image Runs; each Generate/Re-generate
 * action snapshots the selected opaque model ID into the server-owned
 * Scenario request. Narrow fakes retain the local single-image fallback.
 */
export function ScenarioComposer({ apiClient, characters = defaultCharacters, situations: suppliedSituations = defaultSituations, onSituationsChange, onJobsCreated, onOpenSettings, onAssistantUpdate }: ScenarioComposerProps) {
  const availableCharacters = characters.length ? characters : defaultCharacters;
  const [catalog, setCatalog] = useState<ImageGenerationCatalog>(emptyCatalog);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [selectedCharacterId, setSelectedCharacterId] = useState(availableCharacters[0]?.id ?? "");
  const [characterName, setCharacterName] = useState(availableCharacters[0]?.name ?? availableCharacters[0]?.label ?? "");
  const [characterPositivePrompt, setCharacterPositivePrompt] = useState(availableCharacters[0]?.positivePrompt ?? availableCharacters[0]?.name ?? availableCharacters[0]?.label ?? "");
  const [characterNegativePrompt, setCharacterNegativePrompt] = useState(availableCharacters[0]?.negativePrompt ?? "");
  const [situations, setSituations] = useState<ScenarioSituation[]>(suppliedSituations);
  const [situationId, setSituationId] = useState(suppliedSituations[0]?.id ?? "");
  const [sceneCount, setSceneCount] = useState<number | "">(3);
  const [draft, setDraft] = useState<ScenarioSceneDraft[]>([]);
  const [serverScenarioId, setServerScenarioId] = useState<string>();
  const [serverScenarioModelId, setServerScenarioModelId] = useState<string>();
  const [storyTitle, setStoryTitle] = useState("Scenario");
  const [newSituationName, setNewSituationName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [regenerateModels, setRegenerateModels] = useState<Record<string, string>>({});
  const [meteredConfirmation, setMeteredConfirmation] = useState(false);
  const [assistantInstructions, setAssistantInstructions] = useState<Record<string, string>>({});
  const [assistantBusySceneId, setAssistantBusySceneId] = useState<string>();

  useEffect(() => {
    let active = true;
    const request = apiClient.getImageGenerationCatalog?.();
    if (!request) return () => { active = false; };
    void request.then((next) => {
      if (!active) return;
      setCatalog(next);
      const catalogDefault = typeof next.defaults.image_model_selection_id === "string" ? next.defaults.image_model_selection_id : "";
      const preferredFamily = next.preferredProviderFamily === "chatgpt_browser" || next.preferredProviderFamily === "openai"
        ? "chatgpt"
        : next.preferredProviderFamily === "gemini_browser" || next.preferredProviderFamily === "google"
          ? "gemini"
          : next.preferredProviderFamily;
      const preferredDefault = preferredFamily
        ? next.providerDefaults?.[preferredFamily]
          ?? next.selections.find((item) => item.providerFamily === preferredFamily && item.transport === "browser" && item.defaultForProvider === true)?.imageModelSelectionId
        : undefined;
      const serverDefault = preferredDefault || catalogDefault;
      setSelectedModelId((current) => current && next.selections.some((item) => item.imageModelSelectionId === current) ? current : (serverDefault && next.selections.some((item) => item.imageModelSelectionId === serverDefault) ? serverDefault : next.selections.find((item) => item.available)?.imageModelSelectionId ?? next.selections[0]?.imageModelSelectionId ?? ""));
    }).catch((reason: unknown) => { if (active) setError(reason instanceof Error ? reason.message : "Image catalog is unavailable."); });
    return () => { active = false; };
  }, [apiClient]);

  useEffect(() => {
    let active = true;
    setSituations(suppliedSituations);
    setSituationId((current) => suppliedSituations.some((item) => item.id === current) ? current : suppliedSituations[0]?.id ?? "");
    const request = apiClient.listSituations?.();
    if (!request) return () => { active = false; };
    void request.then((records) => {
      if (!active || !records.length) return;
      const next = records.map(localSituationFromServer);
      setSituations(next);
      setSituationId((current) => next.some((item) => item.id === current) ? current : next[0]?.id ?? "");
    }).catch(() => {
      // A narrow fake or a server without Scenario persistence should retain
      // the supplied built-ins instead of blanking the editor.
    });
    return () => { active = false; };
  }, [apiClient, suppliedSituations]);

  useEffect(() => {
    const selected = availableCharacters.find((item) => item.id === selectedCharacterId) ?? availableCharacters[0];
    if (!selected) return;
    setSelectedCharacterId((current) => availableCharacters.some((item) => item.id === current) ? current : selected.id);
    setCharacterName(selected.name ?? selected.label);
    setCharacterPositivePrompt(selected.positivePrompt ?? selected.name ?? selected.label);
    setCharacterNegativePrompt(selected.negativePrompt ?? "");
  }, [availableCharacters, characters, selectedCharacterId]);

  useEffect(() => {
    // A model change starts a different operation context, so never carry a
    // previous native-cloud acknowledgement across that boundary.
    setMeteredConfirmation(false);
  }, [selectedModelId, regenerateModels]);

  const selections = catalog.selections;
  // Preserve an explicitly selected unavailable browser row so its
  // connection/login issue is shown instead of silently switching to an API
  // alternative.
  const selectedModel = selections.find((item) => item.imageModelSelectionId === selectedModelId)
    ?? (!selectedModelId ? selections.find((item) => item.available) ?? selections[0] : undefined);
  const selectedSituation = situations.find((item) => item.id === situationId) ?? situations[0];
  const selectedCharacter = availableCharacters.find((item) => item.id === selectedCharacterId) ?? availableCharacters[0];
  const selectedIssues: ImageAvailabilityIssue[] = selectedModel?.issues ?? [];
  const negativePromptUnsupported = selectionOmitsNegativePrompt(selectedModel);
  const canDraft = Boolean(selectedSituation && selectedCharacter && typeof sceneCount === "number" && sceneCount > 0 && (!apiClient.createScenarioDraft || selectedModel));
  const meteredSelectionRequired = selectionRequiresMeteredConfirmation(selectedModel)
    || Object.values(regenerateModels).some((selectionId) => selectionRequiresMeteredConfirmation(selections.find((item) => item.imageModelSelectionId === selectionId)));
  const canGenerate = Boolean(draft.length && selectedModel?.available && selectedIssues.length === 0 && !busy && (!meteredSelectionRequired || meteredConfirmation));
  const sortedSelections = useMemo(
    () => [...selections].sort((left, right) => Number(right.defaultForProvider === true) - Number(left.defaultForProvider === true)),
    [selections],
  );
  const modelGroups = useMemo(() => Array.from(new Map(sortedSelections.map((item) => [item.group || "Image models", item.group || "Image models"])).keys()), [sortedSelections]);

  const characterPayload = (selection?: ImageModelSelection): Record<string, unknown> => ({
    id: selectedCharacter?.id,
    name: characterName.trim() || selectedCharacter?.label || "Starter character",
    positive_prompt: characterPositivePrompt.trim() || characterName.trim() || selectedCharacter?.label || "Starter character",
    // Native cloud image operations have no negative-prompt input. The local
    // editor may retain the text for a later non-native selection, but it must
    // never cross a native operation boundary.
    negative_prompt: selectionRequiresMeteredConfirmation(selection) ? "" : characterNegativePrompt.trim(),
  });

  const createDraft = async () => {
    if (!canDraft || !selectedSituation || !selectedCharacter || !selectedModel) return;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      if (apiClient.createScenarioDraft) {
        const input: ScenarioDraftInput = {
          character: characterPayload(selectedModel),
          characterId: selectedCharacter.id,
          situationId: selectedSituation.id,
          sceneCount: sceneCount as number,
          imageModelSelectionId: selectedModel.imageModelSelectionId,
          mode: "preset",
          direction: "",
          outputLanguage: "Japanese",
        };
        const snapshot = await apiClient.createScenarioDraft(input);
        setServerScenarioId(snapshot.id);
        setServerScenarioModelId(snapshot.imageModelSelectionId);
        setStoryTitle(snapshot.title || "Scenario");
        setDraft(draftFromScenario(snapshot, characterName.trim() || selectedCharacter.label, selectedSituation));
        setNotice("Story draft saved on the server. No image Run was created.");
      } else {
        setServerScenarioId(undefined);
        setServerScenarioModelId(undefined);
        setStoryTitle("Scenario");
        setDraft(Array.from({ length: sceneCount as number }, (_, index) => sceneFromSituation(index, characterName.trim() || selectedCharacter.label, selectedSituation)));
        setNotice("Story scenes ready to edit. No image Run was created.");
      }
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Scenario draft could not be saved.");
    } finally { setBusy(false); }
  };

  const saveSituation = async () => {
    const label = newSituationName.trim();
    if (!label || busy) return;
    const seedScenes = draft.length ? draft : Array.from({ length: typeof sceneCount === "number" ? sceneCount : 3 }, (_, index) => sceneFromSituation(index, characterName.trim() || selectedCharacter?.label || "Starter character", selectedSituation ?? { id: "local", label, description: "User-created template", visualPrompt: label, negativePrompt: "" }));
    const payload: ScenarioSituationPayload = { title: label, summary: "User-created template", story: storyFromDraft(seedScenes, label) };
    setBusy(true); setError(undefined);
    try {
      const saved = apiClient.createSituation ? localSituationFromServer(await apiClient.createSituation(payload)) : { id: `situation-user-${Date.now()}`, label, description: "User-created template", visualPrompt: label, negativePrompt: "" };
      const next = [...situations.filter((item) => item.id !== saved.id), saved];
      setSituations(next);
      onSituationsChange?.(next);
      setSituationId(saved.id);
      setNewSituationName("");
      setNotice(apiClient.createSituation ? "Situation saved to the server." : "Situation saved locally.");
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Situation could not be saved.");
    } finally { setBusy(false); }
  };

  const updateScene = (sceneId: string, field: keyof ScenarioSceneDraft, value: string) => setDraft((current) => current.map((scene) => scene.id === sceneId ? { ...scene, [field]: value } : scene));

  const updateSceneWithAssistant = async (scene: ScenarioSceneDraft) => {
    const instruction = assistantInstructions[scene.id]?.trim() ?? "";
    if (!instruction || assistantBusySceneId || !onAssistantUpdate) {
      if (!onAssistantUpdate && instruction) setError("Scene Assistant is unavailable in this Scenario surface.");
      return;
    }
    setAssistantBusySceneId(scene.id); setError(undefined); setNotice(undefined);
    try {
      const result = await onAssistantUpdate({ scene, instruction });
      if (result?.visualPrompt?.trim()) {
        setDraft((current) => current.map((item) => item.id === scene.id ? { ...item, visualPrompt: result.visualPrompt.trim(), ...(result.negativePrompt !== undefined ? { negativePrompt: result.negativePrompt.trim() } : {}) } : item));
        setAssistantInstructions((current) => ({ ...current, [scene.id]: "" }));
        setNotice(`Scene ${draft.findIndex((item) => item.id === scene.id) + 1} prompt updated. Generate remains separate.`);
      }
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Scene Assistant could not update this prompt.");
    } finally { setAssistantBusySceneId(undefined); }
  };

  const createRunInput = (scene: ScenarioSceneDraft, selection: ImageModelSelection | undefined): ImageGenerationInput => ({
    prompt: [scene.visualPrompt.trim() || scene.description.trim() || scene.title, scene.dialogue.trim() ? `Dialogue: ${scene.dialogue.trim()}` : "", scene.speaker.trim() ? `Speaker: ${scene.speaker.trim()}` : "", scene.placement.trim() ? `Placement: ${scene.placement.trim()}` : ""].filter(Boolean).join("\n"),
    inputAssetIds: [],
    ...(selection ? {
      imageModelSelectionId: selection.imageModelSelectionId,
      generationSettings: settingsForSelection(scene, selection),
      ...(selectionRequiresMeteredConfirmation(selection) ? { acceptMeteredGeneration: true } : {}),
    } : {}),
    idempotencyKey: `scenario-${scene.id}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
  });

  const mergeScenarioResult = (result: ScenarioApiResult, modelByOrdinal: Map<number, string>) => {
    const { jobs, outputs } = scenarioResultJobs(result);
    setDraft((current) => current.map((scene, index) => {
      const ordinal = index + 1;
      const job = outputs.get(ordinal);
      return job ? { ...scene, output: job, modelSelectionId: modelByOrdinal.get(ordinal) ?? scene.modelSelectionId } : scene;
    }));
    return jobs;
  };

  const generate = async (sceneIds: string[] = draft.map((scene) => scene.id)) => {
    if (!canGenerate || !selectedModel) return;
    setBusy(true); setError(undefined); setNotice(undefined);
    const jobs: Job[] = [];
    try {
      const selectedScenes = sceneIds.map((id) => draft.find((scene) => scene.id === id)).filter((scene): scene is ScenarioSceneDraft => Boolean(scene));
      // A one-scene album uses the same button label for the initial generate
      // and later regenerate; an existing output disambiguates that action.
      const singleRegenerate = selectedScenes.length === 1 && Boolean(selectedScenes[0]?.output);
      const allScenes = selectedScenes.length === draft.length && !singleRegenerate;
      const story = storyFromDraft(draft, storyTitle);
      const operationSelection = allScenes || selectedScenes.length !== 1
        ? selectedModel
        : selections.find((item) => item.imageModelSelectionId === (regenerateModels[selectedScenes[0]?.id] || selectedModel.imageModelSelectionId)) ?? selectedModel;
      const operationStory = storyForSelection(story, operationSelection);
      let activeScenarioId = serverScenarioId;
      // A Scenario snapshot pins its common model at draft time. If the
      // unified selector changes before Generate, create a new server-owned
      // draft with the edited story instead of silently running the old model.
      if (activeScenarioId && serverScenarioModelId !== selectedModel.imageModelSelectionId && apiClient.createScenarioDraft) {
        const recreated = await apiClient.createScenarioDraft({
          character: characterPayload(selectedModel),
          characterId: selectedCharacter?.id,
          situationId: selectedSituation?.id,
          sceneCount: draft.length,
          imageModelSelectionId: selectedModel.imageModelSelectionId,
          mode: "preset",
          story: storyForSelection(story, selectedModel),
        });
        activeScenarioId = recreated.id;
        setServerScenarioId(recreated.id);
        setServerScenarioModelId(recreated.imageModelSelectionId);
      }
      if (activeScenarioId && apiClient.updateScenarioStory) await apiClient.updateScenarioStory(activeScenarioId, operationStory);
      if (activeScenarioId && allScenes && apiClient.generateScenario) {
        const settings = defaultsForSelection(selectedModel);
        const result = await apiClient.generateScenario(activeScenarioId, {
          story: operationStory,
          generationSettings: settings,
          ...(selectionRequiresMeteredConfirmation(selectedModel) ? { acceptMeteredGeneration: true } : {}),
        } satisfies ScenarioGenerateInput);
        const modelByOrdinal = new Map(draft.map((_, index) => [index + 1, selectedModel.imageModelSelectionId]));
        jobs.push(...mergeScenarioResult(result, modelByOrdinal));
      } else if (activeScenarioId && selectedScenes.length === 1 && apiClient.regenerateScenarioScene) {
        const scene = selectedScenes[0];
        const modelId = regenerateModels[scene.id] || selectedModel.imageModelSelectionId;
        const selection = selections.find((item) => item.imageModelSelectionId === modelId) ?? selectedModel;
        if (!selection.available || selection.issues.length) throw new Error(`${selection.label}: ${selection.issues[0]?.message ?? "Image model is unavailable."}`);
        const result = await apiClient.regenerateScenarioScene(activeScenarioId, draft.findIndex((item) => item.id === scene.id) + 1, {
          story: operationStory,
          imageModelSelectionId: selection.imageModelSelectionId,
          generationSettings: settingsForSelection(scene, selection),
          ...(selectionRequiresMeteredConfirmation(selection) ? { acceptMeteredGeneration: true } : {}),
        } satisfies ScenarioRegenerateInput);
        jobs.push(...mergeScenarioResult(result, new Map([[draft.findIndex((item) => item.id === scene.id) + 1, selection.imageModelSelectionId]])));
      } else {
        // Narrow fakes and older clients keep the original single-image path.
        for (const scene of selectedScenes) {
          const modelId = regenerateModels[scene.id] || selectedModel.imageModelSelectionId;
          const selection = selections.find((item) => item.imageModelSelectionId === modelId) ?? selectedModel;
          if (!selection.available || selection.issues.length) throw new Error(`${selection.label}: ${selection.issues[0]?.message ?? "Image model is unavailable."}`);
          const job = await apiClient.createGeneration(createRunInput(scene, selection));
          jobs.push(job);
          setDraft((current) => current.map((item) => item.id === scene.id ? { ...item, output: job, modelSelectionId: selection.imageModelSelectionId } : item));
        }
      }
      onJobsCreated?.(jobs);
      setNotice(`${jobs.length} scene${jobs.length === 1 ? "" : "s"} added to the shared queue.`);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "Scenario generation could not be queued.");
    } finally {
      // Metered consent is deliberately single-use and never becomes part of
      // a Scenario draft, situation, preset, or override.
      setMeteredConfirmation(false);
      setBusy(false);
    }
  };

  return <section className="scenario-composer panel-card" data-testid="scenario-composer" aria-label="Situation / CG Album">
    <div className="llm-card-heading"><div><p className="eyebrow">CREATE / SITUATION · CG ALBUM</p><h2>Build a scene set</h2><p className="heading-copy">Choose a character and situation, edit any scene, then generate with the same Image Model catalog as single images.</p></div><span className={canGenerate ? "status-badge ready" : "status-badge quiet"}>{draft.length ? `${draft.length} scenes` : "Draft first"}</span></div>
    <div className="scenario-setup">
      <label>Character<select aria-label="Scenario character" value={selectedCharacterId} onChange={(event) => setSelectedCharacterId(event.target.value)}>{availableCharacters.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
      <label>Situation<select aria-label="Scenario situation" value={situationId} onChange={(event) => setSituationId(event.target.value)}>{situations.map((item) => <option key={item.id} value={item.id}>{item.label}{item.builtin ? " · built-in" : ""}</option>)}</select></label>
      <label>Scene count<input aria-label="Scene count" type="number" min={1} max={12} value={sceneCount} onChange={(event) => { const raw = event.target.value; setSceneCount(raw === "" ? "" : Math.max(1, Math.min(12, Number(raw) || 1))); }} /></label>
    </div>
    <div className="scenario-character-fields"><label>Character name<input aria-label="Character name" value={characterName} onChange={(event) => setCharacterName(event.target.value)} /></label><label>Positive prompt<input aria-label="Character positive prompt" value={characterPositivePrompt} onChange={(event) => setCharacterPositivePrompt(event.target.value)} /></label><label>Negative prompt<input aria-label="Character negative prompt" value={characterNegativePrompt} onChange={(event) => setCharacterNegativePrompt(event.target.value)} /></label></div>
    <div className="scenario-situation-create"><input aria-label="New situation name" value={newSituationName} onChange={(event) => setNewSituationName(event.target.value)} placeholder="New situation template" /><button type="button" className="secondary-button tiny" onClick={() => void saveSituation()} disabled={!newSituationName.trim() || busy}>Save Situation</button></div>
      <div className="scenario-model-selector"><label className="field-label" htmlFor="scenario-image-model">Image Model</label><select id="scenario-image-model" aria-label="Image Model" value={selectedModelId} onChange={(event) => { setSelectedModelId(event.target.value); setMeteredConfirmation(false); }} disabled={!selections.length}>{!selectedModelId && <option value="" disabled>Select an image model</option>}{modelGroups.map((group) => <optgroup key={group} label={group}>{sortedSelections.filter((item) => (item.group || "Image models") === group).map((item) => <option key={item.imageModelSelectionId} value={item.imageModelSelectionId} disabled={!item.available || item.issues.length > 0}>{item.label}{!item.available || item.issues.length > 0 ? ` · ${item.issues[0]?.message ?? "Unavailable"}` : ""}</option>)}</optgroup>)}</select>{selectedModel?.transport === "browser" && <p className="form-hint" role="status">Browser generation uses the signed-in Web session; native mask editing is unavailable.</p>}{selectedIssues.map((issue, index) => <p className="form-error" role="status" key={`${issue.code}-${index}`}>{issue.message}{onOpenSettings && /setting|credential|connect/i.test(`${issue.action ?? ""} ${issue.code}`) && <button type="button" className="secondary-button tiny" onClick={onOpenSettings}>Open Settings</button>}</p>)}</div>
    {meteredSelectionRequired && <div className="scenario-metered-confirmation" role="group" aria-label="Metered generation confirmation"><label><input type="checkbox" aria-label="Confirm metered generation" checked={meteredConfirmation} onChange={(event) => setMeteredConfirmation(event.target.checked)} disabled={busy} /> I understand this native cloud generation is metered and confirm this operation.</label><p className="form-hint">Confirmation applies to this Generate action only.</p></div>}
    <button type="button" className="secondary-button" onClick={() => void createDraft()} disabled={!canDraft || busy}>{busy ? "Saving…" : "Create story draft"}</button>
    {draft.length > 0 && <section className="scenario-review" aria-label="Scenes"><div className="llm-card-heading"><div><p className="eyebrow">SCENE EDITOR</p><h3>Edit scenes</h3></div><button type="button" className="primary-button" onClick={() => void generate()} disabled={!canGenerate}>{busy ? "Queueing…" : "Generate all scenes →"}</button></div>{draft.map((scene, index) => <article className="scenario-scene" key={scene.id}><div className="scenario-scene-heading"><strong>{scene.title}</strong><span>{scene.output ? "Queued" : `Scene ${index + 1}`}</span></div><label>Title<input aria-label={`Scene ${index + 1} title`} value={scene.title} onChange={(event) => updateScene(scene.id, "title", event.target.value)} /></label><label>Description<textarea aria-label={`Scene ${index + 1} description`} value={scene.description} onChange={(event) => updateScene(scene.id, "description", event.target.value)} rows={2} /></label><label>Visual prompt<textarea aria-label={`Scene ${index + 1} visual prompt`} value={scene.visualPrompt} onChange={(event) => updateScene(scene.id, "visualPrompt", event.target.value)} rows={2} /></label><label>Negative prompt<textarea aria-label={`Scene ${index + 1} negative prompt`} value={negativePromptUnsupported ? "" : scene.negativePrompt} onChange={(event) => updateScene(scene.id, "negativePrompt", event.target.value)} rows={2} disabled={negativePromptUnsupported} /></label>{negativePromptUnsupported && <p className="form-hint" role="status">Negative prompts are unavailable for the selected cloud or browser image model.</p>}<section className="scenario-scene-assistant" aria-label={`Assistant for scene ${index + 1}`}><label>Assistant instruction<textarea aria-label={`Scene ${index + 1} Assistant instruction`} value={assistantInstructions[scene.id] ?? ""} onChange={(event) => setAssistantInstructions((current) => ({ ...current, [scene.id]: event.target.value }))} rows={2} placeholder="Describe how to update this scene prompt…" disabled={assistantBusySceneId === scene.id} /></label><button type="button" className="secondary-button tiny" onClick={() => void updateSceneWithAssistant(scene)} disabled={!onAssistantUpdate || assistantBusySceneId !== undefined || !assistantInstructions[scene.id]?.trim()}>{assistantBusySceneId === scene.id ? "Updating…" : "Update prompt with Assistant"}</button><p className="form-hint">Assistant updates the final scene prompt directly; Generate remains separate.</p></section><div className="scenario-dialogue-fields"><label>Dialogue<input aria-label={`Scene ${index + 1} dialogue`} value={scene.dialogue} onChange={(event) => updateScene(scene.id, "dialogue", event.target.value)} /></label><label>Speaker<input aria-label={`Scene ${index + 1} speaker`} value={scene.speaker} onChange={(event) => updateScene(scene.id, "speaker", event.target.value)} /></label><label>Placement<input aria-label={`Scene ${index + 1} placement`} value={scene.placement} onChange={(event) => updateScene(scene.id, "placement", event.target.value)} /></label></div><div className="scenario-scene-actions"><select aria-label={`Regenerate model for scene ${index + 1}`} value={regenerateModels[scene.id] || scene.modelSelectionId || selectedModelId} onChange={(event) => setRegenerateModels((current) => ({ ...current, [scene.id]: event.target.value }))}>{sortedSelections.map((item) => <option key={item.imageModelSelectionId} value={item.imageModelSelectionId} disabled={!item.available || item.issues.length > 0}>{item.label}</option>)}</select><button type="button" className="secondary-button tiny" onClick={() => void generate([scene.id])} disabled={!canGenerate || busy}>{scene.output ? "Regenerate scene" : "Generate scene"}</button></div></article>)}</section>}
    {error && <p className="form-error" role="alert">{error}</p>}{notice && <p className="form-hint" role="status">{notice}</p>}
  </section>;
}
