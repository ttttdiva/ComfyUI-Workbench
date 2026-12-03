import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent, WheelEvent as ReactWheelEvent } from "react";
import type {
  CompareSourceSnapshot,
  CoreCompareSet,
  CoreGalleryItem,
  CoreStudioApiClient,
  CoreCompareCreateInput,
  CoreCompareWinnerInput,
  EvaluationInput,
  EvaluationDecision,
} from "./api/coreTypes";
import type { ImageGenerationApiClient } from "./api/imageGenerationTypes";
import type { ImageGenerationSnapshot, Job } from "./api/types";
import { AssetMediaPreview } from "./Gallery";
import type { GalleryMediaItem, ProtectedMediaLoader } from "./Gallery";
import type { CreativeMemoryApiClient, CreativeMemoryGoal, CreativeMemoryPreference } from "./api/creativeMemoryTypes";
import { Button, Select, Textarea } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";

const COMPARE_STORAGE_KEY = "generation-studio:compare:last";
const MIN_COMPARE_SOURCES = 2;
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.25;
const DEFAULT_DIMENSIONS = { identity: 0, composition: 0, lighting: 0 };

type Viewport = { zoom: number; x: number; y: number };

export interface CompareEvaluationPanelProps {
  /** Canonical Gallery projection.  The browser never invents source rows. */
  galleryItems: CoreGalleryItem[];
  apiClient?: Pick<CoreStudioApiClient, "createCompare" | "getCompare" | "saveCompareWinner">;
  loadAssetMedia?: ProtectedMediaLoader;
  /** Called when the winner route also returns its Evaluation projection. */
  onEvaluationSaved?: (evaluation: EvaluationInput) => void;
  storageKey?: string;
  initialCompareId?: string;
  className?: string;
  creativeMemoryApiClient?: CreativeMemoryApiClient;
  creativeMemoryGoal?: CreativeMemoryGoal;
  imageGenerationApiClient?: Pick<ImageGenerationApiClient, "getGeneration" | "getImageGenerationCatalog">;
}

interface SourceView {
  snapshot: CompareSourceSnapshot;
  gallery?: CoreGalleryItem;
}

interface CompareGenerationFacts {
  job: Job;
  snapshot: ImageGenerationSnapshot;
  modelLabel?: string;
  loraLabels: Record<string, string>;
}

function sourceTypeForItem(item: CoreGalleryItem): CompareSourceSnapshot["sourceType"] {
  if (item.canonicalSourceType) return item.canonicalSourceType;
  if (item.outputVersionId) return "output_version";
  if (item.assetId) return "asset";
  if (item.patternVersionId) return "pattern_version";
  return "stage";
}

/**
 * Build a display-only candidate from the Gallery projection.  IDs and
 * checksum remain exactly what the server supplied; no digest is calculated
 * in the browser.  Once a comparison is created, its immutable snapshots
 * replace this optimistic projection.
 */
export function galleryItemToCompareSource(item: CoreGalleryItem): CompareSourceSnapshot {
  const sourceType = sourceTypeForItem(item);
  const sourceId = item.sourceId ?? item.outputVersionId ?? item.assetId ?? item.patternVersionId ?? item.id;
  return {
    galleryId: item.id,
    sourceType,
    sourceId,
    checksum: item.checksum ?? "",
    backingAssetId: item.backingAssetId ?? item.assetId,
    backingAssetChecksum: item.backingAssetChecksum,
    outputVersionId: item.outputVersionId,
    runId: item.runId,
    stageId: item.stageId,
    manifestId: item.manifestId,
    patternVersionId: item.patternVersionId,
    workspaceId: item.workspaceId,
    projectId: item.projectId,
    stage: item.stage,
    mediaType: item.mediaType,
    mimeType: item.mimeType,
    thumbnailUrl: item.thumbnailUrl,
    posterUrl: item.posterUrl,
    contentUrl: item.contentUrl,
    width: item.width,
    height: item.height,
    durationMs: item.durationMs,
  };
}

function mediaForSource(source: CompareSourceSnapshot, gallery?: CoreGalleryItem): GalleryMediaItem {
  return {
    id: source.galleryId,
    sourceType: "history",
    title: source.label ?? gallery?.id ?? source.sourceId,
    label: source.label ?? gallery?.id ?? "Compared output",
    eyebrow: source.stage ?? gallery?.stage ?? "Compare source",
    status: gallery?.decision ?? "Review",
    stage: source.stage ?? gallery?.stage,
    mediaType: source.mediaType ?? gallery?.mediaType,
    mimeType: source.mimeType ?? gallery?.mimeType,
    thumbnailUrl: source.thumbnailUrl ?? gallery?.thumbnailUrl,
    posterUrl: source.posterUrl ?? gallery?.posterUrl,
    contentUrl: source.contentUrl ?? gallery?.contentUrl,
    width: source.width ?? gallery?.width,
    height: source.height ?? gallery?.height,
    durationMs: source.durationMs ?? gallery?.durationMs,
    createdAt: gallery?.createdAt,
  };
}

function readStoredCompareId(storageKey: string): string | undefined {
  if (typeof window === "undefined") return undefined;
  try {
    const value = window.localStorage.getItem(storageKey)?.trim();
    return value || undefined;
  } catch {
    return undefined;
  }
}

function writeStoredCompareId(storageKey: string, compareId: string | undefined): void {
  if (typeof window === "undefined") return;
  try {
    if (compareId) window.localStorage.setItem(storageKey, compareId);
    else window.localStorage.removeItem(storageKey);
  } catch {
    // Storage is a convenience for reload recovery, not a source of truth.
  }
}

function clampZoom(value: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Number(value.toFixed(2))));
}

function sourceTypeLabel(sourceType: CompareSourceSnapshot["sourceType"]): string {
  return sourceType === "output_version" ? "Output version" : sourceType === "pattern_version" ? "Pattern version" : sourceType === "asset" ? "Asset" : "Stage";
}

function shortId(value: string | undefined): string {
  if (!value) return "Unavailable";
  return value.length > 30 ? `${value.slice(0, 14)}…${value.slice(-10)}` : value;
}

function formatSourceMeta(source: CompareSourceSnapshot): Array<[string, string]> {
  return [
    ["Source", `${sourceTypeLabel(source.sourceType)} · ${shortId(source.sourceId)}`],
    ["Server checksum", source.checksum || "Unavailable until server receipt"],
    ["Backing asset", source.backingAssetId ? `${shortId(source.backingAssetId)}${source.backingAssetChecksum ? ` · ${shortId(source.backingAssetChecksum)}` : ""}` : "Unavailable"],
    ["Output version", shortId(source.outputVersionId)],
    ["Run", shortId(source.runId)],
    ["Stage", source.stage ?? shortId(source.stageId)],
    ["Stage ID", shortId(source.stageId)],
    ["Stage index", source.stageIndex === undefined ? "Unavailable" : String(source.stageIndex)],
    ["Pipeline output", shortId(source.pipelineOutputId)],
    ["Manifest", shortId(source.manifestId)],
    ["Pattern version", shortId(source.patternVersionId)],
  ];
}

function matchesGenerationSource(job: Job, source: CompareSourceSnapshot): boolean {
  if (!source.runId || !source.checksum || job.id !== source.runId || job.status !== "succeeded" || !job.generationSnapshot) return false;
  if (source.outputVersionId && job.outputVersionId !== source.outputVersionId) return false;
  if (source.backingAssetId && job.assetId && job.assetId !== source.backingAssetId) return false;
  return true;
}

function processingFacts(snapshot: ImageGenerationSnapshot): string[] {
  const keys = Object.entries(snapshot.settings)
    .filter(([key]) => !/^lora_[1-4]_(?:id|strength|enabled)$/.test(key) && key !== "seed")
    .map(([key, value]) => `${key}=${String(value)}`);
  if (snapshot.postprocess) {
    const postprocess = [snapshot.postprocess.operation, snapshot.postprocess.status].filter(Boolean).join(" · ");
    if (postprocess) keys.push(`postprocess=${postprocess}`);
    if (snapshot.postprocess.stepOrder?.length) keys.push(`step_order=${snapshot.postprocess.stepOrder.join(" → ")}`);
  }
  return keys;
}

function CompareGenerationFactsView({ facts }: { facts: CompareGenerationFacts }) {
  const snapshot = facts.snapshot;
  const prompt = snapshot.prompt?.trim();
  const negative = snapshot.negativePrompt;
  const loras = snapshot.loraSelections ?? [];
  const processing = processingFacts(snapshot);
  return <section className="compare-generation-facts" aria-label="Verified image generation facts">
    <h4>Verified image generation facts</h4>
    <dl className="compare-source-meta">
      <div><dt>Model</dt><dd>{facts.modelLabel ?? snapshot.modelSelectionId ?? "Unavailable"}</dd></div>
      <div><dt>Actual prompt</dt><dd>{prompt || "Unavailable"}</dd></div>
      <div><dt>Actual negative prompt</dt><dd>{negative === undefined ? "Unavailable" : negative.trim() || "なし"}</dd></div>
      <div><dt>Run seed (specified)</dt><dd>{typeof snapshot.settings.seed === "number" ? String(snapshot.settings.seed) : "Unavailable"}</dd></div>
      <div><dt>Provider seed</dt><dd>{facts.job.seed === undefined ? "Unavailable" : String(facts.job.seed)}</dd></div>
      <div><dt>LoRA</dt><dd>{snapshot.loraSelections === undefined ? "Unavailable" : loras.length ? loras.map((item) => `${facts.loraLabels[item.adapterId] ?? item.adapterId} × ${item.strength ?? "?"}${item.enabled === false ? " · disabled" : ""}`).join(" · ") : "なし"}</dd></div>
      <div><dt>Processing (specified)</dt><dd>{processing.length ? processing.join(" · ") : "Unavailable"}</dd></div>
      <div><dt>Processing result</dt><dd>{snapshot.postprocess?.status ?? "Unavailable"}</dd></div>
    </dl>
  </section>;
}

function decisionLabel(decision: EvaluationDecision | undefined, transportDecision?: string): string {
  if (transportDecision) return transportDecision;
  if (!decision) return "Not recorded";
  if (decision === "needs_revision") return "Needs Revision";
  return decision[0].toUpperCase() + decision.slice(1);
}

function dimensionsFromEvaluation(evaluation?: EvaluationInput): Record<string, number> {
  return evaluation?.dimensions && Object.keys(evaluation.dimensions).length
    ? { ...DEFAULT_DIMENSIONS, ...evaluation.dimensions }
    : { ...DEFAULT_DIMENSIONS };
}

function sourceFromCompare(compare: CoreCompareSet | undefined, selectedIds: string[], galleryById: Map<string, CoreGalleryItem>): SourceView[] {
  if (compare) return compare.sourceSnapshots.map((snapshot) => ({ snapshot, gallery: galleryById.get(snapshot.galleryId) }));
  return selectedIds.flatMap((galleryId): SourceView[] => {
    const gallery = galleryById.get(galleryId);
    return gallery ? [{ snapshot: galleryItemToCompareSource(gallery), gallery }] : [];
  });
}

function errorMessage(error: unknown): string {
  return error instanceof Error && error.message ? error.message : "The comparison could not be saved. Reload and try again.";
}

/**
 * Compare/Evaluation is deliberately additive: the existing Gallery cards
 * remain untouched, while this panel owns only a durable compare set and its
 * winner receipt. Viewport zoom/pan is shared local state and is never sent
 * to the server.
 */
export function CompareEvaluationPanel({ galleryItems, apiClient, loadAssetMedia, onEvaluationSaved, storageKey = COMPARE_STORAGE_KEY, initialCompareId, className = "", creativeMemoryApiClient, creativeMemoryGoal, imageGenerationApiClient }: CompareEvaluationPanelProps) {
  const galleryById = useMemo(() => new Map(galleryItems.map((item) => [item.id, item])), [galleryItems]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [compare, setCompare] = useState<CoreCompareSet>();
  const [winnerId, setWinnerId] = useState<string>();
  const [decision, setDecision] = useState<EvaluationDecision>("winner");
  const [notes, setNotes] = useState("");
  const [reason, setReason] = useState("");
  const [score, setScore] = useState("");
  const [dimensions, setDimensions] = useState<Record<string, number>>({ ...DEFAULT_DIMENSIONS });
  const [dimensionsDirty, setDimensionsDirty] = useState(false);
  const persistedDimensionsRef = useRef<Record<string, number>>({});
  const [tags, setTags] = useState("");
  const [viewport, setViewport] = useState<Viewport>({ zoom: 1, x: 0, y: 0 });
  const [busy, setBusy] = useState<"loading" | "creating" | "saving" | "idle">("idle");
  const [notice, setNotice] = useState<{ tone: "info" | "warning" | "ready"; message: string }>();
  const [pairwiseOverall, setPairwiseOverall] = useState<CreativeMemoryPreference | "">("");
  const [pairwiseFacets, setPairwiseFacets] = useState<Record<string, CreativeMemoryPreference | "">>({});
  const [pairwiseFreeText, setPairwiseFreeText] = useState("");
  const [pairwiseBusy, setPairwiseBusy] = useState(false);
  const [generationFacts, setGenerationFacts] = useState<Record<string, CompareGenerationFacts | undefined>>({});
  const pairwiseAttemptIds = useRef(new Map<string, string>());
  const drag = useRef<{ pointerId: number; startX: number; startY: number; originX: number; originY: number }>();

  const canonicalItems = useMemo(() => galleryItems.filter((item) => Boolean(item.id && (item.outputVersionId || item.assetId || item.patternVersionId || item.sourceId || item.id))), [galleryItems]);
  const sourceViews = useMemo(() => sourceFromCompare(compare, selectedIds, galleryById), [compare, galleryById, selectedIds]);

  useEffect(() => {
    const getGeneration = imageGenerationApiClient?.getGeneration;
    if (!getGeneration || !sourceViews.length) return;
    let active = true;
    const sourceList = sourceViews.map((view) => view.snapshot);
    void Promise.all(sourceList.map(async (source) => {
      if (!source.runId) return [source.galleryId, undefined] as const;
      try {
        const job = await getGeneration(source.runId);
        if (!matchesGenerationSource(job, source)) return [source.galleryId, undefined] as const;
        let modelLabel: string | undefined;
        const loraLabels: Record<string, string> = {};
        const catalog = imageGenerationApiClient.getImageGenerationCatalog ? await imageGenerationApiClient.getImageGenerationCatalog().catch(() => undefined) : undefined;
        if (catalog) {
          modelLabel = catalog.selections.find((item) => item.imageModelSelectionId === job.generationSnapshot?.modelSelectionId)?.label;
          catalog.selections.flatMap((item) => item.loraOptions ?? []).forEach((option) => { loraLabels[option.adapterId] = option.displayName ?? option.label; });
        }
        return [source.galleryId, { job, snapshot: job.generationSnapshot!, modelLabel, loraLabels }] as const;
      } catch {
        return [source.galleryId, undefined] as const;
      }
    })).then((entries) => {
      if (!active) return;
      setGenerationFacts(Object.fromEntries(entries));
    });
    return () => { active = false; };
  }, [galleryItems, imageGenerationApiClient, sourceViews]);

  const hydrateEvaluation = useCallback((loaded: CoreCompareSet) => {
    const evaluation = loaded.evaluation;
    if (!evaluation) return;
    setDecision(evaluation.decision ?? "winner");
    setNotes(evaluation.notes ?? evaluation.reason ?? "");
    setReason(evaluation.reason ?? evaluation.notes ?? "");
    setScore(evaluation.score === undefined ? "" : String(evaluation.score));
    setDimensions(dimensionsFromEvaluation(evaluation));
    persistedDimensionsRef.current = { ...(evaluation.dimensions ?? {}) };
    setDimensionsDirty(false);
    setTags((evaluation.tags ?? []).join(", "));
  }, []);

  useEffect(() => {
    let active = true;
    const persisted = initialCompareId ?? readStoredCompareId(storageKey);
    if (!persisted || !apiClient?.getCompare) return () => { active = false; };
    setBusy("loading");
    void apiClient.getCompare(persisted).then((loaded) => {
      if (!active) return;
      if (loaded.sourceSnapshots.length < MIN_COMPARE_SOURCES) throw new Error("Stored comparison is incomplete");
      setCompare(loaded);
      setSelectedIds(loaded.sourceSnapshots.map((source) => source.galleryId));
      setWinnerId(loaded.winnerGalleryId);
      hydrateEvaluation(loaded);
      setNotice({ tone: "ready", message: "Comparison restored from the authenticated Studio scope." });
    }).catch(() => {
      if (!active) return;
      writeStoredCompareId(storageKey, undefined);
      setNotice({ tone: "info", message: "No saved comparison is available in this Studio scope." });
    }).finally(() => { if (active) setBusy("idle"); });
    return () => { active = false; };
  }, [apiClient, hydrateEvaluation, storageKey, initialCompareId]);

  const resetViewport = useCallback(() => setViewport({ zoom: 1, x: 0, y: 0 }), []);
  const adjustZoom = useCallback((delta: number) => setViewport((current) => ({ ...current, zoom: clampZoom(current.zoom + delta) })), []);
  const onViewportWheel = useCallback((event: ReactWheelEvent<HTMLDivElement>) => {
    event.preventDefault();
    adjustZoom(event.deltaY > 0 ? -ZOOM_STEP : ZOOM_STEP);
  }, [adjustZoom]);
  const onViewportPointerDown = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== undefined && event.button !== 0) return;
    const pointerId = event.pointerId ?? 0;
    drag.current = { pointerId, startX: Number.isFinite(event.clientX) ? event.clientX : 0, startY: Number.isFinite(event.clientY) ? event.clientY : 0, originX: viewport.x, originY: viewport.y };
    try { event.currentTarget.setPointerCapture?.(pointerId); } catch { /* jsdom/private browsers may not expose pointer capture */ }
  }, [viewport.x, viewport.y]);
  const onViewportPointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const current = drag.current;
    if (!current || current.pointerId !== (event.pointerId ?? 0)) return;
    const clientX = Number.isFinite(event.clientX) ? event.clientX : current.startX;
    const clientY = Number.isFinite(event.clientY) ? event.clientY : current.startY;
    setViewport((value) => ({ ...value, x: current.originX + clientX - current.startX, y: current.originY + clientY - current.startY }));
  }, []);
  const endViewportPointer = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId !== (event.pointerId ?? 0)) return;
    drag.current = undefined;
    try { event.currentTarget.releasePointerCapture?.(event.pointerId ?? 0); } catch { /* optional pointer capture */ }
  }, []);

  const createComparison = async () => {
    if (selectedIds.length < MIN_COMPARE_SOURCES) {
      setNotice({ tone: "warning", message: "Select at least two canonical Gallery sources before comparing." });
      return;
    }
    if (!apiClient?.createCompare) {
      setNotice({ tone: "warning", message: "Compare persistence is unavailable in this runtime." });
      return;
    }
    const input: CoreCompareCreateInput = { galleryIds: selectedIds, groupBy: "pattern", idempotencyKey: `compare-ui-${Date.now()}` };
    setBusy("creating");
    setNotice(undefined);
    try {
      const created = await apiClient.createCompare(input);
      if (created.sourceSnapshots.length < MIN_COMPARE_SOURCES) throw new Error("The server returned fewer than two comparison sources.");
      setCompare(created);
      setSelectedIds(created.sourceSnapshots.map((source) => source.galleryId));
      setWinnerId(created.winnerGalleryId);
      hydrateEvaluation(created);
      persistedDimensionsRef.current = {};
      setDimensionsDirty(false);
      writeStoredCompareId(storageKey, created.compareId);
      resetViewport();
      setNotice({ tone: "ready", message: "Comparison saved with immutable source snapshots." });
    } catch (error) {
      setNotice({ tone: "warning", message: errorMessage(error) });
    } finally {
      setBusy("idle");
    }
  };

  const saveWinner = async () => {
    if (!compare || !winnerId) {
      setNotice({ tone: "warning", message: "Choose a winner before saving the Evaluation." });
      return;
    }
    if (!apiClient?.saveCompareWinner) {
      setNotice({ tone: "warning", message: "Winner persistence is unavailable in this runtime." });
      return;
    }
    const scoreValue = score.trim() ? Number(score) : undefined;
    if (scoreValue !== undefined && (!Number.isFinite(scoreValue) || scoreValue < 0 || scoreValue > 1)) {
      setNotice({ tone: "warning", message: "Score must be between 0 and 1." });
      return;
    }
    const dimensionsPayload = dimensionsDirty
      ? Object.fromEntries(Object.entries(dimensions).map(([key, value]) => [key, Math.min(1, Math.max(0, Number(value) || 0))]))
      : { ...persistedDimensionsRef.current };
    const tagsPayload = tags.split(",").map((tag) => tag.trim()).filter(Boolean);
    const input: CoreCompareWinnerInput = {
      galleryId: winnerId,
      winner: { sourceType: "gallery", sourceId: winnerId },
      expectedComparisonChecksum: compare.comparisonChecksum,
      idempotencyKey: `compare-winner-ui-${Date.now()}`,
      decision,
      score: scoreValue,
      reason: reason.trim() || undefined,
      notes: notes.trim() || undefined,
      dimensions: dimensionsPayload,
      tags: tagsPayload,
    };
    setBusy("saving");
    setNotice(undefined);
    try {
      const saved = await apiClient.saveCompareWinner(compare.compareId, input);
      setCompare(saved);
      setWinnerId(saved.winnerGalleryId ?? winnerId);
      hydrateEvaluation(saved);
      writeStoredCompareId(storageKey, saved.compareId);
      if (saved.evaluation) onEvaluationSaved?.(saved.evaluation);
      setNotice({ tone: "ready", message: "Winner saved to Evaluation with the server checksum fence." });
    } catch (error) {
      setNotice({ tone: "warning", message: errorMessage(error) });
    } finally {
      setBusy("idle");
    }
  };

  const saveCreativeMemoryPairwise = async () => {
    if (!creativeMemoryApiClient || !creativeMemoryGoal || sourceViews.length !== 2) {
      setNotice({ tone: "warning", message: "Creative Memory pairwise requires one active Goal and exactly two canonical sources." });
      return;
    }
    const [left, right] = sourceViews;
    if (!left || !right) return;
    setPairwiseBusy(true);
    try {
      const ensureAttempt = async (view: SourceView, key: "a" | "b") => {
        const source = view.snapshot;
        const identity = source.outputVersionId ?? source.runId ?? source.sourceId;
        const cached = pairwiseAttemptIds.current.get(identity);
        if (cached) return cached;
        const attempt = await creativeMemoryApiClient.linkAttempt({
          goal_id: creativeMemoryGoal.goal_id,
          run_id: source.runId,
          output_version_id: source.outputVersionId,
          modality: (source.mediaType === "video" ? "video" : "image"),
          final_prompt_snapshot: "",
          negative_prompt_snapshot: "",
          context: { compare_id: compare?.compareId, compare_side: key, stage: source.stage, manifest_id: source.manifestId },
          intervention_ids: [], used_memory_ids: [], exploration_intervention_ids: [],
        });
        pairwiseAttemptIds.current.set(identity, attempt.attempt_id);
        return attempt.attempt_id;
      };
      const [attemptA, attemptB] = await Promise.all([ensureAttempt(left, "a"), ensureAttempt(right, "b")]);
      const facets = creativeMemoryGoal.facets.flatMap((facet) => {
        const canonical = facet.canonical ?? facet.label;
        const preference = pairwiseFacets[canonical];
        return preference ? [{ facet, preference, note: "" }] : [];
      });
      if (!pairwiseOverall && facets.length === 0 && !pairwiseFreeText.trim()) {
        setNotice({ tone: "warning", message: "Choose Overall or at least one facet before saving pairwise feedback." });
        return;
      }
      await creativeMemoryApiClient.recordPairwise({
        goal_id: creativeMemoryGoal.goal_id,
        attempt_a_id: attemptA, attempt_b_id: attemptB,
        output_a_version_id: left.snapshot.outputVersionId, output_b_version_id: right.snapshot.outputVersionId,
        overall: pairwiseOverall || undefined, facets, free_text: pairwiseFreeText.trim(), quality: "pairwise",
        controlled_conditions: {},
      });
      setNotice({ tone: "ready", message: "Facet-level Human pairwise feedback saved to Creative Memory without collapsing it to one score." });
    } catch (error) {
      setNotice({ tone: "warning", message: errorMessage(error) });
    } finally { setPairwiseBusy(false); }
  };

  const startNewComparison = () => {
    setCompare(undefined);
    setSelectedIds([]);
    setWinnerId(undefined);
    setDecision("winner");
    setNotes("");
    setReason("");
    setScore("");
    setDimensions({ ...DEFAULT_DIMENSIONS });
    persistedDimensionsRef.current = {};
    setDimensionsDirty(false);
    setTags("");
    setPairwiseOverall(""); setPairwiseFacets({}); setPairwiseFreeText(""); pairwiseAttemptIds.current.clear();
    resetViewport();
    writeStoredCompareId(storageKey, undefined);
    setNotice({ tone: "info", message: "Select new canonical Gallery sources to start a comparison." });
  };

  const onWorkspaceKeyDown = (event: ReactKeyboardEvent<HTMLElement>) => {
    if (event.target instanceof HTMLElement && ["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
    if (event.key === "+" || event.key === "=") { event.preventDefault(); adjustZoom(ZOOM_STEP); }
    else if (event.key === "-") { event.preventDefault(); adjustZoom(-ZOOM_STEP); }
    else if (event.key === "0") { event.preventDefault(); resetViewport(); }
    else if (event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      const delta = event.key === "ArrowLeft" ? { x: -20, y: 0 } : event.key === "ArrowRight" ? { x: 20, y: 0 } : event.key === "ArrowUp" ? { x: 0, y: -20 } : { x: 0, y: 20 };
      setViewport((current) => ({ ...current, x: current.x + delta.x, y: current.y + delta.y }));
    }
  };

  const renderSource = (view: SourceView, index: number) => {
    const source = view.snapshot;
    const selectedWinner = winnerId === source.galleryId;
    const media = mediaForSource(source, view.gallery);
    const mediaStyle: CSSProperties = { transform: `translate(${viewport.x}px, ${viewport.y}px) scale(${viewport.zoom})` };
    return <article className={`compare-pane panel-card ${selectedWinner ? "is-winner" : ""}`} key={`${source.galleryId}:${source.sourceId}`} data-testid="compare-pane" data-compare-pane={source.galleryId}>
      <header className="compare-pane-header"><div><p className="eyebrow">PANE {index + 1}</p><h3>{source.label ?? view.gallery?.stage ?? `Source ${index + 1}`}</h3></div>{selectedWinner && <span className="status-badge ready">Winner</span>}</header>
      <div className="compare-viewport" data-testid="compare-viewport" data-compare-viewport data-compare-zoom={viewport.zoom} data-compare-pan={`${viewport.x},${viewport.y}`} onWheel={onViewportWheel} onPointerDown={onViewportPointerDown} onPointerMove={onViewportPointerMove} onPointerUp={endViewportPointer} onPointerCancel={endViewportPointer} role="presentation" aria-label={`Compare viewport ${index + 1}`}>
        <div className="compare-viewport-media" style={mediaStyle}><AssetMediaPreview item={media} loadAssetMedia={loadAssetMedia} /></div>
      </div>
      <div className="compare-pane-footer"><label className="compare-winner-choice"><input type="radio" name="compare-winner" checked={selectedWinner} onChange={() => setWinnerId(source.galleryId)} aria-label={`Choose ${source.label ?? `source ${index + 1}`} (${source.galleryId}) as winner`} /> <span>Choose winner</span></label><dl className="compare-source-meta">{formatSourceMeta(source).map(([label, value]) => <div key={label}><dt>{label}</dt><dd title={value}>{value}</dd></div>)}</dl>{generationFacts[source.galleryId] && <CompareGenerationFactsView facts={generationFacts[source.galleryId]!} />}</div>
    </article>;
  };

  return <section className={`compare-evaluation panel-card ${className}`.trim()} data-compare-workspace tabIndex={0} aria-label="Compare and Evaluation workspace" onKeyDown={onWorkspaceKeyDown}>
    <header className="compare-evaluation-heading"><div><p className="eyebrow">COMPARE / EVALUATION</p><div className="compare-heading-title"><h2>Compare canonical outputs</h2><InlineHelp label="比較"><p>Select two or more Gallery sources. The server pins immutable source snapshots and the comparison checksum; zoom and pan stay local to this view.</p><p>Drag to pan · wheel or +/- to zoom</p></InlineHelp></div></div><div className="compare-evaluation-actions"><button type="button" className="secondary-button tiny" onClick={startNewComparison} disabled={busy !== "idle"}>New comparison</button>{compare && apiClient?.getCompare && <button type="button" className="secondary-button tiny" onClick={() => { setBusy("loading"); void apiClient.getCompare!(compare.compareId).then((loaded) => { setCompare(loaded); setSelectedIds(loaded.sourceSnapshots.map((source) => source.galleryId)); setWinnerId(loaded.winnerGalleryId); hydrateEvaluation(loaded); setNotice({ tone: "ready", message: "Comparison reloaded from the authenticated Studio scope." }); }).catch((error) => setNotice({ tone: "warning", message: errorMessage(error) })).finally(() => setBusy("idle")); }} disabled={busy !== "idle"}>Reload</button>}</div></header>
    {notice && <p className={`compare-notice ${notice.tone}`} role={notice.tone === "warning" ? "alert" : "status"} aria-live="polite">{notice.message}</p>}
    {!compare && <>
      <div className="compare-source-picker"><div className="compare-source-picker-heading"><div><h3>Choose sources</h3><p>{selectedIds.length} selected · at least {MIN_COMPARE_SOURCES} required</p></div><button type="button" className="primary-button small" onClick={() => void createComparison()} disabled={busy !== "idle" || selectedIds.length < MIN_COMPARE_SOURCES || !apiClient?.createCompare}>{busy === "creating" ? "Saving…" : "Open two-up compare"}</button></div>
        {canonicalItems.length ? <div className="compare-source-options">{canonicalItems.map((item) => { const checked = selectedIds.includes(item.id); const source = galleryItemToCompareSource(item); return <label className={`compare-source-option ${checked ? "is-selected" : ""}`} key={item.id}><input type="checkbox" checked={checked} onChange={() => setSelectedIds((current) => checked ? current.filter((id) => id !== item.id) : [...current, item.id])} aria-label={`Select ${source.label ?? item.id} for compare`} /><span className="compare-source-option-copy"><strong>{source.label ?? item.stage ?? "Gallery output"}</strong><small>{sourceTypeLabel(source.sourceType)} · {source.checksum ? "Server checksum available" : "Checksum issued on compare"}</small></span><span className="compare-source-option-id">{shortId(source.sourceId)}</span></label>; })}</div> : <p className="compare-empty">No canonical Gallery outputs are available yet.</p>}
      </div>
    </>}
    {compare && <>
      <div className="compare-toolbar"><div><strong>{sourceViews.length} panes</strong><span>Source snapshots: <code>{compare.sourceSnapshots.length}</code></span><span>Comparison checksum: <code>{shortId(compare.comparisonChecksum)}</code></span>{compare.receiptId && <span>Receipt: <code>{shortId(compare.receiptId)}</code></span>}{compare.decisionSequence !== undefined && <span>Decision #{compare.decisionSequence}</span>}</div><div className="compare-zoom-controls" role="group" aria-label="Synchronized compare viewport controls"><button type="button" className="secondary-button tiny" onClick={() => adjustZoom(-ZOOM_STEP)} aria-label="Zoom out">−</button><output aria-label="Synchronized zoom level">{Math.round(viewport.zoom * 100)}%</output><button type="button" className="secondary-button tiny" onClick={() => adjustZoom(ZOOM_STEP)} aria-label="Zoom in">+</button><button type="button" className="text-button tiny" onClick={resetViewport}>Reset viewport</button></div></div>
      <div className="compare-evaluation-editor" data-testid="compare-evaluation-editor">
        <div className="compare-evaluation-editor-heading"><div><p className="eyebrow">EVALUATION INPUT</p><div className="compare-heading-title"><h3>Record the decision for this compare set</h3><InlineHelp label="評価の記録"><p>Decision, notes, and dimensions are sent with the checksum-fenced winner receipt.</p></InlineHelp></div></div>{compare.evaluation && <span className="status-badge ready">Persisted Evaluation</span>}</div>
        <div className="compare-evaluation-fields">
          <label>Decision<select value={decision} onChange={(event) => setDecision(event.target.value as EvaluationDecision)}><option value="winner">Winner</option><option value="good">Good</option><option value="maybe">Maybe</option><option value="needs_revision">Needs Revision</option><option value="reject">Reject</option><option value="favorite">Favorite</option></select></label>
          <label>Notes<textarea value={notes} onChange={(event) => setNotes(event.target.value)} rows={3} placeholder="Why this source wins…" /></label>
          <label>Reason<input value={reason} onChange={(event) => setReason(event.target.value)} placeholder="Optional concise reason" /></label>
          <label>Score<input type="number" min="0" max="1" step="0.01" value={score} onChange={(event) => setScore(event.target.value)} placeholder="0–1" /></label>
          <label>Tags<input value={tags} onChange={(event) => setTags(event.target.value)} placeholder="portrait, clean-light" /></label>
          <fieldset className="compare-dimensions"><legend>Dimensions (0–1)</legend>{Object.keys(dimensions).map((key) => <label key={key}><span>{key}</span><input aria-label={`Dimension ${key}`} type="number" min="0" max="1" step="0.01" value={dimensions[key] ?? 0} onChange={(event) => { setDimensionsDirty(true); setDimensions((current) => ({ ...current, [key]: Number(event.target.value) })); }} /><output>{Number(dimensions[key] ?? 0).toFixed(2)}</output></label>)}</fieldset>
        </div>
        {creativeMemoryApiClient && creativeMemoryGoal && sourceViews.length === 2 && <section className="compare-memory-pairwise" aria-label="Creative Memory pairwise evaluation"><div className="compare-evaluation-editor-heading"><div><p className="eyebrow">CREATIVE MEMORY / PAIRWISE</p><h3>Compare by Goal facet</h3><p>Overall is optional. A/B/tie is stored separately for every selected facet.</p></div></div><div className="compare-memory-pairwise-fields"><label>Overall<Select aria-label="Creative Memory Overall preference" value={pairwiseOverall} onChange={(event) => setPairwiseOverall(event.target.value as CreativeMemoryPreference | "")}><option value="">Not rated</option><option value="a">A</option><option value="b">B</option><option value="tie">Same</option></Select></label>{creativeMemoryGoal.facets.map((facet) => { const canonical = facet.canonical ?? facet.label; return <label key={canonical}>{facet.label}<Select aria-label={`Creative Memory ${facet.label} preference`} value={pairwiseFacets[canonical] ?? ""} onChange={(event) => setPairwiseFacets((current) => ({ ...current, [canonical]: event.target.value as CreativeMemoryPreference | "" }))}><option value="">Not rated</option><option value="a">A</option><option value="b">B</option><option value="tie">Same</option></Select></label>; })}</div><label className="compare-memory-freeform">Free-form feedback<Textarea rows={3} value={pairwiseFreeText} onChange={(event) => setPairwiseFreeText(event.target.value)} placeholder="Bの方が髪は自然。でも背景はA…" /></label><Button variant="secondary" onClick={() => void saveCreativeMemoryPairwise()} loading={pairwiseBusy}>Save facet pairwise to Creative Memory</Button></section>}
        {compare.evaluation && <dl className="compare-evaluation-receipt" data-testid="compare-evaluation-receipt"><div><dt>Saved decision</dt><dd>{decisionLabel(compare.evaluation.decision, compare.evaluation.transportDecision)}</dd></div><div><dt>Saved notes</dt><dd title={compare.evaluation.notes}>{compare.evaluation.notes || "Not recorded"}</dd></div><div><dt>Saved dimensions</dt><dd>{Object.entries(compare.evaluation.dimensions ?? {}).map(([key, value]) => `${key}: ${Number(value).toFixed(2)}`).join(" · ") || "Not recorded"}</dd></div><div><dt>Stage</dt><dd>{compare.evaluation.stage ?? compare.evaluation.sourceSnapshot?.stage ?? "Not recorded"}{compare.evaluation.stageId ? ` · ${shortId(compare.evaluation.stageId)}` : ""}</dd></div><div><dt>Source snapshots</dt><dd>{compare.evaluation.sourceSnapshots?.length ?? 0} immutable snapshot(s)</dd></div><div><dt>Compare linkage</dt><dd>{shortId(compare.evaluation.compareId ?? compare.compareId)}{compare.evaluation.comparisonChecksum ? ` · ${shortId(compare.evaluation.comparisonChecksum)}` : ""}</dd></div><div><dt>Evaluator</dt><dd>{shortId(compare.evaluation.evaluator ?? compare.evaluation.evaluatorPrincipalId)}</dd></div><div><dt>Receipt</dt><dd>{shortId(compare.evaluation.receiptId ?? compare.receiptId)}{compare.evaluation.receiptLineage?.decisionSequence ? ` · #${String(compare.evaluation.receiptLineage.decisionSequence)}` : ""}</dd></div></dl>}
      </div>
      <div className="compare-panes">{sourceViews.map(renderSource)}</div>
      <footer className="compare-evaluation-footer"><div><p className="eyebrow">EVALUATION</p><p>{compare.winnerGalleryId ? "A winner is saved for this immutable comparison." : "Select one pane as the winner, then save it to Evaluation."}</p></div><button type="button" className="primary-button" onClick={() => void saveWinner()} disabled={busy !== "idle" || !winnerId || !apiClient?.saveCompareWinner}>{busy === "saving" ? "Saving winner…" : "Save winner to Evaluation"}</button></footer>
    </>}
  </section>;
}

export { COMPARE_STORAGE_KEY };
