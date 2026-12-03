import { useEffect, useMemo, useRef, useState } from "react";
import { StudioApiError } from "./api/client";
import { useLocale } from "./i18n";
import type {
  PipelineApiClient,
  PipelineCompositionMode,
  PipelineCompositionSourceType,
  PipelineCreateRunInput,
  PipelineIdentityBinding,
  PipelineIdentityMode,
  PipelineIdentitySourceInput,
  PipelineInvalidationPreview,
  PipelinePlan,
  PipelineRef,
  PipelineRun,
  PipelineStageIndex,
  PipelineStyleBinding,
  PipelineStyleMode,
  PipelineStyleSourceInput,
} from "./api/pipelineTypes";
import { InlineHelp } from "./components/ui";

export interface PipelineLibraryItem {
  id: string;
  label: string;
  checksum?: string;
  detail?: string;
}

export interface PipelineCompositionSourceItem {
  id: string;
  label: string;
  sourceType: PipelineCompositionSourceType;
  detail?: string;
}

/** Style reuse consumes the same canonical source projection as composition. */
export type PipelineStyleSourceItem = PipelineCompositionSourceItem;

export type PipelineRunChangeOrigin = "restore" | "user-start" | "retry" | "update";

export interface PipelineRunChangeMeta {
  origin: PipelineRunChangeOrigin;
}

export interface PipelineWorkspaceProps {
  /** Server-owned Pipeline client; simulation hosts inject a fake explicitly. */
  apiClient?: PipelineApiClient;
  pipelineId?: string;
  stageContracts?: PipelinePlan["stageContracts"];
  patterns?: readonly PipelineLibraryItem[];
  identities?: readonly PipelineLibraryItem[];
  compositionSources?: readonly PipelineCompositionSourceItem[];
  /** Opaque server-owned Render Profile selected by the host shell. */
  renderProfileId?: string;
  /** Optional override; by default the canonical composition rows are reused. */
  styleSources?: readonly PipelineStyleSourceItem[];
  onRunChange?: (run: PipelineRun | undefined, meta: PipelineRunChangeMeta) => void;
}

type TopTab = "pipeline" | "library" | "runs";
type SubTab = "composition" | "identity" | "polish";

function ref(type: "pattern" | "identity", item: PipelineLibraryItem): PipelineRef {
  if (!item.checksum) throw new StudioApiError(422, "request_error", `Verified ${type} checksum is unavailable.`);
  return { refType: type, refId: item.id, checksum: item.checksum };
}

function compositionOperationToken(value: string): string {
  let first = 2166136261;
  let second = 2246822519;
  for (const character of value) {
    const code = character.charCodeAt(0);
    first = Math.imul(first ^ code, 16777619);
    second = Math.imul(second ^ code, 3266489917);
  }
  return `${(first >>> 0).toString(16).padStart(8, "0")}${(second >>> 0).toString(16).padStart(8, "0")}`;
}

function shortChecksum(value: string | undefined): string {
  return value ? `${value.slice(0, 12)}…` : "not available";
}

type Translator = (key: string, fallback?: string) => string;

const sourcePrefixes: Record<PipelineCompositionSourceType, string> = {
  asset: "ast_",
  output_version: "outv_",
  pattern_version: "ptv_",
};

/**
 * Keep selector rows typed and deterministic at the browser boundary.  The
 * App composition list is already the canonical, scoped source projection;
 * style reuse may consume that list but never invents a checksum/version.
 */
function canonicalSourceRows(items: readonly PipelineCompositionSourceItem[]): PipelineCompositionSourceItem[] {
  const seen = new Set<string>();
  return items.filter((item) => {
    if (!item || typeof item.id !== "string" || typeof item.label !== "string") return false;
    const prefix = sourcePrefixes[item.sourceType];
    if (!prefix || !item.id.startsWith(prefix) || !item.id.trim()) return false;
    const key = `${item.sourceType}:${item.id}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function sourceTypeLabel(sourceType: PipelineCompositionSourceType, t: Translator): string {
  if (sourceType === "asset") return t("pipeline.sourceTypeAsset", "Asset");
  if (sourceType === "output_version") return t("pipeline.sourceTypeOutput", "Output Version");
  return t("pipeline.sourceTypePattern", "Pattern Version");
}

function styleModeLabel(mode: PipelineStyleMode, t: Translator): string {
  return mode === "keep" ? t("pipeline.keepStyle", "Keep style") : t("pipeline.changeStyle", "Change style");
}

function styleBindingSourceLabel(binding: PipelineStyleBinding, rows: readonly PipelineCompositionSourceItem[], t: Translator): string {
  const row = rows.find((item) => item.sourceType === binding.styleSourceType && item.id === binding.styleSourceId);
  return row?.label ?? sourceTypeLabel(binding.styleSourceType, t);
}

function bindingLabel(input: PipelineRun["stageRuns"][number]["inputRefs"][number], t: Translator): string {
  if ("outputId" in input) return t("pipeline.upstreamReceipt", "Upstream output receipt");
  if (input.refType === "pattern") return t("pipeline.patternBinding", "Pattern binding");
  if (input.refType === "identity") return t("pipeline.identityBinding", "Character identity binding");
  if (input.refType === "asset") return t("pipeline.assetBinding", "Approved asset binding");
  return t("pipeline.typedBinding", "Typed Studio binding");
}

function stageLabel(index: PipelineStageIndex, t: Translator): string {
  return index === 1 ? t("pipeline.stageComposition", "Composition draft") : index === 2 ? t("pipeline.stageIdentity", "Character identity replace") : t("pipeline.stagePolish", "Polish / repair");
}

function statusTone(status: string): string {
  if (status === "succeeded" || status === "skipped") return "var(--success)";
  if (status === "failed" || status === "quarantined") return "var(--danger)";
  if (status === "cancelled") return "var(--warning)";
  return "var(--accent)";
}


function humanStatus(status: string, t: Translator): string {
  const copy: Record<string, [string, string]> = {
    succeeded: ["pipeline.statusSucceeded", "完了"], skipped: ["pipeline.statusSkipped", "スキップ"], failed: ["pipeline.statusFailed", "失敗"], quarantined: ["pipeline.statusQuarantined", "隔離"], cancelled: ["pipeline.statusCancelled", "キャンセル"], queued: ["pipeline.statusQueued", "待機中"], claimed: ["pipeline.statusClaimed", "受付済み"], running: ["pipeline.statusRunning", "実行中"],
  };
  const [key, fallback] = copy[status] ?? ["pipeline.statusUnknown", "確認中"];
  return t(key, fallback);
}
const dense: React.CSSProperties = { border: "1px solid var(--line)", borderRadius: 12, background: "var(--panel)" };
const button: React.CSSProperties = { border: "1px solid var(--line)", background: "var(--surface-muted)", borderRadius: 8, padding: "7px 10px", cursor: "pointer", fontWeight: 600 };

/**
 * Dense desktop-first pipeline control surface.  All operations go through
 * PipelineApiClient; no ComfyUI graph, file path, or AoiTalk state enters the
 * component.  The layout uses semantic panes and a compact inspector so the
 * same backend can be reflowed into a mobile sheet by the host shell.
 */
export function PipelineWorkspace({ apiClient, pipelineId, stageContracts, patterns = [], identities = [], compositionSources = [], styleSources, renderProfileId, onRunChange }: PipelineWorkspaceProps) {
  const { t } = useLocale();
  const client = apiClient;
  // Pattern and identity references are host-owned.  An empty list is an
  // explicit unavailable state; simulation hosts must inject their fixtures.
  const patternItems = patterns;
  const identityItems = identities;
  const [topTab, setTopTab] = useState<TopTab>("pipeline");
  const [subTab, setSubTab] = useState<SubTab>("composition");
  const [patternId, setPatternId] = useState(patternItems[0]?.id ?? "");
  const [identityId, setIdentityId] = useState(identityItems[0]?.id ?? "");
  // A root Run can only select a new Identity Version.  Once a parent Run is
  // present, Keep becomes available and pins that parent identity; Change
  // keeps the selector editable for Stage 2/3 reruns.
  const [identityMode, setIdentityMode] = useState<PipelineIdentityMode>("change");
  const [compositionSourceKey, setCompositionSourceKey] = useState("");
  const [compositionMode, setCompositionMode] = useState<PipelineCompositionMode>("change");
  const [compositionWeight, setCompositionWeight] = useState(1);
  const [styleSourceKey, setStyleSourceKey] = useState("");
  const [styleMode, setStyleMode] = useState<PipelineStyleMode>("change");
  const [styleWeight, setStyleWeight] = useState(1);
  const [seed, setSeed] = useState(42);
  const [manualMode, setManualMode] = useState(false);
  const [pinComposition, setPinComposition] = useState(false);
  const [run, setRun] = useState<PipelineRun>();
  const [plan, setPlan] = useState<PipelinePlan>();
  const [history, setHistory] = useState<PipelineRun[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [rerunStage, setRerunStage] = useState<PipelineStageIndex>();
  const [invalidation, setInvalidation] = useState<PipelineInvalidationPreview>();
  // A late history response must never replace a Run that the user has just
  // created in this mounted workspace.  The ref covers the async gap between
  // listRuns() and the explicit Create action without adding a second state
  // channel or changing server-side Run semantics.
  const latestUserStartIdRef = useRef<string>();

  const selectedPattern = patternItems.find((item) => item.id === patternId) ?? patternItems[0];
  const selectedIdentity = identityItems.find((item) => item.id === identityId) ?? identityItems[0];
  const parentIdentityId = run?.identityBinding?.identityVersionId ?? run?.identityRef.refId;
  const identitySelectorValue = identityMode === "keep" && parentIdentityId ? parentIdentityId : identityId;
  const canonicalCompositionSources = useMemo(() => canonicalSourceRows(compositionSources), [compositionSources]);
  const canonicalStyleSources = useMemo(() => canonicalSourceRows(styleSources ?? compositionSources), [compositionSources, styleSources]);
  const selectedCompositionSource = canonicalCompositionSources.find(
    (item) => `${item.sourceType}:${item.id}` === compositionSourceKey,
  );
  const selectedStyleSource = canonicalStyleSources.find((item) => `${item.sourceType}:${item.id}` === styleSourceKey);
  const resolvedStyleBinding = run?.styleBinding ?? plan?.styleBinding ?? null;
  const resolvedIdentityBinding = run?.identityBinding ?? null;

  function identitySourceForRun(mode: PipelineIdentityMode = identityMode, sourceIdOverride?: string): PipelineIdentitySourceInput {
    const sourceId = mode === "keep" ? parentIdentityId : sourceIdOverride ?? identityId;
    if (!sourceId || !/^idv_[A-Za-z0-9_-]{8,160}$/.test(sourceId)) {
      throw new StudioApiError(422, "request_error", t("pipeline.identitySourceRequired", "A verified Identity Version is required."));
    }
    return { sourceType: "identity_version", sourceId, mode };
  }

  useEffect(() => {
    if (!client) return;
    let active = true;
    const restorePlans = async () => {
      try {
        const page = await client.listPlans();
        if (!active) return;
        const chosen = pipelineId ? page.items.find((item) => item.pipelineId === pipelineId) ?? await client.getPlan(pipelineId) : page.items[0];
        if (active && chosen) setPlan(chosen);
      } catch (cause) {
        if (active) setError(cause instanceof StudioApiError ? t("pipeline.planUnavailable", "Pipeline plans are temporarily unavailable.") : t("pipeline.planRestoreFailed", "Pipeline plan history could not be restored."));
      }
    };
    const restoreRuns = async () => {
      try {
        const page = await client.listRuns();
        if (!active) return;
        setHistory((current) => {
          const latestUserStartId = latestUserStartIdRef.current;
          if (!latestUserStartId) return page.items;
          const incoming = page.items.filter((item) => item.pipelineRunId !== latestUserStartId);
          const currentUserStart = current.find((item) => item.pipelineRunId === latestUserStartId);
          return currentUserStart ? [currentUserStart, ...incoming] : incoming;
        });
        if (page.items[0]) publish(page.items[0], "restore");
      } catch {
        if (active) setError((current) => current ?? t("pipeline.runHistoryFailed", "Pipeline run history could not be restored."));
      }
    };
    void restorePlans();
    void restoreRuns();
    return () => { active = false; };
  // publish intentionally represents current component callbacks only; durable
  // hydration reruns when the API client or explicit plan selection changes.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, pipelineId, t]);

  function publish(next: PipelineRun | undefined, origin: PipelineRunChangeOrigin = "update") {
    if (next && origin === "user-start") latestUserStartIdRef.current = next.pipelineRunId;
    // Restore callbacks can arrive after the user has already created a
    // different Run.  Ignore only that stale restore; explicit history opens
    // and same-Run updates remain available through their existing paths.
    if (next && origin === "restore" && latestUserStartIdRef.current && latestUserStartIdRef.current !== next.pipelineRunId) return;
    setRun(next);
    if (next) setHistory((items) => [next, ...items.filter((item) => item.pipelineRunId !== next.pipelineRunId)]);
    onRunChange?.(next, { origin });
  }

  async function withBusy(action: () => Promise<void>) {
    setBusy(true);
    setError(undefined);
    try {
      await action();
    } catch (cause) {
      if (cause instanceof StudioApiError) {
        const safeMessage = cause.code === "unauthorized" ? t("pipeline.signIn", "Sign in to continue.") : cause.code === "forbidden" ? t("pipeline.forbidden", "This operation is not allowed in the current scope.") : cause.code === "not_found" ? t("pipeline.notFound", "The requested pipeline receipt is no longer available.") : cause.code === "conflict" ? t("pipeline.conflict", "The run changed elsewhere. Reload before retrying.") : t("pipeline.requestFailed", "Pipeline request failed. Retry or inspect the run receipt.");
        setError(safeMessage);
      } else {
        setError(t("pipeline.operationFailed", "Pipeline operation failed. Retry or inspect the run receipt."));
      }
    } finally {
      setBusy(false);
    }
  }

  async function createRun(requestedIdentityMode?: PipelineIdentityMode, requestedIdentityId?: string) {
    if (!client || !selectedPattern || !selectedIdentity) {
      setError(t("pipeline.clientRequired", "A pipeline API client and both Pattern and Character Identity are required."));
      return;
    }
    await withBusy(async () => {
      let currentPlan = plan;
      if (!currentPlan) {
        const contracts = stageContracts;
        if (!contracts) throw new StudioApiError(422, "request_error", t("pipeline.serverPlanRequired", "A server-issued Pipeline plan is required."));
        const compositionSource = selectedCompositionSource ? {
          sourceType: selectedCompositionSource.sourceType,
          sourceId: selectedCompositionSource.id,
          weight: compositionWeight,
          mode: compositionMode,
        } : undefined;
        const styleSource: PipelineStyleSourceInput | undefined = selectedStyleSource ? {
          sourceType: selectedStyleSource.sourceType,
          sourceId: selectedStyleSource.id,
          weight: styleWeight,
          mode: styleMode,
        } : undefined;
        const reuseToken = compositionSource || styleSource
          ? compositionOperationToken(
              [
                selectedPattern.id,
                selectedPattern.checksum ?? "",
                compositionSource ? `composition:${compositionSource.sourceType}:${compositionSource.sourceId}:${compositionSource.weight}:${compositionSource.mode}` : "composition:none",
                styleSource ? `style:${styleSource.sourceType}:${styleSource.sourceId}:${styleSource.weight}:${styleSource.mode}` : "style:none",
              ].join(":"),
            )
          : undefined;
        currentPlan = await client.createPlan({
          patternRef: ref("pattern", selectedPattern),
          ...(compositionSource ? { compositionSource } : {}),
          ...(styleSource ? { styleSource } : {}),
          stageContracts: contracts,
          name: "Three-stage Generation Pipeline",
          idempotencyKey: reuseToken
            ? `pipeline-ui-plan-${compositionSource && styleSource ? "reuse" : compositionSource ? "composition" : "style"}-${reuseToken}`
            : `pipeline-ui-plan-${selectedPattern.id}-${selectedPattern.checksum}`,
        });
        setPlan(currentPlan);
      }
      // A root Run is always a new identity selection.  The Keep option is
      // reserved for child/rerun lineage and must not leak from the selector
      // into this root create action.
      const identitySource = identitySourceForRun(requestedIdentityMode ?? identityMode, requestedIdentityId);
      const input: PipelineCreateRunInput = {
        pipelineId: currentPlan.pipelineId,
        identitySource,
        ...(renderProfileId ? { renderProfileId } : {}),
        idempotencyKey: `pipeline-ui-run-${currentPlan.planChecksum}-${identitySource.sourceId}-${identitySource.mode}-${seed}`,
        seed,
        settings: { manual_mode: manualMode },
        pinIntermediate: pinComposition ? [1] : [],
        execute: true,
      };
      const created = await client.createRun(input);
      publish(created, "user-start");
      setNotice(manualMode ? t("pipeline.manualApplied", "Manual operation applied; no LLM was used.") : t("pipeline.runCreated", "Three-stage pipeline run created."));
    });
  }

  function createNewIdentityRun() {
    const nextIdentity = identityItems.find((item) => item.id !== parentIdentityId)?.id ?? identityId;
    // Make the intent visible in the inspector as well as in the request.  A
    // state update is not awaited here; the explicit ID argument keeps the
    // request deterministic during the same event turn.
    setIdentityMode("change");
    setIdentityId(nextIdentity);
    void createRun("change", nextIdentity);
  }

  async function cancelRun() {
    if (!client || !run) return;
    await withBusy(async () => { publish(await client.cancelRun(run.pipelineRunId)); setNotice(t("pipeline.cancelRequested", "Cancellation requested for this run.")); });
  }

  async function retryRun() {
    if (!client || !run) return;
    await withBusy(async () => { publish(await client.retryRun(run.pipelineRunId), "retry"); setNotice(t("pipeline.retrySubmitted", "Run retry submitted with the same immutable inputs.")); });
  }

  async function reloadRun() {
    if (!client || !run) return;
    await withBusy(async () => { publish(await client.getRun(run.pipelineRunId)); setNotice(t("pipeline.reloaded", "Run state reloaded from the shared backend.")); });
  }

  async function confirmRerun() {
    if (!client || !run || !rerunStage) return;
    await withBusy(async () => {
      // A Stage-3-only rerun is polish/repair work; identity replacement is
      // defined at Stage 2, so force the parent binding for this boundary.
      const identityModeForRerun = rerunStage === 3 ? "keep" : identityMode;
      const identitySource = identitySourceForRun(identityModeForRerun);
      const next = await client.rerunFromStage({ pipelineRunId: run.pipelineRunId, stageIndex: rerunStage, identitySource, seed, settings: { manual_mode: manualMode }, pinIntermediate: pinComposition ? [1] : [], expectedStageChecksums: Object.fromEntries(run.stageRuns.flatMap((stage) => stage.outputRefs[0] ? [[String(stage.stageIndex), stage.outputRefs[0].checksum]] : [])), idempotencyKey: `pipeline-ui-rerun-${run.pipelineRunId}-${rerunStage}-${identitySource.sourceId}-${identitySource.mode}-${seed}` });
      // Rerun-from-stage allocates a new child Run identity. It is an
      // explicit user-started processing action; retry keeps the existing
      // identity but is also an explicit boundary that may re-arm it.
      publish(next, "user-start");
      setRerunStage(undefined);
      setNotice(t("pipeline.rerunNotice", `Stage ${rerunStage} and downstream stages were re-run; upstream receipts remain pinned.`).replace("{stage}", String(rerunStage)));
    });
  }

  async function previewInvalidation() {
    if (!client || !run) return;
    await withBusy(async () => setInvalidation(await client.previewInvalidation({ pipelineRunId: run.pipelineRunId, fromStage: 2, reason: "identity" })));
  }

  async function confirmInvalidation() {
    if (!client || !invalidation || !run) return;
    await withBusy(async () => {
      const receipt = await client.invalidateDownstream({ pipelineRunId: invalidation.pipelineRunId, fromStage: invalidation.fromStage, reason: invalidation.reason, expectedRunChecksum: run.requestChecksum });
      const refreshed = await client.getRun(invalidation.pipelineRunId);
      publish(refreshed);
      setInvalidation(undefined);
      setNotice(t("pipeline.invalidationRecorded", `${receipt.affectedStageRunIds.length} downstream stage(s) invalidation recorded.`).replace("{count}", String(receipt.affectedStageRunIds.length)));
    });
  }

  const topTabs: Array<[TopTab, string, string]> = [["pipeline", t("pipeline.tabPipeline", "Pipeline"), "Pipeline"], ["library", t("pipeline.tabLibrary", "Library"), "Library"], ["runs", t("pipeline.tabRuns", "Runs"), "Runs"]];
  const subTabs: Array<[SubTab, string, string]> = [["composition", t("pipeline.tabComposition", "Composition"), "Composition"], ["identity", t("pipeline.tabIdentity", "Identity"), "Identity"], ["polish", t("pipeline.tabPolish", "Polish / Repair"), "Polish / Repair"]];

  return (
    <section aria-label="Generation Studio pipeline workspace" data-testid="pipeline-workspace" data-layout="desktop-split-mobile-sheet" style={{ display: "flex", flexDirection: "column", gap: 12, color: "var(--text)", fontFamily: "Inter, system-ui, sans-serif" }}>
      <header style={{ ...dense, padding: "12px 16px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <div><div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: ".12em", color: "var(--muted)" }}>Generation Studio</div><h2 style={{ margin: "2px 0 0", fontSize: 21 }}>{t("pipeline.title", "Three-stage Pipeline")}</h2></div>
        <div role="tablist" aria-label="Pipeline top-level views" style={{ display: "flex", gap: 4 }}>
          {topTabs.map(([key, label, ariaLabel]) => <button key={key} type="button" role="tab" aria-label={ariaLabel} aria-selected={topTab === key} onClick={() => setTopTab(key)} style={{ ...button, background: topTab === key ? "var(--accent-strong)" : "var(--surface-muted)", color: topTab === key ? "var(--panel)" : "var(--text)" }}>{label}</button>)}
        </div>
      </header>

      {error && <div role="alert" style={{ ...dense, padding: "9px 12px", borderColor: "color-mix(in srgb, var(--danger) 35%, var(--line))", background: "color-mix(in srgb, var(--danger) 9%, var(--panel))", color: "var(--danger)" }}>{error}</div>}
      {notice && <div role="status" style={{ ...dense, padding: "9px 12px", background: "color-mix(in srgb, var(--success) 10%, var(--panel))", borderColor: "var(--success)", color: "var(--success)" }}>{notice}</div>}

      {topTab === "library" && <LibraryPane patterns={patternItems} identities={identityItems} selectedPattern={patternId} selectedIdentity={identityId} onPattern={setPatternId} onIdentity={setIdentityId} />}
      {topTab === "runs" && <RunHistory runs={history} onOpen={(item) => publish(item)} />}
      {topTab === "pipeline" && <>
        <div role="tablist" aria-label="Pipeline stage tabs" style={{ display: "flex", gap: 6, overflowX: "auto", paddingBottom: 2 }}>
          {subTabs.map(([key, label, ariaLabel]) => <button key={key} type="button" role="tab" aria-label={ariaLabel} aria-selected={subTab === key} onClick={() => setSubTab(key)} style={{ ...button, background: subTab === key ? "color-mix(in srgb, var(--accent) 18%, var(--panel))" : "var(--panel)", color: subTab === key ? "var(--accent-strong)" : "var(--text)" }}>{label}</button>)}
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.35fr) minmax(260px, .65fr)", gap: 12, alignItems: "start" }}>
          <main aria-label="Three stage cards" style={{ display: "grid", gap: 10 }}>
            {run ? run.stageRuns.map((stage) => <StageCard key={stage.stageRunId} stage={stage} onRerun={() => setRerunStage(stage.stageIndex)} focused={stage.stageIndex === (subTab === "composition" ? 1 : subTab === "identity" ? 2 : 3)} />) : <div style={{ ...dense, padding: 20, borderStyle: "dashed", color: "var(--muted)" }}><strong>{t("pipeline.readyForRun", "Ready for a run.")}</strong><div style={{ marginTop: 6 }}>{t("pipeline.selectContext", "Select a Pattern and Character Identity in the Inspector, then create a manual or assisted run.")}</div></div>}
          </main>
          <aside aria-label="Pipeline inspector" data-testid="pipeline-inspector" style={{ ...dense, padding: 14, display: "grid", gap: 12, position: "sticky", top: 12 }}>
            <div><strong>{t("pipeline.inspector", "Inspector")}</strong> <InlineHelp label={t("pipeline.inspector", "Inspector")}>{t("pipeline.sharedLineage", "Shared backend · Run / Asset / Prompt lineage")}</InlineHelp></div>
            <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>{t("pipeline.pattern", "Pattern")}
              <select aria-label="Pipeline pattern" value={patternId} onChange={(event) => setPatternId(event.target.value)} style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }}>{patternItems.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select>
            </label>
            <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
              {t("pipeline.compositionSource", "Composition source")}
              <select
                aria-label="Composition source"
                value={compositionSourceKey}
                onChange={(event) => {
                  setCompositionSourceKey(event.target.value);
                  setPlan(undefined);
                }}
                style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }}
              >
                <option value="">{t("pipeline.generatedComposition", "Generate composition from Pattern")}</option>
                {canonicalCompositionSources.map((item) => <option key={`${item.sourceType}:${item.id}`} value={`${item.sourceType}:${item.id}`}>{item.label}</option>)}
              </select>
            </label>
            {selectedCompositionSource && <>
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
                {t("pipeline.compositionMode", "Composition mode")}
                <select aria-label="Composition mode" value={compositionMode} onChange={(event) => { setCompositionMode(event.target.value as PipelineCompositionMode); setPlan(undefined); }} style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }}>
                  <option value="keep">{t("pipeline.keepComposition", "Keep existing composition")}</option>
                  <option value="change">{t("pipeline.changeComposition", "Use as composition source")}</option>
                </select>
              </label>
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
                {t("pipeline.compositionWeight", "Composition weight")}
                <input aria-label="Composition weight" type="range" min="0.1" max="1" step="0.1" value={compositionWeight} onChange={(event) => { setCompositionWeight(Number(event.target.value)); setPlan(undefined); }} />
              </label>
              <div style={{ fontSize: 11, color: "var(--muted)", lineHeight: 1.45 }}>{compositionMode === "keep" ? t("pipeline.keepCompositionHelp", "Stage 1 is kept and no replacement composition is generated.") : t("pipeline.changeCompositionHelp", "The selected source is pinned into the new composition lineage.")}</div>
            </>}
            <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
              {t("pipeline.styleSource", "Style source")}
              <select
                aria-label="Style source"
                value={styleSourceKey}
                onChange={(event) => {
                  setStyleSourceKey(event.target.value);
                  setPlan(undefined);
                }}
                style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }}
              >
                <option value="">{t("pipeline.generatedStyle", "Generate style from Pattern")}</option>
                {canonicalStyleSources.map((item) => <option key={`style-${item.sourceType}:${item.id}`} value={`${item.sourceType}:${item.id}`}>{item.label}</option>)}
              </select>
            </label>
            {selectedStyleSource && <>
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
                {t("pipeline.styleMode", "Style mode")}
                <select aria-label="Style mode" value={styleMode} onChange={(event) => { setStyleMode(event.target.value as PipelineStyleMode); setPlan(undefined); }} style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }}>
                  <option value="keep">{t("pipeline.keepStyle", "Keep style")}</option>
                  <option value="change">{t("pipeline.changeStyle", "Change style")}</option>
                </select>
              </label>
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
                {t("pipeline.styleWeight", "Style weight")} <output>{Math.round(styleWeight * 100)}%</output>
                <input aria-label="Style weight" type="range" min="0.1" max="1" step="0.1" value={styleWeight} onChange={(event) => { setStyleWeight(Number(event.target.value)); setPlan(undefined); }} />
              </label>
              <div style={{ fontSize: 11, color: "var(--muted)", lineHeight: 1.45 }}>{styleMode === "keep" ? t("pipeline.keepStyleHelp", "Keep uses the selected style binding without replacing the composition.") : t("pipeline.changeStyleHelp", "Change passes the selected style source to the downstream stages.")}</div>
            </>}
            {resolvedStyleBinding && <section aria-label="Resolved style binding" data-testid="pipeline-style-binding" style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 10, display: "grid", gap: 5, fontSize: 12 }}>
              <strong>{t("pipeline.resolvedStyleBinding", "Resolved style binding")}</strong>
              <div data-style-source-id={resolvedStyleBinding.styleSourceId}><span>{t("pipeline.styleSource", "Style source")}</span> · {styleBindingSourceLabel(resolvedStyleBinding, canonicalStyleSources, t)} <small style={{ color: "var(--muted)" }}>({sourceTypeLabel(resolvedStyleBinding.styleSourceType, t)})</small></div>
              <div>{t("pipeline.styleMode", "Style mode")} · {styleModeLabel(resolvedStyleBinding.styleMode, t)}</div>
              <div>{t("pipeline.styleWeight", "Style weight")} · {Math.round(resolvedStyleBinding.styleWeight * 100)}%</div>
              <div>{t("pipeline.pinnedStyleChecksum", "Pinned style checksum")} · <code data-style-source-checksum={resolvedStyleBinding.styleSourceChecksum} style={{ wordBreak: "break-all" }}>{resolvedStyleBinding.styleSourceChecksum}</code></div>
              {resolvedStyleBinding.styleAssetChecksum && <div>{t("pipeline.styleAssetChecksum", "Backing Asset checksum")} · <code style={{ wordBreak: "break-all" }}>{resolvedStyleBinding.styleAssetChecksum}</code></div>}
            </section>}
            <div style={{ display: "grid", gap: 8, borderTop: "1px solid var(--line-soft)", paddingTop: 10 }}>
              <div style={{ fontSize: 12, fontWeight: 700 }}>{t("pipeline.characterIdentity", "Character Identity")}</div>
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
                {t("pipeline.identityMode", "Identity mode")}
                <select
                  aria-label="Pipeline identity mode"
                  value={identityMode}
                  onChange={(event) => {
                    const nextMode = event.target.value as PipelineIdentityMode;
                    if (nextMode === "keep" && !run) return;
                    setIdentityMode(nextMode);
                    if (nextMode === "keep" && parentIdentityId) setIdentityId(parentIdentityId);
                  }}
                  style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }}
                >
                  <option value="change">{t("pipeline.changeIdentity", "Change Identity Version")}</option>
                  <option value="keep" disabled={!run}>{t("pipeline.keepIdentity", "Keep parent Identity Version")}</option>
                </select>
              </label>
              <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>
                {t("pipeline.identityVersion", "Identity Version")}
                <select
                  aria-label="Pipeline character identity"
                  value={identitySelectorValue}
                  onChange={(event) => setIdentityId(event.target.value)}
                  disabled={identityMode === "keep"}
                  style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)", opacity: identityMode === "keep" ? .7 : 1 }}
                >
                  {identityMode === "keep" && parentIdentityId && !identityItems.some((item) => item.id === parentIdentityId) && <option value={parentIdentityId}>{t("pipeline.parentIdentity", "Parent Identity Version")}</option>}
                  {identityItems.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                </select>
              </label>
              <div style={{ fontSize: 11, color: "var(--muted)", lineHeight: 1.45 }}>
                {identityMode === "keep"
                  ? t("pipeline.keepIdentityHelp", "The parent Identity Version is fixed for this child or rerun.")
                  : t("pipeline.changeIdentityHelp", "Select a published Identity Version; the server resolves its checksum and backing Assets.")}
              </div>
            </div>
            {resolvedIdentityBinding && <IdentityBindingPanel binding={resolvedIdentityBinding} identities={identityItems} t={t} />}
            <IdentityChangePreview mode={identityMode} t={t} />
            <label style={{ display: "grid", gap: 4, fontSize: 12, fontWeight: 700 }}>{t("pipeline.seed", "Seed")}
              <input aria-label="Pipeline seed" type="number" value={seed} onChange={(event) => setSeed(Number(event.target.value))} style={{ padding: 8, borderRadius: 7, border: "1px solid var(--line)" }} />
            </label>
            <label style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12 }}><input aria-label="Manual operation (no LLM)" type="checkbox" checked={manualMode} onChange={(event) => setManualMode(event.target.checked)} /> {t("pipeline.manualOperation", "Manual operation (no LLM)")}</label>
            <label style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12 }}><input aria-label="Pin composition intermediate for reuse" type="checkbox" checked={pinComposition} onChange={(event) => setPinComposition(event.target.checked)} /> {t("pipeline.pinIntermediate", "Pin composition intermediate for reuse")}</label>
            <div style={{ display: "grid", gap: 7 }}>
              <button type="button" aria-label={manualMode ? "Run manually" : "Create 3-stage run"} data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" onClick={() => void createRun()} disabled={busy || !client || !selectedPattern || !selectedIdentity} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)", opacity: busy ? .65 : 1 }}>{busy ? t("pipeline.working", "Working…") : manualMode ? t("pipeline.runManually", "Run manually") : t("pipeline.createRun", "Create 3-stage run")}</button>
              {(!selectedPattern || !selectedIdentity) && <p role="status" style={{ margin: 0, color: "var(--muted)", fontSize: 12 }}>{t("pipeline.contextUnavailable", "A verified Pattern and Character Identity are required before creating a Run.")}</p>}
              {run && <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}><button type="button" aria-label="Reload" onClick={() => void reloadRun()} disabled={busy} style={button}>{t("pipeline.reload", "Reload")}</button><button type="button" aria-label="Preview invalidation" onClick={() => void previewInvalidation()} disabled={busy || run.status === "cancelled"} style={button}>{t("pipeline.previewInvalidation", "Preview invalidation")}</button></div>}
              {run && (run.status === "queued" || run.status === "running") && <button type="button" aria-label="Cancel run" onClick={() => void cancelRun()} disabled={busy} style={{ ...button, color: "var(--danger)" }}>{t("pipeline.cancelRun", "Cancel run")}</button>}
              {run && (run.status === "failed" || run.status === "cancelled" || run.status === "quarantined") && <button type="button" aria-label="Retry run" onClick={() => void retryRun()} disabled={busy} style={button}>{t("pipeline.retryRun", "Retry run")}</button>}
            </div>
            {run && <div style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 10, display: "grid", gap: 5, fontSize: 12 }}><div><strong>{t("pipeline.currentReceipt", "Current run receipt")}</strong></div><div>{t("pipeline.status", "Status")} <span style={{ color: statusTone(run.status), fontWeight: 700 }}>{humanStatus(run.status, t)}</span></div><div>{t("pipeline.characterIdentity", "Identity")} <span>{selectedIdentity?.label ?? t("pipeline.selectedCharacter", "Selected character")}</span></div><div>{t("pipeline.finalChecksum", "Final checksum")} <code>{shortChecksum(run.finalOutputRef?.checksum)}</code></div></div>}
              {run && identityItems.length > 1 && <button type="button" aria-label="Render same composition / new identity" onClick={createNewIdentityRun} disabled={busy} style={{ ...button, background: "color-mix(in srgb, var(--accent) 10%, var(--panel))", color: "var(--accent-strong)" }}>{t("pipeline.sameComposition", "Render same composition / new identity")}</button>}
          </aside>
        </div>
      </>}

      {rerunStage && <div role="dialog" aria-modal="true" aria-label="Partial rerun confirmation" style={{ position: "fixed", inset: 0, background: "rgba(15,23,42,.35)", display: "grid", placeItems: "center", padding: 16, zIndex: 20 }}><div style={{ ...dense, maxWidth: 440, width: "100%", padding: 18 }}><h3 style={{ marginTop: 0 }}>{t("pipeline.rerunTitle", `Rerun from stage ${rerunStage}`).replace("{stage}", String(rerunStage))}</h3><p style={{ fontSize: 13 }}>{t("pipeline.rerunCopy", `Upstream receipts remain immutable. Stage ${rerunStage} and downstream stages will be invalidated and re-submitted.`).replace("{stage}", String(rerunStage))}</p><div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}><button type="button" aria-label="Keep run" onClick={() => setRerunStage(undefined)} style={button}>{t("pipeline.keepRun", "Keep run")}</button><button type="button" aria-label="Confirm rerun" onClick={() => void confirmRerun()} disabled={busy} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)" }}>{t("pipeline.confirmRerun", "Confirm rerun")}</button></div></div></div>}
      {invalidation && <div role="dialog" aria-modal="true" aria-label="Downstream invalidation confirmation" style={{ position: "fixed", inset: 0, background: "rgba(15,23,42,.35)", display: "grid", placeItems: "center", padding: 16, zIndex: 20 }}><div style={{ ...dense, maxWidth: 440, width: "100%", padding: 18 }}><h3 style={{ marginTop: 0 }}>{t("pipeline.invalidationTitle", "Downstream invalidation preview")}</h3><p style={{ fontSize: 13 }}>{t("pipeline.invalidationCopy", `Identity changes affect stages ${invalidation.fromStage}–3. ${invalidation.affectedStageRunIds.length} receipt(s) will be re-queued; composition remains intact.`).replace("{from}", String(invalidation.fromStage)).replace("{count}", String(invalidation.affectedStageRunIds.length))}</p><code style={{ fontSize: 11 }}>{invalidation.reason}</code><div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 14 }}><button type="button" aria-label="Cancel" onClick={() => setInvalidation(undefined)} style={button}>{t("pipeline.cancel", "Cancel")}</button><button type="button" aria-label="Confirm invalidation" onClick={() => void confirmInvalidation()} disabled={busy} style={{ ...button, background: "var(--danger)", color: "var(--panel)" }}>{t("pipeline.confirmInvalidation", "Confirm invalidation")}</button></div></div></div>}
    </section>
  );
}

function StageCard({ stage, onRerun, focused }: { stage: PipelineRun["stageRuns"][number]; onRerun: () => void; focused: boolean }) {
  const { t } = useLocale();
  return <article aria-label={`Stage ${stage.stageIndex}: ${stageLabel(stage.stageIndex, t)}`} data-testid={`pipeline-stage-${stage.stageIndex}`} style={{ ...dense, padding: 14, borderColor: focused ? "var(--accent)" : "var(--line)", boxShadow: focused ? "0 0 0 2px color-mix(in srgb, var(--accent) 18%, var(--panel))" : undefined }}>
    <div style={{ display: "flex", justifyContent: "space-between", gap: 10, alignItems: "start" }}><div><div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: ".08em", color: "var(--muted)" }}>{t("pipeline.stage", "Stage {stage}").replace("{stage}", String(stage.stageIndex))}</div><h3 style={{ margin: "3px 0", fontSize: 16 }}>{stageLabel(stage.stageIndex, t)} <InlineHelp label={stageLabel(stage.stageIndex, t)}>{t("pipeline.serverContract", "This stage is governed by the server-owned workflow contract.")}</InlineHelp></h3><div style={{ fontSize: 12, color: "var(--muted)" }}>{stage.contract.adapter}</div></div><span style={{ borderRadius: 20, background: `color-mix(in srgb, ${statusTone(stage.status)} 12%, var(--panel))`, color: statusTone(stage.status), padding: "4px 8px", fontSize: 11, fontWeight: 800 }}>{humanStatus(stage.status, t)}</span></div>
    <div style={{ height: 6, background: "var(--line-soft)", borderRadius: 9, overflow: "hidden", margin: "12px 0 8px" }}><div style={{ width: `${Math.max(0, Math.min(100, stage.progress))}%`, height: "100%", background: statusTone(stage.status), transition: "width .2s" }} /></div>
    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--muted)" }}><span>{stage.progress}% · attempt {stage.attempt}</span><span>{stage.pinnedIntermediate ? t("pipeline.pinned", "Pinned") : stage.skipped ? t("pipeline.optionalSkip", "Optional skip") : t("pipeline.ephemeral", "Ephemeral")}</span></div>
    <div style={{ display: "grid", gap: 5, marginTop: 10, fontSize: 12 }}><div><strong>{t("pipeline.inputs", "Inputs")}</strong> {stage.inputRefs.length ? stage.inputRefs.map((input, index) => <span key={"refId" in input ? `${input.refType}-${index}` : `${input.kind}-${index}`} style={{ marginLeft: 5 }}>{bindingLabel(input, t)}</span>) : <span style={{ color: "var(--dim)" }}>{t("pipeline.waitingUpstream", "waiting for upstream receipt")}</span>}</div><div><strong>{t("pipeline.output", "Output")}</strong> {stage.outputRefs[0] ? <code>{shortChecksum(stage.outputRefs[0].checksum)} · {stage.outputRefs[0].kind}</code> : <span style={{ color: "var(--dim)" }}>{t("pipeline.notPublished", "not published")}</span>}</div></div>
    <div style={{ display: "flex", gap: 6, marginTop: 12 }}><button type="button" aria-label="Rerun from here" onClick={onRerun} style={button}>{t("pipeline.rerunFromHere", "Rerun from here")}</button>{stage.pinnedIntermediate && <span style={{ color: "var(--success)", fontSize: 11, fontWeight: 700 }}>{t("pipeline.pinnedReuse", "Pinned for reuse")}</span>}</div>
  </article>;
}

function opaqueSummary(value: string): string {
  // Keep transport prefixes out of ordinary UI copy while retaining the full
  // server value in a data attribute/accessible label for inspection tooling.
  const withoutPrefix = value.replace(/^[a-z]+_/, "");
  return withoutPrefix.length > 14 ? `…${withoutPrefix.slice(-14)}` : withoutPrefix;
}

function IdentityBindingPanel({ binding, identities, t }: { binding: PipelineIdentityBinding; identities: readonly PipelineLibraryItem[]; t: Translator }) {
  const identity = identities.find((item) => item.id === binding.identityVersionId);
  return <section aria-label="Resolved identity binding" data-testid="pipeline-identity-binding" style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 10, display: "grid", gap: 5, fontSize: 12 }}>
    <strong>{t("pipeline.resolvedIdentityBinding", "Resolved Identity Version binding")}</strong>
    <div data-identity-version-id={binding.identityVersionId} data-identity-source-id={binding.identityVersionId} aria-label={`Identity Version ID ${binding.identityVersionId}`}><span>{t("pipeline.identityVersion", "Identity Version")}</span> · {identity?.label ?? opaqueSummary(binding.identityVersionId)}</div>
    <div>{t("pipeline.identityVersionChecksum", "Identity Version checksum")} · <code data-identity-version-checksum={binding.identityVersionChecksum} style={{ wordBreak: "break-all" }}>{binding.identityVersionChecksum}</code></div>
    <div>{t("pipeline.bindingChecksum", "Binding checksum")} · <code data-identity-binding-checksum={binding.bindingChecksum} style={{ wordBreak: "break-all" }}>{binding.bindingChecksum}</code></div>
    <div data-identity-ready={String(binding.ready)}>{t("pipeline.bindingReady", "Ready")} · <strong style={{ color: binding.ready ? "var(--success)" : "var(--danger)" }}>{binding.ready ? t("pipeline.ready", "Ready") : t("pipeline.notReady", "Not ready")}</strong></div>
    <div><strong>{t("pipeline.backingAssets", "Backing Assets")}</strong>{binding.backingAssets.length === 0 ? <span style={{ color: "var(--muted)", marginLeft: 5 }}>{t("pipeline.noBackingAssets", "None reported")}</span> : <ul style={{ margin: "4px 0 0", paddingLeft: 18, display: "grid", gap: 3 }}>{binding.backingAssets.map((asset) => <li key={`${asset.assetId}:${asset.checksum}`} data-identity-asset-id={asset.assetId} data-identity-backing-asset-id={asset.assetId} aria-label={`Backing Asset ID ${asset.assetId}`}><span>{opaqueSummary(asset.assetId)}</span> · <code data-identity-asset-checksum={asset.checksum} data-identity-backing-asset-checksum={asset.checksum} style={{ wordBreak: "break-all" }}>{asset.checksum}</code></li>)}</ul>}</div>
  </section>;
}

function IdentityChangePreview({ mode, t }: { mode: PipelineIdentityMode; t: Translator }) {
  return <section aria-label="Character change preview" data-testid="pipeline-identity-change-preview" style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 10, display: "grid", gap: 4, fontSize: 11, color: "var(--muted)", lineHeight: 1.45 }}>
    <strong style={{ color: "var(--text)" }}>{t("pipeline.identityChangePreview", "Character change preview")}</strong>
    <div>{t("pipeline.compositionPreserved", "Stage 1 · Composition remains preserved")}</div>
    {mode === "change" ? <div>{t("pipeline.identityChangeStages", "Stage 2 · Identity Replace → Stage 3 · Repair")}</div> : <div>{t("pipeline.identityKeepPreview", "Parent Identity Version remains fixed; no character change is requested.")}</div>}
  </section>;
}

function LibraryPane({ patterns, identities, selectedPattern, selectedIdentity, onPattern, onIdentity }: { patterns: readonly PipelineLibraryItem[]; identities: readonly PipelineLibraryItem[]; selectedPattern: string; selectedIdentity: string; onPattern: (id: string) => void; onIdentity: (id: string) => void }) {
  const { t } = useLocale();
  return <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}><section aria-label="Pattern library" style={{ ...dense, padding: 14 }}><h3 style={{ marginTop: 0 }}>{t("pipeline.patterns", "Patterns")}</h3>{patterns.map((item) => <button key={item.id} type="button" onClick={() => onPattern(item.id)} aria-pressed={item.id === selectedPattern} style={{ ...button, width: "100%", textAlign: "left", marginBottom: 6, background: item.id === selectedPattern ? "color-mix(in srgb, var(--accent) 12%, var(--panel))" : "var(--panel)" }}>{item.label}<small style={{ display: "block", color: "var(--muted)" }}>{shortChecksum(item.checksum)}</small></button>)}</section><section aria-label="Character identity library" style={{ ...dense, padding: 14 }}><h3 style={{ marginTop: 0 }}>{t("pipeline.identityPacks", "Character Identity Packs")}</h3>{identities.map((item) => <button key={item.id} type="button" onClick={() => onIdentity(item.id)} aria-pressed={item.id === selectedIdentity} style={{ ...button, width: "100%", textAlign: "left", marginBottom: 6, background: item.id === selectedIdentity ? "color-mix(in srgb, var(--accent) 12%, var(--panel))" : "var(--panel)" }}>{item.label}<small style={{ display: "block", color: "var(--muted)" }}>{shortChecksum(item.checksum)}</small></button>)}</section></div>;
}

function RunHistory({ runs, onOpen }: { runs: PipelineRun[]; onOpen: (run: PipelineRun) => void }) {
  const { t } = useLocale();
  return <section aria-label="Pipeline run history" style={{ ...dense, padding: 14 }}><h3 style={{ marginTop: 0 }}>{t("pipeline.runHistory", "Shared Run history")}</h3>{runs.length === 0 ? <p style={{ color: "var(--muted)" }}>{t("pipeline.noHistory", "No local history yet. Reloading the app keeps server-owned receipts safe; use the shared API to hydrate history.")}</p> : <div style={{ display: "grid", gap: 6 }}>{runs.map((run, index) => <button key={run.pipelineRunId} type="button" aria-label={`Run ${runs.length - index}`} onClick={() => onOpen(run)} style={{ ...button, textAlign: "left", display: "flex", justifyContent: "space-between" }}><span>{t("pipeline.runNumber", `Run ${runs.length - index}`).replace("{number}", String(runs.length - index))} · {new Date(run.createdAt).toLocaleString()}</span><strong style={{ color: statusTone(run.status) }}>{humanStatus(run.status, t)}</strong></button>)}</div>}</section>;
}

export default PipelineWorkspace;
