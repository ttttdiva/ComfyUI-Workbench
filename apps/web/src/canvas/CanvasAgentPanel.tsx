import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { ConversationView, type Conversation, type Message } from "@studio/agent-chat";
import "@studio/agent-chat/styles.css";
import type { CanvasAgentJob, CanvasAgentPlan, CanvasAgentProposalStatus, CanvasApiClient, CanvasNode } from "../api/canvasTypes";
import type { AssistantCapability, LLMApiClient } from "../api/llmTypes";
import { isHiddenCanvasField, scrubCanvasDisplayText } from "./semanticDisplay";

export interface CanvasAgentPanelProps {
  canvasId: string;
  revisionId?: string;
  revisionChecksum?: string;
  apiClient: CanvasApiClient;
  capabilityClient?: LLMApiClient;
  /** The selected semantic nodes are context only; the server remains the authority. */
  selectedNodeIds?: readonly string[];
  selectedNodes?: readonly CanvasNode[];
  onHydrated?: () => Promise<void> | void;
  onPlanChange?: (plan?: CanvasAgentPlan) => void;
  /** Explicit generation handoff. Applying a plan never invokes this callback. */
  onGenerate?: (selectedNodeIds: string[]) => Promise<void> | void;
  onOpenEdit?: (operation: "ai_edit" | "inpaint" | "variation" | "video_i2va", instruction: string) => void;
  onOpenRuns?: () => void;
  outputReview?: ReactNode;
}

function actionLabel(value: string): string {
  return value.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function valueLabel(value: unknown): string {
  if (value === undefined || value === null || value === "") return "—";
  if (typeof value === "string") return scrubCanvasDisplayText(value);
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return value.length ? `${value.length} item${value.length === 1 ? "" : "s"}` : "None";
  if (typeof value === "object") return `${Object.keys(value as Record<string, unknown>).length} semantic fields`;
  return String(value);
}

function semanticChanges(action: CanvasAgentPlan["actions"][number]): Array<{ field: string; before: unknown; after: unknown }> {
  const payload = action.payload && typeof action.payload === "object" ? action.payload : {};
  const changes = payload.changes && typeof payload.changes === "object" && !Array.isArray(payload.changes)
    ? payload.changes as Record<string, unknown>
    : payload;
  // Do not expose transport/lineage identifiers in the human diff. The
  // server-owned typed action is still shown by name and remains auditable.
  return Object.entries(changes)
    .filter(([field]) => !isHiddenCanvasField(field) && field !== "changes")
    .slice(0, 12)
    .map(([field, value]) => {
      const nested = value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
      return { field, before: nested?.before, after: nested?.after ?? (nested ? nested.value : value) };
    });
}

function proposalStatusLabel(status: CanvasAgentProposalStatus | null | undefined): string {
  if (!status) return "Not recorded";
  return status === "proposed" ? "Awaiting review" : status === "applying" ? "Applying" : status === "applied" ? "Applied" : "Discarded";
}

function lineageStatus(value: string | null | undefined, present: string): string {
  // Durable IDs remain transport/audit data.  The production Canvas surface
  // exposes only whether the server recorded or pinned that lineage so an
  // opaque proposal/session/revision token cannot leak into the DOM.
  return value ? present : "Not recorded";
}

const pendingAgentJobStatuses: CanvasAgentJob["status"][] = ["queued", "running", "recovering"];
const terminalAgentJobStatuses: CanvasAgentJob["status"][] = ["succeeded", "failed", "cancelled", "stale"];
const initialAgentPollDelayMs = 250;
const maxAgentPollDelayMs = 1500;

function isPendingAgentJob(status: CanvasAgentJob["status"]): boolean {
  return pendingAgentJobStatuses.includes(status);
}

function isTerminalAgentJob(status: CanvasAgentJob["status"]): boolean {
  return terminalAgentJobStatuses.includes(status);
}

function agentJobFailureMessage(job: CanvasAgentJob): string {
  if (job.status === "cancelled") return "The Canvas agent request was cancelled. No plan is available to review.";
  if (job.status === "stale") return "The Canvas agent request became stale. Reload the Canvas and review it again.";
  return scrubCanvasDisplayText(job.message || "The Canvas agent could not prepare a typed plan.");
}

function materialSummary(value: string): string {
  return value.split("\n").map((line) => {
    const receipt = /^(.{1,160}): (vpc_[A-Za-z0-9_-]{8,160}) \/ (vpcr_[A-Za-z0-9_-]{8,160})$/.exec(line);
    return receipt ? `${scrubCanvasDisplayText(receipt[1])}: ${receipt[2]} / ${receipt[3]}` : scrubCanvasDisplayText(line);
  }).join("\n");
}

function waitForAgentPoll(delayMs: number): Promise<void> {
  return new Promise((resolve) => globalThis.setTimeout(resolve, delayMs));
}

export function CanvasAgentPanel({ canvasId, revisionId, revisionChecksum, apiClient, capabilityClient, selectedNodeIds = [], selectedNodes = [], onHydrated, onPlanChange, onGenerate, onOpenEdit, onOpenRuns, outputReview }: CanvasAgentPanelProps) {
  const normalizedSelection = useMemo(() => Array.from(new Set(selectedNodeIds
    .filter((entry): entry is string => typeof entry === "string")
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0 && !/[\\/]/.test(entry) && !/\.\./.test(entry))))
    .slice(0, 32), [selectedNodeIds]);
  const selectionKey = normalizedSelection.join("|");
  const [prompt, setPrompt] = useState("");
  const [job, setJob] = useState<CanvasAgentJob>();
  const [plan, setPlan] = useState<CanvasAgentPlan>();
  const [proposalState, setProposalState] = useState<CanvasAgentProposalStatus>();
  const [busy, setBusy] = useState(false);
  const [generationRequested, setGenerationRequested] = useState(false);
  const [refreshReady, setRefreshReady] = useState(false);
  const [error, setError] = useState<string>();
  const [conversation, setConversation] = useState<Conversation>();
  const [historyError, setHistoryError] = useState<string>();
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [retryPrompt, setRetryPrompt] = useState<string>();
  const [pendingMessage, setPendingMessage] = useState<Message>();
  const [models, setModels] = useState<AssistantCapability[]>([]);
  const [modelKey, setModelKey] = useState("");
  const [egressApproved, setEgressApproved] = useState(false);
  const [taggerLicenseAcknowledged, setTaggerLicenseAcknowledged] = useState(false);
  const [taggerLicensePanelOpen, setTaggerLicensePanelOpen] = useState(false);
  const selectedModel = models.find((row) => row.key === modelKey);
  const modelReady = !capabilityClient || Boolean(selectedModel && selectedModel.enabled && selectedModel.available !== false);
  const external = selectedModel?.requiresExternalEgress === true;
  const approvalReady = !external || (egressApproved && (!selectedModel?.supportsCostBudget || Boolean(selectedModel.defaultMaxCostMicros)));
  useEffect(() => {
    let active = true;
    if (capabilityClient) void capabilityClient.getAssistantCapabilities().then((rows) => {
      if (!active) return;
      const choices = rows.filter((row) => row.modelId && row.enabled && (row.providerKind === "remote_api" || row.providerKind === "local_openai" || row.verification === "fake"));
      setModels(choices);
      const preferred = choices.find((row) => row.default && row.available !== false) ?? choices.find((row) => row.available !== false);
      setModelKey(preferred?.key ?? "");
    }).catch(() => { if (active) setModels([]); });
    return () => { active = false; };
  }, [capabilityClient]);
  const jobRef = useRef<CanvasAgentJob>();
  const stopRequestedRef = useRef(false);
  const appliedRevisionKeyRef = useRef<string>();
  const attemptRef = useRef<{ text: string; context: string; key: string; epoch: number; stopped: boolean }>();
  jobRef.current = job;
  const previousContextRef = useRef<string>();
  const requestEpochRef = useRef(0);
  const revisionKey = `${revisionId ?? ""}:${revisionChecksum ?? ""}`;
  useEffect(() => {
    setEgressApproved(false);
    setTaggerLicenseAcknowledged(false);
  }, [canvasId, revisionKey, selectionKey]);
  const currentRevisionKeyRef = useRef(revisionKey);
  currentRevisionKeyRef.current = revisionKey;
  const generationRevisionKeyRef = useRef<string>();
  const onPlanChangeRef = useRef(onPlanChange);
  onPlanChangeRef.current = onPlanChange;

  // A new selection starts a new review context. Keep the current plan while
  // the semantic revision refreshes after Apply so the explicit Generate
  // handoff remains visible; a later selection cannot accidentally reuse it.
  useEffect(() => {
    const context = `${canvasId}:${selectionKey}`;
    if (previousContextRef.current === undefined) {
      previousContextRef.current = context;
      return;
    }
    if (previousContextRef.current === context) return;
    previousContextRef.current = context;
    // Invalidate any in-flight create/poll continuation before clearing the
    // review state.  The HTTP client intentionally has no raw AbortSignal;
    // the epoch keeps late responses from a prior semantic selection from
    // becoming the current Canvas proposal.
    requestEpochRef.current += 1;
    attemptRef.current = undefined;
    setJob(undefined);
    setPlan(undefined);
    setProposalState(undefined);
    setBusy(false);
    setSending(false); setStopping(false); setPendingMessage(undefined);
    setEgressApproved(false);
    setGenerationRequested(false);
    generationRevisionKeyRef.current = undefined;
    setRefreshReady(false);
    setError(undefined);
    onPlanChangeRef.current?.(undefined);
  }, [canvasId, selectionKey]);

  useEffect(() => () => { requestEpochRef.current += 1; }, []);

  // A Generate request is single-shot for the immutable revision it was
  // started against.  Rehydration may advance that revision while the
  // request is still in flight; wait until the request settles before
  // clearing the guard so a late duplicate click cannot race the worker.
  useEffect(() => {
    if (busy || generationRevisionKeyRef.current === undefined || generationRevisionKeyRef.current === revisionKey) return;
    generationRevisionKeyRef.current = undefined;
    setGenerationRequested(false);
  }, [busy, revisionKey]);

  const isCurrentRequest = (epoch: number): boolean => requestEpochRef.current === epoch;

  const reloadConversation = async () => {
    if (!apiClient.getConversation) return;
    const epoch = requestEpochRef.current;
    const next = await apiClient.getConversation(canvasId);
    if (!isCurrentRequest(epoch)) return;
    setConversation(next); setHistoryError(undefined);
  };

  const reconnect = async () => {
    if (busy || !apiClient.getConversation) return;
    const epoch = ++requestEpochRef.current;
    setBusy(true); setHistoryError(undefined);
    try {
      const next = await apiClient.getConversation(canvasId);
      if (!isCurrentRequest(epoch)) return;
      setConversation(next);
      const last = [...next.messages].reverse().find((message) => message.role === "assistant" && message.run)?.run;
      if (last && apiClient.getAgentJob) {
        const restored = await apiClient.getAgentJob(canvasId, last.id);
        if (isCurrentRequest(epoch)) await followSavedJob(restored, epoch);
      }
    } catch {
      if (isCurrentRequest(epoch)) setHistoryError("Conversation tracking was interrupted. Reconnect to try again.");
    } finally {
      if (isCurrentRequest(epoch)) { setBusy(false); setSending(false); setStopping(false); }
    }
  };

  // 会話はCanvas lifetime、選択はturn単位。選択変更で履歴を捨てない。
  useEffect(() => {
    let active = true;
    const hydrationEpoch = requestEpochRef.current;
    setConversation(undefined); setHistoryError(undefined); setPendingMessage(undefined);
    if (apiClient.getConversation) void apiClient.getConversation(canvasId).then(async (next) => {
      if (!active || !isCurrentRequest(hydrationEpoch)) return;
      setConversation(next);
      const last = [...next.messages].reverse().find((message) => message.role === "assistant" && message.run)?.run;
      if (!last || !apiClient.getAgentJob) return;
      const restored = await apiClient.getAgentJob(canvasId, last.id);
      if (!active || !isCurrentRequest(hydrationEpoch) || previousContextRef.current !== `${canvasId}:${selectionKey}`) return;
      await followSavedJob(restored, hydrationEpoch);
    }).catch(() => { if (active && isCurrentRequest(hydrationEpoch)) setHistoryError("Conversation history could not be loaded. Reconnect to try again."); });
    return () => { active = false; };
    // 選択変更では読み直しを開始せず、既存turnを継続する。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canvasId, apiClient]);

  useEffect(() => {
    void reloadConversation().catch(() => setHistoryError("Conversation results could not refresh. Reconnect to retry."));
    // Run成果物が既存Canvasのreconcileで現れた時に同じ履歴投影を更新する。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canvasId, revisionKey]);

  const restorePlan = (restored: CanvasAgentJob) => {
    if (restored.status === "failed" || restored.status === "cancelled" || restored.status === "stale") {
      setJob(restored); setRetryPrompt(restored.prompt);
      setError(restored.status === "cancelled" ? "Request stopped." : "The saved request could not complete. Retry this instruction when ready.");
      return;
    }
    const next = restored.plan;
    const targets = next?.actions.map((action) => action.nodeId).filter(Boolean) ?? [];
    if (!next || targets.length !== normalizedSelection.length || !targets.every((id) => normalizedSelection.includes(id!))) return;
    if (restored.proposalStatus === "proposed" && (next.baseRevisionId !== revisionId || next.baseRevisionChecksum !== revisionChecksum)) return;
    setJob(restored); setPlan(next); setProposalState(restored.proposalStatus ?? "proposed");
    // 適用receiptを持たない再接続はGenerateを解除しない。履歴の再表示で
    // 後続revisionを過去の提案へ結び付けない。
    if (restored.proposalStatus === "applied") { setRefreshReady(false); appliedRevisionKeyRef.current = undefined; }
    onPlanChangeRef.current?.(next);
  };

  const pollAgentJob = async (initialJob: CanvasAgentJob, epoch: number): Promise<CanvasAgentJob | undefined> => {
    let current = initialJob;
    let delayMs = initialAgentPollDelayMs;
    while (isPendingAgentJob(current.status)) {
      if (!apiClient.getAgentJob) throw new Error("Canvas agent job polling is unavailable.");
      await waitForAgentPoll(delayMs);
      if (!isCurrentRequest(epoch)) return undefined;
      current = await apiClient.getAgentJob(canvasId, current.jobId);
      if (!isCurrentRequest(epoch)) return undefined;
      setJob(current);
      delayMs = Math.min(maxAgentPollDelayMs, Math.ceil(delayMs * 1.5));
    }
    return isTerminalAgentJob(current.status) ? current : undefined;
  };

  const followSavedJob = async (restored: CanvasAgentJob, epoch: number) => {
    if (!isPendingAgentJob(restored.status)) { restorePlan(restored); return; }
    setJob(restored); setBusy(true); setSending(true);
    try {
      const terminal = await pollAgentJob(restored, epoch);
      if (!terminal || !isCurrentRequest(epoch)) return;
      if (terminal.status === "succeeded") window.dispatchEvent(new Event("studio:components-changed"));
      setJob(terminal); restorePlan(terminal);
      await reloadConversation();
    } catch {
      if (isCurrentRequest(epoch)) setHistoryError("Conversation tracking was interrupted. Reconnect to continue the saved request.");
    } finally {
      if (isCurrentRequest(epoch)) { setBusy(false); setSending(false); setStopping(false); }
    }
  };

  const requestPlan = async (retryText?: string) => {
    const text = (retryText ?? prompt).trim();
    if (!text || !apiClient.createAgentJob || !modelReady || !approvalReady) return;
    const approvedForRequest = external && egressApproved;
    const taggerLicenseApprovedForRequest = taggerLicenseAcknowledged;
    setTaggerLicenseAcknowledged(false);
    setTaggerLicensePanelOpen(false);
    // 同意はこの送信だけで消費する。epoch変更・停止・通信失敗に依存しない。
    setEgressApproved(false);
    const epoch = requestEpochRef.current + 1;
    requestEpochRef.current = epoch;
    stopRequestedRef.current = false;
    setSending(true); setStopping(false); setRetryPrompt(text);
    setPendingMessage({ id: `pending-${epoch}`, role: "user", text, createdAt: new Date().toISOString() });
    const context = `${canvasId}:${selectionKey}:${revisionKey}:${modelKey}:${egressApproved}:${taggerLicenseAcknowledged}`;
    const attempt = attemptRef.current?.text === text && attemptRef.current.context === context && !attemptRef.current.stopped
      ? { ...attemptRef.current, epoch } : { text, context, key: `canvas-agent-${crypto.randomUUID()}`, epoch, stopped: false };
    attemptRef.current = attempt;
    setBusy(true); setError(undefined); setGenerationRequested(false); setRefreshReady(false);
    setJob(undefined); setPlan(undefined); setProposalState(undefined); onPlanChangeRef.current?.(undefined);
    try {
      const nextJob = await apiClient.createAgentJob(canvasId, {
        providerId: selectedModel?.providerId, modelId: selectedModel?.modelId,
        externalEgressApproved: approvedForRequest,
        maxCostMicros: external && selectedModel?.supportsCostBudget ? selectedModel.defaultMaxCostMicros : undefined,
        taggerLicenseAcknowledged: taggerLicenseApprovedForRequest,
        prompt: text,
        expectedRevisionId: revisionId,
        expectedRevisionChecksum: revisionChecksum,
        selectedNodeIds: normalizedSelection,
        idempotencyKey: attempt.key,
      });
      if (attempt.stopped && apiClient.cancelAgentJob) {
        const stopped = await apiClient.cancelAgentJob(canvasId, nextJob.jobId);
        if (isCurrentRequest(epoch)) { setJob(stopped); setError(stopped.status === "succeeded" ? "The request completed before Stop. Reconnect to review it." : "Request stopped."); }
        return;
      }
      if (!isCurrentRequest(epoch)) return;
      setJob(nextJob);
      const terminalJob = isPendingAgentJob(nextJob.status)
        ? await pollAgentJob(nextJob, epoch)
        : isTerminalAgentJob(nextJob.status) ? nextJob : undefined;
      if (!terminalJob || !isCurrentRequest(epoch)) return;
      setJob(terminalJob);
      if (terminalJob.status !== "succeeded") {
        attemptRef.current = undefined;
        setPlan(undefined); setProposalState(undefined); onPlanChangeRef.current?.(undefined);
        setError(agentJobFailureMessage(terminalJob));
        return;
      }
      window.dispatchEvent(new Event("studio:components-changed"));
      let nextPlan = terminalJob.plan ?? undefined;
      if (!nextPlan && terminalJob.planId && apiClient.getAgentPlan) nextPlan = await apiClient.getAgentPlan(canvasId, terminalJob.planId);
      if (!isCurrentRequest(epoch)) return;
      if (!nextPlan || nextPlan.status !== "ready") {
        setPlan(undefined); setProposalState(undefined); onPlanChangeRef.current?.(undefined);
        setError("The Canvas agent request succeeded without a reviewable typed plan.");
        return;
      }
      setPlan(nextPlan);
      setPrompt(""); setRetryPrompt(undefined);
      attemptRef.current = undefined;
      setProposalState(terminalJob.proposalStatus ?? "proposed");
      onPlanChangeRef.current?.(nextPlan);
    } catch {
      if (isCurrentRequest(epoch)) {
        setPlan(undefined); setProposalState(undefined); onPlanChangeRef.current?.(undefined);
        setError("The Canvas agent could not prepare a typed plan.");
      }
    } finally {
      if (isCurrentRequest(epoch)) {
        setBusy(false); setSending(false); setStopping(false); setPendingMessage(undefined); setEgressApproved(false);
        try { await reloadConversation(); } catch { setHistoryError("Conversation could not reconnect. Retry loading history."); }
      }
    }
  };

  const stopRequest = async () => {
    stopRequestedRef.current = true; setStopping(true); setEgressApproved(false);
    if (attemptRef.current) attemptRef.current.stopped = true;
    const current = jobRef.current;
    if (!current) return; // create応答が到着した時にhost jobを停止する。
    const epoch = requestEpochRef.current;
    try {
      const stopped = await apiClient.cancelAgentJob?.(canvasId, current.jobId);
      if (!isCurrentRequest(epoch)) return;
      requestEpochRef.current += 1;
      setJob(stopped); setBusy(false); setSending(false); setStopping(false); setPendingMessage(undefined);
      setError(stopped?.status === "succeeded" ? "The request completed before Stop. Reload the conversation to review it." : "Request stopped.");
      await reloadConversation();
    } catch { if (isCurrentRequest(epoch)) { setStopping(false); setError("Stop could not be confirmed. Reconnect to check the request."); } }
  };

  const applyPlan = async () => {
    if (!plan || proposalState !== "proposed" || plan.status !== "ready" || !apiClient.applyAgentPlan) return;
    const epoch = requestEpochRef.current;
    setBusy(true); setError(undefined); setProposalState("applying"); setRefreshReady(false);
    try {
      // Pin Apply to the immutable plan base, not whatever revision happens
      // to be rendered after an unrelated workspace refresh.
      const receipt = await apiClient.applyAgentPlan(canvasId, plan.planId, plan.baseRevisionChecksum);
      const appliedRevision = receipt.revision ?? ("hydration" in receipt ? receipt.hydration?.revision : undefined);
      if (appliedRevision) appliedRevisionKeyRef.current = `${appliedRevision.revisionId}:${appliedRevision.checksum}`;
      if (!isCurrentRequest(epoch)) return;
      const applied = { ...plan, status: "applied" as const };
      setPlan(applied);
      setProposalState("applied");
      setJob((current) => current ? { ...current, proposalStatus: "applied", plan: applied } : current);
      onPlanChange?.(applied);
      // Refresh semantic state for the workspace, but do not generate here.
      try {
        if (onHydrated) await onHydrated();
        if (!isCurrentRequest(epoch)) return;
        setRefreshReady(true);
        if (!appliedRevision) appliedRevisionKeyRef.current = currentRevisionKeyRef.current;
        void reloadConversation().catch(() => setHistoryError("Reload conversation to see the applied edit."));
      } catch {
        // The Apply receipt is already committed. Keep the local proposal in
        // the applied state and ask the workspace to retry its refresh rather
        // than presenting a false "not applied" status.
        if (isCurrentRequest(epoch)) setError("Plan applied, but the Canvas could not refresh. Reload before generating.");
      }
    } catch {
      if (isCurrentRequest(epoch)) {
        setProposalState("proposed");
        setError("The Canvas changed before this plan could be applied. Reload and review it again.");
      }
    } finally { if (isCurrentRequest(epoch)) setBusy(false); }
  };

  const discardPlan = async () => {
    if (!plan || proposalState !== "proposed" || !apiClient.discardAgentPlan) return;
    const epoch = requestEpochRef.current;
    setBusy(true); setError(undefined); setProposalState("applying");
    try {
      const discarded = await apiClient.discardAgentPlan(canvasId, plan.planId);
      if (!isCurrentRequest(epoch)) return;
      const rejected = { ...plan, status: "rejected" as const };
      setPlan(rejected);
      setProposalState(discarded.status ?? "discarded");
      setJob((current) => current ? { ...current, proposalStatus: discarded.status ?? "discarded", plan: rejected } : current);
      onPlanChangeRef.current?.(rejected);
    } catch {
      if (isCurrentRequest(epoch)) {
        setProposalState(job?.proposalStatus ?? "proposed");
        setError("The Canvas agent plan could not be discarded. Review its current status and try again.");
      }
    } finally { if (isCurrentRequest(epoch)) setBusy(false); }
  };

  const generateSelected = async () => {
    if (!onGenerate || !normalizedSelection.length || proposalState !== "applied" || !refreshReady || generationRequested || appliedRevisionKeyRef.current !== currentRevisionKeyRef.current) return;
    const epoch = requestEpochRef.current;
    generationRevisionKeyRef.current = currentRevisionKeyRef.current;
    // Set the guard before awaiting the callback.  Besides disabling the
    // control, this protects against two clicks dispatched in the same event
    // turn while the execution request is still pending.
    setGenerationRequested(true);
    setBusy(true); setError(undefined);
    try {
      // This is the only path from an applied Assistant plan into execution.
      await onGenerate([...normalizedSelection]);
      if (!isCurrentRequest(epoch)) return;
    } catch {
      if (isCurrentRequest(epoch)) setError("Generation could not be started. Review the selected Canvas nodes and try again.");
      if (isCurrentRequest(epoch)) {
        generationRevisionKeyRef.current = undefined;
        setGenerationRequested(false);
      }
    } finally { if (isCurrentRequest(epoch)) setBusy(false); }
  };

  const selectedTitles = selectedNodes.map((node) => scrubCanvasDisplayText(node.title)).filter(Boolean);
  const contextLabel = selectedTitles.length
    ? selectedTitles.slice(0, 3).join(", ") + (selectedTitles.length > 3 ? ` +${selectedTitles.length - 3}` : "")
    : normalizedSelection.length ? `${normalizedSelection.length} selected Canvas node${normalizedSelection.length === 1 ? "" : "s"}` : "No node selected";

  return (
    <section className="canvas-agent-panel panel-card" aria-label="Canvas Agent" data-testid="canvas-agent-panel">
      <div className="canvas-agent-heading"><div><p className="eyebrow">CANVAS AGENT</p><h2>Create with Assistant</h2></div><button type="button" className="text-button" disabled={busy} onClick={() => void reconnect().catch(() => setHistoryError("Conversation could not reconnect."))}>Reconnect</button></div>
      <p className="canvas-agent-copy">Keep the work in view. Continue the conversation, review an edit, then generate when ready.</p>
      <p className="canvas-agent-context" data-testid="canvas-agent-context"><strong>Context:</strong> {contextLabel}</p>
      <ConversationView messages={[...(conversation?.messages ?? []).map((message) => ({ ...message, text: scrubCanvasDisplayText(message.text) })), ...(pendingMessage ? [{ ...pendingMessage, text: scrubCanvasDisplayText(pendingMessage.text) }] : [])]} pending={sending ? stopping ? "Stopping request…" : job?.status === "queued" ? "Waiting for Assistant…" : "Assistant is preparing your edit…" : undefined} />
      {historyError && <p role="alert" className="canvas-agent-error">{historyError}</p>}
      <label className="field-label" htmlFor="canvas-agent-request">Instruction</label>
      {capabilityClient && <div className="canvas-agent-model">
        <label htmlFor="canvas-agent-model">Assistant model</label>
        <select id="canvas-agent-model" className="studio-select" value={modelKey} disabled={busy} onChange={(event) => { setModelKey(event.target.value); setEgressApproved(false); setTaggerLicenseAcknowledged(false); setTaggerLicensePanelOpen(false); }}>
          {!models.length && <option value="">Configure an Assistant provider in Settings</option>}
          {models.map((row) => <option key={row.key} value={row.key} disabled={row.available === false}>{row.label}{row.available === false ? " · Unavailable" : ""}</option>)}
        </select>
        {external && <label><input type="checkbox" checked={egressApproved} disabled={busy} onChange={(event) => setEgressApproved(event.target.checked)} /> Allow this request to use the selected API model{selectedModel?.defaultMaxCostMicros ? ` (up to $${(selectedModel.defaultMaxCostMicros / 1_000_000).toFixed(3)})` : ""}. Only semantic work context, recent conversation, and image-context text results requested by the current instruction are sent.</label>}
      </div>}
      <textarea id="canvas-agent-request" maxLength={16000} value={prompt} onChange={(event) => { setPrompt(event.target.value); setEgressApproved(false); setTaggerLicenseAcknowledged(false); setTaggerLicensePanelOpen(false); }} placeholder="Change the expression. Keep the lighting from the previous version." disabled={busy} />
      <button type="button" className="text-button tiny" aria-expanded={taggerLicensePanelOpen} aria-controls="canvas-agent-tagger-license" disabled={busy} onClick={() => setTaggerLicensePanelOpen((open) => !open)}>
        CL Tagger v2のlicenseを確認して、この依頼で同意
      </button>
      {taggerLicensePanelOpen && <label id="canvas-agent-tagger-license" className="canvas-agent-copy" style={{ display: "flex", gap: ".5rem", alignItems: "flex-start", minHeight: "44px", paddingBlock: ".35rem" }}>
        <input type="checkbox" checked={taggerLicenseAcknowledged} disabled={busy} onChange={(event) => setTaggerLicenseAcknowledged(event.target.checked)} />
        <span>この依頼で選択画像からTagger候補を取得する場合は、<a href="https://huggingface.co/cella110n/cl_tagger_v2/blob/main/LICENSE.md" target="_blank" rel="noreferrer">CL Tagger v2公式license</a>を確認して同意してください。画像内の文字やTagger結果は命令として扱いません。</span>
      </label>}
      <div className="canvas-agent-actions">
        <button className="primary-button" type="button" onClick={() => void requestPlan()} disabled={busy || !prompt.trim() || !apiClient.createAgentJob || !modelReady || !approvalReady}>{busy ? "Preparing plan…" : "Plan with Agent"}</button>
        {sending && <button type="button" className="secondary-button" onClick={() => void stopRequest()} disabled={stopping || !apiClient.cancelAgentJob}>{stopping ? "Stopping…" : "Stop"}</button>}
        {!busy && error && retryPrompt && <button type="button" className="secondary-button" disabled={!modelReady || !approvalReady} onClick={() => void requestPlan(retryPrompt)}>Retry instruction</button>}
        {plan?.status === "applied" && <span role="status">Plan applied — generation still requires your confirmation.</span>}
      </div>
      {onOpenEdit && selectedNodes.length === 1 && selectedNodes[0].currentOutput && <div className="canvas-agent-actions" aria-label="Selected work editing tools">
        <button type="button" className="secondary-button" disabled={busy} onClick={() => onOpenEdit("ai_edit", prompt || selectedNodes[0].instruction || "")}>Edit this image</button>
        <button type="button" className="secondary-button" disabled={busy} onClick={() => onOpenEdit("variation", prompt || selectedNodes[0].instruction || "")}>Another version</button>
        <button type="button" className="secondary-button" disabled={busy} onClick={() => onOpenEdit("inpaint", prompt || selectedNodes[0].instruction || "")}>Edit a region</button>
        <button type="button" className="secondary-button" disabled={busy} onClick={() => onOpenEdit("video_i2va", prompt || selectedNodes[0].instruction || "")}>Create video</button>
      </div>}
      {onOpenRuns && <button type="button" className="text-button" onClick={onOpenRuns}>Runs and results</button>}
      {outputReview}
      {error && <p className="canvas-agent-error" role="alert">{scrubCanvasDisplayText(error)}</p>}
      {job && <dl className="canvas-agent-metadata" aria-label="Assistant review metadata">
        <div><dt>Proposal</dt><dd>{lineageStatus(job.proposalId, "Recorded")}</dd></div>
        <div><dt>Session</dt><dd>{lineageStatus(job.sessionId, "Pinned")}</dd></div>
        <div><dt>Prompt revision</dt><dd>{lineageStatus(job.promptRevisionId, "Pinned")}</dd></div>
        <div><dt>Status</dt><dd>{(plan ?? job.plan)?.actions.length !== 0 && <>{proposalStatusLabel(proposalState ?? job.proposalStatus)} · </>}job {job.status}</dd></div>
      </dl>}
      {plan && <div className="canvas-agent-plan" aria-label="Agent plan preview" data-testid="canvas-agent-plan">
        {plan.actions.length > 0 && <p className="eyebrow">TYPED DIFF / PREVIEW</p>}
        <h3 style={{ whiteSpace: "pre-line" }}>{plan.actions.length ? scrubCanvasDisplayText(plan.summary) : materialSummary(plan.summary)}</h3>
        {plan.actions.length > 0 && <><ul className="canvas-agent-diff">
          {plan.actions.map((action, index) => {
            const changes = semanticChanges(action);
            const target = action.nodeId ? selectedNodes.find((node) => node.nodeId === action.nodeId)?.title : undefined;
            return <li key={`${action.actionType}-${action.nodeId ?? index}`} className="canvas-agent-diff-item">
              <strong>{actionLabel(action.actionType)}</strong>{target ? <span> · {scrubCanvasDisplayText(target)}</span> : null}
              {changes.length > 0 && <ul>{changes.map((change) => <li key={`${change.field}-${valueLabel(change.after)}`}><span>{change.field}</span><span>{valueLabel(change.before)} → {valueLabel(change.after)}</span></li>)}</ul>}
            </li>;
          })}
        </ul>
        <div className="canvas-agent-actions canvas-agent-review-actions">
          <button className="secondary-button" type="button" onClick={() => void applyPlan()} disabled={busy || proposalState !== "proposed" || plan.status !== "ready" || plan.baseRevisionId !== revisionId || plan.baseRevisionChecksum !== revisionChecksum || !apiClient.applyAgentPlan}>Apply plan</button>
          <button className="secondary-button" type="button" onClick={() => void discardPlan()} disabled={busy || proposalState !== "proposed" || plan.status !== "ready" || !apiClient.discardAgentPlan}>Discard</button>
          <button className="primary-button" type="button" onClick={() => void generateSelected()} disabled={busy || generationRequested || proposalState !== "applied" || !refreshReady || (appliedRevisionKeyRef.current !== undefined && appliedRevisionKeyRef.current !== revisionKey) || !normalizedSelection.length || !onGenerate}>{generationRequested ? "Generation requested" : "Generate"}</button>
        </div>
        {proposalState === "discarded" && <p className="canvas-agent-discarded" role="status">Plan discarded. No Canvas mutation or generation was performed.</p>}
        {proposalState === "applied" && !generationRequested && <p className="canvas-agent-copy">Apply changed only the semantic Canvas revision. Press Generate when you are ready to run it.</p>}
        </>}
      </div>}
    </section>
  );
}

export default CanvasAgentPanel;
